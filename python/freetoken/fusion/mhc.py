"""DeepSeek V4.1's single-pass mHC sublayer boundary as fusion graphs.

The hand path (``kernel/triton/mhc.py``) is two launches, then the sublayer norm and the quantize of its output: stage 1 applies the
previous sublayer's post (``R'_j = sum_i comb_ij R_i + post_j y``) and reduces the gate GEMV over hidden slices; stage 2+3 sums the
slices, runs the gate math and mixes the layer input with the previous sublayer's pre gates; then RMSNorm, then ``quantize_q8_1`` for
the Q5_K GEMVs that read the norm. The same arithmetic as graphs::

    boundary:  R'   = sum_i comb[i, s] R[i] + post[s] y                (fp32; absent on the first sublayer)
               inv  = rsqrt(sum_{s,h} R'^2 / (n h) + rms_eps)
               mix  = contract_{s,h}(R', fn) * inv                     [pre 4 | post 4 | comb 16]
               li   = sum_s pre_in[s] R'[s]
               x    = cast(li rsqrt(mean_h li^2 + norm_eps) w)          (+ its q8_1 blocks)
    gates:     pre' = sigmoid(mix_pre scale0 + b) + hc_eps;  post' = sigmoid(mix_post scale1 + b) * post_mult
               comb'= sinkhorn(softmax_c(mix_comb scale2 + b) + hc_eps)

The boundary compiles to a row kernel (``R'``, the statistic, the layer input, its norm and blocks) and the gate GEMV; the gates are a
second graph over views of ``mix`` (``[m, 4]``, ``[m, 4]``, ``[m, 4, 4]``), because a GEMV epilogue cannot yet combine two windows
of its own output axis. Three launches against the hand path's four.
"""

from __future__ import annotations

import functools

import torch

from .ir import Graph

_DT = {torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32"}


def build_boundary_graph(*, hidden: int, n: int, rms_eps: float, norm_eps: float, has_post: bool, x_dtype: str, residual_dtype: str,
                         norm_dtype: str, quantize: bool) -> Graph:
    g = Graph({"s": n, "i": n, "h": hidden, "q": 2 * n + n * n})
    R = g.input("R", ("m", "s", "h"), residual_dtype)
    if has_post:
        Ri = g.slice(R, "s", 0, n, "i")  # the same streams under the name the mix sums over
        comb = g.input("comb", ("m", "i", "s"), "f32")  # comb[i, j]: how much of stream i enters stream j
        post = g.input("post", ("m", "s"), "f32")
        y = g.input("y", ("m", "h"), x_dtype)
        R = g.output("R_out", g.cast(g.add(g.reduce(g.mul(comb, Ri), "i", "sum"), g.mul(post, y)), residual_dtype))
    sq = g.reduce(g.reduce(g.mul(R, R), "h", "sum"), "s", "sum")
    inv = g.rsqrt(g.add(g.div(sq, float(n * hidden)), rms_eps))
    g.output("mix", g.mul(g.contract(R, g.input("fn", ("q", "s", "h"), "f32"), ("s", "h")), inv))
    li = g.cast(g.reduce(g.mul(g.input("pre_in", ("m", "s"), "f32"), R), "s", "sum"), residual_dtype)
    w = g.input("w", ("h",), norm_dtype)
    x = g.output("x", g.cast(g.mul(g.mul(li, g.rsqrt(g.add(g.reduce(g.mul(li, li), "h", "mean"), norm_eps))), w), norm_dtype))
    if quantize:
        g.output_q8("xq", x)
    return g


def build_gates_graph(*, n: int, hc_eps: float, post_mult: float, sinkhorn: int) -> Graph:
    g = Graph({"s": n, "r": n, "c": n, "one": 1})
    scale = [g.input(f"scale{i}", ("one",), "f32") for i in range(3)]

    def scaled(x, i):
        return g.reduce(g.mul(x, scale[i]), "one", "sum")

    pre = g.add(scaled(g.input("mix_pre", ("m", "s"), "f32"), 0), g.input("base_pre", ("s",), "f32"))
    g.output("pre_out", g.add(g.sigmoid(pre), hc_eps))
    post = g.add(scaled(g.input("mix_post", ("m", "s"), "f32"), 1), g.input("base_post", ("s",), "f32"))
    g.output("post_out", g.mul(g.sigmoid(post), post_mult))
    z = g.add(scaled(g.input("mix_comb", ("m", "r", "c"), "f32"), 2), g.input("base_comb", ("r", "c"), "f32"))
    e = g.pw("exp", g.sub(z, g.reduce(z, "c", "max")))
    comb = g.add(g.div(e, g.reduce(e, "c", "sum")), hc_eps)
    comb = g.div(comb, g.add(g.reduce(comb, "r", "sum"), hc_eps))
    for _ in range(sinkhorn - 1):
        comb = g.div(comb, g.add(g.reduce(comb, "c", "sum"), hc_eps))
        comb = g.div(comb, g.add(g.reduce(comb, "r", "sum"), hc_eps))
    g.output("comb_out", comb)
    return g


def _gate_math(g: Graph, pre_mix, post_mix, comb_mix, scale, base_pre, base_post, base_comb, *, hc_eps: float, post_mult: float,
               sinkhorn: int) -> None:
    """The gate outputs from the scaled gate logits: ``pre_mix`` / ``post_mix`` ``[m, s]``-like, ``comb_mix`` ``[m, r, c]``."""
    def scaled(x, i):
        return g.reduce(g.mul(x, scale[i]), "one", "sum")

    g.output("pre_out", g.add(g.sigmoid(g.add(scaled(pre_mix, 0), base_pre)), hc_eps))
    g.output("post_out", g.mul(g.sigmoid(g.add(scaled(post_mix, 1), base_post)), post_mult))
    z = g.add(scaled(comb_mix, 2), base_comb)
    e = g.pw("exp", g.sub(z, g.reduce(z, "c", "max")))
    comb = g.add(g.div(e, g.reduce(e, "c", "sum")), hc_eps)
    comb = g.div(comb, g.add(g.reduce(comb, "r", "sum"), hc_eps))
    for _ in range(sinkhorn - 1):
        comb = g.div(comb, g.add(g.reduce(comb, "c", "sum"), hc_eps))
        comb = g.div(comb, g.add(g.reduce(comb, "r", "sum"), hc_eps))
    g.output("comb_out", comb)


def build_fused_graph(*, hidden: int, n: int, rms_eps: float, norm_eps: float, has_post: bool, x_dtype: str, residual_dtype: str,
                      norm_dtype: str, quantize: bool, hc_eps: float, post_mult: float, sinkhorn: int) -> Graph:
    """The boundary and its gate math as one graph: the gates read the pre and post windows of the 24 logits and the comb window
    as the ``[4, 4]`` it is (``unflatten``). Compiled with split-K, the partial sums' finish kernel runs the gate math."""
    g = build_boundary_graph(hidden=hidden, n=n, rms_eps=rms_eps, norm_eps=norm_eps, has_post=has_post, x_dtype=x_dtype,
                             residual_dtype=residual_dtype, norm_dtype=norm_dtype, quantize=quantize)
    g.sizes.update({"o": n, "r": n, "c": n, "k": n * n, "one": 1})
    mix = g.outputs.pop("mix")
    base = g.input("base", ("q",), "f32")
    scale = [g.input(f"scale{i}", ("one",), "f32") for i in range(3)]
    win = lambda x, a, b, ax: g.slice(x, "q", a, b, ax)
    comb_window = lambda x: g.unflatten(win(x, 2 * n, 2 * n + n * n, "k"), "k", ("r", "c"))
    _gate_math(g, win(mix, 0, n, "o"), win(mix, n, 2 * n, "o"), comb_window(mix), scale, win(base, 0, n, "o"),
               win(base, n, 2 * n, "o"), comb_window(base), hc_eps=hc_eps, post_mult=post_mult, sinkhorn=sinkhorn)
    return g


@functools.cache
def boundary_kernel(hidden: int, n: int, rms_eps: float, norm_eps: float, has_post: bool, x_dtype: torch.dtype,
                    residual_dtype: torch.dtype, norm_dtype: torch.dtype, quantize: bool):
    from .compile import compile_graph

    return compile_graph(build_boundary_graph(hidden=hidden, n=n, rms_eps=rms_eps, norm_eps=norm_eps, has_post=has_post,
                                              x_dtype=_DT[x_dtype], residual_dtype=_DT[residual_dtype], norm_dtype=_DT[norm_dtype],
                                              quantize=quantize))


@functools.cache
def gates_kernel(n: int, hc_eps: float, post_mult: float, sinkhorn: int):
    from .compile import compile_graph

    return compile_graph(build_gates_graph(n=n, hc_eps=hc_eps, post_mult=post_mult, sinkhorn=sinkhorn))


def gate_feed(mix: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, n: int) -> dict:
    """The gates graph's inputs: views of the boundary's ``mix`` and of the layer's scale and bias, no copies."""
    return {"mix_pre": mix[:, :n], "mix_post": mix[:, n:2 * n], "mix_comb": mix[:, 2 * n:], "base_pre": base[:n], "base_post": base[n:2 * n], "base_comb": base[2 * n:].view(n, n),
            **{f"scale{i}": scale[i:i + 1] for i in range(3)}}


def boundary(y, residual, post, comb, pre_in, fn, scale, base, norm_weight, *, rms_eps: float, hc_eps: float, post_mult: float,
             sinkhorn: int, norm_eps: float, quantize: bool, configs=None, kernels=None):
    """Generated single-pass boundary + sublayer norm: ``(residual_new, post [T, n, 1], comb [T, n, n], pre_new [T, n], x, xq)``,
    the hand path's outputs after ``_norm_to``. ``configs``: ``(boundary configs, gates configs)`` or ``None`` for what was tuned
    for this GPU (``tune.best``, which may name a split-K boundary), else defaults. ``kernels`` overrides the two compiled graphs."""
    t, n, h = residual.shape
    has_post = post is not None
    bk = boundary_kernel(h, n, float(rms_eps), float(norm_eps), has_post, y.dtype if has_post else torch.float16, residual.dtype,
                         norm_weight.dtype, quantize)
    # row inputs are [rows, the rest flattened]
    feed = {"R": residual.reshape(t, n * h), "fn": fn, "pre_in": pre_in, "w": norm_weight}
    if has_post:
        feed.update(comb=comb.reshape(t, n * n), post=post.reshape(t, n), y=y)
    gk = gates_kernel(n, float(hc_eps), float(post_mult), int(sinkhorn))
    if kernels is not None:
        bk, gk = kernels
    bcfg = gcfg = None
    if configs is not None:
        bcfg, gcfg = configs
    elif kernels is None:
        from . import tune

        bk, bcfg = tune.best((bk,), t) or (bk, None)
        gk, gcfg = tune.best((gk,), t) or (gk, None)
    out = bk(feed, bcfg)
    gates = gk(gate_feed(out["mix"], scale, base, n), gcfg)
    residual_new = out["R_out"].view(t, n, h) if has_post else residual
    return (residual_new, gates["post_out"].view(t, n, 1), gates["comb_out"].view(t, n, n), gates["pre_out"], out["x"].view(t, h),
            out.get("xq"))


__all__ = ["boundary", "boundary_kernel", "build_boundary_graph", "build_gates_graph", "gate_feed", "gates_kernel"]
