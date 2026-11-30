"""Evaluate a fusion graph with plain torch: the answer the generated kernels are checked against, and a CPU path for free.

Values are computed in fp32 like the kernels (``precise=True``: fp64 with the rounding points skipped, for an error bound), every
``cast`` rounds through its dtype, and a ``q8`` output is quantized the way ``ggml.quantize_q8_1`` does.
"""

from __future__ import annotations

import math

import torch

from .compile import Q8_BLOCK, Q8_BLOCK_BYTES, q8_1_row_bytes
from .ir import IQ4_NL_VALUES, ROWS, WEIGHT_BYTES, Graph, Node

_TORCH = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}


def _align(t: torch.Tensor, axes: tuple[str, ...], target: tuple[str, ...]) -> torch.Tensor:
    """``t`` (dims in ``axes`` order) permuted and unsqueezed to broadcast in ``target`` order."""
    order = [axes.index(a) for a in target if a in axes]
    t = t.permute(order) if order else t
    for i, a in enumerate(target):
        if a not in axes:
            t = t.unsqueeze(i)
    return t


def _q8(v: torch.Tensor) -> torch.Tensor:
    """``v [rows, k]`` fp32 as q8_1 blocks ``[rows, q8_1_row_bytes(k)]`` uint8."""
    rows, k = v.shape
    padded = -(-k // 512) * 512
    v = torch.nn.functional.pad(v.float(), (0, padded - k)).view(rows, -1, Q8_BLOCK)
    amax = v.abs().amax(-1)
    d = amax / 127.0
    q = torch.where(amax[..., None] == 0, torch.zeros_like(v), torch.round(v / d[..., None])).to(torch.int8)
    out = torch.empty(rows, padded // Q8_BLOCK, Q8_BLOCK_BYTES, dtype=torch.uint8, device=v.device)
    out[..., :2] = d.to(torch.float16).view(rows, -1, 1).view(torch.uint8)
    out[..., 2:4] = v.sum(-1).to(torch.float16).view(rows, -1, 1).view(torch.uint8)
    out[..., 4:] = q.view(torch.uint8)
    assert out.shape[1] * Q8_BLOCK_BYTES == q8_1_row_bytes(k)
    return out.view(rows, -1)


def evaluate(g: Graph, tensors: dict[str, torch.Tensor], precise: bool = False) -> dict[str, torch.Tensor]:
    """The graph's outputs by name. Inputs are shaped as the kernels take them: ``[rows, numel]`` with a row axis, flat otherwise."""
    work = torch.float64 if precise else torch.float32
    vals: dict[int, torch.Tensor] = {}
    sizes = g.sizes

    def shape(n: Node, rows: int) -> tuple[int, ...]:
        return tuple(rows if a == ROWS else sizes[a] for a in n.axes)

    rows = next(t.shape[0] for name, t in tensors.items()
                if any(n.op == "input" and n.attr["name"] == name and ROWS in n.axes for n in g.nodes))
    scatters: dict[int, torch.Tensor] = {}
    for n in g.live():
        a = [vals[x.id] for x in n.args]
        if n.op == "input" and n.dtype in WEIGHT_BYTES:
            raw = tensors[n.attr["name"]].reshape(-1).view(torch.uint8).view(-1, WEIGHT_BYTES[n.dtype])
            d = raw[:, :2].contiguous().view(torch.float16).to(work)
            if n.dtype == "q8_0":
                q = raw[:, 2:].contiguous().view(torch.int8).to(work)
                decoded = q * d
            else:
                affine = n.dtype.endswith("_1")
                five = n.dtype.startswith("q5")
                header = 4 if affine else 2
                bits = raw[:, header + (4 if five else 0):]
                q = torch.cat((bits & 15, bits >> 4), -1).to(work)
                if n.dtype == "iq4_nl":
                    q = torch.tensor(IQ4_NL_VALUES, device=raw.device, dtype=work)[q.long()]
                if five:
                    lanes = torch.arange(32, device=raw.device)
                    q = q + (((raw[:, header + lanes // 8] >> (lanes % 8)) & 1) * 16).to(work)
                decoded = q * d + raw[:, 2:4].contiguous().view(torch.float16).to(work) if affine else (q - (0 if n.dtype == "iq4_nl" else 16 if five else 8)) * d
            v = decoded.reshape(shape(n, rows))
        elif n.op == "input" and n.dtype in ("i32", "i64"):
            v = tensors[n.attr["name"]].reshape(shape(n, rows)).long()
        elif n.op == "input":
            v = tensors[n.attr["name"]].reshape(shape(n, rows)).to(work)
        elif n.op == "const":
            v = torch.tensor(n.attr["value"], dtype=work, device=next(iter(tensors.values())).device)
        elif n.op == "pw":
            a = [_align(t, x.axes, n.axes) for t, x in zip(a, n.args)]
            fn = n.attr["fn"]
            v = {"add": lambda: a[0] + a[1], "sub": lambda: a[0] - a[1], "mul": lambda: a[0] * a[1], "div": lambda: a[0] / a[1],
                 "minimum": lambda: torch.minimum(a[0], a[1]), "maximum": lambda: torch.maximum(a[0], a[1]),
                 "neg": lambda: -a[0], "sigmoid": lambda: torch.sigmoid(a[0]), "silu": lambda: torch.nn.functional.silu(a[0]),
                 "rsqrt": lambda: torch.rsqrt(a[0]), "exp": lambda: torch.exp(a[0]),
                 "gelu": lambda: torch.nn.functional.gelu(a[0]), "gelu_tanh": lambda: torch.nn.functional.gelu(a[0], approximate="tanh"),
                 "tanh": lambda: torch.tanh(a[0]), "sqrt": lambda: torch.sqrt(a[0]), "abs": lambda: torch.abs(a[0]),
                 "log": lambda: torch.log(a[0])}[fn]()
        elif n.op == "permute":
            v = _align(a[0], n.args[0].axes, n.axes)
        elif n.op == "cast":
            v = a[0] if precise or n.dtype == "f32" else a[0].to(_TORCH[n.dtype]).to(work)
        elif n.op == "reduce":
            dim = n.args[0].axes.index(n.attr["axis"])
            kind = n.attr["kind"]
            v = a[0].sum(dim) if kind == "sum" else a[0].mean(dim) if kind == "mean" else a[0].amax(dim)
        elif n.op == "contract":
            x, w = n.args
            letters = {ax: chr(ord("a") + i) for i, ax in enumerate(dict.fromkeys(x.axes + w.axes))}
            spec = lambda axes: "".join(letters[ax] for ax in axes)
            full = tuple(ax for ax in n.axes if ax != "ksplit")
            v = torch.einsum(f"{spec(x.axes)},{spec(w.axes)}->{spec(full)}", a[0], a[1])
            if "split" in n.attr:  # the kernel's split of the K loop depends on its tile; the sum does not
                dim = n.axes.index("ksplit")
                v = torch.cat([v.unsqueeze(dim), v.new_zeros(v.shape[:dim] + (n.attr["split"] - 1,) + v.shape[dim:])], dim)
        elif n.op == "flatten":
            dim = n.args[0].axes.index(n.attr["pair"][0])
            v = a[0].flatten(dim, dim + 1)
        elif n.op == "unflatten":
            dim = n.args[0].axes.index(n.attr["axis"])
            outer, inner = n.attr["new_axes"]
            v = a[0].reshape(a[0].shape[:dim] + (g.sizes[outer], g.sizes[inner]) + a[0].shape[dim + 1:])
        elif n.op == "slice":
            v = a[0].narrow(n.args[0].axes.index(n.attr["axis"]), n.attr["start"], n.attr["stop"] - n.attr["start"])
        elif n.op == "gather":
            index = a[1]
            v = a[0][index.reshape(-1)].reshape(*index.shape, *a[0].shape[1:])
        elif n.op == "concat":
            axis = n.attr["axis"]
            pieces = []
            dim = n.axes.index(axis)
            for t, part, pa in zip(a, n.args, n.attr["part_axes"]):
                renamed = tuple(axis if x == pa else x for x in part.axes)
                pieces.append(_align(t, renamed, n.axes))
            full = [max(p.shape[d] for p in pieces) for d in range(len(n.axes))]  # broadcast the axes a piece lacks
            v = torch.cat([p.expand(*[s if d != dim else p.shape[d] for d, s in enumerate(full)]) for p in pieces], dim=dim)
        elif n.op == "topk":
            dim = n.args[0].axes.index(n.attr["axis"])
            values, indices = torch.topk(a[0], n.attr["k"], dim=dim)
            v = values if n.attr["part"] == "values" else indices
            if n.attr["new_axis"] is None:
                v = v.squeeze(dim)
        elif n.op == "scatter":
            v = a[0]  # the rows; evaluate() returns them with the indices, the caller applies them to its state
            scatters[n.id] = a[1].reshape(-1)
        elif n.op == "q8":
            v = _q8(_align(a[0], n.args[0].axes, n.axes).reshape(rows, -1))
        else:
            raise NotImplementedError(n.op)
        vals[n.id] = v
    out = {}
    for name, n in g.outputs.items():
        v = vals[n.id]
        if n.op == "q8":
            out[name] = v
            continue
        dtype = torch.int64 if n.dtype in ("i32", "i64") else work if precise else _TORCH[n.dtype]
        v = v.reshape(rows, math.prod(v.shape[1:])).to(dtype)
        if n.op == "scatter":  # the caller's state with the rows written, like the kernel; padded (negative) slots skipped
            state = tensors[name].clone()
            index = scatters[n.id]
            keep = index >= 0
            bits = n.attr.get("accumulate")
            if bits is None:
                state[index[keep]] = v[keep].to(state.dtype)
            elif precise:
                state = state.to(work).index_add_(0, index[keep], vals[n.id].reshape(rows, -1)[keep].to(work))
            else:  # the kernel's arithmetic: each contribution rounded half away from zero to 2**-bits, summed as integers, added once
                scaled = vals[n.id].reshape(rows, -1)[keep].float() * float(1 << bits)
                fixed = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
                acc = torch.zeros(state.shape, dtype=torch.int64, device=state.device).index_add_(0, index[keep], fixed.to(torch.int64))
                state = (state.double() + acc.double() * (1.0 / (1 << bits))).to(state.dtype)
            v = state
        out[name] = v
    return out


def q8_code_delta(a: torch.Tensor, b: torch.Tensor) -> tuple[int, float]:
    """``(largest int8 code difference, fraction of codes that differ)`` between two q8_1 buffers."""
    pa, pb = (t.view(t.shape[0], -1, Q8_BLOCK_BYTES)[..., 4:].contiguous().view(torch.int8).to(torch.int16) for t in (a, b))
    delta = (pa - pb).abs()
    return int(delta.max()), float((delta != 0).float().mean())


def check(g: Graph, got: dict[str, torch.Tensor], tensors: dict[str, torch.Tensor], rtol: float = 2e-2, atol: float = 2e-2) -> None:
    """Assert kernel outputs ``got`` match the reference: floats within tolerance, q8 codes within one step in under 1% of positions."""
    want = evaluate(g, tensors)
    for name, n in g.outputs.items():
        if n.op == "q8":
            worst, frac = q8_code_delta(got[name], want[name])
            assert worst <= 1 and frac < 1e-2, f"{name}: q8 codes differ by {worst} in {frac:.4f} of positions"
        else:
            torch.testing.assert_close(got[name].float(), want[name].float(), rtol=rtol, atol=atol, msg=lambda m: f"{name}: {m}")


__all__ = ["check", "evaluate", "q8_code_delta"]
