"""Partitioner and code generator edge cases (no GPU: these read the plan and the generated source)."""

from __future__ import annotations

import re

import pytest

from freetoken.fusion.compile import Unsupported, compile_graph, partition
from freetoken.fusion.ir import Graph


def test_two_windows_with_one_axis_name_are_rejected():
    g = Graph({"j": 8, "k": 16, "r": 4})
    x = g.input("x", ("m", "k"), "f16")
    D = g.contract(x, g.input("w", ("j", "k"), "f16"), ("k",))
    g.output("lo", g.cast(g.slice(D, "j", 0, 4, "r"), "f16"))
    g.output("hi", g.cast(g.slice(D, "j", 4, 8, "r"), "f16"))
    with pytest.raises(Unsupported):
        compile_graph(g)


def test_a_renamed_loop_axis_keeps_its_load_inside_the_loop():
    g = Graph({"k": 8, "r": 4, "n": 4})
    x = g.input("x", ("m", "k"), "f16")
    xr = g.slice(x, "k", 2, 6, "r")  # the activation is a window of a wider input
    g.output("y", g.cast(g.contract(g.mul(xr, 2.0), g.input("w", ("n", "r"), "f16"), ("r",)), "f16"))
    src = compile_graph(g).source
    loop = src.index("for k0 in range")
    assert src.index("tl.load(p_x") > loop, src


def test_graphs_that_differ_only_in_dtype_do_not_share_buffers():
    def graph(dtype):
        g = Graph({"k": 8, "n": 4})
        x = g.input("x", ("m", "k"), dtype)
        g.output("y", g.contract(x, g.input("w", ("n", "k"), dtype), ("k",)), dtype)
        return g

    assert compile_graph(graph("f16")) is not compile_graph(graph("bf16"))


def test_one_value_under_two_output_names_is_rejected():
    g = Graph({"k": 8})
    x = g.input("x", ("m", "k"), "f16")
    g.output("one", g.mul(x, 2.0))
    with pytest.raises(ValueError):
        g.output("two", g.mul(x, 2.0))  # CSE makes this the same node


def test_a_row_kernel_writes_a_value_without_its_grid_axis_once():
    g = Graph({"s": 2, "h": 8, "n": 4})
    R = g.input("R", ("m", "s", "h"), "f16")
    b = g.input("b", ("m", "h"), "f16")
    bb = g.output("b_out", g.cast(g.mul(b, 2.0), "f16"))  # a [m, h] value the [m, s] row programs all compute
    stat = g.reduce(g.mul(R, R), "h", "mean")
    rn = g.mul(g.add(R, bb), g.rsqrt(g.add(stat, 1e-6)))
    g.output("y", g.contract(rn, g.input("w", ("n", "s", "h"), "f16"), ("s", "h")), "f16")
    plan = partition(g, split_stats=True)
    assert plan.kernels[0].contract is None
    src = compile_graph(g, split_stats=True).source
    row = src[: src.index("def fused_k1")]
    lines = row.splitlines()
    at = next(i for i, ln in enumerate(lines) if "tl.store(p_b_out" in ln)
    # written once: masked to one s program, or in a region of its own one program (horizontal fusion)
    header = next((ln for ln in reversed(lines[:at]) if ln.startswith("    if (pid >= ")), None)
    span = [int(x) for x in re.findall(r"pid [<>]=? (\d+)", header)] if header else []
    assert "g_s == 0" in lines[at] or (len(span) == 2 and span[1] - span[0] == 1), row


def test_graphs_differing_only_in_an_input_width_compile_apart():
    """The source and the dump leave out a sliced input's full width; the in-process cache must still tell the graphs apart."""
    def build(width):
        g = Graph({"j": width, "r": 256})
        D = g.input("D", ("m", "j"), "f16")
        g.output("y", g.cast(g.silu(g.slice(D, "j", 0, 256, "r")), "f16"))
        return compile_graph(g)

    narrow, wide = build(256), build(272)
    assert narrow is not wide
    assert narrow._buffer_meta["D"][0] == 256 and wide._buffer_meta["D"][0] == 272
    assert narrow.key == wide.key, "the tuning table's key is unchanged"
