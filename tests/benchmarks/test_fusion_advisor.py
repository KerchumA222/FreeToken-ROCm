"""The fusion advisor on a synthetic decode step: it must find the per-layer chains, price them from the gaps, and cut segments at barriers."""

import importlib.util
import json
import pathlib

import pytest

SPEC = importlib.util.spec_from_file_location("fusion_advisor", pathlib.Path(__file__).parents[2] / "benchmarks" / "fusion_advisor.py")
advisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(advisor)

GAP_US = 4.0
LAYER = [("mul_mat_vec_q<(ggml_type)13, 1>(void)", 20.0), ("quantize_q8_1<__half>(x)", 2.0), ("_rmsnorm_kernel(x)", 2.5),
         ("vectorized_elementwise_kernel<4>(x)", 2.0), ("_swiglu_kernel(x)", 3.0), ("mul_mat_vec_q<(ggml_type)13, 1>(void)", 20.0)]


def write_trace(path, layers=40, steps=6):
    events, ts = [], 1000.0
    for _ in range(steps):
        for _ in range(layers):
            for name, dur in LAYER:
                events.append({"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "tid": 7, "args": {"correlation": len(events)}})
                ts += dur + GAP_US
        ts += 500.0  # between steps
    json.dump({"traceEvents": events}, open(path, "w"))


@pytest.fixture
def kernels(tmp_path):
    write_trace(tmp_path / "t.json")
    return advisor.load_kernels(str(tmp_path / "t.json"))


def test_a_repeated_run_is_found_once_per_layer_and_priced_from_the_gaps(kernels):
    chains = advisor.mine(kernels, steps=6, min_count=48, max_len=8)
    best = chains[0]
    assert best["length"] >= 2 and best["count_per_step"] >= 10
    # every occurrence saves its inner gaps (n-1 of them) at least
    assert best["saved_ms_per_step"] * 1000 >= best["count_per_step"] * (best["length"] - 1) * GAP_US * 0.99


def test_no_kernel_is_counted_in_two_chains(kernels):
    chains = advisor.mine(kernels, steps=6, min_count=48, max_len=8)
    assert sum(c["length"] * c["count_per_step"] for c in chains) <= len(kernels) / 6 + 1e-6


def test_segments_are_cut_at_the_gemv_anchors(kernels):
    import re

    segments = advisor.mine(kernels, steps=6, min_count=48, max_len=8, barrier=re.compile("mul_mat_vec_q"))
    assert segments and all(not any("mul_mat_vec_q" in k for k in s["kernels"]) for s in segments)
    best = segments[0]
    assert [advisor.short(k) for k in best["kernels"]] == ["quantize_q8_1", "_rmsnorm_kernel", "vectorized_elementwise_kernel", "_swiglu_kernel"]
    assert best["before"].startswith("mul_mat_vec_q") and best["after"].startswith("mul_mat_vec_q")


def test_flags_mark_host_ops_and_long_kernels():
    assert "HOST-OP" in advisor.flags({"kernels": ["BatchStreamOp"], "mean_us": [3.0]})
    assert "HAS-LONG" in advisor.flags({"kernels": ["gemm"], "mean_us": [90.0]})
    assert advisor.flags({"kernels": ["a", "b"], "mean_us": [2.0, 3.0]}) == ["ALL-TINY"]


def test_the_command_line_prints_a_report(tmp_path, capsys):
    write_trace(tmp_path / "t.json")
    assert advisor.main([str(tmp_path / "t.json"), "--steps", "6", "--top", "3", "--json", str(tmp_path / "o.json")]) == 0
    out = capsys.readouterr().out
    assert "fusable segments" in out and "saves" in out and "launch tax" in out
    assert set(json.load(open(tmp_path / "o.json"))) == {"segments", "chains"}
