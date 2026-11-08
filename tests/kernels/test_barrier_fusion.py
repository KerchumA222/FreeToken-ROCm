"""Chains of dependent Triton launches run as one barrier kernel: same results as the separate launches, no barrier timeouts."""

import pytest
import torch
import triton
import triton.language as tl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BLOCK = 128


@triton.jit
def _sumsq_kernel(src_ptr, part_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + offs, mask=offs < N, other=0.0)
    tl.store(part_ptr + pid, tl.sum(v * v, axis=0))


@triton.jit
def _normalize_kernel(src_ptr, dst_ptr, part_ptr, N, NPART, BLOCK: tl.constexpr, PARTS: tl.constexpr, SCALE: tl.constexpr = 1.0):
    pid = tl.program_id(0)
    parts = tl.load(part_ptr + tl.arange(0, PARTS), mask=tl.arange(0, PARTS) < NPART, other=0.0)
    inv = tl.math.rsqrt(tl.sum(parts, axis=0) / N + 1e-6)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + offs, mask=offs < N, other=0.0)
    tl.store(dst_ptr + offs, v * inv * SCALE, mask=offs < N)


@triton.jit
def _early_return_kernel(x_ptr, N):
    pid = tl.program_id(0)
    if pid > 100000:
        return
    tl.store(x_ptr + pid, 1.0)


def _chain(x, stages, fuse, programs=None):
    from freetoken.kernel.triton import barrier_fusion

    n = x.numel()
    nprog = triton.cdiv(n, BLOCK)
    part = torch.zeros(triton.next_power_of_2(nprog), device=x.device)
    bufs = [torch.empty_like(x), torch.empty_like(x)]
    with barrier_fusion.record() as chain:
        cur = x
        for s in range(stages):
            _sumsq_kernel[(nprog,)](cur, part, n, BLOCK=BLOCK)
            _normalize_kernel[(nprog,)](cur, bufs[s % 2], part, n, nprog, BLOCK=BLOCK, PARTS=triton.next_power_of_2(nprog))
            cur = bufs[s % 2]
    chain.launch(fuse=fuse, programs=programs)
    return cur, chain


@pytest.mark.parametrize("stages", [1, 3])
def test_a_chain_matches_the_separate_launches(stages):
    from freetoken.kernel.triton import barrier_fusion

    torch.manual_seed(stages)
    x = torch.randn(5120, device="cuda") * 3
    want, plain = _chain(x, stages, fuse=False)
    got, fused = _chain(x, stages, fuse=True)
    assert fused.fused and not plain.fused
    assert torch.equal(got, want)
    assert barrier_fusion.timeouts() == 0


def test_fewer_programs_than_work_items_still_gives_the_same_answer():
    from freetoken.kernel.triton import barrier_fusion

    x = torch.randn(5120, device="cuda")
    want, _ = _chain(x, 2, fuse=False)
    got, chain = _chain(x, 2, fuse=True, programs=7)  # each program loops over several chunks per stage
    assert chain.fused and torch.equal(got, want)
    assert barrier_fusion.timeouts() == 0


def test_many_back_to_back_launches_never_hang_or_go_stale():
    from freetoken.kernel.triton import barrier_fusion

    x = torch.randn(5120, device="cuda") * 2
    want, _ = _chain(x, 2, fuse=False)
    for _ in range(300):
        got, chain = _chain(x, 2, fuse=True)
        assert torch.equal(got, want)
    assert barrier_fusion.timeouts() == 0


def test_a_stage_that_returns_early_is_run_unfused():
    from freetoken.kernel.triton import barrier_fusion

    x = torch.zeros(64, device="cuda")
    with barrier_fusion.record() as chain:
        _early_return_kernel[(64,)](x, 64)
        _early_return_kernel[(64,)](x, 64)
    chain.launch()
    assert not chain.fused and bool((x == 1).all())


def test_the_deepseek_ffn_prologue_fuses_to_the_same_results():
    """mHC boundary, norm, router GEMV and expert selection as one barrier kernel against the five launches."""
    import importlib.util
    import pathlib

    from freetoken.kernel.triton import barrier_fusion

    path = pathlib.Path(__file__).parents[2] / "benchmarks" / "barrier_fusion_segment.py"
    spec = importlib.util.spec_from_file_location("barrier_fusion_segment", path)
    seg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seg)
    d = seg.make_inputs(1)
    want, _ = seg.run(d, fuse=False)
    for _ in range(20):
        got, chain = seg.run(d, fuse=True)
        assert chain.fused
        for name, a, b in zip(["residual", "post", "comb", "pre", "x", "weights", "ids"], want, got):
            if a.dtype in (torch.int32, torch.int64):
                assert torch.equal(a, b), name
            else:
                torch.testing.assert_close(b.float(), a.float(), atol=1e-5, rtol=1e-5, msg=name)
    assert barrier_fusion.timeouts() == 0
