"""GraphRunner capture: the forwards run on the dummy request's page, and the MoE offload cache stays warm from the eager run into the capture."""

from contextlib import contextmanager
from types import SimpleNamespace

import torch

import freetoken.core as core
from freetoken.core import Context, Req, get_global_ctx
from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.engine.graph import GraphRunner


def test_capture_runs_on_the_dummy_page_with_a_warm_offload_cache(monkeypatch):
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    ctx = Context(page_size=1)
    # row 0 is a live request holding slot 0, row 1 is the dummy request on the dummy page
    ctx.page_table = torch.tensor([[0], [9]], dtype=torch.int32)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    events = []

    @contextmanager
    def cuda_graph(graph, pool=None, stream=None):
        events.append("capture")
        yield
        events.append("captured")

    def forward():
        batch = get_global_ctx().batch
        events.append(batch.out_loc.tolist())
        return torch.zeros(batch.size, 3)

    def noop(*args, **kwargs):
        return None

    monkeypatch.setattr("torch.cuda.CUDAGraph", lambda: SimpleNamespace(pool=lambda: "pool"))
    monkeypatch.setattr("torch.cuda.graph", cuda_graph)
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(f"torch.cuda.{name}", noop)
    monkeypatch.setattr("freetoken.engine.graph.get_free_memory", lambda device: 0)
    monkeypatch.setattr("freetoken.engine.graph._upload_graph", noop)

    dummy = Req(input_ids=torch.zeros(1, dtype=torch.int32), table_idx=1, cached_len=0, output_len=1, uid=-1,
                sampling_params=None, cache_handle=None)
    GraphRunner(stream=None, device=torch.device("cpu"), forward=forward,
                attn_backend=SimpleNamespace(init_capture_graph=noop, prepare_for_capture=noop),
                cuda_graph_bs=[2], cuda_graph_max_bs=None, free_memory=0, max_seq_len=1, dummy_req=dummy,
                moe_offload_cache=SimpleNamespace(reset=lambda: events.append("reset")))

    assert events == ["reset", [9, 9], "capture", [9, 9], "captured", "reset", "reset"]


def test_looped_graphs_read_each_rows_pass_count_from_the_capture_buffer(monkeypatch):
    """--loop-adapter: a graph per (batch size, passes); a T > 1 graph is captured on the buffer's per-row counts (never
    the uniform shortcut), and a replay writes the batch's counts there, padding rows one."""
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    ctx = Context(page_size=1)
    ctx.page_table = torch.tensor([[0], [9]], dtype=torch.int32)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    seen, replayed = [], []

    @contextmanager
    def cuda_graph(graph, pool=None, stream=None):
        yield

    def forward():
        batch = get_global_ctx().batch
        rows = batch.loop_rows
        seen.append((batch.size, batch.loop_passes, None if rows is None else (rows.data_ptr(), rows.tolist())))
        return torch.zeros(batch.size, 3)

    def noop(*args, **kwargs):
        return None

    def graph():
        g = SimpleNamespace(pool=lambda: "pool")
        g.replay = lambda: replayed.append(g)
        return g

    monkeypatch.setattr("torch.cuda.CUDAGraph", graph)
    monkeypatch.setattr("torch.cuda.graph", cuda_graph)
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(f"torch.cuda.{name}", noop)
    monkeypatch.setattr("freetoken.engine.graph.get_free_memory", lambda device: 0)
    monkeypatch.setattr("freetoken.engine.graph._upload_graph", noop)

    dummy = Req(input_ids=torch.zeros(1, dtype=torch.int32), table_idx=1, cached_len=0, output_len=1, uid=-1,
                sampling_params=None, cache_handle=None)
    runner = GraphRunner(stream=None, device=torch.device("cpu"), forward=forward,
                         attn_backend=SimpleNamespace(init_capture_graph=noop, prepare_for_capture=noop, prepare_for_replay=noop),
                         cuda_graph_bs=[1, 2], cuda_graph_max_bs=None, free_memory=0, max_seq_len=1, dummy_req=dummy,
                         loop_passes=(1, 2, 3))

    assert sorted(runner.graph_map) == [1, 2]
    assert sorted(runner.loop_graphs) == [(1, 2), (1, 3), (2, 2), (2, 3)]
    buf = runner.buffer.loop_rows.data_ptr()
    for bs, T, rows in seen:
        # warmup and capture alike: one-pass graphs as without an adapter, looped ones on the static buffer
        assert rows is None if T == 1 else rows == (buf, [T] * bs)

    def batch(passes, rows=None, size=2):
        b = core.Batch(reqs=[dummy] * size, phase="decode")
        b.padded_reqs = b.reqs + [dummy] * (2 - size)
        b.input_ids = torch.zeros(2, dtype=torch.int32)
        b.out_loc = torch.zeros(2, dtype=torch.int32)
        b.positions = torch.zeros(2, dtype=torch.int32)
        b.loop_passes = passes
        b.loop_rows = None if rows is None else torch.tensor(rows, dtype=torch.int32)
        return b

    assert not runner.can_use_cuda_graph(batch(4))
    runner.replay(batch(3, [1, 3]))  # mixed: T=1 and T=3 rows in the T=3 graph
    assert replayed[-1] is runner.loop_graphs[(2, 3)] and runner.buffer.loop_rows.tolist() == [1, 3]
    runner.replay(batch(2, size=1))  # uniform, padded to 2
    assert replayed[-1] is runner.loop_graphs[(2, 2)] and runner.buffer.loop_rows.tolist() == [2, 1]
    runner.replay(batch(1))
    assert replayed[-1] is runner.graph_map[2] and runner.buffer.loop_rows.tolist() == [2, 1]
