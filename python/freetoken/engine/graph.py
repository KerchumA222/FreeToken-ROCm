from __future__ import annotations

import ctypes
import functools
import gc
import os
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Sequence

import torch
from freetoken.core import Batch, MtpPlan, Req, SpecVerify, VerifyRow, get_global_ctx
from freetoken.distributed import get_tp_info
from freetoken.env import ENV
from freetoken.utils import init_logger, mem_GB
from freetoken.utils.progress import emit_progress
from tqdm import tqdm

if TYPE_CHECKING:
    from freetoken.attention import BaseAttnBackend
    from freetoken.attention.linear import LinearAttnBackend
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.speculative.mtp import MtpDrafter

logger = init_logger(__name__)
_STEP_TIMING = int(os.environ.get("FT_STEP_TIMING", "0") or 0)  # log GPU time and idle time per decode step every N replays


@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    # [3, bs * rows_per_req] t/h/w rope positions; allocated only for mrope models (else None).
    mrope_positions: torch.Tensor | None
    rows_per_req: int = 1
    # [rows] int32 core passes of each row of a looped graph (--loop-adapter); allocated only when T > 1 graphs exist
    loop_rows: torch.Tensor | None = None

    @classmethod
    def init(
        cls, bs: int, device: torch.device, dummy_loc: int, mrope: bool = False, rows_per_req: int = 1, loop: bool = False
    ) -> GraphCaptureBuffer:
        n = bs * rows_per_req
        return GraphCaptureBuffer(
            input_ids=torch.zeros(n, dtype=torch.int32, device=device),
            out_loc=torch.full((n,), dummy_loc, dtype=torch.int32, device=device),
            positions=torch.zeros(n, dtype=torch.int32, device=device),
            mrope_positions=(
                torch.zeros(3, n, dtype=torch.int32, device=device) if mrope else None
            ),
            rows_per_req=rows_per_req,
            loop_rows=torch.ones(n, dtype=torch.int32, device=device) if loop else None,
        )

    def set_batch(self, batch: Batch) -> None:
        bs = batch.padded_size
        _rows = slice(bs * self.rows_per_req)
        batch.input_ids = self.input_ids[_rows]
        batch.out_loc = self.out_loc[_rows]
        batch.positions = self.positions[_rows]
        if self.mrope_positions is not None:
            batch.mrope_positions = self.mrope_positions[:, _rows]
        if batch.loop_passes > 1:
            # always the per-row path: a graph captured on uniform rows must still select each replayed row's own count
            batch.loop_rows = self.loop_rows[_rows]

    def copy_from(self, batch: Batch) -> None:
        _rows = slice(batch.padded_size * self.rows_per_req)
        self.input_ids[_rows] = batch.input_ids
        if batch.out_loc is not None:
            self.out_loc[_rows] = batch.out_loc
        self.positions[_rows] = batch.positions
        if self.mrope_positions is not None:
            self.mrope_positions[:, _rows] = batch.mrope_positions
        if batch.loop_passes > 1:
            if batch.loop_rows is not None:
                self.loop_rows[_rows] = batch.loop_rows
            else:
                # every real row runs the batch's count, padding rows one
                n = batch.size * self.rows_per_req
                self.loop_rows[:n].fill_(batch.loop_passes)
                self.loop_rows[n : _rows.stop].fill_(1)


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return []

    candidates = [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
    return [bs for bs in candidates if bs <= cuda_graph_max_bs]


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


@functools.cache
def _cu_graph_upload():
    if sys.platform != "linux" or torch.version.hip is not None:
        return None
    fn = ctypes.CDLL("libcuda.so.1").cuGraphUpload
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _upload_graph(graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream) -> None:
    """Upload the graph at capture time.

    Otherwise the first replay pushes every node behind the graph's own stream WAIT, and a large graph then blocks cudaGraphLaunch until the WAIT is released. PLE wait-sync releases it only after the launch returns, so that deadlocks.
    """
    upload = _cu_graph_upload()
    if upload is None:
        return
    rc = upload(graph.raw_cuda_graph_exec(), stream.cuda_stream)
    if rc != 0:
        raise RuntimeError(f"cuGraphUpload failed with CUresult {rc}")
    stream.synchronize()


@dataclass
class VerifyGraph:
    """The captured verify of one draft depth: the target forward, and the greedy sample + draft head after it."""

    forward: torch.cuda.CUDAGraph
    tail: torch.cuda.CUDAGraph
    hidden: torch.Tensor
    # (sampled tokens, drafts, draft confidence or None), written by the tail graph
    tail_out: tuple


@dataclass
class ChainGraph:
    """The captured chained draft step for ``B`` requests, with its own static inputs and outputs."""

    graph: torch.cuda.CUDAGraph
    buffer: GraphCaptureBuffer
    state: torch.Tensor  # [B, width] head state fed back into the next step
    drafts: torch.Tensor  # [steps, B] int32
    conf: torch.Tensor  # [steps, B] float32
    next: torch.Tensor  # [1] int64: the step the next replay writes
    done: int = 0


class GraphRunner:
    """CUDA graphs of ``forward`` over padded batches of ``rows_per_req`` rows per request, one graph per batch size; ``replay`` returns the real requests' rows of each output.

    With a loop adapter every graph is also captured per core pass count T > 1 of ``loop_passes``: ``loop_graphs[(bs, T)]``
    and ``loop_verify_graphs[(B, k, T)]`` sit next to the one-pass ``graph_map[bs]`` and ``verify_graphs[(B, k)]``. A batch
    replays the graph of its largest count; each row's own count is a static input (``GraphCaptureBuffer.loop_rows``)."""

    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        forward: Callable[[], Any],
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        dummy_req: Req,
        moe_offload_cache: OffloadMoeCache | None = None,
        mrope: bool = False,
        *,
        rows_per_req: int = 1,
        phase: Literal["decode", "verify"] = "decode",
        ctx_override: Dict[str, Any] | None = None,
        batch_hook: Callable[[Batch], None] | None = None,
        pool: Any = None,
        out_dtype: torch.dtype | None = None,
        linear_backend: LinearAttnBackend | None = None,
        verify_depths: Sequence[int] = (),
        verify_tail: Callable[[Batch, torch.Tensor], tuple] | None = None,
        mtp: MtpDrafter | None = None,
        verify_max_reqs: int = 1,
        loop_passes: Sequence[int] = (1,),
    ) -> None:
        # MTP verify graphs, one per draft depth: verify_tail(batch, logits) is the greedy sample and draft head
        # captured after the forward, and the chained step of ``mtp``'s head is captured with them
        assert not verify_depths or (verify_tail is not None and mtp is not None)
        self.verify_depths = tuple(verify_depths)
        # verify and chain graphs are captured for 1..verify_max_reqs requests (rows are step-major, so B requests at
        # depth k are (k + 1) * B decode rows)
        self.verify_max_reqs = max(1, int(verify_max_reqs))
        # core pass counts the graphs are captured for (EngineConfig.loop_graph_passes); (1,) without a loop adapter
        self.loop_passes = tuple(sorted(set(loop_passes) | {1}))
        # a looped graph keeps one count per decode row; the multi-row-per-request family never runs with an adapter
        assert rows_per_req == 1 or self.loop_passes == (1,), (rows_per_req, self.loop_passes)
        self._step_events: list = []  # FT_STEP_TIMING
        self.verify_tail = verify_tail
        self.mtp = mtp
        cuda_graph_bs = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        # the padded rows replay the dummy request, so it must carry rows_per_req rows
        assert rows_per_req == 1 or dummy_req.extend_len == rows_per_req, (rows_per_req, dummy_req.extend_len)
        self.forward = forward
        self.attn_backend = attn_backend
        self.linear_backend = linear_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.moe_offload_cache = moe_offload_cache
        self.mrope = mrope
        self.stream = stream
        self.device = device
        self.rows_per_req = rows_per_req
        self.phase = phase
        self.ctx_override = ctx_override or {}
        self.batch_hook = batch_hook
        self.graph_pool = pool
        self.out_dtype = out_dtype
        self._out: List[torch.Tensor] | None = None
        self._out_is_tuple = False
        self._out_rows: Dict[int, tuple[int, ...]] = {}
        self._capture_graphs(max_seq_len)

    def _note_step(self) -> None:
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.note_graph_step()

    def _reset_moe_offload_cache(self) -> None:
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.reset()

    def _store_output(self, bs: int, out: Any) -> None:
        self._out_is_tuple = isinstance(out, tuple)
        outs = out if self._out_is_tuple else (out,)
        if self._out is None:
            # the largest batch is captured first, so its outputs size the buffers
            assert self.out_dtype is None or len(outs) == 1, "out_dtype applies to a single output"
            self._out = [torch.empty_like(o, dtype=self.out_dtype or o.dtype) for o in outs]
        for buf, o in zip(self._out, outs, strict=True):
            buf[: o.shape[0]] = o
        self._out_rows[bs] = tuple(o.shape[0] for o in outs)

    def _capture_graphs(self, max_seq_len: int):
        # Mark the post-weights "warmup" phase for /health: this stretch (graph capture — or the
        # remaining readiness work when graphs are disabled) moves no bytes, so without this the
        # loader would sit at 100% (last byte bar) until the ready ack. total=0 ⇒ the desktop
        # reads it as an indeterminate phase and animates the bar. Must precede the
        # graphs-disabled early return so that config gets the phase too.
        emit_progress("Capturing CUDA graphs / warming up", 0, 0)
        self.graph_map: Dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: Dict[tuple[int, int], VerifyGraph] = {}  # (requests, depth)
        self.loop_graphs: Dict[tuple[int, int], torch.cuda.CUDAGraph] = {}  # (batch size, passes > 1)
        self.loop_verify_graphs: Dict[tuple[int, int, int], VerifyGraph] = {}  # (requests, depth, passes > 1)
        self.chain_graphs: Dict[int, ChainGraph] = {}  # requests
        if self.max_graph_bs == 0 and not self.verify_depths:
            return logger.info_rank0("CUDA graph is disabled.")

        # an MTP verify of B requests is a decode batch of (1 + depth) * B rows, a chained draft step one of B rows
        reqs = range(1, self.verify_max_reqs + 1) if self.verify_depths else ()
        attn_bs = self.graph_bs_list + [(k + 1) * b for k in self.verify_depths for b in reqs]
        attn_bs = sorted(set(attn_bs + (list(reqs) if self._chain_depth() else [])))
        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=attn_bs, rows_per_req=self.rows_per_req)
        if self.linear_backend is not None:
            self.linear_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=sorted(set(attn_bs)), rows_per_req=self.rows_per_req)

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        loop_note = f", core passes {list(self.loop_passes)}" if self._looped else ""
        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}{loop_note}")
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")
        started = time.perf_counter()

        # capture runs the forward eagerly and stores K/V, so aim it at the dummy page as replay does for padded rows; slot 0 is a real page
        dummy_loc = int(get_global_ctx().page_table[self.dummy_req.table_idx, 0])
        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs, self.device, dummy_loc, mrope=self.mrope, rows_per_req=self.rows_per_req, loop=self._looped
        )
        self._reset_moe_offload_cache()

        pbar = tqdm(
            [(bs, T) for bs in sorted(self.graph_bs_list, reverse=True) for T in reversed(self.loop_passes)],
            desc="Preparing for capturing CUDA graphs...",
            unit="batch",
            disable=not get_tp_info().is_primary(),  # disable for non-primary ranks
        )
        pool = self.graph_pool
        for bs, T in pbar:
            free_memory = get_free_memory(self.device)
            passes = f" | passes = {T}" if self._looped else ""
            pbar.desc = f"Capturing graphs: bs = {bs:<3}{passes} | avail_mem = {mem_GB(free_memory)}"
            pbar.refresh()
            graph = torch.cuda.CUDAGraph()
            batch = Batch(reqs=[self.dummy_req] * bs, phase=self.phase, rows_per_req=self.rows_per_req)
            batch.padded_reqs = batch.reqs
            batch.loop_passes = T
            if self.batch_hook is not None:
                self.batch_hook(batch)
            self.attn_backend.prepare_for_capture(batch)
            if T > 1:
                self.buffer.loop_rows.fill_(T)
            self.buffer.set_batch(batch)
            if self.linear_backend is not None:
                self.linear_backend.prepare_for_capture(batch)
            with get_global_ctx().forward_batch(batch, **self.ctx_override):
                self._store_output(bs, self.forward())
                # Keep the offload cache warmed for capture. Resetting here forces
                # CUDA graph capture to replay cold-cache expert copies.
                with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                    self._store_output(bs, self.forward())
                _upload_graph(graph, self.stream)
                self._reset_moe_offload_cache()
            if pool is None:
                pool = graph.pool()  # reuse cuda graph handle to reduce memory
            if T == 1:
                self.graph_map[bs] = graph
            else:
                self.loop_graphs[(bs, T)] = graph
        self.graph_pool = pool

        if self.verify_depths:
            pool = self._capture_verify_graphs(pool)
            if self._chain_depth():
                self._capture_chain_graph(pool)

        self._reset_moe_offload_cache()
        free_memory = get_free_memory(self.device)
        logger.info_rank0(
            f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)} ({time.perf_counter() - started:.1f} s)"
        )

    @property
    def _looped(self) -> bool:
        return len(self.loop_passes) > 1

    def _capture_verify_graphs(self, pool):
        """Verifies of ``B`` = 1..verify_max_reqs requests at each draft depth, each a decode batch of ``(1 + depth) * B``
        step-major rows (returns the graph pool).

        Its rows are decode rows and the GDN, PLE and QSA ops step through them with their decode kernels, so it
        captures like a decode step. The scheduler gives the request at batch position ``i`` the snapshot slots
        ``spec_slot(i * K + s)`` on every verify, so they are baked in; the live slots, store rows and attention
        addressing come from the static buffers."""
        K = max(self.verify_depths)
        widest = self.verify_max_reqs
        rows_max = (K + 1) * widest
        # capture writes K/V of every row to the dummy request's page, as the decode capture does (upstream 340db81e)
        dummy_loc = int(get_global_ctx().page_table[self.dummy_req.table_idx, 0])
        self.vbuffer = GraphCaptureBuffer.init(rows_max, self.device, dummy_loc, mrope=self.mrope, loop=self._looped)
        self.v_logits = None
        store_rows = [self.mtp.store_index(self.dummy_req.table_idx, s) for s in range(K + 1) for _ in range(widest)]
        self.v_store_idx = torch.tensor(store_rows, dtype=torch.int64, device=self.device)
        linear_pool = get_global_ctx().linear_state_pool
        self.v_snap_slots = (
            {
                b: [torch.tensor([linear_pool.spec_slot(i * K + s) for i in range(b)], dtype=torch.int64, device=self.device)
                    for s in range(K)]
                for b in range(1, widest + 1)
            }
            if linear_pool is not None else None
        )
        from freetoken.scheduler.scheduler import spec_depth_cap

        captured = []
        for b in range(widest, 0, -1):
            for k, T in [(k, T) for k in sorted(self.verify_depths, reverse=True) for T in reversed(self.loop_passes)]:
                # FREETOKEN_SPEC_DEPTH_BY_BATCH: the scheduler never verifies b requests deeper than its cap, and the MoE
                # pools are only sized for the largest verify it allows (engine._clamp_decode_batch_to_pools)
                if k > spec_depth_cap(b, ENV.SPEC_DEPTH_BY_BATCH.value, k):
                    continue
                captured.append((b, k) if T == 1 else (b, k, T))
                rows = (k + 1) * b
                batch = Batch(reqs=[VerifyRow(self.dummy_req, s) for s in range(k + 1) for _ in range(b)], phase="decode")
                batch.padded_reqs = batch.reqs
                batch.loop_passes = T
                snap_slots = self.v_snap_slots[b][:k] if self.v_snap_slots is not None else None
                batch.spec = SpecVerify(reqs=[self.dummy_req] * b, k=k, first_drafts=[0] * b, snap_slots=snap_slots)
                batch.capture_hidden = True
                batch.mtp_plan = MtpPlan(store_idx=self.v_store_idx[:rows])
                self.attn_backend.prepare_for_capture(batch)
                if T > 1:
                    self.vbuffer.loop_rows.fill_(T)
                self.vbuffer.set_batch(batch)
                if self.linear_backend is not None:
                    self.linear_backend.prepare_for_capture(batch)
                forward, tail = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with get_global_ctx().forward_batch(batch):
                    out = self.forward()
                    if self.v_logits is None:
                        # the widest, deepest verify is captured first, so its logits size the buffer
                        self.v_logits = torch.empty(rows_max, out.shape[-1], dtype=torch.float32, device=self.device)
                    logits = self.v_logits[:rows]
                    logits[:] = out
                    self.verify_tail(batch, logits)
                    with torch.cuda.graph(forward, pool=pool, stream=self.stream):
                        logits[:] = self.forward()
                    _upload_graph(forward, self.stream)
                    if pool is None:
                        pool = forward.pool()
                    hidden = batch.hidden_states
                    with torch.cuda.graph(tail, pool=pool, stream=self.stream):
                        tail_out = self.verify_tail(batch, logits)
                    _upload_graph(tail, self.stream)
                    self._reset_moe_offload_cache()
                if T == 1:
                    self.verify_graphs[(b, k)] = VerifyGraph(forward, tail, hidden, tail_out)
                else:
                    self.loop_verify_graphs[(b, k, T)] = VerifyGraph(forward, tail, hidden, tail_out)
        looped = sorted(c for c in captured if len(c) == 3)
        logger.info_rank0(
            f"Captured MTP verify graphs (requests, depth): {sorted(c for c in captured if len(c) == 2)}"
            + (f"; looped (requests, depth, passes): {looped}" if looped else "")
        )
        return pool

    def _chain_depth(self) -> int:
        """Chained drafts a verify can take at most (0 when there is no chain to capture)."""
        return max(self.verify_depths, default=1) - 1 if self.mtp is not None else 0

    def _capture_chain_graph(self, pool) -> None:
        """One chained draft step of ``B`` = 1..verify_max_reqs requests, replayed once per chained draft.

        The step feeds its state and tokens back into its own inputs and appends its drafts (and confidence) at a
        device counter, so the host only restages the step's positions and attention addressing."""
        from freetoken.speculative.accept import tracks_confidence

        mtp, with_conf = self.mtp, tracks_confidence()
        steps = self._chain_depth()
        for b in range(self.verify_max_reqs, 0, -1):
            c = ChainGraph(
                graph=torch.cuda.CUDAGraph(),
                buffer=GraphCaptureBuffer.init(b, self.device, int(get_global_ctx().page_table[self.dummy_req.table_idx, 0]), mrope=self.mrope),
                state=torch.zeros(b, mtp.store.shape[-1], dtype=mtp.store.dtype, device=self.device),
                drafts=torch.zeros(steps, b, dtype=torch.int32, device=self.device),
                conf=torch.zeros(steps, b, dtype=torch.float32, device=self.device),
                next=torch.zeros(1, dtype=torch.int64, device=self.device),
            )
            batch = Batch(reqs=[VerifyRow(self.dummy_req, 0)] * b, phase="decode")
            batch.padded_reqs = batch.reqs
            self.attn_backend.prepare_for_capture(batch)
            c.buffer.set_batch(batch)
            if self.linear_backend is not None:
                self.linear_backend.prepare_for_capture(batch)
            token = c.buffer.input_ids

            def step(c=c, token=token, b=b) -> None:
                state, drafted, conf = mtp.chain_step(c.state, token, with_conf)
                c.state.copy_(state)
                token.copy_(drafted)
                c.drafts.index_copy_(0, c.next, drafted.view(1, b))
                if conf is not None:
                    c.conf.index_copy_(0, c.next, conf.view(1, b).float())
                c.next += 1

            with get_global_ctx().forward_batch(batch):
                step()
                # a head has no trunk layer to rebuild the per-forward plans, so the warmup's would be baked into the graph
                self.attn_backend.prepare_for_capture(batch)
                with torch.cuda.graph(c.graph, pool=pool, stream=self.stream):
                    step()
                _upload_graph(c.graph, self.stream)
            c.next.zero_()
            self.chain_graphs[b] = c
            self._reset_moe_offload_cache()
        logger.info_rank0(f"Captured the MTP chained draft step ({steps} per chain at most, 1..{self.verify_max_reqs} requests)")

    def can_replay_chain(self, spec: SpecVerify) -> bool:
        return spec.num_reqs in self.chain_graphs

    def begin_chain(self, state: torch.Tensor, token: torch.Tensor) -> None:
        """Load the first chained step's head states and the first drafts (one row per request)."""
        c = self.chain_graphs[state.shape[0]]
        c.state.copy_(state)
        c.buffer.input_ids.copy_(token)
        c.next.zero_()
        c.done = 0

    def replay_chain_step(self, step: Batch) -> torch.Tensor | None:
        """Run the next chained step on ``step`` (a decode batch of one row per request with its attention metadata);
        returns its confidence per request when a min-p mode (FREETOKEN_SPEC_DRAFT_MIN_P, FREETOKEN_SPEC_LAST_MIN_P)
        tracks it."""
        c = self.chain_graphs[step.size]
        buf = c.buffer
        buf.positions.copy_(step.positions)
        buf.out_loc.copy_(step.out_loc)
        if buf.mrope_positions is not None:
            buf.mrope_positions.copy_(step.mrope_positions)
        self.attn_backend.prepare_for_replay(step)
        c.graph.replay()
        c.done += 1
        from freetoken.speculative.accept import tracks_confidence

        return c.conf[c.done - 1] if tracks_confidence() else None

    def finish_chain(self, token_pool: torch.Tensor, reqs: Sequence[Req], tbl: torch.Tensor, steps: int) -> torch.Tensor:
        """Put the chain's drafts in the token pool where the verify reads them (request ``i`` at
        ``cached_len + 2 ..``, table row ``tbl[i]``); returns them as ``[B, steps]``."""
        c = self.chain_graphs[len(reqs)]
        drafts = c.drafts[:steps].t()  # [B, steps]
        if len(reqs) == 1:
            r = reqs[0]
            token_pool[r.table_idx, r.cached_len + 2 : r.cached_len + 2 + steps] = drafts[0]
        else:
            start = torch.tensor([r.cached_len + 2 for r in reqs], dtype=torch.int64, pin_memory=True).to(
                self.device, non_blocking=True
            )
            cols = start.view(-1, 1) + torch.arange(steps, device=self.device).view(1, -1)
            token_pool[tbl.view(-1, 1), cols] = drafts.to(token_pool.dtype)
        return drafts.contiguous()

    def _verify_graph(self, batch: Batch) -> VerifyGraph | None:
        spec, T = batch.spec, batch.loop_passes
        if T == 1:
            return self.verify_graphs.get((spec.num_reqs, spec.k))
        return self.loop_verify_graphs.get((spec.num_reqs, spec.k, T))

    def can_replay_verify(self, batch: Batch) -> bool:
        """A verify of a captured request count, depth and core pass count."""
        spec = batch.spec
        return spec is not None and spec.step is None and self._verify_graph(batch) is not None

    def replay_verify(self, batch: Batch, with_tail: bool) -> tuple[torch.Tensor, tuple | None]:
        """Replay the verify's graph: (logits of its rows, the tail's (tokens, drafts, confidence) or None).

        ``batch.hidden_states`` is the graph's LM-head input for an eager tail."""
        assert self.can_replay_verify(batch)
        graph = self._verify_graph(batch)
        rows = batch.padded_size
        if _STEP_TIMING:
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        self.vbuffer.copy_from(batch)
        self.v_store_idx[:rows].copy_(batch.mtp_plan.store_idx)
        self.attn_backend.prepare_for_replay(batch)
        if self.linear_backend is not None:
            self.linear_backend.prepare_for_replay(batch)
        graph.forward.replay()
        self._note_step()
        batch.hidden_states = graph.hidden
        if with_tail:
            graph.tail.replay()
            batch.draft_conf = graph.tail_out[2]
        if _STEP_TIMING:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            self._time_step(start_event, end_event)
        return (self.v_logits[:rows], graph.tail_out) if with_tail else (self.v_logits[:rows], None)

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        # the MTP draft head reads every row's hidden state after the forward, outside any graph
        if getattr(batch, "capture_hidden", False) or getattr(batch, "spec", None) is not None:
            return False
        if batch.loop_passes not in self.loop_passes:
            return False
        return (
            batch.phase == self.phase
            and batch.rows_per_req == self.rows_per_req
            and batch.size <= self.max_graph_bs
        )

    def _time_step(self, start_event, end_event) -> None:
        """FT_STEP_TIMING=N: every N decode replays log the GPU time per step and the GPU idle time between steps (the host's share, read from event
        timestamps so it is not distorted by a profiler), and how far apart the host launched them."""
        import time

        self._step_events.append((start_event, end_event, time.perf_counter()))
        if len(self._step_events) <= _STEP_TIMING:
            return
        ev = self._step_events
        self._step_events = []
        ev[-1][1].synchronize()
        gpu = [a.elapsed_time(b) for a, b, _ in ev]
        idle = [ev[i][1].elapsed_time(ev[i + 1][0]) for i in range(len(ev) - 1)]
        launch = [(ev[i + 1][2] - ev[i][2]) * 1000 for i in range(len(ev) - 1)]
        mean = lambda xs: sum(xs) / len(xs)
        logger.info(
            f"STEP_TIMING steps={len(ev)} gpu {mean(gpu):.2f} ms/step, idle between steps {mean(idle):.2f} ms (max {max(idle):.2f}), "
            f"host launch interval {mean(launch):.2f} ms"
        )

    def replay(self, batch: Batch) -> Any:
        assert self.can_use_cuda_graph(batch) and self._out is not None
        if _STEP_TIMING:
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        self.buffer.copy_from(batch)
        padded = batch.padded_size
        g = self.graph_map[padded] if batch.loop_passes == 1 else self.loop_graphs[(padded, batch.loop_passes)]
        self.attn_backend.prepare_for_replay(batch)
        if self.linear_backend is not None:
            self.linear_backend.prepare_for_replay(batch)
        g.replay()
        if _STEP_TIMING:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            self._time_step(start_event, end_event)
        self._note_step()
        outs = tuple(
            buf[: rows // padded * batch.size] for buf, rows in zip(self._out, self._out_rows[padded], strict=True)
        )
        return outs if self._out_is_tuple else outs[0]

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (  # choose the first available batch size
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    # NOTE: This must be called before freeing NCCL resources to prevent program hang
    def destroy_cuda_graphs(self) -> None:
        # Drop the CUDAGraph objects (and the shared mempool they hold) AND the static
        # GraphCaptureBuffer tensors (input/out_loc/positions/...) and the output buffers (_out).
        # Dropping the references is the load-bearing step; without it a runtime rebuild's
        # free-before-alloc cannot reclaim this GPU memory. empty_cache() is left to the
        # caller / next capture (GraphRunner._capture_graphs already runs it).
        self.graph_map = {}
        self.loop_graphs = {}
        self.buffer = None
        self._out = None
        self.verify_graphs = {}
        self.loop_verify_graphs = {}
        self.vbuffer = self.cbuffer = None
        self.v_logits = None
        self.v_snap_slots = None
        self.chain_graphs = {}
        gc.collect()
