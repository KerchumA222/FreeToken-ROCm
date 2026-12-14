from __future__ import annotations

import os
import time

from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias

import torch
from freetoken.core import Batch, MtpPlan, Req, SpecVerify, VerifyRow
from freetoken.env import ENV
from freetoken.speculative.accept import tracks_confidence
from freetoken.gpu_select import gpu_identity
from freetoken.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    CacheRebuildBackendMsg,
    CacheRebuildResultMsg,
    DetokenizeMsg,
    ErrorReplyMsg,
    ExitMsg,
    FlushCacheBackendMsg,
    FlushCacheResultMsg,
    PromptAdmittedMsg,
    UserMsg,
)
from freetoken.utils import (
    init_logger,
    load_eos_token_ids,
    load_tokenizer,
    load_toolcall_anchor_id,
)

from .cache import CacheManager
from .config import SchedulerConfig
from freetoken.engine.config import in_tree_mtp as _in_tree_mtp
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .mm import cut_image_spans, plan_mm_batch
from .prefill import ChunkedReq, PrefillManager
from .repetition import output_repeats
from .status import SchedulerStatusReporter
from .table import TableManager

if TYPE_CHECKING:
    from freetoken.engine import BatchSamplingArgs, ForwardOutput
    from freetoken.engine.spec_protocol import SpecRuntime


logger = init_logger(__name__)
_LOOP_TIMING = int(os.environ.get("FT_LOOP_TIMING", "0") or 0)  # log where the overlap loop's time goes every N iterations

Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]

# Seconds between reads of the reserved GPU memory for the replies' status field.
GPU_MEM_REFRESH_INTERVAL = 1.0


def _gib(n_bytes: int) -> str:
    return f"{n_bytes / (1 << 30):.2f} GiB"


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: Indice2D | None  # (req_mapping, seq_lens or -1); None on verify, whose drain writes the pending token


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from freetoken.engine import Engine

        self.engine = Engine(config)

        # use another stream to overlap metadata processing with computation
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)
        # sent on the readiness ack for /v1/stats gpus; a list so TP can add one entry per rank
        self.gpus = [gpu_identity(self.device.index)] if self.device.type == "cuda" else []

        # initialize other managers
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)
        self.spec: SpecRuntime | None = self.engine.spec
        # ONE cache manager for every model (ShadowRadix layering): the shared page table is the
        # virtual full-token coordinate; model-specific tiers ride the plug-ins -- DSV4's
        # window/cmp/idx shadows via swa_pool, Gemma's swa via swa_pool, GDN state via
        # linear_state_pool. No model supplies its own manager.
        self.cache_manager = CacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type,
            linear_state_pool=self.engine.linear_state_pool,
            swa_pool=self.engine.kv_cache,
            sliding_window_size=next(
                (g.sliding_window for g in config.model_config.kv_cache_group_specs() if g.is_swa),
                None,
            ) or getattr(self.engine.kv_cache, "sliding_window_size", None),
            prefix_replay_tokens=(self.engine.dflash.context_window if self.engine.dflash is not None else None),
            radix_lookahead=(self.spec is not None and self.spec.radix_lookahead)
            or (bool(os.getenv("FT_DURABLE_PREFIX_DIR")) and _in_tree_mtp(config)),
        )
        if os.getenv("FT_DURABLE_PREFIX_DIR"):
            from freetoken.kvcache.durable_prefix import open_durable_prefixes

            self.cache_manager.durable_prefixes = open_durable_prefixes(self.engine, self.cache_manager, config)
        token_headroom = config.decode_rows_per_req - 1
        self.decode_manager = DecodeManager(config.page_size, token_headroom=token_headroom)
        self._bidirectional_mm = any(getattr(g, "bidirectional_mm_blocks", False) for g in config.model_config.attention_groups)
        self.prefill_manager = PrefillManager(
            self.cache_manager,
            self.table_manager,
            self.decode_manager,
            encoder_cache=self.engine.encoder_cache,
            keep_images_whole=self._bidirectional_mm,
            token_headroom=token_headroom,
        )

        # some alias for easy access
        self.finished_reqs: Set[Req] = set()
        # Abort acknowledgements are a terminal accounting barrier. Queue them while processing
        # inbound control messages, then flush only AFTER _process_last_data publishes any
        # sampled replies from the prior overlapped forward.
        self._pending_abort_acks: Set[int] = set()
        # With multiple tokenizer workers, an AbortBackendMsg and its earlier UserMsg can arrive
        # through different PUSH producers and be observed out of order. Preserve a bounded
        # tombstone so an abort-before-admission request can never be resurrected after its
        # terminal accounting acknowledgement has already been published.
        self._abort_tombstones: dict[int, None] = {}
        # The launched-but-not-yet-drained batch (overlap): set at the top of each overlap_loop
        # iteration so the abort handler can tell whether a request's forward is still in flight
        # (mark it, defer the free to _process_last_data) or not (free immediately). Stays None
        # in normal_loop, where a batch launches and drains within one iteration.
        self._last_data: ForwardData | None = None
        self._loop_acc = [0.0] * 6  # FT_LOOP_TIMING sums
        self._loop_wait = 0.0
        self._loop_pick = self._loop_prepare = 0.0
        self._loop_marks: dict[str, float] = {}
        # A received-but-not-yet-executed runtime cache rebuild (CacheRebuildBackendMsg),
        # run at the next idle safe point in overlap_loop. None when no rebuild is pending.
        self._pending_rebuild: CacheRebuildBackendMsg | None = None
        # A /v1/cache/flush waiting for the idle safe point, with its time.monotonic() deadline.
        self._pending_flush: Tuple[FlushCacheBackendMsg, float] | None = None
        self.tokenizer = load_tokenizer(config.model_path)
        self.eos_token_ids = load_eos_token_ids(config.model_path, self.tokenizer)
        self.toolcall_anchor_id = None
        if config.special_token_ckpt and (
            self.cache_manager.is_hybrid or self.cache_manager.is_swa
        ):
            from freetoken.server.function_call_parser import toolcall_opener_for

            self.toolcall_anchor_id = load_toolcall_anchor_id(
                self.tokenizer,
                toolcall_opener_for(getattr(config, "tool_call_parser", "")),
            )
        self.token_pool = self.table_manager.token_pool
        from freetoken.engine.choice import ChoiceConstraints

        self.engine.sampler.choices = ChoiceConstraints(self.eos_token_ids, self.device)
        if ENV.THINKING_BUDGET.value > 0:
            from freetoken.engine.think_budget import ThinkBudget

            tb = ThinkBudget.from_tokenizer(
                self.tokenizer, ENV.THINKING_BUDGET.value, ENV.THINKING_BUDGET_RAMP.value, ENV.THINKING_BUDGET_BIAS.value
            )
            if tb is None:
                logger.warning("FREETOKEN_THINKING_BUDGET: the vocabulary has no single <think>/</think> tokens; no budget")
            else:
                self.engine.sampler.think_budget = tb
                logger.info(f"FREETOKEN_THINKING_BUDGET: {tb.budget} tokens, pressure on </think> from {tb.ramp:.0%} up to +{tb.max_bias:g}")
        # Floor the prefill chunk by the cache manager's cap (DSV4: ~half the window pool) so a
        # sliding-window cache chunks long prompts and frees out-of-window pages between chunks
        # instead of OOMing _alloc_window on a prompt longer than the window pool.
        _chunk_cap = self.cache_manager.prefill_chunk_budget
        self.prefill_budget = (
            min(config.max_extend_tokens, _chunk_cap) if _chunk_cap else config.max_extend_tokens
        )
        # ...and by what the engine measured fits its activation headroom (FT_PREFILL_FIT)
        if getattr(self.engine, "prefill_chunk_cap", None):
            self.prefill_budget = min(self.prefill_budget, self.engine.prefill_chunk_cap)
        self.config = config
        self.gpu_mem_reserved = 0
        self.gpu_mem_read_at = float("-inf")
        self._model_is_mrope = config.model_config.model_is_mrope
        self._warned_cut_image = False
        moe_cache = getattr(self.engine, "moe_offload_cache", None)
        self.status_reporter = SchedulerStatusReporter(
            log=logger.info_rank0,
            decode_log_interval=config.decode_log_interval,
            moe_stats=self._moe_stats_line if config.moe_collect_stats and moe_cache is not None else None,
        )
        # MTP speculative decoding (--speculative-algorithm mtp); None when off
        self._mtp = getattr(self.engine, "mtp", None)
        self._dflash = getattr(self.engine, "dflash", None)
        self.spec_stats = {"rounds": 0, "drafted": 0, "accepted": 0}
        self._log_spec_bench = os.getenv("FT_SPEC_BENCH_COUNTERS") == "1"
        if self._mtp is not None:
            # a chunk's last row needs the next prompt token for the draft head
            self.prefill_manager.write_next_token = True

        # Initialize the I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)
        # internal one-token requests that save durable prefixes; their replies never reach the frontend
        self._internal_uids: Set[int] = set()
        self._next_internal_uid = _INTERNAL_UID_BASE
        if self.cache_manager.durable_prefixes is not None:
            send = self.send_result

            def send_result(reply, _send=send):
                if self._internal_uids:
                    reply = [m for m in reply if getattr(m, "uid", None) not in self._internal_uids]
                _send(reply)

            self.send_result = send_result

    def _durable(self):
        return getattr(getattr(self, "cache_manager", None), "durable_prefixes", None)

    def _submit_durable_prefix(self) -> None:
        """At idle, start the next internal request that saves a durable prefix to disk."""
        durable = self._durable()
        if durable is None or not durable.pending or self.prefill_manager.runnable or self.decode_manager.runnable:
            return
        ids = durable.take_pending()
        if ids is None:
            return
        uid = self._next_internal_uid
        self._next_internal_uid += 1
        self._internal_uids.add(uid)
        from freetoken.core import SamplingParams

        self.prefill_manager.add_one_req(
            UserMsg(uid=uid, input_ids=ids, sampling_params=SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))
        )

    def _durable_pending(self) -> bool:
        durable = self._durable()
        return durable is not None and bool(durable.pending)

    def _moe_stats_line(self) -> str | None:
        # on the engine stream, so the read and the zeroing fall between decode replays
        with torch.cuda.stream(self.engine.stream):
            return self.engine.moe_offload_cache.decode_stats_line()

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()

    @torch.inference_mode()
    def rebuild_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        num_pages: int | None = None,
        num_mamba_slots: int | None = None,
        num_swa_pages: int | None = None,
    ) -> None:
        """Idle-only runtime cache rebuild: resize the MoE slot cache, KV pages, GDN (mamba) state
        pool, and/or the window pool (num_swa_pages), re-capture CUDA graphs, and re-thread the
        page managers (clearing the prefix cache on a KV/mamba/window resize). The caller MUST
        guarantee the scheduler is idle — no pending prefill, no running decode, no in-flight
        finished requests. All TP ranks must call this with identical arguments.
        """
        assert not self.prefill_manager.runnable, "rebuild requires no pending prefill"
        assert not self.decode_manager.runnable, "rebuild requires no running decode"
        torch.cuda.synchronize(self.device)
        if self.config.tp_info.size > 1:
            self.sync_all_ranks()
        self.engine.rebuild_runtime_cache(
            moe_cache_size=moe_cache_size, num_pages=num_pages, num_mamba_slots=num_mamba_slots,
            num_swa_pages=num_swa_pages,
        )
        if num_pages is not None or num_mamba_slots is not None or num_swa_pages is not None:
            # Any of these resizes invalidates the prefix cache: a KV resize leaves stale page
            # indices, a mamba resize leaves stale GDN-snapshot slot ids, and a window-pool resize
            # (num_swa_pages) reallocates the SWA/window token pool, leaving stale slot ids in the
            # radix tree. Rebuild the prefix cache + reclaim the resized free-lists.
            self.cache_manager.rebuild(self.engine.num_pages, self.engine.page_table)
            if num_pages is not None:
                # token_pool is sized to the page table; only a KV-page resize reallocates it.
                # A mamba-only rebuild leaves the page table untouched, so skip this (else it
                # needlessly reallocates + zeros the whole GPU token_pool every mamba resize).
                self.table_manager.rebuild(self.engine.page_table)
                self.token_pool = self.table_manager.token_pool
            self.cache_manager.check_integrity()
        # The prefill chunk cap tracks the CURRENT window-pool size (DSV4); a rebuild that
        # shrank the pool must shrink the cap too, or the next long prompt is chunked against
        # the stale budget and crashes _alloc_window.
        _chunk_cap = self.cache_manager.prefill_chunk_budget
        self.prefill_budget = (
            min(self.config.max_extend_tokens, _chunk_cap)
            if _chunk_cap else self.config.max_extend_tokens
        )
        if getattr(self.engine, "prefill_chunk_cap", None):
            self.prefill_budget = min(self.prefill_budget, self.engine.prefill_chunk_cap)
        if self.config.tp_info.size > 1:
            self.sync_all_ranks()

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.

        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.
        """
        # Expose the un-drained batch to _process_one_msg (abort in-flight check). Assigning
        # before the message loop is what makes the check airtight: the batch launched later
        # this iteration can only be probed by messages of the NEXT iteration, which sees it here.
        self._last_data = last_data
        if _LOOP_TIMING:
            t_loop = time.perf_counter()
        blocking = not (
            last_data is not None  # don't block if we have a batch to be processed
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
            or self._pending_rebuild is not None  # a queued rebuild to drain toward + execute
            or self._pending_flush is not None  # a deferred flush to run at idle or time out
            or self._durable_pending()  # a durable prefix to save at idle
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        # Execute a queued cache rebuild once the scheduler is fully idle (the safe point):
        # no last batch to process, no pending prefill, no running decode. finished_reqs is
        # NOT a gate — those requests are already freed (no live GPU/page resources).
        if self._pending_rebuild is not None and last_data is None and not (
            self.prefill_manager.runnable or self.decode_manager.runnable
        ):
            self._execute_pending_rebuild()
        self._check_pending_flush()
        if last_data is None and self._pending_rebuild is None and self._pending_flush is None:
            self._submit_durable_prefix()

        # Order this iteration's host->device token_pool copies (issued on ``self.stream``
        # during scheduling) after the previous batch's sampled-token writes (issued on the
        # engine stream in ``_forward``). Without this, a request that reuses a just-freed
        # table_idx can have its freshly copied prompt clobbered by the prior occupant's
        # still-pending output write -- corrupting tokens (e.g. dropping an image
        # placeholder, which the multimodal merge then rejects).
        self.stream.wait_stream(self.engine.stream)
        if _LOOP_TIMING:
            t_msgs = time.perf_counter()
        forward_input = self._schedule_next_batch()
        if _LOOP_TIMING:
            t_sched = time.perf_counter()
        ongoing_data = None
        if forward_input is not None:
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                # COW-restore GDN snapshots for prefix hits ON THE ENGINE STREAM, after the
                # cross-stream wait and before the forward reads the live slot (program order
                # vs the prior batch's snapshot writes). Doing this on self.stream would race.
                self._restore_linear_states(forward_input.batch)
                ongoing_data = (forward_input, self._forward(forward_input))
        if _LOOP_TIMING:
            t_fwd = time.perf_counter()

        # The drain issues GPU-visible writes to state the batch just launched still reads: the
        # page-table re-point and, for the paged-SWA pools, the full->swa (DSV4: full->window)
        # sentinel scatter. DSV4 stages the page table at replay time and translates
        # full_to_window INSIDE the captured graph, so an unordered drain can redirect an
        # in-flight forward. copy_done only covers batch N; order against N+1 explicitly.
        self.stream.wait_stream(self.engine.stream)
        self._process_last_data(last_data)
        self._flush_abort_acks()
        if _LOOP_TIMING and forward_input is not None and last_data is not None:
            t_end = time.perf_counter()
            acc = self._loop_acc
            for i, v in enumerate((t_msgs - t_loop, t_sched - t_msgs, t_fwd - t_sched, t_end - t_fwd, t_end - t_loop)):
                acc[i] += v
            acc[5] += 1
            if acc[5] >= _LOOP_TIMING:
                n = acc[5]
                logger.info(
                    f"LOOP_TIMING n={n} per iteration: messages {acc[0] / n * 1e3:.2f} ms, schedule {acc[1] / n * 1e3:.2f} ms, "
                    f"forward launch {acc[2] / n * 1e3:.2f} ms, drain last batch {acc[3] / n * 1e3:.2f} ms, total {acc[4] / n * 1e3:.2f} ms "
                    f"(prepare by part, ms/iter: " + ", ".join(f"{k} {v / n * 1e3:.2f}" for k, v in self._loop_marks.items()) + ")"
                )
                self._loop_acc = [0.0] * 6
                self._loop_marks = {}
        return ongoing_data

    def normal_loop(self) -> None:
        if _LOOP_TIMING:
            t_loop = time.perf_counter()
        blocking = not (
            self.prefill_manager.runnable
            or self.decode_manager.runnable
            or self._pending_rebuild is not None  # a queued rebuild to execute at idle
            or self._pending_flush is not None  # a deferred flush to run at idle or time out
            or self._durable_pending()  # a durable prefix to save at idle
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        # Non-overlap mode has no last_data to drain; execute a queued rebuild as soon as
        # the scheduler is idle (no pending prefill / running decode). Without this, a
        # rebuild in DISABLE_OVERLAP_SCHEDULING mode stays pending until the HTTP timeout.
        if self._pending_rebuild is not None and not (
            self.prefill_manager.runnable or self.decode_manager.runnable
        ):
            self._execute_pending_rebuild()
        self._check_pending_flush()
        if self._pending_rebuild is None and self._pending_flush is None:
            self._submit_durable_prefix()

        if _LOOP_TIMING:
            t_msgs = time.perf_counter()
        forward_input = self._schedule_next_batch()
        if _LOOP_TIMING:
            t_sched = time.perf_counter()
        ongoing_data = None
        if forward_input is not None:
            # already inside engine_stream_ctx (run_forever); restore on the engine stream
            self._restore_linear_states(forward_input.batch)
            ongoing_data = (forward_input, self._forward(forward_input))
        if _LOOP_TIMING:
            t_fwd = time.perf_counter()

        self._process_last_data(ongoing_data)
        self._flush_abort_acks()
        if _LOOP_TIMING and forward_input is not None:
            t_end = time.perf_counter()
            acc = self._loop_acc
            # the GPU is idle from the end of one forward to the launch of the next: drain + messages + schedule + launch
            for i, v in enumerate((t_msgs - t_loop, t_sched - t_msgs, t_fwd - t_sched, self._loop_wait, t_end - t_fwd - self._loop_wait)):
                acc[i] += v
            acc[5] += 1
            if acc[5] >= _LOOP_TIMING:
                n = acc[5]
                logger.info(
                    f"LOOP_TIMING (no overlap) n={n} per iteration: messages {acc[0] / n * 1e3:.2f} ms, schedule {acc[1] / n * 1e3:.2f} ms, "
                    f"forward launch {acc[2] / n * 1e3:.2f} ms, wait for the step {acc[3] / n * 1e3:.2f} ms, drain {acc[4] / n * 1e3:.2f} ms "
                    f"(prepare by part, ms/iter: " + ", ".join(f"{k} {v / n * 1e3:.2f}" for k, v in self._loop_marks.items()) + ")"
                )
                self._loop_acc = [0.0] * 6
                self._loop_marks = {}

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        # DSV4 (owned-KV) decode reads its per-token window/cmp/idx slot maps off the attention
        # backend's per-batch SNAPSHOT (staged in prepare_for_replay right before the replay, on
        # the same stream, like the generic out_loc copy_from), not the live slot maps -- so the
        # next batch's allocate_paged cannot corrupt the in-flight graph replay. DSV4 overlaps.
        if (self._mtp is not None or self._dflash is not None) and not ENV.DISABLE_OVERLAP_SCHEDULING:
            logger.info_rank0("speculative decoding: scheduling without overlap so drafts use the committed target state")
        if ENV.DISABLE_OVERLAP_SCHEDULING or self.spec is not None or self._mtp is not None or self._dflash is not None:
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                while True:
                    self.normal_loop()
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)

    def shutdown(self) -> None:
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()

    def _process_last_data(self, last_data: ForwardData | None) -> None:
        if last_data is None:
            return

        batch, output = last_data[0].batch, last_data[1]
        _, next_tokens_cpu, copy_done = output[:3]
        if _LOOP_TIMING:
            t_wait = time.perf_counter()
        copy_done.synchronize()
        if _LOOP_TIMING:
            self._loop_wait = time.perf_counter() - t_wait
        self.engine.raise_if_admission_failed()
        draft_tokens_cpu = getattr(output, "draft_tokens_cpu", None)
        spec = getattr(batch, "spec", None)
        # tokens are on the host from here: the per-request timings' token stamps
        now = time.perf_counter()
        reply: List[DetokenizeMsg] = []
        new_finished_reqs: Set[Req] = set()
        generated = None
        with self.cache_manager.lazy_free_region():
            if batch.phase == "verify":
                generated = self._drain_verify(batch, output, reply, new_finished_reqs)
            else:
                # an MTP verify (batch.spec) lists VerifyRow rows; its requests are committed once each
                reqs = spec.reqs if spec is not None else batch.reqs
                for i, req in enumerate(reqs):
                    if isinstance(req, ChunkedReq):
                        # Don't cache intermediate chunks; the full prompt is cached once when the
                        # final chunk is processed. Caching here snapshots a handle the next chunk
                        # already copied (overlap), so cache_req double-frees the prior chunk.
                        if req.aborted:
                            # Aborted mid-chunked-prefill while this chunk was in flight: the abort
                            # popped the pending continuation (no next chunk launches), and this
                            # drain point frees the chunk's pages/slots exactly once.
                            self._free_req_resources(req)
                        continue
                    if req.aborted:
                        # Aborted while this final-chunk prefill / decode step was in flight: free
                        # here (the forward is drained) and finish the request. No DetokenizeMsg --
                        # the abort ack flushed after this method stays the uid's terminal reply.
                        self.decode_manager.remove_req(req)
                        self._free_req_resources(req)
                        new_finished_reqs.add(req)
                        continue
                    if req in self.finished_reqs:
                        # Overlap scheduling launched one more decode step for a request that
                        # already terminated (filter_reqs keeps it while output budget remains,
                        # and the next batch is scheduled before this drain runs). Its resources
                        # are freed below/already; shipping this token would append past the
                        # client's terminal reply.
                        continue
                    if spec is not None:
                        self._commit_verified(batch, i, req, output, reply, new_finished_reqs)
                        continue
                    msg, _ = self._commit_tokens(req, next_tokens_cpu[i : i + 1])
                    req.stats.stamp_token(now)
                    reply.append(msg)
                    # a timings_per_token request gets the snapshot on every reply, growing
                    if msg.finished or req.sampling_params.timings_per_token:
                        msg.timings = req.stats.finish(req.input_ids.numel() - req.prompt_len)
                    finished = msg.finished
                    if draft_tokens_cpu is not None:
                        req.pending_draft, req.pending_slot = int(draft_tokens_cpu[i]), 0
                        if getattr(output, "draft_conf_cpu", None) is not None:
                            req.pending_conf = float(output.draft_conf_cpu[i])
                    dflash_drafts = getattr(output, "dflash_drafts_cpu", None)
                    if dflash_drafts is not None:
                        req.pending_drafts = [t for t in dflash_drafts[i].tolist() if t >= 0]
                        req.pending_draft = req.pending_drafts[0]
                    elif not finished and getattr(getattr(self, "_dflash", None), "needs_taps", True) is False:
                        self._propose_from_history(req)

                    # NOTE: overlap scheduling may make the request freed twice, skip second free
                    if finished and req not in self.finished_reqs:
                        self.decode_manager.remove_req(req)
                        self._free_req_resources(req)
                        new_finished_reqs.add(req)
                    elif batch.is_prefill and req.table_idx != -1:
                        # for prefill, non-chunk req, cache the prefix.
                        # Polymorphic: the DSV4 naive manager keeps the request's slots (no-op);
                        # the generic manager inserts the prefix into its radix/naive cache.
                        # table_idx == -1 is defense-in-depth: aborts mark in-flight requests
                        # instead of freeing them (handled above), so a freed request should
                        # never reach this commit -- but if a future path frees one early, skip
                        # rather than re-read the freed page-table row (and on hybrid, deref the
                        # None'd GDN ping-pong slots).
                        self.cache_manager.cache_req(req, finished=False)

        self.finished_reqs = new_finished_reqs
        if self._log_spec_bench and any(msg.finished for msg in reply):
            stats = self.spec_stats
            positions = getattr(self, "spec_position_stats", {})
            accepted = "/".join(map(str, positions.get("accepted", ()))) or "-"
            logger.info_rank0(f"SPEC_BENCH {stats['rounds']} {stats['drafted']} {stats['accepted']} {accepted}")
        # Stamp each reply with the post-batch KV page occupancy so the frontend (shell
        # status bar) can show live KV usage without a separate query.
        used, total = self._kv_usage_pages()
        mamba_slots = self._mamba_slot_usage()
        swa_tokens = self._swa_token_usage()
        if reply:
            mem = self._gpu_mem_bytes()
            mamba_used, mamba_total = mamba_slots or (0, 0)
            swa_used, swa_total = swa_tokens or (0, 0)
            for m in reply:
                m.kv_used_pages = used
                m.kv_total_pages = total
                m.mamba_used_slots = mamba_used
                m.mamba_total_slots = mamba_total
                m.swa_used_tokens = swa_used
                m.swa_total_tokens = swa_total
                m.gpu_mem_bytes = mem
        self.status_reporter.report_batch(
            batch,
            running_reqs=len(self.decode_manager.running_reqs),
            queue_reqs=len(self.prefill_manager.pending_list),
            kv_used_pages=used,
            kv_total_pages=total,
            page_size=self.config.page_size,
            mamba_slots=mamba_slots,
            swa_tokens=swa_tokens,
            generated=len(reply) if spec is not None else generated,
        )
        self.send_result(reply)

    def _judge_token(self, req: Req, next_token: int) -> Tuple[bool, str | None, str | None]:
        """(finished, finish_reason, matched_stop) for a token just appended to ``req``; also records
        the tool-call anchor."""
        # EOS / stop-string -> "stop", output budget exhausted -> "length";
        # EOS and stop strings win over length.
        # Overlap can advance device_len one token ahead of this host reply.
        hit_length = req.input_ids.numel() >= req.max_device_len
        hit_eos = (
            not req.sampling_params.ignore_eos and next_token in self.eos_token_ids
        )
        matched_stop = (
            self._match_stop_str(req)
            if not hit_eos and req.sampling_params.stop_strs
            else None
        )
        repeating = output_repeats(req, next_token)
        finished = hit_length or hit_eos or matched_stop is not None or repeating
        finish_reason = (
            ("stop" if (hit_eos or matched_stop is not None) else "repetition" if repeating else "length")
            if finished
            else None
        )
        if (
            next_token == self.toolcall_anchor_id
            and req.toolcall_anchor_len is None
            and not finished
        ):
            req.toolcall_anchor_len = req.input_ids.numel()
        return finished, finish_reason, matched_stop

    def _settle_token(
        self, batch: Batch, req: Req, next_token: int, judged, reply, new_finished_reqs, now: float | None = None,
        completion_n: int | None = None,
    ) -> None:
        """Reply with one committed token, and finish or (prefill) cache the request; the verify
        path's split of the per-token commit in _process_last_data, which it mirrors."""
        finished, finish_reason, matched_stop = judged
        msg = DetokenizeMsg(
            uid=req.uid,
            next_tokens=[next_token],
            finished=finished,
            finish_reason=finish_reason,
            matched_stop=matched_stop,
            stop_strs=req.sampling_params.stop_strs or None,
        )
        # a verify settles its tokens after appending all of them: it passes one step time and each token's own count
        req.stats.stamp_token(time.perf_counter() if now is None else now)
        if finished or req.sampling_params.timings_per_token:
            n = req.input_ids.numel() - req.prompt_len if completion_n is None else completion_n
            msg.timings = req.stats.finish(n)
        reply.append(msg)

        # NOTE: overlap scheduling may make the request freed twice, skip second free
        if finished and req not in self.finished_reqs:
            self.decode_manager.remove_req(req)
            self._free_req_resources(req)
            new_finished_reqs.add(req)
        elif batch.is_prefill and req.table_idx != -1:
            # for prefill, non-chunk req, cache the prefix.
            # Polymorphic: the DSV4 naive manager keeps the request's slots (no-op);
            # the generic manager inserts the prefix into its radix/naive cache.
            # table_idx == -1 is defense-in-depth: aborts mark in-flight requests
            # instead of freeing them (handled above), so a freed request should
            # never reach this commit -- but if a future path frees one early, skip
            # rather than re-read the freed page-table row (and on hybrid, deref the
            # None'd GDN ping-pong slots).
            self.cache_manager.cache_req(req, finished=False)

    def _commit_verified(self, batch: Batch, i: int, req: Req, output, reply, new_finished_reqs) -> None:
        """Commit request ``i`` of a verify: its accepted drafts and the target's token after them.

        The request is rolled back to the committed length before any reply or finish (a finished
        request donates its pages and GDN state to the prefix cache): KV pages past it are freed and
        the GDN state is restored from the snapshot after the last committed row."""
        from freetoken.speculative import committed_tokens

        spec = batch.spec
        k, B = spec.k, spec.num_reqs
        drafts = [spec.first_drafts[i]]
        if k > 1:
            drafts += [int(t) for t in output.chain_tokens_cpu[i]]
        targets = [int(output.next_tokens_cpu[s * B + i]) for s in range(k + 1)]
        tokens = committed_tokens(drafts, targets, force_reject=bool(ENV.SPEC_FORCE_REJECT))
        judged = []
        for token in tokens:
            req.append_host(torch.tensor([token], dtype=req.input_ids.dtype))
            judged.append((token, self._judge_token(req, token)))
            if judged[-1][1][0]:
                break
        m = len(judged)
        self._rollback_verified(req, i, spec, m)
        if self._dflash is not None and not getattr(self._dflash, "needs_taps", True):
            if hasattr(self._dflash, "observe"):
                self._dflash.observe(req, k, min(len(tokens) - 1, m))
            self._propose_from_history(req)
        elif self._dflash is not None:
            hidden_taps = output.dflash_hidden_taps
            if hidden_taps is None:
                raise RuntimeError("DFlash2 verify did not return Flint target hidden taps")
            rows = [(s * B + i) for s in range(m)]
            source_rows = getattr(batch, "hidden_tap_source_rows", tuple(range(hidden_taps.shape[1])))
            row_to_capture = {source: j for j, source in enumerate(source_rows)}
            capture_rows = [row_to_capture[row] for row in rows]
            row_idx = torch.tensor(capture_rows, dtype=torch.int64, device=self.device)
            position_idx = torch.tensor(rows, dtype=torch.int64, device=self.device)
            with torch.cuda.stream(self.engine.stream):
                block = self._dflash.after_verify(
                    req,
                    hidden_taps.index_select(1, row_idx),
                    batch.positions.index_select(0, position_idx),
                    targets[m - 1],
                    int(batch.positions[(m - 1) * B + i]) + 1,
                )
            req.pending_drafts = [int(token) for token in block.tolist() if token >= 0]  # a DSpark block can end early (NO_DRAFT)
            req.pending_draft = req.pending_drafts[0]
            req.pending_slot = 0
        else:
            req.pending_draft, req.pending_slot = int(output.draft_tokens_cpu[(m - 1) * B + i]), m - 1
            if getattr(output, "draft_conf_cpu", None) is not None:
                req.pending_conf = float(output.draft_conf_cpu[(m - 1) * B + i])
        stats = self.spec_stats
        stats["rounds"] += 1
        stats["drafted"] += k
        accepted = min(len(tokens) - 1, m)  # finishing early can truncate the accepted run
        stats["accepted"] += accepted
        req.stats.draft_n += k
        req.stats.draft_n_accepted += accepted
        # per draft position: how often it was verified, and accepted (which needs every draft before it accepted)
        at = getattr(self, "spec_position_stats", None)
        if at is None:
            at = self.spec_position_stats = {"drafted": [], "accepted": []}
        for j in range(k):
            if j == len(at["drafted"]):
                at["drafted"].append(0)
                at["accepted"].append(0)
            at["drafted"][j] += 1
            at["accepted"][j] += j < accepted
        report_interval = 32 if self._dflash is not None else 256
        if stats["rounds"] % report_interval == 0:
            # draft j's acceptance given drafts 1..j-1 were accepted
            cond = [a / (at["accepted"][j - 1] if j else d) for j, (d, a) in enumerate(zip(at["drafted"], at["accepted"])) if (at["accepted"][j - 1] if j else d)]
            algorithm = {"dspark": "DSpark", "ngram": "ngram"}.get(self.config.speculative_algorithm, "DFlash2" if self._dflash is not None else "MTP")
            logger.info_rank0(
                f"{algorithm}: {stats['rounds']} verify steps, {stats['accepted'] / stats['drafted']:.3f} of drafts accepted, "
                f"{1 + stats['accepted'] / stats['rounds']:.2f} tokens per step"
                + (f", mean depth {stats['drafted'] / stats['rounds']:.2f}" if tracks_confidence() else "")
                + ", draft j accepted after j-1: " + "/".join(f"{c:.2f}" for c in cond)
            )
        now, before = time.perf_counter(), req.input_ids.numel() - req.prompt_len - m
        for n, (token, j) in enumerate(judged, start=1):
            self._settle_token(batch, req, token, j, reply, new_finished_reqs, now=now, completion_n=before + n)

    def _propose_from_history(self, req: Req) -> None:
        """Draft ``req``'s next tokens from repeats in its own committed history (drafters that need no hidden states)."""
        block = self._dflash.propose(req)
        req.pending_drafts = block or None
        req.pending_draft = block[0] if block else None
        req.pending_slot = 0

    def _rollback_verified(self, req: Req, i: int, spec: SpecVerify, m: int) -> None:
        """Keep ``m`` of a verify's ``k + 1`` rows: lengths, KV pages and GDN state."""
        staged = req.cached_len + 1 + spec.staged_k
        req.cached_len += m
        req.device_len = req.cached_len + 1
        # the last committed token is the next step's input (the drafts before it are in place already)
        self.token_pool[req.table_idx, req.cached_len] = int(req.input_ids[req.cached_len])
        self.cache_manager.rollback_pages(req, staged)
        pool = self.engine.linear_state_pool
        if pool is not None and m - 1 < spec.k:
            live = req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx
            pool.copy_from(pool.spec_slot(self._spec_snap_index(i, m - 1)), live)

    def _spec_snap_index(self, i: int, step: int) -> int:
        return i * int(self.config.speculative_num_draft_tokens) + step

    def _stage_speculation(self, batch: Batch) -> Batch:
        """Turn a decode batch into a verify of ``k`` drafts per request, or return it unchanged.

        Every request must be greedy (or sampled, with FREETOKEN_SPEC_SAMPLED) and penalty-free with a draft in hand and room for ``k + 1`` more tokens; one
        that cannot speculate keeps the whole batch on a plain step. The verify lists ``k + 1``
        rows per request (``VerifyRow``), step-major; the first draft is written to the token pool
        here and the rest by the engine's chained draft steps."""
        reqs = batch.reqs
        if (self._mtp is None and self._dflash is None) or not batch.is_decode or not reqs:
            return batch
        k = int(self.config.speculative_num_draft_tokens)
        for req in reqs:
            p = req.sampling_params
            if req.pending_draft is None or p.presence_penalty or p.frequency_penalty:
                return batch
            if p.choice_edges:  # constrained decoding masks only plain steps (engine/choice.py)
                return batch
            if self._dflash is not None and not p.is_greedy:
                return batch
            if not p.is_greedy and not ENV.SPEC_SAMPLED:
                return batch
            if self._dflash is not None:
                if req.pending_drafts is None:
                    return batch
                k = min(k, len(req.pending_drafts))
            k = min(k, req.remain_len - 1)
        k = min(k, spec_depth_cap(len(reqs), ENV.SPEC_DEPTH_BY_BATCH.value, k))
        if k < 1:
            return batch
        first = [req.pending_draft for req in reqs]
        tbl = _to_device([r.table_idx for r in reqs], self.device)
        pos = _to_device([r.cached_len + 1 for r in reqs], self.device)
        self.token_pool[tbl, pos] = _to_device(first, self.device).to(self.token_pool.dtype)
        snap = None
        if self.engine.linear_state_pool is not None:
            pool = self.engine.linear_state_pool
            snap = [
                _to_device([pool.spec_slot(self._spec_snap_index(i, s)) for i in range(len(reqs))], self.device)
                for s in range(k)
            ]
        first_conf = None
        if tracks_confidence():
            first_conf = [1.0 if req.pending_conf is None else req.pending_conf for req in reqs]
        for req in reqs:
            req.device_len += k
            req.pending_draft = None
        verify = Batch(reqs=[VerifyRow(r, s) for s in range(k + 1) for r in reqs], phase="decode")
        verify.spec = SpecVerify(reqs=list(reqs), k=k, first_drafts=first, snap_slots=snap, first_conf=first_conf)
        return verify

    def _truncate_verify(self, batch: Batch, sample_args, input_mapping, write_mapping, k: int):
        """Cut a staged verify to its first ``k + 1`` steps (a prefix of its step-major rows).

        The pages and snapshot slots staged for the deeper verify stay allocated; rollback frees
        the pages from ``spec.staged_k``. Returns the sample args and mappings for the shorter batch."""
        from freetoken.attention.linear import FLAMetadata

        spec = batch.spec
        n = (k + 1) * spec.num_reqs
        for req in spec.reqs:
            req.device_len -= spec.k - k
        spec.k = k
        if spec.snap_slots is not None:
            spec.snap_slots = spec.snap_slots[:k]
        batch.reqs = batch.reqs[:n]
        batch.padded_reqs = batch.padded_reqs[:n]
        if batch.loop_rows is not None:
            batch.loop_rows = batch.loop_rows[:n]
        batch.positions = batch.positions[:n]
        if batch.mrope_positions is not None:
            batch.mrope_positions = batch.mrope_positions[:, :n]
        batch.out_loc = batch.out_loc[:n]
        if batch.fla_metadata is not None:
            batch.fla_metadata = FLAMetadata(
                cu_seqlens=batch.fla_metadata.cu_seqlens[: n + 1], cache_indices=batch.fla_metadata.cache_indices[:n]
            )
        if batch.active_table_idx is not None:
            batch.active_table_idx = batch.active_table_idx[:n]
        plan = batch.mtp_plan
        plan.store_idx = plan.store_idx[:n]
        self.engine.attn_backend.prepare_metadata(batch)
        cut = lambda pair: tuple(t[:n] for t in pair)
        return sample_args.first_rows(n), cut(input_mapping), cut(write_mapping)

    def _mtp_plan(self, batch: Batch, input_mapping: Indice2D) -> MtpPlan:
        """Where the draft head drafts after this forward and which hidden-store rows it fills."""
        mtp = self._mtp
        if batch.spec is not None:
            store = [mtp.store_index(r.table_idx, r.step) for r in batch.reqs]
            plan = MtpPlan(store_idx=_to_device(store, self.device))
        elif batch.is_decode:
            store = [mtp.store_index(r.table_idx, 0) for r in batch.padded_reqs]
            plan = MtpPlan(store_idx=_to_device(store, self.device))
        else:
            last, sampled_rows, sampled_src_rows, offset = [], [], [], 0
            for req_idx, req in enumerate(batch.padded_reqs):
                offset += req.extend_len
                last.append(offset - 1)
                if not isinstance(req, ChunkedReq):
                    sampled_rows.append(offset - 1)
                    sampled_src_rows.append(req_idx)
            rows = _to_device(last, self.device)
            store = [mtp.store_index(r.table_idx, 0) for r in batch.padded_reqs]
            plan = MtpPlan(
                store_idx=_to_device(store, self.device),
                draft_rows=rows,
                sampled_rows=_to_device(sampled_rows, self.device),
                sampled_src_rows=_to_device(sampled_src_rows, self.device),
            )
            # each row's next token, read in _forward once the token pool holds this chunk
            plan.next_at = (input_mapping[0], input_mapping[1] + 1)
        return plan

    def _drain_verify(self, batch: Batch, output, reply: List[DetokenizeMsg], new_finished_reqs: Set[Req]) -> int:
        """Commit each request's accepted tokens, return the slots its rejected rows took, then the target state; returns the tokens committed."""
        k = self.config.decode_rows_per_req - 1
        counts, finished = [], []
        now = time.perf_counter()
        for i, req in enumerate(batch.reqs):
            # spec forces normal_loop, which frees an aborted request between steps; overlap would need rollback_tail here and must not donate the GDN slot the verify rolled
            assert not req.aborted, "a verify batch drained an aborted request"
            cached = req.cached_len
            emitted = int(output.emitted_cpu[i])
            msg, n = self._commit_tokens(req, output.next_tokens_cpu[i, : emitted + 1])
            # k drafts were proposed; the step hands _commit_tokens the emitted accepted
            # drafts plus the target's own token, so when a stop lands on a draft every
            # committed token is an accepted draft: count min(n, emitted), with n already
            # post stop-truncation. Never exceeds predicted_n - 1: the request's first
            # committed token came from prefill, outside every verify step.
            req.stats.stamp_token(now)
            req.stats.draft_n += k
            req.stats.draft_n_accepted += min(n, emitted)
            reply.append(msg)
            # a timings_per_token request gets the snapshot on every reply, growing
            if msg.finished or req.sampling_params.timings_per_token:
                msg.timings = req.stats.finish(req.input_ids.numel() - req.prompt_len)
            req.commit_pending(n)
            self.cache_manager.rollback_tail(req, req.cached_len, cached + k + 1)
            counts.append(n)
            if msg.finished:
                finished.append(req)
        # before any finish free: the hybrid finish donates the live GDN slot the commit writes
        self.engine.commit_verify(batch.reqs, counts, output.next_tokens_gpu)
        # the last committed token is pending at cached_len, like a decode step's sampled token
        table, pos, last = torch.tensor(
            [(r.table_idx, r.cached_len, n - 1) for r, n in zip(batch.reqs, counts)],
            dtype=torch.int64, pin_memory=self.device.type == "cuda",
        ).to(self.device, non_blocking=True).unbind(1)
        self.token_pool[table, pos] = output.next_tokens_gpu.gather(1, last.unsqueeze(1)).squeeze(1).to(self.token_pool.dtype)
        for req in finished:
            self.decode_manager.remove_req(req)
            self._free_req_resources(req)
            new_finished_reqs.add(req)
        return sum(counts)

    def _commit_tokens(self, req: Req, tokens: torch.Tensor) -> Tuple[DetokenizeMsg, int]:
        """Append sampled tokens in order until one finishes the request; returns the reply and how many tokens were committed."""
        params = req.sampling_params
        committed: List[int] = []
        finished, finish_reason, matched_stop = False, None, None
        for j in range(tokens.numel()):
            req.append_host(tokens[j : j + 1])
            token = int(tokens[j].item())
            committed.append(token)
            # EOS / stop-string -> "stop", output budget exhausted -> "length";
            # EOS and stop strings win over length.
            # Overlap can advance device_len one token ahead of this host reply.
            hit_length = req.input_ids.numel() >= req.max_device_len
            hit_eos = not params.ignore_eos and token in self.eos_token_ids
            matched_stop = self._match_stop_str(req) if not hit_eos and params.stop_strs else None
            repeating = output_repeats(req, token)
            if hit_length or hit_eos or matched_stop is not None or repeating:
                finished = True
                finish_reason = "stop" if (hit_eos or matched_stop is not None) else "repetition" if repeating else "length"
                break
            if token == self.toolcall_anchor_id and req.toolcall_anchor_len is None:
                req.toolcall_anchor_len = req.input_ids.numel()
        msg = DetokenizeMsg(
            uid=req.uid,
            next_tokens=committed,
            finished=finished,
            finish_reason=finish_reason,
            matched_stop=matched_stop,
            stop_strs=params.stop_strs or None,
        )
        return msg, len(committed)

    def _match_stop_str(self, req: Req) -> str | None:
        """Match a stop in this request's generated tail; earliest-position selection is opt-in.

        Decodes only a short suffix (bounded by the longest stop string's char length, so a stop of
        N chars spans at most N tokens) to keep the per-step cost small."""
        stop_strs = req.sampling_params.stop_strs
        prompt_len = req.max_device_len - req.output_len
        if len(req.input_ids) <= prompt_len:
            return None
        max_chars = max(len(s) for s in stop_strs)
        tail_start = max(prompt_len, len(req.input_ids) - (max_chars + 1))
        tail = self.tokenizer.decode(req.input_ids[tail_start:].tolist())
        if not ENV.EARLIEST_STOP_MATCH:
            for stop in stop_strs:
                if stop in tail:
                    return stop
            return None
        matched_stop = None
        matched_at = len(tail) + 1
        for stop in stop_strs:
            match_at = tail.find(stop)
            if 0 <= match_at < matched_at:
                matched_at = match_at
                matched_stop = stop
        return matched_stop

    def _kv_usage_pages(self) -> Tuple[int, int]:
        """(used_pages, total_pages) of the KV page pool.

        ``used`` follows SGLang's logging semantics: allocated pages that are not
        evictable (active requests + protected prefix cache). Evictable prefix-cache
        pages are available to future requests, so they are excluded from usage.
        Always the manager's own primary pool (for DSV4 the FULL cmp/idx tier); the
        window (swa) tier is reported separately by ``_swa_token_usage``.
        """
        return self.cache_manager.page_usage()

    def _mamba_slot_usage(self) -> Tuple[int, int] | None:
        """(used_slots, total_slots) of the GDN-state (mamba) pool for hybrid models, else None.

        Mirrors SGLang's mamba-pool semantics: ``total`` excludes the reserved padding
        sink (slot 0); ``used`` excludes free slots and evictable tree snapshots.
        """
        if not self.cache_manager.is_hybrid:
            return None
        total = self.cache_manager.linear_state_pool.num_slots - 1
        return total - self.cache_manager.mamba_available_size, total

    def _swa_token_usage(self) -> Tuple[int, int] | None:
        """(used_tokens, total_tokens) of the window (swa) pool for SWA models, else None.

        Mirrors the mamba accounting: ``total`` excludes the pool's reserved sentinel
        unit; ``used`` excludes free slots and evictable (unlocked) tree tokens.
        """
        cm = self.cache_manager
        if not cm.swa_paged:
            return None
        total = cm.swa_pool.swa_num_tokens - 1
        return total - cm.swa_available_size, total

    def _gpu_mem_bytes(self) -> int:
        """Bytes this engine process holds on the GPU (torch's reserved caching-allocator
        pool: weights + KV + MoE cache + graphs). 0 on CPU. No device sync.
        Re-read once per GPU_MEM_REFRESH_INTERVAL: memory_reserved builds the whole allocator stats dict (~140 us)."""
        if self.device.type != "cuda":
            return 0
        now = time.monotonic()
        if now - self.gpu_mem_read_at >= GPU_MEM_REFRESH_INTERVAL:
            self.gpu_mem_reserved = torch.cuda.memory_reserved(self.device)
            self.gpu_mem_read_at = now
        return self.gpu_mem_reserved

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("Received user msg: %s", msg)
            tombstones = getattr(self, "_abort_tombstones", None)
            if tombstones is not None and msg.uid in tombstones:
                tombstones.pop(msg.uid, None)
                logger.debug_rank0(
                    "Dropping request %d because its abort arrived before admission", msg.uid
                )
                return
            if msg.mm_items and self.engine.encoder_cache is None:
                # no encoder runtime: fail loudly instead of decoding unexpanded placeholders
                self.send_result(
                    [
                        ErrorReplyMsg(
                            uid=msg.uid,
                            error="image input is not supported by this server",
                        )
                    ]
                )
                return
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            max_output_len = max_seq_len - input_len
            if max_output_len <= 0:
                logger.warning_rank0(
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
                # Tell the client instead of dropping silently — otherwise its wait_for_ack
                # never sees a `finished` reply and hangs until the request times out.
                self.send_result(
                    [
                        ErrorReplyMsg(
                            uid=msg.uid,
                            # "prompt is too long: N tokens > M" is the phrasing Claude Code and
                            # OpenClaw match on; the Anthropic wire has no error code to read.
                            error=(
                                f"prompt is too long: {input_len} tokens > {max_seq_len} maximum "
                                f"(prompt + generation); shorten the prompt or increase the KV "
                                f"cache budget"
                            ),
                            # OpenAI's standard class for this, for clients that read a code.
                            code="context_length_exceeded",
                        )
                    ]
                )
                return
            if msg.sampling_params.max_tokens > max_output_len:
                msg.sampling_params.max_tokens = max_output_len
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )
            # fixed for the request's life from here: its radix branch and its prefill batches key on it. Multimodal
            # requests run one pass: their content-derived placeholder ids do not fit the radix T tag (cache._req_keys).
            msg.sampling_params.loop_passes = 1 if msg.mm_items else max(
                1, min(int(msg.sampling_params.loop_passes), getattr(self.config, "loop_passes_max", 1))
            )
            self.prefill_manager.add_one_req(msg)
        elif isinstance(msg, AbortBackendMsg):
            logger.debug_rank0("Aborting request %d", msg.uid)
            tombstones = getattr(self, "_abort_tombstones", None)
            if tombstones is None:
                tombstones = self._abort_tombstones = {}
            tombstones[msg.uid] = None
            # Unknown aborts normally consume their tombstone when the cross-worker UserMsg
            # catches up. Bound hostile/no-followup abort traffic without affecting realistic
            # in-flight concurrency.
            while len(tombstones) > 65_536:
                tombstones.pop(next(iter(tombstones)))
            req_to_free = self.prefill_manager.abort_req(msg.uid)
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
            if (
                req_to_free is not None
                and req_to_free.mm_items
                and self.engine.encoder_cache is not None
            ):
                # drop the aborted request's claims; entries it held alone die here
                self.engine.encoder_cache.release(
                    msg.uid, [item.hash for item in req_to_free.mm_items]
                )
            if req_to_free is not None:
                # SGLang-style abort: never free resources under an in-flight forward. If the
                # request is in the launched-but-not-drained batch (overlap), only mark it;
                # _process_last_data frees it this same iteration, after copy_done.synchronize()
                # -- so its KV pages / GDN slots are never recycled mid-write, and the
                # finished=False prefix-commit can't run on a freed request. A request with no
                # forward in flight (e.g. a decode req starved behind a long chunked prefill)
                # is freed immediately -- deferring would leak until its next batch, which
                # strict prefill-priority puts arbitrarily far away.
                inflight = (
                    self._last_data is not None
                    and req_to_free in self._last_data[0].batch.reqs
                )
                if inflight:
                    req_to_free.aborted = True
                else:
                    self._free_req_resources(req_to_free)
            # Always acknowledge the abort, even when the request already left the manager,
            # but NOT yet: overlap_loop still has to publish the prior forward's sampled reply.
            # _flush_abort_acks runs after _process_last_data, making this a true terminal
            # accounting barrier for FrontendManager/prepare-stop.
            self._pending_abort_acks.add(msg.uid)
        elif isinstance(msg, CacheRebuildBackendMsg):
            # v1 scope: only if_idle, single-rank, non-owned-KV. drain mode and TP rebuild
            # need the drain-gate / all-rank failure-agreement machinery (deferred), so we
            # reject them cleanly rather than ship hang-prone half-wired paths.
            if not self.cache_manager.supports_runtime_rebuild:
                self._reply_rebuild(
                    msg.request_id, "unsupported", "this model's cache does not support runtime rebuild"
                )
            elif msg.mode != "if_idle":
                self._reply_rebuild(
                    msg.request_id, "unsupported", f"mode {msg.mode!r} unsupported (use if_idle)"
                )
            elif self.config.tp_info.size > 1:
                self._reply_rebuild(
                    msg.request_id, "unsupported", "runtime rebuild unsupported under TP > 1"
                )
            elif self.prefill_manager.runnable or self.decode_manager.runnable:
                # if_idle: refuse rather than wait. (finished_reqs hold no resources — they
                # are already freed — so they do not block a rebuild.)
                self._reply_rebuild(msg.request_id, "busy")
            else:
                self._pending_rebuild = msg
        elif isinstance(msg, FlushCacheBackendMsg):
            self._handle_flush(msg)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _restore_linear_states(self, batch) -> None:
        """COW-restore a hybrid prefix hit's GDN snapshot into its freshly-allocated live slot
        (first chunk only). MUST run on the ENGINE stream so it is program-ordered after the
        prior batch's snapshot writes and before this forward reads the live slot."""
        pool = self.engine.linear_state_pool
        if pool is None or not batch.is_prefill:
            return
        for req in batch.reqs:
            if req.mamba_restore_src is not None:
                pool.copy_from(req.mamba_restore_src, req.linear_slot_idx)
                req.mamba_restore_src = None  # consumed: restore exactly once
            self._clear_spare_passes(pool, req)

    def _clear_spare_passes(self, pool, req) -> None:
        """Zero the GDN state of the core passes a looped request never runs itself (its count .. the most passes).

        A decode or verify batch runs its largest count, so a row with fewer passes still runs the rest; their outputs are
        dropped, but they read the slot's state of those passes, which a previous request (or the donor of a restored
        snapshot) left there. Zeroing it at each prefill chunk makes the spare passes start from the same state every time
        instead of from history, recycled garbage or NaN. Prefill never runs a spare pass, so repeating this per chunk is
        harmless."""
        plan = getattr(getattr(self.config.model_config, "qwen4_args", None), "loop", None)
        if plan is None or req.linear_slot_idx is None:
            return
        own = _loop_passes(req)
        if own >= plan.max_passes:
            return
        rows = [
            pool.local_index(plan.cache_id(p, lid))
            for p in range(own, plan.max_passes)
            for lid in range(plan.core_start, plan.core_end)
            if pool.is_linear_layer(plan.cache_id(p, lid))
        ]
        if rows:
            idx = torch.as_tensor(rows, dtype=torch.long, device=pool.conv_states.device)
            pool.conv_states[idx, req.linear_slot_idx] = 0
            pool.recurrent_states[idx, req.linear_slot_idx] = 0

    def _free_req_resources(self, req: Req) -> None:
        # Idempotent: an EOS-finished request can stay in running_reqs (output budget left), so an
        # abort in the same overlap iteration races _process_last_data and would free it twice --
        # double-freeing its table_idx and (hybrid) GDN slots onto the free-list, handing the same
        # slots to two later requests. table_idx == -1 marks an already-freed request.
        if req.table_idx == -1:
            return
        if self.spec is not None:
            self.spec.release(req)
        # Polymorphic free: the DSV4 manager returns the request's window pages + cmp/idx blocks
        # to their tier free-lists; the generic manager frees its KV pages (it reads
        # page_table[req.table_idx], so free the table entry after).
        self.cache_manager.cache_req(req, finished=True)
        self.table_manager.free(req.table_idx)
        # unit tests drive these methods on scheduler stubs without the drafters
        dflash, mtp = getattr(self, "_dflash", None), getattr(self, "_mtp", None)
        if dflash is not None:
            dflash.clear(req)
        if mtp is not None and hasattr(mtp, "clear"):
            mtp.clear(req)
        req.table_idx = -1
        think_budget = getattr(getattr(self.engine, "sampler", None), "think_budget", None)
        if think_budget is not None:
            think_budget.forget(req.uid)
        choices = getattr(getattr(self.engine, "sampler", None), "choices", None)
        if choices is not None:
            choices.forget(req.uid)

    def _reply_rebuild(self, request_id: str, status: str, error: str | None = None) -> None:
        # Single source of truth with the rollback snapshot (_current_cache_geometry): mamba is
        # usable slots (padding sink excluded, matching the status-bar gauge), and num_swa_pages
        # reports 0 unless the model actually has a window pool.
        geo = self._current_cache_geometry()
        self.send_result(
            [
                CacheRebuildResultMsg(
                    request_id=request_id,
                    status=status,
                    moe_cache_size=geo["moe_cache_size"] or 0,
                    num_pages=geo["num_pages"],
                    mamba_slots=geo["num_mamba_slots"] or 0,
                    num_swa_pages=geo["num_swa_pages"] or 0,
                    error=error,
                )
            ]
        )

    def _execute_pending_rebuild(self) -> None:
        from freetoken.engine.engine import CacheRebuildRejected

        msg = self._pending_rebuild
        assert msg is not None
        self._pending_rebuild = None
        requested = {
            "moe_cache_size": msg.moe_cache_size,
            "num_pages": msg.num_pages,
            "num_mamba_slots": msg.num_mamba_slots,
            "num_swa_pages": msg.num_swa_pages,
        }
        # Rollback target: the CURRENT (serving) sizes of ONLY the pools this request touches.
        # Passing the untouched pools too would trip rebuild_cache's KV/mamba/SWA gate and wipe
        # the prefix cache that a successful resize of just the requested pool preserves.
        snapshot = self._current_cache_geometry()
        prior = {k: snapshot[k] for k, v in requested.items() if v is not None}
        # Cleared here, set by engine.rebuild_runtime_cache at its point of no return — lets the
        # except below tell a pre-teardown failure (engine untouched) from a mid-teardown one.
        self.engine.rebuild_teardown_started = False
        try:
            self.rebuild_cache(**requested)
        except CacheRebuildRejected as e:
            # Rejected before any destructive free — old cache intact, keep serving.
            logger.warning(f"cache rebuild rejected: {e}")
            self._reply_rebuild(msg.request_id, "rejected", error=str(e))
            return
        except Exception as e:  # noqa: BLE001
            if not getattr(self.engine, "rebuild_teardown_started", True):
                # Failed before the destructive phase began: graphs and pools are untouched and
                # the engine is still serving. A destructive rollback would only add risk.
                logger.error(f"cache rebuild failed before teardown: {e!r} — old cache intact")
                self._reply_rebuild(msg.request_id, "rejected", error=repr(e))
                return
            if self.config.tp_info.size > 1:
                # A lone-rank failure cannot be rolled back symmetrically: rebuild_cache runs TP
                # barriers, and ranks that succeeded will not re-enter them — a solo rollback
                # would desync the group. Keep the latch-failed behavior for tp>1.
                logger.error(f"cache rebuild failed: {e!r} — tp>1, latching failed")
                self._reply_rebuild(msg.request_id, "failed", error=repr(e))
                return
            # The destructive phase failed — typically a CUDA OOM while reallocating a pool or
            # recapturing graphs. The graphs/pools are already torn down, so the engine cannot
            # serve as-is. Rather than latch "failed" (which forces a full process restart),
            # rebuild the touched pools back to the sizes that were serving a moment ago: they
            # fit before, so shrinking back frees the just-attempted allocation and restores
            # service. Only if the rollback ALSO fails is the engine genuinely wedged. (Post-OOM
            # CUDA state is not guaranteed sane — a rollback that succeeds here may still surface
            # a deferred fault on a later request; that residual risk is accepted over always
            # forcing a restart.)
            logger.error(f"cache rebuild failed: {e!r} — rolling back to the previous geometry")
            try:
                self.rebuild_cache(**prior)
            except Exception as e2:  # noqa: BLE001 — rollback failed too; genuinely unrecoverable
                logger.error(f"cache rebuild rollback failed: {e2!r} — server latched failed")
                self._reply_rebuild(
                    msg.request_id,
                    "failed",
                    error=f"{e!r}; rollback to the prior geometry also failed: {e2!r}",
                )
                return
            logger.warning("cache rebuild rolled back to the previous geometry — still serving")
            self._log_cache_geometry("Cache rolled back")
            self._reply_rebuild(
                msg.request_id, "rejected", error=f"rebuild failed and was rolled back: {e!r}"
            )
            return
        # Outside the try: an ack/send failure after a fully-applied rebuild must not be
        # mistaken for a rebuild failure and roll back the geometry the engine now serves.
        self._log_cache_geometry("Cache rebuilt")
        self._reply_rebuild(msg.request_id, "ok")

    def _handle_flush(self, msg: FlushCacheBackendMsg) -> None:
        # Same idle/timeout contract as sglang's /flush_cache. Even timeout=0 waits for this iteration's safe point.
        if self.config.tp_info.size > 1:
            # each rank checks the deadline on its own clock, so a deferred flush could run on only some ranks
            self._reply_flush(msg.request_id, "unsupported", "cache flush unsupported under TP > 1")
        elif self._pending_flush is not None:
            self._reply_flush(msg.request_id, "busy", "another cache flush is already waiting")
        else:
            self._pending_flush = (msg, time.monotonic() + msg.timeout)

    def _check_pending_flush(self) -> None:
        """Run the pending flush once the scheduler is fully idle, or fail it at its deadline."""
        if self._pending_flush is None:
            return
        msg, deadline = self._pending_flush
        if self._last_data is None and not (
            self.prefill_manager.runnable or self.decode_manager.runnable
        ):
            self._pending_flush = None
            freed = self.cache_manager.flush()
            self.cache_manager.check_integrity()
            logger.info_rank0(f"Cache flushed: {freed} prefix-cache tokens freed")
            self._reply_flush(msg.request_id, "ok")
        elif time.monotonic() >= deadline:
            self._pending_flush = None
            error = (
                "scheduler is not idle: "
                f"{len(self.prefill_manager.pending_list)} queued, "
                f"{len(self.decode_manager.running_reqs)} running"
                + (", last batch still in flight" if self._last_data is not None else "")
            )
            logger.warning_rank0(f"Cache not flushed, {error}")
            self._reply_flush(msg.request_id, "timeout" if msg.timeout > 0 else "busy", error)

    def _reply_flush(self, request_id: str, status: str, error: str | None = None) -> None:
        self.send_result([FlushCacheResultMsg(request_id=request_id, status=status, error=error)])

    def _current_cache_geometry(self) -> dict:
        """The pools' current (serving) sizes as rebuild_cache kwargs — the rollback snapshot and
        the single source for _reply_rebuild's readout. None for a pool this model lacks
        (rebuild_cache skips those; the reply maps them to the wire format's 0). num_swa_pages is
        the CONCRETE current window (usable pages) so a rollback restores it byte-for-byte,
        whether it was pinned or ratio-derived."""
        eng = self.engine
        from freetoken.kvcache.cache_status import window_pool_spec

        spec = window_pool_spec(self.config)
        num_swa_pages = eng.kv_cache.window_pages if spec is not None else None
        return dict(
            num_pages=eng.num_pages,
            moe_cache_size=eng.moe_offload_cache.cache_size if eng.moe_offload_cache is not None else None,
            num_mamba_slots=(eng.linear_state_pool.num_slots - 1) if eng.linear_state_pool is not None else None,
            num_swa_pages=num_swa_pages,
        )

    def _log_cache_geometry(self, event: str) -> None:
        """One-line readout of every pool's new size + VRAM after a rebuild changed them:
        full KV always; swa/mamba/MoE only for models with the pool. Byte figures are
        best-effort (0 when a unit cost cannot be measured) and must never block the reply."""
        from freetoken.kvcache.cache_status import compute_cache_pools, compute_cache_unit_bytes

        try:
            pools = compute_cache_pools(self.engine)
            unit = compute_cache_unit_bytes(self.engine)
            kv_tokens = pools["num_pages"] * pools["page_size"]
            parts = [
                f"KV {pools['num_pages']} pages"
                f" ({kv_tokens} tokens, {_gib(kv_tokens * unit['kv_bytes_per_token'])})"
            ]
            if pools["num_swa_pages"]:
                swa_tokens = pools["num_swa_pages"] * pools["swa_page_size"]
                parts.append(
                    f"swa {pools['num_swa_pages']} pages"
                    f" ({swa_tokens} tokens, {_gib(swa_tokens * unit['swa_bytes_per_token'])})"
                )
            if pools["num_mamba_slots"]:
                parts.append(
                    f"mamba {pools['num_mamba_slots']} slots"
                    f" ({_gib(pools['num_mamba_slots'] * unit['mamba_bytes_per_slot'])})"
                )
            moe = self.engine.moe_offload_cache
            if moe is not None:
                parts.append(
                    f"MoE cache {moe.cache_size}/{moe.num_layers * moe.num_experts}"
                    f" ({_gib(moe.cache_size * unit['moe_bytes_per_expert'])})"
                )
            logger.info_rank0(f"{event}: " + ", ".join(parts))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"could not log cache geometry: {e!r}")

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        if self.spec is not None and batch.is_decode:
            batch.phase, batch.rows_per_req = "verify", self.config.decode_rows_per_req
        marks = self._loop_marks if _LOOP_TIMING else None
        if marks is not None:
            mark_t = time.perf_counter()

        def mark(name: str) -> None:
            nonlocal mark_t
            if marks is not None:
                now = time.perf_counter()
                marks[name] = marks.get(name, 0.0) + now - mark_t
                mark_t = now

        if getattr(self.config, "loop_passes_max", 1) > 1:
            # before the padding: a batch replays the graphs of its largest pass count
            batch.loop_passes = max(_loop_passes(r) for r in batch.reqs)
        self.engine.graph_runner.pad_batch(batch)
        if getattr(batch, "loop_passes", 1) > 1 and not batch.is_prefill:
            counts = [_loop_passes(r) for r in batch.padded_reqs]
            if any(c != batch.loop_passes for c in counts):
                batch.loop_rows = _to_device(counts, self.device).to(torch.int32)
        if not batch.is_prefill:
            # Free each decoding request's now-out-of-window SWA slots BEFORE the alloc below,
            # so they can back the new token -- this is what bounds the per-request swa
            # footprint during decode. (no-op unless the model is SWA / paged swa pool.)
            # an in-tree MTP verify (batch.spec) lists VerifyRow rows; its requests advance once each
            reqs = batch.spec.reqs if batch.spec is not None else batch.reqs
            self.cache_manager.maybe_free_swa_out_of_window(reqs)
            for req in reqs:
                req.decode_batch_idx += 1
        else:
            # Prefill sibling of the decode driver: free out-of-window swa BEFORE allocating
            # this chunk, so a chunked prompt longer than the swa pool never accumulates its
            # whole swa footprint (which would exhaust alloc_swa). No-op unless SWA/paged.
            self.cache_manager.free_swa_out_of_window_extend(batch.reqs)
        # before the widening below, so the penalty check reads each request's real remain_len
        mark("swa_free")
        sample_args = self.engine.sampler.prepare(batch)
        mark("sampler_prepare")
        # widened after the window free above, whose threshold reads device_len
        if batch.phase == "verify":
            for req in batch.reqs:
                req.widen_pending(batch.rows_per_req - 1)
        # Polymorphic page allocation: DSV4 allocates window pages + cmp/idx blocks into its
        # slot maps; the generic manager allocates KV pages into the page table.
        self.cache_manager.allocate_paged(batch.reqs)
        mark("allocate_paged")
        if batch.phase == "verify":
            # the drafts run on the GPU while the host builds this batch's metadata below
            self.spec.propose_into(batch.reqs, self.token_pool)
        if batch.is_prefill:
            self._gather_multimodal(batch)
        batch.positions = _make_positions(batch, self.device)
        if self._model_is_mrope:
            batch.mrope_positions = _make_mrope_positions(batch, self.device)
        input_mapping = _make_input_tuple(batch, self.device)
        write_mapping = None if batch.phase == "verify" else _make_write_tuple(batch, self.device)
        mark("positions_and_mappings")
        batch.out_loc = self.engine.page_table[input_mapping]
        if self.engine.linear_backend is not None:
            self.engine.linear_backend.prepare_metadata(batch)
        if not batch.is_prefill:
            # This batch's padded per-row page-table rows. Backends that snapshot the table for
            # a captured replay (DSV4) read them in prepare_metadata / prepare_for_replay.
            batch.active_table_idx = input_mapping[0][:: batch.rows_per_req].view(-1)
        if batch.capture_hidden and self._mtp is not None:
            batch.mtp_plan = self._mtp_plan(batch, input_mapping)
        mark("pre_attn_metadata")
        self.engine.attn_backend.prepare_metadata(batch)
        mark("attn_prepare_metadata")
        return ForwardInput(
            batch=batch,
            sample_args=sample_args,
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def _gather_multimodal(self, batch: Batch) -> None:
        """Plan the chunk's encoder jobs, gather rows and scatter rows over the batch; the engine runs them before the LM forward."""
        jobs, plan, rows, block_ends = plan_mm_batch(batch.padded_reqs, self.engine.encoder_cache)
        if plan:
            batch.mm_encoder_jobs = jobs
            batch.mm_gather_plan = plan
            batch.mm_rows = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(self.device, non_blocking=True)
            batch.mm_block_ends = torch.tensor(block_ends, dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True)
        if self._bidirectional_mm and not self._warned_cut_image and (cut := cut_image_spans(batch.padded_reqs)):
            # only a bidirectional image span loses context when cut, and only an image longer than the chunk still gets cut
            lo, hi = cut[0]
            self._warned_cut_image = True
            logger.warning_rank0(
                f"an image of {hi - lo} tokens does not fit one prefill chunk (--max-extend-tokens {self.prefill_budget}, or the sliding-window pool's share of it): its earlier rows attend within the first part only"
            )

    def _schedule_next_batch(self) -> ForwardInput | None:
        # TODO: support other policies: e.g. DECODE first
        if _LOOP_TIMING:
            t0 = time.perf_counter()
        batch = (
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )
        if _LOOP_TIMING:
            self._loop_pick = time.perf_counter() - t0
        if batch is None:
            return None
        dflash = getattr(self, "_dflash", None)
        if getattr(self, "_mtp", None) is not None or dflash is not None:
            batch = self._stage_speculation(batch)
            if dflash is None or getattr(dflash, "needs_taps", True):
                batch.capture_hidden = True
            if dflash is not None and getattr(dflash, "needs_taps", True):
                batch.capture_hidden_taps = True
                batch.dflash_layer_ids = dflash.target_layers
                batch.dfly_layers = getattr(dflash, "kv_layers", ())
        if _LOOP_TIMING:
            t1 = time.perf_counter()
        forward_input = self._prepare_batch(batch)
        if _LOOP_TIMING:
            self._loop_prepare = time.perf_counter() - t1
        self._report_prompt_admissions(batch)
        return forward_input

    def _report_prompt_admissions(self, batch: Batch) -> None:
        """Publish first-prefill accounting only after batch preparation succeeded.

        ``send_result`` is rank-aware: TP rank 0 forwards the signal, other ranks are
        no-ops. The offline handler explicitly ignores this online-accounting message.
        """
        if not batch.is_prefill or not batch.prompt_admissions:
            return
        self.send_result(
            [
                PromptAdmittedMsg(uid=uid, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens)
                for uid, prompt_tokens, cached_tokens in batch.prompt_admissions
            ]
        )

    def _flush_abort_acks(self) -> None:
        pending = getattr(self, "_pending_abort_acks", None)
        if not pending:
            return
        uids = sorted(pending)
        pending.clear()
        self.send_result([ErrorReplyMsg(uid=uid, error="request aborted") for uid in uids])

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        if batch.spec is not None:
            if self.toolcall_anchor_id is not None:
                # Verify batches expose wrappers in batch.reqs; snapshot the real requests before
                # any step kernels so the GDN state at the tool-call anchor remains cacheable.
                self.cache_manager.snapshot_toolcall_anchor(batch.spec.reqs)
            # drafts 2..k land in the token pool before the verify reads its rows
            chain = self.engine.draft_chain(batch, self.token_pool)
            if tracks_confidence():
                k = 1 if chain is None else 1 + chain.shape[1]
                if k < batch.spec.k:
                    sample_args, input_mapping, output_mapping = self._truncate_verify(
                        batch, sample_args, input_mapping, output_mapping, k
                    )
            batch.input_ids = self.token_pool[input_mapping]
            forward_output = self.engine.forward_batch(batch, sample_args, chain)
            self.decode_manager.filter_reqs(batch.spec.reqs)
            return forward_output
        batch.input_ids = self.token_pool[input_mapping]
        plan = batch.mtp_plan
        if plan is not None and plan.next_at is not None:
            rows, pos = plan.next_at
            plan.next_ids = self.token_pool[rows, pos.clamp(max=self.token_pool.shape[1] - 1)]
        if self.toolcall_anchor_id is not None and not batch.is_prefill:
            self.cache_manager.snapshot_toolcall_anchor(batch.reqs)
        if batch.phase == "verify":
            return self.spec.verify_step(batch, sample_args)
        seeds = [req for req in batch.reqs if req.durable_seed] if batch.is_prefill else []
        if seeds:
            from freetoken.moe.route_bias import exact_routing

            for req in seeds:
                if req.cached_len == req.prompt_len - 1:
                    # A chunk may end exactly at the seed boundary, leaving only the lookahead.
                    dst = req.mamba_ping_pong[req.mamba_next_track_idx]
                    self.cache_manager.linear_state_pool.copy_from(req.linear_slot_idx, dst)
                    req.mamba_last_track_seqlen = req.cached_len
                    req.mamba_next_track_idx = 1 - req.mamba_next_track_idx
            # The routing switch is global, so other prompts sharing this prefill batch get exact routing too.
            with exact_routing():
                forward_output = self.engine.forward_batch(batch, sample_args)
        else:
            forward_output = self.engine.forward_batch(batch, sample_args)
        self.token_pool[output_mapping] = forward_output.next_tokens_gpu
        self.decode_manager.filter_reqs(forward_input.batch.reqs)
        return forward_output


def spec_depth_cap(batch_size: int, caps: str, default: int) -> int:
    """The draft depth FREETOKEN_SPEC_DEPTH_BY_BATCH allows a verify of ``batch_size`` requests (``default`` when unset):
    ``caps`` lists the cap for 1, 2, ... requests, and its last entry covers larger batches."""
    values = [int(v) for v in caps.replace(" ", "").split(",") if v]
    if not values or batch_size < 1:
        return default
    return values[min(batch_size, len(values)) - 1]


# far above any frontend uid, so internal requests never collide with client ones
_INTERNAL_UID_BASE = 1 << 60


def _loop_passes(req) -> int:
    """A row's core passes; padding rows (no sampling params) run one."""
    params = req.sampling_params
    return 1 if params is None else params.loop_passes


def _to_device(values: List[int], device: torch.device) -> torch.Tensor:
    pin = torch.device(device).type == "cuda"
    return torch.tensor(values, dtype=torch.int64, pin_memory=pin).to(device, non_blocking=True)


def _make_mrope_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    """[3, N] rope rows: an image request's prompt tokens use their precomputed columns, everything else is sequence index + per-request delta."""
    needed = sum(r.extend_len for r in batch.padded_reqs)
    host = torch.empty((3, needed), dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        out = host[:, offset : offset + length]
        full = req.mrope_positions_full
        if full is not None and req.device_len <= full.shape[1]:
            out.copy_(full[:, req.cached_len : req.device_len])
        else:
            row = torch.arange(
                req.cached_len + req.mrope_delta,
                req.device_len + req.mrope_delta,
                dtype=torch.int32,
            )
            out.copy_(row.unsqueeze(0).expand(3, -1))
        offset += length
    return host.to(device, non_blocking=True)


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    return indices_host.to(device, non_blocking=True)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)
