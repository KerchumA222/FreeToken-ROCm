"""Disk-tier expert admission inside a captured CUDA graph.

Eager decode reads each layer's GPU-cache misses back to the host, admits them to the host tier (reading the host misses from disk) and rewrites
``src_indices`` from expert ids to pool slots (``OffloadMoeCache._admit_from_disk``). A graph cannot read back, so the same round trip is recorded
as stream operations around a host call (``kernel/host_call``):

    D2H   miss count and ids -> pinned
    DOORBELL, then WAIT       a host thread runs ``HostExpertTier.ensure`` and writes the pool slots
    H2D   pinned slots -> src_indices

The thread answers a layer without misses without taking the GIL. Every path out of the callback releases the stream; a failed admission zeroes the
slots (so the copy that follows reads a valid pool row), parks the exception here, and the engine raises it after the step.
"""

from __future__ import annotations

import atexit
import os
import sys

import torch
import triton
import triton.language as tl

from freetoken.kernel import host_call
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.utils import init_logger

logger = init_logger(__name__)

# the callback thread takes the GIL once per layer with misses; the default 5 ms switch interval would make it wait for the engine thread
_SWITCH_INTERVAL_S = 2e-4


# FT_ADMIT_KERNEL=1: a small kernel per layer does the handshake (it returns at once for a layer without misses) in place of the D2H copies, the stream
# memory operations and the H2D copy; the host thread and its callback are the same.
_KERNEL = os.environ.get("FT_ADMIT_KERNEL", "0") == "1"
_MAX_SPIN = 1 << 22  # reads of the completion word before the kernel gives up and flags an error


@triton.jit
def _admit_kernel(
    num_ptr, src_ptr, ids_ptr, slots_ptr, n_ptr, flag_ptr, ready_addr, done_addr, task,
    MAX_SPIN: tl.constexpr, BLOCK: tl.constexpr,
):
    n = tl.load(num_ptr)
    if n > 0:
        offs = tl.arange(0, BLOCK)
        m = offs < n
        tl.store(ids_ptr + offs, tl.load(src_ptr + offs, mask=m, other=0), mask=m)
        tl.store(n_ptr, n)
        ready_p = ready_addr.to(tl.pointer_type(tl.int64))
        done_p = done_addr.to(tl.pointer_type(tl.int64))
        tl.debug_barrier()
        tl.atomic_xchg(done_p, 0, sem="release", scope="sys")  # done = 0 before ready, so the answer to this call cannot be wiped
        tl.atomic_xchg(ready_p, task, sem="release", scope="sys")
        spins = 0
        while (tl.atomic_add(done_p, 0, sem="acquire", scope="sys") == 0) & (spins < MAX_SPIN):
            spins += 1
        tl.debug_barrier()
        if spins >= MAX_SPIN:
            tl.store(flag_ptr, 1)  # the engine raises after the step; the slots stay zero so the copy that follows reads a valid pool row
            tl.store(src_ptr + offs, tl.zeros((BLOCK,), dtype=tl.int32), mask=m)
        else:
            tl.store(src_ptr + offs, tl.load(slots_ptr + offs, mask=m, other=0, cache_modifier=".cv"), mask=m)


class GraphAdmission:
    pf_width = 0  # predicted ids per ahead layer: 0 (prefetch off) until size_lookahead
    pf_ahead = 0

    def __init__(self, tier, width: int, device: torch.device):
        self.tier = tier
        self.device = device
        self.error: BaseException | None = None
        # `n` is the word the host thread watches: it needs no Python when it is 0 (no miss and no prefetch to start)
        self.n = alloc_pinned_tensor(1, dtype=torch.int64)
        self.n.zero_()
        self._n = self.n.numpy()
        self.miss_n = alloc_pinned_tensor(1, dtype=torch.int64)
        self.miss_n.zero_()
        self._miss_n = self.miss_n.numpy()
        self.pf_n = alloc_pinned_tensor(1, dtype=torch.int64)
        self.pf_n.zero_()
        self._pf_n = self.pf_n.numpy()
        self.pf_ids = None
        self._zero = torch.zeros(1, dtype=torch.int64, device=device)
        self.resize(width)
        sys.setswitchinterval(min(sys.getswitchinterval(), _SWITCH_INTERVAL_S))
        self._call = host_call.load().HostCall(self.n.data_ptr(), self._serve)
        self._call.start()
        self.flag = alloc_pinned_tensor(1, dtype=torch.int32)
        self.flag.zero_()
        self._kernel = _KERNEL and hasattr(self._call, "ready_word")
        self._closed = False
        atexit.register(self.close)

    def resize(self, width: int) -> None:
        """Buffers for up to ``width`` misses per layer; never while a graph is being captured (pinned allocation is illegal there)."""
        self.width = int(width)
        self.ids = alloc_pinned_tensor(self.width, dtype=torch.int32)
        self.slots = alloc_pinned_tensor(self.width, dtype=torch.int32)
        self.ids.zero_()
        self.slots.zero_()
        self._ids, self._slots = self.ids.numpy(), self.slots.numpy()

    def _serve(self, task: int) -> None:
        """Host thread: admit the layer ``task - 1``'s misses; never raises."""
        n = 0
        try:
            layer = task - 1
            n = int(self._miss_n[0]) if self.pf_width else int(self._n[0])
            with torch.inference_mode():
                if n:
                    self._slots[:n] = self.tier.ensure(layer, self._ids[:n].tolist())
                if self.pf_width and int(self._pf_n[0]):
                    ahead = min(self.pf_ahead, len(self.tier.layer_layout) - 1 - layer)
                    for d, row in enumerate(self._pf_ids.reshape(-1, self.pf_width)[:ahead], start=1):
                        self.tier.prefetch(layer + d, row.tolist())
        except BaseException as exc:
            self._slots[:n] = 0
            if self.error is None:
                self.error = exc

    def record(self, layer_id: int, num_indices: torch.Tensor, src_indices: torch.Tensor, width: int, lookahead=None) -> None:
        """Append layer ``layer_id``'s admission to the stream being captured; ``src_indices[:width]`` holds expert ids on entry, pool slots on exit.

        ``lookahead`` is ``(layer, predicted ids [D, K], pending count)``: the host thread also starts reading the predicted experts of the next D layers."""
        if width > self.width:
            raise RuntimeError(f"disk tier: a graph admits {width} experts per layer but the admission buffers hold {self.width}")
        if self._kernel and lookahead is None and not self.pf_width:
            _admit_kernel[(1,)](
                num_indices, src_indices, self.ids, self.slots, self.n, self.flag, self._call.ready_word(), self._call.done_word(), layer_id + 1,
                MAX_SPIN=_MAX_SPIN, BLOCK=triton.next_power_of_2(width), num_warps=4,
            )
            return
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if lookahead is None:
            self.n.copy_(num_indices, non_blocking=True)
            if self.pf_width:  # this layer predicts nothing: the host thread must not read the previous layer's request
                self.miss_n.copy_(num_indices, non_blocking=True)
                self.pf_n.copy_(self._zero, non_blocking=True)
        else:
            _, pred_ids, pending = lookahead
            ahead, k = pred_ids.shape
            if self.pf_width != k or ahead > self.pf_ahead:
                raise RuntimeError(f"disk tier: a lookahead of {ahead}x{k} ids does not fit the sized {self.pf_ahead}x{self.pf_width}")
            self.miss_n.copy_(num_indices, non_blocking=True)
            self.pf_n.copy_(pending, non_blocking=True)
            self.pf_ids[: ahead * k].copy_(pred_ids.reshape(-1), non_blocking=True)
            self.n.copy_(num_indices + pending, non_blocking=True)
        self.ids[:width].copy_(src_indices[:width], non_blocking=True)
        self._call.submit(stream, layer_id + 1)
        self._call.wait(stream)
        src_indices[:width].copy_(self.slots[:width], non_blocking=True)

    def size_lookahead(self, ahead: int, k: int) -> None:
        """Pinned buffers for ``ahead`` rows of ``k`` predicted ids; before any graph is captured (pinned allocation is illegal there)."""
        self.pf_width, self.pf_ahead = int(k), int(ahead)
        self.pf_ids = alloc_pinned_tensor(ahead * k, dtype=torch.int32)
        self.pf_ids.zero_()
        self._pf_ids = self.pf_ids.numpy()

    def take_error(self) -> BaseException | None:
        if self.flag[0]:
            self.flag[0] = 0
            if self.error is None:
                self.error = TimeoutError("disk tier: an admission kernel waited for the host thread and gave up")
        exc, self.error = self.error, None
        return exc

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._call.stop()


__all__ = ["GraphAdmission"]
