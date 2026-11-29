"""Host-RAM second tier for hybrid-radix GDN snapshots (FT_LINEAR_STATE_SPILL=N).

The GPU keeps its small snapshot cache. When ``HybridRadixCache.evict_mamba`` takes the snapshot of a sequence's
last cached boundary (a leaf), the state goes to one of ``N`` pinned host buffers instead of being dropped, and the
node keeps its KV pages. A later match that ends on that node copies the state back into a free slot, so a second
agent whose snapshot was pushed out by the first resumes from its own boundary instead of re-prefilling its whole
context. One snapshot is every GDN layer's conv + recurrent state (and any slot states) for one slot.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch


def spill_capacity() -> int:
    return int(os.getenv("FT_LINEAR_STATE_SPILL", "0") or 0)


class HostStateSpill:
    def __init__(self, pool, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("FT_LINEAR_STATE_SPILL must be positive")
        self.pool = pool
        self.capacity = capacity
        self.buffers: Optional[Dict[str, torch.Tensor]] = None  # allocated on the first spill
        self.free: List[int] = list(range(capacity))
        self.saved = self.loaded = 0

    def _states(self) -> Dict[str, torch.Tensor]:
        # Resolved on use: a pool rebuild may replace the storage.
        pool = self.pool
        return {"conv": pool.conv_states, "recurrent": pool.recurrent_states,
                **{"slot." + name: t for name, t in pool.slot_states.items()}}

    @property
    def bytes_per_snapshot(self) -> int:
        return sum(t.nbytes // t.shape[1] for t in self._states().values())

    def _sync(self) -> None:
        if self.pool.recurrent_states.is_cuda:
            torch.cuda.synchronize(self.pool.recurrent_states.device)

    def save(self, slot: int) -> Optional[int]:
        """Copy ``slot``'s state to a free host buffer; its index, or None when all are taken."""
        if not self.free:
            return None
        states = self._states()
        if self.buffers is None:
            pin = self.pool.recurrent_states.is_cuda
            self.buffers = {name: torch.empty((self.capacity, t.shape[0], *t.shape[2:]), dtype=t.dtype, pin_memory=pin)
                            for name, t in states.items()}
        idx = self.free.pop()
        self._sync()  # the forward that wrote the slot may still be running on another stream
        for name, t in states.items():
            buf = self.buffers[name][idx]
            for layer in range(t.shape[0]):  # per layer: each [layer, slot] block is contiguous, no GPU temporary
                buf[layer].copy_(t[layer, slot], non_blocking=True)
        self._sync()  # the slot is reused as soon as the caller frees it
        self.saved += 1
        return idx

    def load(self, idx: int, slot: int) -> None:
        for name, t in self._states().items():
            buf = self.buffers[name][idx]
            for layer in range(t.shape[0]):
                t[layer, slot].copy_(buf[layer], non_blocking=True)
        self._sync()  # the host buffer goes back to the free list right after
        self.loaded += 1

    def release(self, idx: int) -> None:
        assert idx not in self.free, idx
        self.free.append(idx)

    def reset(self) -> None:
        self.free = list(range(self.capacity))


__all__ = ["HostStateSpill", "spill_capacity"]
