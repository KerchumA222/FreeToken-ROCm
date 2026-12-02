"""Disk tier for GGUF routed experts: a bounded pinned host cache that reads its misses straight from the GGUF files.

The offload cache normally holds every expert in pinned host banks, so host RAM bounds the model size.
A GGUF needs no repacked spill file to lift that bound: expert ``e`` of ``blk.N.ffn_{gate,up,down}_exps`` is the contiguous byte range
``offset + e * rows * row_bytes`` of the file that holds the tensor, and a bank row is those bytes (gate then up for ``gate_up``).
``GgufExpertStore`` resolves and reads those ranges; ``HostExpertTier`` keeps a bounded LRU of them in pinned memory, one pool per
slot layout (layers keep their own ggml types, so pools of different row widths cannot share slots).

Reads bypass the page cache by default (``O_DIRECT`` with a page-aligned bounce buffer, since GGUF aligns tensors to 32 bytes only):
the point of the tier is to run models bigger than RAM, where page-cached expert bytes only push out what the process needs.
``FREETOKEN_DISK_TIER_IO=buffered`` reads through the page cache and drops the range afterwards; filesystems without O_DIRECT fall back to it.
"""

from __future__ import annotations

import mmap
import time
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from freetoken.moe import route_bias
from freetoken.utils import init_logger

logger = init_logger(__name__)

_BLK = 4096


@dataclass(frozen=True)
class _Part:
    """One tensor's share of an expert row block: ``nbytes`` per expert, expert ``e`` at ``offset + e * nbytes`` of ``path``."""

    path: str
    offset: int
    nbytes: int


def gguf_expert_parts(model_path: str, num_layers: int, *, first_layer: int = 0) -> dict[str, list[list[_Part]]]:
    """Per bank, per layer: the file ranges that make up one expert's row block, in bank row order."""
    from freetoken.models.gguf.experts import expert_block
    from freetoken.models.gguf.reader import gguf_tensor_index

    index = gguf_tensor_index(model_path)
    parts: dict[str, list[list[_Part]]] = {"gate_up": [], "down": []}
    for layer in range(num_layers):
        blk, sfx = expert_block(index, first_layer, layer)
        fused = f"{blk}.ffn_gate_up_exps.weight"
        names = {
            "gate_up": [fused] if fused in index else [f"{blk}.ffn_gate_exps{sfx}.weight", f"{blk}.ffn_up_exps{sfx}.weight"],
            "down": [f"{blk}.ffn_down_exps{sfx}.weight"],
        }
        for bank, tensors in names.items():
            row = []
            for name in tensors:
                info = index[name]
                experts = info.ne[-1]
                if info.nbytes % experts:
                    raise ValueError(f"{name}: {info.nbytes} bytes do not split into {experts} experts")
                row.append(_Part(info.path, info.offset, info.nbytes // experts))
            parts[bank].append(row)
    return parts


class _Reader:
    """Positional reads of byte ranges, page-cache-avoiding where the filesystem allows it."""

    def __init__(self, mode: str | None = None):
        mode = (mode or os.environ.get("FREETOKEN_DISK_TIER_IO", "direct")).strip().lower()
        if mode not in ("direct", "buffered"):
            raise ValueError(f"FREETOKEN_DISK_TIER_IO must be direct or buffered, got {mode!r}")
        self.mode = mode
        self._fds: dict[str, tuple[int, bool]] = {}
        self._lock = threading.Lock()
        self._local = threading.local()

    def _fd(self, path: str) -> tuple[int, bool]:
        got = self._fds.get(path)
        if got is not None:
            return got
        with self._lock:
            got = self._fds.get(path)
            if got is not None:
                return got
            direct = False
            if self.mode == "direct" and hasattr(os, "O_DIRECT"):
                try:
                    got = (os.open(path, os.O_RDONLY | os.O_DIRECT), True)
                    direct = True
                except OSError as exc:
                    logger.warning(f"disk tier: O_DIRECT unavailable for {path} ({exc}); reading through the page cache")
            if not direct:
                fd = os.open(path, os.O_RDONLY)
                if hasattr(os, "posix_fadvise"):
                    # an expert is read whole and its neighbours are other experts, so readahead only fetches bytes nobody asked for
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                got = (fd, False)
            self._fds[path] = got
            return got

    def _bounce(self, nbytes: int) -> memoryview:
        buf = getattr(self._local, "buf", None)
        if buf is None or len(buf) < nbytes:
            buf = mmap.mmap(-1, -(-nbytes // _BLK) * _BLK)  # anonymous mmaps are page aligned, as O_DIRECT needs
            self._local.buf = buf
        return memoryview(buf)

    def read(self, path: str, offset: int, dst: memoryview) -> None:
        """Fill ``dst`` with ``len(dst)`` bytes of ``path`` at ``offset``."""
        fd, direct = self._fd(path)
        n = len(dst)
        if not direct:
            got = os.preadv(fd, [dst], offset)
            if got != n:
                raise OSError(f"short read: {got} of {n} bytes at {offset} in {path}")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, offset, n, os.POSIX_FADV_DONTNEED)
            return
        start = offset - offset % _BLK
        end = -(-(offset + n) // _BLK) * _BLK
        bounce = self._bounce(end - start)
        done = 0
        while start + done < offset + n:
            # the aligned span may run past EOF; a short read there is fine as long as it covers the range
            got = os.preadv(fd, [bounce[done : end - start]], start + done)
            if got <= 0:
                raise OSError(f"short read: {done} of {end - start} bytes at {start} in {path}")
            done += got
        dst[:] = bounce[offset - start : offset - start + n]

    def close(self) -> None:
        with self._lock:
            for fd, _ in self._fds.values():
                os.close(fd)
            self._fds.clear()


class GgufExpertStore:
    """Where each (bank, layer, expert) row block of a GGUF lives, and how to read it."""

    def __init__(self, model_path: str, num_layers: int, *, first_layer: int = 0, io_mode: str | None = None):
        self.model_path = model_path
        self.num_layers = num_layers
        self.parts = gguf_expert_parts(model_path, num_layers, first_layer=first_layer)
        self.banks = tuple(self.parts)
        self._reader = _Reader(io_mode)

    def append_layers(self, other: "GgufExpertStore") -> None:
        """Serve ``other``'s layers after this store's (an MTP draft head's experts, possibly from another file)."""
        if set(other.banks) != set(self.banks):
            raise ValueError(f"expert banks {other.banks} of {other.model_path} do not match {self.banks}")
        for bank in self.banks:
            self.parts[bank].extend(other.parts[bank])
        self.num_layers += other.num_layers
        other.close()

    @property
    def io_mode(self) -> str:
        return self._reader.mode

    def expert_bytes(self, bank: str, layer: int) -> int:
        return sum(p.nbytes for p in self.parts[bank][layer])

    def expert_ranges(self, bank: str, layer: int, expert: int, dst) -> list[tuple[str, int, memoryview]]:
        """The file ranges that make up expert ``expert``'s row block, each with the slice of ``dst`` it fills (a gate_up bank is two tensors)."""
        mv = memoryview(dst).cast("B")
        at, out = 0, []
        for p in self.parts[bank][layer]:
            out.append((p.path, p.offset + expert * p.nbytes, mv[at : at + p.nbytes]))
            at += p.nbytes
        return out

    def read_range(self, path: str, offset: int, dst: memoryview) -> None:
        self._reader.read(path, offset, dst)

    def read_expert(self, bank: str, layer: int, expert: int, dst) -> None:
        """Fill ``dst`` (a writable buffer of at least ``expert_bytes(bank, layer)`` bytes) with expert ``expert``'s row block."""
        for path, offset, view in self.expert_ranges(bank, layer, expert, dst):
            self.read_range(path, offset, view)

    def close(self) -> None:
        self._reader.close()


# FREETOKEN_DISK_TIER_SPLIT_PARTS=0 reads a bank's tensors one after another again
_SPLIT_PARTS = os.environ.get("FREETOKEN_DISK_TIER_SPLIT_PARTS", "1") != "0"


def _byte_view(t: torch.Tensor) -> np.ndarray:
    return t.view(torch.uint8).numpy().reshape(-1)


class HostExpertTier:
    """A bounded pinned host cache of routed experts over a ``GgufExpertStore``.

    ``layouts[g]`` is each bank's ``(dtype, row shape)`` for the layers ``layer_layout`` maps to ``g``; pool ``g`` holds
    ``capacities[g]`` experts of those layers, ``pools[g][k]`` shaped ``[capacity, *row shape]`` like a full host bank, so the offload
    cache's copy plan reads a pool slot exactly as it reads an expert row of a complete bank.
    Each pool is an LRU over ``layer * num_experts + expert``; the slots one ``ensure`` hands out are never its own eviction victims.
    The caller must not let a pool slot be overwritten while a device copy still reads it (the offload cache syncs on the miss count first).
    """

    def __init__(
        self,
        store: GgufExpertStore,
        num_experts: int,
        bank_names: tuple[str, ...],
        layouts: list[tuple[tuple[torch.dtype, tuple[int, ...]], ...]],
        layer_layout: list[int],
        capacities: list[int],
        *,
        pin: bool | None = None,
        workers: int | None = None,
    ):
        assert len(capacities) == len(layouts), (capacities, len(layouts))
        assert set(bank_names) == set(store.banks), (bank_names, store.banks)
        self.store = store
        self.num_experts = num_experts
        self.bank_names = tuple(bank_names)
        self.layer_layout = list(layer_layout)
        self.capacities = [min(int(c), num_experts * self.layer_layout.count(g)) for g, c in enumerate(capacities)]
        if min(self.capacities) < 1:
            raise ValueError(f"every host pool needs at least one slot, got {self.capacities}")
        for layer, g in enumerate(self.layer_layout):
            for k, name in enumerate(self.bank_names):
                dtype, shape = layouts[g][k]
                want = int(np.prod(shape)) * dtype.itemsize
                if store.expert_bytes(name, layer) != want:
                    raise ValueError(f"layer {layer} {name}: {store.expert_bytes(name, layer)} bytes per expert on disk, the bank row is {want}")
        if pin is None:
            pin = torch.cuda.is_available()

        def alloc(n: int, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
            if pin:
                from freetoken.kernel.pinned import alloc_pinned_tensor

                return alloc_pinned_tensor(n, *shape, dtype=dtype)
            return torch.empty((n, *shape), dtype=dtype)

        self.pools = [[alloc(cap, dtype, shape) for dtype, shape in layout] for cap, layout in zip(self.capacities, layouts)]
        # prefill reads its pool misses here, at row == expert id; one buffer per bank serves every layout (the widest fits)
        stage_bytes = [num_experts * max(int(np.prod(layout[k][1])) * layout[k][0].itemsize for layout in layouts) for k in range(len(self.bank_names))]
        self._stage = [alloc(n, torch.uint8, ()) for n in stage_bytes]
        self._layouts, self._alloc, self._stage_bytes = layouts, alloc, stage_bytes
        self._stage_views = [
            [s[: num_experts * int(np.prod(shape)) * dtype.itemsize].view(dtype).view(num_experts, *shape) for s, (dtype, shape) in zip(self._stage, layout)]
            for layout in layouts
        ]
        # a second stage (FREETOKEN_DISK_TIER_PREFILL_AHEAD), allocated on first use: the look-ahead layer is read into one stage
        # while the other still feeds the current layer's copies
        self._stage_views_2: list | None = None
        self._lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in layouts]
        self._free: list[list[int]] = [list(range(cap - 1, -1, -1)) for cap in self.capacities]
        # [layer, expert] -> held in a pool slot; read by the opt-in host-tier routing bias (moe.route_bias)
        self.resident = torch.zeros(len(self.layer_layout), num_experts, dtype=torch.bool)
        self._resident_flat = self.resident.view(-1)
        # [layer, expert] -> held in a pool slot or being read into one (resident, plus prefetches nobody has demanded yet); the prefetch
        # predictor counts what is still absent from this, while the routing bias keeps reading ``resident``
        self.held = torch.zeros_like(self.resident)
        self._held_flat = self.held.view(-1)
        # [layer * num_experts + expert] -> pool slot holding it, or -1; pinned by ``pin_resident`` so a graph's GPU-side prefetch can read it
        self.slot_map = torch.full((len(self.layer_layout) * num_experts,), -1, dtype=torch.int32)
        self._slot_map_flat = self.slot_map
        workers = int(os.environ.get("FREETOKEN_DISK_TIER_READ_WORKERS", "8")) if workers is None else workers
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ft-disk-tier") if workers > 1 else None
        self.hits = self.misses = self.prefill_reads = 0
        # decode ensure() cost: seconds in the whole call and in its disk reads, and how many calls read anything (FT_MOE_STATS_EVERY)
        self.ensure_s = self.read_s = 0.0
        self.ensure_calls = self.read_calls = 0
        # prefetch: reads started ahead of demand into slots that are not yet in the LRU; only the one host thread that calls
        # ensure / prefetch mutates the LRU, free list and these dicts (read workers only fill slot memory)
        self._prefetch_pool = ThreadPoolExecutor(max_workers=max(1, workers // 2), thread_name_prefix="ft-disk-prefetch") if workers > 1 else None
        self._inflight: dict[int, tuple[int, int, list]] = {}  # fid -> (pool, slot, futures)
        self._unused: set[int] = set()  # prefetched, read, never demanded
        self._recent: list[set[int]] = [set() for _ in layouts]  # slots the latest ensure returned, per pool
        self.prefetch_started = self.prefetch_hits = self.prefetch_wasted = 0
        self.host_bytes = sum(t.numel() * t.element_size() for pools in self.pools for t in pools) + sum(s.numel() for s in self._stage)

    def pin_resident(self) -> None:
        """Hold ``resident`` in pinned memory, which a captured copy can read at replay (the host thread updates it between layers)."""
        from freetoken.kernel.pinned import alloc_pinned_tensor

        pinned = alloc_pinned_tensor(*self.resident.shape, dtype=torch.bool)
        pinned.copy_(self.resident)
        self.resident = pinned
        self._resident_flat = pinned.view(-1)
        held = alloc_pinned_tensor(*self.held.shape, dtype=torch.bool)
        held.copy_(self.held)
        self.held = held
        self._held_flat = held.view(-1)
        slot_map = alloc_pinned_tensor(*self.slot_map.shape, dtype=torch.int32)
        slot_map.copy_(self.slot_map)
        self.slot_map = self._slot_map_flat = slot_map

    def pool(self, layer: int, bank: int) -> torch.Tensor:
        return self.pools[self.layer_layout[layer]][bank]

    def stage(self, layer: int, bank: int, index: int = 0) -> torch.Tensor:
        if index == 0:
            return self._stage_views[self.layer_layout[layer]][bank]
        if self._stage_views_2 is None:
            second = [self._alloc(n, torch.uint8, ()) for n in self._stage_bytes]
            self.host_bytes += sum(t.numel() for t in second)
            self._stage_views_2 = [
                [t[: self.num_experts * int(np.prod(shape)) * dtype.itemsize].view(dtype).view(self.num_experts, *shape) for t, (dtype, shape) in zip(second, layout)]
                for layout in self._layouts
            ]
        return self._stage_views_2[self.layer_layout[layer]][bank]

    def _fid(self, layer: int, expert: int) -> int:
        return layer * self.num_experts + expert

    def slot_of(self, layer: int, expert: int) -> int:
        """The pool slot holding this expert, or -1; does not touch recency."""
        return self._lru[self.layer_layout[layer]].get(self._fid(layer, expert), -1)

    def _read(self, jobs: list[tuple[int, int, int, torch.Tensor]]) -> None:
        """Run (layer, expert, bank, destination row) reads, concurrently when there is a pool: a layer's reads are latency bound."""

        if _SPLIT_PARTS:
            # one read per tensor: a gate_up bank is two file ranges, and reading them one after the other kept a one-expert miss at
            # the disk's queue depth 1-2 (about 2.6 GB/s) when three requests in flight reach about 5 GB/s
            ranges = [r for layer, expert, k, dst in jobs for r in self.store.expert_ranges(self.bank_names[k], layer, expert, _byte_view(dst))]
            if self._pool is not None and len(ranges) > 1:
                list(self._pool.map(lambda r: self.store.read_range(*r), ranges))
            else:
                for r in ranges:
                    self.store.read_range(*r)
            return

        def one(job) -> None:
            layer, expert, k, dst = job
            self.store.read_expert(self.bank_names[k], layer, expert, _byte_view(dst))

        if self._pool is not None and len(jobs) > 1:
            list(self._pool.map(one, jobs))
        else:
            for job in jobs:
                one(job)

    def _settle(self, fid: int, *, wait: bool) -> bool:
        """Move a finished prefetch into its pool's LRU (oldest end, not resident); False while its reads are still running unless ``wait``."""
        g, slot, futures = self._inflight[fid]
        if not wait and not all(f.done() for f in futures):
            return False
        del self._inflight[fid]
        try:
            for f in futures:
                f.result()
        except BaseException:
            self._free[g].append(slot)  # the row is not filled; never hand it out as cached
            self._held_flat[fid] = False
            return False
        self._lru[g][fid] = slot
        self._slot_map_flat[fid] = slot
        self._lru[g].move_to_end(fid, last=False)
        self._unused.add(fid)
        return True

    def _reap(self) -> None:
        for fid in [f for f in self._inflight if all(x.done() for x in self._inflight[f][2])]:
            self._settle(fid, wait=False)

    def drain(self) -> None:
        """Wait for every prefetch read and settle it (before anything that reads the pools wholesale)."""
        for fid in list(self._inflight):
            self._settle(fid, wait=True)

    def prefetch(self, layer: int, experts: list[int]) -> int:
        """Start reading ``experts`` of ``layer`` into pool slots in the background; returns the reads started.

        A prefetched expert is invisible to ``resident`` (the routing bias) until an ``ensure`` demands it, so prefetching never changes
        routing. It claims free slots first, then the oldest entries, never the slots the latest ``ensure`` handed out."""
        if self._prefetch_pool is None:
            return 0
        self._reap()
        g = self.layer_layout[layer]
        lru, free, recent = self._lru[g], self._free[g], self._recent[g]
        started = 0
        for e in experts:
            fid = self._fid(layer, e)
            if fid in lru or fid in self._inflight:
                continue
            if free:
                slot = free.pop()
            else:
                victim = next((f for f, s in lru.items() if s not in recent), None)
                if victim is None:
                    break
                slot = lru.pop(victim)
                self._resident_flat[victim] = False
                self._held_flat[victim] = False
                self._slot_map_flat[victim] = -1
                if victim in self._unused:
                    self._unused.discard(victim)
                    self.prefetch_wasted += 1

            def one(job) -> None:
                lyr, exp, k, dst = job
                self.store.read_expert(self.bank_names[k], lyr, exp, _byte_view(dst))

            futures = [self._prefetch_pool.submit(one, (layer, e, k, self.pools[g][k][slot])) for k in range(len(self.bank_names))]
            self._inflight[fid] = (g, slot, futures)
            self._held_flat[fid] = True
            started += 1
        self.prefetch_started += started
        return started

    def ensure(self, layer: int, experts: list[int]) -> list[int]:
        """Pool slots holding ``experts`` (distinct), reading the misses from disk; most recently used afterwards."""
        t_start = time.perf_counter()
        g = self.layer_layout[layer]
        lru, free = self._lru[g], self._free[g]
        if self._inflight:
            for e in experts:  # a read already under way for this expert is waited for, not repeated
                fid = self._fid(layer, e)
                if fid in self._inflight:
                    self._settle(fid, wait=True)
            self._reap()
        if len(experts) > self.capacities[g]:
            raise RuntimeError(
                f"disk tier: layer {layer} needs {len(experts)} experts at once but its host pool holds {self.capacities[g]}; raise --moe-host-cache-mem"
            )
        slots, protected, missing = [], set(), []
        for pos, e in enumerate(experts):
            fid = self._fid(layer, e)
            slot = lru.get(fid)
            if slot is None:
                missing.append(pos)
                slots.append(-1)
            else:
                lru.move_to_end(fid)
                protected.add(slot)
                slots.append(slot)
                if fid in self._unused:
                    self._unused.discard(fid)
                    self.prefetch_hits += 1
                    self.resident[layer, e] = True
        self.hits += len(experts) - len(missing)
        self.misses += len(missing)
        if not missing:
            self._recent[g] = set(slots)
            self.ensure_calls += 1
            self.ensure_s += time.perf_counter() - t_start
            return slots
        jobs = []
        for pos in missing:
            victim_fid = None
            if free:
                slot = free.pop()
            else:
                victim_fid = next(f for f, s in lru.items() if s not in protected)
                slot = lru.pop(victim_fid)
                self._resident_flat[victim_fid] = False
                self._held_flat[victim_fid] = False
                self._slot_map_flat[victim_fid] = -1
            protected.add(slot)
            slots[pos] = slot
            if victim_fid is not None and victim_fid in self._unused:
                self._unused.discard(victim_fid)
                self.prefetch_wasted += 1
            jobs += [(layer, experts[pos], k, self.pools[g][k][slot]) for k in range(len(self.bank_names))]
        t_read = time.perf_counter()
        try:
            self._read(jobs)
        except BaseException:
            free.extend(slots[pos] for pos in missing)  # the rows are not filled; never hand them out as cached
            raise
        self.read_s += time.perf_counter() - t_read
        self.read_calls += 1
        for pos in missing:
            lru[self._fid(layer, experts[pos])] = slots[pos]
            self._slot_map_flat[self._fid(layer, experts[pos])] = slots[pos]
            self.resident[layer, experts[pos]] = True
            self.held[layer, experts[pos]] = True
        self._recent[g] = set(slots)
        self.ensure_calls += 1
        self.ensure_s += time.perf_counter() - t_start
        return slots

    def prefill(self, layer: int, experts: list[int], stage: int = 0) -> tuple[list[tuple[int, int]], list[int]]:
        """Make ``experts`` readable for a prefill: ``(hits, staged)`` where hits are ``(expert, pool slot)`` and staged experts sit in ``stage`` at row == expert id.

        Pool residents are reused without touching recency (a prefill scan must not reorder the decode LRU); misses fill free pool slots
        first, so a cold pool warms without evicting anything, and the rest are read into the stage."""
        self.drain()
        g = self.layer_layout[layer]
        lru, free = self._lru[g], self._free[g]
        hits, claimed, staged, jobs = [], [], [], []
        for e in experts:
            slot = lru.get(self._fid(layer, e))
            if slot is not None:
                hits.append((e, slot))
            elif free:
                slot = free.pop()
                claimed.append((e, slot))
                jobs += [(layer, e, k, self.pools[g][k][slot]) for k in range(len(self.bank_names))]
            else:
                staged.append(e)
                jobs += [(layer, e, k, self.stage(layer, k, stage)[e]) for k in range(len(self.bank_names))]
        try:
            self._read(jobs)
        except BaseException:
            free.extend(slot for _, slot in claimed)
            raise
        for e, slot in claimed:
            lru[self._fid(layer, e)] = slot
            self._slot_map_flat[self._fid(layer, e)] = slot
            lru.move_to_end(self._fid(layer, e), last=False)
            self.resident[layer, e] = True
            self.held[layer, e] = True
        self.prefill_reads += len(claimed) + len(staged)
        return hits + claimed, staged

    def prewarm(self) -> int:
        """Read experts into the free pool slots, layer by layer, until each pool is full, so decode never meets a cold slot; returns the experts read."""
        self.drain()
        warmed = 0
        layers_left = {g: self.layer_layout.count(g) for g in set(self.layer_layout)}
        for layer, g in enumerate(self.layer_layout):
            lru, free = self._lru[g], self._free[g]
            claimed = []
            # a pool is shared by every layer of its layout: each layer takes an equal share of the free slots, so the layers
            # after the first are not left with an empty pool
            quota = len(free) // layers_left[g]
            layers_left[g] -= 1
            favoured = route_bias.preferred_experts().get(layer, ())  # FT_ROUTE_PREFER_MAP: those experts fill the pool first
            for e in (*favoured, *(e for e in range(self.num_experts) if e not in favoured)) if favoured else range(self.num_experts):
                if not free or len(claimed) >= quota:
                    break
                if self._fid(layer, e) not in lru:
                    claimed.append((e, free.pop()))
            try:
                self._read([(layer, e, k, self.pools[g][k][slot]) for e, slot in claimed for k in range(len(self.bank_names))])
            except BaseException:
                free.extend(slot for _, slot in claimed)
                raise
            for e, slot in claimed:
                fid = self._fid(layer, e)
                lru[fid] = slot
                self._slot_map_flat[fid] = slot
                self.resident[layer, e] = True
                self.held[layer, e] = True
            warmed += len(claimed)
        return warmed

    def close(self) -> None:
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=True)
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.store.close()


def split_host_capacity(budget_bytes: int, layer_layout: list[int], slot_bytes: list[int], num_experts: int, min_slots: int,
                        wanted: list[int] | None = None) -> list[int]:
    """Slots per pool for a host budget: each layer gets an equal share of the bytes, so a pool's share follows its layer count.

    A pool that its layers' experts fill passes the rest of its share on to the other pools (a mixed-type checkpoint's narrow layers
    would otherwise leave RAM unused that the wide ones need). A pool never gets fewer than ``min_slots`` (the distinct experts one
    decode step can route a layer to) or more than its layers' experts.

    ``wanted`` (experts a pool's layers should hold, e.g. the favoured set of ``FT_ROUTE_PREFER_MAP``) is filled first, so a pool of
    wide experts is not left short of them by an equal split of the bytes; what is left of the budget then goes on as above."""
    layers = [layer_layout.count(g) for g in range(len(slot_bytes))]
    full = [n * num_experts for n in layers]
    caps = [0] * len(slot_bytes)

    def spread(left: int, limit: list[int]) -> None:
        open_pools = [g for g in range(len(slot_bytes)) if layers[g] and caps[g] < limit[g]]
        while open_pools and left > 0:
            weight = sum(layers[g] for g in open_pools)
            spent, saturated = 0, set()
            for g in open_pools:
                add = min(left * layers[g] // weight // slot_bytes[g], limit[g] - caps[g])
                caps[g] += add
                spent += add * slot_bytes[g]
                if caps[g] >= limit[g]:
                    saturated.add(g)
            if not saturated:
                break
            left -= spent
            open_pools = [g for g in open_pools if g not in saturated]

    if wanted is not None:
        spread(budget_bytes, [min(w, f) for w, f in zip(wanted, full)])
        budget_bytes -= sum(c * b for c, b in zip(caps, slot_bytes))
    spread(budget_bytes, full)
    return [int(min(max(c, min_slots), f)) for c, f in zip(caps, full)]


__all__ = ["GgufExpertStore", "HostExpertTier", "gguf_expert_parts", "split_host_capacity"]
