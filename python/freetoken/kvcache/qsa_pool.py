"""QSA compressed-block sparse KV pool: paged GQA K/V + compressed index keys + pending ring.

Qwen3.8-Flash-Next scores whole ``index_ratio``-token groups instead of single tokens, so
its indexer slab holds ONE compressed key row per group, addressed by ``slot //
index_ratio``. Because ``page_size % index_ratio == 0``, a group's tokens always live in one
page at consecutive slots, which makes that division well-defined: the compressed rows are a
1/ratio shadow of the K/V pages and follow page sharing and eviction for free -- no
allocator, no free, no clear (SGLang qsa_kv_pool / vLLM compressed-region precedent).

Two tiers ride alongside the shadow slab and are NOT per-token:
- ``pending_ring``: the last ``ring_capacity`` pre-RoPE index keys of each running request (sized by ``ring_capacity_for``), indexed by ``Req.table_idx``. A group that straddles two forwards (chunked prefill, and
  every decode step) reads its already-consumed members from here. Never cleared: a new
  tenant of a table_idx starts at a group boundary (cached_len is 0 or a page multiple), so
  its first closing group takes every member from its own forward.
- scratch rows at ``cmp_scratch_base``: one row per request slot, the write target for rows
  whose group does not close in this forward, so the compress kernel scatters unconditionally
  with no negative index and no cross-row conflict (DSV4 precedent).

The slab is amortized into the per-token KV price (``unit_bytes``); the ring and scratch are
fixed and priced through ``kv_cost``'s ``fixed_cache_size``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from freetoken.utils import div_even

from .format import NONE, QSA_KV_FORMATS, KVFormat
from .mha_pool import MHAKVCache
from .qsa_tier import QSAKVTier, page_bytes, tier_mb

# The pending ring is always 2-byte (compute dtype); the compressed slab is 2-byte or e4m3 (qsa_index_bytes).
_INDEX_DTYPE_BYTES = 2
# t/h/w int32 rope position kept per KV slot on mrope models
_ROPE_POS_BYTES = 3 * 4


class QSAKVCache(MHAKVCache):
    """MHA paged pool + the compressed index-key slab + the per-request pending ring.

    ``cmp_k_cache(slot)`` is row-flat ``[num_pages * page_size // index_ratio + num_req_slots,
    index_head_dim]``: row ``r < cmp_scratch_base`` holds the compressed key of the token group
    whose K/V slots are ``[r * index_ratio, (r + 1) * index_ratio)``, and the rows from
    ``cmp_scratch_base`` on are the per-request-slot scratch sinks. ``slot`` is the sparse
    layer's order in the attention backend, same convention as BSAKVCache/DSAKVCache.
    """

    kv_formats = QSA_KV_FORMATS

    @classmethod
    def ring_capacity_for(cls, index_ratio: int, num_speculative_tokens: int = 0) -> int:
        """Ring depth: one row per pending position, keyed ``position % capacity``; spec decode widens by the draft depth (vLLM sizing)."""
        return index_ratio * math.ceil((index_ratio + num_speculative_tokens) / index_ratio)

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        index_head_dim: int,
        num_index_layers: int,
        index_ratio: int,
        num_req_slots: int,
        ring_capacity: int | None = None,
        layer_ids: Sequence[int] | None = None,
        mrope: bool = False,
        kv_cache_dtype: str = "model",
        kv_format: KVFormat = NONE,
        index_fp8: bool = False,
    ) -> None:
        if kv_cache_dtype not in ("model", "auto", "turboquant_4bit_nc"):
            raise ValueError(f"QSA KV cache supports the model dtype or turboquant_4bit_nc, got {kv_cache_dtype!r}")
        if index_ratio < 1 or page_size % index_ratio != 0:
            # slot // index_ratio only names one group when a group never straddles a page.
            raise ValueError(
                f"QSA needs page_size ({page_size}) divisible by index_ratio ({index_ratio})"
            )
        if ring_capacity is None:
            ring_capacity = self.ring_capacity_for(index_ratio)
        if ring_capacity < index_ratio:
            # A closing group reads up to index_ratio - 1 past members plus this forward's.
            raise ValueError(
                f"QSA needs ring_capacity ({ring_capacity}) >= index_ratio ({index_ratio})"
            )
        # The pending ring rides the compute dtype (the model's index_k is engine-dtype). The KV cost
        # model budgets 2 bytes per ring element (kv_cost); keep the two in lockstep.
        assert dtype.itemsize == _INDEX_DTYPE_BYTES, (
            f"QSA pending ring budgets 2 bytes per element (kv_cost); got {dtype}"
        )
        self._index_head_dim = index_head_dim
        self._num_index_layers = num_index_layers
        self._index_ratio = index_ratio
        self._num_req_slots = num_req_slots
        self._ring_capacity = ring_capacity
        self._index_dtype = dtype
        self._index_fp8 = index_fp8
        self._page_size = page_size
        self._mrope = mrope
        super().__init__(
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            layer_ids=layer_ids,
            kv_cache_dtype=kv_cache_dtype,
            kv_format=kv_format,
        )
        self._zero_kv_slabs()
        self._alloc_index_tiers(num_pages)

    # ------------------------------------------------------------------ host tier (FT_QSA_KV_TIER_MB)
    tier: QSAKVTier | None = None

    def _allocate(self, num_pages: int) -> None:
        mb = tier_mb()
        if not mb:
            self.tier = None
            super()._allocate(num_pages)
            return
        # The K/V codes and their metadata live in pinned host RAM (same layout as the GPU pool); the GPU holds a cache
        self._num_pages = num_pages
        self._storage_shape = (num_pages * self._page_size, self._local_kv_heads, self._head_dim)
        shape = (self._num_storage_layers, num_pages, self._page_size, self._local_kv_heads, self._head_dim // 2)
        meta = shape[:-1]
        self._kv_buffer = None
        self._k_buffer = torch.zeros(shape, dtype=torch.uint8, pin_memory=True)
        self._v_buffer = torch.zeros(shape, dtype=torch.uint8, pin_memory=True)
        self._k_scale = torch.zeros(meta, dtype=torch.float16, pin_memory=True)
        self._v_scale = torch.zeros(meta, dtype=torch.float16, pin_memory=True)
        self._v_zero = torch.zeros(meta, dtype=torch.float16, pin_memory=True)
        host = {"k": self._k_buffer, "v": self._v_buffer, "k_scale": self._k_scale, "v_scale": self._v_scale, "v_zero": self._v_zero}
        slots = (mb << 20) // page_bytes(self._page_size, self._local_kv_heads, self._head_dim)
        self.tier = QSAKVTier(host, slots, self._num_storage_layers, num_pages, self._device)

    def k_cache(self, index: int) -> torch.Tensor:
        return super().k_cache(index) if self.tier is None else self.tier.cache["k"]

    def v_cache(self, index: int) -> torch.Tensor:
        return super().v_cache(index) if self.tier is None else self.tier.cache["v"]

    def k_norm_cache(self, index: int) -> torch.Tensor | None:
        return super().k_norm_cache(index) if self.tier is None else self.tier.cache["k_scale"].view(-1, self._local_kv_heads)

    def v_scale_cache(self, index: int) -> torch.Tensor | None:
        return super().v_scale_cache(index) if self.tier is None else self.tier.cache["v_scale"].view(-1, self._local_kv_heads)

    def v_zero_cache(self, index: int) -> torch.Tensor | None:
        return super().v_zero_cache(index) if self.tier is None else self.tier.cache["v_zero"].view(-1, self._local_kv_heads)

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int) -> None:
        """With the tier, ``out_loc`` is in cache coordinates (QSAKVTier.prepare)."""
        if self.tier is None:
            super().store_kv(k, v, out_loc, layer_id)
            return
        from freetoken.kernel.triton.turboquant import store_turboquant_4bit_nc_cache

        heads, dim = self._local_kv_heads, self._head_dim
        if k.ndim == 2:
            k, v = k.reshape(k.shape[0], heads, dim), v.reshape(v.shape[0], heads, dim)
        c = self.tier.cache
        store_turboquant_4bit_nc_cache(
            k_cache=c["k"].view(-1, heads, dim // 2), v_cache=c["v"].view(-1, heads, dim // 2),
            k_norms=c["k_scale"].view(-1, heads), v_scales=c["v_scale"].view(-1, heads), v_zeros=c["v_zero"].view(-1, heads),
            indices=out_loc, k=k, v=v, rotation=self._rotation, centroids=self._centroids, midpoints=self._midpoints,
        )

    def dense_layer(self, layer_id: int) -> int:
        return self._dense(layer_id)

    def _zero_kv_slabs(self) -> None:
        # Defense-in-depth: the attend kernels pos-mask every K/V load (the real fix for
        # torch.empty's recycled NaN/Inf bit patterns), but a zeroed slab keeps any future
        # unmasked read finite instead of model-poisoning. One memset per (re)allocation.
        # TurboQuant has no fused slab: its code and metadata buffers are zeroed instead.
        if self._kv_buffer is not None:
            self._kv_buffer.zero_()
            return
        for buffer in (self._k_buffer, self._v_buffer, self._k_scale, self._v_scale, self._v_zero):
            if buffer is not None:
                buffer.zero_()

    def _alloc_index_tiers(self, num_pages: int) -> None:
        # ZERO-initialized: the score kernel reads whole rows of blocks unmasked and relies on
        # never-written tail rows dotting to a finite 0. Written rows are never cleared again,
        # so the kernel must clamp visible blocks to kvlen // index_ratio.
        self._cmp_scratch_base = num_pages * self._page_size // self._index_ratio
        self._cmp_k_buffer = torch.zeros(
            self._num_index_layers,
            self._cmp_scratch_base + self._num_req_slots,
            self._index_head_dim,
            dtype=torch.uint8 if self._index_fp8 else self._index_dtype,
            device=self._device,
        )
        self._pending_ring = torch.zeros(
            self._num_req_slots,
            self._num_index_layers,
            self._ring_capacity,
            self._index_head_dim,
            dtype=self._index_dtype,
            device=self._device,
        )
        # 3-axis rope position of every stored token: a compressed group ropes at its first token, which under mrope is not derivable from the logical position
        self._rope_positions = (
            torch.zeros(num_pages * self._page_size, 3, dtype=torch.int32, device=self._device)
            if self._mrope
            else None
        )

    def rebuild(self, num_pages: int) -> None:
        # Free the index tiers BEFORE the K/V realloc (super().rebuild frees + syncs +
        # empty_cache), then re-derive them at the new page count. If the index alloc itself
        # fails (OOM), null the K/V slab too and re-raise: a pool with a grown K/V slab and no
        # index slab would mis-serve silently. Rebuild is idle-only, so zeroing the ring here
        # cannot drop a live request's pending members.
        self._cmp_k_buffer = None
        self._pending_ring = None
        self._rope_positions = None
        super().rebuild(num_pages)
        self._zero_kv_slabs()
        try:
            self._alloc_index_tiers(num_pages)
        except Exception:
            self._kv_buffer = None
            self._k_buffer = None
            self._v_buffer = None
            self._k_scale = self._v_scale = self._v_zero = None
            self._scale_buffer = None
            raise

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        from .base import spec_kv_bytes_per_token
        from freetoken.attention import AttnType

        num_req_slots = config.max_running_req + 1
        num_spec = 0 if getattr(config, "speculative_algorithm", None) is None else int(config.speculative_num_draft_tokens)
        per_token = 0
        fixed = 0
        for spec in config.model_config.kv_cache_group_specs():
            if spec.is_swa:
                continue
            per_token += spec_kv_bytes_per_token(spec, config, getattr(config, "kv_format", NONE))
            if spec.attn_type is AttnType.QSA:
                # One index-key row = all index layers at one position; a request slot holds a ring and one scratch slab row.
                row = spec.index_head_dim * spec.num_index_layers
                # the ring holds the rows a verify may reject: the in-tree drafter's depth or freetoken.spec's rows
                spec_rows = max(num_spec, getattr(config, "decode_rows_per_req", 1) - 1)
                ring = cls.ring_capacity_for(spec.index_ratio, spec_rows)
                fixed += num_req_slots * row * (ring * _INDEX_DTYPE_BYTES + qsa_index_bytes(config))
                if config.model_config.model_is_mrope:
                    per_token += _ROPE_POS_BYTES
        if getattr(config, "kv_cache_dtype", "model") == "turboquant_4bit_nc":
            # One fixed Hadamard matrix, Gaussian codebook and centroid boundaries per pool (as MHAKVCache.kv_cost).
            head_dim = next(s.head_dim for s in config.model_config.kv_cache_group_specs() if not s.is_swa)
            fixed += (head_dim * head_dim + 16 + 15) * 4
            if tier_mb():
                # FT_QSA_KV_TIER_MB: the K/V pages live in host RAM; the GPU holds the index slab per page and a fixed cache
                for spec in config.model_config.kv_cache_group_specs():
                    if not spec.is_swa:
                        heads = div_even(spec.num_kv_heads, config.tp_info.size, allow_replicate=True)
                        per_token -= (spec.head_dim + 6) * heads * spec.num_layers
                fixed += tier_mb() << 20
        return per_token * config.page_size, fixed, config.page_size, 0

    def unit_bytes(self) -> tuple[int, int]:
        # Only the shadow slab scales with pages, and only its non-scratch rows; the ring and
        # the scratch rows are the fixed term kv_cost reports separately.
        kv, swa = super().unit_bytes()
        tokens = self._num_pages * self._page_size
        slab = (
            self._num_index_layers
            * self._cmp_scratch_base
            * self._index_head_dim
            * self._cmp_k_buffer.element_size()
        )
        return kv + slab // tokens + (_ROPE_POS_BYTES if self._mrope else 0), swa

    def cmp_k_cache(self, slot: int) -> torch.Tensor:
        """Compressed index keys of one sparse layer: ``[rows, index_head_dim]``, e4m3 codes in uint8 when ``index_fp8``."""
        return self._cmp_k_buffer[slot]

    @property
    def index_fp8(self) -> bool:
        return self._index_fp8

    def pending_ring(self, slot: int) -> torch.Tensor:
        """One sparse layer's pending ring: ``[num_req_slots, ring_capacity, index_head_dim]``."""
        return self._pending_ring[:, slot]

    @property
    def rope_positions(self) -> torch.Tensor:
        """``[num_tokens, 3]`` int32 t/h/w rope position per KV slot (written by the QSA backend)."""
        assert self._rope_positions is not None, "rope positions are only kept on mrope models"
        return self._rope_positions

    @property
    def cmp_scratch_base(self) -> int:
        """First scratch row of ``cmp_k_cache``; row ``cmp_scratch_base + table_idx`` sinks a
        forward whose group does not close."""
        return self._cmp_scratch_base

    @property
    def index_ratio(self) -> int:
        return self._index_ratio

    @property
    def index_head_dim(self) -> int:
        return self._index_head_dim

    @property
    def ring_capacity(self) -> int:
        return self._ring_capacity

    @property
    def num_req_slots(self) -> int:
        return self._num_req_slots


def qsa_index_bytes(config) -> int:
    """Bytes per element of the compressed index-key slab."""
    return 1 if getattr(config, "indexer_kv_dtype", "auto") == "fp8" else _INDEX_DTYPE_BYTES


__all__ = ["QSAKVCache", "qsa_index_bytes"]
