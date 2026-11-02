from __future__ import annotations

from typing import ClassVar, Sequence

import torch
from freetoken.distributed import get_tp_info
from freetoken.utils import div_even

from .base import BaseKVCachePool
from .format import NONE, ROW_SCALE_FORMATS, KVFormat


class MHAKVCache(BaseKVCachePool):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used in LLMs.

    ``layer_ids`` lets the pool back only a *subset* of the model's layers while
    callers keep indexing by their global ``layer_id``. Hybrid models (e.g. the
    Qwen3.5 GatedDeltaNet/full-attention stack) interleave linear-attention layers
    that hold no paged KV; passing the full-attention layer ids here allocates one
    storage slab per KV layer (not per model layer) and remaps the global id to its
    dense slot, avoiding a multiple-x over-allocation of unused slabs.
    """

    kv_formats: ClassVar[frozenset[str]] = ROW_SCALE_FORMATS

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        layer_ids: Sequence[int] | None = None,
        kv_cache_dtype: str = "model",
        kv_format: KVFormat = NONE,
    ) -> None:
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        self._num_layers = num_layers
        self.kv_format = kv_format
        self._dtype = dtype
        self._head_dim = head_dim
        if layer_ids is None:
            num_storage_layers = num_layers
            self._layer_map: list[int] | None = None
        else:
            num_storage_layers = len(layer_ids)
            layer_map = [-1] * num_layers
            for dense, global_id in enumerate(layer_ids):
                if global_id < 0 or global_id >= num_layers:
                    raise ValueError(f"KV layer id {global_id} outside [0, {num_layers})")
                layer_map[global_id] = dense
            self._layer_map = layer_map
        if kv_cache_dtype not in ("model", "auto", "q8_0", "turboquant_4bit_nc"):
            raise ValueError(f"unsupported KV cache dtype {kv_cache_dtype!r}")
        if kv_cache_dtype in ("q8_0", "turboquant_4bit_nc"):
            if kv_format.quantized:
                raise ValueError(f"--kv-cache-dtype {kv_cache_dtype} is an in-tree format and does not combine with {kv_format.name}")
            if dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(f"{kv_cache_dtype} KV cache requires float16 or bfloat16 model compute")
        if kv_cache_dtype == "q8_0" and head_dim % 32:
            raise ValueError(f"Q8_0 KV cache requires head_dim divisible by 32, got {head_dim}")
        if kv_cache_dtype == "turboquant_4bit_nc":
            if head_dim < 2 or head_dim & (head_dim - 1):
                raise ValueError(f"TurboQuant requires an even power-of-two head_dim, got {head_dim}")
            from freetoken.kernel.triton.turboquant import gaussian_centroids, hadamard_rotation

            self._rotation = hadamard_rotation(head_dim, device)
            self._centroids, self._midpoints = gaussian_centroids(head_dim)
            self._centroids = self._centroids.to(device=device).contiguous()
            self._midpoints = self._midpoints.to(device=device).contiguous()
        else:
            self._rotation = self._centroids = self._midpoints = None
        self.kv_cache_dtype = kv_cache_dtype
        self._compute_dtype = dtype
        self._num_storage_layers = num_storage_layers
        self._num_pages = num_pages
        self._page_size = page_size
        self._local_kv_heads = local_kv_heads
        self._device = device
        self._scale_buffer = None
        if self.in_tree_quant:
            self._allocate(num_pages)
        else:
            self._alloc(num_storage_layers, num_pages, page_size, local_kv_heads)

    @property
    def in_tree_quant(self) -> bool:
        """--kv-cache-dtype q8_0 / turboquant_4bit_nc: FreeToken-ROCm's own K/V codes, outside kv_format."""
        return self.kv_cache_dtype in ("q8_0", "turboquant_4bit_nc")

    def _allocate(self, num_pages: int) -> None:
        """The in-tree q8_0 / turboquant_4bit_nc storage: separate K and V codes plus their scales."""
        self._num_pages = num_pages
        self._storage_shape = (num_pages * self._page_size, self._local_kv_heads, self._head_dim)
        self._v_zero = None
        if self.kv_cache_dtype == "q8_0":
            shape = (
                self._num_storage_layers, num_pages, self._page_size,
                self._local_kv_heads, self._head_dim,
            )
            scale_shape = (*shape[:-1], self._head_dim // 32)
            self._kv_buffer = None
            self._k_buffer = torch.empty(shape, device=self._device, dtype=torch.int8)
            self._v_buffer = torch.empty_like(self._k_buffer)
            self._k_scale = torch.empty(scale_shape, device=self._device, dtype=torch.float16)
            self._v_scale = torch.empty_like(self._k_scale)
        else:
            shape = (
                self._num_storage_layers, num_pages, self._page_size,
                self._local_kv_heads, self._head_dim // 2,
            )
            meta_shape = (*shape[:-1],)
            self._kv_buffer = None
            self._k_buffer = torch.empty(shape, device=self._device, dtype=torch.uint8)
            self._v_buffer = torch.empty_like(self._k_buffer)
            self._k_scale = torch.empty(meta_shape, device=self._device, dtype=torch.float16)
            self._v_scale = torch.empty_like(self._k_scale)
            self._v_zero = torch.empty_like(self._k_scale)

    def _alloc(self, num_storage_layers: int, num_pages: int, page_size: int, local_kv_heads: int) -> None:
        self._num_pages = num_pages
        fmt = self.kv_format
        elem_dim = fmt.elem_dim(self._head_dim)
        # zeros: an unwritten e4m3 code can be NaN
        new = torch.zeros if fmt.quantized else torch.empty
        self._kv_buffer = new(
            (2, num_storage_layers, num_pages, page_size, local_kv_heads, elem_dim),
            device=self._device,
            dtype=fmt.elem_tensor_dtype(self._dtype),
        )
        self._scale_buffer = None
        self._k_scale = self._v_scale = self._v_zero = None
        if fmt.scale_dtype is not None:
            self._scale_buffer = torch.zeros(
                (2, num_storage_layers, num_pages * page_size, local_kv_heads, fmt.scale_dim(self._head_dim)),
                device=self._device,
                dtype=fmt.scale_store_dtype,
            )
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._storage_shape = (num_pages * page_size, local_kv_heads, elem_dim)

    def rebuild(self, num_pages: int) -> None:
        """Reallocate the KV buffer for ``num_pages`` pages IN PLACE.

        Storage layers, page_size and kv heads are taken from the existing buffer and
        head_dim from the pool; only the page count changes. Views and ``_storage_shape`` are
        refreshed. Object identity is preserved so cached backend references stay valid.
        """
        if self.in_tree_quant:
            device = self._device
            self._k_buffer = self._v_buffer = None
            self._k_scale = self._v_scale = self._v_zero = self._kv_buffer = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            self._allocate(num_pages)
            return
        _, num_storage_layers, _old_pages, page_size, local_kv_heads, _elem_dim = self._kv_buffer.shape
        device = self._device
        self._k_buffer = None
        self._v_buffer = None
        self._kv_buffer = None
        self._scale_buffer = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        self._alloc(num_storage_layers, num_pages, page_size, local_kv_heads)

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        from .base import spec_kv_bytes_per_token

        specs = [
            spec for spec in config.model_config.kv_cache_group_specs()
            if spec.num_layers and not spec.is_swa
        ]
        per_token = sum(spec_kv_bytes_per_token(spec, config, getattr(config, "kv_format", NONE)) for spec in specs)
        fixed = 0
        if getattr(config, "kv_cache_dtype", "auto") == "turboquant_4bit_nc":
            head_dim = specs[0].head_dim if specs else config.model_config.head_dim
            # One fixed Hadamard matrix, Gaussian codebook and centroid boundaries per pool.
            fixed = (head_dim * head_dim + 16 + 15) * 4
        return per_token * config.page_size, fixed, config.page_size, 0

    def rebuild_from_config(
        self, config, num_pages: int, *, num_swa_pages: int | None = None
    ) -> None:
        self.rebuild(num_pages + 1)  # +1 for the dummy page (matches create_kvcache_pool)

    def unit_bytes(self) -> tuple[int, int]:
        if self.in_tree_quant:
            tokens = self._num_pages * self._page_size
            if self._v_zero is not None:
                buffers = (self._k_buffer, self._v_buffer, self._k_scale, self._v_scale, self._v_zero)
            else:
                buffers = (self._k_buffer, self._v_buffer, self._k_scale, self._v_scale)
            return int(sum(b.numel() * b.element_size() for b in buffers)) // tokens, 0
        buf = self._kv_buffer
        tokens = int(buf.shape[2]) * int(buf.shape[3])
        total = int(buf.numel() * buf.element_size())
        if self._scale_buffer is not None:
            total += int(self._scale_buffer.numel() * self._scale_buffer.element_size())
        return total // tokens, 0

    def _dense(self, layer_id: int) -> int:
        if self._layer_map is None:
            return layer_id
        dense = self._layer_map[layer_id]
        if dense < 0:
            raise KeyError(f"layer {layer_id} has no paged KV storage")
        return dense

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[self._dense(index)]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[self._dense(index)]

    def k_scale_cache(self, index: int) -> torch.Tensor | None:
        if self._k_scale is None or self.kv_cache_dtype == "turboquant_4bit_nc":
            return None
        return self._k_scale[self._dense(index)].view(
            -1, self._local_kv_heads, self._head_dim // 32
        )

    def k_norm_cache(self, index: int) -> torch.Tensor | None:
        if self.kv_cache_dtype != "turboquant_4bit_nc" or self._k_scale is None:
            return None
        return self._k_scale[self._dense(index)].view(-1, self._local_kv_heads)

    def v_scale_cache(self, index: int) -> torch.Tensor | None:
        if self._v_scale is None:
            return None
        if self.kv_cache_dtype == "turboquant_4bit_nc":
            return self._v_scale[self._dense(index)].view(-1, self._local_kv_heads)
        return self._v_scale[self._dense(index)].view(
            -1, self._local_kv_heads, self._head_dim // 32
        )

    def v_zero_cache(self, index: int) -> torch.Tensor | None:
        if self._v_zero is None:
            return None
        return self._v_zero[self._dense(index)].view(-1, self._local_kv_heads)

    @property
    def turboquant_rotation(self) -> torch.Tensor | None:
        return self._rotation

    @property
    def turboquant_centroids(self) -> torch.Tensor | None:
        return self._centroids

    def k_scale(self, index: int) -> torch.Tensor | None:
        return None if self._scale_buffer is None else self._scale_buffer[0, self._dense(index)]

    def v_scale(self, index: int) -> torch.Tensor | None:
        return None if self._scale_buffer is None else self._scale_buffer[1, self._dense(index)]

    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
    ) -> None:
        dense = self._dense(layer_id)
        if self.kv_cache_dtype == "turboquant_4bit_nc":
            # Standard attention modules pass flattened K/V after RoPE; reshape
            # them to the head-major layout used by the TurboQuant writer.
            if (
                k.ndim == 2
                and v.shape == k.shape
                and k.shape[1] == self._local_kv_heads * self._head_dim
            ):
                k = k.reshape(k.shape[0], self._local_kv_heads, self._head_dim)
                v = v.reshape(v.shape[0], self._local_kv_heads, self._head_dim)
            from freetoken.kernel.triton.turboquant import store_turboquant_4bit_nc_cache

            assert (
                self._k_scale is not None
                and self._v_scale is not None
                and self._v_zero is not None
                and self._rotation is not None
                and self._centroids is not None
                and self._midpoints is not None
            )
            store_turboquant_4bit_nc_cache(
                k_cache=self._k_buffer[dense].view(
                    -1, self._local_kv_heads, self._head_dim // 2
                ),
                v_cache=self._v_buffer[dense].view(
                    -1, self._local_kv_heads, self._head_dim // 2
                ),
                k_norms=self._k_scale[dense].view(-1, self._local_kv_heads),
                v_scales=self._v_scale[dense].view(-1, self._local_kv_heads),
                v_zeros=self._v_zero[dense].view(-1, self._local_kv_heads),
                indices=out_loc,
                k=k,
                v=v,
                rotation=self._rotation,
                centroids=self._centroids,
                midpoints=self._midpoints,
            )
            return
        if self.kv_cache_dtype == "q8_0":
            from freetoken.kernel.triton.kv_cache import store_q8_0_cache

            store_q8_0_cache(
                k_cache=self._k_buffer[dense].view(self._storage_shape),
                v_cache=self._v_buffer[dense].view(self._storage_shape),
                k_scale=self._k_scale[dense].view(
                    -1, self._local_kv_heads, self._head_dim // 32
                ),
                v_scale=self._v_scale[dense].view(
                    -1, self._local_kv_heads, self._head_dim // 32
                ),
                indices=out_loc,
                k=k,
                v=v,
            )
            return
        k_cache = self._k_buffer[dense].view(self._storage_shape)
        v_cache = self._v_buffer[dense].view(self._storage_shape)
        if self.kv_format.quantized:
            from freetoken.kernel.triton.kv_rows import store_kv_rows

            store_kv_rows(self.kv_format, k, v, out_loc, k_cache, v_cache, self.k_scale(layer_id), self.v_scale(layer_id))
            return

        from freetoken.kernel import store_cache

        store_cache(
            k_cache=k_cache,
            v_cache=v_cache,
            indices=out_loc,
            k=k,
            v=v,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._k_buffer.dtype if self.in_tree_quant else self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
