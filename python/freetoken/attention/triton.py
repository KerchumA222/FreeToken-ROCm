from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from freetoken.core import Batch, get_global_ctx
from freetoken.env import ENV
from freetoken.kernel.triton.attention import MAX_DECODE_ROWS, decode_kv_split_cap

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from freetoken.models import ModelConfig


@dataclass
class TritonCaptureData(BaseCaptureData):
    q_to_req: torch.Tensor
    # flat decode split scratch: each graph batch size views it with its own split count
    attn_logits: torch.Tensor
    attn_lse: torch.Tensor
    swa_page_table: torch.Tensor | None = None

    @classmethod
    def create(
        cls,
        max_bs: int,
        max_seq_len: int,
        device: torch.device,
        *,
        num_q_heads: int,
        max_head_dim: int,
        scratch_rows: int,
        rows_per_req: int = 1,
        **kwargs,
    ):
        return cls(
            seq_lens=torch.ones((max_bs,), dtype=torch.int32, device=device),
            positions=torch.zeros((max_bs * rows_per_req,), dtype=torch.int32, device=device),
            cu_seqlens_k=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device) * rows_per_req,
            page_table=torch.zeros((max_bs, max_seq_len), dtype=torch.int32, device=device),
            q_to_req=torch.arange(max_bs, dtype=torch.int32, device=device).repeat_interleave(rows_per_req),
            attn_logits=torch.empty((scratch_rows * num_q_heads * max_head_dim,), dtype=torch.float32, device=device),
            attn_lse=torch.empty((scratch_rows * num_q_heads,), dtype=torch.float32, device=device),
            **kwargs,
        )


@dataclass
class TritonMetadata(BaseAttnMetadata):
    cu_seqlens_q_gpu: torch.Tensor
    indptr: torch.Tensor
    indices: torch.Tensor
    q_to_req: torch.Tensor
    q_positions: torch.Tensor
    is_decode: bool
    prefix_lens: torch.Tensor
    max_q_len: int
    attn_logits: torch.Tensor | None = None
    attn_lse: torch.Tensor | None = None
    swa_indices: torch.Tensor | None = None

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


# TurboQuant decode: "split" (default) reads the codes in a split-k kernel that serves a KV head's query group at
# once; "native" runs the per-(query, head) fused kernel; "dequant" decodes the context into dense scratch each step
# and runs the dense split-k kernel. Prefill always takes the dense path.
_TURBOQUANT_DECODE = os.environ.get("FT_TURBOQUANT_DECODE", "split")


class TritonAttentionBackend(BaseAttnBackend):
    supports_verify_graph = True

    def __init__(self, config: ModelConfig):
        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device
        self.capture: TritonCaptureData | None = None
        self.capture_rows_per_req = 1
        self.capture_bs: List[int] = []
        self.max_graph_bs = 0
        self.prefill_tile_min_q = 128
        self.num_q_heads = int(getattr(config, "num_qo_heads", 1))
        kv_groups = getattr(config, "kv_cache_group_specs", lambda: ())()
        self.max_head_dim = max(
            (group.head_dim for group in kv_groups),
            default=int(getattr(config, "head_dim", 1)),
        )
        self.kv_heads = sorted({group.num_kv_heads for group in kv_groups}) or [int(getattr(config, "num_kv_heads", 1))]

    def _split_cap(self, bs: int) -> int:
        """The most decode KV splits any layer group takes at this batch size."""
        return max(
            decode_kv_split_cap(bs, max(1, self.num_q_heads), heads, self.device.index, self.kvcache.kv_format)
            for heads in self.kv_heads
        )

    def _ensure_decode_scratch(
        self,
        metadata: TritonMetadata,
        bs: int,
        rows: int,
        num_q_heads: int,
        head_dim: int,
    ) -> None:
        splits = self._split_cap(bs)
        if (
            metadata.attn_logits is not None
            and metadata.attn_lse is not None
            and metadata.attn_logits.shape[0] >= rows
            and metadata.attn_logits.shape[1] >= num_q_heads
            and metadata.attn_logits.shape[2] >= splits
            and metadata.attn_logits.shape[3] >= head_dim
        ):
            return
        scratch_head_dim = max(self.max_head_dim, head_dim)
        metadata.attn_logits = torch.empty(
            (rows, num_q_heads, splits, scratch_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        metadata.attn_lse = torch.empty(
            (rows, num_q_heads, splits),
            dtype=torch.float32,
            device=self.device,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        from freetoken.kernel.triton.attention import (
            decode_paged_attention,
            extend_paged_attention,
            paged_attention,
        )

        metadata = batch.attn_metadata
        assert isinstance(metadata, TritonMetadata)
        if k is not None:
            self.kvcache.store_kv(k, v, batch.out_loc, layer_id)

        k_raw = self.kvcache.k_cache(layer_id)
        v_raw = self.kvcache.v_cache(layer_id)
        # hybrid pools store each group in its own format (TurboQuant full layers, model-dtype SWA layers)
        layer_kv_dtype = getattr(self.kvcache, "layer_kv_cache_dtype", None)
        kv_dtype = layer_kv_dtype(layer_id) if layer_kv_dtype is not None else getattr(self.kvcache, "kv_cache_dtype", "model")
        q8_0 = kv_dtype == "q8_0"
        k_scale_cache = self.kvcache.k_scale_cache(layer_id) if q8_0 else None
        v_scale_cache = self.kvcache.v_scale_cache(layer_id) if q8_0 else None
        kv_heads = k_raw.shape[-2]
        head_dim = q.shape[-1] if kv_dtype == "turboquant_4bit_nc" else k_raw.shape[-1]
        if kv_dtype == "turboquant_4bit_nc":
            assert k_raw.shape[-1] * 2 == head_dim
        else:
            assert head_dim == q.shape[-1]
        k_cache = k_raw.view(-1, kv_heads, k_raw.shape[-1])
        v_cache = v_raw.view(-1, kv_heads, v_raw.shape[-1])

        kv_format = self.kvcache.kv_format
        kv_args = {  # upstream's KVFormat row scales; the in-tree q8_0 / TurboQuant caches pass their own
            "kv_format": kv_format,
            "k_scale": self.kvcache.k_scale(layer_id) if kv_format.quantized else None,
            "v_scale": self.kvcache.v_scale(layer_id) if kv_format.quantized else None,
        }
        spec = attn_spec or AttentionSpec()
        block_ends = batch.mm_block_ends if spec.bidirectional_mm_blocks else None
        indices = metadata.indices
        if spec.sliding_window is not None and metadata.swa_indices is not None:
            indices = metadata.swa_indices
        scale = spec.sm_scale if spec.sm_scale is not None else q.shape[-1] ** -0.5
        if kv_dtype == "turboquant_4bit_nc":
            from freetoken.kernel.triton.turboquant import turboquant_4bit_nc_attention

            k_norms = self.kvcache.k_norm_cache(layer_id)
            v_scales = self.kvcache.v_scale_cache(layer_id)
            v_zeros = self.kvcache.v_zero_cache(layer_id)
            rotation = self.kvcache.turboquant_rotation
            centroids = self.kvcache.turboquant_centroids
            assert (
                k_norms is not None
                and v_scales is not None
                and v_zeros is not None
                and rotation is not None
                and centroids is not None
            )
            if metadata.is_decode and _TURBOQUANT_DECODE == "split" and (spec.sinks is None or ENV.TURBOQUANT_DECODE_FAST) and block_ends is None:
                from freetoken.kernel.triton.turboquant import turboquant_4bit_nc_decode

                fast = {}
                if ENV.TURBOQUANT_DECODE_FAST:
                    # RX 6800, Ornith (16 query heads per KV head, D 256), 4 verify rows at 70k keys: 9.5 -> 3.9 ms a layer
                    rows = q.shape[0]
                    verify = getattr(batch, "spec", None)
                    per_req = rows // verify.num_reqs if verify is not None and verify.num_reqs and rows % verify.num_reqs == 0 else 1
                    keys = indices.numel() // max(rows, 1)  # the host-known width (the whole page table under capture)
                    fast = dict(dot_f16=True, num_warps=8, splits=max(8, min(128, keys // 512)))
                    if per_req > 1:
                        fast.update(verify_rows=per_req, head_tile=4 if (q.shape[1] // kv_heads) % 4 == 0 else 0)
                return turboquant_4bit_nc_decode(
                    q=q, k_cache=k_raw.view(-1, kv_heads, head_dim // 2), v_cache=v_raw.view(-1, kv_heads, head_dim // 2),
                    k_norms=k_norms, v_scales=v_scales, v_zeros=v_zeros, centroids=centroids, indptr=metadata.indptr,
                    indices=indices, q_positions=metadata.q_positions, sm_scale=scale, rotation=rotation,
                    sliding_window=spec.sliding_window, sinks=spec.sinks, **fast,
                )
            if not metadata.is_decode or _TURBOQUANT_DECODE == "dequant":
                return self._turboquant_dense_attention(
                    q, k_raw.view(-1, kv_heads, head_dim // 2), v_raw.view(-1, kv_heads, head_dim // 2),
                    k_norms, v_scales, v_zeros, centroids, rotation, metadata, indices, spec, scale, block_ends,
                )
            return turboquant_4bit_nc_attention(
                q=q,
                k_cache=k_raw.view(-1, kv_heads, head_dim // 2),
                v_cache=v_raw.view(-1, kv_heads, head_dim // 2),
                k_norms=k_norms,
                v_scales=v_scales,
                v_zeros=v_zeros,
                centroids=centroids,
                indptr=metadata.indptr,
                indices=indices,
                q_to_req=metadata.q_to_req,
                q_positions=metadata.q_positions,
                sm_scale=scale,
                rotation=rotation,
                sliding_window=spec.sliding_window,
                sinks=spec.sinks,
                block_ends=block_ends,
            )
        # upstream's grouped decode also takes up to MAX_DECODE_ROWS query rows per request (verify, short extends);
        # the in-tree q8_0 cache keeps its one-row decode
        if (
            (metadata.is_decode or (not q8_0 and metadata.max_q_len <= MAX_DECODE_ROWS))
            and block_ends is None
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            bs = metadata.indptr.numel() - 1
            rows = q.shape[0]
            self._ensure_decode_scratch(metadata, bs, rows, q.shape[1], q.shape[-1])
            assert metadata.attn_logits is not None
            assert metadata.attn_lse is not None
            return decode_paged_attention(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                indptr=metadata.indptr,
                indices=indices,
                q_positions=metadata.q_positions,
                attn_logits=metadata.attn_logits[:rows],
                attn_lse=metadata.attn_lse[:rows],
                sm_scale=scale,
                sliding_window=spec.sliding_window,
                sinks=spec.sinks,
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
                qo_indptr=metadata.cu_seqlens_q_gpu,
                max_q_len=metadata.max_q_len,
                **kv_args,
            )
        if (
            (not metadata.is_decode)
            and q.dtype in (torch.float16, torch.bfloat16)
            and (q.shape[-1] <= 256 or metadata.max_q_len >= self.prefill_tile_min_q)
        ):
            return extend_paged_attention(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                qo_indptr=metadata.cu_seqlens_q_gpu,
                kv_indptr=metadata.indptr,
                kv_indices=indices,
                prefix_lens=metadata.prefix_lens,
                max_q_len=metadata.max_q_len,
                sm_scale=scale,
                sliding_window=spec.sliding_window,
                sinks=spec.sinks,
                k_extend=None if q8_0 else k.view(q.shape[0], kv_heads, head_dim),
                v_extend=None if q8_0 else v.view(q.shape[0], kv_heads, head_dim),
                block_ends=block_ends,
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
                **kv_args,
            )
        if block_ends is not None:
            raise NotImplementedError("bidirectional multimodal blocks need the extend kernel path")
        return paged_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            indptr=metadata.indptr,
            indices=indices,
            q_to_req=metadata.q_to_req,
            q_positions=metadata.q_positions,
            sm_scale=scale,
            sliding_window=spec.sliding_window,
            sinks=spec.sinks,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            **kv_args,
        )

    def _turboquant_dense_attention(
        self, q, k_codes, v_codes, k_norms, v_scales, v_zeros, centroids, rotation, metadata, indices, spec, scale, block_ends
    ) -> torch.Tensor:
        """TurboQuant through the dense kernels: decode the request's slots once per layer, then run the tiled
        extend (or split-k decode) kernel on the rotated query. Scores are unchanged by the rotation (orthogonal)."""
        from freetoken.kernel.triton.attention import decode_paged_attention, extend_paged_attention
        from freetoken.kernel.triton.turboquant import dequant_turboquant_4bit_nc

        k_dense, v_dense = dequant_turboquant_4bit_nc(
            k_cache=k_codes, v_cache=v_codes, k_norms=k_norms, v_scales=v_scales, v_zeros=v_zeros,
            centroids=centroids, indices=indices, dtype=q.dtype,
        )
        q_rot = torch.matmul(q.float(), rotation.T).to(q.dtype)
        rows = torch.arange(indices.numel(), device=indices.device, dtype=torch.int32)
        if metadata.is_decode:
            bs = metadata.indptr.numel() - 1
            num_rows = q.shape[0]
            self._ensure_decode_scratch(metadata, bs, num_rows, q.shape[1], q.shape[-1])
            return decode_paged_attention(
                q=q_rot, k_cache=k_dense, v_cache=v_dense, indptr=metadata.indptr, indices=rows,
                q_positions=metadata.q_positions, attn_logits=metadata.attn_logits[:num_rows], attn_lse=metadata.attn_lse[:num_rows],
                sm_scale=scale, sliding_window=spec.sliding_window, sinks=spec.sinks,
            )
        return extend_paged_attention(
            q=q_rot, k_cache=k_dense, v_cache=v_dense, qo_indptr=metadata.cu_seqlens_q_gpu, kv_indptr=metadata.indptr,
            kv_indices=rows, prefix_lens=metadata.prefix_lens, max_q_len=metadata.max_q_len, sm_scale=scale,
            sliding_window=spec.sliding_window, sinks=spec.sinks, block_ends=block_ends,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        device = self.device
        ctx = get_global_ctx()
        page_table = ctx.page_table
        padded_size = len(reqs)
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        num_query_tokens = sum(seqlens_q)
        is_decode = max(seqlens_q) == 1
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": device.type == "cuda"}
        prefix_lens = torch.tensor(cached_lens, **CPU_KWARGS).to(device, non_blocking=True)

        indptr = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(0).to(device, non_blocking=True)
        if is_decode:
            cu_seqlens_q_gpu = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(l == 0 for l in cached_lens):
            cu_seqlens_q_gpu = indptr
        else:
            cu_seqlens_q_gpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(0).to(device, non_blocking=True)
        indices = torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs])
        swa_indices = None
        if getattr(self.kvcache, "swa_paged", False):
            # Global-paged SWA (naive + radix): the swa-layer gather reads swa-pool slots = full->swa
            # map of the full page-table slots (live for in-window tokens; out-of-window -> sentinel 0,
            # masked by the sliding window). Recomputed each step (incl. graph replay via
            # _point_to_capture) since the page table grows during decode.
            swa_indices = self.kvcache.translate_loc_from_full_to_swa(indices)

        q_to_req = torch.empty(num_query_tokens, dtype=torch.int32, device=device)
        offset = 0
        for req_idx, q_len in enumerate(seqlens_q):
            q_to_req[offset : offset + q_len].fill_(req_idx)
            offset += q_len

        q_positions = getattr(batch, "positions", None)
        if q_positions is None:
            q_positions = torch.zeros(num_query_tokens, dtype=torch.int64, device=device)

        batch.attn_metadata = TritonMetadata(
            cu_seqlens_q_gpu=cu_seqlens_q_gpu,
            indptr=indptr,
            indices=indices,
            q_to_req=q_to_req,
            q_positions=q_positions,
            is_decode=is_decode,
            prefix_lens=prefix_lens,
            max_q_len=max(seqlens_q),
            swa_indices=swa_indices,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        self.capture = TritonCaptureData.create(
            max_bs,
            max_seq_len,
            self.device,
            num_q_heads=max(1, self.num_q_heads),
            max_head_dim=max(1, self.max_head_dim),
            scratch_rows=max(bs * rows_per_req * self._split_cap(bs) for bs in bs_list),
            rows_per_req=rows_per_req,
        )
        self.capture_rows_per_req = rows_per_req
        if self._swa_capture_enabled():
            self.capture.swa_page_table = torch.zeros(
                (max_bs, max_seq_len),
                dtype=torch.int32,
                device=self.device,
            )
        self.capture_bs = sorted(bs_list)
        self.max_graph_bs = max_bs

    def _swa_capture_enabled(self) -> bool:
        # A persistent swa-index capture buffer is needed for the global-paged SWA mode
        # (full->swa mapping translate, recomputed each replay).
        return getattr(self.kvcache, "swa_paged", False)

    def _capture_swa_indices(self) -> torch.Tensor | None:
        assert self.capture is not None
        if not self._swa_capture_enabled():
            return None
        assert self.capture.swa_page_table is not None
        return self.capture.swa_page_table.view(-1)

    def _point_to_capture(self, metadata: TritonMetadata, bs: int) -> None:
        assert self.capture is not None
        indices = self.capture.page_table.view(-1)
        self.capture.cu_seqlens_q[: bs + 1].copy_(metadata.cu_seqlens_q_gpu)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.indptr)
        if not metadata.is_decode:
            # the extend kernel reads prefix_lens; seq_lens is otherwise unused by this backend, so it holds them
            self.capture.seq_lens[:bs].copy_(metadata.prefix_lens)
            metadata.prefix_lens = self.capture.seq_lens[:bs]
        total = metadata.indices.numel()
        indices[:total].copy_(metadata.indices)
        if metadata.swa_indices is not None:
            swa_indices = self._capture_swa_indices()
            assert swa_indices is not None
            swa_indices[:total].copy_(metadata.swa_indices)
            metadata.swa_indices = swa_indices
        else:
            metadata.swa_indices = None
        q_tokens = metadata.q_positions.numel()
        self.capture.positions[:q_tokens].copy_(metadata.q_positions)
        metadata.cu_seqlens_q_gpu = self.capture.cu_seqlens_q[: bs + 1]
        metadata.indptr = self.capture.cu_seqlens_k[: bs + 1]
        metadata.indices = indices
        metadata.q_to_req = self.capture.q_to_req[: metadata.q_to_req.numel()]
        metadata.q_positions = self.capture.positions[:q_tokens]
        metadata.attn_logits, metadata.attn_lse = self._capture_scratch(bs)

    def _capture_scratch(self, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.capture is not None
        splits, heads, dim = self._split_cap(bs), max(1, self.num_q_heads), max(1, self.max_head_dim)
        rows = bs * self.capture_rows_per_req
        logits = self.capture.attn_logits[: rows * heads * splits * dim].view(rows, heads, splits, dim)
        lse = self.capture.attn_lse[: rows * heads * splits].view(rows, heads, splits)
        return logits, lse

    def prepare_for_capture(self, batch: Batch) -> None:
        bs = batch.size
        assert bs in self.capture_bs and self.capture is not None
        capture = self.capture
        rows_per_req = self.capture_rows_per_req
        attn_logits, attn_lse = self._capture_scratch(bs)
        if rows_per_req > 1:
            n = bs * rows_per_req
            # placeholders for a fresh request (kv rows == query rows, no prefix); replay overwrites both
            capture.cu_seqlens_k[: bs + 1].copy_(capture.cu_seqlens_q[: bs + 1])
            capture.seq_lens[:bs].fill_(0)
            batch.attn_metadata = TritonMetadata(
                cu_seqlens_q_gpu=capture.cu_seqlens_q[: bs + 1],
                indptr=capture.cu_seqlens_k[: bs + 1],
                indices=capture.page_table.view(-1),
                q_to_req=capture.q_to_req[:n],
                q_positions=capture.positions[:n],
                is_decode=False,
                prefix_lens=capture.seq_lens[:bs],
                max_q_len=rows_per_req,
                attn_logits=attn_logits,
                attn_lse=attn_lse,
                swa_indices=self._capture_swa_indices(),
            )
            return
        batch.attn_metadata = TritonMetadata(
            cu_seqlens_q_gpu=capture.cu_seqlens_q[: bs + 1],
            indptr=capture.cu_seqlens_k[: bs + 1],
            indices=capture.page_table.view(-1),
            q_to_req=capture.q_to_req[:bs],
            q_positions=capture.positions[:bs],
            is_decode=True,
            prefix_lens=capture.positions[:bs],
            max_q_len=1,
            attn_logits=attn_logits,
            attn_lse=attn_lse,
            swa_indices=self._capture_swa_indices(),
        )

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, TritonMetadata)
        assert self.capture is not None and bs in self.capture_bs
        self._point_to_capture(metadata, bs)
