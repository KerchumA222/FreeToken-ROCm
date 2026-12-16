# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""Sparse paged GQA over the QSA selection, over model-dtype or TurboQuant 4-bit K/V pages."""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from freetoken.env import ENV
from freetoken.kernel.triton.attention import _use_gfx11_f16_reader
from freetoken.kernel.triton.bf16_linear import pdl_enabled
from freetoken.kernel.triton.kv_rows import _kv_tile_gfx11_f16, kv_row_scale, kv_scale_args, kv_tile, kv_tile_fp4
from freetoken.kvcache.format import NONE, KVFormat


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    k_norm_ptr,  # the in-tree TurboQuant caches: K norm, V scale / zero point, codebook
    tq_v_scale_ptr,
    v_zero_ptr,
    centroids_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    positions_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_kn_block,
    stride_kn_token,
    stride_kn_head,
    stride_vs_block,
    stride_vs_token,
    stride_vs_head,
    stride_k_scale,
    stride_v_scale,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TURBOQUANT: tl.constexpr,
    KV_FMT: tl.constexpr,
    USE_PDL: tl.constexpr,
    BOUNDED: tl.constexpr,
    F16_KV: tl.constexpr,
    TRIM_PADDING: tl.constexpr = False,
) -> None:
    # row * stride can overflow int32 for large row counts.
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    if F16_KV:
        query = query.to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits; BOUNDED trims to each row's live prefix.
    if BOUNDED:
        live_cols = tl.minimum(tl.maximum(tl.load(positions_ptr + row), 0) + 1, TOPK)
        live_tiles = (live_cols + BLOCK_N - 1) // BLOCK_N
        split_tile_start = split_id * live_tiles // NUM_SPLITS
        split_tile_end = (split_id + 1) * live_tiles // NUM_SPLITS
    else:
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if TRIM_PADDING:
        # Trim only whole tiles so the softmax and dot products keep their original grouping.
        scan_width: tl.constexpr = triton.next_power_of_2(triton.cdiv(NUM_TILES, NUM_SPLITS) * BLOCK_N)
        scan_columns = split_tile_start * BLOCK_N + tl.arange(0, scan_width)
        selected = tl.load(
            indices_ptr + row * stride_indices_row + scan_columns,
            mask=(scan_columns < TOPK) & (scan_columns < split_tile_end * BLOCK_N),
            other=-1,
        ) >= 0
        split_tile_start = tl.min(tl.where(selected, scan_columns // BLOCK_N, split_tile_end), axis=0)
        split_tile_end = tl.max(tl.where(selected, scan_columns // BLOCK_N + 1, 0), axis=0)
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if TURBOQUANT:
            # Codes hold the rotated key and the query arrives rotated, so the dot is unchanged;
            # values are stored in the model basis. Same decode as the dense TurboQuant kernels:
            # the codebook vector is renormalized, then scaled by the stored source norm.
            packed_d = dim_offsets // 2
            shifts = (dim_offsets % 2) * 4
            key_packed = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + packed_d[:, None],
                mask=valid[None, :],
                other=0,
            ).to(tl.uint32)
            key_codes = ((key_packed >> shifts[:, None]) & 15).to(tl.int32)
            keys = tl.load(centroids_ptr + key_codes, mask=valid[None, :], other=0.0).to(tl.float32)
            key_norm = tl.load(
                k_norm_ptr
                + safe_page * stride_kn_block
                + page_offset * stride_kn_token
                + kv_head * stride_kn_head,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            code_norm = tl.sqrt(tl.sum(keys * keys, axis=0))
            keys = keys * (key_norm / tl.maximum(code_norm, 1.0e-12))[None, :]
            value_packed = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + packed_d[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.uint32)
            value_codes = ((value_packed >> shifts[None, :]) & 15).to(tl.float32)
            value_scale = tl.load(
                tq_v_scale_ptr
                + safe_page * stride_vs_block
                + page_offset * stride_vs_token
                + kv_head * stride_vs_head,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            value_zero = tl.load(
                v_zero_ptr
                + safe_page * stride_vs_block
                + page_offset * stride_vs_token
                + kv_head * stride_vs_head,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            keys = keys.to(query.dtype)
            values = (value_codes * value_scale[:, None] + value_zero[:, None]).to(query.dtype)
        # bf16 loads directly: through kv_tile the 64-row tile is scheduled differently and its register use changes
        elif KV_FMT == "none":
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        elif KV_FMT == "nvfp4":
            slot_rows = (safe_page * PAGE_SIZE + page_offset)[:, None]
            keys = tl.trans(
                kv_tile_fp4(
                    k_cache_ptr + (safe_page * stride_k_block + page_offset * stride_k_token)[:, None] + kv_head * stride_k_head,
                    k_scale_ptr + slot_rows * stride_k_scale + kv_head * (HEAD_DIM // 16),
                    valid,
                    HEAD_DIM,
                )
            )
            values = kv_tile_fp4(
                v_cache_ptr + (safe_page * stride_v_block + page_offset * stride_v_token)[:, None] + kv_head * stride_v_head,
                v_scale_ptr + slot_rows * stride_v_scale + kv_head * (HEAD_DIM // 16),
                valid,
                HEAD_DIM,
            )
        elif F16_KV:
            keys = _kv_tile_gfx11_f16(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                valid[None, :],
            )
            values = _kv_tile_gfx11_f16(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                valid[:, None],
            )
        else:
            keys = kv_tile(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                valid[None, :],
                KV_FMT,
            )
            values = kv_tile(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                valid[:, None],
                KV_FMT,
            )
        scale_rows = safe_page * PAGE_SIZE + page_offset
        key_scales = kv_row_scale(k_scale_ptr + scale_rows * stride_k_scale + kv_head, valid, KV_FMT, F16_KV)
        value_scales = kv_row_scale(v_scale_ptr + scale_rows * stride_v_scale + kv_head, valid, KV_FMT, F16_KV)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores * key_scales[None, :], -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            (probabilities * value_scales[None, :]).to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    lse = tl.load(
        partial_lse_ptr + (split_offsets.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None].to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


ATTEND_PARAMS = ("block_n", "splits", "warps", "stages")
_TUNED = os.environ.get("FT_QSA_TUNED", "1") != "0"  # 0: ignore measured launch settings, use the built-in profile
_TRIM_PADDING = os.environ.get("FT_QSA_TRIM_PADDING", "0") == "1"


@functools.cache
def attend_tunable():
    """The kernel's entry in the launch-settings table (``freetoken.fusion.library``)."""
    from freetoken.fusion.library import Tunable

    return Tunable("qsa_attend", (_qsa_sparse_paged_gqa_splitk_kernel, _qsa_merge_splitk_kernel))


def attend_shape(q: torch.Tensor, k_cache: torch.Tensor, logical_indices: torch.Tensor, turboquant: bool) -> tuple:
    """What the kernel is compiled for, as the key of its launch settings: query heads, KV heads, head width, keys a row, the
    cache format and the query dtype. The context length does not enter: a row reads its selection, whatever the cache holds."""
    return (q.shape[1], k_cache.shape[2], q.shape[2], logical_indices.shape[1], "tq4" if turboquant else "dense",
            str(q.dtype).removeprefix("torch."))


def attend_default(rows: int, query_heads: int, kv_heads: int) -> dict:
    """The built-in profile as launch settings, and where a search starts. Tuned on GB300 for the Qwen-Air TP1, TP2, and TP4
    attention shapes: narrow tiles favor decode; wide tiles improve throughput for prefill."""
    block_m = triton.next_power_of_2(query_heads // kv_heads)
    programs = rows * kv_heads
    if programs <= (8 if block_m <= 8 else 4):
        block_n, splits, warps = 16, 64, 4
    elif programs < 32:
        block_n, splits, warps = 16, 32, 4
    elif programs <= 256:
        block_n, splits, warps = 64, 8, 2
    elif programs <= 512:
        block_n, splits, warps = 64, 4, 2
    else:
        block_n, splits, warps = 64, 1, 2
    return {"block_n": block_n, "splits": splits, "warps": warps, "stages": 2}


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    k_norms: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    v_zeros: torch.Tensor | None = None,
    centroids: torch.Tensor | None = None,
    rotation: torch.Tensor | None = None,
    tuning: tuple[int, ...] | None = None,
    kv_format: KVFormat = NONE,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged K/V caches (model dtype or a per-token-head ``kv_format``), or over the
    in-tree TurboQuant 4-bit caches when the quantization metadata is given.

    TurboQuant caches are ``uint8 [pages, page_size, kv_heads, head_dim // 2]`` codes with
    per-slot ``[pages * page_size, kv_heads]`` K norms and V scale / zero point; ``q`` is the
    unrotated query (rotated here, since the K codes live in the rotated basis).
    ``tuning`` is ``(block_n, splits, warps[, stages])``, overriding both the built-in profile and the launch settings measured
    for this GPU (``freetoken.fusion.library``, searched by ``benchmarks/fusion_tune.py --cases qsa_attend``)."""

    turboquant = k_norms is not None
    if kv_format.quantized and q.dtype == torch.float16:
        # FreeToken-ROCm: the per-token-head tiles are bf16, so an fp16 model's query runs the kernel in bf16. Converted here rather
        # than in the kernel, whose source keys its tuned launch settings (freetoken.fusion.library).
        result = qsa_sparse_paged_attention(
            q.to(torch.bfloat16), k_cache, v_cache, logical_indices, block_table, token_to_req, None, tuning=tuning,
            kv_format=kv_format, k_scale=k_scale, v_scale=v_scale, positions=positions,
        )
        if out is None:
            return result.to(q.dtype)
        out.copy_(result)
        return out
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if positions is not None and (
        positions.dtype != torch.int32
        or positions.shape != (q.shape[0],)
        or positions.stride(0) != 1
    ):
        raise ValueError("QSA positions must be one contiguous int32 value per query row")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    elem_dim = q.shape[2] // 2 if turboquant else kv_format.elem_dim(q.shape[2])  # TurboQuant packs two 4-bit codes a byte
    if k_cache.shape[3] != elem_dim or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    if turboquant:
        if any(x is None for x in (v_scales, v_zeros, centroids, rotation)):
            raise ValueError("TurboQuant QSA attention requires all quantization metadata")
        assert k_cache.dtype == v_cache.dtype == torch.uint8
        assert k_norms.shape == v_scales.shape == v_zeros.shape == (
            k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2]
        )
        from freetoken.kernel.triton.hadamard import hadamard_rows, signs_of

        signs = signs_of(rotation) if q.is_cuda else None
        if signs is not None:  # a Hadamard rotation: a fast transform instead of a dense fp32 product and two casts
            q = hadamard_rows(q, signs, transpose=True)
        else:
            q = torch.matmul(q.float(), rotation.T).to(q.dtype).contiguous()
    elif not kv_format.quantized:
        assert q.dtype == k_cache.dtype == v_cache.dtype
    if turboquant:  # the in-tree TurboQuant codes carry their own scales (k_norms, v_scales), no KVFormat row scales
        k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = q, q, 0, 0
    else:
        k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = kv_scale_args(
            kv_format, k_cache, v_cache, k_scale, v_scale, q, shape=(k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2]),
        )
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]

    profile = attend_default(q.shape[0], q.shape[1], k_cache.shape[2])
    block_n, target_splits, partial_warps = profile["block_n"], profile["splits"], profile["warps"]
    if base_programs > 512:
        if torch.version.hip is not None and ENV.QSA_AMD_PREFILL_TUNING:
            # RX 6800, 24 query / 2 KV heads, 2051 keys a row: 41.8 -> 20.1 ms on ROCm 7.1, 65.7 -> 23.3 ms on 7.14 per 512 rows
            block_n, target_splits, partial_warps = 16, 1, 4

    stages = 2
    if tuning is None and _TUNED:
        from freetoken.fusion import library

        found = library.lookup(attend_tunable(), attend_shape(q, k_cache, logical_indices, turboquant), q.shape[0],
                               q.device.index, warn_up_to=8)
        if found is not None:
            tuning = tuple(found[name] for name in ATTEND_PARAMS)
    if tuning is not None:
        block_n, target_splits, partial_warps, *rest = tuning
        stages = rest[0] if rest else stages
        if block_n < 16 or block_n & (block_n - 1):
            raise ValueError("QSA block_n must be a power of two >= 16")

    # These tiles were tuned for the GB300's 228KB LDS; AMD parts have less and it varies by arch
    # (e.g. 64KB/CU on RDNA gfx11/gfx12), so k+v staging can overflow. Query the device's actual
    # shared-memory limit rather than assuming a fixed size, and shrink the KV tile only when it
    # doesn't fit -- so a larger-LDS arch keeps the wide tile. ROCm-gated so the NVIDIA tiles stay
    # byte-identical (a small NV part could report a 48KB default and would otherwise clamp).
    if torch.version.hip is not None:
        _props = torch.cuda.get_device_properties(q.device)
        _lds_budget = getattr(_props, "shared_memory_per_block", 64 * 1024) or 64 * 1024
        _kv_bytes = q.element_size()  # TurboQuant tiles are staged dequantized, in the query dtype
        while block_n > 16 and 2 * block_n * q.shape[2] * _kv_bytes + 2048 > _lds_budget:
            block_n //= 2

        # Triton 3.8 on gfx1030 miscompiles this kernel without loop pipelining when a tile is wide for its warps: 32 keys on 2
        # warps with one stage returns wrong values in nearly every element, where 16 keys on 2 warps, 32 keys on 4 warps, and
        # 32 keys on 2 warps with two stages are all correct. Keep pipelining on for such tiles.
        if stages == 1 and block_n > 8 * partial_warps:
            stages = 2


    if kv_format.quantized:
        # wider tiles spill registers once the decode arms are in (sm_80 to sm_120)
        block_n = 16
    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    f16_kv = not turboquant and _use_gfx11_f16_reader(kv_format)
    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    # Unused (and never dereferenced) without TurboQuant: any tensor does for the pointers.
    k_norm_arg, tq_v_scale_arg, v_zero_arg, centroids_arg = (
        (k_norms.view(*k_cache.shape[:3]), v_scales.view(*k_cache.shape[:3]),
         v_zeros.view(*k_cache.shape[:3]), centroids)
        if turboquant
        else (k_cache, v_cache, v_cache, k_cache)
    )
    pdl = pdl_enabled()
    positions_arg = positions if positions is not None else token_to_req
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        k_scale_arg,
        v_scale_arg,
        k_norm_arg,
        tq_v_scale_arg,
        v_zero_arg,
        centroids_arg,
        logical_indices,
        block_table,
        token_to_req,
        positions_arg,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        k_norm_arg.stride(0),
        k_norm_arg.stride(1),
        k_norm_arg.stride(2),
        tq_v_scale_arg.stride(0),
        tq_v_scale_arg.stride(1),
        tq_v_scale_arg.stride(2),
        stride_k_scale,
        stride_v_scale,
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        TURBOQUANT=turboquant,
        KV_FMT=kv_format.name,
        TRIM_PADDING=_TRIM_PADDING and torch.version.hip is not None and base_programs < 32 and num_splits > 1,
        USE_PDL=pdl,
        BOUNDED=positions is not None,
        F16_KV=f16_kv,
        num_warps=partial_warps,
        # the pipeliner cannot predicate the gfx11 tile's asm pin
        num_stages=1 if f16_kv else stages,
        **({"launch_pdl": True} if pdl else {}),
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        USE_PDL=pdl,
        num_warps=2,
        num_stages=1,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out


__all__ = ["ATTEND_PARAMS", "attend_default", "attend_shape", "attend_tunable", "qsa_sparse_paged_attention"]
