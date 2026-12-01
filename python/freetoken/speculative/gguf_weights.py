"""Device-independent GGUF weights for speculative draft heads."""

from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import torch

from freetoken.layers.quantization.ggml_types import dequantize_cpu, float_dtype, is_quantized
from freetoken.models.gguf.reader import gguf_tensor_index
from freetoken.models.gguf.tensors import float_tensor


_MXFP4 = 39
_MXFP4_VALUES = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float32)


def _dequantize_mxfp4(raw, k: int, device: torch.device) -> torch.Tensor:
    """``[rows, k]`` float32 on ``device`` from packed MXFP4 blocks (17 bytes: an E8M0 half-scale, then 16 nibble pairs).

    The packed bytes cross to ``device`` first, so a GPU draft decodes at memory speed from a 4.25-bit transfer."""
    blocks = torch.from_numpy(np.ascontiguousarray(raw)).view(torch.uint8).to(device).reshape(-1, 17)
    scale = torch.exp2(blocks[:, 0].float() - 128).unsqueeze(1)
    qs = blocks[:, 1:]
    codes = torch.cat([qs & 15, qs >> 4], dim=1).long()
    return (_MXFP4_VALUES.to(device)[codes] * scale).reshape(-1, k)


def limit_draft_threads() -> None:
    """Cap the torch threads a CPU draft uses (FT_DRAFT_THREADS, default 4): the target's host-side MoE and I/O
    threads share the cores, and an uncapped draft oversubscribes them (4x slower per row on a 20-core host)."""
    torch.set_num_threads(max(1, int(os.environ.get("FT_DRAFT_THREADS", min(4, os.cpu_count() or 4)))))


class GGUFDraftWeights:
    """Materialize dense tensors and individual routed experts on a chosen device."""

    def __init__(self, path: str, device: torch.device, dtype: torch.dtype):
        self.path = path
        self.device = torch.device(device)
        self.dtype = dtype
        self.index = gguf_tensor_index(path)
        self.dense: dict[str, torch.Tensor] = {}
        # dequantized routed experts, least recently used first; FT_DRAFT_EXPERT_CACHE_GIB bounds it (host RAM)
        self.expert_cache: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()
        self.expert_cache_bytes = 0
        self.expert_cache_limit = int(float(os.environ.get("FT_DRAFT_EXPERT_CACHE_GIB", "8")) * 2**30)
        # packed MXFP4 expert matrices resident on a GPU draft, least recently used first (FT_DRAFT_PACKED_CACHE_GIB bounds it, VRAM)
        self.packed_cache: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()
        self.packed_cache_bytes = 0
        self.packed_cache_limit = int(float(os.environ.get("FT_DRAFT_PACKED_CACHE_GIB", "1")) * 2**30)
        self.packed_hits = self.packed_misses = 0

    def packed_expert(self, name: str, expert: int) -> torch.Tensor | None:
        """Expert ``expert`` of an MXFP4 stack as packed bytes ``[rows, row_bytes]`` on the GPU, for the in-kernel dequantizing GEMV; ``None`` when the
        stack is another type or the draft runs on the CPU."""
        info = self.index[name]
        if self.device.type != "cuda" or int(info.ggml_type) != _MXFP4 or os.environ.get("FT_DRAFT_PACKED_OFF"):
            return None
        key = (name, expert)
        hit = self.packed_cache.get(key)
        if hit is not None:
            self.packed_cache.move_to_end(key)
            self.packed_hits += 1
            return hit
        self.packed_misses += 1
        shape = tuple(reversed(info.ne))
        if len(shape) != 3 or not 0 <= expert < shape[0]:
            raise ValueError(f"{name}: expert {expert} is outside shape {shape}")
        size = info.nbytes // shape[0]
        raw = np.ascontiguousarray(info.data()[expert * size : (expert + 1) * size])
        packed = torch.from_numpy(raw).to(self.device).reshape(shape[1], -1)
        if packed.nbytes <= self.packed_cache_limit:
            self.packed_cache[key] = packed
            self.packed_cache_bytes += packed.nbytes
            while self.packed_cache_bytes > self.packed_cache_limit:
                _, old = self.packed_cache.popitem(last=False)
                self.packed_cache_bytes -= old.nbytes
        return packed

    def get(self, name: str, expert: int | None = None) -> torch.Tensor:
        if expert is None and name in self.dense:
            return self.dense[name]
        if expert is not None and (name, expert) in self.expert_cache:
            self.expert_cache.move_to_end((name, expert))
            return self.expert_cache[name, expert]
        info = self.index[name]
        shape = tuple(reversed(info.ne))
        if expert is not None:
            if len(shape) != 3 or not 0 <= expert < shape[0]:
                raise ValueError(f"{name}: expert {expert} is outside shape {shape}")
            size = info.nbytes // shape[0]
            raw = info.data()[expert * size : (expert + 1) * size]
            shape = shape[1:]
        else:
            raw = info.data()
        if int(info.ggml_type) == _MXFP4:
            tensor = _dequantize_mxfp4(raw, info.ne[0], self.device).reshape(shape).to(dtype=self.dtype)
        elif is_quantized(info.ggml_type):
            values = dequantize_cpu(raw, info.ggml_type, info.ne[0]).reshape(shape)
            tensor = torch.from_numpy(np.ascontiguousarray(values)).to(dtype=self.dtype)
        elif expert is None:
            tensor = float_tensor(info)
        else:
            tensor = torch.from_numpy(np.array(raw)).view(float_dtype(info.ggml_type)).view(shape)
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(dtype=self.dtype)
        tensor = tensor.to(device=self.device)
        if expert is None:
            self.dense[name] = tensor
        elif self.device.type == "cpu" and tensor.nbytes <= self.expert_cache_limit:
            self.expert_cache[name, expert] = tensor
            self.expert_cache_bytes += tensor.nbytes
            while self.expert_cache_bytes > self.expert_cache_limit:
                _, old = self.expert_cache.popitem(last=False)
                self.expert_cache_bytes -= old.nbytes
        return tensor
