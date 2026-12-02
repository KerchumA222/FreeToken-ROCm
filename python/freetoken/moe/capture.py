"""Opt-in capture of routed-expert inputs at prefill, for calibrating a requantization (``FT_MOE_CAPTURE=dir``).

Each MoE layer keeps its first ``FT_MOE_CAPTURE_TOKENS`` (default 16384) prefill rows: the expert input ``x`` [T, H] fp16 and the
router's ``topk_ids`` [T, k] int16, written as they come to ``dir/layer{N}.{i}.pt`` (nothing stays in host RAM, which the
pinned expert pool already fills). An importance matrix for an expert's gate/up rows is the sum of ``x**2`` over the rows routed
to it; its down rows need the expert's own activations, which ``benchmarks/requant_experts.py`` computes from the captured ``x``
and the source weights."""

from __future__ import annotations

import os
from pathlib import Path

import torch

_DIR = os.environ.get("FT_MOE_CAPTURE", "")
_MAX = int(os.environ.get("FT_MOE_CAPTURE_TOKENS", "16384") or 16384)
_count: dict[int, int] = {}
_parts: dict[int, int] = {}


def enabled() -> bool:
    return bool(_DIR)


def record(layer_id: int, hidden_states: torch.Tensor, topk_ids: torch.Tensor) -> None:
    """Write this prefill chunk's rows of ``layer_id`` (until the layer has ``_MAX``); call before the expert kernel, which may
    overwrite ``hidden_states``."""
    have = _count.get(layer_id, 0)
    if have >= _MAX or torch.cuda.is_current_stream_capturing():
        return
    n = min(hidden_states.shape[0], _MAX - have)
    out = Path(_DIR)
    out.mkdir(parents=True, exist_ok=True)
    i = _parts.get(layer_id, 0)
    torch.save({"x": hidden_states[:n].detach().to("cpu", torch.float16), "ids": topk_ids[:n].detach().to("cpu", torch.int16)},
               out / f"layer{layer_id}.{i}.pt")
    _parts[layer_id] = i + 1
    _count[layer_id] = have + n
    (out / "COUNTS").write_text(" ".join(f"{k}:{v}" for k, v in sorted(_count.items())) + "\n")
