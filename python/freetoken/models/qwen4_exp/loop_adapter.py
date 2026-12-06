"""Loop adapter math from jasontitus/loopedqwen-next (MIT).

Entry is a + gs * (s_hat - a) + gm * delta, with s_hat scaled to the anchor.
A mixer is x + dkappa * x + gamma * delta, with delta from the previous core
exit. Both deltas use grouped RMSNorm and a low-rank (u @ A_t) @ B_t projection.
V4 RMS-matches each delta to its target per stream. LoopCD extrapolates as
last + omega * (last - reference), optionally matching its RMS back to last.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

_FORMAT = "looped-qwen4-exp-v1"
_RMS_EPS = 1e-6


@dataclass(frozen=True)
class LoopAdapterConfig:
    core_start: int
    core_end: int
    mixer_layers: tuple[int, ...]
    hc_count: int
    hidden_size: int
    entry_rank: int
    mixer_rank: int
    max_trained_passes: int
    s_hat_mode: str = "rms_match"
    mixer_source: str = "core_exit"
    delta_rms_match: bool = False
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "per_stream"
    per_pass_conditioning: bool = True


def _rms(x: Tensor) -> Tensor:
    return torch.sqrt((x * x).mean(dim=-1, keepdim=True) + _RMS_EPS)


def _rms_match(src: Tensor, ref: Tensor) -> Tensor:
    return src * (_rms(ref) / _rms(src))


def _norm(x: Tensor, one_plus_w: Tensor) -> Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + _RMS_EPS) * one_plus_w


def _project(x: Tensor, a_t: Tensor, b_t: Tensor) -> Tensor:
    with torch.autocast(device_type=x.device.type, enabled=False):
        return (x @ a_t) @ b_t


def _fold_gate(
    tensors: dict[str, Tensor],
    config: LoopAdapterConfig,
    slots: tuple[tuple[int, int], ...],
    base_key: str,
    slot_key: str,
    *,
    squash: bool,
) -> Tensor:
    shape = (config.hc_count, config.hidden_size)
    base = tensors[base_key].reshape(shape)
    if not slots:
        return base.new_empty((0, *shape))
    pass_key, rem_key = f"{slot_key}_pass", f"{slot_key}_rem"
    if config.per_pass_conditioning and pass_key in tensors:
        by_pass = tensors[pass_key].reshape(-1, *shape)
        by_rem = tensors[rem_key].reshape(-1, *shape)
        cap = max(0, min(by_pass.shape[0] - 1, config.max_trained_passes - 2))
        gates = torch.stack([
            base + by_pass[min(p_idx, cap)] + by_rem[min(rem_idx, cap)]
            for p_idx, rem_idx in slots
        ])
    else:
        gates = base.expand(len(slots), *shape).contiguous()
    return gates.tanh() if squash else gates


class _CrossPassMixer(nn.Module):
    def __init__(
        self, tensors: dict[str, Tensor], config: LoopAdapterConfig, slots: tuple[tuple[int, int], ...], lid: int
    ) -> None:
        super().__init__()
        prefix = f"cross_pass_mixers.{lid}."
        shape = (config.hc_count, config.hidden_size)
        self.register_buffer("norm", 1.0 + tensors[prefix + "norm.weight"].reshape(shape))
        self.register_buffer("a_t", tensors[prefix + "mix_a"].t().contiguous())
        self.register_buffer("b_t", tensors[prefix + "mix_b"].t().contiguous())
        self.register_buffer("gamma", _fold_gate(
            tensors, config, slots, prefix + "gamma", prefix + "gamma", squash=config.delta_rms_match
        ))
        self.register_buffer("dkappa", _fold_gate(
            tensors, config, slots, prefix + "delta_kappa", prefix + "dkappa", squash=config.delta_rms_match
        ))


class LoopAdapter(nn.Module):
    """Standalone loop entry, per-layer mixers and optional LoopCD."""

    def __init__(self, config: LoopAdapterConfig, tensors: dict[str, Tensor], max_passes: int) -> None:
        super().__init__()
        self.config = config
        self._stream_shape = (config.hc_count, config.hidden_size)
        passes = [(T, p) for T in range(2, max_passes + 1) for p in range(1, T)]
        self._pass_index = {pair: i for i, pair in enumerate(passes)}
        slots = tuple((p - 1, T - 1 - p) for T, p in passes)

        self.register_buffer("norm_s", 1.0 + tensors["workspace_entry.norm_s.weight"].reshape(self._stream_shape))
        self.register_buffer("norm_a", 1.0 + tensors["workspace_entry.norm_a.weight"].reshape(self._stream_shape))
        self.register_buffer("entry_a_t", tensors["workspace_entry.entry_a"].t().contiguous())
        self.register_buffer("entry_b_t", tensors["workspace_entry.entry_b"].t().contiguous())
        self.register_buffer("gs_tanh", _fold_gate(
            tensors, config, slots, "workspace_entry.g_state_base", "workspace_entry.g_state", squash=True
        ))
        self.register_buffer("gm", _fold_gate(
            tensors, config, slots, "workspace_entry.g_mix_base", "workspace_entry.g_mix",
            squash=config.delta_rms_match,
        ))
        self._mixers = nn.ModuleDict({
            str(lid): _CrossPassMixer(tensors, config, slots, lid) for lid in config.mixer_layers
        })

    def entry(self, T: int, p: int, anchor: Tensor, s_prev: Tensor) -> Tensor:
        """Build the input to recurrent pass p from the anchor and previous core exit."""
        i = self._pass_index[T, p]
        a = anchor.unflatten(-1, self._stream_shape).float()
        s = s_prev.unflatten(-1, self._stream_shape).float()
        ns, na = _norm(s, self.norm_s), _norm(a, self.norm_a)
        if self.config.s_hat_mode == "mul_ref_rms":
            s_hat = ns * _rms(a)
        else:
            s_hat = _rms_match(ns, a)
        cat = torch.cat((ns.flatten(-2), na.flatten(-2)), dim=-1)
        delta = _project(cat, self.entry_a_t, self.entry_b_t).reshape_as(a)
        if self.config.delta_rms_match:
            # Preserve the reference's fp32 rounding when its RMS flag is one.
            delta = delta + (_rms_match(delta, a) - delta)
        out = a + self.gs_tanh[i] * (s_hat - a) + self.gm[i] * delta
        return out.flatten(-2).to(anchor.dtype)

    def mixer(self, T: int, p: int, lid: int, x: Tensor, m_prev: Tensor) -> Tensor:
        """Mix the previous core exit into the input to layer lid in pass p."""
        i = self._pass_index[T, p]
        weights = self._mixers[str(lid)]
        xf = x.unflatten(-1, self._stream_shape).float()
        prev = m_prev.unflatten(-1, self._stream_shape).float()
        u = _norm(prev, weights.norm).flatten(-2)
        delta = _project(u, weights.a_t, weights.b_t).reshape_as(xf)
        if self.config.delta_rms_match:
            delta = delta + (_rms_match(delta, xf) - delta)
        out = xf + weights.dkappa[i] * xf + weights.gamma[i] * delta
        return out.flatten(-2).to(x.dtype)

    def loop_cd(self, T: int, coda_in: Tensor, s_0: Tensor, s_penultimate: Tensor) -> Tensor:
        """Optionally extrapolate from the first or penultimate core exit."""
        config = self.config
        if config.loop_cd_omega == 0.0 or T < 2:
            return coda_in
        last = coda_in.float()
        ref = (s_0 if config.loop_cd_ref == "first" else s_penultimate).float()
        if config.loop_cd_rms_mode == "per_stream":
            last = last.unflatten(-1, self._stream_shape)
            ref = ref.unflatten(-1, self._stream_shape)
        out = last + config.loop_cd_omega * (last - ref)
        if config.loop_cd_rms_match:
            out = _rms_match(out, last)
        return out.reshape_as(coda_in).to(coda_in.dtype)


def _read_config(path: Path) -> tuple[LoopAdapterConfig, bool]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    is_alesha = meta.get("version") == 3
    if meta.get("format") != _FORMAT and not is_alesha:
        raise ValueError(f"Unsupported loop adapter format in {path}: {meta.get('format')!r}")
    raw = dict(meta.get("loop_config", meta) if is_alesha else meta["loop_config"])
    if is_alesha:
        raw.setdefault("mixer_layers", range(raw["core_start"], raw["core_end"]))
        raw.setdefault("mixer_rank", 128)
        raw.setdefault("entry_rank", raw["mixer_rank"])
        raw.setdefault("s_hat_mode", "mul_ref_rms")
        raw.setdefault("loop_cd_ref", "prev")
        raw.setdefault("loop_cd_rms_mode", "global")
        if "max_trained_passes" not in raw:
            trained = meta.get("T_max", raw.get("T_max", raw.get("t_max")))
            raw["max_trained_passes"] = trained if trained is not None else raw.get("max_passes", 8) + 1
    raw["mixer_layers"] = tuple(raw["mixer_layers"])
    config = LoopAdapterConfig(**{k: v for k, v in raw.items() if k in LoopAdapterConfig.__dataclass_fields__})
    if config.mixer_source != "core_exit":
        raise ValueError(f"Unsupported mixer_source {config.mixer_source!r}; expected 'core_exit'")
    if config.s_hat_mode not in ("rms_match", "mul_ref_rms"):
        raise ValueError(f"Unsupported s_hat_mode {config.s_hat_mode!r}")
    if config.loop_cd_ref not in ("first", "prev"):
        raise ValueError(f"Unsupported loop_cd_ref {config.loop_cd_ref!r}")
    if config.loop_cd_rms_mode not in ("global", "per_stream"):
        raise ValueError(f"Unsupported loop_cd_rms_mode {config.loop_cd_rms_mode!r}")
    return config, is_alesha


def read_loop_adapter_config(path_or_dir: str | Path) -> LoopAdapterConfig:
    """The adapter's config from its JSON sidecar, without reading the tensors (sizes the loop caches at config time)."""
    path = Path(path_or_dir).expanduser()
    if path.is_dir():
        path = path / "ckpt_best.safetensors"
    return _read_config(path.with_suffix(".json"))[0]


def load_loop_adapter(
    path_or_dir: str | Path,
    *,
    max_passes: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> LoopAdapter:
    """Load a local checkpoint and pre-fold gates for every requested pass depth.

    ``dtype`` is the caller's activation dtype. Buffers are always loaded in fp32
    and each operation takes its return dtype from its input tensor.
    """
    if max_passes < 1:
        raise ValueError(f"max_passes must be at least 1, got {max_passes}")
    if not dtype.is_floating_point:
        raise ValueError(f"Loop adapter activations require a floating-point dtype, got {dtype}")
    path = Path(path_or_dir).expanduser()
    if path.is_dir():
        path = path / "ckpt_best.safetensors"
    config, is_alesha = _read_config(path.with_suffix(".json"))

    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        for key in keys:
            if "lora_b" in key.split(".") and torch.count_nonzero(checkpoint.get_tensor(key)).item():
                raise ValueError(f"Non-zero lora_b tensor {key!r}: layer LoRAs are unsupported")

        for key in keys:
            if is_alesha and key.startswith("core_steps."):
                _, step, kind, suffix = key.split(".", 3)
                if kind != "mixer":
                    continue
                name = f"cross_pass_mixers.{config.core_start + int(step)}.{suffix}"
            elif key.startswith(("workspace_entry.", "cross_pass_mixers.")):
                name = key
            else:
                continue
            weight = checkpoint.get_tensor(key).float()
            if is_alesha and name.endswith(("norm.weight", "norm_s.weight", "norm_a.weight")):
                weight = weight - 1.0
            tensors[name] = weight

    return LoopAdapter(config, tensors, max_passes).to(device=device)
