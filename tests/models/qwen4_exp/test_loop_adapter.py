"""CPU parity with the reference equations and the published Sushi exports."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from freetoken.models.qwen4_exp.loop_adapter import load_loop_adapter

ADAPTER_DIR = Path(os.environ.get(
    "FREETOKEN_TEST_QWEN4_LOOP_ADAPTER", Path.home() / "models" / "Looped-Qwen4-35B-A3B"
))


def _rms(value):
    return (value.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def _normalized(value, weight):
    return value * (value.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + weight)


def _gate(tensors, cfg, T, p, base_key, slot_key):
    base = tensors[base_key]
    if not cfg["per_pass_conditioning"]:
        return base
    pass_table, rem_table = (tensors[f"{slot_key}_{axis}"] for axis in ("pass", "rem"))
    last = min(len(pass_table), cfg["max_trained_passes"] - 1) - 1
    return base + pass_table[min(p - 1, last)] + rem_table[min(T - p - 1, last)]


def _entry(tensors, cfg, T, p, anchor, prev):
    prefix = "workspace_entry."
    shape = (-1, cfg["hc_count"], cfg["hidden_size"])
    a, s = anchor.float().reshape(shape), prev.float().reshape(shape)
    ns = _normalized(s, tensors[prefix + "norm_s.weight"])
    na = _normalized(a, tensors[prefix + "norm_a.weight"])
    s_hat = ns * _rms(a) if cfg["s_hat_mode"] == "mul_ref_rms" else ns * (_rms(a) / _rms(ns))
    both = torch.cat([ns.flatten(1), na.flatten(1)], dim=1)
    delta = both @ tensors[prefix + "entry_a"].T.contiguous() @ tensors[prefix + "entry_b"].T.contiguous()
    delta = delta.reshape_as(a)
    gs = _gate(tensors, cfg, T, p, prefix + "g_state_base", prefix + "g_state")
    gm = _gate(tensors, cfg, T, p, prefix + "g_mix_base", prefix + "g_mix")
    if cfg["delta_rms_match"]:
        matched = delta * (_rms(a) / _rms(delta))
        delta = delta + (matched - delta)
        gm = gm.tanh()
    return (a + gs.tanh() * (s_hat - a) + gm * delta).reshape_as(anchor).to(anchor.dtype)


def _mixer(tensors, cfg, T, p, lid, x, prev):
    prefix = f"cross_pass_mixers.{lid}."
    shape = (-1, cfg["hc_count"], cfg["hidden_size"])
    u = _normalized(prev.float().reshape(shape), tensors[prefix + "norm.weight"]).flatten(1)
    delta = (u @ tensors[prefix + "mix_a"].T.contiguous() @ tensors[prefix + "mix_b"].T.contiguous()).reshape(shape)
    x_fp32 = x.float().reshape(shape)
    gamma = _gate(tensors, cfg, T, p, prefix + "gamma", prefix + "gamma")
    dk = _gate(tensors, cfg, T, p, prefix + "delta_kappa", prefix + "dkappa")
    if cfg["delta_rms_match"]:
        matched = delta * (_rms(x_fp32) / _rms(delta))
        delta = delta + (matched - delta)
        gamma, dk = gamma.tanh(), dk.tanh()
    return (x_fp32 + dk * x_fp32 + gamma * delta).reshape_as(x).to(x.dtype)


def _loop_cd(cfg, T, coda, first, penultimate):
    if T < 2 or cfg["loop_cd_omega"] == 0:
        return coda
    ref = first if cfg["loop_cd_ref"] == "first" else penultimate
    last = coda.float()
    out = last + cfg["loop_cd_omega"] * (last - ref.float())
    if cfg["loop_cd_rms_match"]:
        if cfg["loop_cd_rms_mode"] == "per_stream":
            shape = (-1, cfg["hc_count"], cfg["hidden_size"])
            last, out = last.reshape(shape), out.reshape(shape)
        out = out * (_rms(last) / _rms(out))
    return out.reshape_as(coda).to(coda.dtype)


@pytest.fixture(scope="module")
def canonical_adapter():
    checkpoint = ADAPTER_DIR / "ckpt_best.safetensors"
    if not checkpoint.is_file():
        pytest.skip(f"loop adapter checkpoint is absent from {ADAPTER_DIR}")
    config = json.loads(checkpoint.with_suffix(".json").read_text())["loop_config"]
    with safe_open(checkpoint, framework="pt", device="cpu") as reader:
        tensors = {
            k: reader.get_tensor(k)
            for k in reader.keys()
            if k.startswith(("workspace_entry.", "cross_pass_mixers."))
        }
    return load_loop_adapter(ADAPTER_DIR, max_passes=3), config, tensors


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_canonical_forward_matches_reference(canonical_adapter, dtype):
    adapter, cfg, tensors = canonical_adapter
    rng = torch.Generator().manual_seed(57)
    width = cfg["hc_count"] * cfg["hidden_size"]
    a, prev, x, first = (torch.randn((3, width), generator=rng).to(dtype) for _ in range(4))
    tolerance = dict(rtol=1e-6, atol=1e-6) if dtype == torch.float32 else dict(rtol=0, atol=0)
    for T in (2, 3):
        for p in range(1, T):
            expected = _entry(tensors, cfg, T, p, a, prev)
            torch.testing.assert_close(adapter.entry(T, p, a, prev), expected, **tolerance)
            for lid in cfg["mixer_layers"]:
                expected = _mixer(tensors, cfg, T, p, lid, x, prev)
                torch.testing.assert_close(adapter.mixer(T, p, lid, x, prev), expected, **tolerance)
        assert adapter.loop_cd(T, x, first, prev) is _loop_cd(cfg, T, x, first, prev)


@pytest.mark.parametrize("T", [2, 3])
def test_folded_weights_match_sushi_export(canonical_adapter, T):
    adapter, cfg, _ = canonical_adapter
    path = ADAPTER_DIR / "sushi" / f"default_t{T}" / "loop_adapter_mlx.safetensors"
    if not path.is_file():
        pytest.skip(f"Sushi export is absent at {path}")
    export = load_file(path)

    assert torch.equal(adapter.entry_a_t.bfloat16(), export["workspace_entry.entry_a_t"])
    assert torch.equal(adapter.entry_b_t.bfloat16(), export["workspace_entry.entry_b_t"])
    for lid in cfg["mixer_layers"]:
        mixer = adapter._mixers[str(lid)]
        assert torch.equal(mixer.a_t.bfloat16(), export[f"mixer.{lid}.mix_a_t"])
        assert torch.equal(mixer.b_t.bfloat16(), export[f"mixer.{lid}.mix_b_t"])
    # CPU tanh implementations can round a folded gate differently from the exporter.
    tol = dict(rtol=torch.finfo(torch.float32).eps, atol=0)
    for p in range(1, T):
        i = adapter._pass_index[T, p]
        torch.testing.assert_close(adapter.gs_tanh[i], export[f"pass.{p}.workspace_entry.gs_tanh"], **tol)
        torch.testing.assert_close(adapter.gm[i], export[f"pass.{p}.workspace_entry.gm"], **tol)
        for lid in cfg["mixer_layers"]:
            mixer = adapter._mixers[str(lid)]
            torch.testing.assert_close(mixer.gamma[i], export[f"pass.{p}.mixer.{lid}.gamma"], **tol)
            torch.testing.assert_close(1 + mixer.dkappa[i], export[f"pass.{p}.mixer.{lid}.one_plus_dkappa"], **tol)


def _checkpoint(path, *, zero_gates=False, lora=0, **overrides):
    hc, hidden, rank = 4, 5, 3
    width = hc * hidden
    cfg = dict(
        core_start=2, core_end=4, mixer_layers=[3], hc_count=hc, hidden_size=hidden,
        entry_rank=rank, mixer_rank=rank, max_trained_passes=3, s_hat_mode="rms_match",
        mixer_source="core_exit", per_pass_conditioning=True, delta_rms_match=True,
        loop_cd_omega=0.2, loop_cd_ref="first", loop_cd_rms_match=True, loop_cd_rms_mode="per_stream",
    )
    cfg.update(overrides)
    rng = torch.Generator().manual_seed(44)

    def weight(*dims):
        return torch.randn(dims, generator=rng) * 0.1

    def gate(*dims):
        return torch.zeros(dims) if zero_gates else weight(*dims)

    tensors = {
        "workspace_entry.entry_a": weight(rank, 2 * width),
        "workspace_entry.entry_b": weight(width, rank),
        "workspace_entry.norm_s.weight": weight(hc, hidden),
        "workspace_entry.norm_a.weight": weight(hc, hidden),
        "cross_pass_mixers.3.mix_a": weight(rank, width),
        "cross_pass_mixers.3.mix_b": weight(width, rank),
        "cross_pass_mixers.3.norm.weight": weight(hc, hidden),
        "layers.2.self_attn.q_proj.lora_b": torch.full((width, rank), float(lora)),
    }
    for base, slot in (
        ("workspace_entry.g_state_base", "workspace_entry.g_state"),
        ("workspace_entry.g_mix_base", "workspace_entry.g_mix"),
        ("cross_pass_mixers.3.gamma", "cross_pass_mixers.3.gamma"),
        ("cross_pass_mixers.3.delta_kappa", "cross_pass_mixers.3.dkappa"),
    ):
        tensors[base] = gate(hc, hidden)
        tensors[slot + "_pass"] = gate(3, hc, hidden)
        tensors[slot + "_rem"] = gate(3, hc, hidden)
    path.with_suffix(".json").write_text(json.dumps({"format": "looped-qwen4-exp-v1", "loop_config": cfg}))
    save_file(tensors, path)
    return cfg, tensors


@pytest.mark.parametrize(
    ("overrides", "dtype"),
    [
        ({}, torch.float32),
        ({"delta_rms_match": False, "s_hat_mode": "mul_ref_rms", "loop_cd_ref": "prev",
          "loop_cd_rms_mode": "global"}, torch.bfloat16),
        ({"per_pass_conditioning": False, "loop_cd_rms_match": False}, torch.float32),
    ],
)
def test_nonzero_loop_cd_and_untrained_pass_depth(tmp_path, overrides, dtype):
    path = tmp_path / "test.safetensors"
    cfg, tensors = _checkpoint(path, **overrides)
    adapter = load_loop_adapter(path, max_passes=5, dtype=dtype)
    assert all(buf.dtype == torch.float32 and buf.device.type == "cpu" for buf in adapter.buffers())
    rng = torch.Generator().manual_seed(5)
    a, prev, x, first = (torch.randn((3, 20), generator=rng).to(dtype) for _ in range(4))
    for T in (1, 2, 3, 5):
        expected = _loop_cd(cfg, T, x, first, prev)
        torch.testing.assert_close(adapter.loop_cd(T, x, first, prev), expected, rtol=0, atol=0)
        for p in range(1, T):
            expected_entry = _entry(tensors, cfg, T, p, a, prev)
            expected_mixer = _mixer(tensors, cfg, T, p, 3, x, prev)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                torch.testing.assert_close(adapter.entry(T, p, a, prev), expected_entry, rtol=0, atol=0)
                torch.testing.assert_close(adapter.mixer(T, p, 3, x, prev), expected_mixer, rtol=0, atol=0)


def test_alesha_v3_layout(tmp_path):
    path = tmp_path / "test.safetensors"
    cfg, tensors = _checkpoint(path)
    canonical = load_loop_adapter(path, max_passes=3)
    version3 = {}
    for key, tensor in tensors.items():
        if key.startswith("cross_pass_mixers.3."):
            key = key.replace("cross_pass_mixers.3.", "core_steps.1.mixer.", 1)
        elif key.startswith("layers.2."):
            key = key.replace("layers.2.", "core_steps.0.layer.", 1)
        if key.endswith(("norm.weight", "norm_s.weight", "norm_a.weight")):
            tensor = (1 + tensor).flatten()
        elif key.endswith(("_pass", "_rem")):
            tensor = tensor.flatten(1)
        version3[key] = tensor
    cfg.pop("max_trained_passes")
    path.with_suffix(".json").write_text(json.dumps({"version": 3, "T_max": 3, "loop_config": cfg}))
    save_file(version3, path)
    legacy = load_loop_adapter(path, max_passes=3)
    for name, expected in canonical.named_buffers():
        torch.testing.assert_close(legacy.get_buffer(name), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("max_passes", "overrides", "error"),
    [
        (2, {"lora": 1}, "Non-zero lora_b"),
        (2, {"mixer_source": "layer_tap"}, "mixer_source"),
        (0, {}, "max_passes must be at least 1"),
    ],
)
def test_loader_rejects_unsupported_checkpoints(tmp_path, max_passes, overrides, error):
    path = tmp_path / "test.safetensors"
    _checkpoint(path, **overrides)
    with pytest.raises(ValueError, match=error):
        load_loop_adapter(path, max_passes=max_passes)


def test_zero_gates_are_identity(tmp_path):
    path = tmp_path / "test.safetensors"
    _checkpoint(path, zero_gates=True)
    adapter = load_loop_adapter(path, max_passes=2)
    rng = torch.Generator().manual_seed(12)
    anchor, prev = (torch.randn((2, 20), generator=rng) for _ in range(2))
    assert torch.equal(adapter.entry(2, 1, anchor, prev), anchor)
    assert torch.equal(adapter.mixer(2, 1, 3, anchor, prev), anchor)
