"""A quantized GGUF keeps ``wo_a`` packed, one Linear per output group: the name mapping and the row slices each group is loaded from."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from freetoken.layers.quantization.ggml_types import pad_rows
from freetoken.models.deepseek_v41.gguf import to_gguf, wo_a_weights
from freetoken.models.gguf import reader

from .test_engram import _write_gguf

Q5_K, F16 = 13, 1
K, ROW_BYTES = 256, 176  # one Q5_K block per row


def test_group_modules_map_to_the_attn_output_a_tensor():
    types = {"blk.7.attn_output_a.weight": Q5_K}
    for g in (0, 5, 11):
        assert to_gguf(f"model.layers.7.attn.wo_a_groups.{g}", types) == ("blk.7.attn_output_a",)
    assert to_gguf("model.layers.7.attn.wo_a", types) == ()  # the fp16 matrix still has no tensor of its own


def _info(tmp_path, ggml_type, ne, raw):
    path = tmp_path / "m.gguf"
    _write_gguf(path, [("blk.0.attn_output_a.weight", ggml_type, ne, raw)])
    for fn in (reader._reader, reader.load_gguf_metadata, reader.gguf_split_paths, reader.gguf_tensor_index):
        fn.cache_clear()
    return reader.gguf_tensor_index(str(path))["blk.0.attn_output_a.weight"]


def test_packed_wo_a_is_split_into_one_slice_of_rows_per_group(tmp_path):
    groups, per_group = 3, 4
    raw = np.random.default_rng(0).integers(0, 256, (groups * per_group, ROW_BYTES), dtype=np.uint8)
    raw[:, :4] = np.array([np.float16(0.01).view(np.uint16)] * 2, dtype=np.uint16).view(np.uint8)  # small finite d and dmin
    info = _info(tmp_path, Q5_K, (K, per_group, groups), raw.tobytes())
    args = SimpleNamespace(o_groups=groups, n_heads=groups, head_dim=K)  # K = n_heads * head_dim / o_groups

    got = dict(wo_a_weights("model.layers.0.attn", info, args))
    assert "model.layers.0.attn.wo_a" not in got
    pad = pad_rows(Q5_K, K)
    for g in range(groups):
        (name,) = [n for n in got if n.startswith(f"model.layers.0.attn.wo_a_groups.{g}.")]
        w = got[name]
        assert w.dtype == torch.uint8 and w.shape == (per_group + pad, ROW_BYTES)
        assert torch.equal(w[:per_group], torch.from_numpy(raw[g * per_group : (g + 1) * per_group]))
        assert not w[per_group:].any()  # the kernels' tail reads land on zeros


def test_a_float_wo_a_stays_one_fp16_matrix(tmp_path):
    groups, per_group = 2, 3
    values = np.random.default_rng(1).standard_normal((groups, per_group, K)).astype(np.float16)
    info = _info(tmp_path, F16, (K, per_group, groups), values.tobytes())
    args = SimpleNamespace(o_groups=groups, n_heads=groups, head_dim=K)
    got = dict(wo_a_weights("model.layers.0.attn", info, args))
    assert list(got) == ["model.layers.0.attn.wo_a"]
    assert got["model.layers.0.attn.wo_a"].dtype == torch.float16
    assert torch.equal(got["model.layers.0.attn.wo_a"], torch.from_numpy(values).flatten(0, 1))
