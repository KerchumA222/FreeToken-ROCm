"""The per-token-head KV formats under an fp16 model: the RDNA2 compute dtype (gfx1030 has fp16 dot instructions, no bf16 ones)."""

from __future__ import annotations

import pytest
import torch

from freetoken.kvcache.format import KV_FORMATS

from .test_triton_attention import _attend, _dequantize, _quantized_pool, _reference_paged_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton attention needs CUDA")


@pytest.mark.parametrize("fmt_name", ["int8_per_token_head", "fp8_per_token_head"])
@pytest.mark.parametrize(("path", "num_q_heads"), [
    ("paged", 4), ("decode", 4), ("decode", 16), ("decode_rows", 4), ("extend", 4), ("split_extend", 4),
])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_quantized_kv_attention_matches_the_reference_in_fp16(fmt_name: str, path: str, num_q_heads: int, head_dim: int):
    torch.manual_seed(11)
    device = torch.device("cuda")
    num_kv_heads = 2
    count, capacity = 66, 200
    q_len = {"paged": 1, "decode": 1, "decode_rows": 3}.get(path, 2)
    row = num_kv_heads * head_dim
    head_gain = torch.ones(row, device=device)
    head_gain[head_dim:] = 3.0
    k = (torch.randn(count, row, device=device) * torch.logspace(-1, 1, count, device=device)[:, None] * head_gain).half()
    v = (torch.randn(count, row, device=device) * torch.logspace(-1, 1, count, device=device)[:, None] * head_gain).half()
    slots = torch.randperm(capacity, device=device)[:count].to(torch.int32)
    k_cache, v_cache, k_scale, v_scale = _quantized_pool(fmt_name, k, v, slots, capacity, num_kv_heads, head_dim)
    q = torch.randn(q_len, num_q_heads, head_dim, device=device, dtype=torch.float16)

    k_ref = _dequantize(fmt_name, k_cache, k_scale)
    v_ref = _dequantize(fmt_name, v_cache, v_scale)
    k_extend = v_extend = None
    if path == "split_extend":
        k_extend = k[-q_len:].view(q_len, num_kv_heads, head_dim)
        v_extend = v[-q_len:].view(q_len, num_kv_heads, head_dim)
        current = slots[-q_len:].long()
        k_ref[current] = k_extend.float()
        v_ref[current] = v_extend.float()

    actual = _attend(
        path, q, k_cache, v_cache, slots,
        {"kv_format": KV_FORMATS[fmt_name], "k_scale": k_scale, "v_scale": v_scale},
        k_extend, v_extend,
    )
    assert actual.dtype == torch.float16
    expected = _reference_paged_attention(
        q.float(), k_ref, v_ref,
        torch.tensor([0, count], device=device, dtype=torch.int32),
        slots,
        torch.zeros(q_len, device=device, dtype=torch.int32),
        torch.arange(count - q_len, count, device=device, dtype=torch.int64),
        head_dim**-0.5,
        None,
    )
    torch.testing.assert_close(actual.float(), expected, atol=1e-2 * expected.abs().max().item(), rtol=1e-2)
