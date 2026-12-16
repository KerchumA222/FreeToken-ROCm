import pytest
import torch
import torch.nn.functional as F

from freetoken.models.qwen3_vl import vision


def test_chunked_vision_attention_matches_whole_image(monkeypatch):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 4, 37, 8) for _ in range(3))
    # 4 heads x 37 keys x 8 bytes x 5 rows: chunks of 5 query rows over all heads, the last one short
    monkeypatch.setattr(vision, "_ATTN_BYTES", 4 * 37 * 8 * 5)
    monkeypatch.setattr(vision, "_MIN_ROWS", 1)
    out = vision._attend_chunked(q, k, v)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v))


def _cpu_tower(deepstack):
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.qwen3_vl import Qwen3VLVisionModel, VisionConfig

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    vc = VisionConfig(
        hidden_size=64, depth=3, num_heads=4, intermediate_size=128, patch_size=16, temporal_patch_size=2,
        spatial_merge_size=2, num_position_embeddings=16, out_hidden_size=32, in_channels=3,
        deepstack_visual_indexes=deepstack,
    )
    tower = Qwen3VLVisionModel(vc)
    torch.manual_seed(0)
    # large enough that attention is sharp: at 0.02 a wrong rope row moves the output below the tolerance
    for p in tower.state_dict().values():
        p.normal_(0, 0.3)
    return tower, vc



@pytest.mark.parametrize("deepstack", [(), (0, 2)])
def test_host_parked_forward_matches_the_resident_forward(monkeypatch, deepstack):
    tower, vc = _cpu_tower(deepstack)
    # the fused rope kernel is GPU-only; the eager rope takes the same positions
    monkeypatch.setattr(vision, "_apply_vision_rope", lambda q, k, cache, positions, hd: vision._apply_vision_rope_eager(q, k, cache, positions))
    feature = torch.randn(12 * 16, 3 * 2 * 16 * 16)
    grid = [[1, 12, 16]]
    resident = tower.forward(feature, grid)
    # 192 patches in 40-row round trips (whole merge windows), the last one short; attention in 7-row chunks
    monkeypatch.setattr(vision, "_HOST_PARK_PATCHES", 0)
    monkeypatch.setattr(vision, "_HOST_PARK_ROWS", 40)
    monkeypatch.setattr(vision, "_ATTN_BYTES", 4 * 192 * 4 * 7)
    parked = tower.forward(feature, grid)
    assert parked.shape == resident.shape == (48, vc.out_hidden_size * (1 + len(deepstack)))
    torch.testing.assert_close(parked, resident)


def test_matmul_vision_attention_matches_sdpa(monkeypatch):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 4, 37, 8) for _ in range(3))
    monkeypatch.setattr(vision, "_ATTN_MATMUL", True)
    monkeypatch.setattr(vision, "_ATTN_BYTES", 4 * 37 * 4 * 5)
    monkeypatch.setattr(vision, "_MIN_ROWS", 1)
    torch.testing.assert_close(vision._attend_chunked(q, k, v), F.scaled_dot_product_attention(q, k, v))


@pytest.mark.parametrize("matmul", [False, True])
def test_short_chunks_split_the_heads_instead(monkeypatch, matmul):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 5, 37, 8) for _ in range(3))
    monkeypatch.setattr(vision, "_ATTN_MATMUL", matmul)
    per_row = 37 * (4 if matmul else 8)
    # room for 2 heads x 10 rows: 10-row chunks of heads (0, 1), (2, 3), (4,), not 4-row chunks of all 5 heads
    monkeypatch.setattr(vision, "_ATTN_BYTES", 2 * 10 * per_row)
    monkeypatch.setattr(vision, "_MIN_ROWS", 10)
    torch.testing.assert_close(vision._attend_chunked(q, k, v), F.scaled_dot_product_attention(q, k, v))


def test_patch_embed_gemm_matches_conv3d(monkeypatch):
    tower, vc = _cpu_tower(())
    pixels = torch.randn(24, 3 * 2 * 16 * 16)
    monkeypatch.setattr(vision, "_PATCH_MATMUL", False)
    conv = tower.patch_embed.forward(pixels)
    monkeypatch.setattr(vision, "_PATCH_MATMUL", True)
    # the same 1536-term sums in another order: fp32 rounding only
    torch.testing.assert_close(tower.patch_embed.forward(pixels), conv, rtol=1e-4, atol=1e-4)
