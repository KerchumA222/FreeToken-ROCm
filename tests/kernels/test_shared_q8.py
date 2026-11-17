"""One q8_1 quantization per activation inside a ggml.shared_q8() block, and none shared outside one."""

import pytest
import torch

from freetoken.kernel import ggml


def _counting(monkeypatch):
    calls = []
    monkeypatch.setattr(ggml, "quantize_q8_1", lambda x: calls.append(x) or torch.zeros(x.shape[0], 4, dtype=torch.uint8))
    monkeypatch.setattr(ggml, "_SHARE_Q8", True)
    return calls


def test_sharing_is_scoped_and_keyed_by_the_activation(monkeypatch):
    calls = _counting(monkeypatch)
    x = torch.randn(2, 64)
    ggml.q8_of(x), ggml.q8_of(x)
    assert len(calls) == 2  # no block: every reader quantizes
    with ggml.shared_q8():
        a = ggml.q8_of(x)
        assert ggml.q8_of(x.view(2, 64)) is a  # another view of the same rows
        with ggml.shared_q8():  # nested blocks share the outer one
            assert ggml.q8_of(x) is a
        y = torch.randn(2, 64)
        assert ggml.q8_of(y) is not a
        x.add_(1)  # an in-place change is a new version: quantized anew
        assert ggml.q8_of(x) is not a
        assert ggml.q8_of(x[:1]) is not a  # other rows
    assert len(calls) == 6
    assert ggml._q8_scope is None


def test_inference_tensors_share_within_a_block(monkeypatch):
    calls = _counting(monkeypatch)
    with torch.inference_mode():
        x = torch.randn(2, 64)
        with ggml.shared_q8():
            assert ggml.q8_of(x) is ggml.q8_of(x)
    assert len(calls) == 1


def test_blocks_written_by_the_producer_are_used_as_they_are(monkeypatch):
    calls = _counting(monkeypatch)
    x = torch.randn(1, 64)
    x._ft_q8 = torch.ones(1, 4, dtype=torch.uint8)
    assert ggml.q8_of(x) is x._ft_q8 and calls == []


def test_the_switch_turns_sharing_off(monkeypatch):
    calls = _counting(monkeypatch)
    monkeypatch.setattr(ggml, "_SHARE_Q8", False)
    x = torch.randn(1, 64)
    with ggml.shared_q8():
        ggml.q8_of(x), ggml.q8_of(x)
    assert len(calls) == 2


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@requires_cuda
@pytest.mark.parametrize("rows", [1, 3])
def test_expert_gemvs_reading_shared_blocks_match_quantizing_themselves(rows):
    """The expert GEMVs given the activation's blocks (mul_mat_id_q8, mul_mat_id_glu_q8; a rebuilt extension) give the same
    result as quantizing it themselves; an older prebuilt library ignores ``xq`` and quantizes as before."""
    from freetoken.layers.quantization.ggml_types import gguf

    q8_0 = int(gguf.GGMLQuantizationType.Q8_0)
    torch.manual_seed(rows)
    e, n, k = 8, 256, 512
    blocks = k // 32
    scales = (torch.rand(e, n, blocks, 1) * 0.01 + 0.001).half().view(torch.uint8)
    qs = torch.randint(-127, 128, (e, n, blocks, 32), dtype=torch.int8).view(torch.uint8)
    w = torch.cat([scales, qs], dim=-1).reshape(e, n, blocks * 34).cuda()
    x = torch.randn(rows, k, device="cuda").half()
    ids = torch.randint(0, e, (rows, 2), device="cuda", dtype=torch.int32)
    xq = ggml.quantize_q8_1(x)
    torch.testing.assert_close(ggml.mul_mat_id(w, q8_0, x, ids, xq=xq), ggml.mul_mat_id(w, q8_0, x, ids), rtol=0, atol=0)
    torch.testing.assert_close(ggml.mul_mat_id_glu(w, q8_0, x, ids, "swiglu", xq=xq), ggml.mul_mat_id_glu(w, q8_0, x, ids, "swiglu"),
                               rtol=0, atol=0)
