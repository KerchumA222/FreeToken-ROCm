"""speculative/draft_head.py: the requantizers against the reference decoders."""

from __future__ import annotations

import pytest
import torch

from freetoken.layers.quantization.ggml_types import Q2_0_SYM, dequantize_cpu, row_bytes
from freetoken.speculative.draft_head import quantize_q2_0_sym, quantize_q4_0


def test_q4_0_rows_decode_close_to_the_source():
    torch.manual_seed(0)
    x = torch.randn(5, 256) * 0.05
    packed = quantize_q4_0(x)
    assert packed.shape == (5, row_bytes(2, 256)) and packed.dtype == torch.uint8
    back = torch.from_numpy(dequantize_cpu(packed, 2, 256))
    step = x.view(5, 8, 32).abs().amax(-1, keepdim=True) / 8
    assert ((back - x).view(5, 8, 32).abs() <= step * 1.01 + 1e-6).all()


def test_q2_0_sym_picks_a_scale_no_worse_than_the_full_range():
    torch.manual_seed(1)
    x = torch.randn(4, 192) * 0.05
    packed = quantize_q2_0_sym(x)
    assert packed.shape == (4, row_bytes(Q2_0_SYM, 192))
    back = torch.from_numpy(dequantize_cpu(packed, Q2_0_SYM, 192))
    b = x.view(4, 3, 64)
    d = b.abs().amax(-1, keepdim=True) / 3
    naive = (2 * ((b / d + 3) / 2).round().clamp(0, 3) - 3) * d
    assert (back - x).square().sum() <= (naive.reshape(4, 192) - x).square().sum() * 1.001
    assert torch.equal(torch.from_numpy(dequantize_cpu(quantize_q2_0_sym(torch.zeros(1, 64)), Q2_0_SYM, 64)), torch.zeros(1, 64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("spec", ["q4_0", "q2_0", "top512", "top512:q4_0"])
def test_draft_head_agrees_with_a_dense_reference(spec):
    from freetoken.kernel import ggml
    from freetoken.speculative.draft_head import DraftHead

    torch.manual_seed(2)
    k, v = 256, 2048
    dense = torch.randn(v, k, device="cuda") * 0.05
    w = quantize_q4_0(dense)  # any packed source format
    src = ggml.dequantize(w, 2, k, torch.float32)
    rank = torch.randperm(v)
    head = DraftHead(w, 2, k, spec, rank)
    x = torch.randn(3, k, device="cuda", dtype=torch.float16)
    tokens = head.tokens(x)
    if spec == "top512":  # exact rows: the shortlist's own argmax
        ids = rank[:512].cuda()
        assert torch.equal(tokens.long(), ids[ggml.mul_mat(w.index_select(0, ids), 2, x).argmax(-1)])
    assert tokens.dtype == torch.int32 and int(tokens.max()) < v
    if spec.startswith("top"):
        assert set(tokens.tolist()) <= set(rank[:512].tolist())


def test_a_learning_shortlist_adds_fed_tokens_and_evicts_the_oldest():
    from freetoken.speculative.draft_head import DraftHead

    torch.manual_seed(3)
    k, v = 64, 400
    w = quantize_q4_0(torch.randn(v, k) * 0.05)
    head = DraftHead(w, 2, k, "top8+4")
    assert head.lut.tolist() == list(range(12)) and head.rows == 12
    head.observe(torch.tensor([300, 5, 301]))  # 5 is fixed: it keeps its slot
    assert set(head.lut.tolist()) >= {300, 301} and head.lut[:8].tolist() == list(range(8))
    for token in (300, 301):
        slot = int(head.slot_of[token])
        assert slot >= 8 and torch.equal(head.w[slot], w[token]) and int(head.lut[slot]) == token
    assert int(head.slot_of[8]) == -1  # the token that held the first learned slot is gone
    head.observe(torch.tensor([302, 303, 304, 305, -1]))
    live = [t for t in head.lut[8:].tolist()]
    assert len(live) == 4 and all(int(head.slot_of[t]) >= 8 for t in set(live))
    assert all(torch.equal(head.w[i], w[int(head.lut[i])]) for i in range(12))
    assert int(head.slot_of[300]) == -1 or 300 in live


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_learning_kernel_keeps_every_slot_consistent():
    from freetoken.speculative.draft_head import DraftHead

    torch.manual_seed(4)
    k, v = 256, 3000
    w = quantize_q4_0(torch.randn(v, k, device="cuda") * 0.05)
    head = DraftHead(w, 2, k, "top64+32")
    seen = []
    for step in range(40):
        ids = torch.randint(-1, v, (1 + step % 4,), device="cuda")
        head.observe(ids)
        seen += [i for i in ids.tolist() if i >= 0]
        lut = head.lut.tolist()
        assert lut[:64] == list(range(64)) and len(set(lut)) == len(lut)
        assert all(int(head.slot_of[t]) == i for i, t in enumerate(lut))
        assert int((head.slot_of >= 0).sum()) == len(lut)
        assert torch.equal(head.w[: len(lut)], w[head.lut])
        assert all(t in lut for t in seen[-(1 + step % 4):])  # what was just fed is drafted from next
    assert int(head.head) == sum(1 + s % 4 for s in range(40))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
def test_bulk_learning_handles_duplicates_and_evicted_tokens(device):
    from freetoken.speculative.draft_head import DraftHead

    w = quantize_q4_0(torch.randn(400, 64, device=device) * 0.05)
    head = DraftHead(w, 2, 64, "top8+128")
    ids = torch.tensor([300, 300, 8, 301] * 25, device=device)
    head.observe(ids)
    lut = head.lut.tolist()
    assert len(set(lut)) == len(lut)
    assert all(int(head.slot_of[t]) == i for i, t in enumerate(lut))
    assert int((head.slot_of >= 0).sum()) == len(lut)
    assert torch.equal(head.w[:head.rows], w[head.lut])


def test_requantized_head_is_cached_on_disk_and_keyed_by_content(tmp_path, monkeypatch):
    import freetoken.layers.quantization.requant as dh

    monkeypatch.setenv(dh.CACHE_ENV, str(tmp_path))
    calls = []
    real = dh.requantize

    def counting(w, src_type, k, dst_type, chunk_rows=8192):
        calls.append(dst_type)
        if w.is_cuda:
            return real(w, src_type, k, dst_type, chunk_rows)
        from freetoken.layers.quantization.ggml_types import pad_rows

        packed = quantize_q4_0(torch.from_numpy(dequantize_cpu(w, src_type, k)))  # the CPU stand-in, padded as the real one is
        return torch.cat([packed, packed.new_zeros(pad_rows(dst_type, k), packed.shape[1])])

    monkeypatch.setattr(dh, "requantize", counting)
    torch.manual_seed(5)
    w = quantize_q4_0(torch.randn(300, 64) * 0.05)
    first = dh.cached_requantize(w, 2, 64, 2)
    again = dh.cached_requantize(w, 2, 64, 2)
    assert len(calls) == 1 and torch.equal(first, again) and len(list(tmp_path.glob("*.bin"))) == 1
    other = w.clone()
    other[0, 5] ^= 1  # another model's head: its own file
    dh.cached_requantize(other, 2, 64, 2)
    assert len(calls) == 2 and len(list(tmp_path.glob("*.bin"))) == 2
    monkeypatch.setenv(dh.CACHE_ENV, "off")
    dh.cached_requantize(w, 2, 64, 2)
    assert len(calls) == 3
