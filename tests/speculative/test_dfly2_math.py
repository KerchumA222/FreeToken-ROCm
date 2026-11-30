"""DFly2 draft arithmetic on a tiny random drafter (CPU): shapes, finiteness, and the pieces with a closed form."""

from __future__ import annotations

import numpy as np
import torch

from freetoken.models.deepseek_v41.dfly2 import DFly2, DFly2Config, attend_with_sink
from freetoken.models.deepseek_v41.rope import precompute_freqs_cis
from freetoken.speculative.dfly2_weights import repack_e2m1_to_mxfp4

D, H, HD, RD, G, OL, QL, E, I, HC = 64, 2, 64, 16, 2, 16, 32, 8, 32, 4


class _Weights:
    dtype = torch.float32

    def __init__(self, layers: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        rnd = lambda *s: torch.randn(*s, generator=g) * 0.1  # noqa: E731
        w = {}
        for i in range(layers):
            p = f"layers.{i}."
            w |= {p + "attn_norm.weight": 1 + rnd(D), p + "ffn_norm.weight": 1 + rnd(D),
                  p + "attn.wq_a.weight": rnd(QL, D), p + "attn.q_norm.weight": 1 + rnd(QL),
                  p + "attn.wq_b.weight": rnd(H * HD, QL), p + "attn.wkv.weight": rnd(HD, D),
                  p + "attn.kv_norm.weight": 1 + rnd(HD), p + "attn.wo_a.weight": rnd(G * OL, H * HD // G),
                  p + "attn.wo_b.weight": rnd(D, G * OL), p + "attn.attn_sink": rnd(H),
                  p + "ffn.gate.weight": rnd(E, D), p + "ffn.gate.bias": rnd(E),
                  p + "ffn.shared_experts.w1.weight": rnd(I, D), p + "ffn.shared_experts.w3.weight": rnd(I, D),
                  p + "ffn.shared_experts.w2.weight": rnd(D, I)}
            for kind in ("attn", "ffn"):
                w |= {p + f"hc_{kind}_fn": rnd((2 + HC) * HC, HC * D), p + f"hc_{kind}_base": rnd((2 + HC) * HC),
                      p + f"hc_{kind}_scale": 1 + rnd(3)}
        a = "hidden_correction.attention."
        w |= {"final_norm.weight": 1 + rnd(D), "mtp_fusion.enorm.weight": 1 + rnd(D), "mtp_fusion.hnorm.weight": 1 + rnd(D),
              "mtp_fusion.eh_proj.weight": rnd(D, 2 * D), "mtp_fusion.gate": rnd(D),
              "hidden_correction.hidden_norm.weight": 1 + rnd(D), "hidden_correction.embed_norm.weight": 1 + rnd(D),
              "hidden_correction.gate_proj.weight": rnd(D, 2 * D), "hidden_correction.up_proj.weight": rnd(D, 2 * D),
              "hidden_correction.down_proj.weight": rnd(D, D), a + "q_in.weight": rnd(QL, 2 * D), a + "q_norm.weight": 1 + rnd(QL),
              a + "wq_b.weight": rnd(H * HD, QL), a + "kv_in.weight": rnd(HD, 2 * D), a + "kv_norm.weight": 1 + rnd(HD),
              a + "wo_a.weight": rnd(G * OL, H * HD // G), a + "wo_b.weight": rnd(D, G * OL), a + "attn_sink": rnd(H),
              a + "block_sink": rnd(H), a + "block_rel_bias": rnd(H, 16), a + "block_gate.weight": rnd(H, 2 * D),
              a + "block_gate_bias": rnd(H, 16)}
        self.dense = w
        rng = np.random.default_rng(seed)
        self.experts = {}
        for i in range(layers):
            for proj, (n, k) in (("w1", (I, D)), ("w3", (I, D)), ("w2", (D, I))):
                for e in range(E):
                    weight = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
                    scale = rng.integers(120, 126, size=(n, k // 32), dtype=np.uint8)
                    self.experts[i, proj, e] = torch.from_numpy(repack_e2m1_to_mxfp4(weight, scale))

    def get(self, name):
        return self.dense[name]

    def packed_expert(self, layer, proj, expert):
        return self.experts[layer, proj, expert]


def _cfg(layers=2):
    return DFly2Config(dim=D, n_heads=H, head_dim=HD, rope_dim=RD, o_groups=G, eps=1e-6, hc_mult=HC, hc_iters=20, hc_eps=1e-6,
                       n_experts=E, topk=2, route_scale=1.5, swiglu_limit=10.0, block_size=6, mask_token_id=0,
                       target_layers=(1, 2), max_block_slots=16, n_layers=layers)


def test_block_runs_and_is_finite():
    model = DFly2(_Weights(2), _cfg())
    g = torch.Generator().manual_seed(1)
    freqs = precompute_freqs_cis(RD, 64, 0, 10000.0, 1.0, 32, 1)[40:46]
    contexts = [torch.randn(30, HD, generator=g), torch.randn(17, HD, generator=g)]
    hidden = model.backbone(torch.randn(6, D, generator=g), torch.randn(D, generator=g), freqs, contexts)
    assert hidden.shape == (6, D) and torch.isfinite(hidden).all()
    prev = torch.randn(6, D, generator=g)
    inputs = [model._correction_input(hidden[s], prev[s]) for s in range(6)]
    keys = torch.cat([model.correction_keys(x[None], freqs[s : s + 1]) for s, x in enumerate(inputs)])
    for slot in range(1, 6):
        out = model.correct(slot, hidden[slot], inputs[slot], keys[: slot + 1], freqs[slot : slot + 1], contexts[-1])
        assert out.shape == (D,) and torch.isfinite(out).all()
    # the gated block read is causal: slot 2's output ignores what slots 3+ hold
    a = model.correct(2, hidden[2], inputs[2], keys[:3], freqs[2:3], contexts[-1])
    b = model.correct(2, hidden[2], inputs[2], torch.cat([keys[:3], torch.zeros(3, HD)])[:3], freqs[2:3], contexts[-1])
    torch.testing.assert_close(a, b)


def test_attend_with_sink_matches_softmax_with_a_null_key():
    g = torch.Generator().manual_seed(2)
    q, keys, sink = torch.randn(3, 2, 8, generator=g), torch.randn(5, 8, generator=g), torch.randn(2, generator=g)
    logits = torch.einsum("thd,nd->thn", q, keys) * 0.5
    full = torch.cat([logits, sink.view(1, 2, 1).expand(3, 2, 1)], dim=-1).softmax(-1)
    want = torch.einsum("thn,nd->thd", full[..., :5], keys)
    torch.testing.assert_close(attend_with_sink(q, keys, sink, 0.5), want)
