# Generated q/k norm + rotary embedding, traced from the Transformers Qwen3 reference

Measured 2026-11-14 on the RX 6800 (gfx1030, ROCm 7.14 SDK, Triton), fp16.

## The region

Between the qkv projection and attention, Qwen3 (and Flash-Next's full-attention layers, the fusion advisor's chain #4) runs a
per-head RMSNorm on q and on k, then NeoX rotary. FreeToken's library path is three launches: `RMSNorm.forward_inplace` on q, on k,
and `RotaryEmbedding.forward` (one Triton kernel over q and k, gathering cos/sin from the cache by position).

`models/qwen3/fusion.py:QKNormRope` writes that step with the Transformers modules themselves (`Qwen3RMSNorm`,
`apply_rotary_pos_emb`, `rotate_half`) over FreeToken's cos/sin cache (`[position, cos half | sin half]`, fp32). It traces to one
generated row kernel. No hand IR and no new hand kernel.

## What the compiler gained (none of it rotary-specific)

- `gather`: `table[index]` from an integer input; the index stays an integer and only addresses (`fusion/ir.py`, `compile.py`).
- `concat` along an axis: each piece indexes its own axis and the concatenated axis is unbound inside it, so `torch.cat((-x2, x1))`
  reads the shifted half through the slice.
- Full-axis statistics are evaluated at the program's canonical lanes. A shifted `rotate_half` lane reuses the head's norm statistic
  (one memo entry) instead of summing over shifted, half-masked lanes.
- Horizontal fusion: stores over different grid axes (q over 16 heads, k over 8) get separate spans of program ids in one launch,
  24 programs, instead of a 16 x 8 grid with masked duplicates. A value that lacks a grid axis now gets a one-program region rather
  than a `g == 0` mask.
- Tracer: `x[..., a:b]` slices, `table[positions]`, `torch.cat` (pieces cut from one axis and laid back to its size are that axis
  again, so they broadcast by name), `x.shape[-1] // 2`, integer inputs, and submodule parameters (`q_norm.weight` becomes the input
  `q_norm_weight`).
- Caller-supplied output buffers may alias inputs where each program reads its whole tile before writing it. The model writes q and k
  back into the qkv projection, because the KV-cache store requires k laid out like v (a view of qkv); a fresh contiguous k failed
  its layout check.

## Results

Scoreboard (`benchmarks/fusion_tune.py --cases qk_norm_rope qk_norm_rope_32x8`), us per call, same captured-graph harness:

| heads q/kv | rows | hand (3 launches) | generated (1) | ratio |
|---|---:|---:|---:|---:|
| 16 / 8 (Qwen3-0.6B) | 1 | 8.88 | 3.23 | 2.75x |
| 16 / 8 | 4 | 8.91 | 3.30 | 2.70x |
| 32 / 8 | 1 | 8.88 | 3.23 | 2.75x |
| 32 / 8 | 4 | 8.89 | 3.32 | 2.68x |

3.2 us is the one-launch floor on this GPU, so the kernel is at it.

Qwen3-0.6B end to end, `FT_QWEN3_FUSE=1` (generated decoder norms, SwiGLU and now q/k norm + rotary) against 0
(`fusion-qk-norm-rope-results/`):

- Engine against Transformers, teacher-forced: top-1 agreement at all 68 positions in both modes; largest logit RMS difference 0.0170
  generated, 0.0143 library.
- Serving, 64 tokens, six requests per arm, arms off/on/on/off: 88.7 and 88.7 tok/s off, 90.3 and 90.1 on (+1.7%). All 24 responses
  are byte-identical across arms. The earlier run with only the norms and SwiGLU generated (`qwen3-fusion-results/`) was 88.45 against
  88.65, so this region accounts for nearly all of the gain.

Tests: `tests/fusion/test_fusion_rope.py`: CPU reference evaluation equals the eager Transformers module exactly (fp16 and bf16);
on the GPU the generated kernel matches the eager module and FreeToken's norm + rope kernels within one fp16/bf16 ulp across 1, 4
and 5 rows, head counts 16/8, 8/8 and 14/2, int32 and int64 positions, and in place into a qkv buffer (v untouched). The fusion and
Qwen3 suites pass, 55 tests in the staged run plus the full 214 earlier.

## Limits

NeoX rotary with rotary_dim == head_dim only (partial rotary and interleaved GPT-J layout fall back to the library path), at most 4
rows, fp16/bf16. The in-place write is legal for this kernel's access pattern; the compiler does not yet prove aliasing safety in
general, so callers pass aliased outputs deliberately. Flash-Next's attention uses its own QSA path and is not wired.

Reproduce:

```bash
python -m pytest tests/fusion/test_fusion_rope.py -q
python benchmarks/fusion_tune.py --rows 1 4 --cases qk_norm_rope qk_norm_rope_32x8
FT_QWEN3_FUSE=1 python benchmarks/qwen3_fusion_logits.py "$QWEN3_CHECKPOINT" --json /tmp/logits-1.json
python benchmarks/qwen3_fusion_serve.py "$QWEN3_CHECKPOINT" --json /tmp/serve.json
```
