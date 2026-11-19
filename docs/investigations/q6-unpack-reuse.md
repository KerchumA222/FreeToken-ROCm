# Q6_K unpack reuse across speculative verify rows

On the RX 6800, sharing unpacked Q6_K integer fragments across 2-4 activation
vectors improved short-prompt Flash-Next MTP throughput by 3.4% in two A/B
pairs. Reuse is enabled by default on gfx1030 for 2-4 activation vectors.
`FT_Q6_REUSE=0` disables it; `FT_Q6_REUSE=1` explicitly enables it elsewhere.
Other architectures retain their existing default dispatch.
This experiment requires no stored-format conversion or extra weight allocation.

## Implementation

`mul_mat_vec_q6_reuse` in `kernel/csrc/gguf/mmvq.cuh` unpacks the six-bit
integers, per-subblock scales, and block scale before looping over activation
vectors. The integer dot products and floating-point scale application still
run per vector. Partial sums and warp reductions remain FP32, with the same
per-vector accumulation order as the existing kernel. Output is cast to the
caller's dtype. Other quantization types, single-vector decode and batches
larger than four use the existing dispatch.

The previous rejected experiment merely increased vectors per block through
the generic dot helper. This version explicitly hoists integer unpacking out
of that helper's per-vector work.

## Kernel measurements

Captured-graph medians, 30 repeats and five trials, random quantized integers
with finite block scales. Four activation vectors, microseconds per call:

| Matrix (output x input) | Baseline | Reuse |
|---|---:|---:|
| QKV, 10240 x 2560 | 137.18 | 85.77 |
| SSM output, 2560 x 6144 | 86.85 | 68.64 |
| Attention gate, 6144 x 2560 | 88.75 | 59.33 |
| Attention output, 2560 x 6144 | 86.87 | 68.62 |
| LM head, 248320 x 2560 | 2830.24 | 2234.36 |

All tested production shapes matched the existing kernel bit for bit for
2, 3 and 4 vectors. Full measurements: `q6-reuse-micro.txt`.

## End-to-end measurements

Same ROCm 7.14 / PyTorch 2.11 environment, half-expert-pruned Flash-Next Coder
checkpoint, 96-token AIME prompt, 256 requested output tokens, greedy. Both
arms use three MTP drafts, fixed depth 3, bias 0.8, prefill bias 0, packed GPU
and fully pinned/prewarmed host pools, memory ratio 0.96 and 128k TurboQuant KV
reservation. Only `FT_Q6_REUSE` changes. Baseline and candidate use the same
compiled extension from `/tmp/ft-q6-reuse-build` on the guest.

| Run order | Samples (tok/s) | Mean |
|---|---|---:|
| Baseline first | 47.52, 48.54, 48.06 | 48.04 |
| Reuse second | 49.15, 50.15, 49.33 | 49.54 |
| Reuse first | 49.21, 50.20, 49.66 | 49.69 |
| Baseline second | 47.58, 48.38, 47.76 | 47.90 |

Across six samples per arm: 47.97 -> 49.62 tok/s, +3.4%. Every paired output
hash matches. Raw results: `q6-reuse-e2e.jsonl`. These are short-prompt decode
measurements; long-context throughput and prefill were not measured here.

## Verification and reproduction

Hardware regression tests: 40 passed, 32 deselected. They compare with the
existing kernel exactly for FP16 and FP32 outputs, 1-5 vectors, 67 output rows
(a partial row tile), and input widths 256, 768, 2560 and 6144. Block scales
vary and remain finite. This is numerical equivalence testing, not a broad
model quality evaluation or validation on other GPU architectures.

After enabling the gfx1030 default, all 40 cases also passed with the variable
unset. A hardware profiler trace confirmed the reuse kernel is selected with
`FT_Q6_REUSE` unset and the original kernel is selected with `FT_Q6_REUSE=0`.

```bash
python benchmarks/bench_q6_reuse.py
python -m pytest -q tests/kernels/test_gguf_mmq.py -k q6_unpack_reuse_matches_default
# MODEL and DRAFT are set as in flash-next-pinned-expert-pool.md:
FT_Q6_REUSE=0 RESULTS=/tmp/q6-base.jsonl bash benchmarks/run_flash_next_coder.sh mtp
FT_Q6_REUSE=1 RESULTS=/tmp/q6-opt.jsonl bash benchmarks/run_flash_next_coder.sh mtp
```

Use a fresh `TORCH_EXTENSIONS_DIR` after changing the included `.cuh` source:
the previous experiments encountered stale header builds. The architecture
default is scoped to the tested gfx1030 device family.
