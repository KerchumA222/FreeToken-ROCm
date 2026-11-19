# QSA compressed-block attention experiment

The sparse QSA path normally expands each selected compressed block into four token IDs,
then launches attention over the expanded list. `FT_QSA_COMPRESSED_INDICES=1` keeps the
selected block IDs and reconstructs their four token positions inside the attention kernel.
The causal tail is handled in that kernel too. The option is off by default; GEMM prefill
and selection dumps continue to use expanded indices.

## RX 6800 kernel result

On the RX 6800 (`gfx1030`, ROCm 7.0 / Triton 3.8), the synthetic TurboQuant comparison used
one Flash-Next decode row, 24 query heads, 2 KV heads, head dimension 256, 128k context,
and 8,192 selected tokens. Each number is a median of seven graph-replay trials with 25
replays per trial. Both paths produced bit-identical outputs.

| Path | Attention | Expansion | Combined |
| --- | ---: | ---: | ---: |
| Expanded indices, tuned `(16, 64, 2)` / 1 stage | 230.095 us | 12.707 us | 242.802 us |
| Compressed block IDs, `(16, 64, 2)` / 1 stage | 234.127 us | - | 234.127 us |

This is an 8.675 us (3.6%) kernel-pipeline reduction. The compressed attention kernel alone
is slower; the gain comes from avoiding the separate expansion launch. With the untuned
two-stage arm, the net reduction was only 2.686 us (0.8%).

Reproduce the kernel comparison with:

```bash
PYTHONPATH=python python benchmarks/bench_qsa_sparse_decode.py \
  --compare-compressed --context 131072 --topk 8192 \
  --repeats 25 --trials 7 --configs 16 64 2 --stages 1
```

## Full-model result

The feature was also compared on the RX 6800 with
`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`, TurboQuant 4-bit KV, 65,536-token KV reservation,
23,091-token AIME prompt, 0.8 generation bias, zero prefill bias, disk PLE, offload MoE,
2,048 host expert slots, and graph batch size 1. The six-run commands were:

```bash
FREETOKEN_DISK_TIER_GRAPH=1 FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 \
FT_QSA_COMPRESSED_INDICES=0 PYTHONPATH=python:. \
python benchmarks/bench_decode_moe.py \
  --model /home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --backend offload --decode 128 --measure-runs 6 --max-seq-len 65536 \
  --kv-reserve-tokens 65536 --prompt-repeats 512 \
  --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 2048 --mem-ratio 0.90 --greedy
```

The compressed arm used the same command with `FT_QSA_COMPRESSED_INDICES=1`.

| Arm | Summary TG | Six measured runs |
| --- | ---: | --- |
| Expanded (default) | 17.48 tok/s | 17.09-17.55 tok/s |
| Compressed | 17.11 tok/s | 16.75-17.14 tok/s |

This does not show a full-model TG improvement. The greedy output hash varied across runs
even with the same prompt, so routing differed and the 2.1% lower compressed summary is
not a clean apples-to-apples regression either. Keep the feature opt-in until a
routing-matched benchmark demonstrates a serving-level win.

## RX 7900 XTX native HIP probe

Windows HIP 7.2 / RX 7900 XTX (`gfx1100`) cannot run the repository's PyTorch/Triton
benchmark, so `benchmarks/windows_hip/bench_qsa_index_gather.hip` isolates the address
generation and cache-gather work. It uses context 131,072, 8,192 selected tokens, ratio 4,
head dimension 256, a single FP16 KV head, random cache contents, and graph-replayed
expanded-vs-compressed arms. Eleven paired trials with 300 replays each produced:

| Tokens handled per CTA | Expanded IDs + gather | Compressed IDs + gather | Reduction |
| ---: | ---: | ---: | ---: |
| 4 | 9.197 us | 7.860 us | 14.5% |
| 8 | 9.889 us | 8.818 us | 10.8% |
| 16 | 11.520 us | 10.616 us | 7.8% |

All expanded indices and gathered outputs matched exactly. The probe supports the
hypothesis that eliminating expansion helps on gfx1100, but it excludes TurboQuant
unpacking, attention dot products, online softmax, GQA reuse, and production launch
overhead. Its percent reductions must not be read as attention or TG speedups. The
production Triton feature remains opt-in; an XTX production-path A/B still requires a
ROCm PyTorch/Triton runtime or a native port of the complete attention kernel. Reproduce
with `run_qsa_index_gather.ps1 -Repeats 300 -Trials 11`.

The follow-up `benchmarks/windows_hip/bench_qsa_gemm_attention.hip` carries the same
expanded-vs-compressed comparison through FP16 gather, grouped QK GEMMs, softmax, and PV
GEMMs for the production head counts (24 query heads, 2 KV heads, dimension 256). At
128k/8k on the XTX, the three gather layouts measured 122.880/122.494 us, 125.731/124.425
us, and 138.535/137.724 us (expanded/compressed); every output matched bit-for-bit. The
0-1% differences are too small to establish a useful XTX win and show the gather-only
benefit is largely absorbed by attention math. This uses FP16 K/V and rocBLAS, not the
production TurboQuant Triton kernel, so the result discourages prioritizing this index
change for gfx1100 but does not replace a production-path A/B.

At top-k 2,048, the same harness measured 37.039/36.137 us, 36.811/35.953 us, and
34.546/33.143 us for 4/8/16-token tiles (expanded/compressed). Those are 2.3-4.1% but
still less than 1.5 us saved. This smaller selection case does not change the conclusion:
the XTX result is too small and too indirect to justify enabling the option by default.
