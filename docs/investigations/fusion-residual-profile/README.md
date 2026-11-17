# What small kernels are left in a Flash-Next decode step, and what fusing them is worth

RX 6800, Flash-Next Coder IQ1_M, MTP depth 3 with the shortlist draft head, route skip 0.12, code at `fe07795`.
One profiled graph step (`FT_TORCH_PROFILE`, six steps after step 60) and one eager run with Python stacks for attribution,
ranked by `benchmarks/fusion_advisor.py` (`advisor.json`).

## The step

2,884 kernels, 42.3 ms of kernel time. A normal (unprofiled) step is 50.6 ms. By time, the step is bandwidth-bound work:
quantized matrix-vector products are about half of it, then the sparse attention kernel, the expert copies and the boundary GEMVs.
By count, it is mostly small kernels.

## Remaining chains, with where they come from

| # | chain | per step | advisor's estimate | source |
|---|---|---:|---:|---|
| 1 | route-weighted sum, shared-gate mul-add, boundary kernels, quantize | 6 x 46 | 1.55 ms | `ggml.moe_weighted_sum`, `shared_gate_mul_add`, `hc.combine_mix` |
| 2 | boundary kernels, router GEMV, quantize | 5 x 48 | 1.31 ms | `hc.combine_mix`, `_fused_router`, GGUF linear `apply` |
| 3 | two elementwise, gating delta rule (x2), one unnamed, GDN tail | 6 x 36 | 1.00 ms | `gdn._verify_fused`, `_decode_kernel` |
| 4 | QSA group compress and row store, repeated | 15 x 13 | 0.93 ms | `qsa_sparse._update_index_cache` |
| 5 | small GEMV, conv update, three unnamed | 5 x 36 | 0.91 ms | `dense_linear`, `gdn._verify_fused`, `causal_conv1d_decode` |
| 6 | attention input: elementwise, Q/K prep, small GEMV, reduce | 10 x 13 | 0.68 ms | `attention.forward` |
| 7 | router, route skip, LRU ensure | 3 x 51 | 0.53 ms | `fused_topk_softmax`, `route_skip.apply`, `ensure_experts` |
| 8 | QSA merge, two elementwise, quantize | 4 x 15 | 0.24 ms | `qsa_sparse_paged_attention`, GGUF linear `apply` |

By kernel name, the largest launch counts are `quantize_q8_1` (237 a step: every quantized GEMV still quantizes its own input),
unnamed kernels from compiled extensions (177), buffer copies (185) and stream operations (146).

The advisor prices a removed kernel at its profiled gap (about 4.5 us) plus 40% of its run time, and totals the ten chains at
7.3 ms, 12% of the profiled step.

## Chain 1, fused

A MoE block's output is `sum_k(route_k * weight_k) + gate * shared`, computed by two launches and then handed to the next
boundary as `y`. The block now hands the pieces over (`MoeTail`) and the boundary's generated row kernel sums them, with the same
two rounding points. On the reference evaluator the result is bit-identical to the plain boundary of the summed pieces; on the GPU
it differs from the hand kernels by one fp16 step in about 3 values per 10,000 (the order of a ten-term fp32 sum).
`FT_HC_TAIL=0` restores the two launches.

Kernel time, hand sequence against generated, RX 6800:

| rows | hand (weighted sum, gate, boundary) | generated, tail included | generated, plain boundary |
|---:|---:|---:|---:|
| 1 | 59.3 us | 40.5 us | 39.6 us |
| 2 | 79.2 us | 40.8 us | 40.1 us |
| 4 | 79.1 us | 54.2 us | 50.5 us |

So at four rows the tail costs 3.7 us inside the kernel where it cost 8.7 us as two launches.

Serving (`moe-tail-ab-rx6800.json`; the trace confirms the fused path at 1 to 4 rows):

| arm | ms per step | greedy tok/s | drafts accepted |
|---|---:|---:|---:|
| off | 50.6 | 55.7 | 0.611 |
| on | 50.5 | 58.6 | 0.656 |
| off | 50.7 | 55.6 | 0.611 |
| on | 50.5 | 56.9 | 0.626 |

92 launches a step are gone and the step is 0.15 ms shorter, 0.3%. The tok/s spread between the two "on" arms (and their
different acceptance) is text, not speed: the configuration is the same.

## What that says about the rest

The saving came to about 1.6 us per removed launch, against the advisor's 4.5 us and more. Two reasons: the work does not
disappear, it moves into the kernel that absorbs it; and gaps in a profiled run are longer than in a normal one. Scaling the
other chains by the same factor, all ten together are worth roughly 1.5 to 2.5 ms of a 50.6 ms step, for a fusion each.

The step is about 85% bandwidth-bound kernels. What remains for the compiler here is real but small, a few tenths of a
millisecond per chain. The levers that still have percent-level size are about bytes, not launches: the dense projection format
(a 2 to 4% shorter step, with a fidelity cost), the sparse attention kernel (3.5 ms a step, untuned on the live shape), and the
expert copies (3.0 ms a step).
