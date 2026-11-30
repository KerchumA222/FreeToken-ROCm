# Fixed-token compiler comparison and IQ4_NL loading

## Measurement contract

`benchmarks/qwen3_fusion_model.py` now times the same reference-generated tokens
in every arm, with identical prompts, checkpoint, dtype and cache lengths.
Token tensors are allocated before the clock; there is no argmax in the timed
loop. Each prompt has one warmup trial and two measured trials, 32 decode
steps each. The arm order is reference, hand, generated, hand repeat,
generated repeat, hand final. This catches drift without selecting one best run.

Checkpoint: Qwen/Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca.
GPU: RX 7900 XTX; torch 2.11.0+rocm7.2; float16; Transformers eager attention.
The four prompts are recorded in `fusion-fixed-token-7900.json`.

Only Qwen3 RMSNorm modules are substituted; attention and dense projections
are shared library implementations. Generated norms use the existing guarded
small-row adapter, and prefill can retain the reference norm path. Timing
includes eager Python dispatch, allocation, model compute, and growing KV caches.
It excludes initial prefill, token allocation, JIT compilation and warmup.
It is a complete-model measurement of norm substitution, not an isolated kernel
benchmark or a FreeToken/Flash-Next serving benchmark.

## Observed results

Median milliseconds per decode token, eight samples per arm:

| arm | ms/token |
|---|---:|
| hand | 13.373 |
| generated | 14.271 |
| hand repeat | 13.421 |
| generated repeat | 14.573 |
| hand final | 13.265 |

The generated eager path is slower in both repetitions. These results include
its Python/runtime overhead; they do not attribute the gap solely to GPU code.
There is no speedup claim. Next profiling should distinguish dispatch overhead
from kernel latency, then test graph capture rather than changing math to chase
this number. The reference arm median was 12.661 ms/token.

Every arm produced the same 32 greedy tokens on all four prompts. Both hand
and generated paths retained top-1 agreement at all 64 checked teacher-forced
decode positions; logits differ by floating-point rounding. This is bounded
coverage, not general quality proof. Timed workloads remain fixed even if a
future kernel changes greedy output.

Reproduction (with the working ROCm environment and required dependencies):

```bash
HSA_ENABLE_DXG_DETECTION=1 PYTHONPATH=python python benchmarks/qwen3_fusion_model.py /path/to/Qwen3-0.6B --json results.json
```

The Flash-Next/MTP compiler-region serving speed comparison remains open. Its
previous different-text A/B runs are not replaced by this smaller-model result.

The newer [performance-gap investigation](fusion-performance-gap.md) identifies
repeated runtime metadata work and the adapter's Q/K-head fallback, and compares
the corrected generated path with the hand-written arm. The numbers above
describe the earlier runtime and four-row adapter policy.

## IQ4_NL compiler loader

The runtime already supported requantizing weights into IQ4_NL. This change
adds compiler storage metadata, reference decoding, the Triton nibble/codebook
loader and native HIP lowering using the vendored `dequantize_iq4_nl_q` routine
and its codebook. Each 32-value block is an fp16 scale and 16 nibble-pair bytes.
Both halves use the nonlinear signed codebook; there is no Q4_0 zero offset.

The existing packed-contraction test now checks IQ4_NL against the independent
GGUF decoder, including negative scales, padded N/K tiles, fp16/bf16 and native
fused activation/projection/residual. Four GPU cases pass on both gfx1030 and
gfx1100; two CPU cases pass locally. This adds an available compiler format,
not automatic model dispatch or a new quantization default.

After the IQ4_NL change, the full fusion suite passed on the XTX: **303 passed**.
