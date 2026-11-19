# Unified ROCm branch

The `unified` branch starts from `dsv41-wip` and keeps upstream's GGML and
QuantConfig implementation. It merges `flashml/main` through ee43b2a and adds
selected Flash-Next optimizations to that implementation.

## Changes and decisions

- Flash-Next's benchmark enables the existing ROCm opt-ins, including GDN
  tiles. Small GEMV supports up to eight rows.
- Host expert pools redistribute unused capacity and can prewarm using
  `FT_TIER_PREWARM`. `MOE_EXACT_SLOT_FIT` was carried from the archive.
- Prefill fitting and a VRAM reserve are opt-in. Verify pools get enough slots
  for the admitted MTP depth. Disk-tier prefill can reuse GPU-resident experts.
- Upstream's graph, linear attention, shared GDN and speculative interfaces
  were merged with the existing MTP, DFlash2 and DSpark paths. The two
  speculative runtimes share the algorithm flag and dispatch separately.
- The upstream GDN verify convolution now passes the ROCm tap-precision flag
  required by the fork's Triton kernel. Its GDN reference parity test failed
  before the fix and passed afterward for both tested configurations.
- DeepSeek checks for the optional offload cache before using its predictor,
  allowing resident expert layers to run the tiny-model reference tests.
- Fixed decode KV splits were dropped because upstream has a split cap. Fork
  benchmarks that depend on the removed GGUF kernel API were not carried over.
  Expandable segments remain disabled on ROCm due to observed corruption.

## Measurements

The RX 6800 gfx1030 host used the repository's Flash-Next recipe and the
DeepSeek recipe with route biases 0.3/0.3, graph decode and memory ratio 0.92.
These are separate runs, not a simultaneous comparison.

Flash-Next used `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M` with the IQ2XS/IQ4NL MTP
sidecar and `C=~/ft-unified TAG=unified-final-mtp CACHE=unified-final bash
/tmp/un-recipe.sh`; the same recipe with `MODE=plain` measured plain decode.
DeepSeek used `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS` with
`TREE=~/ft-unified RUNS=4 QA=1 ENVX="FT_ROUTE_BIAS=0.3
FT_ROUTE_BIAS_HOST=0.3 FREETOKEN_DISK_TIER_GRAPH=1" bash
/tmp/dsv-baseline.sh unified-final`. The host scripts set the local checkpoint
paths and ROCm environment; `benchmarks/run_flash_next_coder.sh` and
`benchmarks/run_dsv41_flash.sh` contain the corresponding recipes.

- Before the final upstream merge, Flash-Next MTP achieved 52.6 / 53.0 / 51.2
  tokens/s with 661 ms TTFT; the reference achieved 51.6 / 52.3 / 51.6 and
  629 ms. Plain decode achieved 35.0 / 34.9 / 35.5 versus 34.0 / 34.1 / 33.9.
- At merge tip 30b2f71, Flash-Next MTP achieved 53.37 / 51.30 / 53.10
  tokens/s, median warm TTFT 628 ms. The generated sample was coherent;
  plain decode had a median of 34.70 tokens/s. A subsequent forced 768-token
  run on the working tree produced the correct answer, 70, with valid
  reasoning, then continued with control-token text.
- Before the final upstream merge, DeepSeek achieved 16.15 / 17.20 / 17.21 /
  17.02 tokens/s and 24/24 QA; same-session reference achieved 16.08 / 15.53 /
  17.59 / 16.67 and 24/24 QA.
- At merge tip 30b2f71, DeepSeek achieved 16.22 / 16.30 / 16.92 / 17.85
  tokens/s and 24/24 QA.
- With the subsequent GDN and resident-expert fixes applied, DeepSeek measured
  16.08 / 17.03 / 17.38 / 17.03 tokens/s and 24/24 QA.

## Test results and remaining validation

On the GPU host, a non-slow selection of scheduler, attention, speculative,
engine, MoE, KV cache, layer, GGML, DeepSeek kernel and Qwen tests finished
with 1,272 passed, 64 skipped and 63 deselected. The selection excluded
NVFP4-named cases and the mixed-format test that invoke the aborting kernel,
the two reference FP4 cases and the reference Qwen snapshot case. The GDN
reference parity tests passed both configurations after the fix. Existing
speculative scheduler and graph test fixtures were updated for the merged APIs.

The non-slow DeepSeek model directory passed 46 tests with two skips after
fixing a pre-existing missing-cache error. Two FP4 GEMV tolerance cases and a
Qwen PLE snapshot equality case fail on both branches. NVFP4 tests abort in
the ROCm Triton compiler; the abort also reproduces on `dsv41-wip`. These
cases were excluded from the broad rerun. The marked-slow full-checkpoint
expert parity test was stopped because it drove the host into swap. A complete
test comparison remains outstanding.
