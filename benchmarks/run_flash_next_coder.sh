#!/usr/bin/env bash
# Run from the canonical checkout with its Python environment already activated.
set -euo pipefail
mode=${1:-mtp}
if [[ "$mode" != plain && "$mode" != mtp ]]; then
    echo "usage: MODEL=<first shard> [DRAFT=<sidecar>] $0 [plain|mtp]" >&2
    exit 2
fi
: "${MODEL:?Set MODEL to the Flash-Next Coder first GGUF shard}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1 FT_PREFILL_FIT=1 FT_PREFILL_RESERVE_MB=${PREFILL_RESERVE_MB:-2048}
export FT_ROUTE_BIAS=${BIAS:-0.8} FT_ROUTE_BIAS_PREFILL=0
export FREETOKEN_DISK_TIER_GRAPH=1 FREETOKEN_SPEC_VERIFY_GRAPH=1
export FREETOKEN_SMALL_GEMV=1 FREETOKEN_FUSED_ROUTER=1 FREETOKEN_QWEN35_ROUTER_GEMV=1
export FREETOKEN_GDN_FUSED_VERIFY=1 FREETOKEN_TOPK_SAMPLER=1 FREETOKEN_TURBOQUANT_DECODE_FAST=1
export FREETOKEN_QSA_GEMM_PREFILL=1 FREETOKEN_QSA_AMD_PREFILL_TUNING=1 FREETOKEN_GDN_CONV_CHANNEL_LAST=1
export FREETOKEN_PREFILL_GEMM_PICK=1 FREETOKEN_DISK_TIER_PREFILL_AHEAD=1 FT_RDNA2_GDN_TILES=1
export FT_PREFETCH= FT_VERIFY_BUDGET= FT_SPEC_MIN_P=0
args=()
if [[ "$mode" == mtp ]]; then
    : "${DRAFT:?Set DRAFT to the 512-expert MTP GGUF sidecar}"
    export FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
    args+=(--speculative-draft-tokens 3 --speculative-draft-path "$DRAFT")
fi
if [[ -n ${PROMPT_REPEATS:-} ]]; then
    args+=(--prompt-repeats "$PROMPT_REPEATS")
fi
python benchmarks/bench_decode_moe.py \
    --model "$MODEL" --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
    --moe-host-cache-mem "${HOSTMEM:-24.2GiB}" --mem-ratio 0.96 \
    --max-seq-len "${KV:-131072}" --kv-reserve-tokens "${KV:-131072}" \
    --decode "${DECODE:-256}" --measure-runs "${RUNS:-3}" --greedy \
    --json "${RESULTS:-/tmp/flash-next-coder-results.jsonl}" "${args[@]}"
