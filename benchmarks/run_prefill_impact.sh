#!/usr/bin/env bash
# Run one arm of the prefill-impact measurement (see docs/investigations/prefill-cache-disruption.md).
#
#   MODEL=<first shard> [DRAFT=<mtp sidecar>] PROBE=1 ./benchmarks/run_prefill_impact.sh plain-probe
#
# Knobs (env): PROBE=1 (server-side FT_CACHE_PROBE), DRAFT=1 (MTP arm),
# DECODE / DECODE_LONG / REPEATS / SKIP / BIAS, OUT (artifact dir, default /tmp/ft-pack-bench).
set -euo pipefail
label=${1:?usage: $0 <label>}
: "${MODEL:?Set MODEL to the Flash-Next Coder first GGUF shard}"
out=${OUT:-/tmp/ft-pack-bench}
mkdir -p "$out"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1
export FT_ROUTE_BIAS=${BIAS:-0.8} FT_ROUTE_BIAS_PREFILL=0
export FREETOKEN_DISK_TIER_GRAPH=1
export FT_PREFETCH= FT_VERIFY_BUDGET= FT_SPEC_MIN_P=0
args=()
if [[ -n ${PROBE:-} ]]; then
    args+=(--probe "$out/probe-$label.jsonl")
    rm -f "$out/probe-$label.jsonl"
fi
if [[ -n ${DRAFT:-} ]]; then
    : "${DRAFT_MODEL:?Set DRAFT_MODEL to the 512-expert MTP GGUF sidecar}"
    export FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
    args+=(--speculative-draft-tokens 3 --speculative-draft-path "$DRAFT_MODEL")
fi
[[ -n ${SKIP:-} ]] && args+=(--skip $SKIP)
rm -f "$out/prefill-impact-$label.jsonl"
python benchmarks/bench_prefill_impact.py \
    --model "$MODEL" \
    --label "$label" \
    --out "$out/prefill-impact-$label.jsonl" \
    --log-dir "$out" \
    --decode "${DECODE:-32}" \
    --decode-long "${DECODE_LONG:-256}" \
    --long-repeats "${REPEATS:-320}" \
    "${args[@]}" 2>&1 | tee "$out/$label.out"
