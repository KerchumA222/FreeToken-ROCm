#!/usr/bin/env bash
# Serve DeepSeek V4.1 Flash from its GGUF through the disk tier and measure decode speed.
# Run from a checkout with its Python environment active. BIAS=0 BIAS_HOST=0 gives the unbiased baseline, GRAPH=0 eager decode.
# RX 6800, 24 GiB host pool: about 17 tok/s, QA 24/24 (0.92 memory ratio measured 17.3 against 16.2 at 0.90, 4 runs each).
set -euo pipefail
: "${MODEL:?Set MODEL to the first shard of the IST-DAS DeepSeek V4.1 Flash GGUF}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export FT_ROUTE_BIAS=${BIAS:-0.3} FT_ROUTE_BIAS_HOST=${BIAS_HOST:-0.3}
export FREETOKEN_DISK_TIER_GRAPH=${GRAPH:-1}
# fewer kernels per graph step: each costs about 4 us of dispatch gap (+17% tok/s over no fusion measured, QA 24/24)
# (wo_a always runs its eight output groups as one batched ggml mul_mat at decode sizes)
export FT_FUSE_ROUTER_BIAS=${FUSE:-1} FT_FUSE_SHARED_Q8=${FUSE:-1}
export FT_FUSE_NORM_CAST=${FUSE:-1} FT_FUSE_TQ_PACK=${FUSE:-1} FT_FUSE_TQ_ROTATE=${FUSE:-1} FT_FUSE_INDEXER_ROWS=${FUSE:-1}
# the unquantized linears (indexer, compressor) as the small-row Triton GEMV instead of hipBLASLt: 2.3 -> 1.5 ms of GPU work a step
export FREETOKEN_SMALL_GEMV=${SMALL_GEMV:-1}
# the sublayer norms as the generated kernel that also writes the q8_1 blocks the next Q5_K GEMVs read (4.0 against 6.0 us for
# RMSNorm + quantize, bit-identical; fusion_tune.py case dsv41_norm_q8)
export FT_DSV41_GENERATED_NORM=${FUSE:-1} FT_FUSE_NORM_Q8=${FUSE:-1}
port=${PORT:-8123}
log=${LOG:-/tmp/dsv41-serve.log}
python -m freetoken.cli serve --model "$MODEL" --host 127.0.0.1 --port "$port" \
    --moe-strategy offload --moe-disk-tier --moe-host-cache-mem "${HOSTMEM:-24GiB}" --ple-backend disk \
    --moe-cache-auto --moe-cache-split "profile:${PROFILE:-benchmarks/data/dsv41_expert_profile.json}" \
    --attention-backend dsv41_sparse --kv-cache-dtype turboquant_4bit_nc --dtype float16 \
    --kv-reserve-tokens 16384 --max-seq-len-override 16384 --memory-ratio "${MEMRATIO:-0.92}" \
    --max-running-requests 1 "$@" > "$log" 2>&1 &
server=$!
trap 'kill -TERM $server 2>/dev/null || true' EXIT
until grep -q "ready to serve" "$log"; do
    kill -0 $server 2>/dev/null || { tail -30 "$log" >&2; exit 1; }
    sleep 5
done
python benchmarks/dsv41_decode.py "$port" "${DECODE:-128}" "${RUNS:-3}"
if [[ -n ${QA:-} ]]; then
    python benchmarks/dsv41_qa.py "$port"
fi
