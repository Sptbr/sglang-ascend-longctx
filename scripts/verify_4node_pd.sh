#!/usr/bin/env bash
# ==============================================================================
# Post-Install Verification & Benchmark Suite for 4-Node A3 PD Disaggregation
#
# Run AFTER `bash scripts/install.sh` to validate both node-level setup and
# end-to-end 4-node PD correctness, long-context accuracy, and throughput/TPOT.
#
# Usage:
#   1) Before starting servers (run inside container on each node, ~30s):
#        bash scripts/verify_4node_pd.sh preflight
#
#   2) After starting P + D + Router (run on router/client node):
#        export ROUTER_URL="http://127.0.0.1:6688"
#        export P0_URL="http://10.0.0.1:8000"        # optional, for health check
#        export D0_URL="http://10.0.0.3:8001"        # optional, for health check
#        export MODEL_PATH="/models/DeepSeek-V3.2-W8A8"
#        bash scripts/verify_4node_pd.sh all --tag baseline
#        bash scripts/verify_4node_pd.sh all --tag lossless
#        bash scripts/verify_4node_pd.sh all --tag decode_opt6
#        bash scripts/verify_4node_pd.sh all --tag full_pd_opt6
#
#   3) Individual stages:
#        bash scripts/verify_4node_pd.sh health
#        bash scripts/verify_4node_pd.sh smoke       --tag decode_opt6
#        bash scripts/verify_4node_pd.sh accuracy    --tag full_pd_opt6
#        bash scripts/verify_4node_pd.sh bench       --tag decode_opt6
#        QUICK=1 bash scripts/verify_4node_pd.sh bench --tag decode_opt6
#
#   4) Compare all completed tags against baseline:
#        bash scripts/verify_4node_pd.sh compare ./results_4node_pd
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVAL_PY="$REPO_ROOT/scripts/eval_4node_pd.py"

CMD="${1:-help}"
shift || true

TAG="${TAG:-run}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results_4node_pd}"
ROUTER_URL="${ROUTER_URL:-http://127.0.0.1:6688}"
P0_URL="${P0_URL:-}"
D0_URL="${D0_URL:-}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V3.2-W8A8}"
NET_IFNAME="${NET_IFNAME:-}"
SGLANG_DIR="${SGLANG_DIR:-/sgl-workspace/sglang}"
SMOKE_CONCURRENCY="${SMOKE_CONCURRENCY:-4}"
ACC_LENGTHS="${ACC_LENGTHS:-49152,131072}"
BENCH_OUT_LEN="${BENCH_OUT_LEN:-512}"
QUICK="${QUICK:-0}"
DATASET_DIR="${DATASET_DIR:-}"

# Parse optional flags: --tag <name>, --out-dir <dir>
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)
      TAG="$2"; shift 2 ;;
    --out-dir)
      OUT_DIR="$2"; shift 2 ;;
    *)
      if [[ "$CMD" == "compare" ]]; then
        OUT_DIR="$1"; shift
      else
        echo "Unknown argument: $1" >&2; exit 1
      fi
      ;;
  esac
done

# Default benchmark matrix: "<label>:<input_len>:<num_prompts>:<concurrency>"
if [[ -z "${BENCH_CASES:-}" ]]; then
  if [[ "$QUICK" == "1" ]]; then
    BENCH_CASES="48k_c4:49152:8:4 128k_c4:131072:4:4"
  else
    BENCH_CASES="48k_c8:49152:16:8 64k_c8:65536:16:8 128k_c4:131072:8:4 128k_c8:131072:16:8"
  fi
fi

parse_host_port() {
  local url="${1#http://}"
  url="${url#https://}"
  url="${url%%/*}"
  echo "${url%:*}" "${url##*:}"
}

run_preflight() {
  echo "============================================================"
  echo "[PREFLIGHT] Node-level verification after scripts/install.sh"
  echo "============================================================"
  echo "[1/5] Checking SGLang source & patch state ($SGLANG_DIR)..."
  if [[ ! -d "$SGLANG_DIR/python/sglang" ]]; then
    echo "ERROR: $SGLANG_DIR/python/sglang not found!" >&2
    exit 1
  fi
  if git -C "$SGLANG_DIR" apply --reverse --check "$REPO_ROOT/patches/sglang_v1.0.0_ascend_longctx.patch" 2>/dev/null; then
    echo "  [PASS] Patch is cleanly applied on $SGLANG_DIR (HEAD=$(git -C "$SGLANG_DIR" rev-parse --short HEAD))."
  else
    echo "  [FAIL] Patch does not appear cleanly applied! Run 'bash scripts/install.sh' first." >&2
    exit 1
  fi

  echo "[2/5] Checking Ascend NPU devices, sgl-router, and model path..."
  local davinci_cnt
  davinci_cnt=$(ls -1 /dev/davinci[0-9]* 2>/dev/null | wc -l || true)
  echo "  davinci devices visible: $davinci_cnt (expected 16 on A3 node)"
  if command -v sgl-router >/dev/null 2>&1; then
    echo "  [PASS] sgl-router found: $(command -v sgl-router)"
  else
    echo "  [WARN] sgl-router not found in PATH (needed on router node)."
  fi
  if [[ -d "$MODEL_PATH" ]]; then
    echo "  [PASS] MODEL_PATH exists: $MODEL_PATH"
  else
    echo "  [WARN] MODEL_PATH not found locally: $MODEL_PATH (set MODEL_PATH=... before launching)."
  fi
  if [[ -n "$NET_IFNAME" ]]; then
    if ip link show "$NET_IFNAME" >/dev/null 2>&1; then
      echo "  [PASS] NET_IFNAME=$NET_IFNAME is UP: $(ip -4 -br addr show "$NET_IFNAME")"
    else
      echo "  [FAIL] NET_IFNAME=$NET_IFNAME does not exist on this host!" >&2
      exit 1
    fi
  fi

  echo "[3/5] Checking launch script shell syntax..."
  bash -n \
    "$REPO_ROOT/scripts/install.sh" \
    "$REPO_ROOT/scripts/launch_4node_2p2d_official_opt.sh" \
    "$REPO_ROOT/scripts/launch_4node_2p2d_dcp_opt.sh"
  echo "  [PASS] All 4-node launch scripts syntax-checked."

  echo "[4/5] Running cross-model isolation & NPU Triton/BitPack unit tests..."
  python3 "$REPO_ROOT/tests/test_isolation_and_ops.py"

  echo "[5/5] Running 4-node PD / DPA+DCP / arbitrary-bs Verify compatibility tests..."
  python3 "$REPO_ROOT/tests/test_4node_pd_compat.py"

  echo "============================================================"
  echo "[PREFLIGHT] ALL NODE-LEVEL CHECKS PASSED!"
  echo "============================================================"
}

run_health() {
  python3 "$EVAL_PY" health \
    --router-url "$ROUTER_URL" \
    --p0-url "$P0_URL" \
    --d0-url "$D0_URL"
}

run_smoke() {
  python3 "$EVAL_PY" smoke \
    --router-url "$ROUTER_URL" \
    --concurrency "$SMOKE_CONCURRENCY"
}

run_accuracy() {
  mkdir -p "$OUT_DIR"
  python3 "$EVAL_PY" accuracy \
    --router-url "$ROUTER_URL" \
    --model-path "$MODEL_PATH" \
    --lengths "$ACC_LENGTHS" \
    --out-json "$OUT_DIR/accuracy__${TAG}.json"
}

run_bench() {
  mkdir -p "$OUT_DIR"
  read -r R_HOST R_PORT <<< "$(parse_host_port "$ROUTER_URL")"
  echo "============================================================"
  echo "[BENCH] Tag=$TAG Router=${R_HOST}:${R_PORT} OutLen=${BENCH_OUT_LEN} OutDir=${OUT_DIR}"
  echo "        Cases: $BENCH_CASES"
  echo "============================================================"
  for spec in $BENCH_CASES; do
    IFS=':' read -r label inlen nprompts conc <<< "$spec"
    local out_file="$OUT_DIR/${TAG}__${label}.jsonl"
    echo "[$(date '+%H:%M:%S')] >>> Case=${label} (in=${inlen} out=${BENCH_OUT_LEN} n=${nprompts} c=${conc})"

    # If DATASET_DIR provides real_<prefix>.jsonl (e.g., real_48k.jsonl), use custom dataset; else random
    local prefix="${label%%_*}"
    local custom_ds="${DATASET_DIR}/real_${prefix}.jsonl"
    if [[ -n "$DATASET_DIR" && -f "$custom_ds" ]]; then
      python3 -m sglang.benchmark.serving \
        --backend sglang --host "$R_HOST" --port "$R_PORT" \
        --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
        --dataset-name custom --dataset-path "$custom_ds" \
        --sharegpt-output-len "$BENCH_OUT_LEN" \
        --num-prompts "$nprompts" --max-concurrency "$conc" \
        --seed 1 --warmup-requests 1 --output-details \
        --extra-request-body '{"temperature": 0, "ignore_eos": true}' \
        --output-file "$out_file"
    else
      python3 -m sglang.benchmark.serving \
        --backend sglang --host "$R_HOST" --port "$R_PORT" \
        --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
        --dataset-name random \
        --random-input-len "$inlen" \
        --random-output-len "$BENCH_OUT_LEN" \
        --random-range-ratio 1 \
        --num-prompts "$nprompts" --max-concurrency "$conc" \
        --seed 1 --warmup-requests 1 --output-details \
        --extra-request-body '{"temperature": 0, "ignore_eos": true}' \
        --output-file "$out_file"
    fi
  done
  echo "============================================================"
  echo "[BENCH] Current comparison table ($OUT_DIR):"
  python3 "$EVAL_PY" compare --out-dir "$OUT_DIR" | tee "$OUT_DIR/summary.txt"
}

run_compare() {
  python3 "$EVAL_PY" compare --out-dir "$OUT_DIR"
}

case "$CMD" in
  preflight) run_preflight ;;
  health)    run_health ;;
  smoke)     run_smoke ;;
  accuracy)  run_accuracy ;;
  bench)     run_bench ;;
  all)
    run_health
    run_smoke
    run_accuracy
    run_bench
    ;;
  compare)   run_compare ;;
  -h|--help|help)
    sed -n '2,31p' "$0"
    ;;
  *)
    echo "Unknown command: $CMD (expected preflight|health|smoke|accuracy|bench|all|compare)" >&2
    exit 1
    ;;
esac
