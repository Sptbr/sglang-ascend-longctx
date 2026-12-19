#!/usr/bin/env bash
# Preset 3: Universal Zero-Code-Change Wave Prefill Launcher for ANY Model
# Works out of the box on Qwen3, Qwen4, Llama-3, GLM-4, DeepSeek-V2-Lite, etc.
# All DeepSeek-V3.2/DSA-specific flags remain OFF (0).
#
# Usage:
#   MODEL_PATH=/data/Qwen3-30B-A3B TP_SIZE=2 WAVE_SIZE=4 bash scripts/launch_generic_wave.sh
#   MODEL_PATH=/data/Qwen3-8B      TP_SIZE=1 WAVE_SIZE=4 bash scripts/launch_generic_wave.sh
#   MODEL_PATH=/data/DeepSeek-V2-Lite-Chat TP_SIZE=2 WAVE_SIZE=3 CTX_LEN=131072 bash scripts/launch_generic_wave.sh
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
TP_SIZE="${TP_SIZE:-2}"
WAVE_SIZE="${WAVE_SIZE:-4}"
CTX_LEN="${CTX_LEN:-65536}"
CHUNK_SIZE="${CHUNK_SIZE:-8192}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_WAVE_PREFILL_SIZE="$WAVE_SIZE"

echo "[Ascend-LongCtx] Launching Generic Wave Prefill (MODEL=$MODEL_PATH, TP=$TP_SIZE, WAVE=$WAVE_SIZE, CTX=$CTX_LEN)"

exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  --trust-remote-code \
  --attention-backend ascend --device npu \
  --tp-size "$TP_SIZE" \
  --context-length "$CTX_LEN" \
  --disable-radix-cache \
  --chunked-prefill-size "$CHUNK_SIZE" \
  --cuda-graph-bs-decode 1 2 4 8 \
  --mem-fraction-static "$MEM_FRACTION" \
  "$@"
