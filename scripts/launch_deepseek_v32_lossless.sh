#!/usr/bin/env bash
# Preset 1: DeepSeek-V3.2 (61L W8A8) 100% Mathematical Lossless Mode (Opt 1 ~ Opt 5)
# Usage:
#   MODEL_PATH=/models/DeepSeek-V3.2-W8A8 CTX=48k bash scripts/launch_deepseek_v32_lossless.sh
#   MODEL_PATH=/models/DeepSeek-V3.2-W8A8 CTX=64k bash scripts/launch_deepseek_v32_lossless.sh
#   MODEL_PATH=/models/DeepSeek-V3.2-W8A8 CTX=128k bash scripts/launch_deepseek_v32_lossless.sh
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V3.2-W8A8}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
CTX="${CTX:-48k}"
MEM_FRACTION="${MEM_FRACTION:-0.902}"

case "$CTX" in
  48k)  WAVE_SIZE="${WAVE_SIZE:-3}" ;;
  64k)  WAVE_SIZE="${WAVE_SIZE:-2}" ;;
  128k) WAVE_SIZE="${WAVE_SIZE:-0}" ;;
  *)    WAVE_SIZE="${WAVE_SIZE:-2}" ;;
esac

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-200}"
export DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-512}"
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64
export TASK_QUEUE_ENABLE=0
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

# === Opt 1 ~ Opt 5 (100% Mathematical Lossless) ===
export SGLANG_NPU_FAST_DCP_REMAP=1
export SGLANG_NPU_BITPACK_LSE=1
export SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=1
export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
export SGLANG_WAVE_PREFILL_SIZE="$WAVE_SIZE"

# Keep approximate optimizations explicitly disabled
export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
export SGLANG_NPU_PYRAMID_PREFILL_TOPK=0

echo "[Ascend-LongCtx] Launching DeepSeek-V3.2 Lossless Mode (CTX=$CTX, WAVE=$WAVE_SIZE, PORT=$PORT)"

exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  --trust-remote-code \
  --attention-backend ascend --device npu \
  --tp-size 16 --ep-size 16 --dcp-size 2 \
  --quantization modelslim \
  --moe-a2a-backend deepep --deepep-mode auto \
  --moe-dense-tp-size 1 \
  --context-length 163840 \
  --disable-radix-cache \
  --chunked-prefill-size 8192 \
  --cuda-graph-bs-decode 4 16 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --mem-fraction-static "$MEM_FRACTION"
