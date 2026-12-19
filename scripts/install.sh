#!/usr/bin/env bash
# One-command installer for SGLang-Ascend-LongCtx on official SGLang v1.0.0 (168f85b3a1).
#
# Usage:
#   1) Inside official Ascend container (patches /sgl-workspace/sglang in place):
#        bash scripts/install.sh
#   2) Patch an existing SGLang v1.0.0 directory:
#        bash scripts/install.sh /path/to/sglang
#   3) Fresh clone official SGLang v1.0.0 + apply patch:
#        bash scripts/install.sh --clone ./sglang
#   4) Cleanly revert patch back to unmodified SGLang v1.0.0:
#        bash scripts/install.sh --revert /sgl-workspace/sglang
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_FILE="$REPO_ROOT/patches/sglang_v1.0.0_ascend_longctx.patch"
BASE_COMMIT="168f85b3a1d85935da845cef2dd7fdd777329db1"

MODE="apply"
TARGET_DIR="/sgl-workspace/sglang"

case "${1:-}" in
  --clone)
    MODE="clone"
    TARGET_DIR="${2:-./sglang}"
    ;;
  --revert)
    MODE="revert"
    TARGET_DIR="${2:-/sgl-workspace/sglang}"
    ;;
  -h|--help)
    sed -n '2,12p' "$0"
    exit 0
    ;;
  "")
    MODE="apply"
    TARGET_DIR="/sgl-workspace/sglang"
    ;;
  *)
    MODE="apply"
    TARGET_DIR="$1"
    ;;
esac

if [ "$MODE" = "clone" ]; then
  if [ -e "$TARGET_DIR" ]; then
    echo "ERROR: Target directory '$TARGET_DIR' already exists. Remove it or pass another path."
    exit 1
  fi
  echo "[install] Shallow-cloning official sgl-project/sglang @ $BASE_COMMIT -> $TARGET_DIR"
  mkdir -p "$TARGET_DIR"
  git -C "$TARGET_DIR" init -b main
  git -C "$TARGET_DIR" remote add origin https://github.com/sgl-project/sglang.git
  git -C "$TARGET_DIR" fetch --depth 1 origin "$BASE_COMMIT"
  git -C "$TARGET_DIR" checkout -B main FETCH_HEAD
fi

if [ ! -d "$TARGET_DIR/python/sglang" ]; then
  echo "ERROR: '$TARGET_DIR/python/sglang' not found. Pass your SGLang v1.0.0 root or use '--clone ./sglang'."
  exit 1
fi

if [ "$MODE" = "revert" ]; then
  echo "[install] Reverting patch in $TARGET_DIR ..."
  git -C "$TARGET_DIR" apply -R --check "$PATCH_FILE"
  git -C "$TARGET_DIR" apply -R "$PATCH_FILE"
  echo "[install] Reverted cleanly back to unmodified SGLang v1.0.0!"
  exit 0
fi

echo "[install] Checking patch compatibility against $TARGET_DIR ..."
if git -C "$TARGET_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
  echo "[install] Patch is ALREADY applied cleanly in $TARGET_DIR!"
  exit 0
fi

git -C "$TARGET_DIR" apply --check "$PATCH_FILE"
git -C "$TARGET_DIR" apply "$PATCH_FILE"
echo "[install] Patch applied cleanly with zero conflicts!"

echo "[install] Running syntax check on all 8 modified files ..."
python3 -m py_compile \
  "$TARGET_DIR/python/sglang/srt/distributed/parallel_state.py" \
  "$TARGET_DIR/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py" \
  "$TARGET_DIR/python/sglang/srt/hardware_backend/npu/attention/dcp.py" \
  "$TARGET_DIR/python/sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py" \
  "$TARGET_DIR/python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py" \
  "$TARGET_DIR/python/sglang/srt/layers/dcp/comm.py" \
  "$TARGET_DIR/python/sglang/srt/layers/dcp/layout.py" \
  "$TARGET_DIR/python/sglang/srt/managers/scheduler.py"
echo "[install] Done! All 7 optimizations default to OFF (0). See README.md for usage."
