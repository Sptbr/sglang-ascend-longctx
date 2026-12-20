#!/usr/bin/env bash
# ==============================================================================
# DeepSeek-V3.2 W8A8 4-Node (64 Dies) PD + DCP Launcher (Plan B: Long-Context High Concurrency)
# Supports flexible 2P2D or 1P3D with Decode DCP=2/4 and Prefill DCP=1 (relayout) or DCP=N (direct).
#
# Default Topology (2P2D, P DCP=1 -> D DCP=2):
#   - Prefill (2 nodes = 32 dies): TP=32, EP=32, Attn-DP=2 (attn_tp=16), DCP=1 (uses native dsa_token_shard)
#   - Decode  (2 nodes = 32 dies): TP=32, EP=32, Attn-DP=4 (attn_tp=8),  DCP=2 (attn_tp % dcp == 0!)
#
# Alternative (1P3D, P DCP=1 -> D DCP=2/4):
#   P_NNODES=1 P_TP=16 P_EP=16 P_ATTN_DP=1 P_DCP_SIZE=1
#   D_NNODES=3 D_TP=48 D_EP=48 D_ATTN_DP=6 D_DCP_SIZE=2  # attn_tp=8, 8%2==0
#
# Alternative (Equal DCP=2 on P and D, activates repaired Opt 3 + Opt 7):
#   P_DCP_SIZE=2 D_DCP_SIZE=2
#
# Usage:
#   export P_IPS="10.0.0.1 10.0.0.2" D_IPS="10.0.0.3 10.0.0.4" NET_IFNAME="eth0"
#   export OPT_PROFILE="full"   # baseline | lossless | decode_opt6 | full
#   bash launch_4node_2p2d_dcp_opt.sh prefill 0
#   bash launch_4node_2p2d_dcp_opt.sh decode  0
#   bash launch_4node_2p2d_dcp_opt.sh router
# ==============================================================================
set -euo pipefail

ROLE="${1:?Usage: $0 <prefill|decode|router> [node_rank]}"
NODE_RANK="${2:-0}"

read -r -a P_IP <<< "${P_IPS:-127.0.0.1 127.0.0.2}"
read -r -a D_IP <<< "${D_IPS:-127.0.0.3 127.0.0.4}"

MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V3.2-W8A8}"
NET_IFNAME="${NET_IFNAME:-eth0}"
OPT_PROFILE="${OPT_PROFILE:-decode_opt6}"
P_PORT="${P_PORT:-8000}"
D_PORT="${D_PORT:-8001}"
ROUTER_PORT="${ROUTER_PORT:-6688}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
DIST_PORT="${DIST_PORT:-5000}"
MF_STORE_PORT="${MF_STORE_PORT:-24670}"

P_NNODES="${P_NNODES:-2}"
P_TP="${P_TP:-$((P_NNODES * 16))}"
P_EP="${P_EP:-$P_TP}"
P_ATTN_DP="${P_ATTN_DP:-$P_NNODES}"
P_DCP_SIZE="${P_DCP_SIZE:-1}"

D_NNODES="${D_NNODES:-2}"
D_TP="${D_TP:-$((D_NNODES * 16))}"
D_EP="${D_EP:-$D_TP}"
D_ATTN_DP="${D_ATTN_DP:-4}"
D_DCP_SIZE="${D_DCP_SIZE:-2}"

BITPACK_MIN_BS="${SGLANG_NPU_BITPACK_LSE_MIN_BS:-64}"
PYRAMID_DECODE_TOPK="${SGLANG_NPU_PYRAMID_DECODE_TOPK:-0}"

# ---- Fail-fast topology validation (Ascend PD + DCP rules) ----
P_ATTN_TP=$((P_TP / P_ATTN_DP))
D_ATTN_TP=$((D_TP / D_ATTN_DP))
if (( P_TP % P_ATTN_DP != 0 || D_TP % D_ATTN_DP != 0 )); then
  echo "ERROR: TP must be divisible by ATTN_DP (P: $P_TP/$P_ATTN_DP, D: $D_TP/$D_ATTN_DP)" >&2
  exit 1
fi
if (( P_DCP_SIZE > 1 && P_ATTN_TP % P_DCP_SIZE != 0 )); then
  echo "ERROR: P attn_tp_size ($P_ATTN_TP) must be divisible by P_DCP_SIZE ($P_DCP_SIZE)!" >&2
  exit 1
fi
if (( D_DCP_SIZE > 1 && D_ATTN_TP % D_DCP_SIZE != 0 )); then
  echo "ERROR: D attn_tp_size ($D_ATTN_TP) must be divisible by D_DCP_SIZE ($D_DCP_SIZE)!" >&2
  exit 1
fi
if (( P_DCP_SIZE != 1 && P_DCP_SIZE != D_DCP_SIZE )); then
  echo "ERROR: Ascend PD DCP only supports P(DCP=1)->D(DCP=N) or P(DCP=N)->D(DCP=N); got P=$P_DCP_SIZE -> D=$D_DCP_SIZE" >&2
  exit 1
fi

if [[ "$ROLE" == "router" ]]; then
  exec sgl-router \
    --model-id "$MODEL_PATH" \
    --no-tokenizer \
    --worker-urls "http://${P_IP[0]}:${P_PORT}" "http://${D_IP[0]}:${D_PORT}" \
    --host 0.0.0.0 \
    --port "$ROUTER_PORT" \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
fi

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING || true
[[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
[[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]] && source /usr/local/Ascend/nnal/atb/set_env.sh

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="$NET_IFNAME"
export HCCL_SOCKET_IFNAME="$NET_IFNAME"
export ASCEND_MF_STORE_URL="tcp://${P_IP[0]}:${MF_STORE_PORT}"

# Wave Prefill is ALWAYS OFF in PD disaggregation
export SGLANG_WAVE_PREFILL_SIZE=0
export SGLANG_NPU_BITPACK_LSE_MIN_BS="$BITPACK_MIN_BS"

case "$OPT_PROFILE" in
  baseline)
    export SGLANG_NPU_FAST_DCP_REMAP=0
    export SGLANG_NPU_BITPACK_LSE=0
    export SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=0
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=0
    export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PYRAMID_PREFILL_TOPK=0
    export SGLANG_NPU_PYRAMID_DECODE_TOPK=0
    ;;
  lossless)
    export SGLANG_NPU_FAST_DCP_REMAP=1
    export SGLANG_NPU_BITPACK_LSE=1
    export SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=1
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
    export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PYRAMID_PREFILL_TOPK=0
    export SGLANG_NPU_PYRAMID_DECODE_TOPK=0
    ;;
  decode_opt6)
    export SGLANG_NPU_FAST_DCP_REMAP=1
    export SGLANG_NPU_BITPACK_LSE=1
    export SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=1
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
    if [[ "$ROLE" == "decode" ]]; then
      export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=2
      export SGLANG_NPU_DECODE_SKIP_GUARD=4
    else
      export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
    fi
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PYRAMID_PREFILL_TOPK=auto
    export SGLANG_NPU_PYRAMID_DECODE_TOPK="$PYRAMID_DECODE_TOPK"
    ;;
  full)
    # Full stack: Opt 1/2/3/4/6A+6B/7(auto). Both P and D align DECODE_SKIP stride/guard!
    export SGLANG_NPU_FAST_DCP_REMAP=1
    export SGLANG_NPU_BITPACK_LSE=1
    export SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=1
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
    export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=2
    export SGLANG_NPU_DECODE_SKIP_GUARD=4
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=2
    export SGLANG_NPU_PREFILL_SKIP_GUARD=8
    export SGLANG_NPU_PYRAMID_PREFILL_TOPK=auto
    export SGLANG_NPU_PYRAMID_DECODE_TOPK="$PYRAMID_DECODE_TOPK"
    ;;
  *)
    echo "ERROR: Unknown OPT_PROFILE=$OPT_PROFILE" >&2
    exit 1
    ;;
esac

if [[ "$ROLE" == "prefill" ]]; then
  export DEEPEP_HCCL_BUFFSIZE=1200
  export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
  export SGLANG_NPU_USE_MULTI_STREAM=1
  export TASK_QUEUE_ENABLE=2

  EXTRA_P_ARGS=()
  if (( P_DCP_SIZE > 1 )); then
    EXTRA_P_ARGS+=(--dcp-size "$P_DCP_SIZE")
  fi
  if (( P_ATTN_DP > 1 )); then
    EXTRA_P_ARGS+=(--attn-dp-size "$P_ATTN_DP" --enable-dp-lm-head)
  fi

  exec python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --disaggregation-mode prefill \
    --host "${P_IP[$NODE_RANK]}" \
    --port "$P_PORT" \
    --dist-init-addr "${P_IP[0]}:${DIST_PORT}" \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --node-rank "$NODE_RANK" \
    --nnodes "$P_NNODES" \
    --tp "$P_TP" \
    --ep "$P_EP" \
    --watchdog-timeout 9000 \
    --mem-fraction-static 0.85 \
    --context-length 163840 \
    --disable-radix-cache \
    --chunked-prefill-size 8192 \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --quantization modelslim \
    --disaggregation-transfer-backend ascend \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --moe-dense-tp-size 1 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 1 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    "${EXTRA_P_ARGS[@]}"

elif [[ "$ROLE" == "decode" ]]; then
  export DEEPEP_HCCL_BUFFSIZE=400
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
  export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1
  export SGLANG_NPU_USE_MULTI_STREAM=1
  export TASK_QUEUE_ENABLE=0

  exec python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --disaggregation-mode decode \
    --host "${D_IP[$NODE_RANK]}" \
    --port "$D_PORT" \
    --dist-init-addr "${D_IP[0]}:${DIST_PORT}" \
    --node-rank "$NODE_RANK" \
    --nnodes "$D_NNODES" \
    --tp "$D_TP" \
    --attn-dp-size "$D_ATTN_DP" \
    --ep "$D_EP" \
    --dcp-size "$D_DCP_SIZE" \
    --moe-dense-tp-size 1 \
    --enable-dp-lm-head \
    --watchdog-timeout 9000 \
    --mem-fraction-static 0.85 \
    --context-length 163840 \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --max-running-requests 64 \
    --cuda-graph-bs-decode 2 4 8 16 \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
    --quantization modelslim \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --disaggregation-transfer-backend ascend \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu
else
  echo "ERROR: Unknown ROLE=$ROLE (expected prefill|decode|router)" >&2
  exit 1
fi
