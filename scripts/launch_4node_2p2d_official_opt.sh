#!/usr/bin/env bash
# ==============================================================================
# DeepSeek-V3.2 W8A8 4-Node (64 Dies) 2P2D PD Disaggregation Launcher (Plan A)
# Aligned with SGLang v1.0.0 Ascend A3 official best practice + 4-node adaptations.
#
# Topology:
#   - Prefill (2 nodes = 32 dies): TP=32, Prefill-CP=32 (interleave), DCP=1, NEXTN=1
#   - Decode  (2 nodes = 32 dies): TP=32, EP=32, Attn-DP=8 (attn_tp=4), DCP=1, NEXTN=3
#   - Router  (1 process on master/client): sgl-router
#
# Usage (run on each node inside quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3 after applying clean_release_4node_pd.patch):
#   export P_IPS="10.0.0.1 10.0.0.2"
#   export D_IPS="10.0.0.3 10.0.0.4"
#   export NET_IFNAME="eth0"          # HCCL/Gloo network interface
#   export MODEL_PATH="/models/DeepSeek-V3.2-W8A8"
#   export OPT_PROFILE="decode_opt6"  # baseline | lossless | decode_opt6 | full_pd_opt6
#   bash launch_4node_2p2d_official_opt.sh prefill 0   # on P node 0
#   bash launch_4node_2p2d_official_opt.sh prefill 1   # on P node 1
#   bash launch_4node_2p2d_official_opt.sh decode  0   # on D node 0
#   bash launch_4node_2p2d_official_opt.sh decode  1   # on D node 1
#   bash launch_4node_2p2d_official_opt.sh router      # on router host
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
DECODE_MAX_BS="${DECODE_MAX_BS:-4}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-32}"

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

# PD disaggregation ALWAYS keeps Wave Prefill OFF (also enforced in scheduler.py)
export SGLANG_WAVE_PREFILL_SIZE=0
# Plan A uses DCP=1 on both P and D, so DCP-only opts stay OFF
export SGLANG_NPU_FAST_DCP_REMAP=0
export SGLANG_NPU_BITPACK_LSE=0
export SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=0
export SGLANG_NPU_PYRAMID_PREFILL_TOPK=0
export SGLANG_NPU_PYRAMID_DECODE_TOPK=0

case "$OPT_PROFILE" in
  baseline)
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=0
    export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
    ;;
  lossless)
    # 100% lossless on Plan A: Opt 4 sharding on Decode (attn_tp=4 -> active from c>=1!)
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
    export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
    ;;
  decode_opt6)
    # Recommended safe high-perf profile: Opt 4 + Opt 6A on Decode only.
    # Prefill writes all 61 layers of index_k_buffer -> zero cross-node uninitialized risk.
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
    if [[ "$ROLE" == "decode" ]]; then
      export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=2
      export SGLANG_NPU_DECODE_SKIP_GUARD=4
    else
      export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=0
    fi
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=0
    ;;
  full_pd_opt6)
    # Full Opt 4 + Opt 6A + Opt 6B: BOTH P and D MUST keep identical DECODE_SKIP stride/guard!
    export SGLANG_NPU_VERIFY_INDEXER_SHARD=1
    export SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=2
    export SGLANG_NPU_DECODE_SKIP_GUARD=4
    export SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE=2
    export SGLANG_NPU_PREFILL_SKIP_GUARD=8
    ;;
  *)
    echo "ERROR: Unknown OPT_PROFILE=$OPT_PROFILE (expected baseline|lossless|decode_opt6|full_pd_opt6)" >&2
    exit 1
    ;;
esac

if [[ "$ROLE" == "prefill" ]]; then
  export DEEPEP_HCCL_BUFFSIZE=1200
  export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
  export TASK_QUEUE_ENABLE=2
  export SGLANG_NPU_USE_MULTI_STREAM=1

  exec python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --disaggregation-mode prefill \
    --host "${P_IP[$NODE_RANK]}" \
    --port "$P_PORT" \
    --dist-init-addr "${P_IP[0]}:${DIST_PORT}" \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --node-rank "$NODE_RANK" \
    --nnodes 2 \
    --tp 32 \
    --watchdog-timeout 9000 \
    --mem-fraction-static 0.73 \
    --context-length 163840 \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --max-prefill-tokens 68000 \
    --max-running-requests 1 \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --quantization modelslim \
    --disaggregation-transfer-backend ascend \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --moe-dense-tp-size 1 \
    --enable-prefill-cp \
    --cp-strategy interleave \
    --attn-cp-size 32 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 1 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu

elif [[ "$ROLE" == "decode" ]]; then
  export DEEPEP_HCCL_BUFFSIZE=400
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=8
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
    --nnodes 2 \
    --tp 32 \
    --attn-dp-size 8 \
    --ep 32 \
    --moe-dense-tp-size 1 \
    --enable-dp-lm-head \
    --watchdog-timeout 9000 \
    --mem-fraction-static 0.79 \
    --context-length 163840 \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --max-prefill-tokens 68000 \
    --max-running-requests "$MAX_RUNNING_REQS" \
    --cuda-graph-max-bs-decode "$DECODE_MAX_BS" \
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
