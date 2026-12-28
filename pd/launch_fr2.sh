#!/usr/bin/env bash
set -euo pipefail
PD_LAUNCH=$(realpath "$0")
work=$(dirname "$(realpath "$0")")
cd "${SGLANG_ROOT:-/sgl-workspace/sglang}"
test "$(git rev-parse HEAD)" = 168f85b3a1d85935da845cef2dd7fdd777329db1
git diff --quiet HEAD -- python/sglang
export PYTHONPATH="$work/copy/python:$PWD/python:${PYTHONPATH:-}"
export PD_CP_PEERS=1
export PD_P_DP="${PD_P_DP:-1}"
dp_flags=()
if [[ "$PD_P_DP" != 1 ]]; then
  [[ "${PD_PROFILE:-fr2}" = direct && "$PD_P_DP" =~ ^(2|4)$ ]] || exit 2
  dp_flags=(--attn-dp-size "$PD_P_DP")
fi
: "${P_IPS:?two prefill IPs, space separated}" "${D_IPS:?two decode IPs, space separated}"
: "${MODEL_PATH:?absolute model path}" "${NET_IFNAME:?interface for distributed jobs}"
export P_IPS D_IPS MODEL_PATH NET_IFNAME
export P_PORT=28000 D_PORT=28001 ROUTER_PORT=26688 BOOTSTRAP_PORT=28998 DIST_PORT=25000 MF_STORE_PORT=24671
python3 -c 'import json,os; c=json.load(open(os.environ["MODEL_PATH"]+"/config.json")); assert c["num_hidden_layers"]==61 and c["max_position_embeddings"]>=131584'

ROLE="${1:?Usage: $0 <prefill|decode|router> [node_rank]}"
NODE_RANK="${2:-0}"

read -r -a P_IP <<< "$P_IPS"
read -r -a D_IP <<< "$D_IPS"
DECODE_MAX_BS=4
MAX_RUNNING_REQS=32
if [[ "$ROLE" == "router" ]]; then
  exec sgl-router \
    --model-id "$MODEL_PATH" \
    --no-tokenizer \
    --worker-urls "http://${P_IP[0]}:${P_PORT}" "http://${D_IP[0]}:${D_PORT}" \
    --host 127.0.0.1 \
    --port "$ROUTER_PORT" \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
fi

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING || true

set +u
[[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]] && source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
[[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]] && source /usr/local/Ascend/nnal/atb/set_env.sh || true
set -u

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="$NET_IFNAME"
export HCCL_SOCKET_IFNAME="$NET_IFNAME"
export ASCEND_MF_STORE_URL="tcp://${P_IP[0]}:${MF_STORE_PORT}"

if [[ "$ROLE" == "prefill" ]]; then
  chunk=49152
  static=0.84
  extra=()
  if [[ "$PD_P_DP" != 1 ]]; then
    # Keep the output projection sharded. Bound the actual KV pool
    # while allowing for uneven pre-allocation across the two hosts.
    static=0.94
    extra+=(--max-total-tokens 132608)
  fi
  reuse=1
  if [[ "${PD_PROFILE:-fr2}" == stage || "${PD_PROFILE:-fr2}" == direct ]]; then
    export PD_P_PIPELINE=1 PD_P_MIDDLE_K="${PD_P_MIDDLE_K:-2048}"
    if [[ "$PD_PROFILE" == direct ]]; then
      export PD_P_DIRECT=1
      reuse="${PD_P_REUSE:-0}"
    else
      reuse="${PD_P_REUSE:-1}"
    fi
    [[ "$reuse" == 0 || "$reuse" == 1 ]] || exit 2
    chunk="${PD_P_CHUNK:-49152}"
    case "$chunk" in
      65536) if [[ "$PD_P_DP" = 1 ]]; then extra=(--max-total-tokens 132608); fi ;;
      49152) ;;
      *) echo 'Expected PD_P_CHUNK of 49152 or 65536' >&2; exit 2 ;;
    esac
    if [[ "${PD_P_SPREAD:-0}" = 1 ]]; then
      python3 "$work/expert_map.py" "$MODEL_PATH/config.json" "$work/placement.json"
      extra+=(--init-expert-location "$work/placement.json" --ep-dispatch-algorithm static)
    fi
  fi
  export PD_CP_PAIR_BLOCKS=1 PD_P_REUSE="$reuse"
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
    --mem-fraction-static "$static" "${extra[@]}" \
    --context-length 163840 \
    --disable-radix-cache \
    --chunked-prefill-size "$chunk" \
    --max-prefill-tokens 68000 \
    --max-running-requests "$PD_P_DP" \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --quantization modelslim \
    --disaggregation-transfer-backend ascend \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --moe-dense-tp-size 1 \
    --enable-prefill-cp \
    --cp-strategy interleave \
    --attn-cp-size "$((32 / PD_P_DP))" "${dp_flags[@]}" \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 1 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu

elif [[ "$ROLE" == "decode" ]]; then
  steps=7
  export DEEPEP_HCCL_BUFFSIZE=400
  if [[ "${PD_D_WIDE:-0}" = 1 ]]; then
    [[ "${PD_PROFILE:-fr2}" = direct ]] || exit 2
    steps=15
    export DEEPEP_HCCL_BUFFSIZE=512
  fi
  export PD_SUFFIX_PROPOSALS=1 PD_SHORT_DRAFT=1 PD_SYNC_TIERS=1
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((DECODE_MAX_BS * (steps + 1)))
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
    --moe-a2a-backend ascend_fuseep --fuseep-mode 1 \
    --disable-shared-experts-fusion \
    --deepep-mode low_latency \
    --quantization modelslim \
    --speculative-algorithm NEXTN \
    --speculative-num-steps "$steps" \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens "$((steps+1))" \
    --disaggregation-transfer-backend ascend \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu
else
  echo "ERROR: Unknown ROLE=$ROLE (expected prefill|decode|router)" >&2
  exit 1
fi
