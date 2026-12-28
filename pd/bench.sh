#!/bin/bash
set -euo pipefail
export PYTHONPATH="${SGLANG_ROOT:-/sgl-workspace/sglang}/python"
probe(){
 local n=$1 c=$2 count=$3 seed=$4
 local tag="c${c}_n${n}_o${5}_x${6}"
 echo "start $tag $(date -u +%s)"
 python3 -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 --port 26688 \
    --dataset-name random --dataset-path "${DATASET_PATH:?ShareGPT JSON}" \
    --model "${MODEL_PATH:?model directory}" --tokenize-prompt --seed "$seed" \
    --random-input-len "$n" --random-output-len "$5" --random-range-ratio 1 \
    --warmup-requests 1 --num-prompts "$count" --max-concurrency "$c" \
    --output-details --output-file "$tag.jsonl" > "$tag.log" 2>&1
 grep -Eq "^Successful requests: +$count *$" "$tag.log"
 grep -Eq "^Total input tokens: +$((count*n)) *$" "$tag.log"
 grep -Eq "^Total generated tokens: +$((count*$5)) *$" "$tag.log"
 echo "finish $tag $(date -u +%s)"
}
probe 65536 8 8 7 512 7
probe 65536 16 32 7 1024 7
probe 49152 16 32 7 1024 7
probe 65536 8 8 7 1024 7
probe 131072 8 16 7 1024 7
probe 49152 8 8 7 512 7
probe 49152 8 8 7 1024 7
probe 131072 8 8 7 512 7
probe 131072 8 8 7 1024 8
probe 65536 8 8 11 512 11
probe 65536 16 32 11 1024 11
probe 49152 16 32 11 1024 11
probe 65536 8 8 11 1024 11
probe 65536 8 8 19 512 19
probe 65536 16 32 19 1024 19
probe 49152 16 32 19 1024 19
probe 65536 8 8 19 1024 19
