#!/bin/bash
set -euo pipefail
source /work/deploy/common.sh head
attempt=${1:?unique attempt name}
[[ "$attempt" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
out="/work/results/server-$attempt"
log="/work/logs/server-$attempt.log"
test ! -e "$out" && test ! -e "$log" || { echo 'Attempt already exists' >&2; exit 2; }
mkdir -p "$out" /work/logs /workspace
cp /work/deploy/deploy.conf "$out/deploy.conf"
cd /workspace
cmd=(vllm serve /model --host 0.0.0.0 --port "$API_PORT" --served-model-name step5-a3-int8
  --dtype bfloat16 --load-format safetensors --safetensors-load-strategy lazy
  --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP" --data-parallel-size 1
  --distributed-executor-backend ray --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens 1024 --block-size 128
  --gpu-memory-utilization "$MEMORY_UTILIZATION" --enable-chunked-prefill
  --disable-prefix-caching --enforce-eager --generation-config vllm --seed 431
  --reasoning-parser step5 --limit-mm-per-prompt '{"image":0,"video":0}')
printf '%q ' "${cmd[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
date -u +%FT%TZ > "$out/start-time.txt"
set +e
"${cmd[@]}" > "$log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" > "$out/server.pid"
wait "$server_pid"
code=$?
printf '%s\n' "$code" > "$out/exit-code.txt"
date -u +%FT%TZ > "$out/end-time.txt"
exit "$code"
