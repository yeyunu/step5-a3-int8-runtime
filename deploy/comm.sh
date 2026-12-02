#!/bin/bash
set -euo pipefail
source /work/deploy/common.sh "${1:?head or worker}"
count=${2:-1}
[[ "$count" =~ ^[0-9]+$ ]] && (( count >= 1 && count <= npu_count )) || exit 2
export HCCL_CONNECT_TIMEOUT=90 HCCL_EXEC_TIMEOUT=90
exec timeout --signal=TERM --kill-after=20s 300s \
  torchrun --nnodes=2 --nproc-per-node="$count" --node-rank="$node_rank" \
  --master-addr="$HEAD_IP" --master-port="$COMM_PORT" /work/deploy/comm_smoke.py
