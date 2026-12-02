#!/bin/bash
set -euo pipefail
source /work/deploy/common.sh "${1:?head or worker}"
unset RAY_ADDRESS
common=(--num-cpus=32 --num-gpus=0 --object-store-memory=1073741824
  --node-manager-port="$RAY_NODE_PORT" --object-manager-port="$RAY_OBJECT_PORT"
  --dashboard-agent-listen-port="$RAY_AGENT_HTTP_PORT" --dashboard-agent-grpc-port="$RAY_AGENT_GRPC_PORT"
  --runtime-env-agent-port="$RAY_RUNTIME_PORT" --metrics-export-port="$RAY_METRICS_PORT"
  --min-worker-port="$RAY_MIN_WORKER_PORT" --max-worker-port="$RAY_MAX_WORKER_PORT"
  --resources="{\"NPU\":$npu_count}" --disable-usage-stats)
if [ "$role" = head ]; then
  exec ray start --head --node-ip-address="$local_ip" --port="$RAY_PORT" \
    --include-dashboard=false --dashboard-port="$RAY_DASHBOARD_PORT" \
    --temp-dir=/tmp/step5-a3-migrate-ray "${common[@]}"
else
  exec ray start --address="$HEAD_IP:$RAY_PORT" --node-ip-address="$local_ip" "${common[@]}"
fi
