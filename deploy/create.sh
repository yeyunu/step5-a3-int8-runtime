#!/bin/bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh" "${1:?head or worker}"
test -f "$MODEL_DIR/config.json"
test -f "$MODEL_DIR/model.safetensors.index.json"
test -f "$WORK_DIR/deploy/deploy.conf"
test -f "$WORK_DIR/provenance/source-files.json"
if docker inspect "$container" >/dev/null 2>&1; then
  echo "Container already exists: $container. Inspect it before choosing a new name." >&2
  exit 2
fi
docker image inspect "$IMAGE" >/dev/null
mkdir -p "$WORK_DIR/cache/$role" "$WORK_DIR/logs/$role/ascend" "$WORK_DIR/results"
docker run -d --name "$container" --privileged --network=host \
  --ipc=private --shm-size=32g --log-driver=none --tmpfs /tmp:rw,exec,size=16g \
  -e ASCEND_RT_VISIBLE_DEVICES="$devices" \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v "$MODEL_DIR:/model:ro" -v "$WORK_DIR:/work" \
  -v "$WORK_DIR/cache/$role:/root/.cache" \
  -v "$WORK_DIR/logs/$role/ascend:/root/ascend/log" \
  --entrypoint /bin/bash "$IMAGE" -c 'sleep infinity'
