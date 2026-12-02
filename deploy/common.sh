#!/bin/bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/deploy.conf"
role=${1:?head or worker required}
case "$role" in
  head) local_ip=$HEAD_IP; iface=$HEAD_IFACE; devices=$HEAD_DEVICES; node_rank=0 ;;
  worker) local_ip=$WORKER_IP; iface=$WORKER_IFACE; devices=$WORKER_DEVICES; node_rank=1 ;;
  *) echo 'Role must be head or worker' >&2; exit 2 ;;
esac
[[ "$HEAD_IP $WORKER_IP $HEAD_IFACE $WORKER_IFACE" != *REQUIRED* ]] || {
  echo 'Edit deploy.conf first' >&2; exit 2;
}
IFS=, read -r -a device_array <<< "$devices"
npu_count=${#device_array[@]}
container="$CONTAINER_PREFIX-$role"
