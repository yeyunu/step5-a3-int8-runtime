#!/bin/bash
set -euo pipefail
source /work/deploy/common.sh head
export NO_PROXY="127.0.0.1,localhost,$HEAD_IP,$WORKER_IP${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec bash /work/evaluation/client_env.sh "$@"
