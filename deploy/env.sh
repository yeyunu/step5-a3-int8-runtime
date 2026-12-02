#!/bin/bash
set -eo pipefail
source /work/deploy/common.sh "${1:?head or worker}"
shift
# Vendor environment scripts are not required to be nounset-safe.
set +u
ulimit -c 0
if [ -n "$PYTHON_BIN_DIR" ]; then export PATH="$PYTHON_BIN_DIR:$PATH"; fi
export LD_LIBRARY_PATH="${PYTHON_LIB_DIR:+$PYTHON_LIB_DIR:}/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/dcmi:${LD_LIBRARY_PATH:-}"
source "$CANN_ENV"
if [ -f "$ATB_ENV" ]; then
  source "$ATB_ENV"
fi
export ASCEND_RT_VISIBLE_DEVICES="$devices"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$iface" TP_SOCKET_IFNAME="$iface" HCCL_SOCKET_IFNAME="$iface"
export HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600
export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
export OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="/work/cache/$role/huggingface" TRITON_CACHE_DIR="/work/cache/$role/triton"
export VLLM_CACHE_ROOT="/work/cache/$role/vllm" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export NO_PROXY="127.0.0.1,localhost,$HEAD_IP,$WORKER_IP${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
unset STEP5_BF16_AUDIT_DIR STEP5_A3_INDEXER_REFERENCE
exec "$@"
