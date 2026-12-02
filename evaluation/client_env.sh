#!/bin/bash
set -euo pipefail
export PATH="/work/evaluation/.venv/bin:$PATH"
export PYTHONPATH="/work/evaluation:/work/evaluation/benchmark-4aa5cc85db09c3b1d8dbf9177af33d0f42032fa4${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/work/evaluation/tmp
export HF_HOME=/work/evaluation/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ASCEND_RT_VISIBLE_DEVICES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0
cd /work/evaluation
exec "$@"
