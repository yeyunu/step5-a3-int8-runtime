#!/bin/bash
# Install into an isolated evaluation venv, preserving the serving dependencies.
set -euo pipefail
cd /work/evaluation
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=""
mkdir -p tmp huggingface
python fetch_assets.py
test ! -e .venv || { echo 'Evaluation venv already exists; inspect before reinstalling' >&2; exit 2; }
python -m venv --system-site-packages .venv
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
names = ['torch','torch-npu','transformers','tokenizers','numpy','huggingface-hub',
         'safetensors','aiohttp','openai','torchaudio','torchvision']
Path('tmp/serving-constraints.txt').write_text('\n'.join(f'{n}=={version(n)}' for n in names)+'\n')
PY
.venv/bin/python -m pip install -c tmp/serving-constraints.txt \
  mmengine-lite datasets==3.6.0 'pyarrow<26.0.0' evaluate func_timeout \
  fuzzywuzzy immutabledict jieba jsonlines nltk==3.8 python-Levenshtein \
  rapidfuzz rouge rouge_chinese rouge_score sacrebleu scikit-learn \
  tabulate janus plotly filelock==3.29.7 Pillow==11.2.1
.venv/bin/python -m pip install --no-deps --no-build-isolation \
  -e benchmark-4aa5cc85db09c3b1d8dbf9177af33d0f42032fa4
.venv/bin/python -m pip freeze > tmp/client-pip-freeze.txt
