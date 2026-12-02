#!/bin/bash
# Run inside your OWN prepared container, through deploy/env.sh.
set -euo pipefail
python /work/deploy/verify_sources.py
python - <<'PY'
from importlib.metadata import version
expected = {'torch':'2.10.0+cpu', 'torch-npu':'2.10.0.post7',
            'triton-ascend':'3.6.0.post2', 'transformers':'5.19.0', 'ray':'2.48.0'}
for name, value in expected.items():
    actual = version(name)
    assert actual == value, f'{name}: expected {value}, got {actual}'
print('Key dependency versions match the recorded runtime.')
PY
# These versions describe the captured runtime. HEAD metadata in the original
# containers is stale and must not determine the source-snapshot package version.
cd /work/sources/vllm
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.34.0+empty \
  python -m pip install -e . --no-deps --no-build-isolation

cd /work/sources/vllm-ascend
catlass_commit=$(git config -f .gitmodules --get submodule.csrc/third_party/catlass.commit)
if [ ! -d csrc/third_party/catlass/include ]; then
  test ! -e csrc/third_party/catlass || { echo 'Incomplete catlass checkout; inspect it first' >&2; exit 2; }
  mkdir -p csrc/third_party
  git clone https://gitcode.com/cann/catlass.git csrc/third_party/catlass
  git -C csrc/third_party/catlass checkout "$catlass_commit"
fi
test "$(git -C csrc/third_party/catlass rev-parse HEAD)" = "$catlass_commit"
# Leave SOC_VERSION unset to let setup.py detect the actual A3 chip. If detection
# fails, provide the value matching npu-smi; do not copy another chip's subtype.
SETUPTOOLS_SCM_PRETEND_VERSION=0.19.1rc2.dev4004+g07fb73958 \
  COMPILE_CUSTOM_KERNELS=1 MAX_JOBS="${MAX_JOBS:-8}" \
  python -m pip install -e . --no-deps --no-build-isolation
python - <<'PY'
import vllm, vllm_ascend
from pathlib import Path
for module, directory in ((vllm, '/work/sources/vllm'), (vllm_ascend, '/work/sources/vllm-ascend')):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(Path(directory)), path
    print(module.__name__, path)
PY
