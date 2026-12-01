#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_cmd="${PYTHON:-python3.11}"
"$python_cmd" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
mkdir -p third_party
if [ ! -d third_party/CompositeMotion ]; then
  git clone https://github.com/xupei0610/CompositeMotion.git third_party/CompositeMotion
fi
git -C third_party/CompositeMotion checkout c51d56c795be18463b829079ef941d0aeb58a5e7
.venv/bin/python -m pip install -e '.[test,plots]'
.venv/bin/python scripts/prepare_motions.py
if [ "${1:-}" = "--isaac" ]; then
  .venv/bin/python -m pip install -c constraints-isaac.txt 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
  if [ ! -d third_party/IsaacLab ]; then
    git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git third_party/IsaacLab
  fi
  .venv/bin/python -m pip install -c constraints-isaac.txt -e third_party/IsaacLab/source/isaaclab
  .venv/bin/python -m pip install -c constraints-isaac.txt pytest packaging wheel transformers click idna h5py
  .venv/bin/python -m pip check
fi
printf '%s\n' 'Setup complete. Activate .venv/bin/activate before running the project.'
