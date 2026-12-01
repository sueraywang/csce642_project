#!/usr/bin/env bash
# CPU learning-core tests; no simulator, motion download or NVIDIA GPU required.
set -euo pipefail
cd "$(dirname "$0")/.."
python_cmd="${PYTHON:-python3.12}"
if [[ ! -x .venv-dev/bin/python ]]; then
  "$python_cmd" -m venv .venv-dev
fi
.venv-dev/bin/python -m pip install --upgrade pip
.venv-dev/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv-dev/bin/python -m pip install -e '.[test]'
.venv-dev/bin/python -m pytest -q
