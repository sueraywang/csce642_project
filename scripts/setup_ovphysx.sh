#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Activate Python 3.12 before running. The environment is isolated from Kit/Gym.
python_cmd="${PYTHON:-python3.12}"
if [ ! -x .venv3/bin/python ]; then
  "$python_cmd" -m venv .venv3
fi
.venv3/bin/python -m pip install --upgrade pip 'setuptools>=77,<82' 'wheel<0.46'
.venv3/bin/python -m pip install -r requirements-ovphysx.txt
.venv3/bin/python scripts/fetch_dependencies.py
.venv3/bin/python -m pip install --no-build-isolation \
  -e third_party/IsaacLab3/source/isaaclab \
  -e third_party/IsaacLab3/source/isaaclab_ov \
  -e third_party/IsaacLab3/source/isaaclab_physx \
  -e third_party/IsaacLab3/source/isaaclab_newton \
  -e third_party/IsaacLab3/source/isaaclab_visualizers \
  -e third_party/IsaacLab3/source/isaaclab_assets \
  -e third_party/IsaacLab3/source/isaaclab_contrib -e .
.venv3/bin/python scripts/prepare_motions.py
.venv3/bin/python -m pip check
.venv3/bin/python -m pytest -q
