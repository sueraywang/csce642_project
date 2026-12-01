#!/usr/bin/env bash
# Original upstream learner only: Python 3.8 + your licensed Isaac Gym Preview 4.
set -euo pipefail
cd "$(dirname "$0")/.."
python_cmd="${PYTHON:-python3.8}"
gym_path="${ISAACGYM_PATH:-$PWD/third_party/isaacgym}"
test -f "$gym_path/python/setup.py" || { echo "Set ISAACGYM_PATH to your Isaac Gym Preview 4 installation"; exit 2; }
command -v c++ >/dev/null || { echo "Load/install a C++ compiler for gymtorch first"; exit 2; }
"$python_cmd" -c 'import sys; assert sys.version_info[:2] == (3, 8), "Legacy requires Python 3.8"'
if [[ ! -x .venv-legacy/bin/python ]]; then
  "$python_cmd" -m venv .venv-legacy
fi
.venv-legacy/bin/python -m pip install --upgrade 'pip<25.1' 'setuptools<76' wheel
.venv-legacy/bin/python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
.venv-legacy/bin/python -m pip install numpy==1.23.1 scipy==1.10.1 PyYAML tensorboard==2.8.0 six==1.16.0 'protobuf<3.21' ninja==1.11.1.3 nvidia-cuda-nvrtc-cu11==11.8.89 pillow imageio
.venv-legacy/bin/python -m pip install --no-deps --no-build-isolation -e "$gym_path/python"
.venv-legacy/bin/python scripts/fetch_dependencies.py --only CompositeMotion
.venv-legacy/bin/python scripts/prepare_legacy.py
.venv-legacy/bin/python -m pip check
