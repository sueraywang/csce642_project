#!/usr/bin/env bash
# Runs inside a Debian-based official Python image with /project bound writable.
set -euo pipefail
cd /project
method="${1:?Specify runtime}"
case "$method" in
  port) expected=3.12 ;;
  legacy) expected=3.8 ;;
  *) echo "Unknown runtime"; exit 2 ;;
esac
python -c "import sys; assert '%d.%d' % sys.version_info[:2] == '$expected', sys.version"
if [[ "$method" == port ]]; then
  [[ -f third_party/IsaacLab3/source/isaaclab/pyproject.toml ]] || { echo "Missing Isaac Lab source from transfer"; exit 2; }
else
  [[ -f third_party/isaacgym/python/isaacgym/_bindings/linux-x86_64/gym_38.so ]] || { echo "Extract isaacgym-runtime.tar.gz first"; exit 2; }
fi
export CUDA_VISIBLE_DEVICES=""
prefix="/project/.venv-cluster-$method"
if [[ ! -x "$prefix/bin/python" ]]; then python -m venv "$prefix"; fi
python="$prefix/bin/python"

# The base image is read-only. Download/extract native runtime packages into
# scratch instead of modifying the container or asking for administrator access.
native="/project/.runtime/native/$method"
apt_dir="/project/.runtime/apt/$method"
mkdir -p "$native" "$apt_dir/lists/partial" "$apt_dir/cache/archives/partial" "$apt_dir/debs"
if [[ ! -f "$native/.complete" ]]; then
  # Docker's APT cleanup hooks try to delete files in the read-only image.
  # -c is loaded after the image configuration, so #clear removes those hooks.
  cat > "$apt_dir/rootless.conf" <<'APTCONF'
#clear APT::Update::Post-Invoke;
#clear APT::Update::Post-Invoke-Success;
#clear DPkg::Post-Invoke;
APTCONF
  lists="$(mktemp -d "$apt_dir/lists.XXXXXXXX")"
  mkdir -p "$lists/partial"
  apt_opts=(-c "$apt_dir/rootless.conf" -o "Dir::State::Lists=$lists"
    -o "Dir::Cache=$apt_dir/cache" -o Debug::NoLocking=1 -o Acquire::Retries=3)
  if [[ "$method" == legacy ]]; then
    # Bullseye security packages moved off the live mirror after LTS ended.
    # Only the archived index expiry is waived; signatures/hashes stay required.
    cat > "$apt_dir/sources.list" <<'SOURCES'
deb https://deb.debian.org/debian bullseye main
deb [check-valid-until=no] https://archive.debian.org/debian-security bullseye-security main
SOURCES
    apt_opts+=(-o "Dir::Etc::sourcelist=$apt_dir/sources.list" -o Dir::Etc::sourceparts=-)
  fi
  apt-get "${apt_opts[@]}" update
  (
    cd "$apt_dir/debs"
    apt-get "${apt_opts[@]}" download       libgl1 libglx0 libglvnd0 libglib2.0-0 libglu1-mesa libx11-6 libxext6       libxrender1 libxi6 libxrandr2 libxcursor1 libxinerama1 libxxf86vm1       libxfixes3 libxdamage1 libxcb1 libxau6 libxdmcp6 libgomp1 libvulkan1
    if [[ "$method" == legacy ]]; then apt-get "${apt_opts[@]}" download libpcre3; fi
    for package in ./*.deb; do dpkg-deb -x "$package" "$native"; done
  )
  touch "$native/.complete"
fi
export LD_LIBRARY_PATH="$native/usr/lib/x86_64-linux-gnu:/usr/local/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH=/project/src
export PIP_CACHE_DIR=/project/.runtime/pip-cache
export OMP_NUM_THREADS=2

if [[ "$method" == port ]]; then
  "$python" -m pip install --upgrade pip 'setuptools>=77,<82' 'wheel<0.46'
  "$python" -m pip install -r requirements-ovphysx.txt
  # The transfer archive includes these exact public source checkouts.
  "$python" -m pip install --no-build-isolation     -e third_party/IsaacLab3/source/isaaclab     -e third_party/IsaacLab3/source/isaaclab_ov     -e third_party/IsaacLab3/source/isaaclab_physx     -e third_party/IsaacLab3/source/isaaclab_newton     -e third_party/IsaacLab3/source/isaaclab_visualizers     -e third_party/IsaacLab3/source/isaaclab_assets     -e third_party/IsaacLab3/source/isaaclab_contrib -e .
  "$python" -m pip check
  "$python" -m pytest -q
  "$python" -c 'import torch; from pxr import Usd; print("Port installed:", torch.__version__, "USD", Usd.GetVersion())'
else
  [[ -f third_party/isaacgym/python/isaacgym/_bindings/linux-x86_64/gym_38.so ]] || {
    echo "Extract isaacgym-runtime.tar.gz into this project first."; exit 2;
  }
  "$python" -m pip install --upgrade 'pip<25.1' 'setuptools<76' wheel
  "$python" -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
  "$python" -m pip install numpy==1.23.1 scipy==1.10.1 PyYAML tensorboard==2.8.0 six==1.16.0 'protobuf<3.21' ninja==1.11.1.3 nvidia-cuda-nvrtc-cu11==11.8.89 pillow imageio
  "$python" -m pip install --no-deps --no-build-isolation -e third_party/isaacgym/python
  "$python" scripts/prepare_legacy.py
  "$python" -m pip check
  "$python" -c 'import torch; print("Legacy installed:", torch.__version__)'
fi
"$python" cluster/check_runtime_imports.py "$method"
# A ready marker is created only after all setup checks succeeded.
touch "/project/.runtime/$method.ready"
echo "$method: READY"
