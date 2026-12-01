#!/usr/bin/env bash
# CPU-only setup on an allocated compute node, without sudo or fakeroot.
set -euo pipefail
cd "$(dirname "$0")/.."
method="${1:-all}"
[[ "$method" == all || "$method" == port || "$method" == legacy ]] || { echo "Use port, legacy or all"; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run this in your allocated CPU compute session."; exit 2; }
if command -v apptainer >/dev/null 2>&1; then container=apptainer; else container=singularity; fi
mkdir -p .runtime logs
touch .runtime/base-images
# Keep credentials/proxy configuration in environment variables, not source files.
for key in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
  if [[ -n "${!key:-}" ]]; then
    export "SINGULARITYENV_$key=${!key}"
    export "APPTAINERENV_$key=${!key}"
  fi
done
export SINGULARITYENV_PIP_CACHE_DIR=/project/.runtime/pip-cache
export APPTAINERENV_PIP_CACHE_DIR=/project/.runtime/pip-cache
export SINGULARITYENV_TMPDIR=/jobtmp
export APPTAINERENV_TMPDIR=/jobtmp
setup_tmp="${TMPDIR:-/tmp}/composite-setup-${SLURM_JOB_ID}"
mkdir -p "$setup_tmp"
methods=("$method")
if [[ "$method" == all ]]; then methods=(port legacy); fi
for runtime in "${methods[@]}"; do
  image="$PWD/cluster/images/$runtime.sif"
  [[ -f "$image" ]] || { echo "Missing $image"; exit 2; }
  if [[ -f ".runtime/$runtime.ready" ]]; then
    echo "$runtime already completed; skipping."
    continue
  fi
  echo "Installing $runtime in scratch using $image"
  "$container" exec --cleanenv --bind "$PWD:/project,$setup_tmp:/jobtmp"     --pwd /project "$image" bash cluster/install_base_runtime.sh "$runtime"     2>&1 | tee "logs/setup-$runtime.log"
  sha256sum "$image" > ".runtime/$runtime.image-sha256"
done
echo "Runtime setup complete. GPU validation happens in the smoke jobs."
