#!/usr/bin/env bash
# Run the installed scratch venv, or Python embedded in a fully built image.
set -euo pipefail
cd "$(dirname "$0")/.."
method="${1:?Specify port or legacy}"
shift
[[ "$method" == port || "$method" == legacy ]] || { echo "Unknown runtime"; exit 2; }
gpu=()
if [[ "${1:-}" == --gpu ]]; then gpu=(--nv); shift; fi
if command -v apptainer >/dev/null 2>&1; then container=apptainer; else container=singularity; fi
image="$PWD/cluster/images/$method.sif"
[[ -f "$image" ]] || { echo "Missing $image"; exit 2; }
python=python
if [[ -f .runtime/base-images ]]; then
  # venv Python links point into the container (/usr/local/bin), so a valid
  # interpreter can appear dangling on the host. Resolve it inside Singularity.
  [[ -f ".runtime/$method.ready" &&
     ( -L ".venv-cluster-$method/bin/python" || -x ".venv-cluster-$method/bin/python" ) ]] || {
    echo "Runtime $method is not ready. Run: bash cluster/setup_base_runtime.sh $method"; exit 2;
  }
  python="/project/.venv-cluster-$method/bin/python"
fi
job_tmp="${COMPOSITE_JOB_TMP:-${TMPDIR:-/tmp}/composite-${USER:-user}-$$}"
mkdir -p "$job_tmp"
native="/project/.runtime/native/$method/usr/lib/x86_64-linux-gnu"
library_path="$native:/usr/local/lib:/.singularity.d/libs"
if [[ "$method" == legacy ]]; then
  library_path="$library_path:/project/third_party/isaacgym/python/isaacgym/_bindings/linux-x86_64"
fi
export SINGULARITYENV_LD_LIBRARY_PATH="$library_path"
export APPTAINERENV_LD_LIBRARY_PATH="$library_path"
export SINGULARITYENV_PYTHONPATH=/project/src:/project/third_party/isaacgym/python
export APPTAINERENV_PYTHONPATH="$SINGULARITYENV_PYTHONPATH"
export SINGULARITYENV_XDG_CACHE_HOME=/jobtmp/cache
export APPTAINERENV_XDG_CACHE_HOME=/jobtmp/cache
export SINGULARITYENV_TMPDIR=/jobtmp
export APPTAINERENV_TMPDIR=/jobtmp
export SINGULARITYENV_PYTHONUNBUFFERED=1
export APPTAINERENV_PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONFAULTHANDLER=1
export APPTAINERENV_PYTHONFAULTHANDLER=1
export SINGULARITYENV_OMP_NUM_THREADS=2
export APPTAINERENV_OMP_NUM_THREADS=2
exec "$container" exec "${gpu[@]}" --cleanenv   --bind "$PWD:/project,$job_tmp:/jobtmp" --pwd /project "$image" "$python" "$@"
