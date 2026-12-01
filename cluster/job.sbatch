#!/usr/bin/env bash
#SBATCH --job-name=composite-motion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=1-16:00:00
#SBATCH --array=0-5%6
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/%x-%A_%a.log

set -euo pipefail
# Submit with cluster/submit.sh to supply a local allocation; CLI flags override defaults.
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
stage="${1:-smoke}"
task="${2:-walk}"
if (( SLURM_ARRAY_TASK_ID % 2 == 0 )); then
  method=legacy
else
  method=port
fi
image="${PWD}/cluster/images/${method}.sif"
test -f "$image" || { echo "Missing image: $image"; exit 2; }
if command -v apptainer >/dev/null 2>&1; then
  container=apptainer
elif command -v singularity >/dev/null 2>&1; then
  container=singularity
else
  echo "Load the site Singularity/Apptainer module, then resubmit."
  exit 2
fi
# Per-job native caches; outputs/checkpoints remain on the shared scratch disk.
job_tmp="${TMPDIR:-/tmp}/composite-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
mkdir -p "$job_tmp"
export APPTAINERENV_XDG_CACHE_HOME=/jobtmp/cache
export SINGULARITYENV_XDG_CACHE_HOME=/jobtmp/cache
export APPTAINERENV_OMP_NUM_THREADS=2
export SINGULARITYENV_OMP_NUM_THREADS=2
export APPTAINERENV_PYTHONPATH=/project/src:/project/third_party/isaacgym/python
export SINGULARITYENV_PYTHONPATH="$APPTAINERENV_PYTHONPATH"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export SINGULARITYENV_SLURM_JOB_ID="$SLURM_JOB_ID"
sha256sum "$image"
"$container" exec --nv --cleanenv --bind "$PWD:/project,$job_tmp:/jobtmp" \
  --pwd /project "$image" python cluster/preflight.py "$method"
# Forward the scheduler warning to the Python supervisor for checkpointing.
child=""
forward_stop() { if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi; }
trap forward_stop USR1 TERM INT
"$container" exec --nv --cleanenv --bind "$PWD:/project,$job_tmp:/jobtmp" \
  --pwd /project "$image" python -u cluster/run_array.py \
  --index "$SLURM_ARRAY_TASK_ID" --stage "$stage" --task "$task" &
child=$!
set +e
wait "$child"
code=$?
# A trapped signal can interrupt wait before the supervised process exits.
if kill -0 "$child" 2>/dev/null; then
  wait "$child"
  code=$?
fi
exit "$code"
