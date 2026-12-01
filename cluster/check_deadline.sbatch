#!/usr/bin/env bash
#SBATCH --job-name=composite-estimate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
if command -v apptainer >/dev/null 2>&1; then container=apptainer; else container=singularity; fi
"$container" exec --cleanenv --bind "$PWD:/project" --pwd /project   cluster/images/port.sif python cluster/check_deadline.py "$@"
