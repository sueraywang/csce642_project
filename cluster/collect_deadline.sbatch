#!/usr/bin/env bash
#SBATCH --job-name=composite-compare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
if command -v apptainer >/dev/null 2>&1; then container=apptainer; else container=singularity; fi
for task in walk juggle_walk; do
  "$container" exec --cleanenv --bind "$PWD:/project" --pwd /project     cluster/images/port.sif python cluster/collect.py --stage full --task "$task" --single-seed --seed 1
  "$container" exec --cleanenv --bind "$PWD:/project" --pwd /project     cluster/images/port.sif python scripts/plot_study.py outputs/cluster/full --task "$task"
done
