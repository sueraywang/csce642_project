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
for task in walk juggle_walk; do
  bash cluster/run_container.sh port cluster/collect.py --stage full --task "$task" --single-seed --seed 1
  bash cluster/run_container.sh port scripts/plot_study.py outputs/cluster/full --task "$task"
done
