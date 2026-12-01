#!/usr/bin/env bash
#SBATCH --job-name=composite-finalize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log
# Submit with afterany dependencies on the FOUR current training jobs.
# This job evaluates/plots existing checkpoints; it contains no training step.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
failed=0
for task in walk juggle_walk; do
  for method in original port; do
    runtime="$method"
    if [[ "$method" == original ]]; then runtime=legacy; fi
    bash cluster/run_container.sh "$runtime" --gpu -u cluster/finalize_cutoff.py "$method" "$task" || failed=1
  done
done
bash cluster/run_container.sh port cluster/collect_cutoff.py || failed=1
for task in walk juggle_walk; do
  if [[ -f "outputs/cluster/deadline-results/$task/comparison.json" ]]; then
    bash cluster/run_container.sh port scripts/plot_study.py outputs/cluster/deadline-results --task "$task" || failed=1
  fi
done
exit "$failed"
