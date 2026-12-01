#!/usr/bin/env bash
# Four full-budget runs: original/port x walk/juggling, training seed 1.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f cluster/local.env ]]; then source cluster/local.env; fi
mode="${1:-}"
[[ -z "$mode" || "$mode" == --dry-run ]] || { echo "Usage: bash cluster/submit_deadline.sh [--dry-run]"; exit 2; }
account="${CLUSTER_ACCOUNT:-}"
[[ -n "$account" && "$account" != YOUR_ALLOCATION ]] || { echo "Set CLUSTER_ACCOUNT in cluster/local.env"; exit 2; }
gpu="${CLUSTER_GPU:-a100}"
walk_time="${DEADLINE_WALK_TIME:-1-12:00:00}"
juggle_time="${DEADLINE_JUGGLE_TIME:-1-16:00:00}"
common=(--parsable "--account=$account" "--gres=gpu:$gpu:1")
if [[ "$mode" == --dry-run ]]; then
  printf 'Plan: 4 full-budget training runs, seed 1, one GPU each.\n'
  printf 'Smoke: walk and juggling arrays 0-1, 30 minutes each.\n'
  printf 'Walking limit: %s per job; juggling limit: %s per job.\n' "$walk_time" "$juggle_time"
  printf 'Smoke checks and a CPU timing estimate must pass; both training arrays then run concurrently.\n'
  printf '%q ' sbatch "${common[@]}" --array=0-1%2 --time=00:30:00 cluster/job.sbatch smoke walk; printf '\n'
  printf '%q ' sbatch "${common[@]}" --array=0-1%2 --time=00:30:00 cluster/job.sbatch smoke juggle_walk; printf '\n'
  printf '%q ' sbatch --parsable "--account=$account" --dependency=afterok:SMOKE_WALK:SMOKE_JUGGLE cluster/check_deadline.sbatch SMOKE_WALK SMOKE_JUGGLE "$walk_time" "$juggle_time"; printf '\n'
  printf '%q ' sbatch "${common[@]}" --array=0-1%2 "--time=$walk_time" --dependency=afterok:TIMING_CHECK cluster/job.sbatch full walk; printf '\n'
  printf '%q ' sbatch "${common[@]}" --array=0-1%2 "--time=$juggle_time" --dependency=afterok:TIMING_CHECK cluster/job.sbatch full juggle_walk; printf '\n'
  printf '%q ' sbatch "--account=$account" --dependency=afterok:FULL_WALK:FULL_JUGGLE cluster/collect_deadline.sbatch; printf '\n'
  exit 0
fi
if [[ -f .runtime/base-images ]]; then
  for method in port legacy; do
    [[ -f ".runtime/$method.ready" ]] || { echo "Install $method first: bash cluster/setup_base_runtime.sh $method"; exit 2; }
  done
fi
for image in cluster/images/legacy.sif cluster/images/port.sif; do
  [[ -f "$image" ]] || { echo "Missing runtime image: $image. Follow docs/cluster.md first."; exit 2; }
done
[[ -f data/motions/manifest.json && -f third_party/CompositeMotion_legacy/compatibility.json ]] || {
  echo "Prepare motion data and the legacy compatibility copy first."; exit 2;
}
# Avoid accidentally starting a second non-resumable original run.
for task in walk juggle_walk; do
  [[ ! -e "outputs/cluster/full/$task/original/seed-1" ]] || {
    echo "Existing original output for $task; inspect it before submitting again."; exit 2;
  }
done
mkdir -p logs outputs/cluster
[[ ! -e outputs/cluster/deadline-job-ids.txt ]] || {
  echo "A deadline submission ledger already exists. Inspect its jobs before submitting again."; exit 2;
}
submit() {
  local job_id
  job_id=$(sbatch "$@")
  job_id="${job_id%%;*}"
  [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch result: $job_id" >&2; return 2; }
  printf '%s' "$job_id"
}
smoke_walk=$(submit "${common[@]}" --array=0-1%2 --time=00:30:00 cluster/job.sbatch smoke walk)
printf '%s\n' "$smoke_walk" >> outputs/cluster/deadline-job-ids.txt
echo "Walking smoke array: $smoke_walk"
smoke_juggle=$(submit "${common[@]}" --array=0-1%2 --time=00:30:00 cluster/job.sbatch smoke juggle_walk)
printf '%s\n' "$smoke_juggle" >> outputs/cluster/deadline-job-ids.txt
echo "Juggling smoke array: $smoke_juggle"
timing_check=$(submit --parsable "--account=$account" "--dependency=afterok:$smoke_walk:$smoke_juggle" cluster/check_deadline.sbatch "$smoke_walk" "$smoke_juggle" "$walk_time" "$juggle_time")
printf '%s\n' "$timing_check" >> outputs/cluster/deadline-job-ids.txt
echo "Timing check: $timing_check"
dependency="--dependency=afterok:$timing_check"
full_walk=$(submit "${common[@]}" --array=0-1%2 "--time=$walk_time" "$dependency" cluster/job.sbatch full walk)
printf '%s\n' "$full_walk" >> outputs/cluster/deadline-job-ids.txt
echo "Walking training array: $full_walk"
full_juggle=$(submit "${common[@]}" --array=0-1%2 "--time=$juggle_time" "$dependency" cluster/job.sbatch full juggle_walk)
printf '%s\n' "$full_juggle" >> outputs/cluster/deadline-job-ids.txt
echo "Juggling training array: $full_juggle"
collect=$(submit --parsable "--account=$account" "--dependency=afterok:$full_walk:$full_juggle" cluster/collect_deadline.sbatch)
printf '%s\n' "$collect" >> outputs/cluster/deadline-job-ids.txt
echo "Comparison and plotting job: $collect"
echo "If a prerequisite fails, dependent jobs remain pending; inspect logs and cancel blocked jobs."
