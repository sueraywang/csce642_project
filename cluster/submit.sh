#!/usr/bin/env bash
# Submit from any directory; personal allocation settings stay out of Git.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f cluster/local.env ]]; then
  # This is the user's own local shell configuration.
  source cluster/local.env
fi
stage="${1:-smoke}"
task="${2:-walk}"
mode="${3:-}"
[[ "$stage" == smoke || "$stage" == full ]] || { echo "Stage must be smoke or full"; exit 2; }
[[ "$task" == walk || "$task" == juggle_walk ]] || { echo "Task must be walk or juggle_walk"; exit 2; }
[[ -z "$mode" || "$mode" == --dry-run ]] || { echo "Optional third argument: --dry-run"; exit 2; }
account="${CLUSTER_ACCOUNT:-}"
if [[ -z "$account" || "$account" == YOUR_ALLOCATION ]]; then
  echo "Set CLUSTER_ACCOUNT in cluster/local.env or the environment."
  exit 2
fi
gpu="${CLUSTER_GPU:-a100}"
if [[ "$stage" == smoke ]]; then
  array="${CLUSTER_ARRAY:-0-1%2}"
  walltime="${CLUSTER_SMOKE_TIME:-00:30:00}"
else
  array="${CLUSTER_ARRAY:-0-5%6}"
  walltime="${CLUSTER_FULL_TIME:-1-16:00:00}"
fi
command=(sbatch "--account=$account" "--gres=gpu:$gpu:1"
         "--array=$array" "--time=$walltime" cluster/job.sbatch "$stage" "$task")
if [[ "$mode" == --dry-run ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
mkdir -p logs
"${command[@]}"
