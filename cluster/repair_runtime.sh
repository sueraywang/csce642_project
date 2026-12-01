#!/usr/bin/env bash
# Repair existing base-image installs; no environment/image rebuild is required.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run this in an allocated CPU compute session."; exit 2; }
for key in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
  if [[ -n "${!key:-}" ]]; then
    export "SINGULARITYENV_$key=${!key}"
    export "APPTAINERENV_$key=${!key}"
  fi
done
bash cluster/run_container.sh legacy -m pip install six==1.16.0
for method in legacy port; do
  bash cluster/run_container.sh "$method" cluster/check_runtime_imports.py "$method"
done
echo "Runtime repair checks passed. Resubmit the GPU smoke checks from the login node."
