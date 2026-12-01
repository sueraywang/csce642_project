# Collaborating on the project

## First checkout

Clone the shared repository, then choose a setup for your part of the work.
Run commands from its root. Downloaded simulators, motion data, environments,
results and local cluster settings are excluded from Git.

For learning-core development and CPU tests (Python 3.12, no GPU/simulator):

```bash
PYTHON=python3.12 bash scripts/setup_dev.sh
.venv-dev/bin/python -m pytest -q
```

This tests synthetic fixtures and skips the optional USD check when USD is
unavailable. It does not demonstrate physical walking or juggling.

For the maintained port (Python 3.12 and supported NVIDIA driver/GPU):

```bash
PYTHON=python3.12 bash scripts/setup_ovphysx.sh
mkdir -p outputs/validation
.venv3/bin/python scripts/validate_physics.py
```

The setup downloads the exact public revisions in `dependencies.json` and
prepares motion archives from the pinned official assets. It refuses to
replace an existing dependency checkout at a different revision.
The current CUDA 13 stack requires driver >=580. Cluster containers still
need a smoke check on the destination node.

For the original baseline, separately obtain Isaac Gym Preview 4 and Python
3.8, then run:

```bash
PYTHON=python3.8 ISAACGYM_PATH=/path/to/isaacgym bash scripts/setup_legacy.sh
```

Do not install Isaac Gym into the Python 3.12 environment. No project package
installation is needed in the legacy Python environment.

## Suggested work split

Split experiments by implementation to reduce shared-file edits:

| Workstream | Scope | Slurm array indices |
| --- | --- | --- |
| Original baseline | Isaac Gym setup, original walking and juggling, original evaluations | `0,2,4` |
| Maintained port | Isaac Lab setup, port walking and juggling, port evaluations | `1,3,5` |
| Joint review | Match settings, collect comparisons, inspect discrepancies, then plan ablations | All six outputs |

This is a proposed division; agree on owners before launching expensive runs.
Each workstream uses training seeds 1, 2 and 3. Walking uses 100,000 updates;
juggling uses 140,000. Keep 512 environments, horizon 8, 100 evaluation
episodes, evaluation seed 1001 and the same task/catch configuration.
Hardware can differ, but record the GPU, driver and software versions with
the logs and retain the commit used for each run.

Keep walking as the first milestone. Inspect the matched full-budget walking
comparison before starting juggling. The short pilot missed the 10% criterion;
it does not establish convergence or full-budget reproduction.

## Local cluster settings

On each cluster, verify your allocation with `myproject -l`. An allocation
for one cluster does not automatically apply on another.

```bash
cp cluster/local.env.example cluster/local.env
# Edit CLUSTER_ACCOUNT and CLUSTER_GPU in the local file.
bash cluster/submit.sh smoke walk --dry-run
bash cluster/submit.sh smoke walk

# After smoke checks, the baseline owner submits:
CLUSTER_ARRAY=0,2,4 bash cluster/submit.sh full walk
# The port owner submits:
CLUSTER_ARRAY=1,3,5 bash cluster/submit.sh full walk
```

The local file is ignored and omitted from transfer archives. Keep allocations,
credentials, simulator installers and personal paths out of committed scripts.
See docs/cluster.md for container building, transfer and resource accounting.

## Branches and reviews

```bash
git switch main
git pull --ff-only
git switch -c baseline/walk-evaluation
# Make and verify the change.
git add PATHS_YOU_CHANGED
git commit -m "Describe the completed change"
git push -u origin baseline/walk-evaluation
```

Open a pull request for your collaborator to review. Use separate branches
for baseline, port and analysis changes. Agree before changing common config
files, objective weights, episode limits or evaluation definitions.

CPU tests run in GitHub Actions on pushes and pull requests. GPU physics and
cluster/container validation remain separate checks. Before merging, state
which checks ran and disclose any change to the scientific comparison.

## Sharing results

Git stores source and small configuration files. Use shared project storage
for checkpoints, TensorBoard files, full logs, motion archives and container
images. Transfer these per completed run:

- `evaluation.json`, `metadata.json` and per-run status.
- Training/evaluation logs and the final checkpoint.
- The exact project commit (`git rev-parse HEAD`), dependency revisions and
  GPU/driver information.

Preserve directory structure such as
`full/walk/original/seed-1` and `full/walk/port/seed-1` when combining results.
If your collaborator used a separate cluster output root, merge the completed
method/seed directories into one collection root without overwriting another
run. `cluster/collect.py` then checks the matched evaluation records.

## Initial GitHub publication

Create an empty GitHub repository (a private course-project repository is a
reasonable starting choice). Do not initialize a second README/license online,
because this checkout already has its initial commit.

```bash
git remote add origin git@github.com:YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

Invite your collaborator using the repository's access settings. Agree on a
license before making the project publicly reusable; third-party software
keeps its existing terms.
