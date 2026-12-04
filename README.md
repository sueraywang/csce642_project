# Composite Motion Learning — CSCE 642

Reimplementation of CompositeMotion for standalone Isaac Lab/OvPhysX, compared
with the official Isaac Gym baseline on walking and juggling while walking.
The reported study used one training seed, snap catching, and fixed objective
weights. The port did **not** meet the proposal's walking reproduction target.

## Set up on TAMU Grace

Use Linux, an NVIDIA GPU compatible with CUDA 13 for the port, and
Singularity/Apptainer. Keep both Python environments separate. The manifest
`dependencies.json` pins upstream source revisions; `requirements-ovphysx.txt`
pins the main simulator packages. Run these commands from the project root:

```bash
export CLUSTER_ACCOUNT=YOUR_ALLOCATION
srun --account="$CLUSTER_ACCOUNT" --partition=short --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash -i
module load WebProxy
mkdir -p cluster/images
singularity pull cluster/images/port.sif docker://python:3.12-bookworm
singularity pull cluster/images/legacy.sif docker://python:3.8-bullseye
singularity exec --bind "$PWD:/project" --pwd /project cluster/images/port.sif \
  python scripts/fetch_dependencies.py
```

Obtain your own licensed **Isaac Gym Preview 4** and extract it so that
`third_party/isaacgym/python/setup.py` exists. Then, in the CPU allocation:

```bash
bash cluster/setup_base_runtime.sh all
bash cluster/run_container.sh port scripts/prepare_motions.py
exit
```

Setup installs Python 3.12/PyTorch 2.11 for the port and Python 3.8/PyTorch 1.12.1
for the original, runs CPU checks, and prepares the original compatibility copy.
Motion preparation converts the nine upstream clips to NPZ with a provenance
manifest. For a compatible Linux machine outside Grace, use
`PYTHON=python3.12 bash scripts/setup_ovphysx.sh` and
`ISAACGYM_PATH=/path/to/isaacgym PYTHON=python3.8 bash scripts/setup_legacy.sh`.

## Train and evaluate

From the Grace login node, set your allocation in ignored `cluster/local.env`:

```bash
cp cluster/local.env.example cluster/local.env
# Edit CLUSTER_ACCOUNT in cluster/local.env.
bash cluster/submit.sh smoke walk
bash cluster/submit.sh smoke juggle_walk
# Wait for all four smoke tasks to succeed; inspect squeue/sacct and logs/.
CLUSTER_FULL_TIME=1-12:00:00 bash cluster/submit.sh full walk
CLUSTER_FULL_TIME=2-00:00:00 bash cluster/submit.sh full juggle_walk
```

Each array runs original (index 0) and port (index 1), seed 1, one GPU each.
Smoke uses 100 updates; full schedules use 100,000 walking / 140,000 juggling
updates, 512 environments, and horizon 8. Each completed run evaluates 100
episodes with seed 1001 and saves under
`outputs/cluster/{smoke,full}/{walk,juggle_walk}/{original,port}/seed-1/`.
For three training seeds, set `CLUSTER_ARRAY=0-5%6` when submitting.
Wall limits may stop training before its budget; retain the saved checkpoint
and report its actual transition count. The original checkpoint does not
contain optimizer state for exact training resumption.

For individual port runs in an **allocated GPU session**:

```bash
bash cluster/run_container.sh port --gpu scripts/train.py \
  --config configs/walk.json --output outputs/my-walk
bash cluster/run_container.sh port --gpu scripts/evaluate.py \
  outputs/my-walk/checkpoint.pt --episodes 100 --num-envs 32 --seed 1001 \
  --output outputs/my-walk/evaluation.json
```

Use `configs/juggle_walk.json` for juggling. `--resume CHECKPOINT` restores a
port learner, with new simulator episodes. Original single-run entry points are
`scripts/train_original.py` and `scripts/evaluate_original.py` inside the legacy
runtime; their `--help` lists required seed and measured-budget metadata.
`scripts/package_cluster.py` creates a transfer bundle when compute nodes cannot
fetch dependencies; it excludes Isaac Gym, which must be transferred separately.

## Reproduce analysis and check the code

After restoring the separately shared Grace results archive to
`outputs/grace-results`, regenerate the reported metrics and plots on CPU:

```bash
bash cluster/run_container.sh port scripts/analyze_grace.py \
  --root outputs/grace-results --output outputs/grace-analysis
# Fresh full-budget arrays, after both methods finish:
bash cluster/run_container.sh port cluster/collect.py \
  --stage full --task walk --single-seed
```

Analysis checks saved metrics and checkpoint hashes. One training seed supports
episode-level dispersion, not training-seed uncertainty; unequal budgets are
not a matched-budget comparison. CPU-only tests require no downloaded simulator:
`PYTHON=python3.12 bash scripts/setup_dev.sh`.

## Source and artifacts

`src/` contains the implementation; `scripts/`, `cluster/`, and the two task
configs contain reproduction entry points. Downloaded code/data, environments,
logs, results, trained policies, reports, and local archives are gitignored.
Essential project source and tests are tracked. This is an AI-assisted
reimplementation with MLPs and control/normalization differences, rather than
an exact reproduction of the original GRU/PopArt learner.

The official [CompositeMotion](https://github.com/xupei0610/CompositeMotion)
code (Xu et al., 2023), humanoid assets, and motion reader are reused; walking
clips originate from LAFAN1 and juggling from FreeMoCap. Isaac Lab supplies the
simulation framework. Preserve their licenses and dataset attribution; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
