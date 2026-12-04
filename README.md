# Composite Motion Learning

Local training and evaluation of an Isaac Lab/OvPhysX reimplementation of
[CompositeMotion](https://github.com/xupei0610/CompositeMotion), with a separate
launcher for the official Isaac Gym baseline. Tasks are target-directed walking
and simultaneous juggling and walking. The default configs use snap catching
and fixed objective weights. The port is not numerically equivalent to the
original GRU/PopArt learner and did not meet the walking reproduction target.

## Local setup

Use Linux or WSL2, Python 3.12 with venv support, Git, a C++ compiler, and an
NVIDIA GPU/driver compatible with CUDA 13. Native graphics runtime libraries
such as libGL and GLib must be installed. The default 512-environment configs
were tested on 40 GB GPUs; reduce `--num-envs` for a smaller GPU, recording the
changed transition budget. Run all commands from the project root.

```bash
PYTHON=python3.12 bash scripts/setup_ovphysx.sh
.venv3/bin/python scripts/validate_physics.py
```

Setup creates `.venv3`, installs the pinned standalone simulator packages,
fetches the revisions in `dependencies.json`, converts nine motion clips to
`data/motions/`, and runs CPU tests. It does not start training.

## Train, evaluate, and resume

```bash
.venv3/bin/python scripts/train.py --config configs/walk.json \
  --seed 1 --output outputs/walk-seed1
.venv3/bin/python scripts/evaluate.py outputs/walk-seed1/checkpoint.pt \
  --episodes 100 --num-envs 32 --seed 1001 \
  --output outputs/walk-seed1/evaluation.json
```

Use `configs/juggle_walk.json` and a new output directory for juggling.
Defaults are 100,000 walking / 140,000 juggling updates, 512 environments, and
8 rollout steps: 4,096 transitions per update. Training writes checkpoints,
config, metadata, and metrics to the selected output directory. Inspect local
learning curves with `.venv3/bin/python -m tensorboard.main --logdir outputs`.

Resume interrupted port training or evaluate its latest saved checkpoint:

```bash
.venv3/bin/python scripts/train.py --resume outputs/walk-seed1/checkpoint.pt \
  --iterations 100000 --output outputs/walk-seed1
```

Resume restores the learner, optimizers, RNG, and counters; simulator episodes
restart. Only load checkpoints from trusted sources. Repeat with different
`--seed` values and fresh output directories for independent training runs.

## Optional official baseline

Install Python 3.8 separately and obtain your own licensed Isaac Gym Preview 4.
Keep the original environment separate from `.venv3`:

```bash
ISAACGYM_PATH=/path/to/isaacgym PYTHON=python3.8 bash scripts/setup_legacy.sh
.venv-legacy/bin/python scripts/train_original.py --task walk --seed 1 \
  --iterations 100000 --output outputs/original-walk-seed1
.venv-legacy/bin/python scripts/evaluate_original.py --task walk \
  --checkpoint outputs/original-walk-seed1/ckpt-100000 --training-seed 1 \
  --training-steps 409600000 --episodes 100 --num-envs 32 --seed 1001 \
  --output outputs/original-walk-seed1/evaluation.json
```

For juggling use `--task juggle_walk --iterations 140000`; its full budget is
573,440,000 transitions. Pass the actual saved budget to evaluation, or use
`--unknown-training-budget` when it cannot be established. Original checkpoints
do not contain optimizer state for exact resumption. The wrapper uses headless
local GPU simulation and creates a compatibility copy of the upstream code.

## Analyze and test

```bash
.venv3/bin/python scripts/analyze.py outputs/walk-seed1/evaluation.json \
  outputs/original-walk-seed1/evaluation.json --output outputs/analysis
```

Analysis runs on CPU, recomputes episode metrics, checks stored statistics,
and writes JSON, CSV, and plots. Error bars are episode SD, not uncertainty
across independently trained policies. Walking failure includes both falls and
excessive retreat. Unequal budgets support descriptive comparisons only. For
matched comparisons with three or more paired training seeds, use
`scripts/compare.py --baseline FILES... --candidate FILES...`.

CPU-only development needs no simulator or GPU:
`PYTHON=python3.12 bash scripts/setup_dev.sh`. Run tests again with
`CUDA_VISIBLE_DEVICES= .venv-dev/bin/python -m pytest -q`.

## Source and attribution

`src/` contains learning, task, and simulator code; `scripts/` contains local
setup/run tools; `configs/` contains the two reproduction configs. Downloaded
code/data, environments, results, trained policies, reports, logs, and local
archives remain gitignored. Project code was written with AI assistance.

The official CompositeMotion learner, humanoid assets, and motion reader are
reused; walking clips originate from LAFAN1 and juggling from FreeMoCap.
Isaac Lab supplies the simulation framework. Preserve upstream licenses and
dataset attribution; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
