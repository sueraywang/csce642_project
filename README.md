# Composite Motion Learning — CSCE 642

Implementation of the supplied proposal and literature review: part-wise
adversarial motion imitation, multi-critic PPO, walking and three-ball juggling,
physical catching, and an experimental ADD-style objective aggregator.

## Share and develop

Start with [CONTRIBUTING.md](CONTRIBUTING.md) for fresh-checkout setup, the
baseline/port work split, branches, result sharing and initial GitHub push.
CPU-only development does not require simulator downloads:

```bash
PYTHON=python3.12 bash scripts/setup_dev.sh
```

Downloaded dependencies and motion data are recreated by the training setup.
Personal allocations belong in ignored `cluster/local.env`; use
`bash cluster/submit.sh smoke walk` to submit with your own settings.

## Working simulator

The primary backend is **Isaac Lab v3.0.0 with standalone OvPhysX**. It performs
GPU PhysX simulation without Omniverse Kit or Vulkan and has been validated on
this machine's RTX 4090 under WSL2. The older Kit adapter is retained as an
experimental option; it is not the backend used for the study.

The real articulation has 28 named PD controls and 15 observed character links.
Its reset positions agree with the reference motion within 0.9 mm in the
four-environment validation. Walking, snap catching, velocity-gated catching,
contact-only catching, and learned aggregation have all completed short GPU
training checks. These checks establish that the code runs; they do not establish
successful learned walking or juggling.

## Run in this workspace

After setup, the maintained stack is installed in `.venv3` (Python 3.12). Commands below
automatically configure process-local WSL CUDA library paths.

```bash
.venv3/bin/python -m pytest -q
.venv3/bin/python scripts/validate_physics.py

.venv3/bin/python scripts/train.py --config configs/walk.json --output outputs/walk-seed1
.venv3/bin/python scripts/evaluate.py outputs/walk-seed1/checkpoint.pt \
  --episodes 100 --seed 1001 --output outputs/walk-seed1/evaluation.json

.venv3/bin/python scripts/train.py --config configs/juggle_walk.json --output outputs/juggle-seed1
.venv3/bin/python scripts/train.py --config configs/juggle_velocity_add.json --output outputs/velocity-add-seed1
.venv3/bin/python scripts/train.py --config configs/juggle_contact_add.json --output outputs/contact-add-seed1
```

At 512 environments, measured walking updates take about 0.9 seconds after
batching contact sensors. A 100,000-update walking run therefore takes roughly
25 hours per seed before evaluation, with runtime varying as contact complexity
changes. A replicated original/port comparison uses three seeds; the deadline
study below uses one seed and remains exploratory. Juggling uses the
140,000-update schedule from the original configuration.

## Two-day core study

For the full-budget, one-seed original/port comparison on both tasks, see
[the deadline profile](docs/deadline.md). It submits four concurrent one-GPU
runs after smoke and timing checks, then collects single-seed comparisons
without claiming training-seed uncertainty. Extensions are excluded.

## Measured Grace results

The core study used training seed 1 and 100 held-out evaluation episodes per
policy (evaluation seed 1001, 500-step limit). Both walking runs completed
100,000 updates. Original juggling completed 140,000; port juggling saved
129,632 updates (92.6% of its requested budget) before interruption near its
48-hour limit. Snap catching and fixed objective weights were used; extensions
were excluded.

| Task / evaluation metric | Original | Port |
|---|---:|---:|
| Walking target reward | 0.7962 | 0.0534 |
| Walking mean episode length | 492.05 | 261.48 |
| Walking fall rate | 2% | 70% |
| Juggling + walking target reward | 0.4226 | 0.1253 |
| Juggling reward | 0.9947 | 0.9219 |
| Juggling + walking mean episode length | 500.00 | 476.86 |
| Juggling + walking fall rate | 0% | 8% |

The matched-budget walking comparison **does not meet the 10% reproduction
criterion**. Juggling results are descriptive because training budgets differ.
The port's recorded snap-mode catch rate is 86.6%; original catch counters were
not instrumented, and this result is not contact-only catching.

After extracting the Grace archive to `outputs/grace-results`, reproduce
checkpoint-hash/episode-metric verification and all figures on CPU:

```bash
CUDA_VISIBLE_DEVICES= .venv3/bin/python scripts/analyze_grace.py \
  --root outputs/grace-results --output outputs/grace-analysis
```

The output contains PNG/SVG figures, CSV source data, summary/validation JSON,
and `figures-and-tables.zip`. Results remain ignored by Git. Learning plots
label original rollout summaries separately from port completed-episode
summaries. Original active episode age is not the same diagnostic as port
completed episode length. One training seed does not estimate seed-to-seed
uncertainty.

## Run on TAMU HPRC

See [the cluster guide](docs/cluster.md) for transfer, separate container recipes,
a short smoke check, and six parallel one-GPU Slurm jobs. The original development machine's full study
was stopped while moving to this workflow. Both runtimes have now run on Grace
A100 nodes. The completed deadline study used prebuilt Python containers and
rootless scratch environments described in [the Grace setup guide](docs/grace-setup.md).

## Installation on another machine

Use Python 3.12 and a CUDA-capable NVIDIA GPU with current drivers. Keep the
standalone environment separate from Isaac Sim and Isaac Gym.

```bash
PYTHON=python3.12 bash scripts/setup_ovphysx.sh
```

The pinned stack is in `requirements-ovphysx.txt`; source dependencies are
downloaded into ignored `third_party/`. CompositeMotion is pinned to revision
`c51d56c795be18463b829079ef941d0aeb58a5e7`. Nine official clips are converted
to safe NPZ archives in `data/motions/`, with a source provenance manifest.
Only the pinned official juggling pickle is loaded offline during preparation;
runtime NPZ loading disables pickle.

The legacy `scripts/setup.sh --isaac` installs the older Kit stack in `.venv`.
On this WSL installation that stack could not initialize Vulkan GPU access.
Use the maintained standalone backend for the validated workflow.

## Research implementation

- 30 Hz actions, four 120 Hz PhysX updates per action, 500-step episodes.
- Four frames of all link positions, orientations and linear/angular velocities
  in a heading-aligned frame. Four target values and 19 juggling values.
  Observation dimensions: 784 for walking, 803 for juggling.
- Five-frame pose-only discriminators: full body for walking; torso-relative
  arms and heading-relative body for juggling.
- Independent critics, per-objective GAE and advantage normalization, weighted
  PPO, hinge losses, interpolated gradient penalty, and optional R1.
- Snap baseline, relative-velocity-gated grip, and contact-only catching with
  cupped palm colliders and measured palm contact. Contact mode never writes
  ball states after reset.
- Experimental ADD-style shortfall discriminator, zero-vector positive samples,
  scalar aggregate reward and an additional scalar critic.
- Explicit USD geometry, inertias and serial hinge axes preserve the original
  humanoid and avoid importer-dependent joint-name changes.

See [implementation notes](docs/implementation.md) for research differences and
limits. This is a reimplementation with MLP history encoders, not a claim of
numerical equivalence to the original GRU/PopArt architecture.

## Checkpoints and incremental learning

```bash
.venv3/bin/python scripts/train.py --resume outputs/walk-seed1/checkpoint.pt \
  --iterations 110000 --output outputs/walk-seed1

.venv3/bin/python scripts/train.py --config configs/juggle_walk.json \
  --initialize outputs/walk-seed1/checkpoint.pt --output outputs/incremental-juggle

.venv3/bin/python -m tensorboard.main --logdir outputs
```

Resume restores learner, optimizers, normalizers, RNG and counters; physics starts
new episodes because solver internals are not serialized. Incremental
initialization copies compatible actor inputs and statistics and zeros new
juggling inputs. Critics and reward models start afresh.

## Matched baseline study

The separate `.venv-legacy` environment runs Isaac Gym Preview 4 / PyTorch 1.12.
`scripts/prepare_legacy.py` creates an isolated reference copy with two
version-compatibility edits: the no-grad decorator call and int64 tensor indices.
It records original/patched hashes. The runtime also preloads CUDA 11.8 NVRTC
so PyTorch 1.12's runtime compiler supports the RTX 4090. The original checkout
and existing conda environment remain unchanged.

```bash
# Short pipeline/reproducibility pilot, clearly labeled as unconverged:
.venv3/bin/python scripts/run_study.py --phase pilot --tasks walk \
  --pilot-iterations 100 --output outputs/study-pilot

# Full proposal budget, three matched seeds, one GPU job at a time:
.venv3/bin/python scripts/run_study.py --phase full --tasks walk \
  --output outputs/study-full-walk

# Repeat the milestone for Juggling+Walk:
.venv3/bin/python scripts/run_study.py --phase full --tasks juggle_walk \
  --output outputs/study-full-juggle
```

The local full-study controller has been stopped while preparing
cluster execution. Its partial original checkpoint is preserved. When the
controller is used for both tasks, it evaluates the full walking milestone
before starting Juggling+Walk and stops for review if the 10% criterion is missed.

```bash
.venv3/bin/python scripts/study_status.py
# To request a graceful stop of the long study:
.venv3/bin/python scripts/stop_study.py outputs/study-full
```

The controller writes `status.json`, per-job logs, measured transition budgets,
checkpoints, episode-level evaluation records and a final comparison.
A pilot comparison is not evidence of convergence or successful reproduction.
Full studies take days; only completed, budget-verified evaluations enter the
comparison.

For individual original runs:

```bash
.venv-legacy/bin/python scripts/train_original.py --task walk --seed 1 \
  --iterations 100000 --output outputs/original-seed1
.venv-legacy/bin/python scripts/evaluate_original.py --task walk \
  --checkpoint outputs/original-seed1/ckpt-100000 --training-seed 1 \
  --training-steps 409600000 --output outputs/original-seed1/evaluation.json
```

Do not invent training budget/seed provenance for upstream pretrained policies.

## Comparisons and ablations

```bash
.venv3/bin/python scripts/compare.py \
  --baseline outputs/study-full-walk/walk/original/seed-{1,2,3}/evaluation.json \
  --candidate outputs/study-full-walk/walk/port/seed-{1,2,3}/evaluation.json

# Generate the fixed/ADD x snap/velocity/contact experiment matrix:
.venv3/bin/python scripts/experiments.py
# Execute those long jobs when the baseline milestone has been assessed:
.venv3/bin/python scripts/experiments.py --execute
```

The comparison requires at least three identical training seeds, measured and
matching transition budgets, task, catch mode, evaluation seed, episode count,
and horizon. It checks the proposal's 10% point-estimate target for target reward
and episode length and reports paired bootstrap intervals over seeds. This is
not a statistical equivalence test. Retain failures and compare juggling reward,
actual catches, attempts, throws and fall frequency for the stretch experiments.

## Test-only fixture

```bash
.venv3/bin/python scripts/train.py --backend fixture --device cpu --num-envs 8 \
  --iterations 2 --output outputs/fixture-check
```

Fixture runs carry `is_physics: false`; they are excluded from physics
comparisons and research plots. Only load trusted PyTorch checkpoints.

## Dependency terms

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Downloaded simulators,
source dependencies, prepared motion data and results are excluded from Git.

## Attribution

[CompositeMotion](https://github.com/xupei0610/CompositeMotion), Xu et al.,
SIGGRAPH 2023, MIT licensed, supplies the original model and motion data.
Walking clips originate from Ubisoft LAFAN1 and juggling from FreeMoCap; retain
their dataset terms. Training/environment code here is newly implemented.

[Isaac Lab](https://github.com/isaac-sim/IsaacLab) is BSD-3-Clause.
[Standalone PhysX documentation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/physics-backends/ovphysx.html)
describes the maintained simulation route. PPO/GAE follow Schulman et al.;
the aggregator is an adaptation inspired by Zhang et al.'s ADD, not an unchanged
implementation of that paper.
