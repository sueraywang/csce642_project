# Delta run: port, walking, training seed 2

Independent second seed for the Isaac Lab port, run on NCSA Delta because
Grace time was not available. Same code and budget as the Grace seed 1 run.

| Item | Value |
|---|---|
| Code | commit `c2e073c` (array index 3: port, walk, seed 2) |
| Hardware | 1× NVIDIA A40 (Delta `gpuA40x4`), driver 595.71.05 |
| Software | Apptainer (`python:3.12-bookworm` base), torch 2.11.0+cu130, Isaac Lab 3.0.0 / OvPhysX 0.6.4 |
| Training | 100,000 PPO updates, 512 envs × horizon 8 = 409,600,000 steps, ~22 h |
| Evaluation | 100 episodes, evaluation seed 1001, 32 envs |

## 100-episode evaluation (mean ± std)

| Metric | Port seed 2 (Delta) |
|---|---|
| Target reward | 0.101 ± 0.110 |
| Target success | 0.003 ± 0.014 |
| Episode length | 280.6 ± 184.8 |
| Fall rate | 0.68 |

Consistent with the Grace port seed 1 result (fall rate 0.70, target reward 0.053):
the port does not learn to walk. Training curves: `walk_seed2_curves.png`
(1000-update moving average). The training fall rate drops to about 0.57 within
2k updates and stays flat; target reward slowly rises from 0.06 to 0.13.
The logged `reward/body_style` sits near −1.0 and its mean dips slightly
below −1. This is expected, not a bug: the per-step style reward is clipped to
[−1, 1] (`networks.py`), but on failure steps the trainer replaces every reward
component with the −25 terminal reward (`trainer.py`) before logging, which
pulls the mean under −1.

## Files (`full/walk/port/seed-2/`)

`checkpoint.pt` (final weights, optimizers, RNG), `evaluation.json`,
`metadata.json`, `config.json`, `status.json`, `metrics.jsonl.gz` (per-update
metrics, gzip), `training.log.gz` (Slurm log; the Delta work path is replaced by `<delta-work>`).

Note: `scripts/analyze_grace.py` currently requires `training_seed == 1`, so it
rejects this run's `evaluation.json` as is.
