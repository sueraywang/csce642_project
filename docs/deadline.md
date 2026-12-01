# Two-day core study: one full-budget seed

This profile keeps the complete task schedules and trains both implementations.
It excludes velocity catching, contact-only catching and ADD experiments.
Seed 1 is used for original walking, port walking, original juggling + walking,
and port juggling + walking. No local GPU training is required.

This is an exploratory single-seed study. It can provide measured comparisons
for these runs, but cannot estimate variability across training seeds or
establish a robust reproduction claim. Successful juggling and the 10% point
target are not guaranteed by a time budget.

## Compute and deadline

| Task | Runs | Updates per run | Assumed hours per run | Requested limit |
| --- | --- | --- | --- | --- |
| Walking | Original + port | 100,000 | ~25 | 36 hours |
| Juggling + walking | Original + port | 140,000 | ~35 | 40 hours |

Each run uses 512 environments, horizon 8, snap catching and fixed aggregation.
Training steps per implementation are 409,600,000 for walking and 573,440,000
for juggling. Evaluation uses 100 episodes, evaluation seed 1001 and 32
environments. Both tasks start together; the earlier walking-before-juggling
gate is deliberately replaced for this deadline profile. Neither task depends
on a trained walking checkpoint.

Estimated training is 120 GPU-hours. At a conservative planning rate of
80 SUs per GPU-hour, that is ~9,600 SUs. Requested full-job limits reserve up
to 152 GPU-hours, approximately 12,160 SUs at that rate, plus up to 160 SUs for
four half-hour smoke slots and a small CPU charge for analysis. The actual
effective-core charge must be checked on Grace.

[HPRC AMS](https://hprc.tamu.edu/kb/User-Guides/AMS/) lists the Grace A100
surcharge at 72 SUs/hour plus CPU charges and explains the reservation of
requested job time. Confirm the current quote with
`maxconfig -f cluster/job.sbatch`; its default six-run array differs from this
profile, so account for the four jobs and time limits above. Check your live
balance and pending charges with `myproject`.

Four simultaneous GPUs imply around 35 hours of training at the assumed
throughput. This leaves about 13 of the 48 hours for setup, queues, evaluation
and reporting. A smaller number of available GPUs or slower throughput can
break the deadline. The cluster runtime, images and throughput have not yet
been validated on Grace.

## Start with the actual Grace GPU driver

Use the Grace allocation, rather than a FASTER account:

```bash
ssh NETID@grace.hprc.tamu.edu
myproject -l
gpuavail
srun --account=YOUR_ALLOCATION --partition=gpu --gres=gpu:a100:1   --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:05:00 nvidia-smi
```

The pinned CUDA 13 stack currently requires driver >=580. Obtain this output
before building large images. The GPU allocation may have to wait in a queue;
a login-node driver report does not establish GPU-node compatibility.

For the verified Grace host and prebuilt Python images, follow
[the Grace setup guide](grace-setup.md). The general docs/cluster.md also describes
source/data transfer, your own Isaac Gym installation and custom runtime images. The existing developer machine can
prepare the transfer archive using CPU only. Never copy your private SSH key
to the cluster to clone the repository; the transfer archive avoids needing
GitHub authentication on Grace.

## Submit the four-run plan once prerequisites work

On the Grace login node, from the prepared project directory:

```bash
cp cluster/local.env.example cluster/local.env
# Set CLUSTER_ACCOUNT to your Grace allocation; leave CLUSTER_GPU=a100.
bash cluster/submit_deadline.sh --dry-run
bash cluster/submit_deadline.sh
```

The script submits:

1. Walking smoke array: original and port, 100 updates each.
2. Juggling smoke array: original and port, 100 updates each.
3. A CPU timing check after both smoke arrays succeed.
4. Two walking and two juggling full-budget jobs after the timing check passes.
5. A CPU collection/plotting job after all training and evaluations finish.

The timing check ignores the first ten updates and extrapolates from the last
steady timing samples, with 30 minutes added for startup/evaluation. It blocks
the long jobs if they exceed their requested time limits. This short benchmark
does not guarantee later performance as the learned motions change.

The profile uses array indices 0 and 1 (seed 1, original and port). It does not
require help from a collaborator. The shell file reads ignored local account
settings; no personal allocation is committed.

Do not submit it a second time while the first set is pending/running. Job IDs
are recorded as soon as submission succeeds in
`outputs/cluster/deadline-job-ids.txt`. If a smoke or timing job fails, dependent
jobs remain pending and may reserve SUs. Inspect the failure and cancel those
blocked jobs before retrying. The original learner cannot resume optimizer
state after interruption; retain partial runs and use a fresh output path
when repeating them.

## Monitor and finish

```bash
squeue -u "$USER"
myproject -p YOUR_ALLOCATION
cat outputs/cluster/deadline-estimate.json
tail -f logs/composite-motion-ARRAY_ID_1.log
```

The timing JSON appears after all smoke checks and the timing job complete.
Inspect it early and leave the remaining hours for analysis and the write-up.
No monitoring automation is installed by this profile.

Final artifacts are under `outputs/cluster/full/`:

- Per-method checkpoints, metadata and 100-episode evaluations.
- `walk/comparison.json` and `walk/comparison.png`.
- `juggle_walk/comparison.json` and `juggle_walk/comparison.png`.

The JSON records `n_training_seeds: 1` and does not invent a seed-level confidence
interval. Full-budget labels are checked against the complete training-step
counts. Preserve failed or missed-target results and describe them honestly.
Copy the results out of scratch storage after completion.


## Continue after mixed smoke retries

Use `cluster/continue_deadline.py` on the login node (host Python 3.6+).
It verifies all four saved smoke status/evaluation records, so successful
completed array tasks do not need to remain in Slurm's memory. It reads the
existing full port walking job ID from
`outputs/cluster/port-walk-full-job-id.txt`, checks that the job is still queued
or has a verified full result, and submits only missing full runs.

```bash
python3 cluster/continue_deadline.py --account YOUR_ALLOCATION   --original-walk-smoke ORIGINAL_WALK_ID   --original-juggle-smoke ORIGINAL_JUGGLE_ID   --port-walk-smoke PORT_WALK_ID   --port-juggle-smoke PORT_JUGGLE_ID
```

These arguments identify the actual log files for each successful smoke run.
The command retains 36-hour walking requests and uses 48-hour juggling requests
for this recovery path. The measured port juggling throughput of about
1.19 seconds/update projects to 46.3 training hours plus the 30-minute allowance,
so the earlier 40-hour request is insufficient. A 48-hour request has little
margin; throughput and queues can still prevent completion within two days.
Training schedules remain 100,000 walking and 140,000 juggling updates, with
512 environments and one seed.

Each remaining run must fit its requested limit before submission. Fitting
runs can be submitted even when another run exceeds its limit; collection is
queued only when all four full runs are accounted for. The JSON ledger
`outputs/cluster/continuation.json` makes repeated invocations reuse submitted
jobs. The measured estimates go to
`outputs/cluster/deadline-estimate.json`.
If a prior submission's result is uncertain or an untracked full output exists,
the command stops for inspection rather than risking a duplicate original run.

The combined full-job requests for this recovery profile are up to 168 GPU-hours
(approximately 13,440 SUs at the conservative planning rate), plus smoke/setup
costs. Actual charging follows HPRC's effective-core and GPU policy; check the
live allocation balance with `myproject`.


## Finish at the existing cutoff without extending training

The deadline-first option leaves all four current jobs and their time limits
unchanged. It adds no training after cutoff. Copy the current code update to
Grace, then run on the login node:

```bash
python3 cluster/submit_cutoff.py --dry-run
python3 cluster/submit_cutoff.py
```

The command reads the four training IDs from the existing continuation ledger.
An evaluation-only GPU job uses `afterany` dependencies, so it runs even if
a training job times out. Once that job is queued, pending earlier collection
and recorded port recovery jobs are cancelled; current training jobs are
untouched. Repeated invocation reuses the finalizer recorded in
`outputs/cluster/cutoff-finalizer.json`.

Finalization reuses valid 100-episode evaluations when present, otherwise
evaluates the latest saved checkpoint. It never resumes training. The port
checkpoint records its exact update/transition count. A named completed
original checkpoint records its budget through its filename; an interrupted
original `ckpt` has no saved epoch. Its budget remains uncertain, with a
conservative interval inferred from the existing 10-update log and 50-update
save cadence where possible. No exact count is invented.

Results and plots are written separately under
`outputs/cluster/deadline-results/walk/` and
`outputs/cluster/deadline-results/juggle_walk/`. A completed full-budget
pair can retain the usual comparison. Different or uncertain budgets receive
a descriptive comparison, with `matched_budget=false` and no pass/fail
reproduction claim. All outputs remain explicitly single-seed.

The finalizer requests one A100 for at most one hour to perform evaluation and
plotting. This is additional evaluation time after the training jobs end,
rather than more training time. Check its log
`logs/composite-finalize-JOB_ID.log` after it starts.
