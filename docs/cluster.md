# Running on TAMU HPRC

For Grace RHEL 8 with the downloaded official Python base images, use
[the scratch-environment setup](grace-setup.md). It avoids custom image builds.

The six walking runs (original/port × seeds 1, 2, 3) are independent. Submit
them as a Slurm job array, one NVIDIA GPU per run. With all six scheduled at
once, elapsed training approaches the longest individual run rather than the
sum of six runs. Locally, a port walking run is about 25 hours; cluster hardware,
shared CPU performance and queue time determine the actual result. An A100 or
H100 is not guaranteed to beat an RTX 4090 on this workload. Benchmark first.
The code does not distribute one training run across multiple GPUs.

Grace's documented GPU request is `--gres=gpu:a100:1`; ACES documents
`--gres=gpu:h100:1`. A100 is the more conservative first target for the old
Isaac Gym baseline. H100 must pass the original-runtime smoke check too.
Use x86_64 NVIDIA nodes, not Intel PVC, IPU, or ARM Grace-Hopper nodes.
Current site policies and your allocation control concurrency and walltime.

Official references, checked 2026-11-30:

- [Grace access](https://hprc.tamu.edu/kb/User-Guides/Grace/Access/)
- [Grace Slurm jobs](https://hprc.tamu.edu/kb/User-Guides/Grace/Batch/)
- [ACES access](https://hprc.tamu.edu/kb/User-Guides/ACES/Access/)
- [ACES Slurm jobs](https://hprc.tamu.edu/kb/User-Guides/ACES/Batch/)
- [HPRC containers](https://hprc.tamu.edu/kb/Software/Singularity/)
- [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

## Allocation budget and the next check

[HPRC AMS](https://hprc.tamu.edu/kb/User-Guides/AMS/) lists an A100 surcharge
of 72 SUs per GPU-hour, plus effective CPU charges. With four effective CPU
cores, the estimate is 76 SUs per job-hour. Memory requests can increase the
effective CPU count. On Grace run `maxconfig -f cluster/job.sbatch` to obtain
the actual job estimate, and check whether its output accounts for all six
array tasks. AMS reserves units against requested walltime before submission;
after completion it charges actual usage.

- Six walking runs at an assumed 25 hours each: approximately 11,400 SUs.
- Six runs each reaching the new 40-hour limit: approximately 18,240 SUs.
- The earlier 48-hour limit would allow approximately 21,888 SUs across six
  jobs, exceeding a 20,000-SU allocation; it has been reduced to 40 hours.
- Walking plus juggling at the same throughput (25 and 35 hours per run,
  respectively) would be approximately 27,360 SUs. Budget juggling after the
  walking milestone and measured cluster timings; the current allocation may
  not cover both full stages. Building images and evaluation add usage too.

Parallel execution reduces elapsed time, not total service units. These are
planning estimates, not a verified cluster charge quote or runtime guarantee.

Before building images, obtain a GPU driver report on a compute node:

```bash
# On the Grace login node:
myproject -l
srun --account=YOUR_ALLOCATION --partition=gpu --gres=gpu:a100:1 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=8G --time=00:10:00 --pty bash -i
# After the GPU allocation starts:
nvidia-smi
exit
```

The pinned runtime requires driver >=580. If the selected node has an older
driver, record its version before choosing a different validated runtime or
asking HPRC for a compatible node. No long training job has been submitted.

## 1. Access and transfer

Each collaborator supplies their own allocation in ignored local settings.
Copy `cluster/local.env.example` to `cluster/local.env`, set `CLUSTER_ACCOUNT`
and `CLUSTER_GPU`, and confirm the account appears under `myproject -l`.
For Grace, follow the access guide and connect using your NetID:

```bash
ssh NETID@grace.hprc.tamu.edu
echo "$SCRATCH"
mkdir -p "$SCRATCH/composite-motion"
```

ACES uses the access guide's account/key setup; do not assume a Grace account
automatically grants ACES access.

A clean source/data bundle is generated locally with:

```bash
.venv3/bin/python scripts/package_cluster.py
```

From your **local WSL terminal**, substitute the scratch path printed above:

```bash
scp outputs/cluster-transfer.tar.gz NETID@grace.hprc.tamu.edu:/ACTUAL/SCRATCH/PATH/composite-motion/
scp -r /PATH/TO/isaacgym NETID@grace.hprc.tamu.edu:/ACTUAL/SCRATCH/PATH/composite-motion/
```

The second command transfers your already obtained Isaac Gym Preview 4
installation. It is excluded from the bundle and container images. Keep this
within your own account and its applicable license terms.

Back on the cluster:

```bash
cd "$SCRATCH/composite-motion"
tar -xzf cluster-transfer.tar.gz
mkdir -p third_party logs cluster/images outputs/validation
mv isaacgym third_party/isaacgym
python3 scripts/prepare_legacy.py
gpuavail
maxconfig -f cluster/job.sbatch
```

The code-only GitHub checkout does not include source dependencies or motion
archives. Run the setup in CONTRIBUTING.md before building images, or transfer
a prepared bundle created on a machine that already completed that setup.

Use the site's available Python module if `python3` is unavailable. Preparation
only copies small Python files and creates links; it does not run simulation.

Do not copy the local virtual environments, WSL CUDA libraries or partial
training output as a fresh full-budget run. The stopped original run cannot
resume its optimizer state. Its existing checkpoint remains in the local study.

## 2. Build the two runtime images once

The standalone backend needs neither a display nor RTX rendering. Containers
supply the user-space libraries and distinct Python versions:

- `cluster/port.def`: Python 3.12, pinned standalone Isaac Lab/OvPhysX stack.
- `cluster/legacy.def`: Python 3.8, Torch 1.12.1; your bound Isaac Gym installation.

The pinned port stack uses **CUDA 13 and requires NVIDIA driver >=580**.
Containers cannot upgrade the cluster host driver. The preflight fails clearly
if it is older. Ask HPRC which NVIDIA nodes support this stack before spending
time building; adapting to an older CUDA stack would require a separate
validated dependency set.

HPRC requires container pulls/builds to run on compute nodes, not login nodes.
Its guide says Grace cannot build custom images; build on another supported
Linux host or a rootless-build-capable ACES/FASTER compute node, then transfer
the SIF files to Grace. Site documentation has inconsistent OS descriptions,
so follow HPRC's current guidance for your node. On a host with configured
Apptainer rootless building, run these from the extracted project directory:

```bash
# On an allocated build compute node, if applicable:
module load WebProxy
export APPTAINER_CACHEDIR="${TMPDIR:-/tmp}/composite-apptainer-cache"
export APPTAINER_TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$APPTAINER_CACHEDIR" cluster/images
apptainer build --fakeroot cluster/images/port.sif cluster/port.def
apptainer build --fakeroot cluster/images/legacy.sif cluster/legacy.def
```

The recipes install compiler/system packages and therefore need a working
fakeroot configuration; they are not plain unprivileged pip installs.
On a personal Linux host configured for privileged builds, use
`sudo apptainer build ...` instead. Use `singularity` in place of `apptainer`
where that is the available runtime. Leave enough build disk space for the
CUDA/PyTorch dependencies (tens of GB). Images can be reused across all seeds.

Image build and execution on TAMU are **not yet verified**. This workspace has
no Apptainer runtime or TAMU login session. The source launcher is tested locally;
the cluster smoke jobs are the required end-to-end check of these recipes.

## 3. Submit a short smoke test first

Run all submission commands from the extracted project root. The commands below use your own allocation
`YOUR_ALLOCATION`. Load the site's container
module first if `singularity` or `apptainer` is not on PATH.

```bash
# Grace: one original and one port job, 100 updates each.
sbatch --account=YOUR_ALLOCATION --gres=gpu:a100:1 \
  --array=0-1%2 --time=00:30:00 cluster/job.sbatch smoke walk

# On ACES, use --gres=gpu:h100:1 instead.
squeue -u "$USER"
```

Each task first checks the GPU driver, exposed CUDA device, runtime import and
motion files, then trains and evaluates. Inspect both logs in `logs/` and these
status files:

```bash
cat outputs/cluster/smoke/walk/{original,port}/seed-1-status.json
```

Both must say `"state": "complete"`. The smoke output is separate from the full
study and is not a convergence result. To benchmark, use the elapsed time between
training start and completion and inspect the training log's update timing.
The 30-minute request is a smoke-test allowance, not an estimate for the full run.

## 4. Run the six walking experiments concurrently

```bash
sbatch --account=YOUR_ALLOCATION --gres=gpu:a100:1 \
  --array=0-5%6 cluster/job.sbatch full walk
```

Each task requests one GPU, four CPU cores, 32 GB RAM and up to 40 hours.
These are starting requests; adjust the time limit using measured smoke throughput
and `maxconfig`. If your allocation permits only two simultaneous GPUs, use
`--array=0-5%2`. Queue time and allocation availability can dominate elapsed time.

| Array index | Implementation | Training seed |
| --- | --- | --- |
| 0 | Original | 1 |
| 1 | Port | 1 |
| 2 | Original | 2 |
| 3 | Port | 2 |
| 4 | Original | 3 |
| 5 | Port | 3 |

Walking retains 100,000 updates × 512 environments × 8 steps = 409,600,000
transitions per method/seed. Every evaluation uses 100 episodes and seed 1001.
Separate output and USD/compiler caches prevent collisions between array tasks.

Monitor and stop:

```bash
squeue -u "$USER"
tail -f logs/composite-motion-ARRAYJOBID_1.log
scancel ARRAYJOBID
```

The scheduler warning requests a graceful checkpoint. The port can resume from
its saved learner checkpoint on resubmission. The original upstream learner saves
model weights only: an interrupted original run cannot fairly resume optimizer
state. Preserve that partial run and choose a fresh output root in the launcher
before repeating it. Completed evaluations are verified and skipped.

## 5. Collect results and enforce the walking milestone

After all six walking tasks complete, run collection on an allocated compute
node with the port image (it needs CPU only):

```bash
singularity exec --cleanenv --bind "$PWD:/project" --pwd /project \
  cluster/images/port.sif python cluster/collect.py --stage full --task walk --require-pass
```

The image sets `PYTHONPATH=/project/src`. Substitute `apptainer` where needed.
Collection writes `outputs/cluster/full/walk/comparison.json`; it verifies
matched seeds and transition budgets. If the 10% milestone is missed, inspect
the learning curves and implementation differences before spending on juggling.

Only after that gate passes, submit the 140,000-update juggling schedule:

```bash
sbatch --account=YOUR_ALLOCATION --gres=gpu:a100:1 \
  --array=0-5%6 cluster/job.sbatch full juggle_walk
```

The default 40-hour limit may need increasing based on observed throughput.
Check the remaining SU balance before increasing it or submitting juggling.
Collect with `--task juggle_walk` afterward. Copy `outputs/cluster` and `logs`
back to your own machine for analysis and retain an extra checkpoint copy;
scratch storage is not a backup.
