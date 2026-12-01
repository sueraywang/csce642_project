# Grace setup with prebuilt Python containers

This is the setup path for the verified Grace environment: RHEL 8.10,
host glibc 2.28, host Python 3.6.8, Singularity, and an A100 node with NVIDIA
driver 580.196.07. The host driver meets the CUDA 13 minimum. The Python 3.12
container and project bind mount were verified on the cluster.

Use the official full Python images already downloaded to
`cluster/images/port.sif` (Python 3.12 Bookworm) and
`cluster/images/legacy.sif` (Python 3.8 Bullseye).
Unlike the custom recipes, these images do not have project packages installed.
The setup below installs into writable scratch directories with no sudo,
fakeroot, host Python changes, or local GPU training.

## Install on the allocated CPU node

After copying the current code update into the project:

```bash
cd "$SCRATCH/csce642_project"
module load WebProxy
bash cluster/setup_base_runtime.sh all
```

Keep the allocated CPU session open. The script performs, in order:

1. Downloads/extracts native library packages from the container's configured
   Debian repositories into `.runtime/native/`, using user-owned APT state.
2. Creates `.venv-cluster-port` inside the project, using container Python 3.12.
3. Installs the pinned maintained stack and the supplied Isaac Lab sources.
4. Checks dependencies and runs CPU tests.
5. Creates `.venv-cluster-legacy` using container Python 3.8, installs the
   pinned original learner dependencies and your supplied Isaac Gym installation.
6. Prepares the isolated compatibility copy of the original source.

The source/data archive and private licensed-runtime archive must already be
extracted into this project. The installer reads only those copies; it does not
need GitHub credentials. Both source and runtime packages keep their licenses.

Proxy settings from `module load WebProxy` are passed through to setup without
printing their values. Package caches and environments live on scratch.
Native packages are extracted without installing anything in the image or host.
Expect substantial Python/CUDA downloads; elapsed setup depends on bandwidth.

Logs are `logs/setup-port.log` and `logs/setup-legacy.log`.
A `.runtime/port.ready` or `.runtime/legacy.ready` marker appears only after
that setup succeeds. Repeating the command skips completed runtimes and retries
an incomplete install. If the CPU session ends, request a new CPU session and
repeat the command. Environment paths inside the container are always under
`/project`; do not use these venv interpreters directly on the host.

The helpers have CPU tests; full dependency installation and GPU execution of
this base-image path still need verification on Grace. Send the first error
and the relevant setup-log tail if an installation step fails.

## Submit after both runtimes are ready

Run this from a Grace login session in the project:

```bash
cp cluster/local.env.example cluster/local.env
# Set CLUSTER_ACCOUNT to your Grace allocation and CLUSTER_GPU=a100.
bash cluster/submit_deadline.sh --dry-run
bash cluster/submit_deadline.sh
```

The existing deadline profile then performs four GPU smoke checks, a CPU timing
check, four full-budget jobs (one seed), and CPU collection/plotting. It blocks
training if the smoke checks or timing estimate fail. Monitor as described in
docs/deadline.md.

`cluster/run_container.sh` selects the scratch-installed Python environment for
all jobs. Its native-library path includes the container-compatible libraries
and Singularity's injected NVIDIA driver libraries. The helper also supports
the previous fully built images when no `.runtime/base-images` marker exists.

For CPU-only diagnosis:

```bash
bash cluster/run_container.sh port -c 'import torch; print(torch.__version__)'
bash cluster/run_container.sh legacy -c 'import torch; print(torch.__version__)'
```

Gym/PhysX validation belongs in the allocated GPU smoke jobs.


If legacy setup fails with a 404 for `libglib2.0-0` on
`deb.debian.org/debian-security`, update the project code and rerun
`bash cluster/setup_base_runtime.sh legacy` in an allocated CPU session.
The installer now uses Debian's archive for Bullseye security packages, with
signature and package hash verification retained. It also removes APT cleanup
hooks that target the read-only container. A completed port environment is
preserved.


For an existing install that reports missing `six` in the original learner or
missing `apps/isaaclab.python.kit` in the port, extract the current
`cluster-code-update.tar.gz`, then run the following in an allocated CPU session:

```bash
module load WebProxy
bash cluster/repair_runtime.sh
```

The repair installs the explicit legacy logging dependency and checks both
runtimes' actual import trees plus writing a TensorBoard event. It preserves
the installed environments. GPU simulation remains covered by the smoke jobs.

Build small updates with
`python3 scripts/package_cluster.py --code-update --output outputs/cluster-code-update.tar.gz`.
Unlike a plain Git archive, this includes the pinned Isaac Lab checkout's
`apps/`, `VERSION`, and license resources required by its Python imports.


Original training and evaluation set `graphics_device=-1` for headless compute
nodes. This follows NVIDIA's no-camera/headless convention and prevents an
unnecessary graphics context. The wrappers enable unbuffered logs and Python
fault handling so a native crash reports its active Python stack. Port startup
also reports its stage and dumps a stack after three minutes of initialization.
These diagnostics do not change training budgets or physics settings.
