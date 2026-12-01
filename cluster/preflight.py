#!/usr/bin/env python3
"""Fast GPU/runtime check inside the allocated container; Python 3.8 compatible."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
p = argparse.ArgumentParser()
p.add_argument("method", choices=["legacy", "port"])
args = p.parse_args()
from runtime import bootstrap
bootstrap(legacy=args.method == "legacy")
driver = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True)
print(driver, flush=True)
if args.method == "port":
    version = driver.splitlines()[0].split(",")[-1].strip()
    if int(version.split(".")[0]) < 580:
        raise SystemExit("Pinned CUDA 13 stack requires driver >=580. Ask HPRC for a supported node/runtime; a container cannot upgrade the host driver.")
    try:
        ctypes.CDLL("libcuda.so")
    except OSError as error:
        raise SystemExit("OvPhysX needs libcuda.so in the --nv library path: "+str(error))
else:
    import isaacgym
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device exposed to this job")
x = torch.randn(64, 64, device="cuda")
(x @ x).sum().item()
print("Torch", torch.__version__, "CUDA", torch.version.cuda, "device", torch.cuda.get_device_name(), flush=True)
for path in ["data/motions/manifest.json", "third_party/CompositeMotion/assets/humanoid.xml"]:
    if not Path(path).exists():
        raise SystemExit("Missing transferred project data: "+path)
# Verify the real import tree, including resources/logging absent in bare bases.
if args.method == "port":
    from composite_motion.ov_backend import OvBackend
from torch.utils.tensorboard import SummaryWriter
print("Preflight passed; the smoke run will check simulation and training.", flush=True)
