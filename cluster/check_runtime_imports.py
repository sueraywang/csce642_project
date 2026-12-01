#!/usr/bin/env python3
"""Exercise runtime imports/logging without creating a simulator or using a GPU."""
import argparse
import os
from pathlib import Path
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("method", choices=["legacy", "port"])
args = p.parse_args()
# This check is safe in CPU allocations, including on the developer machine.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = Path(__file__).resolve().parents[1]
if args.method == "port":
    resource = root/"third_party/IsaacLab3/apps/isaaclab.python.kit"
    if not resource.is_file():
        raise SystemExit("Missing Isaac Lab apps resource; transfer the current code update")
    from composite_motion.ov_backend import OvBackend
    from composite_motion.trainer import Trainer
else:
    import six
from torch.utils.tensorboard import SummaryWriter
with tempfile.TemporaryDirectory(prefix="composite-import-check-") as directory:
    with SummaryWriter(directory) as writer:
        writer.add_scalar("runtime_check", 1, 0)
        writer.flush()
    if not list(Path(directory).glob("events.out.tfevents.*")):
        raise RuntimeError("TensorBoard did not write an event file")
print(args.method + ": CPU imports and TensorBoard logging passed", flush=True)
