#!/usr/bin/env python3
"""Create a source/data archive without local environments or training outputs."""
import argparse
from pathlib import Path
import tarfile
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output", type=Path, default=Path("outputs/cluster-transfer.tar.gz"))
p.add_argument("--code-update", action="store_true",
               help="Package tracked code plus Isaac Lab runtime resources; preserve installed environments")
args = p.parse_args()
root = Path(__file__).resolve().parents[1]
output = args.output.resolve()
output.parent.mkdir(parents=True, exist_ok=True)
items = ["README.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "dependencies.json", "pyproject.toml", "requirements-ovphysx.txt", "constraints-isaac.txt",
         "src", "scripts", "configs", "tests", "docs", "cluster", "data/motions",
         "third_party/CompositeMotion", "third_party/IsaacLab3/source",
         "third_party/IsaacLab3/LICENSE", "third_party/IsaacLab3/apps",
         "third_party/IsaacLab3/VERSION"]
if args.code_update:
    items = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    items = [item for item in items if item]
    items += ["third_party/IsaacLab3/apps", "third_party/IsaacLab3/VERSION",
              "third_party/IsaacLab3/LICENSE"]
skip = {".git", "__pycache__", ".pytest_cache", "pretrained", "images"}
def keep(info):
    if any(part in skip or part.endswith(".egg-info") for part in Path(info.name).parts):
        return None
    if info.name.endswith((".pyc", ".sif")) or info.name == "cluster/local.env":
        return None
    return info
with tarfile.open(output, "w:gz", dereference=True) as archive:
    for item in items:
        path = root/item
        if not path.exists():
            raise SystemExit("Missing required source/data: "+item)
        archive.add(path, arcname=item, filter=keep)
print(str(output), "%.1f MB" % (output.stat().st_size/1e6))
print("Isaac Gym is excluded. Transfer your own licensed installation separately.")
