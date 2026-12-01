#!/usr/bin/env python3
"""Fetch pinned public source dependencies; leave existing modified checkouts alone."""
import argparse
import json
from pathlib import Path
import subprocess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=["CompositeMotion", "IsaacLab3"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/"dependencies.json").read_text())
    for name, entry in manifest.items():
        if args.only and name not in args.only:
            continue
        destination = root/entry["directory"]
        revision = entry["revision"]
        if destination.exists():
            if not (destination/".git").exists():
                raise SystemExit(f"{destination} is not a Git checkout; preserve it and select a fresh destination")
            head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
            if head != revision:
                raise SystemExit(f"{name} is at {head}, expected {revision}; existing checkout was not changed")
            print(f"{name}: verified {revision}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", entry["url"], str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", revision], check=True)
        print(f"{name}: fetched {revision}")

if __name__ == "__main__":
    main()
