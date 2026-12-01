#!/usr/bin/env python3
"""Summarize durable experiment status without loading either simulator."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", type=Path,
                        default=[Path("outputs/study-pilot"), Path("outputs/study-full")])
    args = parser.parse_args()
    for directory in args.studies:
        path = directory/"status.json"
        if not path.exists():
            print(f"{directory}: not started")
            continue
        state = json.loads(path.read_text())
        print(f"{directory}: {state['state']} | {len(state['completed'])}/{len(state['jobs'])} runs complete")
        active = state.get("active")
        if active:
            print(f"  {active['task']} / {active['method']} / seed {active['seed']} / {active['stage']}")
            job = state["jobs"][active["index"]]
            run = Path(job["run"])
            if active["method"] == "port" and (run/"metrics.jsonl").exists():
                row = json.loads((run/"metrics.jsonl").read_text().splitlines()[-1])
                print(f"  update {row['iteration']:,}/{job['iterations']:,}; {row['steps']:,} transitions")
            elif active["method"] == "original":
                log = directory/"logs"/f"{active['task']}-original-seed{active['seed']}-train.log"
                if log.exists():
                    epochs = re.findall(r"Epoch: (\d+)", log.read_text(errors="replace"))
                    if epochs:
                        print(f"  last logged update {int(epochs[-1]):,}/{job['iterations']:,}")
        if state.get("waiting_for"):
            print("  prerequisite: "+state["waiting_for"])
        if state.get("error"):
            print("  "+state["error"])


if __name__ == "__main__":
    main()
