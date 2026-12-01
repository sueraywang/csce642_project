#!/usr/bin/env python3
"""Print or execute the planned seed-controlled ablations."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--output", type=Path, default=Path("outputs/experiments"))
    args = p.parse_args()
    jobs = [("walk", "snap", "fixed")]
    jobs += [("juggle_walk", catch, agg) for catch in ("snap", "velocity", "contact") for agg in ("fixed", "add")]
    matrix = []
    for task, catch, agg in jobs:
        for seed in args.seeds:
            directory = args.output/f"{task}-{catch}-{agg}"/f"seed-{seed}"
            train = [sys.executable, "scripts/train.py", "--task", task, "--catch-mode", catch,
                     "--aggregation", agg, "--seed", str(seed), "--iterations", str(args.iterations),
                     "--num-envs", str(args.num_envs), "--output", str(directory)]
            evaluate = [sys.executable, "scripts/evaluate.py", str(directory/"checkpoint.pt"),
                        "--output", str(directory/"evaluation.json"), "--seed", "1001"]
            matrix.append({"task": task, "catch": catch, "aggregation": agg, "seed": seed,
                           "transition_budget": args.iterations*8*args.num_envs,
                           "train": train, "evaluate": evaluate})
            print(shlex.join(train))
            print(shlex.join(evaluate))
            if args.execute:
                subprocess.run(train, check=True)
                subprocess.run(evaluate, check=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"matrix.json").write_text(json.dumps(matrix, indent=2)+"\n")


if __name__ == "__main__":
    main()
