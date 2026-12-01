#!/usr/bin/env python3
"""Compare all six finished array tasks, optionally enforcing the walking gate."""
import argparse
import json
from pathlib import Path
from composite_motion.comparison import compare

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--root", type=Path, default=Path("outputs/cluster"))
p.add_argument("--stage", choices=["smoke", "full"], default="smoke")
p.add_argument("--task", choices=["walk", "juggle_walk"], default="walk")
p.add_argument("--require-pass", action="store_true")
p.add_argument("--single-seed", action="store_true", help="Explicit exploratory comparison; no seed uncertainty interval")
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()
base = args.root/args.stage/args.task
seeds = [args.seed] if args.single_seed else [1, 2, 3]
baseline = [base/"original"/f"seed-{s}"/"evaluation.json" for s in seeds]
candidate = [base/"port"/f"seed-{s}"/"evaluation.json" for s in seeds]
if args.stage == "full":
    expected = (100000 if args.task == "walk" else 140000)*512*8
    if any(json.loads(path.read_text())["training_steps"] != expected for path in baseline+candidate):
        raise ValueError("Full-budget label requires the complete 512-environment task schedule")
result = compare(baseline, candidate, minimum_seeds=1 if args.single_seed else 3)
result.update(study_phase=args.stage, is_full_budget=args.stage == "full",
              study_design="single_seed_exploratory" if args.single_seed else "three_seed_matched")
(base/"comparison.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
if args.require_pass and not result["passes_point_estimate"]:
    raise SystemExit("Walking milestone missed; review before submitting juggling.")
