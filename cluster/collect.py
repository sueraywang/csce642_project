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
args = p.parse_args()
base = args.root/args.stage/args.task
result = compare([base/"original"/f"seed-{s}"/"evaluation.json" for s in (1, 2, 3)],
                 [base/"port"/f"seed-{s}"/"evaluation.json" for s in (1, 2, 3)])
result.update(study_phase=args.stage, is_full_budget=args.stage == "full")
(base/"comparison.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
if args.require_pass and not result["passes_point_estimate"]:
    raise SystemExit("Walking milestone missed; review before submitting juggling.")
