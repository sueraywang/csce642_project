#!/usr/bin/env python3
"""Report available deadline evaluations without asserting unmatched budgets match."""
import json
from pathlib import Path
from composite_motion.comparison import compare

base = Path("outputs/cluster/deadline-results")
missing = []
for task in ("walk", "juggle_walk"):
    paths = [base/task/method/"seed-1/evaluation.json" for method in ("original", "port")]
    if not all(path.is_file() for path in paths):
        missing.append(task)
        continue
    rows = [json.loads(path.read_text()) for path in paths]
    if any(row.get("is_physics") is not True or row.get("task") != task or row.get("training_seed") != 1
           or row.get("catch_mode") != "snap" or row.get("aggregation") != "fixed"
           or row.get("evaluation_seed") != 1001 or row.get("episode_budget") != 500
           or len(row.get("episodes", [])) != 100 for row in rows):
        raise ValueError("Deadline evaluations do not match the physics evaluation protocol")
    exact_steps = [row.get("training_steps") for row in rows]
    matched = exact_steps[0] is not None and exact_steps[0] == exact_steps[1]
    full = all(row.get("is_full_budget") is True for row in rows)
    if matched:
        result = compare(paths[:1], paths[1:], minimum_seeds=1)
    else:
        result = dict(seeds=[1], n_training_seeds=1, matched_budget=False,
                      uncertainty="not_estimated_single_seed", passes_point_estimate=None, metrics={},
                      limitation="Different or uncertain training budgets; descriptive comparison only")
        for metric in sorted(set(rows[0]["metrics"]) & set(rows[1]["metrics"])):
            a, b = [row["metrics"][metric]["mean"] for row in rows]
            result["metrics"][metric] = dict(baseline_mean=a, candidate_mean=b, difference=b-a,
                                            paired_difference_ci95=None)
    result.update(study_phase="full" if full else "cutoff", is_full_budget=full,
                  study_design="single_seed_exploratory",
                  training_budgets={method: {key: row.get(key) for key in (
                      "training_steps", "training_steps_bounds", "requested_training_steps",
                      "budget_source", "is_full_budget")}
                      for method, row in zip(("original", "port"), rows)})
    output = base/task/"comparison.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(output)
if missing:
    raise SystemExit("Missing deadline evaluations for: " + ", ".join(missing))
