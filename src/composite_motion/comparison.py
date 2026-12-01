"""Matched-seed physics comparisons. Fixture data and unknown budgets are rejected."""
from pathlib import Path
import json
import numpy as np


def compare(baseline_paths, candidate_paths, tolerance=.10, minimum_seeds=3):
    def read(paths):
        rows = [json.loads(Path(p).read_text()) for p in paths]
        if not rows:
            raise ValueError("No evaluation files supplied")
        if any(not row["is_physics"] for row in rows):
            raise ValueError("Fixture results cannot support a physics comparison")
        seeds = [r["training_seed"] for r in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Supply exactly one evaluation per training seed")
        return {row["training_seed"]: row for row in rows}
    baseline, candidate = read(baseline_paths), read(candidate_paths)
    if set(baseline) != set(candidate) or len(baseline) < minimum_seeds:
        raise ValueError(f"Require at least {minimum_seeds} identical training seeds in both groups")
    for seed in baseline:
        a, b = baseline[seed], candidate[seed]
        for key in ("task", "training_steps", "episode_budget", "evaluation_seed", "catch_mode"):
            if a.get(key) is None or a.get(key) != b.get(key):
                raise ValueError(f"Unmatched {key} for seed {seed}")
        if a["training_steps"] <= 0:
            raise ValueError("Training steps must be positive and measured")
        if len(a["episodes"]) != len(b["episodes"]):
            raise ValueError("Evaluation episode counts must match")
    rng = np.random.default_rng(42)
    result = {"seeds": sorted(baseline), "tolerance": tolerance,
              "metrics": {}, "matched_budget": True,
              "n_training_seeds": len(baseline),
              "uncertainty": "not_estimated_single_seed" if len(baseline) == 1 else "paired_seed_bootstrap"}
    for metric in ("target_reward", "length"):
        seeds = sorted(baseline)
        a = np.array([baseline[s]["metrics"][metric]["mean"] for s in seeds])
        b = np.array([candidate[s]["metrics"][metric]["mean"] for s in seeds])
        differences = b-a
        denominator = abs(float(a.mean()))
        relative = abs(float(differences.mean()))/denominator if denominator > 1e-12 else (0. if np.allclose(a, b) else float("inf"))
        interval = None
        if len(seeds) > 1:
            samples = rng.integers(0, len(seeds), size=(10000, len(seeds)))
            interval = np.quantile(differences[samples].mean(-1), [.025, .975]).tolist()
        result["metrics"][metric] = {
            "baseline_mean": float(a.mean()), "candidate_mean": float(b.mean()),
            "paired_difference_ci95": interval,
            "relative_difference": relative if np.isfinite(relative) else None,
            "within_tolerance": bool(relative <= tolerance)}
    result["passes_point_estimate"] = all(m["within_tolerance"] for m in result["metrics"].values())
    return result
