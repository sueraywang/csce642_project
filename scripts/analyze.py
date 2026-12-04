#!/usr/bin/env python3
"""Validate and summarize saved local evaluations without loading policies."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def validate_evaluation(value):
    """Recompute episode statistics; preserve measured seed and budget metadata."""
    if value.get("is_physics") is not True:
        raise ValueError("Analysis requires a physics evaluation, not a test fixture")
    if value.get("task") not in {"walk", "juggle_walk"}:
        raise ValueError("Unknown evaluation task")
    for field in ("training_seed", "evaluation_seed"):
        if not isinstance(value.get(field), int):
            raise ValueError("Missing integer " + field)
    steps = value.get("training_steps")
    if steps is not None and (not isinstance(steps, int) or steps <= 0):
        raise ValueError("Invalid measured training_steps")
    budget = value.get("episode_budget")
    rows = value.get("episodes", [])
    if not isinstance(budget, int) or budget < 1 or not rows:
        raise ValueError("Require a positive episode budget and episode records")
    columns = set(rows[0])
    for row in rows:
        if set(row) != columns or not 1 <= row["length"] <= budget:
            raise ValueError("Inconsistent episode records or invalid episode length")
    metrics = {}
    for key in sorted(columns):
        numbers = [float(row[key]) for row in rows]
        if not all(math.isfinite(number) for number in numbers):
            raise ValueError("Non-finite episode metric: " + key)
        metrics[key] = {"mean": statistics.mean(numbers),
                        "std": statistics.stdev(numbers) if len(numbers) > 1 else 0.}
    if {"catches", "catch_attempts"} <= columns:
        metrics["catch_rate"] = {"mean": sum(row["catches"] for row in rows) /
                                max(1, sum(row["catch_attempts"] for row in rows))}
    for key, stored in value.get("metrics", {}).items():
        if key not in metrics:
            raise ValueError("Stored metric has no episode data: " + key)
        for statistic in ("mean", "std"):
            if statistic in stored and (statistic not in metrics[key] or not math.isclose(
                    stored[statistic], metrics[key][statistic], rel_tol=1e-7, abs_tol=1e-8)):
                raise ValueError("Stored episode " + statistic + " differs: " + key)
    return metrics


def plot_runs(runs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = [(key, title) for key, title in (
        ("target_reward", "Target reward"), ("length", "Episode length (steps)"),
        ("juggling_reward", "Juggling reward"))
        if any(key in run["metrics"] for run in runs)]
    figure, axes = plt.subplots(1, len(fields), figsize=(5*len(fields), 4),
                                squeeze=False, constrained_layout=True)
    for ax, (key, title) in zip(axes[0], fields):
        selected = [run for run in runs if key in run["metrics"]]
        for index, run in enumerate(selected):
            metric = run["metrics"][key]
            ax.errorbar(index, metric["mean"], yerr=metric["std"], fmt="o", capsize=5)
        labels = ["%s\n%s, seed %s\n%s transitions" % (
            run["backend"], run["task"], run["training_seed"],
            "unknown" if run["training_steps"] is None else "%gM" % (run["training_steps"]/1e6))
            for run in selected]
        ax.set(xticks=range(len(selected)), xticklabels=labels, ylabel=title)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=.2)
    figure.suptitle("Fixed-policy evaluation: mean ± episode SD\n"
                   "Episode variation does not estimate training-seed uncertainty")
    figure.savefig(output/"evaluation.png", dpi=180)
    figure.savefig(output/"evaluation.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("outputs/analysis"))
    parser.add_argument("--no-plot", action="store_true", help="Write JSON/CSV without matplotlib")
    args = parser.parse_args()
    runs = []
    for path in args.evaluations:
        value = json.loads(path.read_text())
        metrics = validate_evaluation(value)
        run = {field: value.get(field) for field in (
            "backend", "task", "catch_mode", "aggregation", "training_seed",
            "evaluation_seed", "training_steps", "training_steps_bounds", "episode_budget")}
        run.update(source=str(path), episodes=len(value["episodes"]), metrics=metrics)
        runs.append(run)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = dict(runs=runs, uncertainty="Episode sample SD, not training-seed uncertainty",
                   limitations=["Different training budgets are descriptive comparisons only.",
                                "Walking fell includes physical falls or excessive retreat.",
                                "Snap catching is assisted, not contact-only catching."])
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    with (args.output/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source", "backend", "task", "training_seed",
                                                   "training_steps", "episodes", "metric", "mean", "episode_sd"])
        writer.writeheader()
        for run in runs:
            for key, metric in run["metrics"].items():
                writer.writerow({**{field: run[field] for field in (
                    "source", "backend", "task", "training_seed", "training_steps", "episodes")},
                    "metric": key, "mean": metric["mean"], "episode_sd": metric.get("std", "")})
    if not args.no_plot:
        plot_runs(runs, args.output)
    print("Saved validated evaluation summary:", args.output)


if __name__ == "__main__":
    main()
