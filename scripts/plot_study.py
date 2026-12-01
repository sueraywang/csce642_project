#!/usr/bin/env python3
"""Plot measured paired seed means; labels distinguish pilots from full studies."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--task", default="walk", choices=["walk", "juggle_walk"])
    args = parser.parse_args()
    if (args.study/"status.json").exists():
        status = json.loads((args.study/"status.json").read_text())
        seeds = sorted({job["seed"] for job in status["jobs"] if job["task"] == args.task})
        phase = status["phase"]
    else:
        comparison = json.loads((args.study/args.task/"comparison.json").read_text())
        seeds = comparison["seeds"]
        phase = comparison["study_phase"]
    rows = {}
    for method in ("original", "port"):
        rows[method] = [json.loads((args.study/args.task/method/f"seed-{s}"/"evaluation.json").read_text()) for s in seeds]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    colors = ["#8b6cb1", "#168b8c"]
    for ax, key, title in zip(axes, ("target_reward", "length"), ("Target reward", "Episode length (steps)")):
        values = np.array([[row["metrics"][key]["mean"] for row in rows[method]] for method in ("original", "port")])
        for k in range(len(seeds)):
            ax.plot([0, 1], values[:, k], color="#aaa", lw=1, ls="--", alpha=.8)
        for k in range(2):
            ax.scatter(np.full(len(seeds), k), values[k], color=colors[k], zorder=3)
            ax.errorbar(k, values[k].mean(), yerr=values[k].std(ddof=1) if len(seeds) > 1 else None,
                        fmt="_", markersize=25, capsize=5, color=colors[k], lw=2)
        ax.set(xticks=[0, 1], xticklabels=["Isaac Gym original", "Isaac Lab port"], ylabel=title)
        ax.grid(axis="y", alpha=.2)
    title = "Matched pilot — unconverged" if phase == "pilot" else "Full-budget matched study"
    if len(seeds) == 1:
        title = "Single-seed full-budget comparison" if phase == "full" else "Single-seed pilot"
    if phase == "cutoff":
        title = "Single-seed deadline-limited comparison"
    uncertainty = "SD of seed means" if len(seeds) > 1 else "uncertainty not estimated"
    fig.suptitle(f"{title} | {len(seeds)} training seed(s) | {uncertainty}")
    figure = args.study/args.task/"comparison.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(figure)


if __name__ == "__main__":
    main()
