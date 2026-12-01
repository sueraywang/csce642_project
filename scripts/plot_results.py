#!/usr/bin/env python3
"""Plot measured learning curves and per-seed evaluations; no synthetic results."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for directory in args.runs:
        metadata = json.loads((directory/"metadata.json").read_text())
        if not metadata["is_physics"]:
            raise ValueError(f"Refusing to plot fixture run as experimental evidence: {directory}")
        rows = [json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
        for ax, key, title in zip(axes, ("reward/target", "episode/length", "episode/juggling_reward"),
                                  ("Target reward", "Episode length", "Juggling reward")):
            selected = [r for r in rows if key in r]
            if selected:
                ax.plot([r["steps"] for r in selected], [r[key] for r in selected], label=f"{directory.parent.name}/{directory.name}")
            ax.set(xlabel="Environment transitions", ylabel=title)
            ax.grid(alpha=.2)
    for ax in axes:
        if ax.lines:
            ax.legend()
    figure.savefig(args.output/"learning_curves.png", dpi=180)
    figure.savefig(args.output/"learning_curves.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
