#!/usr/bin/env python3
"""Audit and plot downloaded Grace experiments on CPU, using measured data only."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import statistics
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
TASKS = ("walk", "juggle_walk")
METHODS = ("original", "port")
LABELS = {"original": "Original\nIsaac Gym", "port": "Port\nIsaac Lab"}
COLORS = {"original": "#8362AB", "port": "#168B8C"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_evaluation(value):
    for name, expected in (("is_physics", True), ("training_seed", 1),
                           ("evaluation_seed", 1001), ("episode_budget", 500),
                           ("catch_mode", "snap"), ("aggregation", "fixed")):
        if value.get(name) != expected:
            raise ValueError("Unexpected evaluation protocol: " + name)
    if value.get("task") not in TASKS or len(value["episodes"]) != 100:
        raise ValueError("Require 100 episodes for a known task")
    requested = (100000 if value["task"] == "walk" else 140000)*4096
    steps = value["training_steps"]
    if not isinstance(steps, int) or not 0 < steps <= requested or steps % 4096:
        raise ValueError("Invalid or unknown exact training steps")
    if value["is_full_budget"] != (steps == requested):
        raise ValueError("Incorrect full-budget label")
    for row in value["episodes"]:
        if not 1 <= row["length"] <= 500:
            raise ValueError("Episode length outside the evaluation budget")
    for name, detail in value["metrics"].items():
        if name == "catch_rate":
            expected = sum(row["catches"] for row in value["episodes"])/sum(row["catch_attempts"] for row in value["episodes"])
        else:
            numbers = [float(row[name]) for row in value["episodes"]]
            if not all(math.isfinite(number) for number in numbers):
                raise ValueError("Non-finite episode metric: " + name)
            expected = statistics.mean(numbers)
            if "std" in detail and not math.isclose(detail["std"], statistics.stdev(numbers), rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError("Stored episode SD differs: " + name)
        if not math.isclose(detail["mean"], expected, rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError("Stored episode mean differs: " + name)
    return True


def port_history(path, task, bin_updates=1000):
    """Episode-weighted raw outcomes; preserve PPO rewards as separate diagnostics."""
    groups, recent, previous_seen, previous_iteration = {}, [], 0, 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            iteration = row["iteration"]
            if iteration != previous_iteration+1 or row["steps"] != iteration*4096:
                raise ValueError("Non-contiguous training history")
            previous_iteration = iteration
            count = row["episodes_seen"]-previous_seen
            if count < 0:
                raise ValueError("Episode counter decreased")
            previous_seen = row["episodes_seen"]
            group = (iteration-1)//bin_updates
            for metric, field in (("target_reward", "episode/target_reward"),
                                  ("juggling_reward", "episode/juggling_reward"),
                                  ("completed_episode_length", "episode/length")):
                if count and field in row:
                    key = (group, metric)
                    total, weight, xsum, records = groups.get(key, (0., 0, 0., 0))
                    groups[key] = (total+row[field]*count, weight+count,
                                   xsum+row["steps"]*count, records+1)
            for field, number in row.items():
                if field.startswith("reward/"):
                    key = (group, "ppo_"+field.split("/", 1)[1])
                    total, weight, xsum, records = groups.get(key, (0., 0, 0., 0))
                    groups[key] = (total+number, weight+1, xsum+row["steps"], records+1)
            recent.append(row)
            if len(recent) > 2000:
                recent.pop(0)
    curves = [dict(task=task, method="port", metric=metric, group=group,
                   steps=xsum/weight, mean=total/weight, weight=weight, records=records)
              for (group, metric), (total, weight, xsum, records) in sorted(groups.items())]
    tail = {}
    for key in sorted({key for row in recent for key in row if key.startswith(("reward/", "episode/"))}):
        values = [row[key] for row in recent if key in row]
        tail[key] = statistics.mean(values)
    return curves, dict(last_iteration=previous_iteration, last_2000_update_means=tail)


def original_history(directory, task, bin_updates=1000):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(directory), size_guidance={"scalars": 0})
    acc.Reload()
    tags = {"target_reward": "train/task_reward_0" if task == "walk" else "train/task_reward_1",
            "active_episode_age": "train/lifetime"}
    if task == "juggle_walk":
        tags["juggling_reward"] = "train/task_reward_0"
    curves = []
    for metric, tag in tags.items():
        groups = {}
        for event in acc.Scalars(tag):
            if event.step <= 10:
                continue
            group = (event.step-1)//bin_updates
            groups.setdefault(group, []).append((event.step*4096, event.value))
        for group, values in sorted(groups.items()):
            curves.append(dict(task=task, method="original", metric=metric, group=group,
                               steps=statistics.mean(x for x, _ in values),
                               mean=statistics.mean(y for _, y in values),
                               weight=len(values), records=len(values)))
    return curves


def export_csv(path, rows):
    columns = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def figures(output, evaluations, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    generated = []

    def save(fig, name):
        for suffix in ("png", "svg"):
            path = output/(name+"."+suffix)
            fig.savefig(path, dpi=190, bbox_inches="tight")
            generated.append(path)
        plt.close(fig)

    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.1), constrained_layout=True)
    for row, task in enumerate(TASKS):
        task_label = "Walking" if task == "walk" else "Juggling + walking"
        budget = "{:,} / {:,} updates".format(*[
            evaluations[task, method]["training_steps"]//4096 for method in METHODS])
        for col, metric in enumerate(("target_reward", "length", "fell")):
            ax = axes[row, col]
            for index, method in enumerate(METHODS):
                evaluation = evaluations[task, method]
                values = np.array([float(ep[metric]) for ep in evaluation["episodes"]])
                mean = evaluation["metrics"][metric]["mean"]
                if metric == "fell":
                    ax.bar(index, mean, color=COLORS[method], width=.5)
                    ax.text(index, mean+.035, "%.0f%%" % (100*mean), ha="center")
                else:
                    ax.scatter(index+rng.uniform(-.14, .14, len(values)), values,
                               color=COLORS[method], alpha=.28, s=16, linewidths=0)
                    ax.scatter(index, mean, marker="_", s=850, color="black", linewidths=2, zorder=5)
                    ax.annotate("%.3f" % mean if metric == "target_reward" else "%.1f" % mean,
                                (index, mean), xytext=(9, 6), textcoords="offset points", fontsize=9,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
            ax.set_xticks([0, 1], [LABELS[method] for method in METHODS])
            ax.set_xlim(-.4, 1.5)
            ax.grid(axis="y", alpha=.18)
            title = {"target_reward": "Target reward", "length": "Episode length (steps)", "fell": "Failure termination rate" if task == "walk" else "Fall rate"}[metric]
            ax.set_title(task_label+" | "+title+"\n"+budget, fontsize=10)
            ax.set_ylim((0, 520) if metric == "length" else (0, 1.06))
            if metric == "fell":
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Held-out evaluation: 100 episodes per policy, one training seed", fontsize=14)
    fig.supxlabel("Dots show episode outcomes; black ticks show means. Juggling budgets differ; snap catch mechanics.", fontsize=9)
    save(fig, "evaluation_overview")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for row, task in enumerate(TASKS):
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            for metric, color, label in (("target_reward", COLORS[method], "Target reward"),
                                         ("juggling_reward", "#C48824", "Juggling reward")):
                selected = [v for v in curves if v["task"] == task and v["method"] == method and v["metric"] == metric]
                if selected:
                    ax.plot([v["steps"]/1e6 for v in selected], [v["mean"] for v in selected], label=label, color=color, lw=1.8)
            max_steps = (100000 if task == "walk" else 140000)*4096
            ax.set_xlim(0, max_steps/1e6)
            ax.set_ylim(0, 1.12)
            ax.grid(alpha=.18)
            ax.set_xlabel("Training environment transitions (millions)")
            aggregation = "logged rollout means" if method == "original" else "completed-episode means"
            ax.set_title(("Walking" if task == "walk" else "Juggling + walking")+" | "+method+"\n"+aggregation, fontsize=10)
            ax.legend(fontsize=9, loc="best")
    fig.suptitle("Measured learning histories: 1,000-update bins", fontsize=14)
    fig.supxlabel("Training aggregation differs by implementation. Use held-out evaluations for direct policy comparisons.", fontsize=9)
    save(fig, "learning_curves")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for method, ax, metric, title in [
        ("original", axes[0], "active_episode_age", "Original: age of currently active episodes"),
        ("port", axes[1], "completed_episode_length", "Port: length of completed episodes")]:
        for task, color, label in (("walk", "#4265AE", "Walking"), ("juggle_walk", "#C48824", "Juggling + walking")):
            selected = [v for v in curves if v["method"] == method and v["task"] == task and v["metric"] == metric]
            ax.plot([v["steps"]/1e6 for v in selected], [v["mean"] for v in selected], color=color, label=label)
        ax.set(title=title, xlabel="Training transitions (millions)", ylabel="Steps", ylim=(0, 520))
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
    fig.supxlabel("These are different training diagnostics; active episode age is not completed episode length.", fontsize=9)
    save(fig, "episode_length_diagnostics")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    ax = axes[0]
    for index, method in enumerate(METHODS):
        evaluation = evaluations["juggle_walk", method]
        values = np.array([episode["juggling_reward"] for episode in evaluation["episodes"]])
        mean = values.mean()
        ax.scatter(index+rng.uniform(-.13, .13, 100), values, color=COLORS[method], alpha=.35, s=18)
        ax.scatter(index, mean, marker="_", s=800, color="black", linewidths=2)
        ax.text(index+.12, mean-.03, "%.3f" % mean, fontsize=9)
    ax.set_xticks([0, 1], [LABELS[method] for method in METHODS])
    ax.set(title="Juggling reward: held-out episodes", ylabel="Reward", ylim=(0, 1.12), xlim=(-.4, 1.5))
    ax.grid(axis="y", alpha=.18)
    port = evaluations["juggle_walk", "port"]
    catches = sum(episode["catches"] for episode in port["episodes"])
    attempts = sum(episode["catch_attempts"] for episode in port["episodes"])
    ax = axes[1]
    ax.bar([0, 1], [catches/100, attempts/100], color=["#168B8C", "#AAB2B9"], width=.55)
    ax.set_xticks([0, 1], ["Qualified catches", "Recorded attempts"])
    ax.set(title="Port catch counters only", ylabel="Mean count per episode", ylim=(0, 58))
    ax.text(.5, 54, "%.1f%% = %d / %d" % (100*catches/attempts, catches, attempts), ha="center", fontsize=11)
    for index, value in enumerate((catches/100, attempts/100)):
        ax.text(index, value+1, "%.2f" % value, ha="center")
    ax.grid(axis="y", alpha=.18)
    fig.supxlabel("Snap baseline; forced recoveries are excluded from successful-catch counts. Original catch counters were not recorded.", fontsize=8)
    save(fig, "juggling_metrics")

    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    records = [(task, method, evaluations[task, method]) for task in TASKS for method in METHODS]
    ax.bar(range(4), [1]*4, color="#E5E8EB", width=.58)
    for index, (task, method, value) in enumerate(records):
        fraction = value["training_steps"]/value["requested_training_steps"]
        ax.bar(index, fraction, width=.58, color=COLORS[method])
        ax.text(index, fraction+.015, "%.1f%%" % (100*fraction), ha="center")
    ax.set_xticks(range(4), [("Walk" if task == "walk" else "Juggle + walk")+"\n"+method for task, method, _ in records])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(ylim=(0, 1.1), ylabel="Requested updates completed",
           title="Saved training budgets: original and port, seed 1")
    ax.grid(axis="y", alpha=.18)
    save(fig, "budget_completion")
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/grace-results"))
    parser.add_argument("--output", type=Path, default=Path("outputs/grace-analysis"))
    args = parser.parse_args()
    source, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cluster = source/"outputs/cluster"
    evaluations, table, validation, curves, diagnostics = {}, [], [], [], {}
    accounting_file = source/"job_accounting.json"
    accounting = json.loads(accounting_file.read_text()) if accounting_file.exists() else None
    local_source = Path(__file__).resolve().parents[1]/"src/composite_motion"
    signature = hashlib.sha256()
    for path in sorted(local_source.glob("*.py")):
        signature.update(path.name.encode())
        signature.update(path.read_bytes())
    for task in TASKS:
        for method in METHODS:
            path = cluster/"deadline-results"/task/method/"seed-1/evaluation.json"
            value = json.loads(path.read_text())
            validate_evaluation(value)
            if value["task"] != task:
                raise ValueError("Mislabeled task folder")
            local_checkpoint = source/Path(*PurePosixPath(value["checkpoint"]).relative_to("/project").parts)
            if digest(local_checkpoint) != value["checkpoint_sha256"]:
                raise ValueError("Downloaded checkpoint hash differs: " + str(local_checkpoint))
            evaluations[task, method] = value
            run = cluster/"full"/task/method/"seed-1"
            metadata = json.loads((run/"metadata.json").read_text())
            status = json.loads((run.parent/"seed-1-status.json").read_text())
            validation.append(dict(task=task, method=method, evaluation=str(path.relative_to(source)),
                evaluation_sha256=digest(path), checkpoint_sha256=value["checkpoint_sha256"],
                checkpoint_hash_matches=True, episode_metrics_recomputed=True,
                training_status=status["state"], training_stop_error=status.get("error"),
                source_signature_matches_current=metadata.get("source_sha256") == signature.hexdigest() if method == "port" else None))
            if method == "port":
                measured, diagnostic = port_history(run/"metrics.jsonl", task)
                if diagnostic["last_iteration"]*4096 != value["training_steps"]:
                    raise ValueError("Checkpoint/history update counts differ")
                curves += measured
                diagnostics[task] = diagnostic
            else:
                curves += original_history(run, task)
            row = dict(task=task, method=method, training_seed=1, evaluation_episodes=100,
                updates=value["training_steps"]//4096, training_steps=value["training_steps"],
                requested_updates=value["requested_training_steps"]//4096,
                completed_fraction=value["training_steps"]/value["requested_training_steps"],
                full_budget=value["is_full_budget"])
            for metric in ("target_reward", "length", "fell", "juggling_reward", "catch_rate"):
                detail = value["metrics"].get(metric, {})
                row[metric+"_mean"] = detail.get("mean")
                row[metric+"_episode_sd"] = detail.get("std")
            table.append(row)
    summary = dict(design="one training seed; 100 held-out episodes per policy", evaluations=table,
                   comparisons={}, port_training_diagnostics=diagnostics, scheduler_accounting=accounting,
                   limitations=["No training-seed uncertainty estimate.",
                    "Walking fell flags any terminal failure: contact-gated low-height fall or retreating more than 3 m farther from the target. Physical falls are not separately counted.",
                    "Snap catch mechanics include forced deadline recovery; this is not contact-only catching.",
                    "Training-history aggregation differs between implementations; held-out metrics use episode means.",
                    "Architectural and physics differences prevent attributing the performance gap to one cause."])
    for task in TASKS:
        a, b = evaluations[task, "original"], evaluations[task, "port"]
        if a["training_steps"] != b["training_steps"]:
            summary["limitations"].append("{} budgets differ: original {:,} updates, port {:,} updates.".format(
                task, a["training_steps"]//4096, b["training_steps"]//4096))
        matched = a["training_steps"] == b["training_steps"]
        metrics = {}
        for metric in ("target_reward", "length", "juggling_reward"):
            if metric in a["metrics"] and metric in b["metrics"]:
                av, bv = a["metrics"][metric]["mean"], b["metrics"][metric]["mean"]
                metrics[metric] = dict(original=av, port=bv, relative_change=(bv-av)/abs(av) if av else None)
        summary["comparisons"][task] = dict(matched_training_budget=matched, metrics=metrics,
            meets_10_percent_point_target=all(abs(v["relative_change"]) <= .1 for k, v in metrics.items()
                                            if k in ("target_reward", "length")) if matched else None)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    (output/"validation.json").write_text(json.dumps(validation, indent=2)+"\n")
    export_csv(output/"evaluation_summary.csv", table)
    export_csv(output/"learning_curves.csv", curves)
    generated = figures(output, evaluations, curves)
    archive = output/"figures-and-tables.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for path in [*generated, output/"summary.json", output/"validation.json",
                     output/"evaluation_summary.csv", output/"learning_curves.csv"]:
            package.write(path, path.name)
    print(json.dumps(dict(walking=summary["comparisons"]["walk"], juggling=summary["comparisons"]["juggle_walk"],
                          validated_checkpoints=len(validation), output=str(output)), indent=2))


if __name__ == "__main__":
    main()
