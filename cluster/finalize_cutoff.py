#!/usr/bin/env python3
"""Evaluate a finished job's latest checkpoint; never resume or extend training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def original_budget(checkpoint_name, target, log):
    if checkpoint_name == "ckpt-%d" % target:
        return dict(training_steps=target*4096, training_steps_bounds=None,
                    budget_source="completed_named_checkpoint", is_full_budget=True)
    # Upstream saves 'ckpt' every 50 updates, but stores neither epoch nor
    # optimizer state. Logs print every 10 updates before checkpoint saving.
    # Preserve the possible interval rather than assigning an invented epoch.
    epochs = [int(value) for value in re.findall(r"Epoch:\s*(\d+),", log)]
    bounds = None
    if epochs:
        lower = max(0, epochs[-1]//50*50)
        upper = min(target, (epochs[-1]+9)//50*50)
        if lower > 0 and lower <= upper:
            bounds = [lower*4096, upper*4096]
    return dict(training_steps=None, training_steps_bounds=bounds,
                budget_source="inferred_interval_from_log_and_save_cadence" if bounds else "unknown_original_checkpoint_epoch",
                is_full_budget=False)


def valid_evaluation(result, task, budget):
    return (result.get("is_physics") is True and result.get("task") == task
            and result.get("catch_mode") == "snap" and result.get("aggregation") == "fixed"
            and result.get("training_seed") == 1 and result.get("evaluation_seed") == 1001
            and result.get("episode_budget") == 500 and len(result.get("episodes", [])) == 100
            and result.get("training_steps") == budget["training_steps"]
            and result.get("training_steps_bounds") == budget["training_steps_bounds"])


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["original", "port"])
    p.add_argument("task", choices=["walk", "juggle_walk"])
    p.add_argument("--results-root", type=Path, default=Path("outputs/cluster/deadline-results"))
    args = p.parse_args()
    os.chdir(str(ROOT))
    target = 100000 if args.task == "walk" else 140000
    source = Path("outputs/cluster/full")/args.task/args.method/"seed-1"
    destination = args.results_root/args.task/args.method/"seed-1"
    destination.mkdir(parents=True, exist_ok=True)
    if args.method == "original":
        final = source/("ckpt-%d" % target)
        checkpoint = final if final.is_file() else source/"ckpt"
    else:
        checkpoint = source/"checkpoint.pt"
    if not checkpoint.is_file():
        raise RuntimeError("No saved checkpoint for " + args.method + " " + args.task)
    # Inspect trusted project checkpoints on CPU, inside their own Python image.
    import torch
    saved = (torch.load(str(checkpoint), map_location="cpu") if args.method == "original"
             else torch.load(str(checkpoint), map_location="cpu", weights_only=False))
    if not isinstance(saved.get("model"), dict) or not saved["model"]:
        raise ValueError("Checkpoint has no model weights")
    if args.method == "original":
        log = ""
        ledger_path = Path("outputs/cluster/continuation.json")
        if ledger_path.is_file():
            ledger = json.loads(ledger_path.read_text())
            name = "original_" + ("walk" if args.task == "walk" else "juggle")
            job_id = ledger["jobs"][name]["job_id"]
            log_path = Path("logs")/("composite-motion-%s_0.log" % job_id)
            if log_path.is_file():
                log = log_path.read_text()
        budget = original_budget(checkpoint.name, target, log)
    else:
        config = saved["config"]
        iteration, steps = int(saved["iteration"]), int(saved["steps"])
        if (saved.get("is_physics") is not True or config["env"]["task"] != args.task
                or config["env"]["seed"] != 1 or config["env"]["num_envs"] != 512
                or config["ppo"]["horizon"] != 8 or steps != iteration*4096
                or not 0 < iteration <= target):
            raise ValueError("Port checkpoint does not match the planned run")
        budget = dict(training_steps=steps, training_steps_bounds=None,
                      budget_source="checkpoint_iteration_and_steps", is_full_budget=iteration == target)
    del saved
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    output = destination/"evaluation.json"
    result = None
    if output.is_file():
        existing = json.loads(output.read_text())
        if valid_evaluation(existing, args.task, budget) and existing.get("checkpoint_sha256") == digest:
            print("Verified existing deadline evaluation:", output, flush=True)
            return
    existing_path = source/"evaluation.json"
    if existing_path.is_file():
        existing = json.loads(existing_path.read_text())
        if valid_evaluation(existing, args.task, budget) and Path(existing.get("checkpoint", "")).resolve() == checkpoint.resolve():
            result = existing
    if result is None:
        os.environ["TORCH_EXTENSIONS_DIR"] = str(source.parent/"seed-1-torch-cache")
        pending = destination/"evaluation.pending.json"
        if args.method == "original":
            command = [sys.executable, "-u", "scripts/evaluate_original.py", "--task", args.task,
                       "--checkpoint", str(checkpoint.resolve()), "--training-seed", "1"]
            if budget["training_steps"] is not None:
                command += ["--training-steps", str(budget["training_steps"])]
            elif budget["training_steps_bounds"] is not None:
                command += ["--training-steps-bounds"] + [str(value) for value in budget["training_steps_bounds"]]
            else:
                command += ["--unknown-training-budget"]
        else:
            command = [sys.executable, "-u", "scripts/evaluate.py", str(checkpoint.resolve()),
                       "--backend", "ovphysx"]
        command += ["--episodes", "100", "--num-envs", "32", "--seed", "1001", "--output", str(pending)]
        print("Evaluating saved checkpoint:", checkpoint, budget, flush=True)
        subprocess.run(command, check=True)
        result = json.loads(pending.read_text())
        if not valid_evaluation(result, args.task, budget):
            raise ValueError("Evaluation does not match checkpoint budget/protocol")
    result.update(budget)
    result.update(study_phase="full" if budget["is_full_budget"] else "cutoff",
                  study_design="single_seed_exploratory", checkpoint_sha256=digest,
                  requested_training_steps=target*4096, finalized_without_additional_training=True)
    atomic_json(output, result)
    print("Saved deadline evaluation:", output, flush=True)


if __name__ == "__main__":
    main()
