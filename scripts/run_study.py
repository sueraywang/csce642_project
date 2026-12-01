#!/usr/bin/env python3
"""Sequential, resumable study controller with explicit budgets and durable status.

Run one GPU job at a time. Pilot results are labeled and never described as
converged reproduction results. Full runs use the proposal's original schedules.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import time


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--tasks", nargs="+", choices=["walk", "juggle_walk"], default=["walk"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--pilot-iterations", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--after-status", type=Path,
                        help="Wait for another study to finish successfully before using the GPU")
    args = parser.parse_args()
    if len(set(args.seeds)) < 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("A matched study requires at least three unique training seeds")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    port_python, legacy_python = root/".venv3/bin/python", root/".venv-legacy/bin/python"
    jobs = []
    for task in args.tasks:
        iterations = args.pilot_iterations if args.phase == "pilot" else (100000 if task == "walk" else 140000)
        for seed in args.seeds:
            for method, python in (("original", legacy_python), ("port", port_python)):
                run = output/task/method/f"seed-{seed}"
                if method == "original":
                    train = [str(python), "-u", "scripts/train_original.py", "--task", task, "--seed", str(seed),
                        "--iterations", str(iterations), "--num-envs", str(args.num_envs), "--output", str(run)]
                    checkpoint = run/f"ckpt-{iterations}"
                    evaluate = [str(python), "-u", "scripts/evaluate_original.py", "--task", task,
                        "--checkpoint", str(checkpoint), "--training-seed", str(seed),
                        "--training-steps", str(iterations*8*args.num_envs)]
                else:
                    train = [str(python), "-u", "scripts/train.py", "--backend", "ovphysx",
                        "--task", task, "--seed", str(seed), "--iterations", str(iterations),
                        "--num-envs", str(args.num_envs), "--output", str(run)]
                    if task == "juggle_walk":
                        train += ["--config", "configs/juggle_walk.json"]
                    checkpoint = run/"checkpoint.pt"
                    if checkpoint.exists():
                        train += ["--resume", str(checkpoint)]
                    evaluate = [str(python), "-u", "scripts/evaluate.py", str(checkpoint), "--backend", "ovphysx"]
                evaluate += ["--seed", "1001", "--episodes", str(args.episodes), "--num-envs", "32",
                             "--output", str(run/"evaluation.json")]
                jobs.append({"task": task, "seed": seed, "method": method, "iterations": iterations,
                    "steps": iterations*8*args.num_envs, "run": str(run), "checkpoint": str(checkpoint),
                    "train": train, "evaluate": evaluate})
    status = {"phase": args.phase, "is_full_budget": args.phase == "full",
              "pid": os.getpid(), "started_unix": time.time(), "state": "running", "jobs": jobs,
              "completed": [], "active": None}
    def save():
        atomic_json(output/"status.json", status)
    if args.after_status:
        status["state"] = "waiting"
        status["waiting_for"] = str(args.after_status.resolve())
        save()
        while True:
            prerequisite = json.loads(args.after_status.read_text())
            if prerequisite["state"] == "complete":
                break
            if prerequisite["state"] in {"failed", "stopped", "needs_review"}:
                status["state"] = "failed"
                status["error"] = "Prerequisite study did not complete successfully"
                save()
                raise RuntimeError(status["error"])
            time.sleep(30)
        status["state"] = "running"
    save()
    environment = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    environment.pop("COMPOSITE_RUNTIME_READY", None)
    environment.pop("LD_PRELOAD", None)
    process = None
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for index, job in enumerate(jobs):
            run = Path(job["run"])
            evaluation = run/"evaluation.json"
            if evaluation.exists():
                previous = json.loads(evaluation.read_text())
                if previous["training_steps"] != job["steps"] or previous["training_seed"] != job["seed"]:
                    raise ValueError(f"Existing evaluation has mismatched provenance: {run}")
            else:
                log_dir = output/"logs"
                log_dir.mkdir(exist_ok=True)
                for stage in ("train", "evaluate"):
                    status["active"] = {"index": index, "task": job["task"], "method": job["method"],
                                        "seed": job["seed"], "stage": stage, "started_unix": time.time()}
                    save()
                    if stage == "train" and (run/"metadata.json").exists() and job["method"] == "original" and Path(job["checkpoint"]).exists():
                        continue
                    with (log_dir/f"{job['task']}-{job['method']}-seed{job['seed']}-{stage}.log").open("a") as log:
                        process = subprocess.Popen(job[stage], stdout=log, stderr=subprocess.STDOUT, env=environment, start_new_session=True)
                        status["active"]["child_pid"] = process.pid
                        save()
                        result = process.wait()
                    if result:
                        raise RuntimeError(f"Job {index} {stage} failed with exit {result}; inspect logs")
                    if stage == "train" and not Path(job["checkpoint"]).exists():
                        raise RuntimeError("Runner exited without its required checkpoint")
                result = json.loads(evaluation.read_text())
                result["study_phase"] = args.phase
                result["is_full_budget"] = args.phase == "full"
                atomic_json(evaluation, result)
            status["completed"].append(index)
            save()
            # Assess the simple-task milestone before spending weeks on the harder task.
            if (args.phase == "full" and job["task"] == "walk"
                    and index+1 < len(jobs) and jobs[index+1]["task"] != "walk"):
                from composite_motion.comparison import compare
                baseline = [output/"walk"/"original"/f"seed-{seed}"/"evaluation.json" for seed in args.seeds]
                candidate = [output/"walk"/"port"/f"seed-{seed}"/"evaluation.json" for seed in args.seeds]
                milestone = compare(baseline, candidate)
                milestone["study_phase"] = "full"
                milestone["is_full_budget"] = True
                atomic_json(output/"walk"/"comparison.json", milestone)
                if not milestone["passes_point_estimate"]:
                    status["state"] = "needs_review"
                    status["active"] = None
                    status["error"] = "Full walking study missed the 10% milestone; inspect results before juggling"
                    status["comparisons"] = {"walk": milestone}
                    save()
                    return
        from composite_motion.comparison import compare
        status["comparisons"] = {}
        for task in args.tasks:
            baseline = [output/task/"original"/f"seed-{seed}"/"evaluation.json" for seed in args.seeds]
            candidate = [output/task/"port"/f"seed-{seed}"/"evaluation.json" for seed in args.seeds]
            comparison = compare(baseline, candidate)
            comparison["study_phase"] = args.phase
            comparison["is_full_budget"] = args.phase == "full"
            atomic_json(output/task/"comparison.json", comparison)
            status["comparisons"][task] = comparison
        status["state"] = "complete"
        status["active"] = None
        status["finished_unix"] = time.time()
        save()
    except BaseException as error:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
        status["state"] = "stopped" if isinstance(error, KeyboardInterrupt) else "failed"
        status["error"] = repr(error)
        save()
        raise


if __name__ == "__main__":
    main()
