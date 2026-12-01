#!/usr/bin/env python3
"""One independent study run per Slurm array task; Python 3.8 compatible."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def plan(index, task, stage, output_root, episodes=100, num_envs=512):
    if index not in range(6):
        raise ValueError("Array index must be 0..5")
    method = "original" if index % 2 == 0 else "port"
    seed = index//2+1
    iterations = 100 if stage == "smoke" else (100000 if task == "walk" else 140000)
    run = output_root.resolve()/stage/task/method/("seed-%d" % seed)
    checkpoint = run/("ckpt-%d" % iterations if method == "original" else "checkpoint.pt")
    if method == "original":
        train = [sys.executable, "-u", "scripts/train_original.py", "--task", task,
                 "--seed", str(seed), "--iterations", str(iterations),
                 "--num-envs", str(num_envs), "--output", str(run)]
        evaluate = [sys.executable, "-u", "scripts/evaluate_original.py", "--task", task,
                    "--checkpoint", str(checkpoint), "--training-seed", str(seed),
                    "--training-steps", str(iterations*8*num_envs)]
    else:
        train = [sys.executable, "-u", "scripts/train.py", "--backend", "ovphysx",
                 "--config", str(run.parent/("seed-%d-config.json" % seed)),
                 "--task", task, "--seed", str(seed), "--iterations", str(iterations),
                 "--num-envs", str(num_envs), "--output", str(run)]
        if checkpoint.exists():
            train += ["--resume", str(checkpoint)]
        evaluate = [sys.executable, "-u", "scripts/evaluate.py", str(checkpoint),
                    "--backend", "ovphysx"]
    evaluate += ["--seed", "1001", "--episodes", str(episodes), "--num-envs", "32",
                 "--output", str(run/"evaluation.json")]
    return dict(index=index, method=method, seed=seed, task=task, stage=stage,
                iterations=iterations, training_steps=iterations*8*num_envs,
                episodes=episodes, run=str(run), checkpoint=str(checkpoint),
                train=train, evaluate=evaluate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--task", choices=["walk", "juggle_walk"], default="walk")
    parser.add_argument("--stage", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/cluster"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    job = plan(args.index, args.task, args.stage, args.output_root, args.episodes, args.num_envs)
    if args.dry_run:
        print(json.dumps(job, indent=2))
        return
    run = Path(job["run"])
    # Separate caches prevent parallel USD authors and compiler workers from racing.
    os.environ["TORCH_EXTENSIONS_DIR"] = str(run.parent/("seed-%d-torch-cache" % job["seed"]))
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ.pop("COMPOSITE_RUNTIME_READY", None)
    os.environ.pop("LD_PRELOAD", None)
    if job["method"] == "port":
        config = json.loads((root/"configs"/(args.task+".json")).read_text())
        config["env"]["cache_dir"] = str(run.parent/("seed-%d-assets" % job["seed"]))
        config_path = Path(job["train"][job["train"].index("--config")+1])
        config_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(config_path, config)
    status_path = run.parent/("seed-%d-status.json" % job["seed"])
    evaluation = run/"evaluation.json"
    if evaluation.exists():
        existing = json.loads(evaluation.read_text())
        expected = dict(training_steps=job["training_steps"], training_seed=job["seed"],
                        task=args.task, evaluation_seed=1001, episode_budget=500)
        if any(existing.get(k) != v for k, v in expected.items()) or len(existing["episodes"]) != args.episodes or not existing.get("is_physics"):
            raise ValueError("Existing evaluation does not match this job")
        atomic_json(status_path, dict(job, state="complete", verified_existing=True, finished_unix=time.time()))
        print("Verified completed run:", run)
        return
    run.parent.mkdir(parents=True, exist_ok=True)
    status = dict(job, state="running", slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                  started_unix=time.time())
    atomic_json(status_path, status)
    child = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt("Scheduler or user requested stop")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGUSR1, interrupt)
    try:
        for stage in ("train", "evaluate"):
            if stage == "train" and job["method"] == "original" and Path(job["checkpoint"]).exists() and (run/"metadata.json").exists():
                continue
            if stage == "train" and job["method"] == "original" and run.exists():
                raise RuntimeError("Partial original run cannot resume optimizer state. Keep it and choose a fresh --output-root.")
            status["active"] = stage
            atomic_json(status_path, status)
            print("Starting", job["method"], args.task, job["seed"], stage, flush=True)
            child = subprocess.Popen(job[stage], start_new_session=True)
            code = child.wait()
            if code:
                raise RuntimeError("%s exited %d" % (stage, code))
            if stage == "train" and not Path(job["checkpoint"]).exists():
                raise RuntimeError("Training exited without requested checkpoint")
        result = json.loads(evaluation.read_text())
        result["study_phase"] = args.stage
        result["is_full_budget"] = args.stage == "full"
        atomic_json(evaluation, result)
        status["state"] = "complete"
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=15)
        status["state"] = "stopped" if isinstance(error, KeyboardInterrupt) else "failed"
        status["error"] = repr(error)
        raise
    finally:
        status["finished_unix"] = time.time()
        atomic_json(status_path, status)


if __name__ == "__main__":
    main()
