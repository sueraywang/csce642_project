"""CPU-only regression checks for deadline-limited evaluation and scheduling."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("finalize_cutoff", ROOT/"cluster/finalize_cutoff.py")
finalize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finalize)


def test_original_budget_preserves_unknown_epoch_and_save_cadence_bounds():
    full = finalize.original_budget("ckpt-140000", 140000, "")
    assert full["is_full_budget"] and full["training_steps"] == 573440000
    partial = finalize.original_budget("ckpt", 140000, "Epoch: 135541, Loss: 0 -- 1.2s")
    assert partial["training_steps"] is None
    assert partial["training_steps_bounds"] == [135500*4096, 135550*4096]
    assert not partial["is_full_budget"]
    unknown = finalize.original_budget("ckpt", 140000, "")
    assert unknown["training_steps"] is None and unknown["training_steps_bounds"] is None


def evaluation(task, steps, bounds=None, full=False, checkpoint=""):
    return dict(is_physics=True, task=task, catch_mode="snap", aggregation="fixed", training_seed=1, evaluation_seed=1001,
                episode_budget=500, episodes=[{}]*100, training_steps=steps,
                training_steps_bounds=bounds, is_full_budget=full,
                requested_training_steps=(100000 if task == "walk" else 140000)*4096,
                metrics={"target_reward": {"mean": .5}, "length": {"mean": 400.}},
                checkpoint=checkpoint)


def test_finalizer_reuses_exact_checkpoint_evaluation_without_training(tmp_path):
    cluster = tmp_path/"cluster"
    cluster.mkdir()
    shutil.copy(ROOT/"cluster/finalize_cutoff.py", cluster/"finalize_cutoff.py")
    run = tmp_path/"outputs/cluster/full/juggle_walk/port/seed-1"
    run.mkdir(parents=True)
    checkpoint = run/"checkpoint.pt"
    torch.save(dict(model={"weight": torch.ones(1)}, is_physics=True, iteration=135000, steps=135000*4096,
                    config={"env": {"task": "juggle_walk", "seed": 1, "num_envs": 512},
                            "ppo": {"horizon": 8}}), checkpoint)
    (run/"evaluation.json").write_text(json.dumps(evaluation("juggle_walk", 135000*4096,
                                                           checkpoint=str(checkpoint))))
    # There are no train/evaluate entry points in this temporary project.
    # Success must come from verified saved data, with no extra training.
    subprocess.run([sys.executable, str(cluster/"finalize_cutoff.py"), "port", "juggle_walk"], check=True)
    result_path = tmp_path/"outputs/cluster/deadline-results/juggle_walk/port/seed-1/evaluation.json"
    result = json.loads(result_path.read_text())
    assert result["training_steps"] == 135000*4096
    assert result["study_phase"] == "cutoff" and not result["is_full_budget"]
    assert result["finalized_without_additional_training"]
    assert len(result["checkpoint_sha256"]) == 64
    subprocess.run([sys.executable, str(cluster/"finalize_cutoff.py"), "port", "juggle_walk"], check=True)


def test_cutoff_summary_does_not_call_unknown_budgets_matched(tmp_path):
    base = tmp_path/"outputs/cluster/deadline-results"
    for task in ("walk", "juggle_walk"):
        for method in ("original", "port"):
            folder = base/task/method/"seed-1"
            folder.mkdir(parents=True)
            value = evaluation(task, 409600000, full=True) if task == "walk" else (
                evaluation(task, None, [135500*4096, 135550*4096]) if method == "original"
                else evaluation(task, 135000*4096))
            (folder/"evaluation.json").write_text(json.dumps(value))
    env = dict(os.environ, PYTHONPATH=str(ROOT/"src"))
    subprocess.run([sys.executable, str(ROOT/"cluster/collect_cutoff.py")], cwd=tmp_path, env=env, check=True)
    walking = json.loads((base/"walk/comparison.json").read_text())
    juggling = json.loads((base/"juggle_walk/comparison.json").read_text())
    assert walking["matched_budget"] and walking["is_full_budget"]
    assert juggling["study_phase"] == "cutoff" and not juggling["matched_budget"]
    assert juggling["passes_point_estimate"] is None
    assert juggling["training_budgets"]["original"]["training_steps"] is None
    assert juggling["metrics"]["target_reward"]["paired_difference_ci95"] is None


def test_cutoff_submission_waits_for_all_outcomes_and_never_restarts_training(tmp_path):
    cluster = tmp_path/"cluster"
    cluster.mkdir()
    for name in ("submit_cutoff.py", "continue_deadline.py", "check_deadline.py"):
        shutil.copy(ROOT/"cluster"/name, cluster/name)
    base = tmp_path/"outputs/cluster"
    base.mkdir(parents=True)
    training = dict(zip(("original_walk", "port_walk", "original_juggle", "port_juggle"), ("101", "102", "103", "104")))
    jobs = {name: {"job_id": job_id} for name, job_id in training.items()}
    jobs["collection"] = {"job_id": "201"}
    (base/"continuation.json").write_text(json.dumps({"account": "EXAMPLE", "jobs": jobs}))
    (base/"port-juggle-recovery-job-id.txt").write_text("202")
    binary = tmp_path/"bin"
    binary.mkdir()
    mock = '''#!/usr/bin/env python3
import json, os, pathlib, sys
name = pathlib.Path(sys.argv[0]).name
with pathlib.Path(os.environ["MOCK_SLURM_LOG"]).open("a") as f:
    f.write(json.dumps([name]+sys.argv[1:])+chr(10))
if name == "squeue": print("RUNNING")
elif name == "sbatch": print("900")
'''
    for name in ("squeue", "sbatch", "scancel"):
        path = binary/name
        path.write_text(mock)
        path.chmod(0o755)
    log = tmp_path/"scheduler.jsonl"
    env = dict(os.environ, PATH=str(binary)+os.pathsep+os.environ["PATH"], MOCK_SLURM_LOG=str(log))
    command = [sys.executable, str(cluster/"submit_cutoff.py")]
    subprocess.run(command+["--dry-run"], env=env, check=True)
    assert not any(json.loads(row)[0] in ("sbatch", "scancel") for row in log.read_text().splitlines())
    subprocess.run(command, env=env, check=True)
    subprocess.run(command, env=env, check=True)
    rows = [json.loads(row) for row in log.read_text().splitlines()]
    submitted = [row for row in rows if row[0] == "sbatch"]
    assert len(submitted) == 1
    assert "--dependency=afterany:101:102:103:104" in submitted[0]
    assert submitted[0][-1] == "cluster/finalize_cutoff.sbatch"
    cancelled = [row for row in rows if row[0] == "scancel"]
    assert all(row[1] == "--state=PENDING" and row[2] in ("201", "202") for row in cancelled)
