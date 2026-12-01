import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import pytest
from composite_motion.comparison import compare


def test_single_seed_requires_explicit_opt_in_and_has_no_uncertainty_interval(tmp_path):
    paths = []
    for method in ("original", "port"):
        path = tmp_path/(method+".json")
        path.write_text(json.dumps({
            "is_physics": True, "training_seed": 1, "training_steps": 409600000,
            "evaluation_seed": 1001, "episode_budget": 500, "task": "walk",
            "catch_mode": "snap", "episodes": [{}, {}],
            "metrics": {"target_reward": {"mean": .8}, "length": {"mean": 450.}}}))
        paths.append(path)
    with pytest.raises(ValueError, match="training seeds"):
        compare(paths[:1], paths[1:])
    result = compare(paths[:1], paths[1:], minimum_seeds=1)
    assert result["n_training_seeds"] == 1
    assert result["uncertainty"] == "not_estimated_single_seed"
    assert result["metrics"]["target_reward"]["paired_difference_ci95"] is None
    assert result["passes_point_estimate"]


def test_deadline_submission_dependencies_and_budgets_without_slurm(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cluster = tmp_path/"cluster"
    cluster.mkdir()
    shutil.copy(root/"cluster/submit_deadline.sh", cluster/"submit_deadline.sh")
    env = dict(os.environ, CLUSTER_ACCOUNT="EXAMPLE")
    result = subprocess.run(["bash", str(cluster/"submit_deadline.sh"), "--dry-run"],
                            env=env, capture_output=True, text=True, check=True)
    commands = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith("sbatch ")]
    assert len(commands) == 6
    assert all("--array=0-1%2" in command for command in [commands[i] for i in (0, 1, 3, 4)])
    assert "--time=1-12:00:00" in commands[3]
    assert "--time=1-16:00:00" in commands[4]
    assert "--dependency=afterok:SMOKE_WALK:SMOKE_JUGGLE" in commands[2]
    assert all("--dependency=afterok:TIMING_CHECK" in command for command in commands[3:5])
    assert commands[5][-1] == "cluster/collect_deadline.sbatch"


def test_smoke_timing_estimates_ignore_initial_compilation():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_deadline", Path(__file__).resolve().parents[1]/"cluster/check_deadline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    log = "iteration=1 seconds=100\n"+ "".join(f"iteration={i} seconds=0.9\n" for i in range(11, 15))
    result = module.estimate(log, "port", 100000)
    assert result["estimated_training_hours"] == pytest.approx(25)
    original = "".join(f"Epoch: {i}, Loss: 0 -- 1.0s\n" for i in (11, 21, 31, 41))
    assert module.estimate(original, "original", 100000)["estimated_training_hours"] == pytest.approx(100000/3600)
    assert module.hours("1-12:00:00") == 36
    with pytest.raises(ValueError, match="Insufficient"):
        module.estimate("", "port", 100000)


def test_actual_submission_wiring_uses_mock_slurm_and_prevents_duplicate_runs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cluster = tmp_path/"cluster"
    (cluster/"images").mkdir(parents=True)
    shutil.copy(root/"cluster/submit_deadline.sh", cluster/"submit_deadline.sh")
    for name in ("legacy.sif", "port.sif"):
        (cluster/"images"/name).touch()
    for name in ("data/motions/manifest.json", "third_party/CompositeMotion_legacy/compatibility.json"):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    binary = tmp_path/"bin"
    binary.mkdir()
    mock = binary/"sbatch"
    mock.write_text("""#!/usr/bin/env python3
import json, os, pathlib, sys
p = pathlib.Path(os.environ["MOCK_SLURM_LOG"])
rows = p.read_text().splitlines() if p.exists() else []
with p.open("a") as f:
    f.write(json.dumps(sys.argv[1:])+"\\n")
print(str(101+len(rows))+";example-cluster")
""")
    mock.chmod(0o755)
    log = tmp_path/"submitted.jsonl"
    env = dict(os.environ, CLUSTER_ACCOUNT="EXAMPLE",
               PATH=str(binary)+os.pathsep+os.environ["PATH"], MOCK_SLURM_LOG=str(log))
    subprocess.run(["bash", str(cluster/"submit_deadline.sh")], env=env, check=True, capture_output=True)
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(commands) == 6
    assert "--dependency=afterok:101:102" in commands[2]
    assert all("--dependency=afterok:103" in commands[i] for i in (3, 4))
    assert "--dependency=afterok:104:105" in commands[5]
    assert (tmp_path/"outputs/cluster/deadline-job-ids.txt").read_text().splitlines() == [str(i) for i in range(101, 107)]
    result = subprocess.run(["bash", str(cluster/"submit_deadline.sh")], env=env, capture_output=True)
    assert result.returncode == 2
    assert len(log.read_text().splitlines()) == 6


@pytest.mark.parametrize("slow_original_juggling", [False, True])
def test_continuation_reuses_port_walking_and_submits_only_fitting_runs(tmp_path, slow_original_juggling):
    import sys
    root = Path(__file__).resolve().parents[1]
    cluster = tmp_path/"cluster"
    cluster.mkdir()
    for name in ("continue_deadline.py", "check_deadline.py"):
        shutil.copy(root/"cluster"/name, cluster/name)
    base = tmp_path/"outputs/cluster"
    base.mkdir(parents=True)
    (base/"port-walk-full-job-id.txt").write_text("123\n")
    logs = tmp_path/"logs"
    logs.mkdir()
    for task, method, job_id, index in [
        ("walk", "original", "101", 0), ("juggle_walk", "original", "102", 0),
        ("walk", "port", "103", 1), ("juggle_walk", "port", "104", 1)]:
        folder = base/"smoke"/task/method
        (folder/"seed-1").mkdir(parents=True)
        (folder/"seed-1-status.json").write_text(json.dumps({"state": "complete"}))
        (folder/"seed-1/evaluation.json").write_text(json.dumps(dict(
            is_physics=True, task=task, training_seed=1, training_steps=409600,
            evaluation_seed=1001, episode_budget=500, episodes=[{}]*100)))
        seconds = 2.0 if slow_original_juggling and task == "juggle_walk" and method == "original" else 0.9
        lines = [("Epoch: %d, Loss: 0 -- %.2fs" if method == "original"
                  else "iteration=%d seconds=%.2f") % (i, seconds) for i in (11, 21, 31, 41)]
        (logs/("composite-motion-%s_%d.log" % (job_id, index))).write_text("\n".join(lines))
    binary = tmp_path/"bin"
    binary.mkdir()
    (binary/"squeue").write_text("#!/bin/sh\necho RUNNING\n")
    (binary/"squeue").chmod(0o755)
    (binary/"sbatch").write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
path = pathlib.Path(os.environ["MOCK_SLURM_LOG"])
rows = path.read_text().splitlines() if path.exists() else []
with path.open("a") as f: f.write(json.dumps(sys.argv[1:])+chr(10))
print(201+len(rows))
''')
    (binary/"sbatch").chmod(0o755)
    log = tmp_path/"submissions.jsonl"
    env = dict(os.environ, PATH=str(binary)+os.pathsep+os.environ["PATH"],
               MOCK_SLURM_LOG=str(log))
    command = [sys.executable, str(cluster/"continue_deadline.py"), "--account", "EXAMPLE",
               "--original-walk-smoke", "101", "--original-juggle-smoke", "102",
               "--port-walk-smoke", "103", "--port-juggle-smoke", "104"]
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    expected_count = 2 if slow_original_juggling else 4
    assert (first.returncode != 0) == slow_original_juggling, first.stderr
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(commands) == expected_count
    assert "--array=0" in commands[0] and commands[0][-1] == "walk"
    assert not any("--array=1" in row and row[-1] == "walk" for row in commands)
    if not slow_original_juggling:
        assert "--time=2-00:00:00" in commands[1]
        assert "--dependency=afterok:201:123:202:203" in commands[3]
    else:
        assert not any(row[-1] == "cluster/collect_deadline.sbatch" for row in commands)
        assert "EXCEEDS LIMIT" in first.stdout
    # Repeated invocation reuses tracked jobs rather than duplicating them.
    subprocess.run(command, env=env, capture_output=True, text=True)
    assert len(log.read_text().splitlines()) == expected_count

    # A checkpoint/evaluation file alone cannot override a failed run status.
    (base/"smoke/walk/original/seed-1-status.json").write_text(json.dumps({"state": "failed"}))
    failed = subprocess.run(command, env=env, capture_output=True, text=True)
    assert failed.returncode != 0 and "Smoke not yet verified" in failed.stderr
    assert len(log.read_text().splitlines()) == expected_count
