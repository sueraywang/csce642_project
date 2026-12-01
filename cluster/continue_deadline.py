#!/usr/bin/env python3
"""Continue from verified smoke artifacts without depending on expired smoke job IDs.

Host Python 3.6+ only; no simulator, Torch, GPU or third-party Python imports.
Existing full port walking is reused. Each remaining run must fit its time limit.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from check_deadline import estimate, hours

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("walk", "original", 0, 100000), ("walk", "port", 1, 100000),
        ("juggle_walk", "original", 0, 140000), ("juggle_walk", "port", 1, 140000)]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def identifier(value):
    value = value.strip().split(";")[0]
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("Invalid job ID: " + repr(value))
    return value


def key(task, method):
    return method + "_" + ("walk" if task == "walk" else "juggle")


def verified_result(stage, task, method, steps):
    folder = Path("outputs/cluster")/stage/task/method
    status_path = folder/"seed-1-status.json"
    result_path = folder/"seed-1/evaluation.json"
    if not status_path.is_file() or not result_path.is_file():
        return False
    status = json.loads(status_path.read_text())
    result = json.loads(result_path.read_text())
    expected = dict(task=task, training_seed=1, training_steps=steps,
                    evaluation_seed=1001, episode_budget=500)
    return (status.get("state") == "complete" and result.get("is_physics") is True
            and all(result.get(name) == value for name, value in expected.items())
            and len(result.get("episodes", [])) == 100)


def require_live_job(job_id):
    result = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode or not result.stdout.strip():
        raise RuntimeError("Job " + job_id + " is absent from the queue and its full result is not verified. "
                           "Inspect sacct and logs before retrying; no replacement will be submitted.")


def submit(command, ledger, name, data, **details):
    # An interrupted sbatch call has an uncertain result. Preserve this state
    # rather than risking a duplicate submission on the next invocation.
    data["jobs"][name] = dict(details, state="submitting")
    save(ledger, data)
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode:
        data["jobs"].pop(name)
        save(ledger, data)
        raise RuntimeError(result.stderr.strip() or "sbatch failed")
    job_id = identifier(result.stdout)
    data["jobs"][name] = dict(details, state="submitted", job_id=job_id)
    save(ledger, data)
    print(name + ": " + job_id, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--account", required=True)
    p.add_argument("--original-walk-smoke", required=True)
    p.add_argument("--original-juggle-smoke", required=True)
    p.add_argument("--port-walk-smoke", required=True)
    p.add_argument("--port-juggle-smoke", required=True)
    p.add_argument("--walk-time", default="1-12:00:00")
    p.add_argument("--juggle-time", default="2-00:00:00")
    args = p.parse_args()
    os.chdir(str(ROOT))
    smoke_ids = {"original_walk": identifier(args.original_walk_smoke),
                 "original_juggle": identifier(args.original_juggle_smoke),
                 "port_walk": identifier(args.port_walk_smoke),
                 "port_juggle": identifier(args.port_juggle_smoke)}
    ledger = Path("outputs/cluster/continuation.json")
    port_id = identifier(Path("outputs/cluster/port-walk-full-job-id.txt").read_text())
    if ledger.exists():
        data = json.loads(ledger.read_text())
        if (data["smoke_ids"] != smoke_ids or data["account"] != args.account
                or data["jobs"]["port_walk"]["job_id"] != port_id):
            raise RuntimeError("Existing continuation ledger differs; inspect it before continuing")
        for name, job in data["jobs"].items():
            if job["state"] == "submitting":
                raise RuntimeError("Previous submission result is uncertain for " + name + "; inspect squeue before retrying")
    else:
        data = dict(schema_version=1, account=args.account, smoke_ids=smoke_ids,
                    jobs={"port_walk": dict(job_id=port_id, state="submitted", time="1-12:00:00")})
    # File records survive Slurm's short retention of finished array tasks.
    for task, method, index, iterations in RUNS:
        if not verified_result("smoke", task, method, 100*8*512):
            raise RuntimeError("Smoke not yet verified complete: " + method + " " + task
                               + ". Check its status/evaluation JSON and retry after completion.")
    report = dict(is_estimate=True, jobs=[], fits_requested_limits=True)
    for task, method, index, iterations in RUNS:
        name = key(task, method)
        requested = data["jobs"].get(name, {}).get("time",
                      args.walk_time if task == "walk" else args.juggle_time)
        path = Path("logs")/("composite-motion-%s_%d.log" % (smoke_ids[name], index))
        row = estimate(path.read_text(), method, iterations)
        row.update(task=task, method=method, requested_hours=hours(requested), smoke_log=str(path))
        row["fits_limit"] = row["estimated_job_hours"] <= row["requested_hours"]
        report["fits_requested_limits"] &= row["fits_limit"]
        report["jobs"].append(row)
        print("%s %s: %.2f estimated hours, %.0f-hour limit%s" % (
            method, task, row["estimated_job_hours"], row["requested_hours"],
            "" if row["fits_limit"] else " -- EXCEEDS LIMIT"), flush=True)
    report["estimated_gpu_hours"] = sum(row["estimated_job_hours"] for row in report["jobs"])
    report["estimated_grace_sus_at_80_per_gpu_hour"] = report["estimated_gpu_hours"]*80
    save(Path("outputs/cluster/deadline-estimate.json"), report)
    # Refuse to duplicate an existing full run even when its old job was purged.
    for task, method, index, iterations in RUNS:
        name = key(task, method)
        if name in data["jobs"]:
            if not verified_result("full", task, method, iterations*8*512):
                require_live_job(data["jobs"][name]["job_id"])
        elif (Path("outputs/cluster/full")/task/method/"seed-1").exists():
            raise RuntimeError("Untracked full output exists for " + name + "; inspect it before continuing")
    save(ledger, data)
    for row, (task, method, index, iterations) in zip(report["jobs"], RUNS):
        name = key(task, method)
        if name in data["jobs"] or not row["fits_limit"]:
            continue
        requested = args.walk_time if task == "walk" else args.juggle_time
        submit(["sbatch", "--parsable", "--account="+args.account, "--gres=gpu:a100:1",
                "--array="+str(index), "--time="+requested, "cluster/job.sbatch", "full", task],
               ledger, name, data, time=requested)
    if any(key(task, method) not in data["jobs"] for task, method, _, _ in RUNS):
        raise RuntimeError("Runs exceeding their time limits were not submitted. "
                           "Fitting runs are queued; inspect outputs/cluster/deadline-estimate.json.")
    if "collection" not in data["jobs"]:
        dependencies = [data["jobs"][key(task, method)]["job_id"]
                        for task, method, _, iterations in RUNS
                        if not verified_result("full", task, method, iterations*8*512)]
        command = ["sbatch", "--parsable", "--account="+args.account]
        if dependencies:
            command += ["--dependency=afterok:"+":".join(dependencies)]
        command += ["cluster/collect_deadline.sbatch"]
        submit(command, ledger, "collection", data)
    print("All four full runs accounted for. Collection job: " + data["jobs"]["collection"]["job_id"])
    print("Saved continuation ledger: " + str(ledger))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error))
