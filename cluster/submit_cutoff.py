#!/usr/bin/env python3
"""Queue evaluation after the current jobs end, with no further training."""
import argparse
import json
from pathlib import Path
import subprocess
import os
from continue_deadline import identifier, submit

ROOT = Path(__file__).resolve().parents[1]


def active(job_id):
    result = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    return result.returncode == 0 and bool(result.stdout.strip())


def ended(job_id):
    result = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job_id, "--format=State"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    states = [line.split("|")[0].split()[0].rstrip("+") for line in result.stdout.splitlines() if line.strip()]
    terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"}
    return result.returncode == 0 and bool(states) and all(state in terminal for state in states)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    os.chdir(str(ROOT))
    previous = json.loads(Path("outputs/cluster/continuation.json").read_text())
    names = ("original_walk", "port_walk", "original_juggle", "port_juggle")
    training_ids = [identifier(previous["jobs"][name]["job_id"]) for name in names]
    if len(set(training_ids)) != 4:
        raise ValueError("Expected four distinct existing training jobs")
    ledger = Path("outputs/cluster/cutoff-finalizer.json")
    data = json.loads(ledger.read_text()) if ledger.is_file() else dict(
        schema_version=1, training_jobs=training_ids, additional_training=False, jobs={})
    if data["training_jobs"] != training_ids:
        raise RuntimeError("Cutoff ledger refers to different training jobs; inspect it")
    existing = data["jobs"].get("finalizer")
    if existing and existing["state"] == "submitting":
        raise RuntimeError("Previous finalizer submission result is uncertain; inspect squeue before retrying")
    if not existing:
        dependencies = []
        for job_id in training_ids:
            if active(job_id):
                dependencies.append(job_id)
            elif not ended(job_id):
                raise RuntimeError("Cannot verify that training job "+job_id+" has ended")
        command = ["sbatch", "--parsable", "--account="+previous["account"]]
        if dependencies:
            command += ["--dependency=afterany:"+":".join(dependencies)]
        command += ["cluster/finalize_cutoff.sbatch"]
        if args.dry_run:
            print(" ".join(command))
        else:
            submit(command, ledger, "finalizer", data, evaluation_only=True, time="01:00:00")
    else:
        print("Reusing finalizer:", existing["job_id"])
    # Cancel only pending follow-up jobs; current training jobs are untouched.
    followups = []
    if "collection" in previous["jobs"]:
        followups.append(identifier(previous["jobs"]["collection"]["job_id"]))
    backup = Path("outputs/cluster/port-juggle-recovery-job-id.txt")
    if backup.is_file():
        followups.append(identifier(backup.read_text()))
    if any(job_id in training_ids for job_id in followups):
        raise RuntimeError("A follow-up ID overlaps a training ID; inspect the job records")
    for job_id in set(followups):
        if args.dry_run:
            print("Pending follow-up to cancel:", job_id)
        else:
            result = subprocess.run(["scancel", "--state=PENDING", job_id],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True)
            if result.returncode and active(job_id):
                raise RuntimeError("Could not cancel pending follow-up "+job_id+": "+result.stderr.strip())
            print("Pending follow-up cleanup:", job_id)
    print("Current training limits are unchanged. Finalizer evaluates saved checkpoints only.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error))
