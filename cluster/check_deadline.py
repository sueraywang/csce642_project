#!/usr/bin/env python3
"""Estimate long-run time from steady smoke update timings, without a GPU."""
import argparse
import json
from pathlib import Path
import re
import statistics


def hours(value):
    days, clock = value.split("-", 1) if "-" in value else ("0", value)
    parts = [int(v) for v in clock.split(":")]
    if len(parts) != 3:
        raise ValueError("Walltime must be [D-]HH:MM:SS")
    return int(days)*24 + parts[0] + parts[1]/60 + parts[2]/3600


def estimate(log, method, iterations):
    pattern = (r"Epoch:\s*(\d+).*?--\s*([0-9.]+)s" if method == "original"
               else r"iteration=(\d+).*?seconds=([0-9.]+)")
    samples = [float(seconds) for update, seconds in re.findall(pattern, log) if int(update) > 10]
    if len(samples) < 3:
        raise ValueError("Insufficient steady update timing samples in smoke log")
    seconds = statistics.median(samples[-20:])
    # Allow time for startup/evaluation; this remains an extrapolation, not a guarantee.
    return {"median_seconds_per_update": seconds,
            "estimated_training_hours": seconds*iterations/3600,
            "estimated_job_hours": seconds*iterations/3600+.5}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("walking_smoke_id")
    p.add_argument("juggling_smoke_id")
    p.add_argument("walking_limit")
    p.add_argument("juggling_limit")
    args = p.parse_args()
    report = {"is_estimate": True, "jobs": [], "fits_requested_limits": True}
    for task, job_id, iterations, limit in [
        ("walk", args.walking_smoke_id, 100000, hours(args.walking_limit)),
        ("juggle_walk", args.juggling_smoke_id, 140000, hours(args.juggling_limit))]:
        for index, method in [(0, "original"), (1, "port")]:
            path = Path("logs")/("composite-motion-%s_%d.log" % (job_id, index))
            row = estimate(path.read_text(), method, iterations)
            row.update(task=task, method=method, requested_hours=limit, smoke_log=str(path))
            row["fits_limit"] = row["estimated_job_hours"] <= limit
            report["jobs"].append(row)
            report["fits_requested_limits"] &= row["fits_limit"]
    report["estimated_gpu_hours"] = sum(row["estimated_job_hours"] for row in report["jobs"])
    report["estimated_grace_sus_at_80_per_gpu_hour"] = report["estimated_gpu_hours"]*80
    destination = Path("outputs/cluster/deadline-estimate.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)
    if not report["fits_requested_limits"]:
        raise SystemExit("Smoke timings exceed the requested limits. Full runs stay blocked; inspect the estimate before spending more SUs.")

if __name__ == "__main__":
    main()
