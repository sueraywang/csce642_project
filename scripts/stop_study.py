#!/usr/bin/env python3
"""Request graceful stop of one verified project study controller."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    directory = args.study.resolve()
    path = directory/"status.json"
    state = json.loads(path.read_text())
    pid = state["pid"]
    command = Path(f"/proc/{pid}/cmdline")
    if not command.exists():
        print("Controller is no longer running.")
        return
    argv = [x.decode() for x in command.read_bytes().split(b"\0") if x]
    if not any(Path(item).name == "run_study.py" for item in argv) or "--output" not in argv:
        raise SystemExit("PID belongs to another program; refusing to signal it.")
    cwd = Path(f"/proc/{pid}/cwd").resolve()
    process_output = Path(argv[argv.index("--output")+1])
    process_output = (cwd/process_output).resolve() if not process_output.is_absolute() else process_output.resolve()
    if process_output != directory:
        raise SystemExit("Controller output path differs; refusing to signal it.")
    os.kill(pid, signal.SIGTERM)
    if state["state"] == "waiting":
        state["state"] = "stopped"
        state["stop_requested_unix"] = time.time()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2)+"\n")
        temporary.replace(path)
    print(f"Stop requested for {directory}. Active learner checkpoints are saved on graceful interruption.")


if __name__ == "__main__":
    main()
