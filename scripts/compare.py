#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from composite_motion.comparison import compare


def main():
    p = argparse.ArgumentParser(description="Check the proposal's matched-seed 10% reproduction target")
    p.add_argument("--baseline", nargs="+", required=True)
    p.add_argument("--candidate", nargs="+", required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/comparison.json"))
    args = p.parse_args()
    result = compare(args.baseline, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
