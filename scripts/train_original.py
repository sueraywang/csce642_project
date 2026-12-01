#!/usr/bin/env python3
"""Launch an upstream run with an explicit seed and transition budget.

Uses only the syntax-compatibility copy produced by prepare_legacy.py. Execute
with the isolated legacy Python environment; this wrapper never imports torch.
"""
import argparse
import json
from pathlib import Path
import subprocess
import signal
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["walk", "juggle_walk"], default="walk")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from runtime import bootstrap
    bootstrap(legacy=True)
    root = Path(__file__).resolve().parents[1]
    source = root/"third_party/CompositeMotion_legacy"
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Legacy output already exists; use a fresh output directory")
    generated = root/"outputs/legacy_configs"
    generated.mkdir(parents=True, exist_ok=True)
    config = generated/f"{args.task}-seed{args.seed}-{args.iterations}-{args.num_envs}.py"
    original = source/"config"/("locomotion_walk.py" if args.task == "walk" else "juggling+locomotion_walk.py")
    content = original.read_text()+"\ntraining_params.update("+repr(dict(
        max_epochs=args.iterations, num_envs=args.num_envs, batch_size=args.batch_size,
        save_interval=args.iterations, log_interval=10 if args.iterations >= 10 else 1))+")\n"
    # Training uses proprioception only. Disable the graphics context on compute
    # nodes, matching NVIDIA's headless/no-camera configuration.
    content += "\nenv_params['graphics_device'] = -1\n"
    config.write_text(content)
    print("Launching original learner with graphics_device=-1 (headless)", flush=True)
    result = subprocess.run([sys.executable, "-u", "-X", "faulthandler", str(source/"main.py"), str(config), "--seed", str(args.seed),
                             "--ckpt", str(output)], cwd=source)
    if result.returncode:
        if result.returncode < 0:
            print("Original learner terminated by " + signal.Signals(-result.returncode).name,
                  file=sys.stderr, flush=True)
            raise SystemExit(128 - result.returncode)
        raise SystemExit(result.returncode)
    checkpoint = output/f"ckpt-{args.iterations}"
    if not checkpoint.exists():
        raise SystemExit("Legacy runner did not produce the requested checkpoint")
    metadata = {"backend": "isaacgym", "is_physics": True, "task": args.task,
                "training_seed": args.seed, "training_steps": args.iterations*8*args.num_envs,
                "iterations": args.iterations, "num_envs": args.num_envs, "horizon": 8,
                "graphics_device": -1,
                "compatibility": json.loads((source/"compatibility.json").read_text()),
                "checkpoint": str(checkpoint)}
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(checkpoint)


if __name__ == "__main__":
    main()
