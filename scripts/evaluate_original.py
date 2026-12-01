#!/usr/bin/env python3
"""Run inside the original Isaac Gym environment, not the Isaac Lab environment."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("third_party/CompositeMotion_legacy"))
    p.add_argument("--task", choices=["walk", "juggle_walk"], default="walk")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--training-seed", type=int, required=True)
    budget_group = p.add_mutually_exclusive_group(required=True)
    budget_group.add_argument("--training-steps", type=int,
                   help="Measured transition budget of this checkpoint")
    budget_group.add_argument("--training-steps-bounds", type=int, nargs=2,
                   help="Conservative lower/upper bounds for a checkpoint with no saved epoch")
    budget_group.add_argument("--unknown-training-budget", action="store_true",
                   help="Evaluate without claiming an exact training budget")
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.training_steps is not None and args.training_steps <= 0:
        p.error("--training-steps must be positive")
    if args.training_steps_bounds is not None:
        lower, upper = args.training_steps_bounds
        if not 0 < lower <= upper:
            p.error("Training step bounds must be positive and ordered")
    from runtime import bootstrap
    bootstrap(legacy=True)
    source, checkpoint, output = args.source.resolve(), args.checkpoint.resolve(), args.output.resolve()
    sys.path.insert(0, str(source))
    os.chdir(source)
    # Isaac Gym must be imported before PyTorch.
    import env as original_env
    import torch
    import numpy as np
    from models import ACModel, Discriminator
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    name = "locomotion_walk.py" if args.task == "walk" else "juggling+locomotion_walk.py"
    spec = importlib.util.spec_from_file_location("original_config", source/"config"/name)
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    discriminators = {name: original_env.DiscriminatorConfig(**value) for name, value in conf.discriminators.items()}
    conf.env_params = dict(conf.env_params, graphics_device=-1)
    env = getattr(original_env, conf.env_cls)(args.num_envs, discriminators=discriminators,
                                             compute_device=args.device, **conf.env_params)
    env.eval()
    model = ACModel(env.state_dim, env.act_dim, env.goal_dim, len(discriminators)+env.rew_dim).to(env.device)
    model.discriminators = torch.nn.ModuleDict({name: Discriminator(dim) for name, dim in env.disc_dim.items()}).to(env.device)
    saved = torch.load(checkpoint/"ckpt" if checkpoint.is_dir() else checkpoint, map_location=env.device)
    model.load_state_dict(saved["model"])
    model.eval()
    env.reset()
    rewards = torch.zeros(args.num_envs, env.rew_dim, device=env.device)
    lengths = torch.zeros(args.num_envs, dtype=torch.long, device=env.device)
    rows = []
    with torch.no_grad():
        while len(rows) < args.episodes:
            obs, info = env.reset_done()
            actions = model.act(obs, info["ob_seq_lens"]-1)
            _, reward, done, info = env.step(actions)
            rewards += reward
            lengths += 1
            for i in done.nonzero().flatten().tolist():
                row = {"length": int(lengths[i]), "target_reward": float(rewards[i, -1]/lengths[i]),
                       "fell": bool(info["terminate"][i])}
                if env.rew_dim > 1:
                    row["juggling_reward"] = float(rewards[i, 0]/lengths[i])
                rows.append(row)
                rewards[i] = 0
                lengths[i] = 0
    rows = rows[:args.episodes]
    metrics = {k: {"mean": float(np.mean([r[k] for r in rows])),
                   "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.}
               for k in rows[0]}
    result = {"schema_version": 1, "is_physics": True, "backend": "isaacgym", "task": args.task,
              "catch_mode": "snap", "aggregation": "fixed", "training_seed": args.training_seed,
              "training_steps": args.training_steps,
              "training_steps_bounds": args.training_steps_bounds, "evaluation_seed": args.seed, "episode_budget": 500,
              "episodes": rows, "metrics": metrics, "checkpoint": str(checkpoint)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
