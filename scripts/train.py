#!/usr/bin/env python3
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Train Composite Motion with multi-critic PPO")
    p.add_argument("--config", type=Path)
    p.add_argument("--task", choices=["walk", "juggle_walk"])
    p.add_argument("--catch-mode", choices=["snap", "velocity", "contact"])
    p.add_argument("--aggregation", choices=["fixed", "add"])
    p.add_argument("--penalty-mode", choices=["interpolate", "r1"])
    p.add_argument("--backend", choices=["ovphysx", "isaac", "fixture"], default="ovphysx")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--render", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--initialize", type=Path)
    args = p.parse_args()
    from runtime import bootstrap
    bootstrap(args.backend)
    app = None
    if args.backend == "isaac":
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=not args.render, device=args.device).app
    print("Loading training modules", flush=True)
    import faulthandler
    faulthandler.enable()
    # Startup may involve first-use native compilation; show its Python stack
    # if it takes several minutes, without interrupting a healthy startup.
    faulthandler.dump_traceback_later(180, repeat=True)
    from composite_motion.config import ExperimentConfig
    from composite_motion.trainer import Trainer, load_checkpoint, seed_everything
    from composite_motion.environment import CompositeEnv
    config = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    if args.resume and not args.config:
        old = load_checkpoint(args.resume, "cpu")
        from composite_motion.config import TaskConfig, PPOConfig
        config = ExperimentConfig(TaskConfig(**old["config"]["env"]), PPOConfig(**old["config"]["ppo"]))
    for field in ("task", "catch_mode", "num_envs", "seed"):
        value = getattr(args, field)
        if value is not None:
            setattr(config.env, field, value)
    config.env.device = args.device
    for field in ("aggregation", "penalty_mode", "iterations"):
        value = getattr(args, field)
        if value is not None:
            setattr(config.ppo, field, value)
    config.env.__post_init__()
    config.ppo.__post_init__()
    seed_everything(config.env.seed)
    env = None
    try:
        print("Creating environment:", args.backend, config.env.task, config.env.num_envs, flush=True)
        env = CompositeEnv(config.env, args.backend, args.render)
        faulthandler.cancel_dump_traceback_later()
        print("Environment ready; starting training", flush=True)
        path = Trainer(env, config, args.output, args.resume, args.initialize).run()
        print(f"Checkpoint: {path}")
    except BaseException:
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.flush()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        if env:
            env.close()
        if app:
            app.close()


if __name__ == "__main__":
    main()
