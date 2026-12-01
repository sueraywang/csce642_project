from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
from .config import ExperimentConfig, TaskConfig, PPOConfig
from .environment import CompositeEnv
from .networks import ActorCritic
from .trainer import load_checkpoint, seed_everything


def evaluate(checkpoint, output, backend="ovphysx", device="cuda:0", episodes=100, num_envs=32, seed=1001, render=False):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    saved = load_checkpoint(checkpoint, device)
    if saved["is_physics"] != (backend != "fixture"):
        raise ValueError("Fixture checkpoints cannot be evaluated as physics policies")
    config = ExperimentConfig(TaskConfig(**saved["config"]["env"]), PPOConfig(**saved["config"]["ppo"]))
    config.env.device, config.env.num_envs, config.env.seed = device, num_envs, seed
    seed_everything(seed)
    env = CompositeEnv(config.env, backend, render)
    model = ActorCritic(env.obs_dim, env.action_dim, len(config.env.objective_names)+(config.ppo.aggregation == "add"),
                        config.ppo.hidden).to(env.device)
    model.load_state_dict(saved["model"])
    model.eval()
    rows = []
    try:
        obs = env.reset_done()
        with torch.inference_mode():
            while len(rows) < episodes:
                actions = model.act(obs, deterministic=True)[0]
                _, _, _, _, info = env.step(actions)
                rows.extend(info["episodes"])
                obs = env.reset_done()
    finally:
        env.close()
    rows = rows[:episodes]
    metrics = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        metrics[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.}
    if config.env.task == "juggle_walk":
        metrics["catch_rate"] = {"mean": sum(r["catches"] for r in rows)/max(1, sum(r["catch_attempts"] for r in rows))}
    result = {"schema_version": 1, "is_physics": env.is_physics, "backend": backend,
              "task": config.env.task, "catch_mode": config.env.catch_mode, "aggregation": config.ppo.aggregation,
              "training_seed": saved["config"]["env"]["seed"], "evaluation_seed": seed,
              "training_steps": saved["steps"], "episode_budget": config.env.episode_steps,
              "episodes": rows, "metrics": metrics, "checkpoint": str(checkpoint), "config": asdict(config)}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result
