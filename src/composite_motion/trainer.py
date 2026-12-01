from dataclasses import asdict
from pathlib import Path
import json
import hashlib
from importlib.metadata import version, PackageNotFoundError
import platform
import random
import time
import numpy as np
import torch
from .networks import ActorCritic, Discriminator, DifferentialAggregator, discriminator_loss
from .ppo import PPO, aggregate_advantages, generalized_advantage


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_checkpoint(path, device):
    # Local project checkpoints contain Python/NumPy RNG state; do not load
    # checkpoints from untrusted sources.
    return torch.load(path, map_location=device, weights_only=False)


def transfer_actor(model, checkpoint):
    """Walk -> juggling: preserve proprioception/target inputs; zero new inputs."""
    state = checkpoint["model"]
    old = state["actor.0.weight"]
    new = model.actor[0].weight
    if old.shape[0] != new.shape[0] or old.shape[1] > new.shape[1]:
        raise ValueError("Incompatible actor sizes for incremental initialization")
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if name.startswith("actor.") or name == "log_std":
                if name == "actor.0.weight":
                    value.zero_()
                    value[:, :old.shape[1]].copy_(old)
                elif name in state and value.shape == state[name].shape:
                    value.copy_(state[name])
            elif name in {"normalizer.mean", "normalizer.var"}:
                value[:len(state[name])].copy_(state[name])
            elif name == "normalizer.count":
                value.copy_(state[name])


class Trainer:
    def __init__(self, env, config, output, resume=None, initialize=None):
        self.env, self.config = env, config
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output/"config.json").exists() and resume is None:
            raise FileExistsError(f"Run already exists: {self.output}; choose a new output or --resume")
        cfg = config.ppo
        objectives = len(config.env.objective_names)
        self.num_styles = len(env.disc_dims)
        self.model = ActorCritic(env.obs_dim, env.action_dim,
                                objectives+(cfg.aggregation == "add"), cfg.hidden).to(env.device)
        self.ppo = PPO(self.model, cfg)
        self.discs = [Discriminator(d, cfg.disc_hidden).to(env.device) for d in env.disc_dims]
        self.disc_opts = [torch.optim.Adam(d.parameters(), lr=cfg.disc_lr) for d in self.discs]
        self.aggregator = (DifferentialAggregator(objectives, cfg.disc_hidden).to(env.device)
                           if cfg.aggregation == "add" else None)
        self.agg_opt = torch.optim.Adam(self.aggregator.parameters(), lr=cfg.disc_lr) if self.aggregator else None
        self.iteration, self.steps = 0, 0
        self.episodes_seen = 0
        if resume:
            self.restore(resume)
        elif initialize:
            transfer_actor(self.model, load_checkpoint(initialize, env.device))
        config.save(self.output/"config.json")
        metadata = {"backend": getattr(env.backend, "backend_name", "isaac" if env.is_physics else "fixture"), "is_physics": env.is_physics,
                    "torch": torch.__version__, "device": str(env.device), "seed": config.env.seed,
                    "gpu": torch.cuda.get_device_name(env.device) if env.device.type == "cuda" else None,
                    "objective_names": config.env.objective_names, "resume": str(resume) if resume else None,
                    "initialized_from": str(initialize) if initialize else None}
        metadata["python"] = platform.python_version()
        metadata["packages"] = {}
        for name in ("torch", "numpy", "scipy", "isaacsim", "isaaclab", "isaaclab_ov", "ovphysx", "ovstage", "warp-lang"):
            try:
                metadata["packages"][name] = version(name)
            except PackageNotFoundError:
                pass
        source_files = sorted(Path(__file__).resolve().parent.glob("*.py"))
        fingerprint = hashlib.sha256()
        for source in source_files:
            fingerprint.update(source.name.encode())
            fingerprint.update(source.read_bytes())
        metadata["source_sha256"] = fingerprint.hexdigest()
        manifest = Path(config.env.motion_dir)/"manifest.json"
        if manifest.exists():
            metadata["motion_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (self.output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")

    def restore(self, path):
        saved = load_checkpoint(path, self.env.device)
        if saved["config"]["env"]["task"] != self.config.env.task:
            raise ValueError("Use --initialize, not --resume, to change tasks")
        if saved["is_physics"] != self.env.is_physics:
            raise ValueError("Cannot resume a fixture checkpoint as a physics experiment")
        for field in ("catch_mode", "control_hz", "physics_substeps", "throw_interval", "dwell_time"):
            if saved["config"]["env"][field] != getattr(self.config.env, field):
                raise ValueError(f"Resume changes task semantics: {field}")
        for field in ("aggregation", "hidden", "disc_hidden"):
            old, new = saved["config"]["ppo"][field], getattr(self.config.ppo, field)
            if field.endswith("hidden"):
                old, new = tuple(old), tuple(new)
            if old != new:
                raise ValueError(f"Resume changes model structure: {field}")
        self.model.load_state_dict(saved["model"])
        self.ppo.optimizer.load_state_dict(saved["optimizer"])
        for d, opt, ds, os in zip(self.discs, self.disc_opts, saved["discriminators"], saved["disc_optimizers"], strict=True):
            d.load_state_dict(ds)
            opt.load_state_dict(os)
        if self.aggregator:
            self.aggregator.load_state_dict(saved["aggregator"])
            self.agg_opt.load_state_dict(saved["agg_optimizer"])
        self.iteration, self.steps = saved["iteration"], saved["steps"]
        self.episodes_seen = saved.get("episodes_seen", 0)
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"].cpu())
        if self.env.device.type == "cuda" and saved["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["rng"]["cuda"]])
        # Physics solver internals are not serialized; resume starts new episodes.
        self.env.pending.fill_(True)

    def save(self):
        payload = {"format_version": 1, "config": asdict(self.config), "model": self.model.state_dict(),
                   "optimizer": self.ppo.optimizer.state_dict(),
                   "discriminators": [d.state_dict() for d in self.discs],
                   "disc_optimizers": [o.state_dict() for o in self.disc_opts],
                   "aggregator": self.aggregator.state_dict() if self.aggregator else None,
                   "agg_optimizer": self.agg_opt.state_dict() if self.agg_opt else None,
                   "iteration": self.iteration, "steps": self.steps, "episodes_seen": self.episodes_seen,
                   "is_physics": self.env.is_physics,
                   "backend": getattr(self.env.backend, "backend_name", "isaac" if self.env.is_physics else "fixture"),
                   "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                           "torch": torch.get_rng_state(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        path = self.output/"checkpoint.pt"
        temp = path.with_suffix(".tmp")
        torch.save(payload, temp)
        temp.replace(path)
        return path

    def train_discriminators(self, fake):
        cfg = self.config.ppo
        metrics = {}
        # Normalizers change before training/reward computation, then stay frozen.
        for k, (disc, opt, samples) in enumerate(zip(self.discs, self.disc_opts, fake)):
            expert = self.env.expert_observations(len(samples))[k]
            disc.normalizer.update(torch.cat((expert, samples)))
            losses = []
            for _ in range(cfg.disc_steps):
                for ids in torch.randperm(len(samples), device=self.env.device).split(cfg.batch_size):
                    loss, detail = discriminator_loss(disc, expert[ids], samples[ids],
                                                      cfg.gradient_penalty, cfg.penalty_mode)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), cfg.max_grad_norm)
                    opt.step()
                    losses.append(loss.item())
            metrics[f"discriminator_{k}_loss"] = float(np.mean(losses))
            metrics[f"discriminator_{k}_gp"] = detail["gp"]
        return metrics

    def run(self):
        from torch.utils.tensorboard import SummaryWriter
        cfg, env = self.config.ppo, self.env
        writer = SummaryWriter(str(self.output/"tensorboard"))
        obs = env.reset_done()
        try:
            while self.iteration < cfg.iterations:
                start = time.monotonic()
                # Freeze policy normalization throughout rollout AND PPO update.
                self.model.normalizer.update(obs)
                records = {name: [] for name in ("obs", "raw", "lp", "value", "next_value", "task", "term", "trunc")}
                fake = [[] for _ in self.discs]
                episodes = []
                for _ in range(cfg.horizon):
                    with torch.no_grad():
                        action, raw, lp, value = self.model.act(obs)
                    next_obs, task, term, trunc, info = env.step(action)
                    with torch.no_grad():
                        next_value = self.model.value(next_obs)
                    for name, data in zip(records, (obs, raw, lp, value, next_value, task, term, trunc), strict=True):
                        records[name].append(data.detach().clone())
                    for k, sample in enumerate(info["disc_obs"]):
                        fake[k].append(sample.detach())
                    episodes.extend(info["episodes"])
                    obs = env.reset_done()
                data = {k: torch.stack(v) for k, v in records.items()}
                fake = [torch.cat(samples) for samples in fake]
                metrics = self.train_discriminators(fake)
                with torch.no_grad():
                    style = torch.stack([d.reward(x) for d, x in zip(self.discs, fake)], -1)
                    rewards = torch.cat((style.reshape(cfg.horizon, env.cfg.num_envs, -1), data["task"]), -1)
                if self.aggregator:
                    shortfall = self.aggregator.shortfalls(rewards.flatten(0, 1), self.num_styles).detach()
                    zeros = torch.zeros_like(shortfall)
                    self.aggregator.normalizer.update(torch.cat((shortfall, zeros)))
                    for ids in torch.randperm(len(shortfall), device=env.device).split(cfg.batch_size):
                        loss, _ = discriminator_loss(self.aggregator, zeros[ids], shortfall[ids],
                                                     cfg.gradient_penalty, cfg.penalty_mode)
                        self.agg_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.aggregator.parameters(), cfg.max_grad_norm)
                        self.agg_opt.step()
                    metrics["aggregator_loss"] = loss.item()
                    with torch.no_grad():
                        scalar = self.aggregator.reward(shortfall).reshape(cfg.horizon, env.cfg.num_envs, 1)
                        rewards = torch.cat((rewards, scalar), -1)
                with torch.no_grad():
                    rewards[data["term"]] = cfg.terminate_reward
                    advantage, returns = generalized_advantage(rewards, data["value"], data["next_value"],
                        data["term"], data["trunc"], cfg.gamma, cfg.gae_lambda)
                    weights = self.config.env.weights if not self.aggregator else [0.]*(rewards.shape[-1]-1)+[1.]
                    policy_advantage = aggregate_advantages(advantage, weights)
                metrics.update(self.ppo.update(data["obs"].flatten(0, 1), data["raw"].flatten(0, 1),
                    data["lp"].flatten(), returns.flatten(0, 1), policy_advantage))
                self.iteration += 1
                self.steps += cfg.horizon*env.cfg.num_envs
                self.episodes_seen += len(episodes)
                metrics.update(iteration=self.iteration, steps=self.steps, episodes_seen=self.episodes_seen,
                               seconds=time.monotonic()-start, is_physics=env.is_physics)
                for k, name in enumerate(self.config.env.objective_names):
                    metrics[f"reward/{name}"] = rewards[..., k].mean().item()
                if episodes:
                    for name in episodes[0]:
                        metrics[f"episode/{name}"] = float(np.mean([e[name] for e in episodes]))
                with (self.output/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics, allow_nan=False)+"\n")
                for name, value in metrics.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar(name, value, self.steps)
                print(f"iteration={self.iteration} steps={self.steps} policy={metrics['policy_loss']:.4f} value={metrics['value_loss']:.4f} seconds={metrics['seconds']:.2f}", flush=True)
                if self.iteration % cfg.checkpoint_interval == 0:
                    self.save()
            self.save()
        except KeyboardInterrupt:
            self.save()
            print("Interrupted; learner checkpoint saved.", flush=True)
            raise
        finally:
            writer.close()
        return self.output/"checkpoint.pt"
