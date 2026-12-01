from pathlib import Path
import torch
from .motions import MotionLibrary
from .observations import ARM_LINKS, BODY_LINKS, History, pose_features
from .tasks import Cascade, TargetTask


class CompositeEnv:
    """Explicit reset API: step returns terminal observations before reset_done."""
    def __init__(self, cfg, backend="ovphysx", render=False):
        self.cfg = cfg
        self.library = MotionLibrary(list(Path(cfg.motion_dir).glob("walk_*.npz")), cfg.device)
        self.arm_library = (MotionLibrary(list(Path(cfg.motion_dir).glob("juggling_*.npz")), cfg.device)
                            if cfg.task == "juggle_walk" else None)
        if backend == "ovphysx":
            from .ov_backend import OvBackend
            self.backend = OvBackend(cfg, self.library, render)
        elif backend == "isaac":
            from .isaac_backend import IsaacBackend
            self.backend = IsaacBackend(cfg, self.library, render)
        elif backend == "fixture":
            from .backends import FixtureBackend
            self.backend = FixtureBackend(cfg, self.library)
        else:
            raise ValueError(backend)
        self.device = torch.device(cfg.device)
        self.is_physics = self.backend.is_physics
        self.body_names = self.library.body_names
        self.hands = [self.body_names.index(n) for n in ["left_hand", "right_hand"]]
        self.arm_ids = [self.body_names.index(n) for n in ARM_LINKS]
        self.body_ids = [self.body_names.index(n) for n in BODY_LINKS]
        self.torso_id = self.body_names.index("torso")
        self.history = History(cfg.num_envs, len(self.body_names), cfg.device)
        self.target = TargetTask(cfg)
        self.cascade = Cascade(cfg) if cfg.task == "juggle_walk" else None
        self.age = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
        self.pending = torch.ones(cfg.num_envs, dtype=torch.bool, device=cfg.device)
        self.episode_rewards = torch.zeros(cfg.num_envs, 2 if self.cascade else 1, device=cfg.device)
        self.episode_near = torch.zeros(cfg.num_envs, device=cfg.device)
        self.balls = torch.zeros(cfg.num_envs, 3, 13, device=cfg.device)
        self.action_dim = len(self.library.joint_names)
        self.obs_dim = 4*len(self.body_names)*13+4+(19 if self.cascade else 0)
        self.disc_dims = ([5*len(ARM_LINKS)*7, 5*len(BODY_LINKS)*7] if self.cascade
                          else [5*len(self.body_names)*7])
        self.reset_done()

    def reset_done(self):
        ids = self.pending.nonzero().flatten()
        if len(ids):
            window, joints = self.library.sample_reset(len(ids))
            self.history.reset(ids, window)
            self.age[ids] = 0
            self.episode_rewards[ids] = 0
            self.episode_near[ids] = 0
            state = self.history.tensor[:, -1]
            balls = self.cascade.reset(ids, state[:, self.hands]) if self.cascade else None
            if balls is not None:
                self.balls[ids] = balls
            self.backend.reset(ids, window[:, -1], joints, balls)
            self.target.reset(ids, state[:, 0])
            self.pending[ids] = False
        return self.observation()

    def observation(self):
        state = self.history.tensor[:, -1]
        pieces = [pose_features(self.history.tensor[:, -4:]).flatten(1),
                  self.target.observation(state[:, 0])]
        if self.cascade:
            pieces.append(self.cascade.observation(state[:, 0], self.balls))
        return torch.cat(pieces, -1)

    def discriminator_observations(self):
        history = self.history.tensor
        if self.cascade:
            return [pose_features(history, self.arm_ids, self.torso_id, False).flatten(1),
                    pose_features(history, self.body_ids, velocity=False).flatten(1)]
        return [pose_features(history, velocity=False).flatten(1)]

    def expert_observations(self, n):
        walk = self.library.sample_window(n)
        if self.cascade:
            arms = self.arm_library.sample_window(n, speed_range=(.8, 1.2))
            return [pose_features(arms, self.arm_ids, self.torso_id, False).flatten(1),
                    pose_features(walk, self.body_ids, velocity=False).flatten(1)]
        return [pose_features(walk, velocity=False).flatten(1)]

    @torch.no_grad()
    def step(self, actions):
        if self.pending.any():
            raise RuntimeError("Call reset_done() before stepping terminated environments")
        previous = self.history.tensor[:, -1, 0].clone()
        self.backend.step(actions, self.cascade)
        state, self.balls = self.backend.read()
        self.history.push(state)
        self.age += 1
        target_reward, near = self.target.reward(previous, state[:, 0])
        rewards = [target_reward]
        if self.cascade:
            hands = state[:, self.hands]
            self.cascade.advance(self.balls, hands, state[:, 0, 2], self.backend.contacts())
            if self.cfg.catch_mode != "contact":
                # Snap changes are made only to held balls; no deadline override
                # exists in the velocity-gated mode.
                corrected = self.cascade.attachments(self.balls, hands)
                self.backend.write_balls(corrected)
                self.balls = corrected
            rewards.insert(0, self.cascade.reward(hands))
        reward = torch.stack(rewards, -1)
        # All non-foot links obey the upstream height threshold.
        nonfeet = [i for i, name in enumerate(self.body_names) if name not in {"left_foot", "right_foot"}]
        contact = (self.backend.body_contact_forces()[:, nonfeet].abs() > 1.).any(-1)
        terminated = ((state[:, nonfeet, 2] < self.cfg.fall_height) & contact).any(-1) & (self.age > 1)
        invalid = ~torch.isfinite(state).all(dim=(-1, -2))
        if invalid.any():
            raise FloatingPointError("Non-finite simulator state")
        if self.cfg.task == "walk":
            distance = (self.target.target[:, :2]-state[:, 0, :2]).norm(dim=-1)
            terminated |= distance-self.target.initial_distance > 3
        truncated = (self.age >= self.cfg.episode_steps) & ~terminated
        self.pending = terminated | truncated
        self.episode_rewards += reward
        self.episode_near += near
        episodes = []
        for i in self.pending.nonzero().flatten().tolist():
            entry = {"length": int(self.age[i]), "fell": bool(terminated[i]),
                     "target_reward": float(self.episode_rewards[i, -1]/self.age[i]),
                     "target_success": float(self.episode_near[i]/self.age[i])}
            if self.cascade:
                entry.update(juggling_reward=float(self.episode_rewards[i, 0]/self.age[i]),
                             catches=float(self.cascade.catches[i]), catch_attempts=float(self.cascade.attempts[i]),
                             throws=float(self.cascade.throws[i]))
            episodes.append(entry)
        # Reward uses the old goal. Observations describe the next decision goal.
        self.target.advance(state[:, 0])
        return self.observation(), reward, terminated, truncated, {"episodes": episodes,
                "disc_obs": self.discriminator_observations()}

    def close(self):
        self.backend.close()
