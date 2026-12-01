from pathlib import Path
import json
import numpy as np
import torch
from .math import slerp


class MotionLibrary:
    """Safe, prepared NPZ motion archive. No executable pickle loads at runtime."""
    def __init__(self, paths, device="cpu"):
        if not paths:
            raise FileNotFoundError("No prepared motions. Run scripts/prepare_motions.py first.")
        self.device = torch.device(device)
        self.clips = []
        self.body_names = self.joint_names = None
        lengths = []
        for path in sorted(map(Path, paths)):
            with np.load(path, allow_pickle=False) as f:
                names = json.loads(str(f["metadata"]))
                if self.body_names is None:
                    self.body_names, self.joint_names = names["body_names"], names["joint_names"]
                if (names["body_names"], names["joint_names"]) != (self.body_names, self.joint_names):
                    raise ValueError("Motion skeletons do not match")
                state = torch.as_tensor(f["body_state"], device=self.device)
                joint = torch.as_tensor(f["joint_state"], device=self.device)
                fps = float(f["fps"])
                if state.ndim != 3 or state.shape[-1] != 13 or len(state) < 6 or not torch.isfinite(state).all():
                    raise ValueError(f"Invalid body state in {path}")
                self.clips.append((state, joint, fps))
                lengths.append((len(state)-1)/fps)
        self.lengths = torch.tensor(lengths, device=self.device)
        self.probabilities = self.lengths/self.lengths.sum()

    def sample_times(self, n, history=5, dt=1/30, speed=None):
        ids = torch.multinomial(self.probabilities, n, replacement=True)
        speed = torch.ones(n, device=self.device) if speed is None else speed
        start = (history-1)*dt*speed
        if (self.lengths[ids] < start).any():
            raise ValueError("A motion is too short for the requested history")
        times = start + torch.rand(n, device=self.device)*(self.lengths[ids]-start)
        return ids, times

    def state(self, ids, times):
        state = torch.empty(len(ids), len(self.body_names), 13, device=self.device)
        joint = torch.empty(len(ids), len(self.joint_names), 2, device=self.device)
        for i, (s, j, fps) in enumerate(self.clips):
            mask = ids == i
            if not mask.any():
                continue
            frame = (times[mask]*fps).clamp(0, len(s)-1)
            lo = frame.long()
            hi = (lo+1).clamp(max=len(s)-1)
            a = (frame-lo)[:, None, None]
            value = torch.lerp(s[lo], s[hi], a)
            value[..., 3:7] = slerp(s[lo, :, 3:7], s[hi, :, 3:7], a)
            state[mask] = value
            joint[mask] = torch.lerp(j[lo], j[hi], a)
        return state, joint

    def sample_window(self, n, history=5, dt=1/30, speed_range=(1., 1.)):
        speed = torch.empty(n, device=self.device).uniform_(*speed_range)
        ids, end = self.sample_times(n, history, dt, speed)
        frames = [self.state(ids, end-(history-1-k)*dt*speed)[0] for k in range(history)]
        result = torch.stack(frames, 1)
        result[..., 7:13] *= speed[:, None, None, None]
        return result

    def sample_reset(self, n):
        ids, end = self.sample_times(n)
        window = torch.stack([self.state(ids, end-(4-k)/30)[0] for k in range(5)], 1)
        _, joints = self.state(ids, end)
        # Recenter trajectories so worlds do not overlap.
        offset = window[:, -1:, :1, :2].clone()
        window[..., :2] -= offset
        return window, joints
