import torch
from .math import conjugate, heading_inverse, multiply, rotate

ARM_LINKS = ["right_upper_arm", "right_lower_arm", "right_hand", "left_upper_arm", "left_lower_arm", "left_hand"]
BODY_LINKS = ["pelvis", "torso", "head", "right_thigh", "right_shin", "right_foot", "left_thigh", "left_shin", "left_foot"]


def pose_features(history, links=None, parent=None, velocity=True):
    """[N,T,B,13] -> [N,T,B*(13 or 7)], latest root heading or per-frame torso."""
    state = history if links is None else history[:, :, links]
    if parent is None:
        origin = history[:, -1:, :1, :3].clone()
        origin[..., 2] = 0
        inv = heading_inverse(history[:, -1:, :1, 3:7])
    else:
        origin = history[:, :, parent:parent+1, :3]
        inv = conjugate(history[:, :, parent:parent+1, 3:7])
    pos = rotate(inv, state[..., :3] - origin)
    quat = multiply(inv.expand(*state.shape[:-1], 4), state[..., 3:7])
    quat = torch.where(quat[..., :1] < 0, -quat, quat)
    parts = [pos, quat]
    if velocity:
        parts += [rotate(inv, state[..., 7:10]), rotate(inv, state[..., 10:13])]
    return torch.cat(parts, -1).flatten(2)


def target_features(root, target, timer, dt, max_speed):
    delta = target - root[:, :3]
    delta[:, 2] = 0
    local = rotate(heading_inverse(root[:, 3:7]), delta)
    distance = local[:, :2].norm(dim=-1, keepdim=True)
    direction = local[:, :2] / distance.clamp_min(1e-5)
    speed = (distance / (timer[:, None].clamp_min(1)*dt)).clamp(max=max_speed)
    return torch.cat((direction, speed, (distance/3).clamp(max=1.5)), -1)


def juggling_features(root, balls, indices, caught, phase):
    """Three selected balls x (position, velocity), plus throw phase = 19."""
    selected = balls[torch.arange(len(root), device=root.device)[:, None], indices]
    origin = root[:, None, :3].clone()
    origin[..., 2] = 0
    inv = heading_inverse(root[:, None, 3:7])
    result = torch.cat((rotate(inv, selected[..., :3]-origin), rotate(inv, selected[..., 7:10])), -1)
    result[:, :2] = torch.where(caught[..., None], torch.zeros_like(result[:, :2]), result[:, :2])
    return torch.cat((result.flatten(1), phase[:, None]), -1)


class History:
    def __init__(self, num_envs, num_bodies, device, length=5):
        self.tensor = torch.zeros(num_envs, length, num_bodies, 13, device=device)

    def reset(self, ids, frames):
        self.tensor[ids] = frames

    def push(self, state):
        self.tensor = torch.cat((self.tensor[:, 1:], state[:, None]), 1)
