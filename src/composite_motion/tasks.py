"""Vectorized target and three-ball cascade logic, shared by both backends."""
import torch
from .math import rotate
from .observations import target_features, juggling_features


class TargetTask:
    def __init__(self, cfg):
        self.cfg = cfg
        self.target = torch.zeros(cfg.num_envs, 3, device=cfg.device)
        self.timer = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
        self.initial_distance = torch.zeros(cfg.num_envs, device=cfg.device)

    @property
    def max_speed(self):
        return 1.5 if self.cfg.task == "walk" else 1.2

    def reset(self, ids, root):
        n, cfg = len(ids), self.cfg
        self.timer[ids] = torch.randint(cfg.target_timer_min, cfg.target_timer_max, (n,), device=cfg.device)
        speed = torch.ones(n, device=cfg.device)
        if cfg.task == "walk":
            speed = torch.nn.init.trunc_normal_(torch.empty(n, device=cfg.device), mean=1., std=.25, a=0., b=1.25)
        angle = torch.rand(n, device=cfg.device)*2*torch.pi
        if cfg.task == "juggle_walk":
            w, x, y, z = root[ids, 3:7].unbind(-1)
            heading = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            angle = heading+(torch.rand(n, device=cfg.device)-.5)*(2*torch.pi/3)
        distance = (speed*self.timer[ids]*cfg.dt).clamp_min(.5)
        self.target[ids] = root[ids, :3]
        self.target[ids, 0] += distance*torch.cos(angle)
        self.target[ids, 1] += distance*torch.sin(angle)
        self.target[ids, 2] = 0
        self.initial_distance[ids] = distance

    def reward(self, previous_root, root):
        delta = self.target-previous_root[:, :3]
        delta[:, 2] = 0
        dist = delta.norm(dim=-1)
        desired_speed = (dist/(self.timer.clamp_min(1)*self.cfg.dt)).clamp(
            min=1.2 if self.cfg.task == "walk" else 1., max=self.max_speed)
        desired_speed = torch.minimum(desired_speed, dist/self.cfg.dt).clamp_min(1e-4)
        desired = delta[:, :2]/dist[:, None].clamp_min(1e-5)*desired_speed[:, None]
        velocity = (root[:, :2]-previous_root[:, :2])/self.cfg.dt
        reward = torch.exp(-3*(velocity-desired).square().sum(-1)/desired_speed.square())
        distance = (self.target[:, :2]-root[:, :2]).norm(dim=-1)
        radius = .5 if self.cfg.task == "walk" else .75
        reward = torch.where(distance < radius, torch.ones_like(reward), reward)
        return reward, distance < radius

    def advance(self, root):
        self.timer -= 1
        ids = (self.timer <= 0).nonzero().flatten()
        if len(ids):
            self.reset(ids, root)

    def observation(self, root):
        return target_features(root, self.target, self.timer, self.cfg.dt, self.max_speed)


class Cascade:
    """Alternating 3-ball cascade; release inherits actual palm velocity.

    Snap baseline includes the original forced deadline catch, but records misses
    before attachment. Velocity gating never forces catches. Contact mode NEVER
    writes ball state after reset; only the physics engine can hold/release it.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        n, d = cfg.num_envs, cfg.device
        self.env_ids = torch.arange(n, device=d)
        self.owner = torch.full((n, 3), -1, dtype=torch.long, device=d)
        self.release_count = torch.zeros(n, dtype=torch.long, device=d)
        self.timer = torch.zeros(n, 2, dtype=torch.long, device=d)
        self.target = torch.zeros(n, 2, dtype=torch.long, device=d)
        self.miss = torch.zeros(n, 2, dtype=torch.bool, device=d)
        self.distance = torch.zeros(n, 2, device=d)
        self.v_out = torch.zeros(n, 2, device=d)
        self.height_out = torch.zeros(n, 3, device=d)
        self.catches = torch.zeros(n, device=d)
        self.attempts = torch.zeros(n, device=d)
        self.throws = torch.zeros(n, device=d)
        self.eligible = torch.zeros(n, 3, dtype=torch.bool, device=d)
        self.supported = torch.zeros(n, 3, 2, dtype=torch.bool, device=d)

    @property
    def target_vertical_speed(self):
        return .5*9.81*((self.cfg.throw_interval//2)*3-self.cfg.dwell_time)*self.cfg.dt

    def palms(self, hands):
        result = hands.clone()
        offset = torch.zeros_like(hands[..., :3])
        # Contact cup geometry is built around this local point.
        offset[..., 2] = .09 if self.cfg.catch_mode == "contact" else 0.
        offset_w = rotate(hands[..., 3:7], offset)
        result[..., :3] += offset_w
        result[..., 7:10] += torch.linalg.cross(hands[..., 10:13], offset_w, dim=-1)
        return result

    def reset(self, ids, hands):
        hands = self.palms(hands)
        self.owner[ids] = torch.tensor([0, 1, 0], device=self.cfg.device)
        self.release_count[ids] = 0
        self.timer[ids, 0] = self.cfg.throw_interval//2
        self.timer[ids, 1] = self.cfg.throw_interval
        self.target[ids] = torch.tensor([0, 1], device=self.cfg.device)
        self.miss[ids] = False
        self.distance[ids] = 0
        self.v_out[ids] = self.target_vertical_speed
        self.catches[ids] = self.attempts[ids] = self.throws[ids] = 0
        self.eligible[ids] = False
        self.supported[ids] = False
        balls = hands[ids][:, [0, 1, 0]].clone()
        if self.cfg.catch_mode == "contact":
            # Start two balls in the cups and one above a cup, without overlap.
            balls[:, 2, 2] += 2.1*self.cfg.ball_radius
            self.owner[ids] = -1
        self.height_out[ids] = balls[..., 2]
        return balls

    def attachments(self, balls, hands):
        if self.cfg.catch_mode == "contact":
            return balls
        palms = self.palms(hands)
        held = self.owner >= 0
        following = palms[self.env_ids[:, None], self.owner.clamp_min(0)]
        return torch.where(held[..., None], following, balls)

    def advance(self, balls, hands, root_height, contact=None):
        cfg = self.cfg
        hands = self.palms(hands)
        self.timer -= 1
        release = (self.timer == 0).any(-1)
        release_ball = self.release_count % 3
        self.eligible[self.env_ids[release], release_ball[release]] = True
        for h in range(2):
            throw = self.timer[:, h] == 0
            b = release_ball
            if cfg.catch_mode != "contact":
                held = throw & (self.owner[self.env_ids, b] == h)
                self.owner[self.env_ids[held], b[held]] = -1
                self.throws += held.float()
            else:
                # Count actual separation later, not just the scheduled throw.
                pass
            self.v_out[:, h] = torch.where(throw, balls[self.env_ids, b, 9], self.v_out[:, h])
            self.height_out[self.env_ids, b] = torch.where(throw, balls[self.env_ids, b, 2],
                                                         self.height_out[self.env_ids, b])
            self.timer[throw, h] = cfg.throw_interval
            self.target[throw, h] = (b[throw]-1) % 3
            self.miss[throw, h] = False
        distances = (balls[:, :, None, :3]-hands[:, None, :, :3]).norm(dim=-1)
        relative_speed = (balls[:, :, None, 7:10]-hands[:, None, :, 7:10]).norm(dim=-1)
        support = (distances < cfg.catch_radius) & (relative_speed < cfg.catch_speed)
        if cfg.catch_mode == "contact":
            if contact is None:
                raise ValueError("Contact-only catches require measured palm contact forces")
            support &= contact
            departed = self.supported.any(-1) & ~support.any(-1) & (balls[..., 9] > 0)
            self.throws += departed.sum(-1)
        for h in range(2):
            b = self.target[:, h]
            dist = distances[self.env_ids, b, h]
            already = self.owner[self.env_ids, b] == h if cfg.catch_mode != "contact" else support[self.env_ids, b, h]
            valid_time = (self.timer[:, h] >= 1) & (self.timer[:, h] < cfg.throw_interval)
            catch = valid_time & (dist < cfg.catch_radius)
            if cfg.catch_mode == "velocity":
                catch &= relative_speed[self.env_ids, b, h] < cfg.catch_speed
            elif cfg.catch_mode == "contact":
                catch &= support[self.env_ids, b, h]
            new_catch = catch & ~already if cfg.catch_mode != "contact" else catch & ~self.supported[self.env_ids, b, h]
            self.catches += (new_catch & self.eligible[self.env_ids, b]).float()
            self.eligible[self.env_ids[new_catch], b[new_catch]] = False
            deadline = self.timer[:, h] == 1
            self.attempts += deadline.float()
            self.miss[:, h] = torch.where(deadline, ~(already | catch), self.miss[:, h])
            if cfg.catch_mode != "contact":
                attach = catch | (deadline if cfg.catch_mode == "snap" else torch.zeros_like(deadline))
                self.owner[self.env_ids[attach], b[attach]] = h
            pos, vel = balls[self.env_ids, b, :3], balls[self.env_ids, b, 7:10]
            height = torch.maximum(hands[:, h, 2], root_height)-pos[:, 2]
            discriminant = vel[:, 2].square()-19.62*height
            t = (vel[:, 2]+discriminant.clamp_min(0).sqrt())/9.81
            t = torch.minimum(t.clamp_min(0), (self.timer[:, h]-1)*cfg.dt)
            predicted = pos+vel*t[:, None]
            predicted[:, 2] -= 4.905*t.square()
            error = (predicted-hands[:, h, :3]).norm(dim=-1)
            self.distance[:, h] = torch.where(already | catch, torch.zeros_like(error), error)
        self.supported = support
        self.release_count += release.long()

    def caught(self):
        if self.cfg.catch_mode == "contact":
            return torch.stack([self.supported[self.env_ids, self.target[:, h], h] for h in range(2)], -1)
        return self.owner[self.env_ids[:, None], self.target] == torch.arange(2, device=self.cfg.device)[None]

    def reward(self, hands):
        hands = self.palms(hands)
        dist2 = self.distance.square()
        catch = .9*torch.exp(-20*dist2)+.2*torch.exp(-dist2)
        dh = self.height_out[self.env_ids[:, None], self.target]-hands[..., 2]
        dh = torch.where(self.caught(), torch.zeros_like(dh), dh)
        catch = .1*torch.exp(-20*dh.square())+.9*(~self.miss)*catch
        throw = torch.exp(-5*(self.v_out/self.target_vertical_speed-1).square())
        started = torch.stack((self.release_count >= 3, self.release_count >= 2), -1)
        return torch.where(self.timer == self.cfg.throw_interval, throw, catch*started).mean(-1)

    def observation(self, root, balls):
        next_ball = (self.release_count-1) % 3
        indices = torch.cat((self.target, next_ball[:, None]), -1)
        return juggling_features(root, balls, indices, self.caught(), self.timer[:, 0]/self.cfg.throw_interval)
