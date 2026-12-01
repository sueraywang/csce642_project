"""Physics adapter protocol and an explicitly non-physical integration fixture."""
import torch


class FixtureBackend:
    """Fast test double. Its outputs must never enter physics comparisons."""
    is_physics = False

    def __init__(self, cfg, library):
        self.cfg = cfg
        self.body_names, self.joint_names = library.body_names, library.joint_names
        self.state = torch.zeros(cfg.num_envs, len(self.body_names), 13, device=cfg.device)
        self.state[..., 3] = 1
        self.joints = torch.zeros(cfg.num_envs, len(self.joint_names), 2, device=cfg.device)
        self.balls = torch.zeros(cfg.num_envs, 3, 13, device=cfg.device)
        self.balls[..., 3] = 1

    def reset(self, ids, state, joints, balls=None):
        self.state[ids], self.joints[ids] = state, joints
        if balls is not None:
            self.balls[ids] = balls

    def read(self):
        return self.state.clone(), self.balls.clone()

    def step(self, actions, cascade):
        # Exercise observation, optimizer and reset plumbing, not locomotion.
        self.joints[..., 1] = (actions-self.joints[..., 0])*2
        self.joints[..., 0] += self.joints[..., 1]*self.cfg.dt
        self.state[..., 0] += .001*actions.mean(-1)[:, None]
        self.state[..., 7] = .03*actions.mean(-1)[:, None]
        if cascade is not None:
            hands = self.state[:, [self.body_names.index("left_hand"), self.body_names.index("right_hand")]]
            self.balls = cascade.attachments(self.balls, hands)
            free = (cascade.owner < 0) | (self.cfg.catch_mode == "contact")
            self.balls[..., 9] -= 9.81*self.cfg.dt*free
            self.balls[..., :3] += self.balls[..., 7:10]*self.cfg.dt*free[..., None]

    def body_contact_forces(self):
        return torch.full_like(self.state[..., :3], 2.)

    def contacts(self):
        return torch.zeros(self.cfg.num_envs, 3, 2, dtype=torch.bool, device=self.cfg.device)

    def write_balls(self, balls):
        self.balls.copy_(balls)

    def close(self):
        pass
