import pytest
import torch
from composite_motion.config import TaskConfig
from composite_motion.math import heading_inverse, multiply, rotate, slerp
from composite_motion.observations import pose_features, juggling_features, target_features
from composite_motion.tasks import Cascade, TargetTask


def state(n=2, bodies=15):
    s = torch.zeros(n, bodies, 13)
    s[..., 3] = 1
    s[..., 2] = 1
    return s


def test_heading_features_invariant_under_world_yaw_and_translation():
    torch.manual_seed(3)
    history = state().unsqueeze(1).repeat(1, 5, 1, 1)
    history[..., :3] += torch.randn_like(history[..., :3])*.1
    history[..., 7:] = torch.randn_like(history[..., 7:])
    q = torch.tensor([.70710678, 0., 0., .70710678]).expand(2, 5, 15, 4)
    transformed = history.clone()
    transformed[..., :3] = rotate(q, history[..., :3])+torch.tensor([10., -3., 0.])
    transformed[..., 3:7] = multiply(q, history[..., 3:7])
    transformed[..., 7:10] = rotate(q, history[..., 7:10])
    transformed[..., 10:13] = rotate(q, history[..., 10:13])
    torch.testing.assert_close(pose_features(history), pose_features(transformed), atol=2e-6, rtol=2e-5)
    assert pose_features(history, velocity=False).shape == (2, 5, 105)
    assert pose_features(history[:, :4]).flatten(1).shape == (2, 780)


def test_quaternion_sign_and_interpolation():
    a = torch.tensor([[1., 0., 0., 0.]])
    torch.testing.assert_close(slerp(a, -a, torch.tensor([[.5]])), a)
    v = torch.tensor([[1., 0., 0.]])
    q = torch.tensor([[.70710678, 0., 0., .70710678]])
    torch.testing.assert_close(rotate(q, v), torch.tensor([[0., 1., 0.]]), atol=1e-6, rtol=1e-5)


def test_target_at_zero_distance_is_finite():
    root = state(bodies=1)[:, 0]
    obs = target_features(root, root[:, :3], torch.zeros(2), 1/30, 1.5)
    assert torch.isfinite(obs).all()
    assert obs.shape == (2, 4)


def test_juggling_observation_exact_19_values_and_caught_mask():
    root = state(bodies=1)[:, 0]
    balls = state(bodies=3)
    balls[..., 0] = 1
    obs = juggling_features(root, balls, torch.tensor([[0, 1, 2]]*2),
                             torch.tensor([[True, False]]*2), torch.ones(2))
    assert obs.shape == (2, 19)
    assert not obs[:, :6].any()
    assert obs[:, 6:18].any()


def cascade(mode, speed):
    cfg = TaskConfig(task="juggle_walk", catch_mode=mode, num_envs=1, device="cpu")
    c = Cascade(cfg)
    hands = state(1, 2)
    hands[:, 1, 1] = 1
    balls = c.reset(torch.tensor([0]), hands)
    c.owner.fill_(-1)
    c.target[:] = torch.tensor([0, 1])
    c.timer[:] = 5
    c.eligible[:] = True
    balls[:, 0, 7] = speed
    return c, balls, hands


@pytest.mark.parametrize("mode,expected", [("snap", True), ("velocity", False)])
def test_velocity_gate_rejects_fast_ball(mode, expected):
    c, balls, hands = cascade(mode, 4.)
    c.advance(balls, hands, torch.ones(1))
    assert (c.owner[0, 0] == 0).item() == expected


def test_velocity_gate_accepts_slow_ball_and_never_forces_deadline():
    c, balls, hands = cascade("velocity", .2)
    c.advance(balls, hands, torch.ones(1))
    assert c.owner[0, 0] == 0
    c.owner.fill_(-1)
    balls[..., 0] = 10
    c.timer[:] = 2
    c.advance(balls, hands, torch.ones(1))
    assert (c.owner < 0).all()
    assert c.miss.all()


def test_contact_mode_requires_measured_support_and_does_not_attach():
    c, balls, hands = cascade("contact", .1)
    untouched = balls.clone()
    c.advance(balls, hands, torch.ones(1), torch.zeros(1, 3, 2, dtype=torch.bool))
    assert (c.owner < 0).all()
    assert c.catches.sum() == 0
    assert torch.equal(c.attachments(balls, hands), untouched)
    c.timer[:] = 5
    contacts = torch.zeros(1, 3, 2, dtype=torch.bool)
    contacts[:, 0, 0] = True
    c.advance(balls, hands, torch.ones(1), contacts)
    assert c.catches.item() == 1
    assert (c.owner < 0).all()
    assert torch.equal(balls, untouched)
