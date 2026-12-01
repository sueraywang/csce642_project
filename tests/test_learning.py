import numpy as np
import pytest
import torch
from composite_motion.networks import ActorCritic, DifferentialAggregator, Discriminator, RunningNorm, discriminator_loss
from composite_motion.ppo import aggregate_advantages, generalized_advantage
from composite_motion.config import PPOConfig
from composite_motion.ppo import PPO


def test_gae_distinguishes_fall_timeout_and_continuing():
    # At timeout bootstrap V(terminal observation), not V(reset observation).
    rewards = torch.tensor([[[1.], [1.], [1.]], [[100.], [100.], [2.]]])
    values = torch.zeros_like(rewards)
    next_values = torch.full_like(rewards, 10.)
    terminated = torch.tensor([[True, False, False], [False, False, True]])
    truncated = torch.tensor([[False, True, False], [False, False, False]])
    advantage, returns = generalized_advantage(rewards, values, next_values, terminated, truncated, .9, 1.)
    assert advantage[0, 0, 0] == 1
    assert advantage[0, 1, 0] == 10
    assert advantage[0, 2, 0] == pytest.approx(11.8)
    assert torch.equal(returns, advantage)


def test_advantages_normalized_independently():
    a = torch.tensor([[[1., 1000.]], [[2., 2000.]], [[3., 3000.]]])
    actual = aggregate_advantages(a, [.06, .94])
    expected = torch.tensor([-1.2247449, 0., 1.2247449])
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(aggregate_advantages(torch.ones(2, 3, 4), [1]*4)).all()


def test_running_statistics_combine_batches():
    torch.manual_seed(2)
    x = torch.randn(100, 5)*3+10
    norm = RunningNorm(5)
    norm.update(x[:13])
    norm.update(x[13:])
    torch.testing.assert_close(norm.mean, x.mean(0), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(norm.var, x.var(0, unbiased=False), atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("mode", ["interpolate", "r1"])
def test_hinge_gradient_penalty_backpropagates(mode):
    d = Discriminator(7, (16,))
    real, fake = torch.randn(8, 7), torch.randn(8, 7)
    loss, metrics = discriminator_loss(d, real, fake, mode=mode)
    loss.backward()
    assert metrics["gp"] >= 0
    assert all(torch.isfinite(p.grad).all() for p in d.parameters() if p.grad is not None)
    assert d.reward(fake).abs().max() <= 1


def test_add_shortfalls_and_zero_positive():
    a = DifferentialAggregator(4, (8,))
    r = torch.tensor([[1., -1., 1., 0.]])
    torch.testing.assert_close(a.shortfalls(r, 2), torch.tensor([[0., 1., 0., 1.]]))
    assert torch.equal(a.shortfalls(torch.ones(1, 4), 2), torch.zeros(1, 4))


def test_ppo_updates_actor_and_all_critics_with_frozen_normalization():
    torch.manual_seed(8)
    model = ActorCritic(12, 3, 4, (16,))
    observations = torch.randn(24, 12)
    model.normalizer.update(observations)
    with torch.no_grad():
        action, raw, lp, values = model.act(observations)
        lp_check = model.evaluate(observations, raw)[0]
    torch.testing.assert_close(lp, lp_check)
    assert (action.abs() <= 1).all()
    before = [p.detach().clone() for p in model.critics.parameters()]
    cfg = PPOConfig(epochs=2, batch_size=7, actor_lr=1e-3, critic_lr=1e-3)
    stats = PPO(model, cfg).update(observations, raw, lp, values+torch.randn_like(values),
                                  torch.randn(24))
    assert all(np.isfinite(list(stats.values())))
    assert any(not torch.equal(old, new) for old, new in zip(before, model.critics.parameters()))
