import torch


def generalized_advantage(rewards, values, next_values, terminated, truncated, gamma=.95, lam=.95):
    """Bootstrap time limits; never continue GAE across ANY episode boundary."""
    delta = rewards + gamma*next_values*(~terminated)[..., None] - values
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        carry = delta[t]+gamma*lam*(~(terminated[t] | truncated[t]))[:, None]*carry
        advantage[t] = carry
    return advantage, advantage+values


def aggregate_advantages(advantages, weights):
    flat = advantages.reshape(-1, advantages.shape[-1])
    normalized = (flat-flat.mean(0))/(flat.std(0, unbiased=False)+1e-8)
    weights = torch.as_tensor(weights, device=flat.device, dtype=flat.dtype)
    if len(weights) != flat.shape[-1] or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("One nonnegative weight per objective is required")
    return (normalized*weights).sum(-1)


class PPO:
    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        self.optimizer = torch.optim.Adam([
            {"params": [*model.actor.parameters(), model.log_std], "lr": cfg.actor_lr},
            {"params": model.critics.parameters(), "lr": cfg.critic_lr},
        ])

    def update(self, obs, raw, old_log_prob, returns, advantage):
        cfg, model = self.cfg, self.model
        metrics = []
        for _ in range(cfg.epochs):
            permutation = torch.randperm(len(obs), device=obs.device)
            for ids in permutation.split(cfg.batch_size):
                lp, entropy, value = model.evaluate(obs[ids], raw[ids])
                ratio = (lp-old_log_prob[ids]).exp()
                surrogate = torch.minimum(ratio*advantage[ids], ratio.clamp(1-cfg.clip, 1+cfg.clip)*advantage[ids])
                policy_loss = -surrogate.mean()
                value_loss = (value-returns[ids]).square().mean()
                loss = policy_loss+cfg.value_coef*value_loss-cfg.entropy_coef*entropy.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    kl = ((ratio-1)-(lp-old_log_prob[ids])).mean()
                    metrics.append(torch.stack((policy_loss, value_loss, entropy.mean(), kl, grad)).detach())
        means = torch.stack(metrics).mean(0).tolist()
        return dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm"), means))
