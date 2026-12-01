import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim, output_dim, hidden, activation=nn.Tanh):
    layers = []
    for width in hidden:
        layers += [nn.Linear(input_dim, width), activation()]
        input_dim = width
    layers += [nn.Linear(input_dim, output_dim)]
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, 2**.5)
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, .01)
    return net


class RunningNorm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, self.mean.numel())
        if not len(x):
            return
        mean, var, count = x.mean(0), x.var(0, unbiased=False), len(x)
        delta = mean-self.mean
        total = self.count+count
        self.var.copy_((self.var*self.count + var*count + delta.square()*self.count*count/total)/total)
        self.mean.add_(delta*count/total)
        self.count.copy_(total)

    def forward(self, x):
        return ((x-self.mean)/(self.var+1e-5).sqrt()).clamp(-10, 10)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, objectives, hidden=(256, 256)):
        super().__init__()
        self.normalizer = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, action_dim, hidden)
        self.critics = nn.ModuleList([mlp(obs_dim, 1, hidden) for _ in range(objectives)])
        self.log_std = nn.Parameter(torch.full((action_dim,), -.7))

    def distribution(self, obs):
        return Normal(self.actor(self.normalizer(obs)), self.log_std.clamp(-5, 2).exp())

    def value(self, obs):
        x = self.normalizer(obs)
        return torch.cat([critic(x) for critic in self.critics], -1)

    def act(self, obs, deterministic=False):
        dist = self.distribution(obs)
        raw = dist.mean if deterministic else dist.sample()
        return raw.tanh(), raw, dist.log_prob(raw).sum(-1), self.value(obs)

    def evaluate(self, obs, raw):
        dist = self.distribution(obs)
        # The tanh Jacobian cancels in PPO's old/new ratio for the same raw sample.
        return dist.log_prob(raw).sum(-1), dist.entropy().sum(-1), self.value(obs)


class Discriminator(nn.Module):
    def __init__(self, dim, hidden=(256, 128)):
        super().__init__()
        self.normalizer = RunningNorm(dim)
        self.net = mlp(dim, 1, hidden, nn.LeakyReLU)

    def forward(self, x):
        return self.net(self.normalizer(x)).squeeze(-1)

    def reward(self, x):
        return self(x).clamp(-1, 1)


def discriminator_loss(model, real, fake, penalty=10., mode="interpolate"):
    # As in the reference implementation, regularize in normalized feature
    # coordinates, so meters and quaternion components do not set GP scales.
    real = model.normalizer(real.detach()).detach()
    fake = model.normalizer(fake.detach()).detach()
    score = lambda x: model.net(x).squeeze(-1)
    hinge = torch.relu(1-score(real)).mean() + torch.relu(1+score(fake)).mean()
    if mode == "interpolate":
        alpha = torch.rand(len(real), 1, device=real.device)
        sample = (alpha*real+(1-alpha)*fake).requires_grad_(True)
    elif mode == "r1":
        sample = real.requires_grad_(True)
    else:
        raise ValueError(mode)
    interpolated_score = score(sample)
    gradient = torch.autograd.grad(interpolated_score.sum(), sample, create_graph=True)[0]
    gp = (gradient.norm(dim=-1)-1).square().mean() if mode == "interpolate" else gradient.square().sum(-1).mean()
    return hinge+penalty*gp, {"hinge": hinge.item(), "gp": gp.item(),
                           "real": score(real).mean().item(), "fake": score(fake).mean().item()}


class DifferentialAggregator(Discriminator):
    """Experimental ADD adaptation; zero shortfalls are the positive examples."""
    def shortfalls(self, rewards, num_styles):
        scaled = rewards.clone()
        scaled[..., :num_styles] = (scaled[..., :num_styles]+1)/2
        return (1-scaled).clamp(0, 1)
