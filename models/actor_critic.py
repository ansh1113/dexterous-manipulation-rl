"""Asymmetric actor-critic.

Actor  : pi(a | o)          -- o is what a real robot could sense (noisy)
Critic : V(o, s_priv)       -- additionally sees privileged simulator state
         (true object pose, fingertip contact forces, all randomized physics params)

The critic is only used during training to compute advantages, so it can cheat;
the actor that gets deployed never needs privileged inputs.
With `asymmetric=False` the critic sees exactly the actor's observation (ablation).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer (parallel Welford), stored as buffers so it is checkpointed."""

    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta.pow(2) * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, priv_dim: int, act_dim: int, actor_hidden=(256, 256, 256),
                 critic_hidden=(256, 256, 256), asymmetric: bool = True, init_log_std: float = -0.5):
        super().__init__()
        self.asymmetric = asymmetric
        self.obs_norm = RunningNorm(obs_dim)
        self.priv_norm = RunningNorm(priv_dim)
        self.actor = mlp(obs_dim, list(actor_hidden), act_dim)
        critic_in = obs_dim + (priv_dim if asymmetric else 0)
        self.critic = mlp(critic_in, list(critic_hidden), 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))
        # small last layer so the initial policy is near the mean action
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def update_norms(self, obs: torch.Tensor, priv: torch.Tensor):
        self.obs_norm.update(obs)
        self.priv_norm.update(priv)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.actor(self.obs_norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        x = self.obs_norm(obs)
        if self.asymmetric:
            x = torch.cat([x, self.priv_norm(priv)], -1)
        return self.critic(x).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1)

    def actor_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Last hidden layer of the actor (for t-SNE analysis)."""
        return self.actor[:-1](self.obs_norm(obs))
