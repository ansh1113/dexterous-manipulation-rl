"""Rollout buffer with privileged-state storage and GAE(lambda)."""
from __future__ import annotations

import torch


class RolloutBuffer:
    def __init__(self, horizon: int, num_envs: int, obs_dim: int, priv_dim: int, act_dim: int, device="cpu"):
        T, N = horizon, num_envs
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.T, self.N = T, N
        self.obs = z(T, N, obs_dim)
        self.priv = z(T, N, priv_dim)
        self.actions = z(T, N, act_dim)
        self.logp = z(T, N)
        self.rewards = z(T, N)
        self.dones = z(T, N)      # 1 if the episode ended at this step (terminal OR truncated)
        self.values = z(T, N)
        self.advantages = z(T, N)
        self.returns = z(T, N)
        self.t = 0

    def add(self, obs, priv, actions, logp, rewards, dones, values):
        t = self.t
        self.obs[t] = obs
        self.priv[t] = priv
        self.actions[t] = actions
        self.logp[t] = logp
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values
        self.t += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float, lam: float):
        """A_t = sum_k (gamma*lam)^k delta_{t+k},  delta_t = r_t + gamma*V(s_{t+1})*(1-done_t) - V(s_t).

        Truncated episodes are handled before this call by folding gamma*V(s_final) into r_t,
        so here `done` just cuts the bootstrap chain at every episode boundary.
        """
        adv = torch.zeros(self.N, device=self.values.device)
        for t in reversed(range(self.T)):
            next_v = last_value if t == self.T - 1 else self.values[t + 1]
            nonterm = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_v * nonterm - self.values[t]
            adv = delta + gamma * lam * nonterm * adv
            self.advantages[t] = adv
        self.returns = self.advantages + self.values
        self.t = 0

    def minibatches(self, num_minibatches: int):
        B = self.T * self.N
        idx = torch.randperm(B, device=self.values.device)
        flat = dict(obs=self.obs.reshape(B, -1), priv=self.priv.reshape(B, -1),
                    actions=self.actions.reshape(B, -1), logp=self.logp.reshape(B),
                    adv=self.advantages.reshape(B), ret=self.returns.reshape(B), val=self.values.reshape(B))
        mb = B // num_minibatches
        for i in range(num_minibatches):
            j = idx[i * mb:(i + 1) * mb]
            yield {k: v[j] for k, v in flat.items()}
