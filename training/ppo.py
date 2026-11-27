"""PPO update, written out explicitly.

    ratio      = pi_new(a|o) / pi_old(a|o)
    L_clip     = -E[ min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) ]
    L_value    = E[ max((V - R)^2, (V_clipped - R)^2) ]          (value clipping, optional)
    L_entropy  = -E[ H(pi) ]
    loss       = L_clip + c_v * L_value + c_ent * L_entropy
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from models.actor_critic import ActorCritic
from training.buffer import RolloutBuffer


@dataclass
class PPOConfig:
    lr: float = 3e-4
    lr_schedule: str = "linear"      # "linear" | "constant" | "adaptive" (KL-driven, as in rl_games)
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_clip: float = 0.2          # <= 0 disables
    epochs: int = 5
    num_minibatches: int = 4
    value_coef: float = 0.5
    entropy_start: float = 0.01
    entropy_end: float = 0.001
    max_grad_norm: float = 0.5
    target_kl: float = 0.03          # stop the epoch loop early if exceeded (<=0 disables)
    bounds_coef: float = 0.01        # keeps the Gaussian mean inside [-1.1, 1.1]

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))


class PPO:
    def __init__(self, ac: ActorCritic, cfg: PPOConfig):
        self.ac = ac
        self.cfg = cfg
        self.opt = torch.optim.Adam(ac.parameters(), lr=cfg.lr, eps=1e-5)

    def set_progress(self, frac: float):
        """frac in [0,1] = fraction of training done; drives LR and entropy schedules."""
        c = self.cfg
        if c.lr_schedule != "adaptive":
            lr = c.lr * (1.0 - frac) if c.lr_schedule == "linear" else c.lr
            for g in self.opt.param_groups:
                g["lr"] = max(lr, 1e-6)
        self.ent_coef = c.entropy_start + (c.entropy_end - c.entropy_start) * frac

    def update(self, buf: RolloutBuffer) -> dict:
        c = self.cfg
        stats = {k: 0.0 for k in ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"]}
        n = 0
        stop = False
        for _ in range(c.epochs):
            for mb in buf.minibatches(c.num_minibatches):
                adv = mb["adv"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                dist = self.ac.dist(mb["obs"])
                logp = dist.log_prob(mb["actions"]).sum(-1)
                log_ratio = logp - mb["logp"]
                ratio = log_ratio.exp()
                pg1 = ratio * adv
                pg2 = torch.clamp(ratio, 1 - c.clip, 1 + c.clip) * adv
                policy_loss = -torch.min(pg1, pg2).mean()

                v = self.ac.value(mb["obs"], mb["priv"])
                if c.value_clip > 0:
                    v_clip = mb["val"] + torch.clamp(v - mb["val"], -c.value_clip, c.value_clip)
                    value_loss = torch.max((v - mb["ret"]) ** 2, (v_clip - mb["ret"]) ** 2).mean()
                else:
                    value_loss = ((v - mb["ret"]) ** 2).mean()

                entropy = dist.entropy().sum(-1).mean()
                mu = dist.mean
                bounds = (torch.relu(mu - 1.1) ** 2 + torch.relu(-1.1 - mu) ** 2).sum(-1).mean()

                loss = policy_loss + c.value_coef * value_loss - self.ent_coef * entropy + c.bounds_coef * bounds
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()   # unbiased KL estimator (Schulman)
                    clip_frac = ((ratio - 1).abs() > c.clip).float().mean().item()
                for k, val in zip(stats, [policy_loss.item(), value_loss.item(), entropy.item(), approx_kl, clip_frac]):
                    stats[k] += val
                n += 1
                if c.lr_schedule != "adaptive" and c.target_kl > 0 and approx_kl > 1.5 * c.target_kl:
                    stop = True
                    break
            if stop:
                break
        stats = {k: v / max(n, 1) for k, v in stats.items()}
        if c.lr_schedule == "adaptive" and c.target_kl > 0:
            # shrink the step when the policy moved too far, grow it when it barely moved
            lr = self.opt.param_groups[0]["lr"]
            if stats["approx_kl"] > 2.0 * c.target_kl:
                lr = max(lr / 1.5, 1e-6)
            elif stats["approx_kl"] < 0.5 * c.target_kl:
                lr = min(lr * 1.5, 1e-2)
            for g in self.opt.param_groups:
                g["lr"] = lr
        stats["updates_done"] = n
        stats["lr"] = self.opt.param_groups[0]["lr"]
        stats["entropy_coef"] = self.ent_coef
        stats["action_std"] = self.ac.log_std.exp().mean().item()
        return stats
