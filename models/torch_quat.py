"""Batched quaternion math in PyTorch, (w, x, y, z) convention, shapes (..., 4).

Mirrors models/utils.py (numpy, single quaternion) so the CPU and GPU envs compute
identical quantities.
"""
from __future__ import annotations

import math

import torch


def normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def canonical(q: torch.Tensor) -> torch.Tensor:
    """Flip to the w >= 0 hemisphere (q and -q are the same rotation)."""
    return torch.where(q[..., :1] < 0, -q, q)


def distance(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation angle in [0, pi]."""
    dot = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


def diff(q_current: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
    return canonical(mul(q_target, conj(q_current)))


def axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    h = 0.5 * angle.unsqueeze(-1)
    return torch.cat([torch.cos(h), torch.sin(h) * axis], -1)


def random_axis(n: int, device, gen=None) -> torch.Tensor:
    v = torch.randn(n, 3, device=device, generator=gen)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def random_quat(n: int, device, gen=None) -> torch.Tensor:
    """Uniform on SO(3) (Shoemake)."""
    u = torch.rand(n, 3, device=device, generator=gen)
    return normalize(torch.stack([
        torch.sqrt(u[:, 0]) * torch.cos(2 * math.pi * u[:, 2]),
        torch.sqrt(1 - u[:, 0]) * torch.sin(2 * math.pi * u[:, 1]),
        torch.sqrt(1 - u[:, 0]) * torch.cos(2 * math.pi * u[:, 1]),
        torch.sqrt(u[:, 0]) * torch.sin(2 * math.pi * u[:, 2]),
    ], -1))


def sample_within(n: int, max_angle: float, device, gen=None) -> torch.Tensor:
    """Random rotations with angle <= max_angle, angle density ~ (1 - cos theta) like uniform SO(3)."""
    if max_angle >= math.pi - 1e-6:
        return random_quat(n, device, gen)
    grid = torch.linspace(0.0, max_angle, 1000, device=device)
    cdf = grid - torch.sin(grid)
    cdf = cdf / cdf[-1]
    u = torch.rand(n, device=device, generator=gen)
    i = torch.searchsorted(cdf, u).clamp(1, 999)
    c0, c1, g0, g1 = cdf[i - 1], cdf[i], grid[i - 1], grid[i]
    theta = g0 + (u - c0) / (c1 - c0).clamp_min(1e-12) * (g1 - g0)
    return axis_angle(random_axis(n, device, gen), theta)
