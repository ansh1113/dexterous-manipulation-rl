"""Procedural training shapes for the GPU env (batched, torch).

Every episode the object (assets/objects/procedural.xml: three boxes on one body) is redrawn as

    40%  one box:     a cuboid, each side 4.2-7.8 cm (aspect ratios up to ~1.9)
    35%  two boxes:   a bar plus a block on its side -> L, T or offset-T shapes
    25%  three boxes: a bar plus blocks on two sides -> U, Z, S, or 3D "step" shapes

Unused boxes shrink to 8 mm and sit at the centre of the bar, fully inside it, so fingers cannot
touch them and they carry (almost) no mass. Mass is split across the visible boxes in proportion to
volume; centre of mass, the full 3x3 inertia tensor and its principal axes (body_inertia + body_iquat)
are computed exactly for every draw, so an L-shape tumbles like an L-shape.

The policy is never told the shape; only the critic sees it (privileged state).
"""
from __future__ import annotations

import torch

HIDDEN = 0.004      # half-size of an unused box (hidden inside box 0)
MAX_EXTENT = 0.09   # longest dimension of any shape (the cube is 0.06)


def _u(lo, hi, shape, gen, dev):
    return lo + (hi - lo) * torch.rand(shape, device=dev, generator=gen)


def sample_shapes(n: int, gen: torch.Generator, dev, p=(0.4, 0.35, 0.25)):
    """Returns half-extents (n,3,3), positions in the body frame (n,3,3), visible mask (n,3)."""
    he = torch.full((n, 3, 3), HIDDEN, device=dev)
    pos = torch.zeros(n, 3, 3, device=dev)
    r = torch.rand(n, device=dev, generator=gen)
    kind = (r > p[0]).long() + (r > p[0] + p[1]).long()          # 0, 1 or 2 extra boxes
    one = kind == 0
    # single cuboid
    he[one, 0] = 0.03 * _u(0.7, 1.3, (int(one.sum()), 3), gen, dev)
    # compound: a bar along x, blocks attached to its +y side (and -y or +z for three boxes)
    comp = ~one
    m = int(comp.sum())
    if m:
        bar = torch.stack([_u(0.025, 0.04, m, gen, dev), _u(0.012, 0.02, m, gen, dev),
                           _u(0.012, 0.02, m, gen, dev)], 1)
        he[comp, 0] = bar
        b1 = torch.stack([_u(0.01, 0.02, m, gen, dev), _u(0.01, 0.022, m, gen, dev),
                          bar[:, 2] * _u(0.7, 1.0, m, gen, dev)], 1)
        slide = (bar[:, 0] - b1[:, 0]) * _u(-1, 1, m, gen, dev)  # -1/+1: L shape at an end, 0: T shape
        he[comp, 1] = b1
        pos[comp, 1] = torch.stack([slide, bar[:, 1] + b1[:, 1], torch.zeros_like(slide)], 1)
        three = kind[comp] == 2
        k = int(three.sum())
        if k:
            bar3 = bar[three]
            b2 = torch.stack([_u(0.01, 0.02, k, gen, dev), _u(0.01, 0.02, k, gen, dev),
                              _u(0.01, 0.02, k, gen, dev)], 1)
            b2[:, 2] = torch.minimum(b2[:, 2], bar3[:, 2])
            slide2 = (bar3[:, 0] - b2[:, 0]) * _u(-1, 1, k, gen, dev)
            up = torch.rand(k, device=dev, generator=gen) < 0.5   # on top (3D step) or on the -y side (U/Z/S)
            p2 = torch.stack([slide2, -(bar3[:, 1] + b2[:, 1]), torch.zeros_like(slide2)], 1)
            p2_up = torch.stack([slide2, _u(-1, 1, k, gen, dev) * (bar3[:, 1] - b2[:, 1]).clamp(min=0),
                                 bar3[:, 2] + b2[:, 2]], 1)
            p2 = torch.where(up[:, None], p2_up, p2)
            idx = torch.nonzero(comp).squeeze(1)[three]
            he[idx, 2] = b2
            pos[idx, 2] = p2
    vis = torch.zeros(n, 3, dtype=torch.bool, device=dev)
    vis[:, 0] = True
    vis[:, 1] = kind >= 1
    vis[:, 2] = kind >= 2
    # keep every shape hand-sized: shrink uniformly if its longest dimension exceeds MAX_EXTENT
    lo = torch.where(vis[..., None], pos - he, pos).amin(1)
    hi = torch.where(vis[..., None], pos + he, pos).amax(1)
    f = (MAX_EXTENT / (hi - lo).amax(1)).clamp(max=1.0)
    return he * f[:, None, None], pos * f[:, None, None], vis


def _mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (n,3,3) -> quaternions (n,4) in MuJoCo's (w, x, y, z) order."""
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = torch.empty(R.shape[0], 4, device=R.device, dtype=R.dtype)
    c0 = tr > 0
    c1 = (~c0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    c2 = (~c0) & (~c1) & (R[:, 1, 1] > R[:, 2, 2])
    c3 = ~(c0 | c1 | c2)
    s = torch.sqrt((tr + 1).clamp(min=1e-12)) * 2
    q[c0] = torch.stack([0.25 * s, (R[:, 2, 1] - R[:, 1, 2]) / s, (R[:, 0, 2] - R[:, 2, 0]) / s,
                         (R[:, 1, 0] - R[:, 0, 1]) / s], 1)[c0]
    s = torch.sqrt((1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2]).clamp(min=1e-12)) * 2
    q[c1] = torch.stack([(R[:, 2, 1] - R[:, 1, 2]) / s, 0.25 * s, (R[:, 0, 1] + R[:, 1, 0]) / s,
                         (R[:, 0, 2] + R[:, 2, 0]) / s], 1)[c1]
    s = torch.sqrt((1 + R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2]).clamp(min=1e-12)) * 2
    q[c2] = torch.stack([(R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 0, 1] + R[:, 1, 0]) / s, 0.25 * s,
                         (R[:, 1, 2] + R[:, 2, 1]) / s], 1)[c2]
    s = torch.sqrt((1 + R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1]).clamp(min=1e-12)) * 2
    q[c3] = torch.stack([(R[:, 1, 0] - R[:, 0, 1]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s,
                         (R[:, 1, 2] + R[:, 2, 1]) / s, 0.25 * s], 1)[c3]
    return q / q.norm(dim=1, keepdim=True)


def mass_properties(he: torch.Tensor, pos: torch.Tensor, vis: torch.Tensor, total_mass: torch.Tensor):
    """Exact mass properties of a union of non-overlapping solid boxes.

    Returns per-geom masses (n,3), centre of mass (n,3), principal moments (n,3) and the quaternion
    of the principal axes in the body frame (n,4)."""
    vol = (8 * he.prod(-1)) * vis.float() + 1e-9
    gm = total_mass[:, None] * vol / vol.sum(1, keepdim=True)
    com = (gm[..., None] * pos).sum(1) / gm.sum(1, keepdim=True)
    a2 = (2 * he) ** 2                                             # full side lengths squared
    I_box = torch.diag_embed(torch.stack([a2[..., 1] + a2[..., 2], a2[..., 0] + a2[..., 2],
                                          a2[..., 0] + a2[..., 1]], -1) * gm[..., None] / 12)
    d = pos - com[:, None]
    eye = torch.eye(3, device=he.device)
    I_par = gm[..., None, None] * ((d * d).sum(-1)[..., None, None] * eye - d[..., :, None] * d[..., None, :])
    I = (I_box + I_par).sum(1)
    I = 0.5 * (I + I.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(I.double())
    evecs = evecs.float()
    flip = torch.linalg.det(evecs) < 0
    evecs[flip, :, 2] *= -1                                         # proper rotation
    return gm, com, evals.float().clamp(min=1e-9), _mat_to_quat(evecs)


def aabb_and_rbound(he: torch.Tensor):
    """Geom-local AABB (centre, half-size) and bounding-sphere radius of boxes."""
    aabb = torch.stack([torch.zeros_like(he), he], -2)             # (n,3,2,3)
    return aabb, he.norm(dim=-1)
