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


# ================================================================================================
# Curved training shapes (assets/objects/procedural_curved.xml): 3 boxes + 2 capsules + 2 spheres
# ================================================================================================
# Geom order and types are fixed per model (MuJoCo Warp batches sizes and positions per world, not
# geom types). Capsule c0 lies along the body x axis, c1 along y (fixed geom quats in the XML).
#
#    50%  box shapes, exactly as sample_shapes():   cuboid / L, T / U, Z, S, step
#    12%  rod        one capsule
#    12%  dumbbell   a thin capsule bar with a sphere on each end
#    10%  hammer     a capsule handle with a box head
#     8%  cross / T  two crossing capsules
#     8%  peanut     two overlapping spheres
#
# Parts are allowed to overlap, so mass properties are integrated numerically over the union
# (mass_properties_grid); against the exact box formula the error is below 1%.

CURVED_TYPES = ("box", "box", "box", "capsule_x", "capsule_y", "sphere", "sphere")
HID = 0.002                     # size of a hidden part (inside a visible one, unreachable by fingers)
FAMILIES = ("box", "rod", "dumbbell", "hammer", "cross", "peanut")
FAMILY_P = (0.50, 0.12, 0.12, 0.10, 0.08, 0.08)


def _extents(size: torch.Tensor, pos: torch.Tensor):
    """Body-frame AABB half-sizes (n,7,3) of every part."""
    half = torch.empty_like(size)
    half[:, :3] = size[:, :3]
    r, h = size[:, 3, 0], size[:, 3, 1]
    half[:, 3] = torch.stack([h + r, r, r], -1)
    r, h = size[:, 4, 0], size[:, 4, 1]
    half[:, 4] = torch.stack([r, h + r, r], -1)
    half[:, 5:] = size[:, 5:, :1].expand(-1, -1, 3)
    return half


def sample_curved(n: int, gen: torch.Generator, dev, p=FAMILY_P):
    """Returns sizes (n,7,3) in MuJoCo's per-type layout, positions (n,7,3), visible mask (n,7) and
    the family index (n,)."""
    size = torch.zeros(n, 7, 3, device=dev)
    pos = torch.zeros(n, 7, 3, device=dev)
    vis = torch.zeros(n, 7, dtype=torch.bool, device=dev)
    cp = torch.cumsum(torch.tensor(p, device=dev), 0)
    fam = torch.searchsorted(cp, torch.rand(n, device=dev, generator=gen) * cp[-1])

    def U(lo, hi, k):
        return _u(lo, hi, k, gen, dev)

    # box families: reuse the original generator
    ib = torch.nonzero(fam == 0).squeeze(1)
    if len(ib):
        he, bp, bv = sample_shapes(len(ib), gen, dev)
        size[ib, :3], pos[ib, :3], vis[ib, :3] = he, bp, bv
    # rod
    i = torch.nonzero(fam == 1).squeeze(1)
    if len(i):
        size[i, 3, 0], size[i, 3, 1] = U(0.010, 0.022, len(i)), U(0.015, 0.035, len(i))
        vis[i, 3] = True
    # dumbbell
    i = torch.nonzero(fam == 2).squeeze(1)
    if len(i):
        k = len(i)
        h = U(0.02, 0.035, k)
        size[i, 3, 0], size[i, 3, 1] = U(0.006, 0.010, k), h
        for j, sgn in ((5, -1.0), (6, 1.0)):
            size[i, j, 0] = U(0.014, 0.024, k)
            pos[i, j, 0] = sgn * h
        vis[i, 3] = vis[i, 5] = vis[i, 6] = True
    # hammer
    i = torch.nonzero(fam == 3).squeeze(1)
    if len(i):
        k = len(i)
        h = U(0.02, 0.035, k)
        size[i, 3, 0], size[i, 3, 1] = U(0.008, 0.014, k), h
        size[i, 0] = torch.stack([U(0.010, 0.018, k), U(0.015, 0.030, k), U(0.012, 0.020, k)], 1)
        pos[i, 0, 0] = h
        vis[i, 0] = vis[i, 3] = True
    # cross / T
    i = torch.nonzero(fam == 4).squeeze(1)
    if len(i):
        k = len(i)
        h0 = U(0.02, 0.035, k)
        size[i, 3, 0], size[i, 3, 1] = U(0.008, 0.015, k), h0
        size[i, 4, 0], size[i, 4, 1] = U(0.008, 0.015, k), U(0.015, 0.035, k)
        pos[i, 4, 0] = h0 * U(-1.0, 1.0, k)              # 0: plus sign, +-1: T at an end
        vis[i, 3] = vis[i, 4] = True
    # peanut
    i = torch.nonzero(fam == 5).squeeze(1)
    if len(i):
        k = len(i)
        r0, r1 = U(0.018, 0.030, k), U(0.015, 0.028, k)
        d = (r0 + r1) * U(0.25, 0.4, k)                   # centres 0.5-0.8 x (r0 + r1) apart: overlap
        size[i, 5, 0], size[i, 6, 0] = r0, r1
        pos[i, 5, 0], pos[i, 6, 0] = -d, d
        vis[i, 5] = vis[i, 6] = True

    # hide unused parts inside the first visible part
    first = torch.argmax(vis.int(), 1)
    anchor = pos[torch.arange(n, device=dev), first]
    hidden = ~vis
    size = torch.where(hidden[..., None], torch.full_like(size, HID), size)
    size[:, 3:5, 1] = torch.where(hidden[:, 3:5], torch.full_like(size[:, 3:5, 1], 1e-4), size[:, 3:5, 1])
    size[:, 5:, 1:] = 0.0
    size[:, 3:5, 2] = 0.0
    pos = torch.where(hidden[..., None], anchor[:, None].expand_as(pos), pos)

    # keep every shape hand-sized
    half = _extents(size, pos)
    lo = torch.where(vis[..., None], pos - half, pos).amin(1)
    hi = torch.where(vis[..., None], pos + half, pos).amax(1)
    f = (MAX_EXTENT / (hi - lo).amax(1)).clamp(max=1.0)
    return size * f[:, None, None], pos * f[:, None, None], vis, fam


def _inside(pts: torch.Tensor, size: torch.Tensor, pos: torch.Tensor, vis: torch.Tensor):
    """pts (b,P,3) body-frame points -> (b,P) inside the union of the visible parts."""
    inside = torch.zeros(pts.shape[:2], dtype=torch.bool, device=pts.device)
    for j, t in enumerate(CURVED_TYPES):
        d = pts - pos[:, j, None]
        if t == "box":
            m = (d.abs() <= size[:, j, None]).all(-1)
        elif t == "sphere":
            m = (d * d).sum(-1) <= size[:, j, 0, None] ** 2
        else:
            ax = 0 if t == "capsule_x" else 1
            tt = d[..., ax].clamp(-size[:, j, 1, None], size[:, j, 1, None])
            dd = d.clone()
            dd[..., ax] = d[..., ax] - tt
            m = (dd * dd).sum(-1) <= size[:, j, 0, None] ** 2
        inside |= m & vis[:, j, None]
    return inside


def mass_properties_grid(size, pos, vis, total_mass, res: int = 32, chunk: int = 256):
    """Mass properties of the union of the visible parts at uniform density, by integration over a
    res^3 grid spanning the shape. Returns centre of mass (n,3), principal moments (n,3) and the
    principal-axes quaternion (n,4), as mass_properties()."""
    n, dev = size.shape[0], size.device
    half = _extents(size, pos)
    lo = torch.where(vis[..., None], pos - half, torch.full_like(pos, 1e3)).amin(1)
    hi = torch.where(vis[..., None], pos + half, torch.full_like(pos, -1e3)).amax(1)
    g = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) / res
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    unit = torch.stack([gx, gy, gz], -1).reshape(-1, 3)              # (P,3) in [0,1]^3
    com = torch.empty(n, 3, device=dev)
    I = torch.empty(n, 3, 3, device=dev)
    eye = torch.eye(3, device=dev)
    for a in range(0, n, chunk):
        b = slice(a, min(a + chunk, n))
        span = hi[b] - lo[b]
        pts = lo[b, None] + unit[None] * span[:, None]
        w = _inside(pts, size[b], pos[b], vis[b]).float()
        cnt = w.sum(1).clamp(min=1.0)
        c = (w[..., None] * pts).sum(1) / cnt[:, None]
        d = pts - c[:, None]
        dm = (total_mass[b] / cnt)[:, None] * w                       # mass per cell
        Ii = (dm[..., None, None] * ((d * d).sum(-1)[..., None, None] * eye - d[..., :, None] * d[..., None, :])).sum(1)
        cell = (span / res) ** 2                                       # each cell's own inertia
        Ii = Ii + torch.diag_embed(total_mass[b, None] / 12 * torch.stack(
            [cell[:, 1] + cell[:, 2], cell[:, 0] + cell[:, 2], cell[:, 0] + cell[:, 1]], 1))
        com[b], I[b] = c, 0.5 * (Ii + Ii.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(I.double())
    evecs = evecs.float()
    flip = torch.linalg.det(evecs) < 0
    evecs[flip, :, 2] *= -1
    return com, evals.float().clamp(min=1e-9), _mat_to_quat(evecs)


def curved_aabb_and_rbound(size: torch.Tensor):
    """Geom-local AABB (centre, half-size) and bounding radius for the 7 parts (capsule axis = local z)."""
    half = torch.empty_like(size)
    half[:, :3] = size[:, :3]
    r, h = size[:, 3:5, 0], size[:, 3:5, 1]
    half[:, 3:5] = torch.stack([r, r, h + r], -1)
    half[:, 5:] = size[:, 5:, :1].expand(-1, -1, 3)
    rb = torch.empty(size.shape[:2], device=size.device)
    rb[:, :3] = size[:, :3].norm(dim=-1)
    rb[:, 3:5] = h + r
    rb[:, 5:] = size[:, 5:, 0]
    return torch.stack([torch.zeros_like(half), half], -2), rb


def curved_shape_vec(size: torch.Tensor, pos: torch.Tensor):
    """Privileged shape parameters (36): the original 18 box values first (so a critic trained on the
    box-only generator keeps its meaning), then capsule (r, h, pos) x2 and sphere (r, pos) x2."""
    box = torch.cat([size[:, :3].flatten(1), pos[:, :3].flatten(1)], 1)
    caps = torch.cat([size[:, 3:5, :2], pos[:, 3:5]], -1).flatten(1)
    sph = torch.cat([size[:, 5:, :1], pos[:, 5:]], -1).flatten(1)
    return torch.cat([box, caps, sph], 1) * 10.0
