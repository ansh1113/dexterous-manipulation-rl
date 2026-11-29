"""Checks for the curved procedural shapes (envs/procedural.py: sample_curved, mass_properties_grid)."""
import mujoco
import numpy as np
import pytest
import torch

from envs.procedural import (CURVED_TYPES, FAMILIES, MAX_EXTENT, _extents, _inside, mass_properties,
                             mass_properties_grid, sample_curved, sample_shapes)

GEN = lambda s=0: torch.Generator().manual_seed(s)  # noqa: E731


def test_grid_matches_exact_box_formula():
    """Box unions: numerical integration vs the exact formula used for the box-only generator."""
    he, pos, vis = sample_shapes(256, GEN(1), "cpu")
    mass = torch.full((256,), 0.1)
    _, com_e, mom_e, _ = mass_properties(he, pos, vis, mass)
    size = torch.zeros(256, 7, 3)
    p7 = torch.zeros(256, 7, 3)
    v7 = torch.zeros(256, 7, dtype=torch.bool)
    size[:, :3], p7[:, :3], v7[:, :3] = he, pos, vis
    com_g, mom_g, _ = mass_properties_grid(size, p7, v7, mass)            # the training resolution
    rel = (mom_g - mom_e).abs() / mom_e
    assert (com_g - com_e).norm(dim=1).max() < 1e-3                       # < 1 mm
    assert rel.mean() < 0.005 and rel.max() < 0.05                       # measured: 0.43% mean, 4.3% worst


@pytest.mark.parametrize("kind", ["capsule", "sphere"])
def test_grid_matches_mujoco_for_curved_parts(kind):
    """A single capsule / sphere: integration vs MuJoCo's own exact inertia."""
    r, h = 0.015, 0.03
    geom = f'type="capsule" size="{r} {h}" quat="0.70710678 0 0.70710678 0"' if kind == "capsule" \
        else f'type="sphere" size="{r}"'
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><freejoint/><geom {geom} mass="0.1"/></body></worldbody></mujoco>')
    ref = np.sort(m.body_inertia[1])
    size = torch.zeros(1, 7, 3)
    pos = torch.zeros(1, 7, 3)
    vis = torch.zeros(1, 7, dtype=torch.bool)
    j = 3 if kind == "capsule" else 5
    size[0, j, 0], vis[0, j] = r, True
    if kind == "capsule":
        size[0, j, 1] = h
    _, mom, _ = mass_properties_grid(size, pos, vis, torch.tensor([0.1]), res=64)
    assert np.allclose(np.sort(mom[0].numpy()), ref, rtol=0.02)


def test_every_family_appears_and_shapes_are_hand_sized():
    size, pos, vis, fam = sample_curved(4000, GEN(2), "cpu")
    counts = torch.bincount(fam, minlength=len(FAMILIES))
    assert (counts > 100).all(), counts
    half = _extents(size, pos)
    lo = torch.where(vis[..., None], pos - half, pos).amin(1)
    hi = torch.where(vis[..., None], pos + half, pos).amax(1)
    assert ((hi - lo).amax(1) <= MAX_EXTENT + 1e-6).all()
    assert vis.any(1).all()


def test_hidden_parts_are_inside_a_visible_part():
    """Fingers must never touch an unused part: every hidden part lies fully inside the visible shape."""
    size, pos, vis, _ = sample_curved(2000, GEN(3), "cpu")
    for j, t in enumerate(CURVED_TYPES):
        hid = ~vis[:, j]
        if not hid.any():
            continue
        half = _extents(size, pos)[hid, j]
        corners = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                               dtype=torch.float32)
        pts = pos[hid, j, None] + corners[None] * half[:, None]
        inside = _inside(pts, size[hid], pos[hid], vis[hid])
        assert inside.all(), f"hidden part {j} ({t}) pokes out"
