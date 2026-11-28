"""Render the procedural training shapes and the held-out test objects (README figures).

    python scripts/render_shapes.py      -> docs/media/training_shapes.png, docs/media/test_objects.png
"""
from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OBJ = ROOT / "assets" / "objects"
ASSET = re.search(r"  <asset>.*?</asset>\n", (OBJ / "cube.xml").read_text(), re.S).group(0)


def _scene(bodies: str, cam_dist: float) -> mujoco.MjModel:
    xml = f"""<mujoco><compiler texturedir="{OBJ}"/>
{ASSET.replace('textures/', 'textures/')}
  <visual><headlight ambient="0.45 0.42 0.38" diffuse="0.55 0.5 0.45"/><global offwidth="1600" offheight="900"/></visual>
  <worldbody>
    <light pos="0.3 -0.4 1.2" dir="-0.2 0.3 -1" diffuse="0.6 0.55 0.48"/>
    <geom type="plane" size="2 2 0.1" rgba="0.93 0.92 0.9 1"/>
{bodies}
  </worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _render(m: mujoco.MjModel, lookat, dist, w=1600, h=900) -> np.ndarray:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.elevation, cam.azimuth = dist, -38, 120
    r.update_scene(d, cam)
    img = r.render()
    r.close()
    return img


def training_shapes(n=18, seed=3):
    from envs.procedural import sample_shapes
    he, pos, vis = sample_shapes(n, torch.Generator().manual_seed(seed), "cpu")
    bodies, cols = [], 6
    for i in range(n):
        x, y = (i % cols) * 0.13, -(i // cols) * 0.13
        lo = torch.where(vis[i][:, None], pos[i] - he[i], pos[i]).amin(0)
        gs = "".join(
            f'<geom type="box" size="{he[i, j, 0]:.4f} {he[i, j, 1]:.4f} {he[i, j, 2]:.4f}" '
            f'pos="{pos[i, j, 0]:.4f} {pos[i, j, 1]:.4f} {pos[i, j, 2] - lo[2]:.4f}" material="object_mat"/>'
            for j in range(3) if vis[i, j])
        bodies.append(f'<body pos="{x} {y} 0.001" euler="0 0 {25 * (i % 3)}">{gs}</body>')
    m = _scene("\n".join(bodies), 0)
    return _render(m, [0.33, -0.13, 0.0], 0.72)


def test_objects():
    names = ["cube", "sphere", "cylinder", "l_block", "capsule", "ellipsoid", "dumbbell", "jack"]
    bodies = []
    for i, nm in enumerate(names):
        body = re.search(r"<body name=\"object\">(.*?)</body>", (OBJ / f"{nm}.xml").read_text(), re.S).group(1)
        body = re.sub(r"<freejoint[^>]*/>", "", body)
        body = re.sub(r'name="[^"]*"', "", body)
        bodies.append(f'<body pos="{(i % 4) * 0.14} {-(i // 4) * 0.15} 0.045">{body}</body>')
    m = _scene("\n".join(bodies), 0)
    img = _render(m, [0.21, -0.08, 0.03], 0.52)
    return img, names


def main():
    out = ROOT / "docs" / "media"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(training_shapes()).resize((1200, 675), Image.LANCZOS).save(out / "training_shapes.png")
    img, _ = test_objects()
    Image.fromarray(img).resize((1200, 675), Image.LANCZOS).save(out / "test_objects.png")
    print("wrote", out / "training_shapes.png", out / "test_objects.png")


if __name__ == "__main__":
    main()
