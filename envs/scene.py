"""Builds the MuJoCo scene: Shadow Hand (palm up) + a free object + a ghost target.

The object comes from any XML file that defines a body named "object" with a freejoint
(see assets/objects/). Nothing about the cube is hardcoded here.
"""
from __future__ import annotations

import re
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
HAND_XML = ROOT / "assets" / "shadow_hand" / "right_hand.xml"
OBJECT_DIR = ROOT / "assets" / "objects"

FINGERTIP_BODIES = ["rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal"]
FINGER_NAMES = ["ff", "mf", "rf", "lf", "th"]

# Where the object spawns relative to the world (just above the palm centre).
# The palm faces +z in the menagerie model; the grasp site sits at ~(0.337, 0, 0.045).
OBJECT_SPAWN = (0.33, -0.005, 0.10)
# Ghost target is shown next to the hand (visual only, never collides).
TARGET_POS = (0.30, 0.15, 0.13)


def resolve_object_xml(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix != ".xml":
        p = OBJECT_DIR / f"{name_or_path}.xml"
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"object xml not found: {name_or_path}")
    return p


def build_model(object_xml: str = "cube", timestep: float = 0.002, cone: str = "elliptic",
                impratio: float = 10.0) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(HAND_XML))
    spec.option.timestep = timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.impratio = impratio
    spec.stat.extent = 0.3
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480

    wb = spec.worldbody
    wb.add_light(pos=[0.3, 0, 1.0], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
    wb.add_light(pos=[0.6, -0.6, 0.8], dir=[-1, 1, -1], diffuse=[0.3, 0.3, 0.3])
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.2, 0.22, 0.25], rgb2=[0.15, 0.16, 0.18], width=256, height=256)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.1)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], pos=[0, 0, -0.15],
                material="grid", contype=0, conaffinity=0)
    wb.add_camera(name="side", pos=[0.62, -0.42, 0.38], xyaxes=[0.6, 0.8, 0, -0.42, 0.31, 0.85])
    wb.add_camera(name="top", pos=[0.33, -0.06, 0.55], xyaxes=[1, 0, 0, 0, 1, 0])
    del tex

    # Fingertip sites (used for observations and contact attribution).
    for b in FINGERTIP_BODIES:
        spec.body(b).add_site(name=f"{b}_tip", pos=[0, -0.004, 0.022], size=[0.004, 0, 0],
                              rgba=[1, 0.3, 0.3, 0.6], group=4)

    obj_path = resolve_object_xml(object_xml)

    # --- the real object ---
    obj_spec = mujoco.MjSpec.from_file(str(obj_path))
    frame = wb.add_frame(pos=list(OBJECT_SPAWN))
    obody = frame.attach_body(obj_spec.body("object"), "obj_", "")
    # Domain randomization changes the object's mass, inertia and inertial frame at runtime. MuJoCo 4
    # compiles a lone free body as "simple" and caches its mass-matrix diagonal (dof_M0), so the CPU
    # simulator would keep the compiled mass while gravity used the new one (a 20 g cube fell at g/5,
    # a 500 g cube at 5g). Non-simple bodies rebuild the mass matrix from body_mass/body_inertia every
    # step. (MuJoCo Warp ignores the cache, so GPU training was unaffected; see tests/test_mass_dr.py.)
    obody.simple = 0

    # --- ghost target: same geometry, mocap, no collisions, translucent ---
    # The joint is stripped from the XML text rather than deleted from the spec:
    # MjSpec.delete on an attached joint corrupts memory on Linux (MuJoCo 4.0.1).
    xml = re.sub(r"<freejoint[^>]*/>", "", obj_path.read_text())
    tgt_spec = mujoco.MjSpec.from_string(xml)
    tgt_spec.modelfiledir = str(obj_path.parent)  # resolve texture paths like from_file does
    tframe = wb.add_frame(pos=list(TARGET_POS))
    tbody = tframe.attach_body(tgt_spec.body("object"), "target_", "")
    tbody.mocap = True
    for g in tbody.geoms:
        g.contype = 0
        g.conaffinity = 0
        g.mass = 0.0
        g.density = 0.0
        g.material = "target_mat"
    tex_name = next(t.name for t in spec.textures if t.name.startswith("target_"))
    spec.add_material(name="target_mat", textures=["", tex_name], rgba=[1, 1, 1, 0.45])
    tbody.explicitinertial = True
    tbody.inertia = [1e-6, 1e-6, 1e-6]
    tbody.mass = 1e-4

    return spec.compile()
