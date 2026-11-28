"""Regression test: randomized object mass must change the dynamics, not just the gravity force.

MuJoCo 4 compiles a lone free body as "simple" and caches its mass-matrix diagonal (dof_M0). Writing
body_mass at runtime then left the CPU mass matrix at the compiled value while gravity used the new
mass, so a 20 g cube fell at g/5 and a 500 g cube at 5g. envs/scene.py marks the object non-simple.

    python -m pytest tests/test_mass_dr.py
"""
import mujoco
import numpy as np
import pytest

from envs.hand_env import ShadowHandReorientEnv

OBJECTS = ["cube", "sphere", "cylinder", "l_block", "capsule", "ellipsoid", "dumbbell", "jack"]


def _drop(obj: str, mass: float, steps: int = 10):
    env = ShadowHandReorientEnv({"object": obj, "dr": {"enabled": True, "object_mass": [mass, mass]}}, seed=0)
    env.reset(seed=1)
    m, d = env.model, env.data
    dof = m.jnt_dofadr[m.body_jntadr[env.dr.obj_body]]
    d.qpos[env.obj_qadr: env.obj_qadr + 3] = [0.33, -0.005, 0.6]  # far above the hand: free fall
    d.qvel[dof: dof + 6] = 0
    for _ in range(steps):
        mujoco.mj_step(m, d)
    return d.qvel[dof + 2] / (steps * m.opt.timestep), m.opt.gravity[2]


@pytest.mark.parametrize("obj", OBJECTS)
@pytest.mark.parametrize("mass", [0.01, 0.1, 0.5])
def test_free_fall_independent_of_mass(obj, mass):
    acc, g = _drop(obj, mass)
    assert acc == pytest.approx(g, rel=0.01)


def test_object_body_not_simple():
    env = ShadowHandReorientEnv({"object": "cube"}, seed=0)
    assert env.model.body_simple[env.dr.obj_body] == 0


def test_rotational_inertia_used():
    """The same torque must spin a 5x lighter cube (5x smaller inertia) 5x faster."""
    rates = []
    for mass in [0.02, 0.1]:
        env = ShadowHandReorientEnv({"object": "cube", "dr": {"enabled": True, "object_mass": [mass, mass]}}, seed=0)
        env.reset(seed=1)
        m, d = env.model, env.data
        b = env.dr.obj_body
        dof = m.jnt_dofadr[m.body_jntadr[b]]
        d.qpos[env.obj_qadr: env.obj_qadr + 3] = [0.33, -0.005, 0.6]
        d.qvel[dof: dof + 6] = 0
        m.opt.gravity[:] = 0
        d.xfrc_applied[b, 3:] = [0, 0, 1e-4]
        for _ in range(5):
            mujoco.mj_step(m, d)
        rates.append(np.linalg.norm(d.qvel[dof + 3: dof + 6]))  # body-frame angular velocity
    assert rates[0] / rates[1] == pytest.approx(5.0, rel=0.05)
