"""Per-episode domain randomization of the MuJoCo model.

Randomized each reset (54 physics parameters + observation noise):
  - object mass                         (1)
  - object size scale                   (1)   rescales primitive geoms in place, no recompile
  - object surface friction             (1)
  - per-joint damping multiplier        (24)
  - per-actuator stiffness (kp) mult.   (20)
  - gravity vector (magnitude + tilt)   (3)
  - per-joint armature multiplier       (scalar applied to all) (1)
  - actuator force-limit multiplier     (1)
  - object rolling/torsional friction   (2)
Observation noise (joint positions, object pose) is applied in the env, not here.

All nominal values are captured once at construction so randomization never drifts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class DRConfig:
    enabled: bool = True
    object_mass: tuple = (0.02, 0.2)          # kg, absolute
    object_mass_log: bool = False             # sample mass log-uniformly (as many light as heavy objects)
    procedural_shapes: bool = False           # GPU env only: redraw the object's shape every episode
    object_size_scale: tuple = (0.67, 1.33)   # x nominal (cube half-length 0.03 -> [0.02, 0.04] m)
    object_friction: tuple = (0.5, 1.5)       # sliding friction coefficient, absolute
    joint_damping_scale: tuple = (0.8, 1.2)
    actuator_kp_scale: tuple = (0.85, 1.15)
    armature_scale: tuple = (0.8, 1.2)
    force_limit_scale: tuple = (0.85, 1.15)
    gravity_scale: tuple = (0.95, 1.05)
    gravity_tilt_deg: float = 2.0
    obs_noise_qpos: float = 0.01
    obs_noise_qvel: float = 0.05
    obs_noise_obj_pos: float = 0.002
    obs_noise_obj_rot: float = 0.02           # radians, small random rotation on observed quat
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "DRConfig":
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        for k, v in known.items():
            if isinstance(v, list):
                known[k] = tuple(v)
        return cls(**known, extra=d)


class DomainRandomizer:
    def __init__(self, model: mujoco.MjModel, object_geoms: np.ndarray, target_geoms: np.ndarray,
                 object_body: int, hand_dofs: np.ndarray, cfg: DRConfig):
        self.m = model
        self.cfg = cfg
        self.obj_geoms = object_geoms
        self.tgt_geoms = target_geoms
        self.obj_body = object_body
        # nominal copies
        self.nom = dict(
            geom_size=model.geom_size.copy(),
            geom_pos=model.geom_pos.copy(),
            geom_rbound=model.geom_rbound.copy(),
            geom_aabb=model.geom_aabb.copy(),
            geom_friction=model.geom_friction.copy(),
            body_mass=model.body_mass.copy(),
            body_inertia=model.body_inertia.copy(),
            body_ipos=model.body_ipos.copy(),
            dof_damping=model.dof_damping.copy(),
            dof_armature=model.dof_armature.copy(),
            gainprm=model.actuator_gainprm.copy(),
            biasprm=model.actuator_biasprm.copy(),
            forcerange=model.actuator_forcerange.copy(),
            gravity=model.opt.gravity.copy(),
        )
        self.hand_dofs = hand_dofs
        self.params = self.nominal_params()

    # -- privileged vector ------------------------------------------------------------
    def nominal_params(self) -> dict:
        return dict(mass=float(self.nom["body_mass"][self.obj_body]), size=1.0, friction=1.0,
                    damping=np.ones(len(self.hand_dofs)), kp=np.ones(self.m.nu), armature=1.0,
                    force=1.0, gravity=self.nom["gravity"].copy(), roll_friction=np.array([0.01, 0.001]))

    def privileged_vector(self) -> np.ndarray:
        p = self.params
        return np.concatenate([[p["mass"] * 10.0, p["size"], p["friction"], p["armature"], p["force"]],
                               p["damping"], p["kp"], p["gravity"] / 9.81, p["roll_friction"] * 100.0]
                              ).astype(np.float32)

    @property
    def privileged_dim(self) -> int:
        return len(self.privileged_vector())

    # -- apply ---------------------------------------------------------------------------
    def reset_nominal(self):
        m, n = self.m, self.nom
        m.geom_size[:] = n["geom_size"]
        m.geom_pos[:] = n["geom_pos"]
        m.geom_rbound[:] = n["geom_rbound"]
        m.geom_aabb[:] = n["geom_aabb"]
        m.geom_friction[:] = n["geom_friction"]
        m.body_mass[:] = n["body_mass"]
        m.body_inertia[:] = n["body_inertia"]
        m.body_ipos[:] = n["body_ipos"]
        m.dof_damping[:] = n["dof_damping"]
        m.dof_armature[:] = n["dof_armature"]
        m.actuator_gainprm[:] = n["gainprm"]
        m.actuator_biasprm[:] = n["biasprm"]
        m.actuator_forcerange[:] = n["forcerange"]
        m.opt.gravity[:] = n["gravity"]
        self.params = self.nominal_params()

    def set_size_scale(self, s: float):
        """Uniformly rescale the object (and its ghost) about the body frame."""
        m, n = self.m, self.nom
        for gids in (self.obj_geoms, self.tgt_geoms):
            m.geom_size[gids] = n["geom_size"][gids] * s
            m.geom_pos[gids] = n["geom_pos"][gids] * s
            m.geom_rbound[gids] = n["geom_rbound"][gids] * s
            m.geom_aabb[gids] = n["geom_aabb"][gids] * s
        m.body_ipos[self.obj_body] = n["body_ipos"][self.obj_body] * s
        self.params["size"] = s

    def set_mass(self, mass: float):
        m, n = self.m, self.nom
        b = self.obj_body
        s = self.params["size"]
        m.body_mass[b] = mass
        # inertia scales with mass * length^2
        m.body_inertia[b] = n["body_inertia"][b] * (mass / n["body_mass"][b]) * s * s
        self.params["mass"] = mass

    def randomize(self, rng: np.random.Generator):
        self.reset_nominal()
        c = self.cfg
        if not c.enabled:
            return
        m, n = self.m, self.nom
        u = lambda r, size=None: rng.uniform(r[0], r[1], size)  # noqa: E731

        self.set_size_scale(float(u(c.object_size_scale)))
        if c.object_mass_log:
            self.set_mass(float(np.exp(rng.uniform(np.log(c.object_mass[0]), np.log(c.object_mass[1])))))
        else:
            self.set_mass(float(u(c.object_mass)))

        f = float(u(c.object_friction))
        roll = np.array([rng.uniform(0.005, 0.02), rng.uniform(0.0005, 0.002)])
        m.geom_friction[self.obj_geoms, 0] = f
        m.geom_friction[self.obj_geoms, 1] = roll[0]
        m.geom_friction[self.obj_geoms, 2] = roll[1]
        self.params["friction"] = f
        self.params["roll_friction"] = roll

        hand_dofs = self.hand_dofs
        damp = u(c.joint_damping_scale, len(hand_dofs))
        m.dof_damping[hand_dofs] = n["dof_damping"][hand_dofs] * damp
        self.params["damping"] = damp

        arm = float(u(c.armature_scale))
        m.dof_armature[hand_dofs] = n["dof_armature"][hand_dofs] * arm
        self.params["armature"] = arm

        kp = u(c.actuator_kp_scale, m.nu)
        m.actuator_gainprm[:, 0] = n["gainprm"][:, 0] * kp
        m.actuator_biasprm[:, 1] = n["biasprm"][:, 1] * kp
        self.params["kp"] = kp

        fs = float(u(c.force_limit_scale))
        m.actuator_forcerange[:] = n["forcerange"] * fs
        self.params["force"] = fs

        g = n["gravity"] * float(u(c.gravity_scale))
        tilt = np.deg2rad(c.gravity_tilt_deg) * rng.normal(size=2) / np.sqrt(2)
        g = g + np.linalg.norm(g) * np.array([tilt[0], tilt[1], 0.0])
        m.opt.gravity[:] = g
        self.params["gravity"] = g.copy()
