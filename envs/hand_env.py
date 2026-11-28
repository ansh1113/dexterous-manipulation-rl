"""Shadow Hand in-hand reorientation environment (MuJoCo + Gymnasium).

The object rests on the upturned palm. Each goal asks for a new orientation; when the
object is held within `success_threshold` of it for `success_hold` consecutive steps the
agent gets a bonus and a fresh goal is sampled from the current orientation (as in
OpenAI's Dactyl), so one episode can contain several consecutive successes.

Actor observation (104 dims, noisy where a real robot's sensing would be):
    hand qpos (24) | hand qvel (24) | fingertip pos (15) | object pos (3) | object quat (4)
    object linvel (3) | object angvel (3) | target quat (4) | quat diff to target (4)
    previous action (20)
Privileged critic extras (info["priv"]): true object pose, per-fingertip contact force,
contact flags, and every domain-randomized physics parameter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np

from envs.domain_randomization import DomainRandomizer, DRConfig
from envs.scene import FINGERTIP_BODIES, OBJECT_SPAWN, build_model
from models.utils import (axis_angle_to_quat, quat_diff, quat_distance, quat_mul, random_axis, random_quat,
                          sample_rotation_within)


@dataclass
class RewardConfig:
    orient_type: str = "inverse"   # "inverse": w/(theta+eps)   "exp": w*exp(-k*theta)
    orient_weight: float = 1.0
    orient_eps: float = 0.1
    orient_exp_k: float = 2.0
    pos_weight: float = 10.0        # penalty on object drifting from the palm centre (m)
    contact_weight: float = 0.1     # x (fingertips touching / 5)
    smooth_weight: float = 0.01     # x ||a_t - a_{t-1}||^2
    action_weight: float = 0.0      # x ||a_t||^2
    success_bonus: float = 250.0
    drop_penalty: float = 50.0

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))


@dataclass
class EnvConfig:
    object: str = "cube"
    timestep: float = 0.005
    cone: str = "pyramidal"             # ~45% faster than elliptic here, same stability
    frame_skip: int = 10                # 20 Hz control
    max_steps: int = 200
    action_ema: float = 0.5             # target = ema*new + (1-ema)*previous target
    success_threshold: float = 0.1      # rad
    success_hold: int = 10              # consecutive steps inside the threshold
    resample_goal_on_success: bool = True
    drop_height: float = 0.0            # object centre below this z => dropped
    drop_radius: float = 0.12           # or this far (xy) from the palm centre
    init_qpos_noise: float = 0.05
    settle_steps: int = 40              # physics steps to let the object settle at reset
    max_target_angle_deg: float = 180.0
    action_delay: int = 0               # fixed control-step delay between the policy's action and its execution (stress test)
    action_delay_max: int = 0           # GPU training: per-episode delay drawn from {0..action_delay_max} (latency DR)
    obs_history: int = 1                # policy input = this many most recent observations, stacked (training/history.py)
    reward: RewardConfig = field(default_factory=RewardConfig)
    dr: DRConfig = field(default_factory=DRConfig)

    @classmethod
    def from_dict(cls, d: dict | None) -> "EnvConfig":
        d = dict(d or {})
        r = RewardConfig.from_dict(d.pop("reward", None))
        dr = DRConfig.from_dict(d.pop("dr", None))
        return cls(**d, reward=r, dr=dr)


class ShadowHandReorientEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: EnvConfig | dict | None = None, seed: int | None = None,
                 render_mode: str | None = None):
        self.cfg = cfg if isinstance(cfg, EnvConfig) else EnvConfig.from_dict(cfg)
        c = self.cfg
        self.model = build_model(c.object, timestep=c.timestep, cone=c.cone)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.render_mode = render_mode
        self._renderer = None

        # ---- indices --------------------------------------------------------------
        self.obj_body = m.body("obj_object").id
        self.tgt_body = m.body("target_object").id
        self.tgt_mocap = m.body_mocapid[self.tgt_body]
        obj_jnt = m.joint("obj_object_joint").id
        self.obj_qadr = m.jnt_qposadr[obj_jnt]
        self.obj_dadr = m.jnt_dofadr[obj_jnt]
        self.hand_jnts = np.array([j for j in range(m.njnt) if j != obj_jnt])
        self.hand_qadr = m.jnt_qposadr[self.hand_jnts]
        self.hand_dadr = m.jnt_dofadr[self.hand_jnts]
        self.obj_geoms = np.where(m.geom_bodyid == self.obj_body)[0]
        self.tgt_geoms = np.where(m.geom_bodyid == self.tgt_body)[0]
        self.tip_sites = np.array([m.site(f"{b}_tip").id for b in FINGERTIP_BODIES])
        # every collision geom belonging to each finger's distal link
        self.tip_geom_owner = -np.ones(m.ngeom, dtype=np.int64)
        for i, b in enumerate(FINGERTIP_BODIES):
            for g in np.where(m.geom_bodyid == m.body(b).id)[0]:
                if m.geom_contype[g] or m.geom_conaffinity[g]:
                    self.tip_geom_owner[g] = i
        self.is_obj_geom = np.zeros(m.ngeom, dtype=bool)
        self.is_obj_geom[self.obj_geoms] = True
        self.ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        self.palm_center = np.array([OBJECT_SPAWN[0], OBJECT_SPAWN[1], 0.045])
        self.origin = np.array(OBJECT_SPAWN)

        self.dr = DomainRandomizer(m, self.obj_geoms, self.tgt_geoms, self.obj_body, self.hand_dadr, c.dr)

        self.nu = m.nu
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.nu,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.max_target_angle = np.deg2rad(c.max_target_angle_deg)
        self._reset_state()
        obs = self._get_obs()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs.shape, np.float32)
        self.priv_dim = len(self._get_priv())

    # ------------------------------------------------------------------------------------
    def set_max_target_angle(self, rad: float):
        self.max_target_angle = float(rad)

    def _reset_state(self):
        self.t = 0
        self.prev_action = np.zeros(self.nu)
        self.hold = 0
        self.n_success = 0
        self.goal_angle = 0.0
        self.goal_steps = 0
        self.goal_outcomes: list[tuple[bool, float]] = []
        self.time_to_success: list[int] = []
        self.tip_contact_steps = np.zeros(5)
        self.contact_flags = np.zeros(5)
        self.contact_force = np.zeros(5)
        self.target_quat = np.array([1.0, 0, 0, 0])
        self.obs_noise_rot = np.array([1.0, 0, 0, 0])
        self.ep_return = 0.0
        self.min_err = np.pi
        self.sum_da2 = 0.0                  # sum over steps of ||a_t - a_{t-1}||^2 (smoothness metric)
        self.action_queue: list[np.ndarray] = []

    def _new_goal(self):
        cur = self.data.qpos[self.obj_qadr + 3: self.obj_qadr + 7].copy()
        rel = sample_rotation_within(self.rng, self.max_target_angle)
        self.target_quat = quat_mul(rel, cur)
        self.target_quat /= np.linalg.norm(self.target_quat)
        self.goal_angle = quat_distance(cur, self.target_quat)
        self.goal_steps = 0
        self.hold = 0
        self.data.mocap_quat[self.tgt_mocap] = self.target_quat

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, c = self.model, self.data, self.cfg
        self.dr.randomize(self.rng)
        mujoco.mj_resetData(m, d)
        self._reset_state()

        # hand: slightly randomized around the open pose
        q0 = self.rng.normal(0, c.init_qpos_noise, len(self.hand_qadr))
        lo, hi = m.jnt_range[self.hand_jnts, 0], m.jnt_range[self.hand_jnts, 1]
        d.qpos[self.hand_qadr] = np.clip(q0, lo, hi)
        # object: random orientation, small xy offset above the palm
        pos = self.origin + np.array([*self.rng.uniform(-0.01, 0.01, 2), 0.0])
        pos[2] += 0.03 * (self.dr.params["size"] - 1.0)
        d.qpos[self.obj_qadr: self.obj_qadr + 3] = pos
        d.qpos[self.obj_qadr + 3: self.obj_qadr + 7] = random_quat(self.rng)
        # actuators hold the initial pose
        ctrl = self._qpos_to_ctrl()
        d.ctrl[:] = ctrl
        self.prev_target = ctrl.copy()
        self.prev_action = self._ctrl_to_action(ctrl)
        # fixed delay (stress tests) or a fresh random delay per episode (as in latency-randomized training)
        self.cur_delay = int(self.rng.integers(0, c.action_delay_max + 1)) if c.action_delay_max > 0 else c.action_delay
        self.action_queue = [self.prev_action.copy() for _ in range(self.cur_delay)]
        mujoco.mj_forward(m, d)
        for _ in range(c.settle_steps):
            mujoco.mj_step(m, d)
        self._new_goal()
        mujoco.mj_forward(m, d)
        self._update_contacts()
        return self._get_obs(), {"priv": self._get_priv()}

    def _qpos_to_ctrl(self) -> np.ndarray:
        """Actuator targets that correspond to the current joint configuration."""
        mujoco.mj_fwdPosition(self.model, self.data)
        return np.clip(self.data.actuator_length.copy(), self.ctrl_lo, self.ctrl_hi)

    def _ctrl_to_action(self, ctrl):
        return 2.0 * (ctrl - self.ctrl_lo) / (self.ctrl_hi - self.ctrl_lo) - 1.0

    # ------------------------------------------------------------------------------------
    def step(self, action: np.ndarray):
        m, d, c, rc = self.model, self.data, self.cfg, self.cfg.reward
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        a_exec = a
        if self.cur_delay > 0:  # execute the action chosen `cur_delay` steps ago
            self.action_queue.append(a)
            a_exec = self.action_queue.pop(0)
        target = self.ctrl_lo + 0.5 * (a_exec + 1.0) * (self.ctrl_hi - self.ctrl_lo)
        target = c.action_ema * target + (1.0 - c.action_ema) * self.prev_target
        self.prev_target = target
        d.ctrl[:] = target
        for _ in range(c.frame_skip):
            mujoco.mj_step(m, d)
        self.t += 1
        self.goal_steps += 1
        self._update_contacts()

        obj_pos = d.qpos[self.obj_qadr: self.obj_qadr + 3]
        obj_quat = d.qpos[self.obj_qadr + 3: self.obj_qadr + 7]
        err = quat_distance(obj_quat, self.target_quat)
        self.min_err = min(self.min_err, err)
        dist = np.linalg.norm(obj_pos - self.palm_center)

        if rc.orient_type == "inverse":
            r_orient = rc.orient_weight / (err + rc.orient_eps)
        else:
            r_orient = rc.orient_weight * np.exp(-rc.orient_exp_k * err)
        r_pos = -rc.pos_weight * dist
        r_contact = rc.contact_weight * self.contact_flags.mean()
        da2 = float(np.sum((a - self.prev_action) ** 2))
        self.sum_da2 += da2
        r_smooth = -rc.smooth_weight * da2
        r_action = -rc.action_weight * float(np.sum(a ** 2))
        reward = r_orient + r_pos + r_contact + r_smooth + r_action
        self.prev_action = a

        terminated = False
        success_now = False
        dropped = bool(obj_pos[2] < c.drop_height or np.linalg.norm(obj_pos[:2] - self.palm_center[:2]) > c.drop_radius
                       or not np.isfinite(obj_pos).all())
        if dropped:
            reward -= rc.drop_penalty
            terminated = True
        else:
            self.hold = self.hold + 1 if err < c.success_threshold else 0
            if self.hold >= c.success_hold:
                reward += rc.success_bonus
                success_now = True
                self.n_success += 1
                self.goal_outcomes.append((True, self.goal_angle))
                self.time_to_success.append(self.goal_steps)
                if c.resample_goal_on_success:
                    self._new_goal()
                else:
                    terminated = True
        truncated = (not terminated) and self.t >= c.max_steps
        if (terminated or truncated) and not (success_now and not c.resample_goal_on_success):
            # the goal in progress was not reached
            self.goal_outcomes.append((False, self.goal_angle))

        self.ep_return += reward
        info = {"priv": self._get_priv(), "orient_err": err, "success_now": success_now,
                "r_orient": r_orient, "r_pos": r_pos, "r_contact": r_contact, "r_smooth": r_smooth}
        if terminated or truncated:
            info["episode"] = dict(
                ret=self.ep_return, len=self.t, n_success=self.n_success, dropped=dropped,
                final_err=err, min_err=self.min_err,
                goal_outcomes=list(self.goal_outcomes), time_to_success=list(self.time_to_success),
                tip_contact_rate=self.tip_contact_steps / max(self.t, 1),
                action_delta_sq=self.sum_da2 / max(self.t, 1),
            )
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------------------------
    def _update_contacts(self):
        m, d = self.model, self.data
        flags = np.zeros(5)
        force = np.zeros(5)
        n = d.ncon
        if n:
            g1 = d.contact.geom1[:n]
            g2 = d.contact.geom2[:n]
            for k in np.where(self.is_obj_geom[g1] | self.is_obj_geom[g2])[0]:
                other = g2[k] if self.is_obj_geom[g1[k]] else g1[k]
                f = self.tip_geom_owner[other]
                if f >= 0:
                    flags[f] = 1.0
                    fv = np.zeros(6)
                    mujoco.mj_contactForce(m, d, int(k), fv)
                    force[f] += abs(fv[0])
        self.contact_flags = flags
        self.contact_force = force
        self.tip_contact_steps += flags

    def _get_obs(self) -> np.ndarray:
        d, c = self.data, self.cfg.dr
        noisy = c.enabled
        qpos = d.qpos[self.hand_qadr].copy()
        qvel = d.qvel[self.hand_dadr].copy()
        obj_pos = d.qpos[self.obj_qadr: self.obj_qadr + 3] - self.origin
        obj_quat = d.qpos[self.obj_qadr + 3: self.obj_qadr + 7].copy()
        if noisy:
            qpos += self.rng.normal(0, c.obs_noise_qpos, qpos.shape)
            qvel += self.rng.normal(0, c.obs_noise_qvel, qvel.shape)
            obj_pos = obj_pos + self.rng.normal(0, c.obs_noise_obj_pos, 3)
            noise_q = axis_angle_to_quat(random_axis(self.rng), abs(self.rng.normal(0, c.obs_noise_obj_rot)))
            obj_quat = quat_mul(noise_q, obj_quat)
        if obj_quat[0] < 0:  # canonical hemisphere
            obj_quat = -obj_quat
        tips = (d.site_xpos[self.tip_sites] - self.origin).ravel()
        obj_vel = d.qvel[self.obj_dadr: self.obj_dadr + 6]
        tq = self.target_quat if self.target_quat[0] >= 0 else -self.target_quat
        obs = np.concatenate([
            qpos, qvel * 0.1, tips, obj_pos, obj_quat, obj_vel[:3], obj_vel[3:] * 0.1,
            tq, quat_diff(obj_quat, self.target_quat), self.prev_action,
        ])
        return obs.astype(np.float32)

    def _get_priv(self) -> np.ndarray:
        d = self.data
        obj_pos = d.qpos[self.obj_qadr: self.obj_qadr + 3] - self.origin
        obj_quat = d.qpos[self.obj_qadr + 3: self.obj_qadr + 7]
        true_err = quat_distance(obj_quat, self.target_quat)
        return np.concatenate([
            obj_pos, obj_quat if obj_quat[0] >= 0 else -obj_quat,
            quat_diff(obj_quat, self.target_quat), [true_err, self.hold / self.cfg.success_hold],
            self.contact_flags, np.minimum(self.contact_force, 10.0),
            self.dr.privileged_vector(),
        ]).astype(np.float32)

    # ------------------------------------------------------------------------------------
    def render(self, camera: str = "side", width: int = 480, height: int = 360):
        if self._renderer is None or self._renderer.width != width:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
