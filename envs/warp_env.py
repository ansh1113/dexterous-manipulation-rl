"""GPU-batched Shadow Hand reorientation on MuJoCo Warp.

Same task, observations, reward and domain randomization as envs/hand_env.py (the CPU
reference), but thousands of worlds step together on the GPU and every quantity is a
torch tensor of shape (num_envs, ...). Nothing leaves the GPU during training.

Per-world domain randomization: MuJoCo Warp model fields carry a leading "world"
dimension (size 1 = shared by all worlds). We expand the randomized fields to size
num_envs, so each world has its own mass, friction, damping, gains, gravity, etc.

Differences from the CPU env, both deliberate:
  * No physics "settle" loop at reset (all worlds share one step call). Instead the object
    spawns just above the palm and the first goal is re-sampled after `settle_ctrl_steps`
    control steps, once it has landed, so goal difficulty still matches the curriculum.
  * Episode statistics are accumulated on the GPU and read once per PPO update.
"""
from __future__ import annotations

import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from envs.hand_env import EnvConfig
from envs.procedural import (aabb_and_rbound, curved_aabb_and_rbound, curved_shape_vec, mass_properties,
                             mass_properties_grid, sample_curved, sample_shapes)
from envs.scene import FINGERTIP_BODIES, OBJECT_SPAWN, build_model
from models import torch_quat as tq

# model fields that domain randomization writes (each gets one copy per world)
DR_FIELDS = ["geom_size", "geom_pos", "geom_rbound", "geom_aabb", "geom_friction", "body_mass", "body_inertia",
             "body_ipos", "dof_damping", "dof_armature", "actuator_gainprm", "actuator_biasprm",
             "actuator_forcerange", "body_iquat"]


class WarpReorientEnv:
    def __init__(self, cfg: EnvConfig | dict | None, num_envs: int, device: str = "cuda:0", seed: int = 0,
                 nconmax: int = 32, njmax: int = 512, settle_ctrl_steps: int = 3, use_graph: bool | None = None):
        wp.config.quiet = True
        wp.init()
        self.cfg = cfg if isinstance(cfg, EnvConfig) else EnvConfig.from_dict(cfg)
        c = self.cfg
        self.N = N = num_envs
        self.device = torch.device(device)
        self.wp_device = "cpu" if self.device.type == "cpu" else f"cuda:{self.device.index or 0}"
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self.settle_ctrl_steps = settle_ctrl_steps

        # ---------------------------------------------------------------- MuJoCo model (CPU) -> Warp
        m = build_model(c.object, timestep=c.timestep, cone=c.cone)
        self.m = m
        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        with wp.ScopedDevice(self.wp_device):
            self.mm = mjw.put_model(m)
            self.dd = mjw.put_data(m, d0, nworld=N, nconmax=nconmax, njmax=njmax)
        T = lambda a: wp.to_torch(a)  # noqa: E731  zero-copy view

        # expand randomized model fields to one copy per world
        self.M, self.nom = {}, {}
        for f in DR_FIELDS + ["gravity"]:
            arr = getattr(self.mm.opt if f == "gravity" else self.mm, f)
            t = T(arr)
            big = t.expand(N, *t.shape[1:]).clone().contiguous()
            new = wp.from_torch(big, dtype=arr.dtype)
            setattr(self.mm.opt if f == "gravity" else self.mm, f, new)
            self.M[f] = big
            self.nom[f] = t[0].clone()

        dd = self.dd
        self.qpos, self.qvel, self.ctrl = T(dd.qpos), T(dd.qvel), T(dd.ctrl)
        self.qacc_ws = T(dd.qacc_warmstart)
        self.mocap_quat = T(dd.mocap_quat)
        self.site_xpos = T(dd.site_xpos)
        self.time = T(dd.time)

        # ---------------------------------------------------------------- indices (same as CPU env)
        dev = self.device
        obj_body = m.body("obj_object").id
        tgt_body = m.body("target_object").id
        obj_jnt = m.joint("obj_object_joint").id
        self.obj_body = obj_body
        self.oq = int(m.jnt_qposadr[obj_jnt])
        self.od = int(m.jnt_dofadr[obj_jnt])
        hand_jnts = np.array([j for j in range(m.njnt) if j != obj_jnt])
        self.hq = torch.as_tensor(m.jnt_qposadr[hand_jnts], device=dev)
        self.hd = torch.as_tensor(m.jnt_dofadr[hand_jnts], device=dev)
        self.jnt_lo = torch.as_tensor(m.jnt_range[hand_jnts, 0], device=dev, dtype=torch.float32)
        self.jnt_hi = torch.as_tensor(m.jnt_range[hand_jnts, 1], device=dev, dtype=torch.float32)
        obj_geoms = np.where(m.geom_bodyid == obj_body)[0]
        tgt_geoms = np.where(m.geom_bodyid == tgt_body)[0]
        self.obj_geoms = torch.as_tensor(obj_geoms, device=dev)
        self.scaled_geoms = torch.as_tensor(np.concatenate([obj_geoms, tgt_geoms]), device=dev)
        self.tip_sites = torch.as_tensor([m.site(f"{b}_tip").id for b in FINGERTIP_BODIES], device=dev)
        owner = -np.ones(m.ngeom, dtype=np.int64)
        for i, b in enumerate(FINGERTIP_BODIES):
            for g in np.where(m.geom_bodyid == m.body(b).id)[0]:
                if m.geom_contype[g] or m.geom_conaffinity[g]:
                    owner[g] = i
        self.tip_owner = torch.as_tensor(owner, device=dev)
        is_obj = np.zeros(m.ngeom, dtype=bool)
        is_obj[obj_geoms] = True
        self.is_obj_geom = torch.as_tensor(is_obj, device=dev)
        self.ctrl_lo = torch.as_tensor(m.actuator_ctrlrange[:, 0], device=dev, dtype=torch.float32)
        self.ctrl_hi = torch.as_tensor(m.actuator_ctrlrange[:, 1], device=dev, dtype=torch.float32)
        self.origin = torch.tensor(OBJECT_SPAWN, device=dev, dtype=torch.float32)
        self.palm_center = torch.tensor([OBJECT_SPAWN[0], OBJECT_SPAWN[1], 0.045], device=dev)
        # actuator target as a linear function of hand joint positions (joints + fixed tendons)
        A = np.zeros((m.nu, len(hand_jnts)))
        col = {int(j): k for k, j in enumerate(hand_jnts)}
        for u in range(m.nu):
            tid = m.actuator_trnid[u, 0]
            if m.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT:
                A[u, col[tid]] = 1.0
            else:  # fixed tendon: sum_k coef_k * q_k
                adr, num = m.tendon_adr[tid], m.tendon_num[tid]
                for w in range(adr, adr + num):
                    A[u, col[int(m.wrap_objid[w])]] += m.wrap_prm[w]
        self.A = torch.as_tensor(A, device=dev, dtype=torch.float32)
        self.hand_dof_idx = self.hd

        # contact-force buffers (filled inside the captured graph)
        self.naconmax = int(dd.contact.geom.shape[0])
        with wp.ScopedDevice(self.wp_device):
            self._cids = wp.array(np.arange(self.naconmax, dtype=np.int32), dtype=wp.int32)
            self._cforce = wp.zeros(self.naconmax, dtype=wp.spatial_vector)
        self.c_geom = T(dd.contact.geom)
        self.c_world = T(dd.contact.worldid)
        self.nacon = T(dd.nacon)
        self.nefc = T(dd.nefc)          # constraint rows used per world
        self.njmax = njmax
        self.cforce = T(self._cforce)

        # ---------------------------------------------------------------- per-env state
        z = lambda *s, dt=torch.float32: torch.zeros(N, *s, device=dev, dtype=dt)  # noqa: E731
        self.t = z(dt=torch.long)
        self.goal_steps = z(dt=torch.long)
        self.hold = z(dt=torch.long)
        self.n_success = z(dt=torch.long)
        self.goal_angle = z()
        self.target_quat = z(4)
        self.prev_action = z(m.nu)
        self.prev_target = z(m.nu)
        # latency randomization: each episode executes the action chosen `delay` steps ago,
        # delay ~ U{0..action_delay_max}. act_hist[:, k] is the action from k steps back.
        self.delay_max = int(c.action_delay_max)
        if self.delay_max > 0:
            self.act_hist = z(self.delay_max + 1, m.nu)
            self.delay = z(dt=torch.long)
        self.ep_return = z()
        self.min_err = z()
        self.tip_steps = z(5)
        self.contact_flags = z(5)
        self.contact_force = z(5)
        self.dr_vec = z(5 + len(hand_jnts) + m.nu + 3 + 2)
        self.size_scale = torch.ones(N, device=dev)
        self.spawn_lift = z()                     # extra spawn height for objects bigger than the cube
        self.procedural = bool(c.dr.procedural_shapes)
        if self.procedural:
            assert len(obj_geoms) in (3, 7), \
                "procedural shapes need assets/objects/procedural.xml (3 boxes) or procedural_curved.xml (7 parts)"
            self.curved = len(obj_geoms) == 7     # boxes + capsules + spheres (envs/procedural.py)
            self.shape_vec = z(36 if self.curved else 18)   # privileged: the generated shape's parameters
        self.max_target_angle = math.radians(c.max_target_angle_deg)
        self._stats = None
        self.reset_stats()

        self.use_graph = (self.device.type == "cuda") if use_graph is None else use_graph
        self._graph = None
        self.reset_all()
        self.obs_dim = self._obs().shape[1]
        self.priv_dim = self._priv().shape[1]
        self.act_dim = m.nu

    # =========================================================================== physics
    def _physics(self):
        for _ in range(self.cfg.frame_skip):
            mjw.step(self.mm, self.dd)
        mjw.contact_force(self.mm, self.dd, self._cids, False, self._cforce)

    def _simulate(self):
        if not self.use_graph:
            with wp.ScopedDevice(self.wp_device):
                self._physics()
            return
        if self._graph is None:
            with wp.ScopedDevice(self.wp_device):
                self._physics()  # compile kernels before capture
                with wp.ScopedCapture() as cap:
                    self._physics()
            self._graph = cap.graph
        wp.capture_launch(self._graph)

    def _kinematics(self):
        with wp.ScopedDevice(self.wp_device):
            mjw.kinematics(self.mm, self.dd)

    # =========================================================================== randomization
    def _u(self, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, device=self.device, generator=self.gen)

    def _randomize(self, ids: torch.Tensor):
        c, M, nom, n = self.cfg.dr, self.M, self.nom, len(ids)
        for f in DR_FIELDS + ["gravity"]:
            M[f][ids] = nom[f]
        nh, nu = len(self.hq), self.m.nu
        if not c.enabled:
            s = torch.ones(n, device=self.device)
            mass = nom["body_mass"][self.obj_body].expand(n)
            vec = torch.cat([(mass * 10)[:, None], torch.ones(n, 4 + nh + nu, device=self.device),
                             (nom["gravity"] / 9.81).expand(n, 3),
                             torch.tensor([1.0, 0.1], device=self.device).expand(n, 2)], 1)
            self.dr_vec[ids] = vec
            self.size_scale[ids] = 1.0
            self.spawn_lift[ids] = 0.0
            if self.procedural:
                self.shape_vec[ids] = 0.0
            return
        g, b = self.scaled_geoms, self.obj_body
        s = self._u(*c.object_size_scale, n)
        if c.object_mass_log:  # log-uniform: as many light as heavy objects
            lo, hi = math.log(c.object_mass[0]), math.log(c.object_mass[1])
            mass = torch.exp(self._u(lo, hi, n))
        else:
            mass = self._u(*c.object_mass, n)
        if self.procedural and self.curved:
            size, pos, vis, fam = sample_curved(n, self.gen, self.device)
            size, pos = size * s[:, None, None], pos * s[:, None, None]
            com, moments, iquat = mass_properties_grid(size, pos, vis, mass)
            box = fam == 0      # box-only shapes do not overlap: use the exact formula there
            if bool(box.any()):
                _, com[box], moments[box], iquat[box] = mass_properties(size[box, :3], pos[box, :3], vis[box, :3], mass[box])
            aabb, rb = curved_aabb_and_rbound(size)
            og = self.obj_geoms
            M["geom_size"][ids[:, None], og[None]] = size
            M["geom_pos"][ids[:, None], og[None]] = pos
            M["geom_aabb"][ids[:, None], og[None]] = aabb
            M["geom_rbound"][ids[:, None], og[None]] = rb
            M["body_mass"][ids, b] = mass
            M["body_ipos"][ids, b] = com
            M["body_inertia"][ids, b] = moments
            M["body_iquat"][ids, b] = iquat
            radius = torch.where(vis, pos.norm(dim=-1) + rb, torch.zeros_like(rb)).amax(1)
            self.spawn_lift[ids] = radius - 0.03 * math.sqrt(3)
            self.shape_vec[ids] = curved_shape_vec(size, pos)
            s = radius / (0.03 * math.sqrt(3))
        elif self.procedural:
            he, pos, vis = sample_shapes(n, self.gen, self.device)
            he, pos = he * s[:, None, None], pos * s[:, None, None]
            _, com, moments, iquat = mass_properties(he, pos, vis, mass)
            aabb, rb = aabb_and_rbound(he)
            og = self.obj_geoms
            M["geom_size"][ids[:, None], og[None]] = he
            M["geom_pos"][ids[:, None], og[None]] = pos
            M["geom_aabb"][ids[:, None], og[None]] = aabb
            M["geom_rbound"][ids[:, None], og[None]] = rb
            M["body_mass"][ids, b] = mass
            M["body_ipos"][ids, b] = com
            M["body_inertia"][ids, b] = moments
            M["body_iquat"][ids, b] = iquat
            radius = torch.where(vis, pos.norm(dim=-1) + he.norm(dim=-1), torch.zeros_like(rb)).amax(1)
            self.spawn_lift[ids] = radius - 0.03 * math.sqrt(3)
            self.shape_vec[ids] = torch.cat([he.flatten(1), pos.flatten(1)], 1) * 10.0
            s = radius / (0.03 * math.sqrt(3))   # reported to the critic as the object's overall scale
        else:
            M["geom_size"][ids[:, None], g[None]] = nom["geom_size"][g][None] * s[:, None, None]
            M["geom_pos"][ids[:, None], g[None]] = nom["geom_pos"][g][None] * s[:, None, None]
            M["geom_rbound"][ids[:, None], g[None]] = nom["geom_rbound"][g][None] * s[:, None]
            M["geom_aabb"][ids[:, None], g[None]] = nom["geom_aabb"][g][None] * s[:, None, None, None]
            M["body_ipos"][ids, b] = nom["body_ipos"][b][None] * s[:, None]
            M["body_mass"][ids, b] = mass
            M["body_inertia"][ids, b] = nom["body_inertia"][b][None] * (mass / nom["body_mass"][b] * s * s)[:, None]
            self.spawn_lift[ids] = 0.03 * (s - 1.0)
        fr = self._u(*c.object_friction, n)
        roll = torch.stack([self._u(0.005, 0.02, n), self._u(0.0005, 0.002, n)], 1)
        og = self.obj_geoms
        M["geom_friction"][ids[:, None], og[None]] = torch.stack(
            [fr[:, None].expand(n, len(og)), roll[:, :1].expand(n, len(og)), roll[:, 1:].expand(n, len(og))], -1)
        damp = self._u(*c.joint_damping_scale, n, nh)
        M["dof_damping"][ids[:, None], self.hd[None]] = nom["dof_damping"][self.hd][None] * damp
        arm = self._u(*c.armature_scale, n)
        M["dof_armature"][ids[:, None], self.hd[None]] = nom["dof_armature"][self.hd][None] * arm[:, None]
        kp = self._u(*c.actuator_kp_scale, n, nu)
        M["actuator_gainprm"][ids, :, 0] = nom["actuator_gainprm"][:, 0][None] * kp
        M["actuator_biasprm"][ids, :, 1] = nom["actuator_biasprm"][:, 1][None] * kp
        fs = self._u(*c.force_limit_scale, n)
        M["actuator_forcerange"][ids] = nom["actuator_forcerange"][None] * fs[:, None, None]
        gs = self._u(*c.gravity_scale, n)
        grav = nom["gravity"][None] * gs[:, None]
        tilt = math.radians(c.gravity_tilt_deg) * torch.randn(n, 2, device=self.device, generator=self.gen) / math.sqrt(2)
        grav = grav + grav.norm(dim=1, keepdim=True) * torch.cat([tilt, torch.zeros(n, 1, device=self.device)], 1)
        M["gravity"][ids] = grav
        self.size_scale[ids] = s
        self.dr_vec[ids] = torch.cat([(mass * 10)[:, None], s[:, None], fr[:, None], arm[:, None], fs[:, None],
                                      damp, kp, grav / 9.81, roll * 100], 1)

    # =========================================================================== reset / goals
    def set_max_target_angle(self, rad: float):
        self.max_target_angle = float(rad)

    def _obj_quat(self):
        return self.qpos[:, self.oq + 3: self.oq + 7]

    def _new_goal(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        cur = self._obj_quat()[ids]
        rel = tq.sample_within(len(ids), self.max_target_angle, self.device, self.gen)
        tgt = tq.normalize(tq.mul(rel, cur))
        self.target_quat[ids] = tgt
        self.goal_angle[ids] = tq.distance(cur, tgt)
        self.goal_steps[ids] = 0
        self.hold[ids] = 0
        self.mocap_quat[ids, 0] = tgt

    def reset_idx(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        c, n = self.cfg, len(ids)
        self._randomize(ids)
        q = torch.zeros(n, self.qpos.shape[1], device=self.device)
        qh = torch.randn(n, len(self.hq), device=self.device, generator=self.gen) * c.init_qpos_noise
        qh = torch.max(torch.min(qh, self.jnt_hi), self.jnt_lo)
        q[:, self.hq] = qh
        pos = self.origin.expand(n, 3).clone()
        pos[:, :2] += self._u(-0.01, 0.01, n, 2)
        pos[:, 2] += self.spawn_lift[ids] + 0.005
        q[:, self.oq: self.oq + 3] = pos
        q[:, self.oq + 3: self.oq + 7] = tq.random_quat(n, self.device, self.gen)
        self.qpos[ids] = q
        self.qvel[ids] = 0.0
        self.qacc_ws[ids] = 0.0
        ctrl = torch.max(torch.min(qh @ self.A.T, self.ctrl_hi), self.ctrl_lo)
        self.ctrl[ids] = ctrl
        self.prev_target[ids] = ctrl
        self.prev_action[ids] = 2.0 * (ctrl - self.ctrl_lo) / (self.ctrl_hi - self.ctrl_lo) - 1.0
        if self.delay_max > 0:
            self.act_hist[ids] = self.prev_action[ids, None, :]
            self.delay[ids] = torch.randint(0, self.delay_max + 1, (n,), device=self.device, generator=self.gen)
        for buf in (self.t, self.goal_steps, self.hold, self.n_success, self.ep_return, self.tip_steps,
                    self.contact_flags, self.contact_force):
            buf[ids] = 0
        self.min_err[ids] = math.pi
        self._new_goal(ids)

    def reset_all(self):
        self.reset_idx(torch.arange(self.N, device=self.device))
        self._kinematics()
        return self._obs(), self._priv()

    # =========================================================================== step
    @torch.no_grad()
    def step(self, action: torch.Tensor):
        c, rc = self.cfg, self.cfg.reward
        a = action.clamp(-1.0, 1.0)
        a_exec = a
        if self.delay_max > 0:
            self.act_hist = torch.cat([a[:, None], self.act_hist[:, :-1]], 1)
            a_exec = self.act_hist[torch.arange(self.N, device=self.device), self.delay]
        target = self.ctrl_lo + 0.5 * (a_exec + 1.0) * (self.ctrl_hi - self.ctrl_lo)
        target = c.action_ema * target + (1.0 - c.action_ema) * self.prev_target
        self.prev_target = target
        self.ctrl.copy_(target)
        self._simulate()
        self.t += 1
        self.goal_steps += 1
        self._contacts()

        # first goal is (re)drawn once the freshly spawned object has landed
        landed = torch.nonzero(self.t == self.settle_ctrl_steps).squeeze(1)
        self._new_goal(landed)

        obj_pos = self.qpos[:, self.oq: self.oq + 3]
        obj_quat = self._obj_quat()
        err = tq.distance(obj_quat, self.target_quat)
        self.min_err = torch.minimum(self.min_err, err)
        dist = (obj_pos - self.palm_center).norm(dim=1)

        if rc.orient_type == "inverse":
            r_orient = rc.orient_weight / (err + rc.orient_eps)
        else:
            r_orient = rc.orient_weight * torch.exp(-rc.orient_exp_k * err)
        reward = (r_orient - rc.pos_weight * dist + rc.contact_weight * self.contact_flags.mean(1)
                  - rc.smooth_weight * ((a - self.prev_action) ** 2).sum(1) - rc.action_weight * (a ** 2).sum(1))
        self.prev_action = a

        dropped = ((obj_pos[:, 2] < c.drop_height) | ((obj_pos[:, :2] - self.palm_center[:2]).norm(dim=1) > c.drop_radius)
                   | ~torch.isfinite(obj_pos).all(1))
        reward = reward - rc.drop_penalty * dropped.float()
        inside = (err < c.success_threshold) & ~dropped & (self.t > self.settle_ctrl_steps)
        self.hold = torch.where(inside, self.hold + 1, torch.zeros_like(self.hold))
        success = self.hold >= c.success_hold
        reward = reward + rc.success_bonus * success.float()
        self.n_success += success.long()
        st = self._stats
        st["goal_succ"] += success.sum()
        st["tts_sum"] += (self.goal_steps * success).sum()
        terminated = dropped.clone()
        if c.resample_goal_on_success:
            self._new_goal(torch.nonzero(success).squeeze(1))
        else:
            terminated |= success
        truncated = ~terminated & (self.t >= c.max_steps)
        done = terminated | truncated
        unfinished = done & ~(success & (not c.resample_goal_on_success))
        st["goal_fail"] += unfinished.sum()
        self.ep_return += reward
        st["nefc_max"] = torch.maximum(st["nefc_max"], self.nefc.max().float())
        st["nacon_max"] = torch.maximum(st["nacon_max"], self.nacon[0].float())
        st["err_sum"] += err.sum()
        st["err_n"] += self.N

        obs_final = self._obs()
        priv_final = self._priv()
        ids = torch.nonzero(done).squeeze(1)
        if len(ids):
            st["ep_n"] += len(ids)
            st["ret"] += self.ep_return[ids].sum()
            st["len"] += self.t[ids].sum()
            st["succ_ep"] += (self.n_success[ids] > 0).sum()
            st["n_succ"] += self.n_success[ids].sum()
            st["drop"] += dropped[ids].sum()
            st["final_err"] += err[ids].sum()
            st["min_err"] += self.min_err[ids].sum()
            st["tip"] += (self.tip_steps[ids] / self.t[ids, None]).sum(0)
            self.reset_idx(ids)
            self._kinematics()
            obs, priv = self._obs(), self._priv()
        else:
            obs, priv = obs_final, priv_final
        info = dict(orient_err=err, success=success, dropped=dropped)
        return obs, priv, reward, terminated, truncated, obs_final, priv_final, info

    # =========================================================================== contacts
    def _contacts(self):
        n = int(self.nacon[0].item())
        n = min(n, self.naconmax)
        flags = torch.zeros(self.N, 5, device=self.device)
        force = torch.zeros(self.N, 5, device=self.device)
        if n:
            g = self.c_geom[:n].long()
            w = self.c_world[:n].long()
            o1, o2 = self.is_obj_geom[g[:, 0]], self.is_obj_geom[g[:, 1]]
            other = torch.where(o1, g[:, 1], g[:, 0])
            finger = self.tip_owner[other]
            keep = (o1 | o2) & (finger >= 0)
            w, finger = w[keep], finger[keep]
            fn = self.cforce[:n][keep][:, 0].abs()   # normal component, contact frame
            flags.index_put_((w, finger), torch.ones_like(fn), accumulate=True)
            force.index_put_((w, finger), fn, accumulate=True)
        self.contact_flags = (flags > 0).float()
        self.contact_force = force
        self.tip_steps += self.contact_flags

    # =========================================================================== observations
    def _obs(self) -> torch.Tensor:
        dr, N, dev, gen = self.cfg.dr, self.N, self.device, self.gen
        qpos = self.qpos[:, self.hq]
        qvel = self.qvel[:, self.hd]
        obj_pos = self.qpos[:, self.oq: self.oq + 3] - self.origin
        obj_quat = self._obj_quat()
        if dr.enabled:
            qpos = qpos + dr.obs_noise_qpos * torch.randn(qpos.shape, device=dev, generator=gen)
            qvel = qvel + dr.obs_noise_qvel * torch.randn(qvel.shape, device=dev, generator=gen)
            obj_pos = obj_pos + dr.obs_noise_obj_pos * torch.randn(N, 3, device=dev, generator=gen)
            ang = (dr.obs_noise_obj_rot * torch.randn(N, device=dev, generator=gen)).abs()
            obj_quat = tq.mul(tq.axis_angle(tq.random_axis(N, dev, gen), ang), obj_quat)
        obj_quat = tq.canonical(obj_quat)
        tips = (self.site_xpos[:, self.tip_sites] - self.origin).reshape(N, -1)
        v = self.qvel[:, self.od: self.od + 6]
        return torch.cat([qpos, qvel * 0.1, tips, obj_pos, obj_quat, v[:, :3], v[:, 3:] * 0.1,
                          tq.canonical(self.target_quat), tq.diff(obj_quat, self.target_quat), self.prev_action], 1)

    def _priv(self) -> torch.Tensor:
        obj_pos = self.qpos[:, self.oq: self.oq + 3] - self.origin
        q = self._obj_quat()
        err = tq.distance(q, self.target_quat)
        return torch.cat([obj_pos, tq.canonical(q), tq.diff(q, self.target_quat), err[:, None],
                          (self.hold.float() / self.cfg.success_hold)[:, None], self.contact_flags,
                          self.contact_force.clamp(max=10.0), self.dr_vec]
                         + ([self.shape_vec] if self.procedural else []), 1)

    # =========================================================================== stats
    def reset_stats(self):
        z = lambda: torch.zeros((), device=self.device)  # noqa: E731
        self._stats = {k: z() for k in ["ep_n", "ret", "len", "succ_ep", "n_succ", "drop", "final_err", "min_err",
                                        "goal_succ", "goal_fail", "tts_sum", "err_sum", "err_n", "nefc_max", "nacon_max"]}
        self._stats["tip"] = torch.zeros(5, device=self.device)

    def pop_stats(self) -> dict:
        s = {k: v.detach().cpu().numpy() for k, v in self._stats.items()}
        self.reset_stats()
        n = float(s["ep_n"])
        gs, gf = float(s["goal_succ"]), float(s["goal_fail"])
        out = {"goals_succeeded": gs, "goals_failed": gf,
               "goal/success_rate": gs / (gs + gf) if gs + gf else float("nan"),
               "goal/time_to_success_steps": float(s["tts_sum"]) / gs if gs else float("nan"),
               "step/orient_err_deg": math.degrees(float(s["err_sum"]) / max(float(s["err_n"]), 1)),
               "episode/count": n,
               # if either reaches 1.0 the solver is dropping constraints -> raise njmax / nconmax
               "physics/constraint_rows_used_frac": float(s["nefc_max"]) / self.njmax,
               "physics/contact_slots_used_frac": float(s["nacon_max"]) / self.naconmax}
        if n:
            out.update({
                "episode/return_mean": float(s["ret"]) / n, "episode/length": float(s["len"]) / n,
                "episode/success_rate": float(s["succ_ep"]) / n,
                "episode/consecutive_successes": float(s["n_succ"]) / n,
                "episode/drop_rate": float(s["drop"]) / n,
                "episode/final_orient_err_deg": math.degrees(float(s["final_err"]) / n),
                "episode/min_orient_err_deg": math.degrees(float(s["min_err"]) / n),
            })
            for name, v in zip(["ff", "mf", "rf", "lf", "th"], s["tip"] / n):
                out[f"contact/{name}"] = float(v)
        return out
