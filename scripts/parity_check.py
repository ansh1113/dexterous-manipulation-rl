"""Check the GPU env (envs/warp_env.py) against the CPU reference (envs/hand_env.py).

Each step: copy the CPU env's exact state into GPU world 0, apply the same action in both,
and compare observation, privileged state, reward and fingertip contacts. Re-syncing every
step isolates per-step differences from the chaotic divergence of contact dynamics.
Domain randomization (and so observation noise) is off so both are deterministic.

    python scripts/parity_check.py --device cuda:0 --steps 150
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from envs.hand_env import ShadowHandReorientEnv  # noqa: E402
from envs.warp_env import WarpReorientEnv  # noqa: E402
from training.train import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--nworld", type=int, default=8)
a = ap.parse_args()

cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")["env"]
cfg["dr"]["enabled"] = False
cfg["max_steps"] = 10_000
cpu = ShadowHandReorientEnv(cfg, seed=0)
gpu = WarpReorientEnv(cfg, a.nworld, device=a.device, seed=0, use_graph=False)
dev = gpu.device
cpu.set_max_target_angle(np.pi)
cpu.reset(seed=0)

names = ["qpos", "qvel", "tips", "obj_pos", "obj_quat", "obj_linvel", "obj_angvel", "target", "quat_diff", "prev_act"]
sizes = [24, 24, 15, 3, 4, 3, 3, 4, 4, 20]
bounds = np.cumsum([0] + sizes)
rng = np.random.default_rng(1)
worst = {n: 0.0 for n in names}
worst_priv, worst_rew, contact_mismatch, steps_done = 0.0, 0.0, 0, 0
a_prev = cpu.prev_action.copy()

for k in range(a.steps):
    # ---- copy CPU state into world 0
    d = cpu.data
    gpu.qpos[0] = torch.as_tensor(d.qpos, device=dev, dtype=torch.float32)
    gpu.qvel[0] = torch.as_tensor(d.qvel, device=dev, dtype=torch.float32)
    gpu.qacc_ws[0] = torch.as_tensor(d.qacc_warmstart, device=dev, dtype=torch.float32)
    gpu.ctrl[0] = torch.as_tensor(d.ctrl, device=dev, dtype=torch.float32)
    gpu.prev_target[0] = torch.as_tensor(cpu.prev_target, device=dev, dtype=torch.float32)
    gpu.prev_action[0] = torch.as_tensor(cpu.prev_action, device=dev, dtype=torch.float32)
    gpu.target_quat[0] = torch.as_tensor(cpu.target_quat, device=dev, dtype=torch.float32)
    gpu.mocap_quat[0, 0] = gpu.target_quat[0]
    gpu.hold[0] = cpu.hold
    gpu.t[:] = 100  # past the settle window
    gpu.t[0] = cpu.t + 100  # offset so the GPU env's post-reset goal redraw never fires
    # ---- same action
    act = np.clip(a_prev + rng.normal(0, 0.15, 20), -1, 1)
    a_prev = act
    act_all = torch.zeros(gpu.N, 20, device=dev)
    act_all[0] = torch.as_tensor(act, device=dev, dtype=torch.float32)
    o_c, r_c, te_c, tr_c, info_c = cpu.step(act)
    o_g, p_g, r_g, te_g, tr_g, of_g, pf_g, info_g = gpu.step(act_all)
    o_g, p_g = of_g[0].cpu().numpy(), pf_g[0].cpu().numpy()  # pre-reset values
    for n, lo, hi in zip(names, bounds[:-1], bounds[1:]):
        worst[n] = max(worst[n], float(np.abs(o_c[lo:hi] - o_g[lo:hi]).max()))
    worst_priv = max(worst_priv, float(np.abs(info_c["priv"][:23] - p_g[:23]).max()))  # skip contact forces
    worst_rew = max(worst_rew, abs(r_c - float(r_g[0])))
    contact_mismatch += int((cpu.contact_flags != gpu.contact_flags[0].cpu().numpy()).any())
    steps_done += 1
    if te_c:
        print(f"CPU episode ended at step {k} (dropped) - stopping")
        break

print(f"compared {steps_done} steps")
for n in names:
    print(f"  max |obs diff| {n:11s} {worst[n]:.2e}")
print(f"  max |priv diff| (pose/goal/contacts) {worst_priv:.2e}")
print(f"  max |reward diff| {worst_rew:.2e}")
print(f"  steps with differing fingertip-contact flags: {contact_mismatch}/{steps_done}")
print("  last-step fingertip normal force  CPU", np.round(cpu.contact_force, 3),
      " GPU", np.round(gpu.contact_force[0].cpu().numpy(), 3))
