"""Raw MuJoCo Warp throughput for the Shadow Hand scene on GPU.

    python scripts/bench_warp.py --nworld 1024 4096 8192
Reports env-steps/s, where one env step = frame_skip physics steps (20 Hz control).
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

from envs.scene import build_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--nworld", type=int, nargs="+", default=[1024, 4096, 8192])
ap.add_argument("--frame_skip", type=int, default=10)
ap.add_argument("--nconmax", type=int, default=48, help="contacts per world")
ap.add_argument("--njmax", type=int, default=320, help="constraint rows per world")
ap.add_argument("--cone", default="pyramidal")
a = ap.parse_args()

wp.config.quiet = True
m = build_model("cube", timestep=0.005, cone=a.cone)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
for _ in range(100):
    mujoco.mj_step(m, d)  # cube settled in the palm, so contacts are realistic
lo = torch.tensor(m.actuator_ctrlrange[:, 0], device="cuda")
hi = torch.tensor(m.actuator_ctrlrange[:, 1], device="cuda")

for nw in a.nworld:
    mm = mjw.put_model(m)
    dd = mjw.put_data(m, d, nworld=nw, nconmax=a.nconmax, njmax=a.njmax)
    ctrl = wp.to_torch(dd.ctrl)

    def substeps():
        for _ in range(a.frame_skip):
            mjw.step(mm, dd)

    substeps()  # compile kernels
    with wp.ScopedCapture() as cap:
        substeps()
    graph = cap.graph
    target = torch.zeros_like(ctrl)
    torch.cuda.synchronize()
    n, t = 0, time.time()
    max_con = 0
    while time.time() - t < 10:
        target = 0.9 * target + 0.1 * (lo + (hi - lo) * torch.rand_like(target)) * 0.6
        ctrl.copy_(target)
        wp.capture_launch(graph)
        n += 1
        if n % 20 == 0:
            max_con = max(max_con, int(wp.to_torch(dd.nacon)[0].item()))
    torch.cuda.synchronize()
    dt = time.time() - t
    qpos = wp.to_torch(dd.qpos)
    obj_z = qpos[:, -5]
    print(f"nworld {nw:6d}: {n * nw / dt:10.0f} env-steps/s  ({n * nw * a.frame_skip / dt:11.0f} physics steps/s)  "
          f"contacts used {max_con}/{a.nconmax * nw}  objects still on palm {(obj_z > 0).float().mean().item():.0%}  "
          f"finite {bool(torch.isfinite(qpos).all())}", flush=True)
    del dd, mm
