"""Causal latency result: ablation runs with vs without latency randomization, 3 seeds each,
evaluated on the cube at FIXED delays (0 / 50 / 100 ms) under the same randomized physics.

    python -m evaluation.latency_ablation    -> results/ablations/latency.json, results/ablations/latency.md
"""
import copy
import json
from pathlib import Path

import numpy as np

from evaluation.evaluate import load_policy, run_episodes, summarize_single

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    out = {}
    for v in ["full", "latency_dr"]:
        for s in [0, 1, 2]:
            ac, cfg, _ = load_policy(str(ROOT / f"runs/abl_{v}_s{s}/checkpoints/latest.pt"))
            for d in [0, 1, 2]:
                c = copy.deepcopy(cfg["env"])
                c.update(object="cube", resample_goal_on_success=False, action_delay=d, action_delay_max=0)
                c["dr"]["enabled"] = True
                r = summarize_single(run_episodes(ac, c, 200, 180.0, 777, 10))
                out.setdefault(v, {}).setdefault(str(d), []).append(r["success_rate"] * 100)
                print(v, s, d, f"{r['success_rate']*100:.1f}", flush=True)
    p = ROOT / "results/ablations"
    p.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p / "latency.json", "w"), indent=2)
    lines = ["| Variant | 0 ms | 50 ms | 100 ms |", "|---|---|---|---|"]
    for v, name in [("full", "Full system"), ("latency_dr", "Full + latency randomization")]:
        lines.append(f"| {name} | " + " | ".join(f"{np.mean(out[v][str(d)]):.1f} ± {np.std(out[v][str(d)]):.1f}"
                                                   for d in range(3)) + " |")
    (p / "latency.md").write_text("Cube, randomized physics, fixed actuation delay; success on full SO(3), mean ± std "
                                  "over 3 seeds x 200 episodes.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
