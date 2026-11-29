"""Benchmark figure for the README: mean success over the 8 test objects at 0 / 50 / 100 ms delay.

    python -m evaluation.plot_benchmark    -> results/benchmark.png  (reads results/bench/*.json)
"""
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "results" / "bench"
OBJECTS = ["cube", "sphere", "cylinder", "l_block", "capsule", "ellipsoid", "dumbbell", "jack"]
POLICIES = {  # label -> benchmark json stems (one per seed)
    "v1: cube only, no delay": ["gpu_full"],
    "v2: procedural shapes, wide ranges": ["v2_s0", "v2_s1", "v2_s2"],
    "v5: final (delay, procedural shapes, wide ranges)": ["v5_s0", "v5_s1", "v5_s2"],
}
COLORS = ["#9aa5b1", "#e9a23b", "#2a7f62"]


def seed_means(stems, d):
    out = []
    for s in stems:
        rep = json.load(open(B / f"{s}_d{d}.json"))
        out.append(100 * st.mean(rep["results"][o]["full_so3"]["success_rate"] for o in OBJECTS))
    return out


def main():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    w = 0.26
    for i, ((label, stems), c) in enumerate(zip(POLICIES.items(), COLORS)):
        vals = [seed_means(stems, d) for d in range(3)]
        m = [np.mean(v) for v in vals]
        e = [np.std(v) if len(v) > 1 else 0 for v in vals]
        bars = ax.bar(x + (i - 1) * w, m, w, yerr=e, capsize=3, color=c, label=label)
        for b, v, err in zip(bars, m, e):
            ax.text(b.get_x() + b.get_width() / 2, v + err + 1.5, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["no delay", "50 ms delay", "100 ms delay"])
    ax.set_ylabel("success, mean over 8 objects (%)")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Same test for every policy: the cube plus 7 objects not used in training", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "benchmark.png", dpi=140)
    print("wrote results/benchmark.png")


if __name__ == "__main__":
    main()
