"""Build results/bench/summary.md from the standard-benchmark JSONs (evaluate.py --bench).

    python -m evaluation.bench_summary

Each policy is a list of run prefixes; a prefix's files are results/bench/<prefix>_d<delay>.json.
Several prefixes are merged per seed, so a policy's held-out objects can come from a separate run
(e.g. v4 @ 2.8B was scored on the four new objects after its main benchmark).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "bench"

STANDARD = ["cube", "sphere", "cylinder", "l_block", "capsule", "ellipsoid", "dumbbell", "jack"]
HELD_OUT = ["ring", "cone", "octahedron", "teardrop"]  # shapes the procedural generators cannot make
FINAL = "v5"

# label -> seeds, each seed a list of run prefixes whose results are merged
POLICIES = {
    "v1": [["gpu_full"]],
    "latency ablation": [["abl_latency_dr_s0"]],
    "v2": [[f"v2_s{i}"] for i in range(3)],
    "v3": [[f"v3_s{i}"] for i in range(3)],
    "v4 @ 2.0B": [[f"v4_s{i}"] for i in range(3)],
    "v4 @ 2.8B": [[f"v4c_s{i}", f"v4c_new_s{i}"] for i in range(3)],
    "v5": [[f"v5_s{i}"] for i in range(3)],
}
DELAYS = {0: "0 ms", 1: "50 ms", 2: "100 ms"}


def load(prefixes: list[str], delay: int) -> dict[str, float]:
    out = {}
    for p in prefixes:
        f = BENCH / f"{p}_d{delay}.json"
        if f.exists():
            res = json.load(open(f))["results"]
            out.update({o: r["full_so3"]["success_rate"] * 100 for o, r in res.items()})
    return out


def table(objects: list[str], delay: int) -> list[str]:
    lines = ["| policy | " + " | ".join(objects) + " | mean |", "|" + "---|" * (len(objects) + 2)]
    for label, seeds in POLICIES.items():
        runs = [load(s, delay) for s in seeds]
        runs = [r for r in runs if all(o in r for o in objects)]
        if not runs:
            continue
        per_obj = np.array([[r[o] for o in objects] for r in runs])
        means = per_obj.mean(1)
        n = len(runs)
        name = f"{label} ({n} seed{'s' if n > 1 else ''})"
        mean = f"{means.mean():.1f}" + (f" ± {means.std(ddof=1):.1f}" if n > 1 else "")
        cells = [f"{v:.0f}" for v in per_obj.mean(0)]
        if label == FINAL:
            name, mean = f"**{label} (final, {n} seeds)**", f"**{mean}**"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {mean} |")
    return lines


def main():
    md = ["# Standard benchmark: single-goal success (%), full SO(3), 100 episodes per object per seed", "",
          "Same conditions for every policy: configs/gpu.yaml randomization ranges + fixed actuation delay. "
          "Seed means; ± = sample std across seeds. The final policy is v5 (v1 → v3 → v4 → v5 fine-tuning chain; "
          "v2 was a separate from-scratch run).", ""]
    for d, name in DELAYS.items():
        md += ["", f"## Delay {name}", ""] + table(STANDARD, d)
    md += ["", "", "# Held-out shapes (never trained on; the procedural generators cannot make them)", "",
           "Only policies trained with procedural shapes are scored here.", ""]
    for d, name in DELAYS.items():
        md += ["", f"## Delay {name}", ""] + table(HELD_OUT, d)
    out = BENCH / "summary.md"
    out.write_text("\n".join(md) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
