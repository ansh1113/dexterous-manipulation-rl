"""Train and evaluate every ablation with an identical budget, then write a markdown table.

    python -m evaluation.ablations --steps 50000000            # train + eval all
    python -m evaluation.ablations --only no_dr no_curriculum  # subset
    python -m evaluation.ablations --eval-only                 # re-evaluate existing runs

Each variant changes exactly one thing relative to the full system.
Every variant is evaluated with domain randomization ON (the deployment-like setting),
so "no_dr" measures how a policy trained on nominal physics copes with physics it never saw.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "full": [],
    "no_dr": ["env.dr.enabled=false"],
    "no_curriculum": ["curriculum.enabled=false"],
    "symmetric": ["model.asymmetric=false"],
    "no_smooth": ["env.reward.smooth_weight=0.0"],
}


def run(cmd: list[str]):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def fmt_p(r: dict, key: str, ci: str) -> str:
    return f"{r[key]*100:.1f}% [{r[ci][0]*100:.0f}–{r[ci][1]*100:.0f}]"


def table(names: list[str], prefix: str) -> str:
    lines = ["| Variant | Success, full SO(3) | Success, < 90° | Drop rate (SO(3)) | Final error (deg) | "
             "Consecutive successes (20 s) |", "|---|---|---|---|---|---|"]
    for n in names:
        p = ROOT / "results" / f"{prefix}{n}_eval.json"
        if not p.exists():
            continue
        r = json.load(open(p))["results"]["cube"]
        f, e, mg = r["full_so3"], r["easy_lt90"], r.get("multi_goal_full_so3")
        cs = f"{mg['consecutive_successes'][0]:.2f} ± {mg['consecutive_successes'][0]-mg['consecutive_successes'][1]:.2f}" if mg else "–"
        lines.append(f"| {n} | {fmt_p(f, 'success_rate', 'success_ci')} | {fmt_p(e, 'success_rate', 'success_ci')} | "
                     f"{fmt_p(f, 'drop_rate', 'drop_ci')} | {f['final_err_deg'][0]:.1f} | {cs} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=50e6)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--prefix", default="abl_")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    names = a.only or list(VARIANTS)
    py = sys.executable
    for n in names:
        run_name = f"{a.prefix}{n}"
        ck = ROOT / "runs" / run_name / "checkpoints" / "latest.pt"
        if not a.eval_only and not ck.exists():
            run([py, "-m", "training.train", "--name", run_name, "--set", f"total_steps={int(a.steps)}",
                 f"seed={a.seed}", *VARIANTS[n]])
        if ck.exists():
            run([py, "-m", "evaluation.evaluate", "--ckpt", str(ck), "--episodes", str(a.episodes),
                 "--out", str(ROOT / "results" / f"{run_name}_eval.json")])
    md = table(names, a.prefix)
    (ROOT / "results" / "ablations.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
