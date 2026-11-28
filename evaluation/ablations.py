"""Ablation study: evaluate every trained variant x seed, aggregate across seeds, plot.

Training happens on the GPU with scripts/run_ablations.sh (runs named abl_<variant>_s<seed>).
Each variant changes exactly one thing relative to the full system:

    full           everything on
    no_dr          no domain randomization (nominal physics, no observation noise) during training
    no_curriculum  targets drawn from full SO(3) from the first step
    symmetric      critic sees only the actor's observation (no privileged state)
    no_smooth      no action-smoothness penalty in the reward
    latency_dr     (extension) full system + per-episode action delay of 0-2 control steps during training

Every variant is evaluated with domain randomization ON (the deployment-like setting), so no_dr
measures how a policy trained on nominal physics copes with physics it never saw. full and no_dr
are also evaluated on nominal physics, to separate "can't do the task" from "can't handle variation".

    python -m evaluation.ablations eval            # evaluate all finished runs (skips existing results)
    python -m evaluation.ablations report          # tables + figures from the eval jsons and metrics.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ablations"
VARIANTS = ["full", "no_dr", "no_curriculum", "symmetric", "no_smooth", "latency_dr"]
LABELS = {"full": "Full system", "no_dr": "No domain randomization", "no_curriculum": "No curriculum",
          "symmetric": "Symmetric critic", "no_smooth": "No smoothness penalty",
          "latency_dr": "Full + latency randomization"}
COLORS = {"full": "#264653", "no_dr": "#e76f51", "no_curriculum": "#e9c46a", "symmetric": "#2a9d8f",
          "no_smooth": "#8d6cab", "latency_dr": "#457b9d"}


def runs_for(v: str) -> list[Path]:
    return sorted(p for p in (ROOT / "runs").glob(f"abl_{v}_s*") if (p / "checkpoints" / "latest.pt").exists())


def cmd_eval(episodes: int, workers: int, only_done: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        for run in runs_for(v):
            if only_done and not (run / "DONE").exists():
                print(f"skip {run.name} (training not finished)")
                continue
            ck = run / "checkpoints" / "latest.pt"
            jobs = [("", [])]
            if v in ("full", "no_dr"):
                jobs.append(("_nominal", ["--no-dr"]))
            for suffix, extra in jobs:
                out = OUT / f"{run.name}{suffix}_eval.json"
                if out.exists():
                    continue
                cmd = [sys.executable, "-m", "evaluation.evaluate", "--ckpt", str(ck), "--objects", "cube",
                       "--episodes", str(episodes), "--workers", str(workers), "--out", str(out), *extra]
                print("$", " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True)


# ----------------------------------------------------------------------------------- report
def _metrics(path: Path) -> dict:
    r = json.load(open(path))["results"]["cube"]
    f, e, mg = r["full_so3"], r["easy_lt90"], r["multi_goal_full_so3"]
    return dict(succ=f["success_rate"] * 100, succ90=e["success_rate"] * 100, drop=f["drop_rate"] * 100,
                err=f["final_err_deg"][0], consec=mg["consecutive_successes"][0],
                jerk=mg.get("action_delta_sq", [np.nan])[0], n=f["episodes"])


def _ms(xs, fmt="{:.1f}"):
    xs = np.asarray(xs, float)
    if len(xs) == 0:
        return "–"
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(xs.mean())} ± {fmt.format(xs.std(ddof=1))}"


def _curve(run: Path, key: str):
    rows = list(csv.DictReader(open(run / "metrics.csv")))
    x = np.array([float(r["steps"]) for r in rows])
    y = np.array([float(r[key]) if r.get(key) not in (None, "", "nan") else np.nan for r in rows])
    return x, y


def _ema(y, a=0.02):
    out, m = np.empty_like(y), np.nan
    for i, v in enumerate(y):
        if np.isfinite(v):
            m = v if not np.isfinite(m) else (1 - a) * m + a * v
        out[i] = m
    return out


def _steps_to(run: Path, key: str, thresh: float, need_full_range: bool = True):
    """First env step at which the smoothed metric reaches `thresh` with targets drawn from full SO(3)."""
    x, y = _curve(run, key)
    _, ang = _curve(run, "curriculum/max_angle_deg")
    ys = _ema(y)
    ok = (ys >= thresh) & ((ang >= 180) if need_full_range else True)
    return float(x[np.argmax(ok)]) if ok.any() else np.nan


def cmd_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = {}
    for v in VARIANTS:
        ms = [_metrics(p) for p in sorted(OUT.glob(f"abl_{v}_s*_eval.json")) if "_nominal" not in p.name]
        nom = [_metrics(p) for p in sorted(OUT.glob(f"abl_{v}_s*_nominal_eval.json"))]
        runs = [r for r in runs_for(v) if (r / "metrics.csv").exists()]
        per[v] = dict(ms=ms, nom=nom, runs=runs)

    lines = ["| Variant | Seeds | Success, full SO(3) (%) | Success, < 90° (%) | Drop rate (%) | Final error (°) | "
             "Goals in a row (20 s) | Action jitter ‖Δa‖² | Steps to 50% goal success on full SO(3) (M) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        ms = per[v]["ms"]
        if not ms:
            continue
        g = lambda k: [m[k] for m in ms]  # noqa: E731
        st = [_steps_to(r, "goal/success_rate", 0.5) / 1e6 for r in per[v]["runs"]]
        st_s = _ms([s for s in st if np.isfinite(s)], "{:.0f}") + (
            f" ({sum(np.isnan(st))} never)" if any(np.isnan(st)) else "")
        lines.append(f"| {LABELS[v]} | {len(ms)} | {_ms(g('succ'))} | {_ms(g('succ90'))} | {_ms(g('drop'))} | "
                     f"{_ms(g('err'))} | {_ms(g('consec'), '{:.2f}')} | {_ms(g('jerk'), '{:.3f}')} | {st_s} |")
    nom_lines = ["| Variant | Evaluated on | Success, full SO(3) (%) | Drop rate (%) | Goals in a row (20 s) |",
                 "|---|---|---|---|---|"]
    for v in ("full", "no_dr"):
        for label, key in (("nominal physics", "nom"), ("randomized physics", "ms")):
            ms = per[v][key]
            if ms:
                nom_lines.append(f"| {LABELS[v]} | {label} | {_ms([m['succ'] for m in ms])} | "
                                 f"{_ms([m['drop'] for m in ms])} | {_ms([m['consec'] for m in ms], '{:.2f}')} |")
    md = ("Mean ± std across seeds; each seed evaluated on 200 episodes per protocol (cube, randomized physics).\n\n"
          + "\n".join(lines) + "\n\n" + "\n".join(nom_lines) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablations.md").write_text(md)
    print(md)

    # per-seed raw numbers, for anyone who wants to re-aggregate
    raw = {v: [dict(m, run=str(p.name)) for m, p in zip(per[v]["ms"], sorted(
        q for q in OUT.glob(f"abl_{v}_s*_eval.json") if "_nominal" not in q.name))] for v in VARIANTS}
    json.dump(raw, open(OUT / "ablations_per_seed.json", "w"), indent=2)

    # learning curves: mean across seeds, shaded min..max
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    panels = [("episode/consecutive_successes", "Goals in a row per 10-s training episode"),
              ("goal/success_rate", "Goal success rate (at current curriculum level)"),
              ("episode/drop_rate", "Drop rate")]
    for ax, (key, title) in zip(axes, panels):
        for v in VARIANTS:
            runs = per[v]["runs"]
            if not runs:
                continue
            curves = [_curve(r, key) for r in runs]
            grid = np.linspace(0, min(c[0].max() for c in curves), 300)
            ys = np.stack([np.interp(grid, c[0], _ema(c[1])) for c in curves])
            ax.plot(grid / 1e6, ys.mean(0), color=COLORS[v], lw=1.6, label=f"{LABELS[v]} (n={len(runs)})")
            if len(runs) > 1:
                ax.fill_between(grid / 1e6, ys.min(0), ys.max(0), color=COLORS[v], alpha=0.15)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("env steps (M)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "ablation_curves.png", dpi=130)

    # final evaluation: bars = mean across seeds, dots = individual seeds
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (k, title) in zip(axes, [("succ", "Success, full SO(3) (%)"), ("consec", "Goals in a row (20 s)"),
                                     ("drop", "Drop rate (%)")]):
        vs = [v for v in VARIANTS if per[v]["ms"]]
        for i, v in enumerate(vs):
            vals = np.array([m[k] for m in per[v]["ms"]])
            ax.bar(i, vals.mean(), color=COLORS[v], alpha=0.85)
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, color="k", s=12, zorder=3)
        ax.set_xticks(range(len(vs)), [LABELS[v].replace(" ", "\n", 1) for v in vs], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Ablations: final policy evaluated on randomized physics (bar = mean over seeds, dots = seeds)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "ablation_bars.png", dpi=130)
    print("wrote results/ablation_curves.png, results/ablation_bars.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "report"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--include-unfinished", action="store_true")
    a = ap.parse_args()
    if a.cmd == "eval":
        cmd_eval(a.episodes, a.workers, not a.include_unfinished)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
