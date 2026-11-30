"""Stress tests: push one physical factor at a time beyond the range seen in training and measure
how single-goal success (full SO(3), cube) degrades. Every other factor keeps its training
randomization, so each curve isolates one source of sim-to-real style mismatch.

    python -m evaluation.stress --ckpt runs/gpu_full/checkpoints/latest.pt
    python -m evaluation.stress --plot-only

Writes results/stress_<run>.json and results/stress.png.
"""
from __future__ import annotations

import argparse
import copy
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def _fix(cfg, key, v):
    cfg["dr"][key] = [v, v]


def _strength(cfg, v):
    cfg["dr"]["actuator_kp_scale"] = [v, v]
    cfg["dr"]["force_limit_scale"] = [v, v]


def _noise(cfg, v):
    for k in ["obs_noise_qpos", "obs_noise_qvel", "obs_noise_obj_pos", "obs_noise_obj_rot"]:
        cfg["dr"][k] = cfg["dr"][k] * v


def _delay(cfg, v):
    cfg["action_delay"] = int(v)
    cfg["action_delay_max"] = 0  # fixed delay (a policy trained with random delay would otherwise keep drawing it)


# name -> (label, values, how to apply a value)
FACTORS = {
    "mass": ("Object mass (kg)", [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5], lambda c, v: _fix(c, "object_mass", v)),
    "friction": ("Object friction coefficient", [0.2, 0.35, 0.5, 1.0, 1.5, 2.0, 2.5],
                 lambda c, v: _fix(c, "object_friction", v)),
    "size": ("Object size (x nominal)", [0.55, 0.67, 0.85, 1.0, 1.15, 1.33, 1.5],
             lambda c, v: _fix(c, "object_size_scale", v)),
    "strength": ("Motor gain & force limit (x nominal)", [0.5, 0.6, 0.7, 0.85, 1.0, 1.15, 1.3], _strength),
    "obs_noise": ("Observation noise (x training level)", [0, 1, 2, 4, 8], _noise),
    "delay": ("Action delay (control steps of 50 ms)", [0, 1, 2, 3], _delay),
}


def train_ranges(env_cfg: dict) -> dict[str, tuple[float, float]]:
    """The range each factor was actually trained on, read from the checkpoint's own config
    (later fine-tuning stages widen some of them, so this differs per policy)."""
    dr = env_cfg["dr"]
    d0 = int(env_cfg.get("action_delay", 0) or 0)
    return dict(mass=tuple(dr["object_mass"]), friction=tuple(dr["object_friction"]),
                size=tuple(dr["object_size_scale"]), strength=tuple(dr["actuator_kp_scale"]),
                obs_noise=(0, 1), delay=(d0, d0 + int(env_cfg.get("action_delay_max", 0) or 0)))


def run(ckpt: str, episodes: int, seed: int, workers: int, out: Path):
    from evaluation.evaluate import bench_env, load_policy, run_episodes, summarize_single
    ac, cfg, _ = load_policy(ckpt)
    # every policy is stressed from the same base: the standard benchmark ranges, no latency, the cube
    base = bench_env(cfg["env"], delay=0)
    base.update(object="cube", resample_goal_on_success=False)
    base["dr"]["enabled"] = True
    ranges = train_ranges(cfg["env"])
    report = dict(ckpt=ckpt, episodes=episodes, factors={})
    for name, (label, values, apply) in FACTORS.items():
        rows = []
        for v in values:
            c = copy.deepcopy(base)
            apply(c, v)
            s = summarize_single(run_episodes(ac, c, episodes, 180.0, seed, workers))
            rows.append(dict(value=v, success=s["success_rate"], ci=s["success_ci"], drop=s["drop_rate"],
                             final_err_deg=s["final_err_deg"][0]))
            print(f"{name:9s} {v:6.2f}  success {s['success_rate']*100:5.1f}% "
                  f"[{s['success_ci'][0]*100:.1f}, {s['success_ci'][1]*100:.1f}]  drop {s['drop_rate']*100:5.1f}%",
                  flush=True)
        report["factors"][name] = dict(label=label, train_range=ranges[name], rows=rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(report, open(out, "w"), indent=2)  # save after every factor
    print(f"wrote {out}")
    return report


def plot(reports: dict[str, dict], path: Path):
    """reports: legend label -> stress report (one curve per policy)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#264653", "#e76f51", "#457b9d", "#e9c46a"]
    first = next(iter(reports.values()))
    names = list(first["factors"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, n in zip(axes.flat, names):
        for (label, rep), col in zip(reports.items(), colors):
            if n not in rep["factors"]:
                continue
            f = rep["factors"][n]
            a, b = f["train_range"]
            if b > a:
                ax.axvspan(a, b, color=col, alpha=0.08)
            else:
                ax.axvline(a, color=col, alpha=0.3, lw=6)
            x = np.array([r["value"] for r in f["rows"]], dtype=float)
            y = np.array([r["success"] for r in f["rows"]]) * 100
            lo = np.array([r["ci"][0] for r in f["rows"]]) * 100
            hi = np.array([r["ci"][1] for r in f["rows"]]) * 100
            ax.fill_between(x, lo, hi, color=col, alpha=0.15)
            ax.plot(x, y, "o-", color=col, ms=4, label=f"{label} (95% CI; shaded: its training range)")
        ax.set_title(f["label"], fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_ylabel("success, full SO(3) (%)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Robustness outside the training distribution (cube, one factor varied at a time)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/gpu_full/checkpoints/latest.pt"))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--compare", nargs="*", default=[], metavar="LABEL=JSON",
                    help="plot these stress reports together, e.g. 'Full=results/stress_gpu_full.json'")
    a = ap.parse_args()
    if a.compare:
        reps = {kv.split("=", 1)[0]: json.load(open(kv.split("=", 1)[1])) for kv in a.compare}
        plot(reps, ROOT / "results" / "stress_compare.png")
        return
    out = ROOT / "results" / f"stress_{Path(a.ckpt).parents[1].name}.json"
    rep = json.load(open(out)) if a.plot_only else run(a.ckpt, a.episodes, a.seed, a.workers, out)
    plot({"policy": rep}, ROOT / "results" / "stress.png")


if __name__ == "__main__":
    main()
