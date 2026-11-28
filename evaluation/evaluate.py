"""Evaluate a trained policy.

Two protocols:
  single-goal : one target per episode, episode ends on success (or drop / 200 steps).
                -> success rate, time to success, final error, drop rate
  multi-goal  : a new target after every success (Dactyl-style).
                -> consecutive successes per episode

    python -m evaluation.evaluate --ckpt runs/full/checkpoints/latest.pt
    python -m evaluation.evaluate --ckpt ... --objects cube cylinder sphere l_block --episodes 200

Benchmark mode (--bench): every policy is tested under the SAME conditions, whatever it was trained
on: the randomization ranges of configs/gpu.yaml (v1's training ranges) and a fixed actuation delay
(--delay, in 50 ms control steps). Without --bench each policy is tested on its own training ranges.
    python -m evaluation.evaluate --ckpt ... --bench --delay 1 --objects cube capsule --episodes 200
"""
from __future__ import annotations

import argparse
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mean_ci(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    m = x.mean()
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return (float(m), float(m - h), float(m + h))


def load_policy(ckpt_path: str):
    from models.actor_critic import ActorCritic
    ck = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    cfg = ck["config"]
    obs_dim, priv_dim, act_dim = ck["dims"]
    m = cfg["model"]
    ac = ActorCritic(obs_dim, priv_dim, act_dim, m["actor_hidden"], m["critic_hidden"],
                     asymmetric=m["asymmetric"], init_log_std=m["init_log_std"])
    ac.load_state_dict(ck["model"])
    ac.eval()
    return ac, cfg, ck


def run_episodes(ac, env_cfg: dict, episodes: int, max_angle_deg: float, seed: int, num_workers: int = 10,
                 deterministic: bool = True) -> list[dict]:
    """Run exactly `episodes` episodes in parallel (one per env) and return their summaries."""
    from envs.vec_env import SubprocVecEnv
    from training.history import ObsHistory
    hist = ObsHistory(env_cfg.get("obs_history", 1))
    venv = SubprocVecEnv(env_cfg, episodes, num_workers, seed=seed)
    venv.set_max_angle(np.deg2rad(max_angle_deg))
    obs, priv = venv.reset()
    obs = hist.reset(obs)
    results: list[dict | None] = [None] * episodes
    try:
        while any(r is None for r in results):
            with torch.no_grad():
                a, _ = ac.act(torch.as_tensor(obs), deterministic=deterministic)
            obs, priv, rew, term, trunc, fobs, fpriv, eps, err = venv.step(a.numpy())
            obs = hist.push(obs, np.asarray(term) | np.asarray(trunc))
            for i, e in enumerate(eps):
                if e is not None and results[i] is None:
                    results[i] = e
    finally:
        venv.close()
    return results  # type: ignore[return-value]


def summarize_single(eps: list[dict]) -> dict:
    n = len(eps)
    succ = [e["n_success"] > 0 for e in eps]
    k = int(sum(succ))
    tts = [e["time_to_success"][0] for e in eps if e["time_to_success"]]
    drops = int(sum(e["dropped"] for e in eps))
    out = dict(
        episodes=n,
        success_rate=k / n, success_ci=wilson(k, n),
        drop_rate=drops / n, drop_ci=wilson(drops, n),
        final_err_deg=mean_ci(np.rad2deg([e["final_err"] for e in eps])),
        min_err_deg=mean_ci(np.rad2deg([e["min_err"] for e in eps])),
        time_to_success_s=mean_ci(np.array(tts) * 0.05),
        goal_angle_deg=mean_ci(np.rad2deg([e["goal_outcomes"][0][1] for e in eps if e["goal_outcomes"]])),
        tip_contact_rate=np.mean([e["tip_contact_rate"] for e in eps], 0).tolist(),
        action_delta_sq=mean_ci([e["action_delta_sq"] for e in eps]),
    )
    return out


def summarize_multi(eps: list[dict]) -> dict:
    cs = [e["n_success"] for e in eps]
    drops = int(sum(e["dropped"] for e in eps))
    return dict(episodes=len(eps), consecutive_successes=mean_ci(cs), median_consecutive=float(np.median(cs)),
                max_consecutive=int(max(cs)), drop_rate=drops / len(eps), drop_ci=wilson(drops, len(eps)),
                action_delta_sq=mean_ci([e["action_delta_sq"] for e in eps]))


BENCH_CONFIG = ROOT / "configs" / "gpu.yaml"


def bench_env(env_cfg: dict, delay: int) -> dict:
    """Standard test conditions: v1's randomization ranges and a fixed delay, for any policy."""
    import yaml
    std = yaml.safe_load(open(BENCH_CONFIG))["env"]["dr"]
    c = copy.deepcopy(env_cfg)
    c["dr"] = dict(std, object_mass_log=False, procedural_shapes=False)
    c.update(action_delay=int(delay), action_delay_max=0)
    return c


def evaluate(ckpt: str, objects: list[str], episodes: int, seed: int, dr: bool, out: Path | None,
             num_workers: int = 10, multi_goal: bool = True, bench: bool = False, delay: int = 0) -> dict:
    ac, cfg, ck = load_policy(ckpt)
    base = copy.deepcopy(cfg["env"])
    if bench:
        base = bench_env(base, delay)
    base["dr"]["enabled"] = dr
    report = dict(ckpt=str(ckpt), train_steps=ck["steps"], curriculum=ck["curriculum"], dr=dr,
                  bench=bench, delay=delay if bench else None, results={})
    for obj in objects:
        env_cfg = copy.deepcopy(base)
        env_cfg["object"] = obj
        single = dict(env_cfg, resample_goal_on_success=False)
        r = {}
        for label, max_deg in [("full_so3", 180.0), ("easy_lt90", 90.0)]:
            eps = run_episodes(ac, single, episodes, max_deg, seed, num_workers)
            r[label] = summarize_single(eps)
            s = r[label]
            print(f"{obj:9s} {label:10s} success {s['success_rate']*100:5.1f}% "
                  f"[{s['success_ci'][0]*100:.1f}, {s['success_ci'][1]*100:.1f}]  drop {s['drop_rate']*100:5.1f}%  "
                  f"final err {s['final_err_deg'][0]:5.1f} deg  t_succ {s['time_to_success_s'][0]:.2f}s", flush=True)
        if multi_goal:
            eps = run_episodes(ac, dict(env_cfg, resample_goal_on_success=True, max_steps=400),
                               episodes, 180.0, seed + 1, num_workers)
            r["multi_goal_full_so3"] = summarize_multi(eps)
            mg = r["multi_goal_full_so3"]
            print(f"{obj:9s} multi-goal consecutive successes {mg['consecutive_successes'][0]:.2f} "
                  f"(median {mg['median_consecutive']:.0f}, max {mg['max_consecutive']}) in 20 s", flush=True)
        report["results"][obj] = r
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(report, open(out, "w"), indent=2)
        print(f"wrote {out}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--objects", nargs="+", default=["cube"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--no-dr", action="store_true", help="evaluate with nominal physics")
    ap.add_argument("--no-multi", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--bench", action="store_true", help="standard test conditions for every policy")
    ap.add_argument("--delay", type=int, default=0, help="fixed actuation delay in control steps (--bench)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    name = Path(args.ckpt).parents[1].name
    default = f"bench/{name}_d{args.delay}.json" if args.bench else f"{name}_eval.json"
    out = Path(args.out) if args.out else ROOT / "results" / default
    evaluate(args.ckpt, args.objects, args.episodes, args.seed, not args.no_dr, out, args.workers, not args.no_multi,
             args.bench, args.delay)


if __name__ == "__main__":
    main()
