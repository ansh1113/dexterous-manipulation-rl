"""Train the in-hand reorientation policy with PPO.

    python -m training.train --name full
    python -m training.train --name no_curriculum --set curriculum.enabled=false
    python -m training.train --resume runs/full/checkpoints/latest.pt
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------- config
def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(open(path))
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


class RewardScaler:
    """Divide rewards by the running std of the discounted return (as in OpenAI baselines)."""

    def __init__(self, num_envs: int, gamma: float):
        self.ret = np.zeros(num_envs)
        self.gamma = gamma
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, r: np.ndarray, done: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + r
        bm, bv, bc = self.ret.mean(), self.ret.var(), len(r)
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot
        self.ret[done] = 0.0
        return r / np.sqrt(self.var + 1e-8)

    @property
    def std(self):
        return float(np.sqrt(self.var + 1e-8))

    def state_dict(self):
        return dict(mean=self.mean, var=self.var, count=self.count)

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


# ---------------------------------------------------------------------------------------- stats
def summarize_episodes(eps: list[dict]) -> dict:
    if not eps:
        return {}
    rets = np.array([e["ret"] for e in eps])
    goals = [g for e in eps for g in e["goal_outcomes"]]
    tts = [t for e in eps for t in e["time_to_success"]]
    contact = np.mean([e["tip_contact_rate"] for e in eps], axis=0)
    out = {
        "episode/return_mean": rets.mean(), "episode/return_min": rets.min(), "episode/return_max": rets.max(),
        "episode/length": np.mean([e["len"] for e in eps]),
        "episode/success_rate": np.mean([e["n_success"] > 0 for e in eps]),
        "episode/consecutive_successes": np.mean([e["n_success"] for e in eps]),
        "episode/drop_rate": np.mean([e["dropped"] for e in eps]),
        "episode/final_orient_err_deg": np.rad2deg(np.mean([e["final_err"] for e in eps])),
        "episode/min_orient_err_deg": np.rad2deg(np.mean([e["min_err"] for e in eps])),
        "goal/success_rate": np.mean([g[0] for g in goals]) if goals else 0.0,
        "goal/time_to_success_steps": np.mean(tts) if tts else np.nan,
        "episode/count": len(eps),
    }
    for name, v in zip(["ff", "mf", "rf", "lf", "th"], contact):
        out[f"contact/{name}"] = v
    return out


# ---------------------------------------------------------------------------------------- main
def train(cfg: dict, run_dir: Path, resume: str | None = None):
    from envs.curriculum import Curriculum
    from envs.vec_env import SubprocVecEnv
    from models.actor_critic import ActorCritic
    from training.buffer import RolloutBuffer
    from training.ppo import PPO, PPOConfig

    torch.set_num_threads(cfg.get("torch_threads", 2))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"), sort_keys=False)

    N, T = cfg["num_envs"], cfg["horizon"]
    venv = SubprocVecEnv(cfg["env"], N, cfg["num_workers"], seed=cfg["seed"])
    obs_dim, priv_dim, act_dim = venv.obs_dim, venv.priv_dim, venv.act_dim
    mcfg = cfg["model"]
    ac = ActorCritic(obs_dim, priv_dim, act_dim, mcfg["actor_hidden"], mcfg["critic_hidden"],
                     asymmetric=mcfg["asymmetric"], init_log_std=mcfg["init_log_std"])
    ppo = PPO(ac, PPOConfig.from_dict(cfg["ppo"]))
    cur = Curriculum(**cfg["curriculum"])
    scaler = RewardScaler(N, cfg["ppo"]["gamma"])
    buf = RolloutBuffer(T, N, obs_dim, priv_dim, act_dim)
    gamma = cfg["ppo"]["gamma"]

    steps, update = 0, 0
    if resume:
        ck = torch.load(resume, weights_only=False)
        ac.load_state_dict(ck["model"])
        ppo.opt.load_state_dict(ck["optim"])
        cur.load_state_dict(ck["curriculum"])
        scaler.load_state_dict(ck["reward_scaler"])
        steps, update = ck["steps"], ck["update"]
        print(f"resumed from {resume} at {steps:,} steps")
    venv.set_max_angle(cur.max_angle_rad)

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run_dir / "tb"))
    csv_path = run_dir / "metrics.csv"
    csv_file, csv_writer = None, None

    assert int(cfg["env"].get("obs_history", 1)) == 1, "observation history is implemented in the GPU trainer only"
    obs, priv = venv.reset()
    obs_t, priv_t = torch.as_tensor(obs), torch.as_tensor(priv)
    total = int(cfg["total_steps"])
    pending_eps: list[dict] = []
    t_start = time.time()
    best_score = -np.inf

    def save(tag: str):
        torch.save(dict(model=ac.state_dict(), optim=ppo.opt.state_dict(), curriculum=cur.state_dict(),
                        reward_scaler=scaler.state_dict(), steps=steps, update=update, config=cfg,
                        dims=(obs_dim, priv_dim, act_dim)),
                   run_dir / "checkpoints" / f"{tag}.pt")

    try:
        while steps < total:
            t0 = time.time()
            ppo.set_progress(steps / total)
            ep_this_update: list[dict] = []
            err_acc = 0.0
            # ------------------------------------------------------------ rollout
            for t in range(T):
                ac.update_norms(obs_t, priv_t)
                with torch.no_grad():
                    action, logp = ac.act(obs_t)
                    value = ac.value(obs_t, priv_t)
                nobs, npriv, rew, term, trunc, fobs, fpriv, eps, err = venv.step(action.numpy())
                err_acc += err.mean()
                done = term | trunc
                r = scaler(rew, done) if cfg.get("normalize_reward", True) else rew.copy()
                # bootstrap through time-limit truncation: r += gamma * V(s_final)
                tr_idx = np.where(trunc & ~term)[0]
                if len(tr_idx):
                    with torch.no_grad():
                        fo = torch.as_tensor(np.stack([fobs[i] for i in tr_idx]))
                        fp = torch.as_tensor(np.stack([fpriv[i] for i in tr_idx]))
                        r[tr_idx] += gamma * ac.value(fo, fp).numpy()
                buf.add(obs_t, priv_t, action, logp, torch.as_tensor(r, dtype=torch.float32),
                        torch.as_tensor(done, dtype=torch.float32), value)
                for e in eps:
                    if e is not None:
                        ep_this_update.append(e)
                obs_t, priv_t = torch.as_tensor(nobs), torch.as_tensor(npriv)
                steps += N
            t_roll = time.time() - t0

            # ------------------------------------------------------------ curriculum
            outcomes = [g[0] for e in ep_this_update for g in e["goal_outcomes"]]
            if cur.update(outcomes):
                venv.set_max_angle(cur.max_angle_rad)
                print(f"  >> curriculum stage {cur.stage}: max target rotation {cur.max_angle_deg:.0f} deg")

            # ------------------------------------------------------------ learn
            with torch.no_grad():
                last_v = ac.value(obs_t, priv_t)
            buf.compute_gae(last_v, gamma, cfg["ppo"]["lam"])
            t1 = time.time()
            stats = ppo.update(buf)
            t_learn = time.time() - t1
            update += 1

            # ------------------------------------------------------------ log
            pending_eps += ep_this_update
            if update % cfg["log_every"] == 0:
                row = {"steps": steps, "update": update, "time_min": (time.time() - t_start) / 60,
                       "sps": N * T / (time.time() - t0), "t_rollout": t_roll, "t_learn": t_learn,
                       "curriculum/max_angle_deg": cur.max_angle_deg, "curriculum/stage": cur.stage,
                       "curriculum/window_success": cur.success_rate, "step/orient_err_deg": np.rad2deg(err_acc / T),
                       "reward_std": scaler.std}
                row.update({f"train/{k}": v for k, v in stats.items()})
                row.update(summarize_episodes(pending_eps))
                pending_eps = []
                for k, v in row.items():
                    if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
                        tb.add_scalar(k, float(v), steps)
                if csv_writer is None:
                    fields = list(row.keys()) + [f"contact/{f}" for f in ["ff", "mf", "rf", "lf", "th"]] + [
                        "episode/return_mean", "episode/return_min", "episode/return_max", "episode/length",
                        "episode/success_rate", "episode/consecutive_successes", "episode/drop_rate",
                        "episode/final_orient_err_deg", "episode/min_orient_err_deg", "goal/success_rate",
                        "goal/time_to_success_steps", "episode/count"]
                    fields = list(dict.fromkeys(fields))
                    new = not csv_path.exists() or resume is None
                    csv_file = open(csv_path, "w" if new else "a", newline="")
                    csv_writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
                    if new:
                        csv_writer.writeheader()
                csv_writer.writerow(row)
                csv_file.flush()
                if update % 10 == 0 or update == 1:
                    print(f"[{steps/1e6:6.2f}M | {row['time_min']:5.1f} min | {row['sps']:5.0f} sps] "
                          f"ret {row.get('episode/return_mean', float('nan')):7.1f}  "
                          f"goal-succ {row.get('goal/success_rate', float('nan')):.2f}  "
                          f"consec {row.get('episode/consecutive_successes', float('nan')):.2f}  "
                          f"drop {row.get('episode/drop_rate', float('nan')):.2f}  "
                          f"err {row['step/orient_err_deg']:5.1f}deg  "
                          f"curr {cur.max_angle_deg:.0f}deg  std {stats['action_std']:.2f}  kl {stats['approx_kl']:.3f}",
                          flush=True)
                score = row.get("episode/consecutive_successes", -np.inf) + cur.stage
                if cur.done and score > best_score:
                    best_score = score
                    save("best")
            if update % cfg["save_every"] == 0:
                save("latest")
    finally:
        save("latest")
        venv.close()
        tb.close()
        if csv_file:
            csv_file.close()
    print(f"done: {steps:,} steps in {(time.time() - t_start)/60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--name", default="full")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. env.dr.enabled=false")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    if args.resume:
        cfg = torch.load(args.resume, weights_only=False)["config"]
        cfg = copy.deepcopy(cfg)
        for ov in args.set:
            key, val = ov.split("=", 1)
            node = cfg
            for p in key.split(".")[:-1]:
                node = node[p]
            node[key.split(".")[-1]] = yaml.safe_load(val)
    else:
        cfg = load_config(args.config, args.set)
    run_dir = ROOT / "runs" / args.name
    print(json.dumps({k: cfg[k] for k in ["num_envs", "num_workers", "horizon", "total_steps"]}))
    train(cfg, run_dir, args.resume)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
