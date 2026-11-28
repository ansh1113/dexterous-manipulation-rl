"""PPO training on the GPU-batched env (MuJoCo Warp). Same PPO / actor-critic code as the CPU trainer;
rollouts, buffer and updates all stay on the GPU.

    python -m training.train_gpu --name gpu_full
    python -m training.train_gpu --name gpu_no_dr --set env.dr.enabled=false
    python -m training.train_gpu --resume runs/gpu_full/checkpoints/latest.pt
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


class TorchRewardScaler:
    """Divide rewards by the running std of the discounted return (GPU version of train.RewardScaler)."""

    def __init__(self, n: int, gamma: float, device):
        self.ret = torch.zeros(n, device=device, dtype=torch.float64)
        self.gamma = gamma
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, r: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        self.ret = self.ret * self.gamma + r.double()
        bm, bv, bc = self.ret.mean().item(), self.ret.var(unbiased=False).item(), len(r)
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot
        self.ret[done] = 0.0
        return r / float(np.sqrt(self.var + 1e-8))

    @property
    def std(self):
        return float(np.sqrt(self.var + 1e-8))

    def state_dict(self):
        return dict(mean=self.mean, var=self.var, count=self.count)

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def expand_privileged(ck: dict, ac, new_dims: tuple):
    """Resume a checkpoint into a critic that sees MORE privileged inputs (e.g. procedural shape
    parameters appended to the privileged state). The new inputs get zero weights (and zero Adam
    moments), so the resumed critic computes exactly the same values as before and learns to use
    the new inputs from there. Only the privileged dimension may grow; the actor is untouched."""
    obs_dim, old_priv, act_dim = ck["dims"]
    n_obs, n_priv, n_act = new_dims
    assert (obs_dim, act_dim) == (n_obs, n_act) and n_priv > old_priv, (ck["dims"], new_dims)
    extra = n_priv - old_priv
    sd = ck["model"]
    sd["priv_norm.mean"] = torch.cat([sd["priv_norm.mean"], sd["priv_norm.mean"].new_zeros(extra)])
    sd["priv_norm.var"] = torch.cat([sd["priv_norm.var"], sd["priv_norm.var"].new_ones(extra)])
    w = sd["critic.0.weight"]
    sd["critic.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], extra)], 1)
    # Adam state is keyed by parameter index (order of ac.parameters())
    idx = [n for n, _ in ac.named_parameters()].index("critic.0.weight")
    st = ck["optim"]["state"].get(idx)
    if st is not None:
        for k in ("exp_avg", "exp_avg_sq"):
            st[k] = torch.cat([st[k], st[k].new_zeros(st[k].shape[0], extra)], 1)
    print(f"expanded privileged input {old_priv} -> {n_priv} (new critic weights start at zero)", flush=True)


def train(cfg: dict, run_dir: Path, resume: str | None = None):
    from envs.curriculum import Curriculum
    from envs.warp_env import WarpReorientEnv
    from models.actor_critic import ActorCritic
    from training.history import ObsHistory
    from training.buffer import RolloutBuffer
    from training.ppo import PPO, PPOConfig

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = torch.device(cfg.get("device", "cuda:0"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"), sort_keys=False)

    N, T = cfg["num_envs"], cfg["horizon"]
    w = cfg.get("warp", {})
    env = WarpReorientEnv(cfg["env"], N, device=str(dev), seed=cfg["seed"], nconmax=w.get("nconmax", 32),
                          njmax=w.get("njmax", 512), settle_ctrl_steps=w.get("settle_ctrl_steps", 3))
    k_hist = int(cfg["env"].get("obs_history", 1))
    hist = ObsHistory(k_hist)
    obs_dim, priv_dim, act_dim = env.obs_dim * k_hist, env.priv_dim, env.act_dim
    mc = cfg["model"]
    ac = ActorCritic(obs_dim, priv_dim, act_dim, mc["actor_hidden"], mc["critic_hidden"],
                     asymmetric=mc["asymmetric"], init_log_std=mc["init_log_std"]).to(dev)
    ppo = PPO(ac, PPOConfig.from_dict(cfg["ppo"]))
    cur = Curriculum(**cfg["curriculum"])
    scaler = TorchRewardScaler(N, cfg["ppo"]["gamma"], dev)
    buf = RolloutBuffer(T, N, obs_dim, priv_dim, act_dim, device=dev)
    gamma = cfg["ppo"]["gamma"]

    steps, update = 0, 0
    if resume:
        ck = torch.load(resume, weights_only=False, map_location=dev)
        if tuple(ck["dims"]) != (obs_dim, priv_dim, act_dim):
            expand_privileged(ck, ac, (obs_dim, priv_dim, act_dim))
        ac.load_state_dict(ck["model"])
        ppo.opt.load_state_dict(ck["optim"])
        cur.load_state_dict(ck["curriculum"])
        scaler.load_state_dict(ck["reward_scaler"])
        steps, update = ck["steps"], ck["update"]
        print(f"resumed from {resume} at {steps:,} steps", flush=True)
    env.set_max_target_angle(cur.max_angle_rad)

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run_dir / "tb"))
    csv_path = run_dir / "metrics.csv"
    csv_file = csv_writer = None
    obs, priv = env.reset_all()
    obs = hist.reset(obs)
    env.reset_stats()
    total = int(cfg["total_steps"])
    t_start = time.time()
    best = -np.inf

    def save(tag):
        torch.save(dict(model=ac.state_dict(), optim=ppo.opt.state_dict(), curriculum=cur.state_dict(),
                        reward_scaler=scaler.state_dict(), steps=steps, update=update, config=cfg,
                        dims=(obs_dim, priv_dim, act_dim)), run_dir / "checkpoints" / f"{tag}.pt")

    try:
        while steps < total:
            t0 = time.time()
            ppo.set_progress(steps / total)
            # ------------------------------------------------------------ rollout (all on GPU)
            for t in range(T):
                ac.update_norms(obs, priv)
                with torch.no_grad():
                    action, logp = ac.act(obs)
                    value = ac.value(obs, priv)
                nobs, npriv, rew, term, trunc, obs_f, priv_f, _ = env.step(action)
                done = term | trunc
                r = scaler(rew, done) if cfg.get("normalize_reward", True) else rew.clone()
                tr = trunc & ~term
                if tr.any():  # bootstrap through time-limit truncation
                    with torch.no_grad():
                        r = r + gamma * tr.float() * ac.value(hist.peek(obs_f), priv_f)
                buf.add(obs, priv, action, logp, r.float(), done.float(), value)
                obs, priv = hist.push(nobs, done), npriv
                steps += N
            torch.cuda.synchronize(dev) if dev.type == "cuda" else None
            t_roll = time.time() - t0

            stats = env.pop_stats()
            if cur.update_counts(stats["goals_succeeded"], stats["goals_failed"]):
                env.set_max_target_angle(cur.max_angle_rad)
                print(f"  >> curriculum stage {cur.stage}: max target rotation {cur.max_angle_deg:.0f} deg", flush=True)

            # ------------------------------------------------------------ learn
            with torch.no_grad():
                last_v = ac.value(obs, priv)
            buf.compute_gae(last_v, gamma, cfg["ppo"]["lam"])
            t1 = time.time()
            pst = ppo.update(buf)
            t_learn = time.time() - t1
            update += 1

            # ------------------------------------------------------------ log
            row = {"steps": steps, "update": update, "time_min": (time.time() - t_start) / 60,
                   "sps": N * T / (time.time() - t0), "t_rollout": t_roll, "t_learn": t_learn,
                   "curriculum/max_angle_deg": cur.max_angle_deg, "curriculum/stage": cur.stage,
                   "curriculum/window_success": cur.success_rate, "reward_std": scaler.std}
            row.update({f"train/{k}": v for k, v in pst.items()})
            row.update(stats)
            for k, v in row.items():
                if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
                    tb.add_scalar(k, float(v), steps)
            if csv_writer is None:
                keys = list(row.keys())
                for k in ["episode/return_mean", "episode/length", "episode/success_rate",
                          "episode/consecutive_successes", "episode/drop_rate", "episode/final_orient_err_deg",
                          "episode/min_orient_err_deg"] + [f"contact/{f}" for f in ["ff", "mf", "rf", "lf", "th"]]:
                    if k not in keys:
                        keys.append(k)
                new = resume is None or not csv_path.exists()
                csv_file = open(csv_path, "w" if new else "a", newline="")
                csv_writer = csv.DictWriter(csv_file, fieldnames=keys, extrasaction="ignore")
                if new:
                    csv_writer.writeheader()
            csv_writer.writerow(row)
            csv_file.flush()
            if update % cfg.get("print_every", 10) == 0 or update == 1:
                g = lambda k: row.get(k, float("nan"))  # noqa: E731
                print(f"[{steps/1e6:7.1f}M | {row['time_min']:5.1f} min | {row['sps']/1e3:5.0f}k sps] "
                      f"ret {g('episode/return_mean'):7.1f}  goal-succ {g('goal/success_rate'):.3f}  "
                      f"consec {g('episode/consecutive_successes'):5.2f}  drop {g('episode/drop_rate'):.2f}  "
                      f"err {g('step/orient_err_deg'):5.1f}deg  curr {cur.max_angle_deg:.0f}deg  "
                      f"std {pst['action_std']:.2f}  lr {pst['lr']:.1e}  kl {pst['approx_kl']:.4f}  "
                      f"rows {g('physics/constraint_rows_used_frac'):.2f}", flush=True)
            if cur.done:
                score = row.get("episode/consecutive_successes", -np.inf)
                if np.isfinite(score) and score > best:
                    best = score
                    save("best")
            if update % cfg.get("save_every", 100) == 0:
                save("latest")
    finally:
        save("latest")
        tb.close()
        if csv_file:
            csv_file.close()
    print(f"done: {steps:,} steps in {(time.time() - t_start)/60:.1f} min", flush=True)


def main():
    from training.train import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "gpu.yaml"))
    ap.add_argument("--name", default="gpu_full")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    if a.resume:
        cfg = copy.deepcopy(torch.load(a.resume, weights_only=False, map_location="cpu")["config"])
        for ov in a.set:
            key, val = ov.split("=", 1)
            node = cfg
            for p in key.split(".")[:-1]:
                node = node[p]
            node[key.split(".")[-1]] = yaml.safe_load(val)
    else:
        cfg = load_config(a.config, a.set)
    print(json.dumps({k: cfg[k] for k in ["num_envs", "horizon", "total_steps", "device"]}), flush=True)
    train(cfg, ROOT / "runs" / a.name, a.resume)


if __name__ == "__main__":
    main()
