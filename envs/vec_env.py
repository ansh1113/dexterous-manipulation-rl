"""Minimal multiprocess vectorized env.

Each worker process owns several environments and steps them in a loop, so the cost of
inter-process communication is paid once per worker rather than once per env.
Environments auto-reset; for envs that finished this step the *final* observation and
privileged state are returned separately so PPO can bootstrap truncated episodes.
"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np


def _worker(remote, parent_remote, env_cfg: dict, seeds: list[int]):
    parent_remote.close()
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    from envs.hand_env import ShadowHandReorientEnv

    envs = [ShadowHandReorientEnv(env_cfg, seed=s) for s in seeds]
    try:
        while True:
            cmd, payload = remote.recv()
            if cmd == "step":
                obs, priv, rew, term, trunc = [], [], [], [], []
                fobs, fpriv, eps, err = [], [], [], []
                for env, a in zip(envs, payload):
                    o, r, te, tr, info = env.step(a)
                    p = info["priv"]
                    err.append(info["orient_err"])
                    if te or tr:
                        fobs.append(o)
                        fpriv.append(p)
                        eps.append(info["episode"])
                        o, rinfo = env.reset()
                        p = rinfo["priv"]
                    else:
                        fobs.append(None)
                        fpriv.append(None)
                        eps.append(None)
                    obs.append(o); priv.append(p); rew.append(r); term.append(te); trunc.append(tr)
                remote.send((np.stack(obs), np.stack(priv), np.array(rew, np.float32), np.array(term),
                             np.array(trunc), fobs, fpriv, eps, np.array(err, np.float32)))
            elif cmd == "reset":
                out = [env.reset() for env in envs]
                remote.send((np.stack([o for o, _ in out]), np.stack([i["priv"] for _, i in out])))
            elif cmd == "set_max_angle":
                for env in envs:
                    env.set_max_target_angle(payload)
                remote.send(None)
            elif cmd == "spaces":
                e = envs[0]
                remote.send((e.observation_space.shape[0], e.priv_dim, e.action_space.shape[0]))
            elif cmd == "close":
                remote.close()
                break
    except KeyboardInterrupt:
        pass
    except Exception:
        import sys
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise


class SubprocVecEnv:
    def __init__(self, env_cfg: dict, num_envs: int, num_workers: int, seed: int = 0):
        num_workers = min(num_workers, num_envs)
        self.num_envs = num_envs
        splits = np.array_split(np.arange(num_envs), num_workers)
        self.splits = [s for s in splits if len(s)]
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for idx in self.splits:
            r, wr = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(wr, r, env_cfg, [seed * 10007 + int(i) for i in idx]),
                            daemon=True)
            p.start()
            wr.close()
            self.remotes.append(r)
            self.procs.append(p)
        self.remotes[0].send(("spaces", None))
        self.obs_dim, self.priv_dim, self.act_dim = self.remotes[0].recv()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        res = [r.recv() for r in self.remotes]
        return np.concatenate([x[0] for x in res]), np.concatenate([x[1] for x in res])

    def step(self, actions: np.ndarray):
        for r, idx in zip(self.remotes, self.splits):
            r.send(("step", actions[idx]))
        res = [r.recv() for r in self.remotes]
        obs = np.concatenate([x[0] for x in res])
        priv = np.concatenate([x[1] for x in res])
        rew = np.concatenate([x[2] for x in res])
        term = np.concatenate([x[3] for x in res])
        trunc = np.concatenate([x[4] for x in res])
        fobs = sum([x[5] for x in res], [])
        fpriv = sum([x[6] for x in res], [])
        eps = sum([x[7] for x in res], [])
        err = np.concatenate([x[8] for x in res])
        return obs, priv, rew, term, trunc, fobs, fpriv, eps, err

    def set_max_angle(self, rad: float):
        for r in self.remotes:
            r.send(("set_max_angle", rad))
        for r in self.remotes:
            r.recv()

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
