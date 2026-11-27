"""Figures and GIFs for the README.

    python -m evaluation.visualize curves  --runs runs/full [runs/no_dr ...]
    python -m evaluation.visualize gifs    --ckpt runs/full/checkpoints/latest.pt
    python -m evaluation.visualize contacts --evals results/full_eval.json
    python -m evaluation.visualize tsne    --ckpt runs/full/checkpoints/latest.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FINGERS = ["index", "middle", "ring", "little", "thumb"]

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def _smooth(y, k=25):
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        w = y[max(0, i - k + 1): i + 1]
        w = w[np.isfinite(w)]
        out[i] = w.mean() if len(w) else np.nan
    return out


# --------------------------------------------------------------------------------- curves
def plot_curves(runs: list[str], out: Path):
    import csv
    panels = [("episode/return_mean", "Episode return"), ("goal/success_rate", "Goal success rate"),
              ("episode/consecutive_successes", "Consecutive successes / episode"),
              ("curriculum/max_angle_deg", "Curriculum: max target rotation (deg)"),
              ("episode/drop_rate", "Drop rate"), ("step/orient_err_deg", "Mean orientation error (deg)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for run in runs:
        rows = list(csv.DictReader(open(Path(run) / "metrics.csv")))
        x = np.array([float(r["steps"]) for r in rows]) / 1e6
        for ax, (key, title) in zip(axes.flat, panels):
            y = np.array([float(r[key]) if r.get(key) not in (None, "", "nan") else np.nan for r in rows])
            ax.plot(x, y if "curriculum" in key else _smooth(y), label=Path(run).name, lw=1.4)
            ax.set_title(title)
            ax.set_xlabel("env steps (M)")
    axes.flat[0].legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


# --------------------------------------------------------------------------------- gifs
def _annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        d.text((10, 8 + 16 * i), t, fill=(255, 255, 255))
    return np.asarray(im)


def _make_env(cfg_env: dict, seed: int, **kw):
    from envs.hand_env import ShadowHandReorientEnv
    c = copy.deepcopy(cfg_env)
    c.update(kw)
    return ShadowHandReorientEnv(c, seed=seed)


def record_episode(ac, env, max_angle_deg: float, angle_band=None, tries: int = 200, extra_after_success: int = 15,
                   camera: str = "side", want=None):
    """Roll out one deterministic episode; optionally reject seeds until the goal angle is in `angle_band`
    and the outcome matches `want` ('success' / 'failure' / None)."""
    env.set_max_target_angle(np.deg2rad(max_angle_deg))
    for attempt in range(tries):
        obs, _ = env.reset(seed=10_000 + attempt)
        if angle_band and not (angle_band[0] <= np.rad2deg(env.goal_angle) <= angle_band[1]):
            continue
        frames, done, post, info, n_succ = [], False, 0, {}, 0
        goal_deg = np.rad2deg(env.goal_angle)
        while not done:
            with torch.no_grad():
                a, _ = ac.act(torch.as_tensor(obs)[None], deterministic=True)
            obs, r, term, trunc, info = env.step(a[0].numpy())
            n_succ += int(info["success_now"])
            lines = [f"target rotation {goal_deg:5.1f} deg", f"error {np.rad2deg(info['orient_err']):5.1f} deg",
                     f"t = {env.t * 0.05:4.1f} s"]
            if env.cfg.resample_goal_on_success:
                lines.append(f"goals reached: {n_succ}")
            elif n_succ:
                lines.append("SUCCESS")
            frames.append(_annotate(env.render(camera), lines))
            done = term or trunc
            if n_succ and not env.cfg.resample_goal_on_success:
                post += 1
                done = post > extra_after_success
        ep = info.get("episode", {})
        success = n_succ > 0
        if want == "success" and not success:
            continue
        if want == "failure" and success:
            continue
        return frames, dict(goal_deg=goal_deg, success=success, n_success=n_succ, dropped=ep.get("dropped", False),
                            seed=10_000 + attempt)
    return None, None


def save_gif(frames, path: Path, fps: int = 20):
    import imageio.v3 as iio
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, frames[::1], duration=1000 / fps, loop=0)
    print(f"wrote {path} ({len(frames)} frames)")


def make_gifs(ckpt: str, object_name: str | None = None, prefix: str = ""):
    from evaluation.evaluate import load_policy
    ac, cfg, _ = load_policy(ckpt)
    env_cfg = copy.deepcopy(cfg["env"])
    env_cfg["dr"]["enabled"] = False  # nominal physics for clean videos
    if object_name:
        env_cfg["object"] = object_name
    obj = env_cfg["object"]
    single = _make_env(env_cfg, 0, resample_goal_on_success=False)
    meta = {}
    for label, band in [("easy", (20, 50)), ("medium", (80, 110)), ("hard", (150, 180))]:
        frames, m = record_episode(ac, single, 180.0, band, want="success")
        if frames is None:
            frames, m = record_episode(ac, single, 180.0, band)
        if frames:
            save_gif(frames, RES / "gifs" / f"{prefix}{obj}_{label}.gif")
            meta[label] = m
    frames, m = record_episode(ac, single, 180.0, None, want="failure")
    if frames:
        save_gif(frames, RES / "gifs" / f"{prefix}{obj}_failure.gif")
        meta["failure"] = m
    multi = _make_env(env_cfg, 0, resample_goal_on_success=True, max_steps=400)
    best = None
    for k in range(6):
        frames, m = record_episode(ac, multi, 180.0, None, tries=1 + k) if k == 0 else record_episode(
            ac, multi, 180.0, None, tries=1)
        multi.reset(seed=999 + k)
        if frames and (best is None or m["n_success"] > best[1]["n_success"]):
            best = (frames, m)
    if best:
        save_gif(best[0], RES / "gifs" / f"{prefix}{obj}_multi_goal.gif")
        meta["multi_goal"] = best[1]
    json.dump(meta, open(RES / "gifs" / f"{prefix}{obj}_gifs.json", "w"), indent=2, default=float)


# --------------------------------------------------------------------------------- contacts
def plot_contacts(eval_jsons: list[str], out: Path):
    rows, labels = [], []
    for p in eval_jsons:
        rep = json.load(open(p))
        for obj, r in rep["results"].items():
            rows.append(r["full_so3"]["tip_contact_rate"])
            labels.append(f"{obj}")
    M = np.array(rows)
    fig, ax = plt.subplots(figsize=(6, 0.5 + 0.45 * len(rows)))
    im = ax.imshow(M, cmap="magma", vmin=0, vmax=max(0.01, M.max()), aspect="auto")
    ax.set_xticks(range(5), FINGERS)
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]*100:.0f}%", ha="center", va="center",
                    color="white" if M[i, j] < 0.6 * M.max() else "black", fontsize=8)
    ax.set_title("Fraction of timesteps each fingertip touches the object")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


# --------------------------------------------------------------------------------- t-SNE
def plot_tsne(ckpt: str, out: Path, episodes: int = 60):
    """Actor's last hidden layer, coloured by which die face the *target* puts on top."""
    from sklearn.manifold import TSNE

    from evaluation.evaluate import load_policy
    from models.utils import quat_to_mat
    ac, cfg, _ = load_policy(ckpt)
    env_cfg = copy.deepcopy(cfg["env"])
    env = _make_env(env_cfg, 7, resample_goal_on_success=True)
    env.set_max_target_angle(np.pi)
    feats, faces = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=500 + ep)
        done = False
        while not done:
            o = torch.as_tensor(obs)[None]
            with torch.no_grad():
                feats.append(ac.actor_features(o)[0].numpy())
                a, _ = ac.act(o, deterministic=True)
            R = quat_to_mat(env.target_quat)
            faces.append(int(np.argmax(np.abs(R[2, :])) * 2 + (R[2, np.argmax(np.abs(R[2, :]))] < 0)))
            obs, r, te, tr, _ = env.step(a[0].numpy())
            done = te or tr
    X = np.array(feats)[::3]
    y = np.array(faces)[::3]
    Z = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(X)
    names = ["+x up", "-x up", "+y up", "-y up", "+z up", "-z up"]
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(6):
        s = y == k
        ax.scatter(Z[s, 0], Z[s, 1], s=3, alpha=0.6, label=names[k])
    ax.legend(markerscale=4, frameon=False, title="target: which face up")
    ax.set_title("t-SNE of actor hidden state")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["curves", "gifs", "contacts", "tsne"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--ckpt")
    ap.add_argument("--object", default=None)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--evals", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.what == "curves":
        plot_curves(a.runs, Path(a.out or RES / "training_curves.png"))
    elif a.what == "gifs":
        make_gifs(a.ckpt, a.object, a.prefix)
    elif a.what == "contacts":
        plot_contacts(a.evals, Path(a.out or RES / "contact_heatmap.png"))
    elif a.what == "tsne":
        plot_tsne(a.ckpt, Path(a.out or RES / "tsne.png"))


if __name__ == "__main__":
    main()
