"""Quaternion / rotation utilities.

Convention everywhere in this repo: quaternions are (w, x, y, z), matching MuJoCo.
All functions are numpy and operate on a single quaternion of shape (4,) unless noted.
"""
from __future__ import annotations

import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a * b (apply b first, then a)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angle (radians, in [0, pi]) between two rotations.

    |dot| handles the double cover (q and -q are the same rotation).
    The factor of 2 converts the half-angle in quaternion space to the rotation angle.
    """
    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)
    return float(2.0 * np.arccos(dot))


def quat_diff(q_current: np.ndarray, q_target: np.ndarray) -> np.ndarray:
    """Rotation that takes current -> target, i.e. q_target * q_current^-1.

    Sign-canonicalized to w >= 0 so the observation is continuous across the double cover.
    """
    d = quat_mul(q_target, quat_conj(q_current))
    return d if d[0] >= 0 else -d


def axis_angle_to_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    h = 0.5 * angle
    return np.concatenate([[np.cos(h)], np.sin(h) * axis])


def random_quat(rng: np.random.Generator) -> np.ndarray:
    """Uniformly random rotation (Shoemake's method)."""
    u = rng.uniform(0.0, 1.0, 3)
    q = np.array([
        np.sqrt(u[0]) * np.cos(2 * np.pi * u[2]),
        np.sqrt(1 - u[0]) * np.sin(2 * np.pi * u[1]),
        np.sqrt(1 - u[0]) * np.cos(2 * np.pi * u[1]),
        np.sqrt(u[0]) * np.sin(2 * np.pi * u[2]),
    ])
    return quat_normalize(q)


def random_axis(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def sample_rotation_within(rng: np.random.Generator, max_angle: float) -> np.ndarray:
    """Random rotation whose angle is <= max_angle (radians).

    For max_angle >= pi this returns a uniformly random rotation on SO(3).
    Below that, the axis is uniform and the angle is sampled with the same
    density as uniform SO(3) restricted to [0, max_angle] (density ~ 1 - cos(theta)),
    so the curriculum's final stage is continuous with the earlier ones.
    """
    if max_angle >= np.pi - 1e-6:
        return random_quat(rng)
    # Inverse-CDF sampling of p(theta) ~ (1 - cos theta) on [0, max_angle].
    # CDF(theta) ~ theta - sin(theta); solve numerically on a grid (cheap, 1e3 points).
    grid = np.linspace(0.0, max_angle, 1000)
    cdf = grid - np.sin(grid)
    cdf /= cdf[-1]
    theta = float(np.interp(rng.uniform(), cdf, grid))
    return axis_angle_to_quat(random_axis(rng), theta)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
