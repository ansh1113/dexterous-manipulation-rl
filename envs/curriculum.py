"""Automatic curriculum over target rotation difficulty.

Each goal is a rotation of the object's *current* orientation by an angle in
[0, max_angle]. The manager tracks the outcome of the most recent goals
(reached or not) and widens max_angle once the success rate clears a bar.
At max_angle = 180 deg the target is a uniformly random orientation on SO(3).
"""
from __future__ import annotations

from collections import deque

import numpy as np


class Curriculum:
    def __init__(self, enabled: bool = True, start_deg: float = 45.0, step_deg: float = 15.0,
                 max_deg: float = 180.0, window: int = 100, promote_at: float = 0.7,
                 min_goals_per_stage: int = 200):
        self.enabled = enabled
        self.start_deg = start_deg
        self.step_deg = step_deg
        self.max_deg = max_deg
        self.window = window
        self.promote_at = promote_at
        self.min_goals = min_goals_per_stage
        self.max_angle_deg = start_deg if enabled else max_deg
        self.stage = 0
        self.history: deque[bool] = deque(maxlen=window)
        self.goals_this_stage = 0

    @property
    def max_angle_rad(self) -> float:
        return float(np.deg2rad(self.max_angle_deg))

    @property
    def success_rate(self) -> float:
        return float(np.mean(self.history)) if self.history else 0.0

    @property
    def done(self) -> bool:
        return self.max_angle_deg >= self.max_deg

    def update(self, outcomes: list[bool]) -> bool:
        """Feed goal outcomes; returns True if the difficulty was raised."""
        self.history.extend(outcomes)
        self.goals_this_stage += len(outcomes)
        if not self.enabled or self.done:
            return False
        if (len(self.history) >= self.window and self.goals_this_stage >= self.min_goals
                and self.success_rate >= self.promote_at):
            self.max_angle_deg = min(self.max_deg, self.max_angle_deg + self.step_deg)
            self.stage += 1
            self.history.clear()
            self.goals_this_stage = 0
            return True
        return False

    def update_counts(self, succeeded: int, failed: int) -> bool:
        """Same as update(), for batched envs that report goal outcome counts."""
        outcomes = np.array([True] * int(succeeded) + [False] * int(failed))
        np.random.shuffle(outcomes)  # order is unknown within a batch; don't bias the rolling window
        return self.update(outcomes.tolist())

    def state_dict(self) -> dict:
        return dict(max_angle_deg=self.max_angle_deg, stage=self.stage)

    def load_state_dict(self, d: dict):
        self.max_angle_deg = d["max_angle_deg"]
        self.stage = d["stage"]
