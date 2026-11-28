"""Stack the k most recent observations as the policy input.

A feed-forward policy sees one instant. With a short history it can infer what the simulator
randomized but never tells it, such as actuation latency (by comparing what it commanded with how
the joints moved), object mass, or shape (by how the object responds). Works on torch tensors
(GPU training) and numpy arrays (CPU evaluation). k = 1 is a no-op.

Layout of the stacked vector: [o_t, o_{t-1}, ..., o_{t-k+1}]. At the start of an episode the
history is filled with copies of the first observation.
"""
from __future__ import annotations

import numpy as np
import torch


class ObsHistory:
    def __init__(self, k: int = 1):
        self.k = int(k)
        self.buf = None  # (N, k, d)

    def _stack(self, x, k):
        return torch.stack([x] * k, 1) if isinstance(x, torch.Tensor) else np.stack([x] * k, 1)

    def _cat(self, a, b):
        return torch.cat([a, b], 1) if isinstance(a, torch.Tensor) else np.concatenate([a, b], 1)

    def _flat(self, b):
        return b.reshape(b.shape[0], -1)

    def reset(self, obs):
        if self.k == 1:
            return obs
        self.buf = self._stack(obs, self.k)
        return self._flat(self.buf)

    def peek(self, obs):
        """Stacked input for `obs` appended to the current history, without storing it
        (used to bootstrap the value of the final state of a truncated episode)."""
        if self.k == 1:
            return obs
        return self._flat(self._cat(obs[:, None], self.buf[:, :-1]))

    def push(self, obs, done):
        """Append the newest observation. Where `done` is set, `obs` is the first observation of a
        new episode, so that env's history restarts."""
        if self.k == 1:
            return obs
        new = self._cat(obs[:, None], self.buf[:, :-1])
        if done is not None and bool(done.any()):
            new[done] = self._stack(obs[done], self.k)
        self.buf = new
        return self._flat(new)
