"""
PPO Rollout Buffer.

Collects (state, action, log_prob, reward, value, done) transitions
for one rollout, then computes GAE advantages before the policy update.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

from config.settings import PPO_GAMMA, PPO_GAE_LAMBDA


@dataclass
class Transition:
    state: np.ndarray
    action: int
    log_prob: float
    reward: float
    value: float
    done: bool


class RolloutBuffer:
    """
    Stores a fixed-length rollout and computes GAE advantages.

    Usage
    -----
    buf = RolloutBuffer()
    buf.add(state, action, log_prob, reward, value, done)
    ...
    states, actions, log_probs, advantages, returns = buf.get()
    buf.clear()
    """

    def __init__(self, gamma: float = PPO_GAMMA, gae_lambda: float = PPO_GAE_LAMBDA):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self._transitions: List[Transition] = []

    def add(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self._transitions.append(Transition(state, action, log_prob, reward, value, done))

    def __len__(self) -> int:
        return len(self._transitions)

    def clear(self) -> None:
        self._transitions.clear()

    # ------------------------------------------------------------------ #
    # GAE advantage computation                                            #
    # ------------------------------------------------------------------ #

    def compute_advantages(self, last_value: float = 0.0) -> None:
        """
        Compute GAE-λ advantages in-place.
        Call this once before get() at the end of a rollout.
        """
        n = len(self._transitions)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for i in reversed(range(n)):
            t = self._transitions[i]
            next_val = (self._transitions[i + 1].value
                        if i + 1 < n else last_value)
            if t.done:
                next_val = 0.0
            delta = t.reward + self.gamma * next_val - t.value
            last_gae = delta + self.gamma * self.gae_lambda * (0.0 if t.done else last_gae)
            advantages[i] = last_gae

        self._advantages = advantages
        self._returns = advantages + np.array(
            [t.value for t in self._transitions], dtype=np.float32
        )

    def get(self) -> tuple:
        """
        Return tensors ready for the PPO update.

        Returns
        -------
        states, actions, old_log_probs, advantages, returns
        """
        assert hasattr(self, "_advantages"), "Call compute_advantages() first."
        states = torch.tensor(
            np.vstack([t.state for t in self._transitions]), dtype=torch.float32
        )
        actions = torch.tensor(
            [t.action for t in self._transitions], dtype=torch.long
        )
        old_log_probs = torch.tensor(
            [t.log_prob for t in self._transitions], dtype=torch.float32
        )
        advantages = torch.tensor(self._advantages, dtype=torch.float32)
        returns = torch.tensor(self._returns, dtype=torch.float32)

        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return states, actions, old_log_probs, advantages, returns
