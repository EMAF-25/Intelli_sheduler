"""
PPO Actor Network.

Maps state vector → categorical action distribution over VMs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from config.settings import PPO_HIDDEN_SIZE, NUM_VMS


class Actor(nn.Module):
    """
    Policy network: state → action logits → Categorical distribution.

    Architecture:  Linear → LayerNorm → ReLU → Linear → LayerNorm → ReLU → Linear
    The final layer outputs NUM_VMS logits (one per VM).
    """

    def __init__(self, state_dim: int, action_dim: int = NUM_VMS,
                 hidden_size: int = PPO_HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> Categorical:
        logits = self.net(state)
        return Categorical(logits=logits)

    def get_action(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample action and return (action, log_prob)."""
        dist = self.forward(state)
        action = dist.sample()
        return action, dist.log_prob(action)

    def get_log_prob(self, state: torch.Tensor,
                     action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log_prob and entropy for existing actions (used in update)."""
        dist = self.forward(state)
        return dist.log_prob(action), dist.entropy()

    def greedy_action(self, state: torch.Tensor) -> int:
        """Deterministic greedy action (argmax logit) for inference."""
        with torch.no_grad():
            logits = self.net(state)
            return int(logits.argmax(dim=-1).item())
