"""
PPO Critic Network.

Maps state vector → scalar value estimate V(s).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config.settings import PPO_HIDDEN_SIZE


class Critic(nn.Module):
    """
    Value network: state → V(s).

    Uses a slightly wider network than the actor to estimate the value
    function more accurately (common PPO practice).
    """

    def __init__(self, state_dim: int, hidden_size: int = PPO_HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        # Final layer — small init for stable early training
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Returns shape (batch,)."""
        return self.net(state).squeeze(-1)
