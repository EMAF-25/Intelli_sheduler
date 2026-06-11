"""
PPO Agent — the core RL component.

Implements Proximal Policy Optimisation (Schulman et al., 2017) with:
  • GAE-λ advantage estimation
  • Clipped surrogate objective
  • Entropy bonus
  • Value function clipping
  • Gradient norm clipping

State space
-----------
The state vector is assembled by the IntelligentScheduler from:
  [per-VM: cpu_util, ram_util, queue_norm, running_norm]  × 4 VMs
  + task_type one-hot (9 dims: IoT Sensor … ML Model Training)
  + per-VM regression predictions: [pred_time, pred_energy, sla_risk] × 4 VMs
  + total_energy_norm

Total dimension: 4×4 + 9 + 4×3 + 1 = 16 + 9 + 12 + 1 = 38

Action space
------------
Discrete(4): VM1=0, VM2=1, VM3=2, VM4=3
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config.settings import (
    PPO_LR_ACTOR, PPO_LR_CRITIC,
    PPO_CLIP_EPSILON, PPO_UPDATE_EPOCHS,
    PPO_MINI_BATCH_SIZE, PPO_ENTROPY_COEF,
    PPO_VALUE_LOSS_COEF, PPO_MAX_GRAD_NORM,
    NUM_VMS, MODELS_DIR,
)
from rl.actor import Actor
from rl.critic import Critic
from rl.memory import RolloutBuffer


# State dimension: 4×4 VM features + 9 task one-hot + 4×3 predictions + 1 energy
STATE_DIM = NUM_VMS * 4 + 9 + NUM_VMS * 3 + 1   # = 38


class PPOAgent:
    """
    Proximal Policy Optimisation agent for VM placement.

    Parameters
    ----------
    state_dim : int     Size of the state vector (default 34).
    action_dim: int     Number of VMs (default 4).
    device    : str     'cpu' or 'cuda'.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_VMS,
        device: Optional[str] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=PPO_LR_ACTOR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=PPO_LR_CRITIC)

        self.buffer = RolloutBuffer()

        # Metrics tracking
        self._episode_rewards: list[float] = []
        self._update_losses: list[float] = []

    # ------------------------------------------------------------------ #
    # Action selection                                                     #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """
        Sample an action from the policy.

        Returns
        -------
        (action_idx, log_prob, value_estimate)
        """
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob = self.actor.get_action(s)
        value = self.critic(s)
        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
        )

    @torch.no_grad()
    def select_greedy_action(self, state: np.ndarray) -> int:
        """Deterministic inference (evaluation mode)."""
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor.greedy_action(s)

    # ------------------------------------------------------------------ #
    # Buffer management                                                    #
    # ------------------------------------------------------------------ #

    def store(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self.buffer.add(state, action, log_prob, reward, value, done)

    # ------------------------------------------------------------------ #
    # PPO Update                                                           #
    # ------------------------------------------------------------------ #

    def update(self, last_state: Optional[np.ndarray] = None) -> float:
        """
        Run PPO_UPDATE_EPOCHS epochs of mini-batch updates.

        Parameters
        ----------
        last_state : np.ndarray | None
            Bootstrap value for the last state (for non-terminal episodes).

        Returns
        -------
        float : mean policy loss over the update (for logging).
        """
        # Bootstrap value
        last_value = 0.0
        if last_state is not None:
            with torch.no_grad():
                s = torch.tensor(last_state, dtype=torch.float32,
                                 device=self.device).unsqueeze(0)
                last_value = float(self.critic(s).item())

        self.buffer.compute_advantages(last_value=last_value)
        states, actions, old_log_probs, advantages, returns = self.buffer.get()

        states = states.to(self.device)
        actions = actions.to(self.device)
        old_log_probs = old_log_probs.to(self.device)
        advantages = advantages.to(self.device)
        returns = returns.to(self.device)

        n = len(states)
        total_loss = 0.0
        count = 0

        for _ in range(PPO_UPDATE_EPOCHS):
            # Shuffle mini-batches
            indices = torch.randperm(n, device=self.device)
            for start in range(0, n, PPO_MINI_BATCH_SIZE):
                idx = indices[start: start + PPO_MINI_BATCH_SIZE]
                mb_states = states[idx]
                mb_actions = actions[idx]
                mb_old_lp = old_log_probs[idx]
                mb_adv = advantages[idx]
                mb_ret = returns[idx]

                # --- Actor loss ---
                new_log_probs, entropy = self.actor.get_log_prob(mb_states, mb_actions)
                ratio = torch.exp(new_log_probs - mb_old_lp)
                clip_ratio = torch.clamp(ratio, 1 - PPO_CLIP_EPSILON, 1 + PPO_CLIP_EPSILON)
                actor_loss = -torch.min(ratio * mb_adv, clip_ratio * mb_adv).mean()
                entropy_loss = -entropy.mean()

                # --- Critic loss ---
                values = self.critic(mb_states)
                critic_loss = nn.functional.mse_loss(values, mb_ret)

                # --- Combined loss ---
                loss = (actor_loss
                        + PPO_VALUE_LOSS_COEF * critic_loss
                        + PPO_ENTROPY_COEF * entropy_loss)

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()

                nn.utils.clip_grad_norm_(self.actor.parameters(), PPO_MAX_GRAD_NORM)
                nn.utils.clip_grad_norm_(self.critic.parameters(), PPO_MAX_GRAD_NORM)

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                total_loss += float(actor_loss.item())
                count += 1

        self.buffer.clear()
        mean_loss = total_loss / max(count, 1)
        self._update_losses.append(mean_loss)
        return mean_loss

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, path: Optional[Path] = None) -> None:
        p = Path(path or MODELS_DIR / "ppo_agent.pt")
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_optimizer.state_dict(),
            "critic_opt": self.critic_optimizer.state_dict(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
        }, p)

    def load(self, path: Optional[Path] = None) -> bool:
        p = Path(path or MODELS_DIR / "ppo_agent.pt")
        if not p.exists():
            return False
        ckpt = torch.load(p, map_location=self.device)
        # Rebuild actor/critic with the saved dimensions so any state_dim
        # mismatch (e.g. stale .pyc cache) is silently corrected.
        saved_state_dim  = ckpt.get("state_dim",  self.state_dim)
        saved_action_dim = ckpt.get("action_dim", self.action_dim)
        if saved_state_dim != self.state_dim or saved_action_dim != self.action_dim:
            self.state_dim  = saved_state_dim
            self.action_dim = saved_action_dim
            self.actor  = Actor(saved_state_dim, saved_action_dim).to(self.device)
            self.critic = Critic(saved_state_dim).to(self.device)
            self.actor_optimizer  = torch.optim.Adam(
                self.actor.parameters(),  lr=PPO_LR_ACTOR)
            self.critic_optimizer = torch.optim.Adam(
                self.critic.parameters(), lr=PPO_LR_CRITIC)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_optimizer.load_state_dict(ckpt["actor_opt"])
        self.critic_optimizer.load_state_dict(ckpt["critic_opt"])
        return True

    def __repr__(self) -> str:
        return (f"PPOAgent(state={self.state_dim}, actions={self.action_dim}, "
                f"device={self.device})")
