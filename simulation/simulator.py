"""
Simulator — runs complete training episodes and evaluation runs.

Training loop (PPO):
  for episode in range(total_episodes):
      workload = generator.generate()
      for task in workload:
          state  = build_state(task, monitor, predictor)
          action, lp, val = agent.select_action(state)
          reward, info    = env.step(task, vm_id)
          agent.store(...)
      agent.update(...)
      db.record(...)

Evaluation loop (any scheduler):
  for task in fixed_workload:
      vm_id = scheduler.schedule(task)
      env.step(task, vm_id)
  return env.episode_metrics()
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

from tqdm import tqdm

from config.settings import (
    PPO_TOTAL_EPISODES,
    SIMULATION_TASKS_PER_EPISODE,
    REGRESSION_RETRAIN_INTERVAL,
    VM_CONFIGS,
    MODELS_DIR,
)
from config.datacenter_factory import build_datacenter
from database.history_db import HistoryDB
from models.task import Task
from prediction.regression_predictor import RegressionPredictor
from rl.ppo_agent import PPOAgent
from rl.reward_function import compute_reward
from scheduler.intelligent_scheduler import IntelligentScheduler, build_state
from simulation.environment import CloudEnvironment
from simulation.workload_generator import WorkloadGenerator


_VM_IDS = [cfg["vm_id"] for cfg in VM_CONFIGS]


# ---------------------------------------------------------------------------
# Training Simulator
# ---------------------------------------------------------------------------

class TrainingSimulator:
    """
    Runs PPO training episodes.

    Parameters
    ----------
    total_episodes : int
    tasks_per_episode : int
    seed : int | None   — workload seed (None = fully random)
    callback : Callable | None
        Called at end of each episode with (episode, avg_reward, metrics).
        Used by the Streamlit training monitor.
    """

    def __init__(
        self,
        total_episodes: int = PPO_TOTAL_EPISODES,
        tasks_per_episode: int = SIMULATION_TASKS_PER_EPISODE,
        seed: Optional[int] = None,
        callback: Optional[Callable] = None,
        db: Optional[HistoryDB] = None,
    ):
        self.total_episodes = total_episodes
        self.tasks_per_episode = tasks_per_episode
        self.seed = seed
        self.callback = callback

        self._db = db or HistoryDB()
        self._dc = build_datacenter()
        self._env = CloudEnvironment(self._dc)
        self._predictor = RegressionPredictor(self._db)
        self._agent = PPOAgent()
        self._sched = IntelligentScheduler(
            self._dc, self._db, self._predictor, self._agent
        )
        self._generator = WorkloadGenerator.for_training(
            n_tasks=tasks_per_episode, seed=seed
        )

        # Logged history
        self.reward_history: List[float] = []
        self.metrics_history: List[dict] = []
        self._best_reward: float = float("-inf")

    def run(self) -> List[float]:
        """
        Execute all training episodes.
        Returns list of per-episode mean rewards.
        """
        self._agent.load()           # resume if checkpoint exists
        self._predictor.load()

        for ep in tqdm(range(1, self.total_episodes + 1), desc="Training PPO"):
            self._env.reset()
            self._generator.reset()

            tasks = self._generator.generate(noise=True)
            ep_rewards: List[float] = []

            for task in tasks:
                # snapshot + state
                self._sched.monitor.snapshot(self._env.sim_time)
                state = build_state(task, self._sched.monitor, self._predictor)

                # action
                action_idx, log_prob, value = self._agent.select_action(state)
                vm_id = _VM_IDS[action_idx]

                # execute
                reward, info = self._env.step(task, vm_id)
                ep_rewards.append(reward)

                # store
                done = (task == tasks[-1])
                self._agent.store(state, action_idx, log_prob, reward, value, done)

                # db record
                vm = self._dc.get_vm(vm_id)
                if vm and task.finish_time:
                    self._db.record_from_task(task, vm.get_state(), reward, "ppo")

            # PPO update
            if len(self._agent.buffer) > 0:
                self._sched.monitor.snapshot(self._env.sim_time)
                last_state = build_state(tasks[-1], self._sched.monitor, self._predictor)
                self._agent.update(last_state)

            # Regression retrain
            if ep % REGRESSION_RETRAIN_INTERVAL == 0:
                self._predictor.fit()

            avg_r = sum(ep_rewards) / max(len(ep_rewards), 1)
            self.reward_history.append(avg_r)

            metrics = self._env.episode_metrics()
            metrics["episode"] = ep
            metrics["avg_reward"] = round(avg_r, 4)
            self.metrics_history.append(metrics)

            if self.callback:
                self.callback(ep, avg_r, metrics)

            # Save best checkpoint whenever a new high-score is reached
            if avg_r > self._best_reward:
                self._best_reward = avg_r
                self._agent.save(MODELS_DIR / "ppo_agent_best.pt")

            # Periodic checkpoint every 100 episodes
            if ep % 100 == 0:
                self._agent.save()
                self._predictor.save()

        # Final checkpoint
        self._agent.save()
        self._predictor.save()
        return self.reward_history


# ---------------------------------------------------------------------------
# Evaluation Simulator (shared by PPO, FCFS, RR)
# ---------------------------------------------------------------------------

class EvalSimulator:
    """
    Runs a fixed workload through any scheduler and returns metrics.
    """

    def __init__(self, scheduler_name: str, db: Optional[HistoryDB] = None):
        self.scheduler_name = scheduler_name
        self._db = db or HistoryDB()
        self._dc = build_datacenter()
        self._env = CloudEnvironment(self._dc)

    def run(self, tasks: List[Task], scheduler_fn: Callable[[Task], str]) -> dict:
        """
        Parameters
        ----------
        tasks : List[Task]         — pre-generated fixed workload (identical for all)
        scheduler_fn : Callable    — takes a Task, returns vm_id string
        """
        self._dc.reset()
        self._env.reset()

        total_reward = 0.0
        for task in tasks:
            vm_id = scheduler_fn(task)
            reward, info = self._env.step(task, vm_id)
            total_reward += reward

            vm = self._dc.get_vm(vm_id)
            if vm and task.finish_time:
                self._db.record_from_task(task, vm.get_state(), reward,
                                          self.scheduler_name)

        metrics = self._env.episode_metrics()
        metrics["total_reward"] = round(total_reward, 4)
        metrics["scheduler"] = self.scheduler_name
        return metrics
