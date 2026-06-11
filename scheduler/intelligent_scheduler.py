"""
Intelligent Scheduler (Phase 6).

Orchestrates:
  1. Monitor → current VM state vector
  2. RegressionPredictor → predicted outcomes for each VM
  3. PPOAgent → select best VM
  4. Place task on selected VM
  5. Compute reward after execution
  6. Store transition in buffer + history DB
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from config.settings import NUM_VMS, VM_CONFIGS
from database.history_db import HistoryDB
from models.datacenter import Datacenter
from models.task import Task, TaskType, all_task_types
from models.vm import VirtualMachine, VMState
from monitoring.monitor import VMMonitor
from prediction.regression_predictor import RegressionPredictor
from rl.ppo_agent import PPOAgent, STATE_DIM
from rl.reward_function import compute_reward
from task_catalog.catalog import effective_cpu_demand, effective_ram_demand, effective_runtime


_VM_IDS = [cfg["vm_id"] for cfg in VM_CONFIGS]          # ordered list
_TASK_TYPES = all_task_types()                           # ordered list


# ---------------------------------------------------------------------------
# State vector builder
# ---------------------------------------------------------------------------

def build_state(
    task: Task,
    monitor: VMMonitor,
    predictor: RegressionPredictor,
) -> np.ndarray:
    """
    Assemble the 33-dimensional PPO state vector:

    [vm_cpu, vm_ram, vm_queue_norm, vm_running_norm] × 4  (16)
    [task_type_onehot: IoT/Social Media/Cloud/Ent DB] × 4  ( 4)
    [pred_time_norm, pred_energy_norm, sla_risk]      × 4  (12)
    [total_energy_norm]                               × 1  ( 1)
    ─────────────────────────────────────────────────────   34
    """
    snap = monitor.latest
    if snap is None:
        return np.zeros(STATE_DIM, dtype=np.float32)

    vec: List[float] = []

    # VM features
    for vm_id in _VM_IDS:
        s = snap.vm_states.get(vm_id)
        if s:
            vec.extend([
                s.cpu_utilization,
                s.ram_utilization,
                s.queue_length / 10.0,
                s.running_tasks / 5.0,
            ])
        else:
            vec.extend([0.0, 0.0, 0.0, 0.0])

    # Task type one-hot
    tt_idx = _TASK_TYPES.index(task.task_type.value) if task.task_type.value in _TASK_TYPES else 0
    one_hot = [0.0] * len(_TASK_TYPES)
    one_hot[tt_idx] = 1.0
    vec.extend(one_hot)

    # Regression predictions per VM
    vm_states_dict: Dict[str, VMState] = {
        vm_id: snap.vm_states[vm_id]
        for vm_id in _VM_IDS
        if vm_id in snap.vm_states
    }
    preds = predictor.predict_all_vms(task.task_type.value, vm_states_dict)
    for vm_id in _VM_IDS:
        if vm_id in preds:
            t_hat, e_hat, sla_risk = preds[vm_id]
            # Normalise: exec time by 600s, energy by 100kJ
            vec.extend([t_hat / 600.0, e_hat / 100_000.0, sla_risk])
        else:
            vec.extend([0.5, 0.5, 0.5])

    # Total datacenter energy (normalised by 1 MJ)
    vec.append(snap.total_energy_j / 1_000_000.0)

    arr = np.array(vec, dtype=np.float32)
    assert len(arr) == STATE_DIM, f"State dim mismatch: {len(arr)} vs {STATE_DIM}"
    return arr


# ---------------------------------------------------------------------------
# Intelligent Scheduler
# ---------------------------------------------------------------------------

class IntelligentScheduler:
    """
    PPO-backed scheduler.

    Typical usage
    -------------
    sched = IntelligentScheduler(datacenter, db)
    sched.load_or_init()
    vm_id = sched.schedule(task)         # training mode (stochastic)
    vm_id = sched.schedule(task, greedy=True)  # eval mode
    """

    def __init__(
        self,
        datacenter: Datacenter,
        db: Optional[HistoryDB] = None,
        predictor: Optional[RegressionPredictor] = None,
        agent: Optional[PPOAgent] = None,
    ):
        self._dc = datacenter
        self._db = db or HistoryDB()
        self._monitor = VMMonitor(datacenter)
        self._predictor = predictor or RegressionPredictor(self._db)
        self._agent = agent or PPOAgent()

    # ------------------------------------------------------------------ #
    # Scheduling                                                           #
    # ------------------------------------------------------------------ #

    def schedule(self, task: Task, greedy: bool = False) -> str:
        """
        Place task on the best VM as determined by PPO.

        Returns the chosen vm_id.
        """
        self._monitor.snapshot()
        state = build_state(task, self._monitor, self._predictor)

        if greedy:
            action_idx = self._agent.select_greedy_action(state)
            log_prob, value = 0.0, 0.0
        else:
            action_idx, log_prob, value = self._agent.select_action(state)

        vm_id = _VM_IDS[action_idx]
        task.assigned_vm_id = vm_id
        return vm_id

    def record_outcome(
        self,
        task: Task,
        prev_state: np.ndarray,
        action_idx: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """Store transition in PPO buffer and history DB."""
        self._agent.store(prev_state, action_idx, log_prob, reward, value, done)
        if self._db and task.finish_time is not None:
            vm = self._dc.get_vm(task.assigned_vm_id or "VM1")
            if vm:
                self._db.record_from_task(task, vm.get_state(), reward, scheduler="ppo")

    def update_policy(self, last_state: Optional[np.ndarray] = None) -> float:
        """Trigger PPO update. Returns mean actor loss."""
        return self._agent.update(last_state)

    # ------------------------------------------------------------------ #
    # Regression retraining                                               #
    # ------------------------------------------------------------------ #

    def maybe_retrain_predictor(self, every_n: int = 100) -> bool:
        """Retrain regression predictor if enough new data has arrived."""
        n = self._db.count(scheduler="ppo")
        if n > 0 and n % every_n == 0:
            return self._predictor.fit()
        return False

    # ------------------------------------------------------------------ #
    # Persistence helpers                                                  #
    # ------------------------------------------------------------------ #

    def save(self) -> None:
        self._agent.save()
        self._predictor.save()

    def load_or_init(self) -> None:
        self._agent.load()           # no-op if file absent
        self._predictor.load()       # no-op if file absent

    # ------------------------------------------------------------------ #
    # Accessors                                                            #
    # ------------------------------------------------------------------ #

    @property
    def monitor(self) -> VMMonitor:
        return self._monitor

    @property
    def agent(self) -> PPOAgent:
        return self._agent

    @property
    def predictor(self) -> RegressionPredictor:
        return self._predictor
