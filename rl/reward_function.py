"""
Reward Function.

Computes the scalar reward signal after each VM placement decision.

Design goals (reflected in weights from config/settings.py):
  ✓  Minimise execution time
  ✓  Minimise SLA violations
  ✓  Maintain balanced VM utilisation
  ✓  Minimise energy consumption
  ✗  Penalise VM overload
  ✗  Penalise long queues
"""

from __future__ import annotations

from config.settings import (
    REWARD_W_EXEC_TIME,
    REWARD_W_ENERGY,
    REWARD_W_SLA,
    REWARD_W_UTILIZATION,
    REWARD_W_BALANCE,
    REWARD_W_RIGHTSIZING,
    PENALTY_SLA_VIOLATION,
    PENALTY_OVERLOAD,
    PENALTY_LONG_WAIT,
    SLA_MAX_CPU_UTILIZATION,
    SLA_MAX_QUEUE_LENGTH,
)
from models.task import Task
from models.vm import VirtualMachine


def compute_reward(
    task: Task,
    vm: VirtualMachine,
    all_vms: list[VirtualMachine],
) -> float:
    """
    Compute the reward for placing `task` on `vm`.

    Called immediately after task execution completes.

    Parameters
    ----------
    task     : Task         — completed task with actual_runtime_s set
    vm       : VirtualMachine — the VM that executed the task
    all_vms  : list         — all VMs in the datacenter (for balance term)

    Returns
    -------
    float : scalar reward
    """
    reward = 0.0
    exec_time = task.actual_runtime_s or task.base_runtime_s
    from task_catalog.catalog import effective_cpu_demand as _ecd, effective_ram_demand as _erd
    cpu_dem = _ecd(task)
    ram_dem = _erd(task)

    # ------------------------------------------------------------------ #
    # 1.  Execution time reward (lower is better)                         #
    # ------------------------------------------------------------------ #
    #  Normalise by deadline: r = 1 - actual/deadline (capped at 0)
    deadline = task.deadline_s
    time_ratio = exec_time / max(deadline, 1e-6)
    reward += REWARD_W_EXEC_TIME * max(0.0, 1.0 - time_ratio)

    # ------------------------------------------------------------------ #
    # 2.  SLA reward / penalty                                            #
    # ------------------------------------------------------------------ #
    if task.sla_violated:
        reward += PENALTY_SLA_VIOLATION * REWARD_W_SLA
    else:
        # Bonus for meeting SLA with headroom
        reward += REWARD_W_SLA * max(0.0, 1.0 - time_ratio)

    # ------------------------------------------------------------------ #
    # 3.  Energy reward (lower consumption is better)                     #
    # ------------------------------------------------------------------ #
    if task.energy_consumed_j is not None and task.energy_consumed_j > 0:
        # Normalise against a rough maximum (VM4 at max power × deadline)
        from config.settings import VM_CONFIGS
        max_e = max(c["power_max_w"] for c in VM_CONFIGS) * deadline
        e_ratio = task.energy_consumed_j / max(max_e, 1.0)
        reward += REWARD_W_ENERGY * max(0.0, 1.0 - e_ratio)

    # ------------------------------------------------------------------ #
    # 4.  VM utilisation reward (moderate utilisation is ideal)           #
    # ------------------------------------------------------------------ #
    #  Target: 50-80% utilisation; penalise both idle and overloaded
    util = vm.cpu_utilization
    if util < 0.5:
        util_score = util / 0.5                        # 0→0, 0.5→1
    elif util <= 0.80:
        util_score = 1.0                               # sweet spot
    else:
        util_score = max(0.0, 1.0 - (util - 0.80) / 0.20)   # falls to 0 at 100%
    reward += REWARD_W_UTILIZATION * util_score

    # ------------------------------------------------------------------ #
    # 5.  Load balance reward                                             #
    # ------------------------------------------------------------------ #
    utils = [v.cpu_utilization for v in all_vms]
    if len(utils) > 1:
        import statistics
        imbalance = statistics.stdev(utils)          # 0 = perfect balance
        reward += REWARD_W_BALANCE * max(0.0, 1.0 - imbalance * 4)

    # ------------------------------------------------------------------ #
    # 6.  Right-sizing reward (tier-based)                               #
    # ------------------------------------------------------------------ #
    # Each task has an ideal_vm_tier (0=VM1 … 3=VM4) baked into its
    # profile.  Reward the agent for matching; penalise mismatches.
    #
    #  tier_diff = chosen_tier − ideal_tier
    #   0  : perfect match                          → +1.0
    #  ±1  : one tier off (acceptable)              → +0.2
    #  +2  : big VM for small task (waste)          → −0.5
    #  −2  : small VM for big task (strain)         → −0.7
    #  ±3  : extreme mismatch                       → −1.0
    from config.settings import VM_CONFIGS as _VCS
    _vm_ids = [c["vm_id"] for c in _VCS]
    _vm_tier = _vm_ids.index(vm.vm_id) if vm.vm_id in _vm_ids else 0
    _ideal   = task.ideal_vm_tier
    _diff    = _vm_tier - _ideal
    _TIER_SCORES = {-3: -1.0, -2: -0.7, -1: 0.2, 0: 1.0, 1: 0.2, 2: -0.5, 3: -1.0}
    _rs_score = _TIER_SCORES.get(_diff, -1.0)
    reward += REWARD_W_RIGHTSIZING * _rs_score

    # ------------------------------------------------------------------ #
    # 7.  Overload penalty                                                #
    # ------------------------------------------------------------------ #
    # Fired when VM is over CPU/RAM limit OR has a long backlog queue.
    # Scaled by how overloaded the VM is so the agent learns the gradient.
    if vm.is_overloaded:
        reward += PENALTY_OVERLOAD
        # Extra proportional penalty for backlog depth (capped at 1×)
        backlog_ratio = min(vm.backlog_s / 30.0, 1.0)
        reward += PENALTY_OVERLOAD * backlog_ratio

    # ------------------------------------------------------------------ #
    # 8.  Queue wait penalty                                              #
    # ------------------------------------------------------------------ #
    # Penalise tasks that waited too long before starting execution.
    if task.waiting_time > deadline * 0.3:
        reward += PENALTY_LONG_WAIT
    if vm.queue_length > SLA_MAX_QUEUE_LENGTH:
        reward += PENALTY_LONG_WAIT * min(vm.queue_length / SLA_MAX_QUEUE_LENGTH, 2.0)

    # ------------------------------------------------------------------ #
    # 9.  Capacity exceeded penalty                                       #
    # ------------------------------------------------------------------ #
    # If the task's RAM demand exceeds what the VM can physically provide,
    # apply a hard penalty — the assignment was physically impossible.
    if ram_dem > vm.ram_gb:
        reward += PENALTY_OVERLOAD * 2.0

    return round(reward, 4)


def compute_shaped_penalty(vm: VirtualMachine) -> float:
    """
    Potential-based shaping penalty applied at every step (not just on
    task completion) to guide the agent away from overloaded VMs.
    Returns a non-positive float.
    """
    penalty = 0.0
    if vm.cpu_utilization > SLA_MAX_CPU_UTILIZATION:
        excess = vm.cpu_utilization - SLA_MAX_CPU_UTILIZATION
        penalty -= excess * 3.0
    if vm.queue_length > SLA_MAX_QUEUE_LENGTH:
        excess = vm.queue_length - SLA_MAX_QUEUE_LENGTH
        penalty -= excess * 0.5
    return penalty
