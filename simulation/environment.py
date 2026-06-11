"""
Cloud Simulation Environment (Phase 7).

Wraps the Datacenter into an RL environment that:
  • Steps forward in simulation time
  • Executes tasks on assigned VMs (with realistic runtime calculation)
  • Tracks SLA violations, energy, makespan
  • Computes per-task rewards
  • Returns observations ready for the PPO agent

The environment is intentionally not a Gymnasium Env subclass to keep
the dependency footprint small, but the API mirrors Gym closely.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

from config.settings import (
    SIMULATION_TIME_STEP,
    SIMULATION_MAX_STEPS,
    SLA_MAX_EXECUTION_TIME,
    SLA_MAX_QUEUE_LENGTH,
    VM_CONFIGS,
    REWARD_QUEUE_ONTIME,
    PENALTY_QUEUE_LATE,
    PENALTY_QUEUE_DEPTH,
)
from models.datacenter import Datacenter
from models.task import Task, TaskStatus
from models.vm import VirtualMachine
from monitoring.monitor import VMMonitor
from task_catalog.catalog import effective_cpu_demand, effective_ram_demand, effective_runtime


_VM_IDS = [cfg["vm_id"] for cfg in VM_CONFIGS]


# ---------------------------------------------------------------------------
# Task execution engine
# ---------------------------------------------------------------------------

def compute_actual_runtime(task: Task, vm: VirtualMachine) -> float:
    """
    Compute actual runtime based on VM capacity vs task demand.

    The task's hidden base_runtime scales by:
      speedup = vm.vcpu / (demand × reference_vcpu)
    Clamped to [0.5 × base, 3 × base] for realism.
    """
    reference_vcpu = 4.0      # VM2 is the "reference" VM
    base = effective_runtime(task)
    cpu_dem = effective_cpu_demand(task)

    # Ratio of available compute to demanded compute.
    # Cap at 2.0x: diminishing returns mean 4× vCPU does not give 4× speed.
    # A task needing 30% of VM2 won't run 8× faster just because it lands on VM4.
    vm_compute = vm.vcpu * (1.0 - vm.cpu_utilization)
    demanded = cpu_dem * reference_vcpu
    speedup = vm_compute / max(demanded, 0.1)
    speedup = max(0.5, min(speedup, 2.0))

    raw = base / speedup
    # Add queue waiting delay proportional to queue depth
    wait = task.waiting_time
    return round(raw + wait * 0.05, 3)


def compute_energy(task: Task, vm: VirtualMachine) -> float:
    """Energy = power × time (linear power model)."""
    cpu_dem = effective_cpu_demand(task)
    power = vm.power_idle_w + (vm.power_max_w - vm.power_idle_w) * cpu_dem
    return round(power * (task.actual_runtime_s or 0.0), 2)


# ---------------------------------------------------------------------------
# Simulation Environment
# ---------------------------------------------------------------------------

class CloudEnvironment:
    """
    Discrete-time cloud simulation environment.

    Typical episode flow
    --------------------
    env = CloudEnvironment(datacenter)
    state = env.reset()
    for task in workload:
        state = env.observe(task)
        # scheduler picks action
        reward, info = env.step(task, vm_id)
    metrics = env.episode_metrics()
    """

    def __init__(
        self,
        datacenter: Datacenter,
        time_step: float = SIMULATION_TIME_STEP,
        max_steps: int = SIMULATION_MAX_STEPS,
    ):
        self._dc = datacenter
        self._monitor = VMMonitor(datacenter)
        self._time_step = time_step
        self._max_steps = max_steps

        # Episode state
        self._sim_time: float = 0.0
        self._steps: int = 0
        self._completed_tasks: List[Task] = []
        self._total_sla_violations: int = 0
        self._makespan: float = 0.0
        # Running utilisation samples captured while each task is executing
        self._cpu_util_samples: List[float] = []
        self._ram_util_samples: List[float] = []

    # ------------------------------------------------------------------ #
    # Reset                                                                #
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        self._dc.reset()
        self._monitor.reset()
        self._sim_time = 0.0
        self._steps = 0
        self._completed_tasks.clear()
        self._total_sla_violations = 0
        self._makespan = 0.0
        self._cpu_util_samples.clear()
        self._ram_util_samples.clear()

    # ------------------------------------------------------------------ #
    # Core step                                                            #
    # ------------------------------------------------------------------ #

    def step(self, task: Task, vm_id: str) -> Tuple[float, dict]:
        """
        Execute one scheduling decision.

        Each call to step() represents one task placement decision.
        Tasks are completed immediately (deterministic outcome model):
        runtime and energy are computed by the physics model, the VM
        resources are held for the task's duration, and the task is
        recorded as completed before returning.  The simulation clock
        advances by time_step to accumulate energy and drive the monitor.
        """
        vm = self._dc.get_vm(vm_id)
        if vm is None:
            raise ValueError(f"Unknown VM: {vm_id}")

        cpu_dem = effective_cpu_demand(task)
        ram_dem = effective_ram_demand(task)

        # ---------------------------------------------------------- #
        # 1. Flush completed queue tasks from ALL VMs                 #
        #    Accumulate queue-management reward / penalty signal.     #
        # ---------------------------------------------------------- #
        queue_ontime = 0
        queue_late   = 0
        for v in self._dc.all_vms():
            ot, lt = v.flush_completed(self._sim_time)
            queue_ontime += ot
            queue_late   += lt

        # ---------------------------------------------------------- #
        # 2. Re-route if the chosen VM cannot physically hold the RAM #
        # ---------------------------------------------------------- #
        rerouted = False
        if ram_dem > vm.ram_gb:
            capable = sorted(
                [v for v in self._dc.all_vms() if v.ram_gb >= ram_dem],
                key=lambda v: v.backlog_s,
            )
            if capable:
                vm     = capable[0]
                vm_id  = vm.vm_id
                rerouted = True
            # If no VM can hold the RAM, keep original vm and accept penalty

        # ---------------------------------------------------------- #
        # 3. Compute timing — wait in queue if VM still busy          #
        # ---------------------------------------------------------- #
        task.assigned_vm_id = vm_id
        task.submit_time    = task.submit_time or self._sim_time

        wait_s       = max(0.0, vm._busy_until - self._sim_time)
        task.start_time = self._sim_time + wait_s

        processing_s         = compute_actual_runtime(task, vm)
        task.actual_runtime_s = round(processing_s + wait_s, 3)
        task.energy_consumed_j = compute_energy(task, vm)

        completes_at = self._sim_time + wait_s + processing_s
        deadline_at  = self._sim_time + task.deadline_s

        # Advance VM busy window
        vm._busy_until = max(vm._busy_until, self._sim_time) + processing_s

        # Register in the timed queue
        vm.enqueue_task(task.task_id, self._sim_time, completes_at, deadline_at)

        # ---------------------------------------------------------- #
        # 4. SLA check                                                #
        # ---------------------------------------------------------- #
        task.finish_time  = completes_at
        task.sla_violated = task.actual_runtime_s > task.deadline_s
        if task.sla_violated:
            self._total_sla_violations += 1
        self._makespan = max(self._makespan, completes_at)

        # ---------------------------------------------------------- #
        # 5. Utilisation snapshot while task is running               #
        # ---------------------------------------------------------- #
        vm.start_task(task.task_id, cpu_dem, ram_dem)
        peak_cpu = vm.cpu_utilization
        peak_ram = vm.ram_utilization
        self._cpu_util_samples.append(peak_cpu)
        self._ram_util_samples.append(peak_ram)

        # ---------------------------------------------------------- #
        # 6. Reward                                                   #
        # ---------------------------------------------------------- #
        all_vms = self._dc.all_vms()
        from rl.reward_function import compute_reward
        reward = compute_reward(task, vm, all_vms)

        # Queue management component (computed here, not inside reward fn)
        reward += REWARD_QUEUE_ONTIME * queue_ontime
        reward += PENALTY_QUEUE_LATE  * queue_late

        # Penalty for overdue tasks still sitting in this VM's queue
        overdue = vm.overdue_count(self._sim_time)
        if overdue > 0:
            reward += PENALTY_QUEUE_LATE * overdue

        # Penalty for queue depth beyond SLA threshold
        excess_depth = max(0, vm.queue_length - SLA_MAX_QUEUE_LENGTH)
        reward += PENALTY_QUEUE_DEPTH * excess_depth

        # ---------------------------------------------------------- #
        # 7. Complete task and advance clock                          #
        # ---------------------------------------------------------- #
        vm.finish_task(task.task_id, cpu_dem, ram_dem)
        task.status = TaskStatus.COMPLETED
        self._completed_tasks.append(task)

        self._sim_time += self._time_step
        self._steps    += 1
        self._dc.step_energy(self._time_step)
        self._monitor.step(self._time_step)

        info = {
            "sim_time":    self._sim_time,
            "vm_id":       vm_id,
            "exec_time":   task.actual_runtime_s,
            "wait_time":   round(wait_s, 3),
            "energy":      task.energy_consumed_j,
            "sla_violated": task.sla_violated,
            "queue_length": vm.queue_length,
            "cpu_util":    peak_cpu,
            "ram_util":    peak_ram,
            "rerouted":    rerouted,
        }
        return reward, info

    # ------------------------------------------------------------------ #
    # Observation                                                          #
    # ------------------------------------------------------------------ #

    def observe(self) -> dict:
        """Return current datacenter state as a plain dict."""
        snap = self._monitor.snapshot(self._sim_time)
        return snap.as_flat_dict()

    # ------------------------------------------------------------------ #
    # Episode metrics                                                      #
    # ------------------------------------------------------------------ #

    def episode_metrics(self) -> dict:
        completed = self._completed_tasks
        n = len(completed)
        if n == 0:
            return {
                "makespan": 0.0, "avg_exec_time": 0.0,
                "sla_violation_rate": 0.0, "avg_cpu_util": 0.0,
                "avg_ram_util": 0.0, "total_energy_j": 0.0,
                "num_tasks": 0,
            }

        avg_exec = sum(t.actual_runtime_s or 0.0 for t in completed) / n
        sla_rate = self._total_sla_violations / n
        # Use samples captured during execution (not post-finish idle state)
        avg_cpu = (sum(self._cpu_util_samples) / len(self._cpu_util_samples)
                   if self._cpu_util_samples else 0.0)
        avg_ram = (sum(self._ram_util_samples) / len(self._ram_util_samples)
                   if self._ram_util_samples else 0.0)
        total_e = self._dc.total_energy_consumed_j

        return {
            "makespan": round(self._makespan, 2),
            "avg_exec_time": round(avg_exec, 3),
            "sla_violation_rate": round(sla_rate, 4),
            "avg_cpu_util": round(avg_cpu, 4),
            "avg_ram_util": round(avg_ram, 4),
            "total_energy_j": round(total_e, 2),
            "num_tasks": n,
        }

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def completed_tasks(self) -> List[Task]:
        return list(self._completed_tasks)

    @property
    def monitor(self) -> VMMonitor:
        return self._monitor
