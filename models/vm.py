"""
Virtual Machine model.

Tracks live resource utilization, queue state, running tasks,
and energy consumption using a linear power model.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from config.settings import SLA_MAX_CPU_UTILIZATION, SLA_MAX_RAM_UTILIZATION


@dataclass
class VMState:
    """Snapshot of a VM at a point in time — used for state vectors."""
    vm_id: str
    cpu_utilization: float      # 0.0 – 1.0
    ram_utilization: float      # 0.0 – 1.0
    queue_length: int
    running_tasks: int
    energy_consumed_j: float
    available_cpu: float        # fraction still free
    available_ram_gb: float


class VirtualMachine:
    """
    Heterogeneous VM with a linear power model:
        P(u) = P_idle + (P_max - P_idle) * cpu_util
    """

    def __init__(
        self,
        vm_id: str,
        vcpu: int,
        ram_gb: float,
        disk_gb: float,
        bandwidth_mbps: float,
        power_idle_w: float,
        power_max_w: float,
    ):
        self.vm_id = vm_id
        self.vcpu = vcpu
        self.ram_gb = ram_gb
        self.disk_gb = disk_gb
        self.bandwidth_mbps = bandwidth_mbps
        self.power_idle_w = power_idle_w
        self.power_max_w = power_max_w

        # Live state
        self._cpu_used: float = 0.0
        self._ram_used_gb: float = 0.0
        self._running_tasks: List[str] = []
        self._queue: Deque[str] = deque()
        self._energy_consumed_j: float = 0.0
        self._total_tasks_executed: int = 0
        self._simulation_time: float = 0.0
        # Absolute sim-time when this VM finishes all queued work.
        self._busy_until: float = 0.0
        # Timed task queue: each entry records when a task will complete and
        # what its absolute deadline is so the environment can reward/penalise.
        self._task_queue: List[dict] = []
        # Lifetime counters
        self._queue_ontime: int = 0
        self._queue_late: int = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def cpu_utilization(self) -> float:
        """Fraction of total vCPU in use (0.0 – 1.0)."""
        return min(self._cpu_used / self.vcpu, 1.0)

    @property
    def ram_utilization(self) -> float:
        return min(self._ram_used_gb / self.ram_gb, 1.0)

    @property
    def backlog_s(self) -> float:
        """Seconds of queued work still ahead of the current simulation time."""
        return max(0.0, self._busy_until - self._simulation_time)

    @property
    def queue_length(self) -> int:
        return max(len(self._queue), len(self._task_queue))

    @property
    def running_task_count(self) -> int:
        return len(self._running_tasks)

    @property
    def energy_consumed_j(self) -> float:
        return self._energy_consumed_j

    @property
    def available_cpu_fraction(self) -> float:
        return max(0.0, 1.0 - self.cpu_utilization)

    @property
    def available_ram_gb(self) -> float:
        return max(0.0, self.ram_gb - self._ram_used_gb)

    @property
    def is_overloaded(self) -> bool:
        return (
            self.cpu_utilization > SLA_MAX_CPU_UTILIZATION
            or self.ram_utilization > SLA_MAX_RAM_UTILIZATION
            or self.backlog_s > 20.0   # >20 s of queued work = overloaded
        )

    @property
    def current_power_w(self) -> float:
        """Instantaneous power draw (Watts)."""
        return self.power_idle_w + (self.power_max_w - self.power_idle_w) * self.cpu_utilization

    # ------------------------------------------------------------------
    # Capacity checks
    # ------------------------------------------------------------------

    def can_accept(self, cpu_demand_fraction: float, ram_demand_gb: float) -> bool:
        """True if VM can accommodate the task without exceeding physical limits."""
        new_cpu = self._cpu_used + cpu_demand_fraction * self.vcpu
        new_ram = self._ram_used_gb + ram_demand_gb
        return new_cpu <= self.vcpu * 1.05 and new_ram <= self.ram_gb * 1.05

    # ------------------------------------------------------------------
    # Task management
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Timed task queue
    # ------------------------------------------------------------------

    def enqueue_task(
        self,
        task_id: str,
        queued_at: float,
        completes_at: float,
        deadline_at: float,
    ) -> None:
        """Register a task in the timed queue."""
        self._task_queue.append({
            "task_id":     task_id,
            "queued_at":   queued_at,
            "completes_at": completes_at,
            "deadline_at": deadline_at,
        })

    def flush_completed(self, sim_time: float):
        """
        Remove tasks whose completes_at <= sim_time.
        Returns (on_time_count, late_count).
        """
        done    = [t for t in self._task_queue if t["completes_at"] <= sim_time]
        pending = [t for t in self._task_queue if t["completes_at"] >  sim_time]
        on_time = sum(1 for t in done if t["completes_at"] <= t["deadline_at"])
        late    = len(done) - on_time
        self._task_queue = pending
        self._queue_ontime += on_time
        self._queue_late   += late
        return on_time, late

    def overdue_count(self, sim_time: float) -> int:
        """Tasks still in queue that have already passed their deadline."""
        return sum(1 for t in self._task_queue
                   if sim_time > t["deadline_at"] and t["completes_at"] > sim_time)

    def add_to_queue(self, task_id: str) -> None:
        self._queue.append(task_id)

    def start_task(self, task_id: str, cpu_demand_fraction: float, ram_demand_gb: float) -> None:
        if task_id in self._queue:
            self._queue.remove(task_id)
        self._running_tasks.append(task_id)
        self._cpu_used = min(self._cpu_used + cpu_demand_fraction * self.vcpu, self.vcpu)
        self._ram_used_gb = min(self._ram_used_gb + ram_demand_gb, self.ram_gb)

    def finish_task(self, task_id: str, cpu_demand_fraction: float, ram_demand_gb: float) -> None:
        if task_id in self._running_tasks:
            self._running_tasks.remove(task_id)
        self._cpu_used = max(0.0, self._cpu_used - cpu_demand_fraction * self.vcpu)
        self._ram_used_gb = max(0.0, self._ram_used_gb - ram_demand_gb)
        self._total_tasks_executed += 1

    # ------------------------------------------------------------------
    # Energy tracking
    # ------------------------------------------------------------------

    def step_energy(self, delta_time_s: float) -> None:
        """Accumulate energy for one simulation time step."""
        self._energy_consumed_j += self.current_power_w * delta_time_s
        self._simulation_time += delta_time_s
        # backlog_s is derived from _busy_until - _simulation_time, so it
        # automatically shrinks as _simulation_time advances here.

    def reset_energy(self) -> None:
        self._energy_consumed_j = 0.0

    # ------------------------------------------------------------------
    # State snapshot
    # ------------------------------------------------------------------

    def get_state(self) -> VMState:
        return VMState(
            vm_id=self.vm_id,
            cpu_utilization=self.cpu_utilization,
            ram_utilization=self.ram_utilization,
            queue_length=self.queue_length,
            running_tasks=self.running_task_count,
            energy_consumed_j=self._energy_consumed_j,
            available_cpu=self.available_cpu_fraction,
            available_ram_gb=self.available_ram_gb,
        )

    def reset(self) -> None:
        """Full reset for a new simulation episode."""
        self._cpu_used = 0.0
        self._ram_used_gb = 0.0
        self._running_tasks = []
        self._queue = deque()
        self._energy_consumed_j = 0.0
        self._total_tasks_executed = 0
        self._simulation_time = 0.0
        self._busy_until = 0.0
        self._task_queue = []
        self._queue_ontime = 0
        self._queue_late = 0

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "vm_id": self.vm_id,
            "vcpu": self.vcpu,
            "ram_gb": self.ram_gb,
            "cpu_utilization": round(self.cpu_utilization, 4),
            "ram_utilization": round(self.ram_utilization, 4),
            "queue_length": self.queue_length,
            "running_tasks": self.running_task_count,
            "energy_consumed_j": round(self._energy_consumed_j, 2),
            "current_power_w": round(self.current_power_w, 2),
            "available_cpu": round(self.available_cpu_fraction, 4),
            "available_ram_gb": round(self.available_ram_gb, 2),
            "is_overloaded": self.is_overloaded,
        }

    def __repr__(self) -> str:
        return (
            f"VM({self.vm_id} | {self.vcpu}vCPU/{self.ram_gb}GB | "
            f"CPU={self.cpu_utilization:.1%} RAM={self.ram_utilization:.1%} "
            f"Q={self.queue_length})"
        )
