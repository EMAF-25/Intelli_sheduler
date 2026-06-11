"""
VM State Monitor.

Snapshots the entire datacenter at each simulation step and stores a
rolling window of historical readings.  The dashboard and regression
predictor both consume these snapshots.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Deque, Dict, List, Optional

from models.datacenter import Datacenter
from models.vm import VMState


@dataclass
class DatacenterSnapshot:
    """One point-in-time reading of the full datacenter."""
    timestamp: float
    vm_states: Dict[str, VMState]          # vm_id → VMState
    total_energy_j: float
    avg_cpu_utilization: float
    avg_ram_utilization: float
    total_queue_length: int
    total_running_tasks: int

    def vm(self, vm_id: str) -> Optional[VMState]:
        return self.vm_states.get(vm_id)

    def as_flat_dict(self) -> dict:
        """Flatten snapshot into a single dict — useful for pandas/logging."""
        d: dict = {
            "timestamp": self.timestamp,
            "total_energy_j": self.total_energy_j,
            "avg_cpu": self.avg_cpu_utilization,
            "avg_ram": self.avg_ram_utilization,
            "total_queue": self.total_queue_length,
            "running_tasks": self.total_running_tasks,
        }
        for vm_id, state in self.vm_states.items():
            prefix = vm_id.lower()
            d[f"{prefix}_cpu"] = state.cpu_utilization
            d[f"{prefix}_ram"] = state.ram_utilization
            d[f"{prefix}_queue"] = state.queue_length
            d[f"{prefix}_running"] = state.running_tasks
            d[f"{prefix}_energy_j"] = state.energy_consumed_j
        return d


class VMMonitor:
    """
    Wraps a Datacenter and collects periodic snapshots.

    Parameters
    ----------
    datacenter : Datacenter
    window_size : int
        Maximum number of snapshots kept in memory (rolling window).
    """

    def __init__(self, datacenter: Datacenter, window_size: int = 500):
        self._dc = datacenter
        self._window: Deque[DatacenterSnapshot] = deque(maxlen=window_size)
        self._current_time: float = 0.0

    # ------------------------------------------------------------------ #
    # Snapshot API                                                         #
    # ------------------------------------------------------------------ #

    def snapshot(self, timestamp: Optional[float] = None) -> DatacenterSnapshot:
        """Capture and store the current datacenter state."""
        t = timestamp if timestamp is not None else self._current_time
        vms = self._dc.all_vms()
        snap = DatacenterSnapshot(
            timestamp=t,
            vm_states={vm.vm_id: vm.get_state() for vm in vms},
            total_energy_j=self._dc.total_energy_consumed_j,
            avg_cpu_utilization=self._dc.average_cpu_utilization,
            avg_ram_utilization=self._dc.average_ram_utilization,
            total_queue_length=self._dc.total_queue_length,
            total_running_tasks=self._dc.total_running_tasks,
        )
        self._window.append(snap)
        return snap

    def step(self, delta_t: float = 1.0) -> DatacenterSnapshot:
        """Advance simulation clock, accumulate energy, snapshot."""
        self._dc.step_energy(delta_t)
        self._current_time += delta_t
        return self.snapshot(self._current_time)

    # ------------------------------------------------------------------ #
    # Query API                                                            #
    # ------------------------------------------------------------------ #

    @property
    def latest(self) -> Optional[DatacenterSnapshot]:
        return self._window[-1] if self._window else None

    @property
    def history(self) -> List[DatacenterSnapshot]:
        return list(self._window)

    def current_vm_state(self, vm_id: str) -> Optional[VMState]:
        snap = self.latest
        return snap.vm(vm_id) if snap else None

    def get_vm_cpu_series(self, vm_id: str) -> List[float]:
        return [s.vm_states[vm_id].cpu_utilization
                for s in self._window if vm_id in s.vm_states]

    def get_vm_ram_series(self, vm_id: str) -> List[float]:
        return [s.vm_states[vm_id].ram_utilization
                for s in self._window if vm_id in s.vm_states]

    def all_vm_ids(self) -> List[str]:
        snap = self.latest
        return list(snap.vm_states.keys()) if snap else []

    def as_flat_records(self) -> List[dict]:
        return [s.as_flat_dict() for s in self._window]

    # ------------------------------------------------------------------ #
    # State vector for PPO / Regression                                    #
    # ------------------------------------------------------------------ #

    def build_state_vector(self, vm_ids: Optional[List[str]] = None) -> List[float]:
        """
        Build the raw numeric state vector consumed by the PPO agent and
        regression predictor.

        Returns
        -------
        list of float: [cpu_vm1, ram_vm1, q_vm1, cpu_vm2, ..., energy_total]
        """
        snap = self.latest
        if snap is None:
            raise RuntimeError("No snapshot available — call snapshot() first.")
        ids = vm_ids or sorted(snap.vm_states.keys())
        vec: List[float] = []
        for vm_id in ids:
            s = snap.vm_states[vm_id]
            vec.extend([
                s.cpu_utilization,
                s.ram_utilization,
                s.queue_length / 10.0,      # normalise queue
                s.running_tasks / 5.0,      # normalise running
            ])
        vec.append(snap.total_energy_j / 1e6)   # normalise energy (MJ scale)
        return vec

    # ------------------------------------------------------------------ #
    # Resets                                                               #
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        self._window.clear()
        self._current_time = 0.0

    @property
    def current_time(self) -> float:
        return self._current_time
