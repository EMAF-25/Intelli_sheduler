"""
Round Robin (RR) Scheduler — baseline.

No learning.  Tasks cycle through VMs in order: VM1 → VM2 → VM3 → VM4 → VM1 …
"""

from __future__ import annotations

from models.datacenter import Datacenter
from models.task import Task
from config.settings import VM_CONFIGS

_VM_IDS = [cfg["vm_id"] for cfg in VM_CONFIGS]


class RoundRobinScheduler:
    """Stateful RR: cycles through VMs regardless of load."""

    def __init__(self, datacenter: Datacenter):
        self._dc = datacenter
        self._idx = 0

    def schedule(self, task: Task) -> str:
        vm_id = _VM_IDS[self._idx % len(_VM_IDS)]
        self._idx += 1
        task.assigned_vm_id = vm_id
        return vm_id

    def reset(self) -> None:
        self._idx = 0
        self._dc.reset()
