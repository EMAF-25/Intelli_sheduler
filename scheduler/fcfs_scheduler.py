"""
First-Come First-Served (FCFS) Scheduler — baseline.

No learning. Tasks are assigned to the VM with the shortest current queue.
If all queues are equal, the VM with lowest CPU utilisation wins.
"""

from __future__ import annotations

from models.datacenter import Datacenter
from models.task import Task
from config.settings import VM_CONFIGS

_VM_IDS = [cfg["vm_id"] for cfg in VM_CONFIGS]


class FCFSScheduler:
    """
    FCFS baseline: always picks the VM with the fewest queued tasks.
    Tie-break: lowest CPU utilisation.
    """

    def __init__(self, datacenter: Datacenter):
        self._dc = datacenter

    def schedule(self, task: Task) -> str:
        from task_catalog.catalog import effective_ram_demand
        ram_needed = effective_ram_demand(task)
        vms = self._dc.all_vms()

        # Prefer VMs that can physically hold the task's RAM demand
        capable = [v for v in vms if v.ram_gb >= ram_needed]
        candidates = capable if capable else vms  # fallback: any VM

        # Sort by backlog first, then CPU utilisation
        best = min(candidates, key=lambda v: (v.backlog_s, v.cpu_utilization))
        vm_id = best.vm_id
        task.assigned_vm_id = vm_id
        return vm_id

    def reset(self) -> None:
        self._dc.reset()
