"""
Datacenter model.

The Datacenter is the top-level container. It:
  - Holds all Hosts (which hold all VMs).
  - Provides a flat VM index for fast scheduler lookups.
  - Exposes datacenter-wide metrics.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from config.settings import VM_CONFIGS
from models.host import Host, HostSpec
from models.vm import VirtualMachine


def _build_default_datacenter() -> "Datacenter":
    """
    Factory that constructs the default datacenter layout from settings.
    One Host per VM (each host = one physical server running one VM).
    """
    hosts = []
    for idx, cfg in enumerate(VM_CONFIGS):
        vm = VirtualMachine(
            vm_id=cfg["vm_id"],
            vcpu=cfg["vcpu"],
            ram_gb=cfg["ram_gb"],
            disk_gb=cfg["disk_gb"],
            bandwidth_mbps=cfg["bandwidth_mbps"],
            power_idle_w=cfg["power_idle_w"],
            power_max_w=cfg["power_max_w"],
        )
        spec = HostSpec(
            host_id=f"HOST-{idx + 1}",
            physical_cpu_cores=cfg["vcpu"] * 2,         # headroom
            physical_ram_gb=cfg["ram_gb"] * 2,
            physical_disk_gb=cfg["disk_gb"] * 2,
            network_bandwidth_gbps=cfg["bandwidth_mbps"] / 1000.0,
            location=f"Zone-{chr(65 + idx)}",           # A, B, C, D
        )
        host = Host(spec=spec, vms=[vm])
        hosts.append(host)
    return Datacenter(datacenter_id="DC-1", hosts=hosts)


class Datacenter:
    """
    Top-level datacenter container.

    Usage
    -----
    dc = Datacenter.default()
    vm = dc.get_vm("VM1")
    all_vms = dc.all_vms()
    dc.step_energy(delta_t)
    dc.reset()
    """

    def __init__(self, datacenter_id: str, hosts: List[Host]):
        self.datacenter_id = datacenter_id
        self._hosts: Dict[str, Host] = {h.spec.host_id: h for h in hosts}
        # Flat VM index for O(1) lookup
        self._vm_index: Dict[str, VirtualMachine] = {}
        for host in hosts:
            for vm in host.vms:
                self._vm_index[vm.vm_id] = vm

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> "Datacenter":
        return _build_default_datacenter()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_vm(self, vm_id: str) -> Optional[VirtualMachine]:
        return self._vm_index.get(vm_id)

    def all_vms(self) -> List[VirtualMachine]:
        return list(self._vm_index.values())

    def all_hosts(self) -> List[Host]:
        return list(self._hosts.values())

    @property
    def num_vms(self) -> int:
        return len(self._vm_index)

    # ------------------------------------------------------------------
    # Aggregate datacenter metrics
    # ------------------------------------------------------------------

    @property
    def total_energy_consumed_j(self) -> float:
        return sum(h.total_energy_consumed_j for h in self._hosts.values())

    @property
    def average_cpu_utilization(self) -> float:
        vms = self.all_vms()
        if not vms:
            return 0.0
        return sum(v.cpu_utilization for v in vms) / len(vms)

    @property
    def average_ram_utilization(self) -> float:
        vms = self.all_vms()
        if not vms:
            return 0.0
        return sum(v.ram_utilization for v in vms) / len(vms)

    @property
    def total_queue_length(self) -> int:
        return sum(v.queue_length for v in self._vm_index.values())

    @property
    def total_running_tasks(self) -> int:
        return sum(v.running_task_count for v in self._vm_index.values())

    # ------------------------------------------------------------------
    # Simulation helpers
    # ------------------------------------------------------------------

    def step_energy(self, delta_time_s: float) -> None:
        """Advance energy counters for all hosts/VMs by delta_time_s."""
        for host in self._hosts.values():
            host.step_energy(delta_time_s)

    def reset(self) -> None:
        """Reset all VMs to empty state for a new simulation episode."""
        for host in self._hosts.values():
            host.reset()

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "datacenter_id": self.datacenter_id,
            "num_hosts": len(self._hosts),
            "num_vms": self.num_vms,
            "total_energy_j": round(self.total_energy_consumed_j, 2),
            "avg_cpu_utilization": round(self.average_cpu_utilization, 4),
            "avg_ram_utilization": round(self.average_ram_utilization, 4),
            "total_queue_length": self.total_queue_length,
            "total_running_tasks": self.total_running_tasks,
            "hosts": [h.to_dict() for h in self._hosts.values()],
        }

    def __repr__(self) -> str:
        return (
            f"Datacenter({self.datacenter_id} | "
            f"Hosts={len(self._hosts)} | VMs={self.num_vms} | "
            f"CPU={self.average_cpu_utilization:.1%})"
        )
