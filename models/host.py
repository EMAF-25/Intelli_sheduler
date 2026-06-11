"""
Physical Host model.

A Host is a physical server that can contain one or more VMs.
For this project each host holds exactly one VM to keep things concrete,
but the abstraction is kept so the architecture can scale later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from models.vm import VirtualMachine


@dataclass
class HostSpec:
    """Static hardware specification of a physical host."""
    host_id: str
    physical_cpu_cores: int
    physical_ram_gb: float
    physical_disk_gb: float
    network_bandwidth_gbps: float
    location: str = "Zone-A"


class Host:
    """
    Physical server that owns one or more VMs.
    Exposes aggregate utilisation and energy for monitoring.
    """

    def __init__(self, spec: HostSpec, vms: Optional[List[VirtualMachine]] = None):
        self.spec = spec
        self._vms: Dict[str, VirtualMachine] = {}
        if vms:
            for vm in vms:
                self.attach_vm(vm)

    # ------------------------------------------------------------------
    # VM management
    # ------------------------------------------------------------------

    def attach_vm(self, vm: VirtualMachine) -> None:
        self._vms[vm.vm_id] = vm

    def detach_vm(self, vm_id: str) -> Optional[VirtualMachine]:
        return self._vms.pop(vm_id, None)

    def get_vm(self, vm_id: str) -> Optional[VirtualMachine]:
        return self._vms.get(vm_id)

    @property
    def vms(self) -> List[VirtualMachine]:
        return list(self._vms.values())

    # ------------------------------------------------------------------
    # Aggregate metrics
    # ------------------------------------------------------------------

    @property
    def total_cpu_utilization(self) -> float:
        if not self._vms:
            return 0.0
        return sum(v.cpu_utilization for v in self._vms.values()) / len(self._vms)

    @property
    def total_ram_utilization(self) -> float:
        if not self._vms:
            return 0.0
        return sum(v.ram_utilization for v in self._vms.values()) / len(self._vms)

    @property
    def total_energy_consumed_j(self) -> float:
        return sum(v.energy_consumed_j for v in self._vms.values())

    @property
    def total_power_w(self) -> float:
        return sum(v.current_power_w for v in self._vms.values())

    @property
    def total_queue_length(self) -> int:
        return sum(v.queue_length for v in self._vms.values())

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step_energy(self, delta_time_s: float) -> None:
        for vm in self._vms.values():
            vm.step_energy(delta_time_s)

    def reset(self) -> None:
        for vm in self._vms.values():
            vm.reset()

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "host_id": self.spec.host_id,
            "location": self.spec.location,
            "physical_cpu_cores": self.spec.physical_cpu_cores,
            "physical_ram_gb": self.spec.physical_ram_gb,
            "total_cpu_utilization": round(self.total_cpu_utilization, 4),
            "total_ram_utilization": round(self.total_ram_utilization, 4),
            "total_energy_j": round(self.total_energy_consumed_j, 2),
            "total_power_w": round(self.total_power_w, 2),
            "num_vms": len(self._vms),
            "vms": [v.to_dict() for v in self._vms.values()],
        }

    def __repr__(self) -> str:
        return (
            f"Host({self.spec.host_id} | "
            f"{self.spec.physical_cpu_cores} cores / {self.spec.physical_ram_gb}GB | "
            f"VMs={len(self._vms)})"
        )
