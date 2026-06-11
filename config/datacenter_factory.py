"""
Datacenter factory helpers.

Provides named constructor shortcuts so any module can get a
fresh, fully-reset Datacenter without importing settings directly.
"""

from __future__ import annotations

from models.datacenter import Datacenter


def build_datacenter() -> Datacenter:
    """Return a fresh default datacenter (4 VMs, reset state)."""
    dc = Datacenter.default()
    dc.reset()
    return dc


def build_identical_datacenters(n: int) -> list[Datacenter]:
    """
    Build n independent datacenters with identical specs.

    Used by the evaluator to give each scheduler (PPO, FCFS, RR)
    its own isolated datacenter so runs are truly comparable.
    """
    return [Datacenter.default() for _ in range(n)]
