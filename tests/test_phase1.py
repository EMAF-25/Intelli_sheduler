"""
Phase 1 smoke-tests: config, models (Task, VM, Host, Datacenter).
Run with:  python -m pytest tests/test_phase1.py -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import VM_CONFIGS, NUM_VMS, PPO_TOTAL_EPISODES
from models.task import Task, TaskType, TaskStatus, all_task_types, get_task_profile
from models.vm import VirtualMachine
from models.host import Host, HostSpec
from models.datacenter import Datacenter


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_config_vm_count():
    assert NUM_VMS == 4

def test_config_vm_configs_keys():
    for cfg in VM_CONFIGS:
        for key in ("vm_id", "vcpu", "ram_gb", "power_idle_w", "power_max_w"):
            assert key in cfg, f"Missing key {key}"

def test_ppo_episodes_positive():
    assert PPO_TOTAL_EPISODES > 0


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

def test_all_task_types_returns_nine():
    types = all_task_types()
    assert len(types) == 9

def test_task_profile_has_required_fields():
    for tt in TaskType:
        profile = get_task_profile(tt)
        for field in ("cpu_demand", "ram_demand_gb", "base_runtime_s", "deadline_s"):
            assert field in profile

def test_task_creation():
    t = Task(task_type=TaskType.BIG_DATA_ANALYTICS)
    assert t.status == TaskStatus.PENDING
    assert t.task_id is not None
    assert t.cpu_demand == get_task_profile(TaskType.BIG_DATA_ANALYTICS)["cpu_demand"]

def test_task_to_dict():
    t = Task(task_type=TaskType.IOT_SENSOR)
    d = t.to_dict()
    assert d["task_type"] == "IoT Sensor"
    assert d["sla_violated"] is False


# ---------------------------------------------------------------------------
# VirtualMachine
# ---------------------------------------------------------------------------

def _make_vm(vm_id="VM1"):
    return VirtualMachine(
        vm_id=vm_id, vcpu=4, ram_gb=8.0, disk_gb=100,
        bandwidth_mbps=200, power_idle_w=120, power_max_w=220
    )

def test_vm_initial_utilization_zero():
    vm = _make_vm()
    assert vm.cpu_utilization == 0.0
    assert vm.ram_utilization == 0.0
    assert vm.queue_length == 0

def test_vm_start_and_finish_task():
    vm = _make_vm()
    vm.start_task("task-1", cpu_demand_fraction=0.5, ram_demand_gb=2.0)
    assert vm.running_task_count == 1
    assert vm.cpu_utilization > 0
    vm.finish_task("task-1", cpu_demand_fraction=0.5, ram_demand_gb=2.0)
    assert vm.running_task_count == 0
    assert vm.cpu_utilization == 0.0

def test_vm_energy_accumulates():
    vm = _make_vm()
    vm.step_energy(10.0)
    assert vm.energy_consumed_j > 0

def test_vm_reset_clears_state():
    vm = _make_vm()
    vm.start_task("t1", 0.5, 2.0)
    vm.step_energy(5.0)
    vm.reset()
    assert vm.cpu_utilization == 0.0
    assert vm.energy_consumed_j == 0.0

def test_vm_can_accept():
    vm = _make_vm()
    assert vm.can_accept(0.5, 2.0) is True
    assert vm.can_accept(1.1, 2.0) is False   # >100% CPU


# ---------------------------------------------------------------------------
# Host
# ---------------------------------------------------------------------------

def test_host_aggregate_metrics():
    vm = _make_vm("VM1")
    spec = HostSpec("HOST-1", 8, 16, 200, 1.0)
    host = Host(spec=spec, vms=[vm])
    assert len(host.vms) == 1
    assert host.total_cpu_utilization == 0.0

def test_host_step_energy():
    vm = _make_vm("VM1")
    spec = HostSpec("HOST-1", 8, 16, 200, 1.0)
    host = Host(spec=spec, vms=[vm])
    host.step_energy(1.0)
    assert host.total_energy_consumed_j > 0

def test_host_reset():
    vm = _make_vm("VM1")
    spec = HostSpec("HOST-1", 8, 16, 200, 1.0)
    host = Host(spec=spec, vms=[vm])
    vm.start_task("t1", 0.5, 2.0)
    host.reset()
    assert host.total_cpu_utilization == 0.0


# ---------------------------------------------------------------------------
# Datacenter
# ---------------------------------------------------------------------------

def test_datacenter_default_has_four_vms():
    dc = Datacenter.default()
    assert dc.num_vms == 4

def test_datacenter_get_vm():
    dc = Datacenter.default()
    vm = dc.get_vm("VM1")
    assert vm is not None
    assert vm.vm_id == "VM1"

def test_datacenter_all_vms_length():
    dc = Datacenter.default()
    assert len(dc.all_vms()) == 4

def test_datacenter_step_energy():
    dc = Datacenter.default()
    dc.step_energy(1.0)
    assert dc.total_energy_consumed_j > 0

def test_datacenter_reset():
    dc = Datacenter.default()
    dc.get_vm("VM2").start_task("t1", 0.5, 2.0)
    dc.reset()
    assert dc.average_cpu_utilization == 0.0

def test_datacenter_to_dict():
    dc = Datacenter.default()
    d = dc.to_dict()
    assert d["num_vms"] == 4
    assert "hosts" in d
