"""
Phase 2 tests: TaskCatalog, VMMonitor, HistoryDB.
Run with:  python -m pytest tests/test_phase2.py -v
"""

import sys, os, tempfile
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path

from models.task import Task, TaskType
from models.datacenter import Datacenter
from task_catalog.catalog import (
    TaskCatalog, effective_cpu_demand, effective_ram_demand, effective_runtime
)
from monitoring.monitor import VMMonitor
from database.history_db import HistoryDB


# =========================================================================
# TaskCatalog
# =========================================================================

def test_catalog_create_task_by_name():
    cat = TaskCatalog()
    task = cat.create_task("Big Data Analytics", noise=False)
    assert task.task_type == TaskType.BIG_DATA_ANALYTICS

def test_catalog_create_task_by_number():
    cat = TaskCatalog()
    task = cat.create_task("1", noise=False)
    assert task.task_type == TaskType.IOT_SENSOR

def test_catalog_case_insensitive():
    cat = TaskCatalog()
    task = cat.create_task("iot sensor", noise=False)
    assert task.task_type == TaskType.IOT_SENSOR

def test_catalog_invalid_type_raises():
    cat = TaskCatalog()
    try:
        cat.create_task("Flying Cars")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

def test_catalog_batch_creates_correct_count():
    cat = TaskCatalog()
    tasks = cat.create_batch(["IoT Sensor", "Social Media Feed", "Database Query"])
    assert len(tasks) == 3

def test_catalog_batch_submit_times_ordered():
    cat = TaskCatalog()
    tasks = cat.create_batch(["IoT Sensor", "Social Media Feed"],
                              start_submit_time=5.0, inter_arrival=2.0)
    assert tasks[0].submit_time == 5.0
    assert tasks[1].submit_time == 7.0

def test_catalog_random_task_valid():
    cat = TaskCatalog()
    for _ in range(20):
        task = cat.random_task(noise=False)
        assert isinstance(task.task_type, TaskType)

def test_catalog_random_batch_reproducible():
    cat = TaskCatalog()
    b1 = [t.task_type for t in cat.random_batch(10, seed=42)]
    b2 = [t.task_type for t in cat.random_batch(10, seed=42)]
    assert b1 == b2

def test_catalog_as_list_nine_rows():
    cat = TaskCatalog()
    rows = cat.as_list()
    assert len(rows) == 9
    assert "Task Type" in rows[0]

def test_noise_jitter_differs_from_base():
    cat = TaskCatalog()
    t = cat.create_task("Big Data Analytics", noise=True)
    # The attribute should exist after noise injection
    assert hasattr(t, "_cpu_jitter")
    assert 0 < effective_cpu_demand(t) <= 1.0
    assert effective_ram_demand(t) > 0
    assert effective_runtime(t) > 0


# =========================================================================
# VMMonitor
# =========================================================================

def test_monitor_snapshot_returns_all_vms():
    dc = Datacenter.default()
    mon = VMMonitor(dc)
    snap = mon.snapshot()
    assert set(snap.vm_states.keys()) == {"VM1", "VM2", "VM3", "VM4"}

def test_monitor_step_advances_time():
    dc = Datacenter.default()
    mon = VMMonitor(dc)
    mon.step(5.0)
    assert mon.current_time == 5.0

def test_monitor_energy_increases_with_steps():
    dc = Datacenter.default()
    mon = VMMonitor(dc)
    mon.step(1.0)
    e1 = mon.latest.total_energy_j
    mon.step(1.0)
    e2 = mon.latest.total_energy_j
    assert e2 > e1

def test_monitor_state_vector_length():
    dc = Datacenter.default()
    mon = VMMonitor(dc)
    mon.snapshot()
    vec = mon.build_state_vector()
    # 4 VMs × 4 features + 1 energy = 17
    assert len(vec) == 17

def test_monitor_flat_records():
    dc = Datacenter.default()
    mon = VMMonitor(dc)
    for _ in range(3):
        mon.step(1.0)
    records = mon.as_flat_records()
    assert len(records) == 3
    assert "vm1_cpu" in records[0]

def test_monitor_reset_clears_history():
    dc = Datacenter.default()
    mon = VMMonitor(dc)
    mon.step(1.0)
    mon.reset()
    assert mon.latest is None
    assert mon.current_time == 0.0


# =========================================================================
# HistoryDB
# =========================================================================

def _make_db() -> HistoryDB:
    tmp = tempfile.mktemp(suffix=".db")
    return HistoryDB(db_path=tmp)

def test_db_initially_empty():
    db = _make_db()
    assert db.count() == 0

def test_db_record_increments_count():
    db = _make_db()
    db.record("IoT Sensor", "VM1", 0.5, 0.4, 2, 1.5, 120.0, False, 0.8, 10.0)
    assert db.count() == 1

def test_db_fetch_all_returns_dataframe():
    db = _make_db()
    db.record("IoT Sensor", "VM2", 0.2, 0.1, 0, 1.0, 80.0, False, 1.2, 5.0)
    df = db.fetch_all()
    assert len(df) == 1
    assert df.iloc[0]["task_type"] == "IoT Sensor"

def test_db_fetch_by_scheduler():
    db = _make_db()
    db.record("Social Media Feed", "VM1", 0.5, 0.4, 1, 3.5, 400.0, False, 0.7, 1.0, scheduler="ppo")
    db.record("Social Media Feed", "VM2", 0.3, 0.3, 0, 3.0, 350.0, False, 0.5, 2.0, scheduler="fcfs")
    assert db.count("ppo") == 1
    assert db.count("fcfs") == 1

def test_db_fetch_for_regression_columns():
    db = _make_db()
    db.record("ML Model Training", "VM3", 0.8, 0.7, 3, 300.0, 5000.0, True, -2.0, 50.0)
    df = db.fetch_for_regression()
    for col in ("task_type", "vm_id", "cpu_util", "ram_util",
                "queue_length", "exec_time_s", "energy_j", "sla_violated"):
        assert col in df.columns

def test_db_metrics_summary_groups_by_scheduler():
    db = _make_db()
    for i in range(3):
        db.record("IoT Sensor", "VM1", 0.2, 0.1, 0,
                  1.0+i*0.1, 80.0, False, 1.0, float(i), scheduler="ppo")
    for i in range(2):
        db.record("Social Media Feed", "VM2", 0.5, 0.4, 1,
                  3.5, 300.0, False, 0.5, float(i), scheduler="fcfs")
    summary = db.fetch_metrics_summary()
    schedulers = set(summary["scheduler"].tolist())
    assert "ppo" in schedulers
    assert "fcfs" in schedulers

def test_db_clear_all():
    db = _make_db()
    db.record("IoT Sensor", "VM1", 0.3, 0.2, 0, 1.0, 80.0, False, 0.8, 1.0)
    db.clear()
    assert db.count() == 0

def test_db_clear_by_scheduler():
    db = _make_db()
    db.record("IoT Sensor", "VM1", 0.3, 0.2, 0, 1.0, 80.0, False, 0.8, 1.0, scheduler="ppo")
    db.record("Database Query", "VM2", 0.4, 0.3, 0, 2.5, 200.0, False, 0.5, 2.0, scheduler="fcfs")
    db.clear(scheduler="ppo")
    assert db.count("ppo") == 0
    assert db.count("fcfs") == 1
