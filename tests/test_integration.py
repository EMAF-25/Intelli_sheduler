"""
Phase 11 — Integration Tests.

Runs a fast end-to-end mini-training + evaluation to verify the full pipeline.
All tests use small episode counts so CI finishes in < 60 seconds.
Run with:  python -m pytest tests/test_integration.py -v
"""

import sys, os, tempfile
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
import pytest

from config.datacenter_factory import build_datacenter
from database.history_db import HistoryDB
from models.task import Task, TaskType
from prediction.regression_predictor import RegressionPredictor
from rl.ppo_agent import PPOAgent, STATE_DIM
from rl.reward_function import compute_reward
from scheduler.fcfs_scheduler import FCFSScheduler
from scheduler.round_robin_scheduler import RoundRobinScheduler
from scheduler.intelligent_scheduler import IntelligentScheduler, build_state
from simulation.environment import CloudEnvironment
from simulation.workload_generator import WorkloadGenerator
from task_catalog.catalog import TaskCatalog
from monitoring.monitor import VMMonitor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db():
    tmp = tempfile.mktemp(suffix=".db")
    return HistoryDB(db_path=tmp)

@pytest.fixture
def dc():
    return build_datacenter()

@pytest.fixture
def env(dc):
    return CloudEnvironment(dc)

@pytest.fixture
def catalog():
    return TaskCatalog()

@pytest.fixture
def workload(catalog):
    gen = WorkloadGenerator.for_training(n_tasks=10, seed=1)
    return gen.generate(noise=True)


# ---------------------------------------------------------------------------
# Workload generator
# ---------------------------------------------------------------------------

def test_workload_generator_count():
    gen = WorkloadGenerator.for_training(n_tasks=15, seed=99)
    tasks = gen.generate()
    assert len(tasks) == 15

def test_workload_generator_reproducible():
    gen1 = WorkloadGenerator.for_evaluation(n_tasks=20, seed=42)
    gen2 = WorkloadGenerator.for_evaluation(n_tasks=20, seed=42)
    t1 = [t.task_type for t in gen1.generate(noise=False)]
    t2 = [t.task_type for t in gen2.generate(noise=False)]
    assert t1 == t2

def test_workload_submit_times_ordered(workload):
    times = [t.submit_time for t in workload]
    assert times == sorted(times)


# ---------------------------------------------------------------------------
# CloudEnvironment
# ---------------------------------------------------------------------------

def test_env_step_returns_reward(env, catalog):
    task = catalog.create_task("IoT Sensor", noise=False)
    reward, info = env.step(task, "VM1")
    assert isinstance(reward, float)
    assert "exec_time" in info
    assert "sla_violated" in info

def test_env_episode_metrics(env, catalog):
    for tt in ["IoT Sensor", "Social Media Feed"]:
        t = catalog.create_task(tt, noise=False)
        env.step(t, "VM2")
    metrics = env.episode_metrics()
    assert metrics["num_tasks"] == 2
    assert metrics["makespan"] > 0

def test_env_reset_clears_state(env, catalog):
    t = catalog.create_task("Database Query", noise=False)
    env.step(t, "VM1")
    env.reset()
    metrics = env.episode_metrics()
    assert metrics["num_tasks"] == 0


# ---------------------------------------------------------------------------
# FCFS and Round Robin schedulers
# ---------------------------------------------------------------------------

def test_fcfs_assigns_vm(dc, workload):
    sched = FCFSScheduler(dc)
    for task in workload:
        vm_id = sched.schedule(task)
        assert vm_id in {"VM1", "VM2", "VM3", "VM4"}

def test_rr_cycles_vms(dc, catalog):
    sched = RoundRobinScheduler(dc)
    assigned = [sched.schedule(catalog.create_task("IoT Sensor")) for _ in range(8)]
    expected = ["VM1", "VM2", "VM3", "VM4", "VM1", "VM2", "VM3", "VM4"]
    assert assigned == expected

def test_fcfs_full_run(tmp_db, workload):
    from simulation.simulator import EvalSimulator
    dc = build_datacenter()
    sched = FCFSScheduler(dc)
    sim = EvalSimulator("fcfs", tmp_db)
    metrics = sim.run(workload, sched.schedule)
    assert metrics["num_tasks"] == len(workload)
    assert metrics["makespan"] > 0

def test_rr_full_run(tmp_db, workload):
    from simulation.simulator import EvalSimulator
    dc = build_datacenter()
    sched = RoundRobinScheduler(dc)
    sim = EvalSimulator("round_robin", tmp_db)
    metrics = sim.run(workload, sched.schedule)
    assert metrics["num_tasks"] == len(workload)


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------

import numpy as np

def test_ppo_state_dim():
    assert STATE_DIM == 38

def test_ppo_select_action_valid():
    agent = PPOAgent()
    state = np.random.rand(STATE_DIM).astype(np.float32)
    action, lp, val = agent.select_action(state)
    assert 0 <= action <= 3
    assert isinstance(lp, float)
    assert isinstance(val, float)

def test_ppo_greedy_action_valid():
    agent = PPOAgent()
    state = np.random.rand(STATE_DIM).astype(np.float32)
    action = agent.select_greedy_action(state)
    assert 0 <= action <= 3

def test_ppo_update_runs(tmp_path):
    agent = PPOAgent()
    for _ in range(10):
        state = np.random.rand(STATE_DIM).astype(np.float32)
        action, lp, val = agent.select_action(state)
        agent.store(state, action, lp, 1.0, val, False)
    agent.store(state, action, lp, 1.0, val, True)
    loss = agent.update()
    assert isinstance(loss, float)

def test_ppo_save_load(tmp_path):
    agent1 = PPOAgent()
    p = tmp_path / "agent.pt"
    agent1.save(p)
    agent2 = PPOAgent()
    result = agent2.load(p)
    assert result is True


# ---------------------------------------------------------------------------
# Regression Predictor
# ---------------------------------------------------------------------------

def test_predictor_heuristic_before_training():
    pred = RegressionPredictor()
    t, e, sla = pred.predict_one("IoT", "VM1", 0.2, 0.1, 0)
    assert t > 0 and e > 0 and 0 <= sla <= 1

def test_predictor_fit_and_predict(tmp_db):
    # Seed with 60 rows (mix of SLA violated/not so classifier has 2 classes)
    for i in range(60):
        sla = (i % 5 == 0)   # 12 violations out of 60
        tmp_db.record(
            "Social Media Feed", "VM2",
            0.3 + i * 0.005, 0.2, i % 5,
            2.0 + i * 0.05, 300.0 + i * 5, sla, 0.5, float(i)
        )
    pred = RegressionPredictor(tmp_db)
    ok = pred.fit()
    assert ok is True
    assert pred.is_trained
    t, e, sla = pred.predict_one("Social Media Feed", "VM2", 0.5, 0.3, 2)
    assert t > 0 and e >= 0 and 0 <= sla <= 1


# ---------------------------------------------------------------------------
# Build state vector
# ---------------------------------------------------------------------------

def test_build_state_correct_length(dc, catalog):
    monitor = VMMonitor(dc)
    monitor.snapshot()
    pred = RegressionPredictor()
    task = catalog.create_task("Big Data Analytics", noise=False)
    state = build_state(task, monitor, pred)
    assert len(state) == STATE_DIM
    assert state.dtype == np.float32


# ---------------------------------------------------------------------------
# Full mini training loop (5 episodes, 5 tasks each)
# ---------------------------------------------------------------------------

def test_mini_training_loop(tmp_db):
    from config.settings import VM_CONFIGS
    from rl.reward_function import compute_reward

    gen = WorkloadGenerator.for_training(n_tasks=5, seed=7)
    dc = build_datacenter()
    env = CloudEnvironment(dc)
    pred = RegressionPredictor(tmp_db)
    agent = PPOAgent()
    monitor = VMMonitor(dc)

    vm_ids = [c["vm_id"] for c in VM_CONFIGS]

    for ep in range(5):
        gen.reset()
        env.reset()
        dc.reset()
        tasks = gen.generate(noise=True)

        for task in tasks:
            monitor.snapshot(env.sim_time)
            state = build_state(task, monitor, pred)
            action, lp, val = agent.select_action(state)
            vm_id = vm_ids[action]
            reward, info = env.step(task, vm_id)
            done = (task == tasks[-1])
            agent.store(state, action, lp, reward, val, done)
            tmp_db.record_from_task(task, dc.get_vm(vm_id).get_state(), reward, "ppo")

        if len(agent.buffer) > 0:
            agent.update()

    assert tmp_db.count("ppo") == 25  # 5 ep × 5 tasks
    metrics = env.episode_metrics()
    assert metrics["num_tasks"] > 0
