"""
Evaluator (Phase 9).

Workflow
--------
1. Load trained PPO agent + regression predictor.
2. Generate identical workload (fixed seed) for all schedulers.
3. Run FCFS, Round Robin, PPO on the same workload.
4. Collect metrics and save comparison results.
5. Generate and save comparison plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from config.settings import EVAL_NUM_TASKS, EVAL_WORKLOAD_SEED, RESULTS_DIR
from config.datacenter_factory import build_datacenter
from database.history_db import HistoryDB
from evaluation.metrics import format_comparison_table
from prediction.regression_predictor import RegressionPredictor
from rl.ppo_agent import PPOAgent
from scheduler.fcfs_scheduler import FCFSScheduler
from scheduler.intelligent_scheduler import IntelligentScheduler, build_state
from scheduler.round_robin_scheduler import RoundRobinScheduler
from simulation.simulator import EvalSimulator
from simulation.workload_generator import WorkloadGenerator
from visualization.plotter import Plotter


class Evaluator:
    """
    Runs a full three-way comparison: PPO vs FCFS vs Round Robin.

    Usage
    -----
    ev = Evaluator()
    results = ev.run()
    ev.save_results(results)
    ev.plot(results)
    """

    def __init__(
        self,
        n_tasks: int = EVAL_NUM_TASKS,
        seed: int = EVAL_WORKLOAD_SEED,
        db: Optional[HistoryDB] = None,
    ):
        self.n_tasks = n_tasks
        self.seed = seed
        self._db = db or HistoryDB()
        self._generator = WorkloadGenerator.for_evaluation(n_tasks=n_tasks, seed=seed)

    # ------------------------------------------------------------------ #
    # Main evaluation runner                                               #
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """Execute all three schedulers and return results dict."""
        print(f"\n{'='*60}")
        print(f"  EVALUATION  |  {self.n_tasks} tasks  |  seed={self.seed}")
        print(f"{'='*60}")

        # Generate one workload - reused for all schedulers
        base_tasks = self._generator.generate(noise=False)

        results = {}

        # --- FCFS ---
        print(">> Running FCFS...")
        results["FCFS"] = self._run_fcfs(base_tasks)

        # --- Round Robin ---
        print(">> Running Round Robin...")
        results["Round Robin"] = self._run_rr(base_tasks)

        # --- PPO ---
        print(">> Running PPO...")
        results["PPO"] = self._run_ppo(base_tasks)

        return results

    # ------------------------------------------------------------------ #
    # Individual scheduler runners                                         #
    # ------------------------------------------------------------------ #

    def _run_fcfs(self, base_tasks: list) -> dict:
        import copy
        tasks = copy.deepcopy(base_tasks)
        dc = build_datacenter()
        sched = FCFSScheduler(dc)
        sim = EvalSimulator("fcfs", self._db)
        return sim.run(tasks, sched.schedule)

    def _run_rr(self, base_tasks: list) -> dict:
        import copy
        tasks = copy.deepcopy(base_tasks)
        dc = build_datacenter()
        sched = RoundRobinScheduler(dc)
        sim = EvalSimulator("round_robin", self._db)
        return sim.run(tasks, sched.schedule)

    def _run_ppo(self, base_tasks: list) -> dict:
        import copy
        tasks = copy.deepcopy(base_tasks)
        dc = build_datacenter()
        db = self._db
        predictor = RegressionPredictor(db)
        predictor.load()
        agent = PPOAgent()
        agent.load()
        sched = IntelligentScheduler(dc, db, predictor, agent)

        from monitoring.monitor import VMMonitor
        monitor = VMMonitor(dc)

        def ppo_schedule(task):
            monitor.snapshot()
            state = build_state(task, monitor, predictor)
            action_idx = agent.select_greedy_action(state)
            from config.settings import VM_CONFIGS
            vm_id = [c["vm_id"] for c in VM_CONFIGS][action_idx]
            task.assigned_vm_id = vm_id
            return vm_id

        sim = EvalSimulator("ppo", db)
        return sim.run(tasks, ppo_schedule)

    # ------------------------------------------------------------------ #
    # Results persistence                                                  #
    # ------------------------------------------------------------------ #

    def save_results(self, results: dict) -> Path:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "comparison_results.json"
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[OK] Results saved -> {out}")

        # Print summary table
        df = format_comparison_table(results)
        print("\n" + df.to_string())
        return out

    def plot(self, results: dict) -> None:
        plotter = Plotter()
        plotter.plot_comparison(results)

    # ------------------------------------------------------------------ #
    # CLI entry point                                                      #
    # ------------------------------------------------------------------ #

    @classmethod
    def main(cls) -> None:
        ev = cls()
        results = ev.run()
        ev.save_results(results)
        ev.plot(results)


if __name__ == "__main__":
    Evaluator.main()
