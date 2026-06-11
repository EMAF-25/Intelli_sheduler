"""
Evaluation metrics helpers.

Provides:
  - MetricsCollector: accumulates per-task metrics during a run
  - compute_summary: convert raw task list → summary dict
  - format_comparison_table: build pandas DataFrame for the dashboard
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from models.task import Task


METRIC_KEYS = [
    "makespan",
    "avg_exec_time",
    "sla_violation_rate",
    "avg_cpu_util",
    "avg_ram_util",
    "total_energy_j",
    "total_reward",
    "num_tasks",
]


def compute_summary(tasks: List[Task], env_metrics: dict, total_reward: float) -> dict:
    """Merge per-task stats with environment-level metrics."""
    n = len(tasks)
    summary = dict(env_metrics)
    summary["total_reward"] = round(total_reward, 4)
    summary["num_tasks"] = n
    return summary


def format_comparison_table(results: Dict[str, dict]) -> pd.DataFrame:
    """
    Build a comparison DataFrame.

    Parameters
    ----------
    results : {scheduler_name: metrics_dict, ...}

    Returns
    -------
    pd.DataFrame with schedulers as columns and metrics as rows.
    """
    rows = []
    for scheduler, metrics in results.items():
        row = {"Scheduler": scheduler}
        row["Makespan (s)"] = metrics.get("makespan", 0.0)
        row["Avg Exec Time (s)"] = metrics.get("avg_exec_time", 0.0)
        row["SLA Violation Rate"] = f"{metrics.get('sla_violation_rate', 0.0):.2%}"
        row["Avg CPU Util"] = f"{metrics.get('avg_cpu_util', 0.0):.1%}"
        row["Avg RAM Util"] = f"{metrics.get('avg_ram_util', 0.0):.1%}"
        row["Total Energy (kJ)"] = round(metrics.get("total_energy_j", 0.0) / 1000.0, 2)
        row["Total Reward"] = metrics.get("total_reward", 0.0)
        row["Tasks Completed"] = metrics.get("num_tasks", 0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Scheduler")
