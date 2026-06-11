"""
Plotter — generates and saves all comparison charts.

Saves PNG files to outputs/plots/.
Also provides Plotly figures for the Streamlit dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")   # headless backend — no GUI window
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from config.settings import PLOTS_DIR


SCHEDULER_COLORS = {
    "PPO": "#2196F3",
    "FCFS": "#FF9800",
    "Round Robin": "#4CAF50",
    # lowercase variants (from DB)
    "ppo": "#2196F3",
    "fcfs": "#FF9800",
    "round_robin": "#4CAF50",
}

_LABEL_MAP = {"ppo": "PPO", "fcfs": "FCFS", "round_robin": "Round Robin"}


def _label(s: str) -> str:
    return _LABEL_MAP.get(s, s)


class Plotter:
    def __init__(self, output_dir: Optional[Path] = None):
        self._dir = Path(output_dir or PLOTS_DIR)
        self._dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Training plots                                                       #
    # ------------------------------------------------------------------ #

    def plot_reward_curve(
        self,
        rewards: List[float],
        window: int = 20,
        save: bool = True,
    ) -> plt.Figure:
        """PPO reward vs episode with rolling average."""
        fig, ax = plt.subplots(figsize=(10, 5))
        episodes = list(range(1, len(rewards) + 1))
        ax.plot(episodes, rewards, alpha=0.3, color=SCHEDULER_COLORS["PPO"], label="Raw reward")

        if len(rewards) >= window:
            rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(
                list(range(window, len(rewards) + 1)), rolling,
                color=SCHEDULER_COLORS["PPO"], linewidth=2,
                label=f"Rolling avg ({window} ep)",
            )

        ax.set_title("PPO Training — Reward vs Episode", fontsize=14, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Mean Reward")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()

        if save:
            p = self._dir / "ppo_reward_curve.png"
            fig.savefig(p, dpi=150)
            print(f"  Saved -> {p}")
        return fig

    # ------------------------------------------------------------------ #
    # Comparison plots                                                     #
    # ------------------------------------------------------------------ #

    def plot_comparison(self, results: Dict[str, dict], save: bool = True) -> None:
        """Generate all four comparison bar charts."""
        self.plot_sla_comparison(results, save)
        self.plot_utilization_comparison(results, save)
        self.plot_makespan_comparison(results, save)
        self.plot_energy_comparison(results, save)

    def plot_sla_comparison(
        self,
        results: Dict[str, dict],
        save: bool = True,
    ) -> plt.Figure:
        schedulers = [_label(s) for s in results]
        values = [results[s].get("sla_violation_rate", 0.0) * 100 for s in results]
        colors = [SCHEDULER_COLORS.get(s, "#999") for s in results]

        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(schedulers, values, color=colors, edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=11)
        ax.set_title("SLA Violation Rate Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("SLA Violation Rate (%)")
        ax.set_ylim(0, max(values) * 1.25 + 1)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        if save:
            p = self._dir / "sla_violation_comparison.png"
            fig.savefig(p, dpi=150); print(f"  Saved -> {p}")
        return fig

    def plot_utilization_comparison(
        self,
        results: Dict[str, dict],
        save: bool = True,
    ) -> plt.Figure:
        schedulers = [_label(s) for s in results]
        cpu_vals = [results[s].get("avg_cpu_util", 0.0) * 100 for s in results]
        ram_vals = [results[s].get("avg_ram_util", 0.0) * 100 for s in results]
        x = np.arange(len(schedulers))
        w = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        b1 = ax.bar(x - w/2, cpu_vals, w, label="CPU Util", color="#2196F3", alpha=0.85)
        b2 = ax.bar(x + w/2, ram_vals, w, label="RAM Util", color="#9C27B0", alpha=0.85)
        ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9)
        ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(schedulers)
        ax.set_title("Average VM Utilisation Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("Utilisation (%)")
        ax.set_ylim(0, 110)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        if save:
            p = self._dir / "vm_utilization_comparison.png"
            fig.savefig(p, dpi=150); print(f"  Saved -> {p}")
        return fig

    def plot_makespan_comparison(
        self,
        results: Dict[str, dict],
        save: bool = True,
    ) -> plt.Figure:
        schedulers = [_label(s) for s in results]
        values = [results[s].get("makespan", 0.0) for s in results]
        colors = [SCHEDULER_COLORS.get(s, "#999") for s in results]

        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(schedulers, values, color=colors, edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt="%.1f s", padding=3, fontsize=11)
        ax.set_title("Makespan Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("Makespan (seconds)")
        ax.set_ylim(0, max(values) * 1.25 + 1)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        if save:
            p = self._dir / "makespan_comparison.png"
            fig.savefig(p, dpi=150); print(f"  Saved -> {p}")
        return fig

    def plot_energy_comparison(
        self,
        results: Dict[str, dict],
        save: bool = True,
    ) -> plt.Figure:
        schedulers = [_label(s) for s in results]
        values = [results[s].get("total_energy_j", 0.0) / 1000.0 for s in results]  # kJ
        colors = [SCHEDULER_COLORS.get(s, "#999") for s in results]

        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(schedulers, values, color=colors, edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt="%.1f kJ", padding=3, fontsize=11)
        ax.set_title("Total Energy Consumption Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("Energy (kJ)")
        ax.set_ylim(0, max(values) * 1.25 + 1)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        if save:
            p = self._dir / "energy_comparison.png"
            fig.savefig(p, dpi=150); print(f"  Saved -> {p}")
        return fig
