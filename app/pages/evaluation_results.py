"""Page 3 — Evaluation Results."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import RESULTS_DIR, PLOTS_DIR


COLORS = {"PPO": "#2196F3", "FCFS": "#FF9800", "Round Robin": "#4CAF50"}


def _bar(schedulers, values, title, ylabel, fmt=".1f", suffix=""):
    fig = go.Figure()
    for s, v in zip(schedulers, values):
        fig.add_trace(go.Bar(
            name=s, x=[s], y=[v],
            marker_color=COLORS.get(s, "#9E9E9E"),
            text=[f"{v:{fmt}}{suffix}"],
            textposition="outside",
        ))
    fig.update_layout(
        title=title, yaxis_title=ylabel,
        showlegend=False, height=380,
        margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="#FAFAFA",
    )
    return fig


def render() -> None:
    st.markdown("# :material/bar_chart: Evaluation Results")
    st.caption(
        "Compare PPO against First-Come-First-Served and Round Robin "
        "on the same fixed workload (seed 42, 200 tasks)."
    )

    results_path = RESULTS_DIR / "comparison_results.json"

    # ------------------------------------------------------------------ #
    # Run evaluation on demand                                             #
    # ------------------------------------------------------------------ #
    col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
    with col1:
        if results_path.exists():
            import os
            from datetime import datetime
            mtime = os.path.getmtime(results_path)
            st.caption(
                f"Last run: {datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')}"
            )
    with col2:
        run_btn = st.button(
            "Run Evaluation",
            icon=":material/play_circle:",
            use_container_width=True,
            type="primary",
        )

    if run_btn:
        with st.spinner("Running FCFS, Round Robin, and PPO on 200-task workload…"):
            from evaluation.evaluator import Evaluator
            ev      = Evaluator()
            results = ev.run()
            ev.save_results(results)
            ev.plot(results)
        st.success("Evaluation complete!")
        st.rerun()

    # ------------------------------------------------------------------ #
    # Load + display results                                               #
    # ------------------------------------------------------------------ #
    if not results_path.exists():
        st.info(
            "No evaluation results yet. "
            "Click **Run Evaluation** to compare all three schedulers.",
        )
        return

    with open(results_path) as f:
        results = json.load(f)

    schedulers = list(results.keys())

    # ------------------------------------------------------------------ #
    # Summary table                                                        #
    # ------------------------------------------------------------------ #
    st.subheader("Summary Table")
    from evaluation.metrics import format_comparison_table
    df = format_comparison_table(results)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    styled = df.style.highlight_min(subset=numeric_cols, axis=0, color="#C8E6C9") \
        if numeric_cols else df.style
    st.dataframe(styled, use_container_width=True)

    # ------------------------------------------------------------------ #
    # Charts — 2×2 grid                                                    #
    # ------------------------------------------------------------------ #
    st.subheader("Comparison Charts")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            _bar(schedulers,
                 [results[s].get("makespan", 0) for s in schedulers],
                 "Makespan", "Seconds", ".1f", "s"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            _bar(schedulers,
                 [results[s].get("sla_violation_rate", 0) * 100 for s in schedulers],
                 "SLA Violation Rate", "%", ".1f", "%"),
            use_container_width=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            _bar(schedulers,
                 [results[s].get("avg_cpu_util", 0) * 100 for s in schedulers],
                 "Avg CPU Utilisation", "%", ".1f", "%"),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(
            _bar(schedulers,
                 [results[s].get("total_energy_j", 0) / 1000 for s in schedulers],
                 "Total Energy Consumed", "kJ", ".1f", " kJ"),
            use_container_width=True,
        )

    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(
            _bar(schedulers,
                 [results[s].get("avg_exec_time", 0) for s in schedulers],
                 "Avg Task Execution Time", "Seconds", ".2f", "s"),
            use_container_width=True,
        )
    with c6:
        st.plotly_chart(
            _bar(schedulers,
                 [results[s].get("total_reward", 0) for s in schedulers],
                 "Total Reward (PPO metric)", "Reward", ".1f"),
            use_container_width=True,
        )

    # ------------------------------------------------------------------ #
    # Saved plot previews                                                  #
    # ------------------------------------------------------------------ #
    plot_files = sorted(PLOTS_DIR.glob("*.png")) if PLOTS_DIR.exists() else []
    if plot_files:
        st.subheader("Saved Plots")
        cols = st.columns(min(len(plot_files), 2))
        for i, pf in enumerate(plot_files):
            with cols[i % 2]:
                st.image(str(pf), caption=pf.stem.replace("_", " ").title(),
                         use_container_width=True)
