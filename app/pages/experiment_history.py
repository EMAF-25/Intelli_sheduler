"""Page 4 — Experiment History."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import MODELS_DIR, RESULTS_DIR, PLOTS_DIR
from database.history_db import HistoryDB


_SCHED_COLORS = {"ppo": "#2196F3", "fcfs": "#FF9800", "round_robin": "#4CAF50"}


def render() -> None:
    st.markdown("# :material/history: Experiment History")
    st.caption("Full execution log, reward distributions, and saved model artefacts.")

    db = HistoryDB()

    # ------------------------------------------------------------------ #
    # Database summary KPIs                                                #
    # ------------------------------------------------------------------ #
    total  = db.count()
    ppo_n  = db.count("ppo")
    fcfs_n = db.count("fcfs")
    rr_n   = db.count("round_robin")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(":material/database: Total Records",    f"{total:,}")
    m2.metric(":material/smart_toy: PPO Records",     f"{ppo_n:,}")
    m3.metric(":material/queue: FCFS Records",        f"{fcfs_n:,}")
    m4.metric(":material/refresh: Round Robin Recs",  f"{rr_n:,}")

    # ------------------------------------------------------------------ #
    # Execution history table                                              #
    # ------------------------------------------------------------------ #
    st.subheader("Execution History")

    scheduler_filter = st.multiselect(
        "Filter by scheduler",
        ["ppo", "fcfs", "round_robin"],
        default=["ppo", "fcfs", "round_robin"],
    )

    df_all = db.fetch_all()
    if df_all.empty:
        st.info(
            "No execution history yet. "
            "Run training or evaluation first."
        )
        return

    df_show = (
        df_all[df_all["scheduler"].isin(scheduler_filter)]
        if scheduler_filter else df_all
    )
    df_show = df_show.sort_values("timestamp", ascending=False).head(500)

    st.dataframe(
        df_show[["task_type", "vm_id", "exec_time_s", "energy_j",
                 "cpu_util", "ram_util", "sla_violated", "reward",
                 "scheduler", "timestamp"]],
        use_container_width=True,
    )

    # ------------------------------------------------------------------ #
    # Charts                                                               #
    # ------------------------------------------------------------------ #
    st.subheader("Reward Distribution by Scheduler")
    reward_range = df_show["reward"].max() - df_show["reward"].min()
    if reward_range > 0.01:
        fig_rew = px.box(
            df_show, x="scheduler", y="reward", color="scheduler",
            color_discrete_map=_SCHED_COLORS,
            labels={"reward": "Reward", "scheduler": "Scheduler"},
        )
        fig_rew.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_rew, use_container_width=True)
    else:
        st.caption(
            "Reward data is uniform (likely imported CSV rows with reward=0). "
            "This chart populates after training runs."
        )

    st.subheader("Execution Time by Task Type")
    fig_exec = px.box(
        df_show, x="task_type", y="exec_time_s", color="task_type",
        labels={"exec_time_s": "Exec Time (s)", "task_type": "Task Type"},
    )
    fig_exec.update_layout(height=380, showlegend=False,
                           xaxis_tickangle=-30)
    st.plotly_chart(fig_exec, use_container_width=True)

    st.subheader("SLA Violations by Task Type & Scheduler")
    sla_df = (
        df_show.groupby(["task_type", "scheduler"])["sla_violated"]
        .mean()
        .reset_index()
    )
    sla_df["sla_violated"] *= 100
    if not sla_df.empty:
        fig_sla = px.bar(
            sla_df, x="task_type", y="sla_violated", color="scheduler",
            barmode="group",
            color_discrete_map=_SCHED_COLORS,
            labels={"sla_violated": "SLA Violation (%)", "task_type": "Task Type"},
        )
        fig_sla.update_layout(height=400, xaxis_tickangle=-30)
        st.plotly_chart(fig_sla, use_container_width=True)

    st.subheader("VM Utilisation Heatmap")
    heat_df = (
        df_show.groupby(["vm_id", "task_type"])[["cpu_util", "ram_util"]]
        .mean()
        .reset_index()
    )
    if not heat_df.empty:
        pivot = heat_df.pivot(index="vm_id", columns="task_type", values="cpu_util").fillna(0)
        fig_heat = px.imshow(
            pivot * 100,
            color_continuous_scale="Blues",
            labels=dict(color="Avg CPU %"),
            title="Avg CPU % by VM and Task Type",
            aspect="auto",
        )
        fig_heat.update_layout(height=320)
        st.plotly_chart(fig_heat, use_container_width=True)

    # ------------------------------------------------------------------ #
    # Saved artefacts                                                      #
    # ------------------------------------------------------------------ #
    with st.expander(":material/folder_open: Saved Models & Results"):
        st.markdown("**Model Files**")
        model_files = sorted(MODELS_DIR.glob("*")) if MODELS_DIR.exists() else []
        if model_files:
            for mf in model_files:
                size_kb = mf.stat().st_size / 1024
                st.markdown(
                    f":material/save: `{mf.name}` — {size_kb:.1f} KB"
                )
        else:
            st.caption("No saved models.")

        st.markdown("**Result Files**")
        result_files = sorted(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.exists() else []
        if result_files:
            for rf in result_files:
                with st.expander(rf.name):
                    with open(rf) as f:
                        st.json(json.load(f))
        else:
            st.caption("No saved results.")

    # ------------------------------------------------------------------ #
    # Maintenance                                                          #
    # ------------------------------------------------------------------ #
    with st.expander(":material/warning: Database Maintenance"):
        st.caption(
            "Clearing records removes training/evaluation history from the SQLite database. "
            "Model checkpoint files are not affected."
        )
        col1, col2 = st.columns(2)
        with col1:
            sched_del = st.selectbox(
                "Clear records for",
                ["all", "ppo", "fcfs", "round_robin"],
            )
        with col2:
            st.write("")
            st.write("")
            if st.button(
                "Clear Records",
                icon=":material/delete:",
                type="secondary",
            ):
                db.clear(scheduler=None if sched_del == "all" else sched_del)
                st.success(f"Cleared {sched_del} records.")
                st.rerun()
