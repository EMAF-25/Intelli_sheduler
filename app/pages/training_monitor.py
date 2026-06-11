"""Page 1 — Training Monitor."""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PPO_TOTAL_EPISODES, SIMULATION_TASKS_PER_EPISODE, RESULTS_DIR, MODELS_DIR


def render() -> None:
    st.markdown("# :material/model_training: Training Monitor")
    st.caption("Train the PPO agent and watch learning progress in real-time.")

    # ------------------------------------------------------------------ #
    # Session state                                                        #
    # ------------------------------------------------------------------ #
    if "training_running" not in st.session_state:
        st.session_state.training_running = False
    if "metrics_history" not in st.session_state:
        st.session_state.metrics_history = []

    # Reload reward history from DB when idle so CLI-trained runs show up.
    if not st.session_state.training_running:
        try:
            from database.history_db import HistoryDB
            _recs = HistoryDB().fetch_all(scheduler="ppo")
            if not _recs.empty and len(_recs) >= SIMULATION_TASKS_PER_EPISODE:
                raw    = _recs["reward"].tolist()
                ep_sz  = SIMULATION_TASKS_PER_EPISODE
                n_ep   = len(raw) // ep_sz
                st.session_state.reward_history = [
                    float(np.mean(raw[i * ep_sz:(i + 1) * ep_sz]))
                    for i in range(n_ep)
                ]
            else:
                st.session_state.reward_history = []
        except Exception:
            st.session_state.reward_history = []

    # ------------------------------------------------------------------ #
    # Controls                                                             #
    # ------------------------------------------------------------------ #
    col1, col2, col3 = st.columns(3, vertical_alignment="bottom")
    with col1:
        total_ep = st.number_input(
            "Total Episodes", 50, 5000,
            value=PPO_TOTAL_EPISODES, step=50,
        )
    with col2:
        tasks_ep = st.number_input(
            "Tasks / Episode", 5, 200,
            value=SIMULATION_TASKS_PER_EPISODE, step=5,
        )
    with col3:
        start_btn = st.button(
            "Start Training",
            icon=":material/play_circle:",
            use_container_width=True,
            type="primary",
            disabled=st.session_state.training_running,
        )

    # ------------------------------------------------------------------ #
    # Training thread                                                      #
    # ------------------------------------------------------------------ #
    if start_btn and not st.session_state.training_running:
        st.session_state.training_running = True
        st.session_state.reward_history   = []
        st.session_state.metrics_history  = []

        def _train():
            from simulation.simulator import TrainingSimulator

            def cb(ep, avg_r, metrics):
                st.session_state.reward_history.append(avg_r)
                st.session_state.metrics_history.append(metrics)

            TrainingSimulator(
                total_episodes=int(total_ep),
                tasks_per_episode=int(tasks_ep),
                callback=cb,
            ).run()
            st.session_state.training_running = False

        threading.Thread(target=_train, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Live status banner                                                   #
    # ------------------------------------------------------------------ #
    if st.session_state.training_running:
        st.info(
            ":material/hourglass_top: Training in progress — "
            "dashboard auto-refreshes every 3 seconds.",
            icon=None,
        )
        time.sleep(3)
        st.rerun()

    # ------------------------------------------------------------------ #
    # KPI + charts                                                         #
    # ------------------------------------------------------------------ #
    rewards      = st.session_state.reward_history
    metrics_list = st.session_state.metrics_history

    if rewards:
        ep_now  = len(rewards)
        latest  = rewards[-1]
        avg_r   = sum(rewards) / ep_now
        best_r  = max(rewards)
        best_ep = rewards.index(best_r) + 1

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Episodes",       f"{ep_now} / {int(total_ep)}")
        m2.metric("Latest Reward",  f"{latest:+.3f}")
        m3.metric("Average Reward", f"{avg_r:+.3f}")
        m4.metric("Best Reward",    f"{best_r:+.3f}")
        m5.metric("Best at Ep",     best_ep)

        # Reward curve
        st.subheader("Reward Curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=rewards, mode="lines", name="Per-episode",
            line=dict(color="#2196F3", width=1), opacity=0.35,
        ))
        if ep_now >= 20:
            roll = pd.Series(rewards).rolling(20, min_periods=5).mean().tolist()
            fig.add_trace(go.Scatter(
                y=roll, mode="lines", name="Rolling avg (20)",
                line=dict(color="#2196F3", width=2.5),
            ))
        # Best reward marker
        fig.add_hline(
            y=best_r, line_dash="dot",
            line_color="#4CAF50", opacity=0.6,
            annotation_text=f"Best: {best_r:+.3f}",
            annotation_position="right",
        )
        fig.update_layout(
            xaxis_title="Episode", yaxis_title="Mean Reward",
            height=380, margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation="h", y=1.05),
        )
        st.plotly_chart(fig, use_container_width=True)

        # SLA violation over time
        if metrics_list:
            df = pd.DataFrame(metrics_list)
            if "sla_violation_rate" in df.columns:
                st.subheader("SLA Violation Rate per Episode")
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    y=df["sla_violation_rate"] * 100, mode="lines",
                    line=dict(color="#FF5722", width=1.5), name="SLA %",
                ))
                fig2.add_hline(y=0, line_dash="dot", line_color="#4CAF50",
                               opacity=0.5, annotation_text="Target: 0%",
                               annotation_position="right")
                fig2.update_layout(
                    xaxis_title="Episode", yaxis_title="Violation %",
                    height=280, margin=dict(l=40, r=20, t=20, b=40),
                )
                st.plotly_chart(fig2, use_container_width=True)

            if "avg_cpu_util" in df.columns:
                st.subheader("Avg CPU & RAM Utilisation per Episode")
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(
                    y=df["avg_cpu_util"] * 100, mode="lines",
                    name="CPU %", line=dict(color="#9C27B0", width=1.5),
                ))
                fig3.add_trace(go.Scatter(
                    y=df["avg_ram_util"] * 100, mode="lines",
                    name="RAM %", line=dict(color="#009688", width=1.5),
                ))
                fig3.update_layout(
                    xaxis_title="Episode", yaxis_title="Utilisation %",
                    height=260, margin=dict(l=40, r=20, t=20, b=40),
                    legend=dict(orientation="h", y=1.05),
                )
                st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info(
            "No training data yet. Click **Start Training** above to begin, "
            "or run `py retrain_ppo.py` from the terminal. "
            "A trained checkpoint is loaded automatically if one exists.",
        )

    # ------------------------------------------------------------------ #
    # Saved model info                                                     #
    # ------------------------------------------------------------------ #
    with st.expander(":material/folder_open: Saved Model Info"):
        ppo_path  = MODELS_DIR / "ppo_agent.pt"
        best_path = MODELS_DIR / "ppo_agent_best.pt"
        reg_path  = MODELS_DIR / "regression_predictor.joblib"
        for path, label in [
            (ppo_path,  "PPO checkpoint (active)"),
            (best_path, "PPO checkpoint (best)"),
            (reg_path,  "Regression predictor"),
        ]:
            icon = ":material/check_circle:" if path.exists() else ":material/cancel:"
            size = f" — {path.stat().st_size / 1024:.1f} KB" if path.exists() else ""
            st.markdown(f"{icon} **{label}** — `{path.name}`{size}")
