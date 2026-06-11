"""IntelliScheduler — Dashboard entry point."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

st.set_page_config(
    page_title="IntelliScheduler",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — tighten sidebar padding, style nav header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
        .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: branding header + system status (shown on all pages)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## :material/hub: IntelliScheduler")
    st.caption("Hybrid PPO · Regression-Assisted · 4 VMs · 9 Task Types")
    st.divider()

# ---------------------------------------------------------------------------
# Page callables
# ---------------------------------------------------------------------------

def _training():
    from app.pages.training_monitor import render
    render()

def _simulation():
    from app.pages.live_simulation import render
    render()

def _evaluation():
    from app.pages.evaluation_results import render
    render()

def _history():
    from app.pages.experiment_history import render
    render()

# ---------------------------------------------------------------------------
# Navigation — Material icons, sidebar position
# ---------------------------------------------------------------------------
pg = st.navigation(
    [
        st.Page(_training,   title="Training Monitor",   icon=":material/model_training:"),
        st.Page(_simulation, title="Live Simulation",    icon=":material/bolt:"),
        st.Page(_evaluation, title="Evaluation Results", icon=":material/bar_chart:"),
        st.Page(_history,    title="Experiment History", icon=":material/history:"),
    ],
)

# ---------------------------------------------------------------------------
# Sidebar footer — live system status (always visible)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.markdown("**System Status**")
    try:
        from config.settings import MODELS_DIR
        from pathlib import Path
        ppo_ok  = (MODELS_DIR / "ppo_agent.pt").exists()
        reg_ok  = (MODELS_DIR / "regression_predictor.joblib").exists()
        st.markdown(
            f":material/{'check_circle' if ppo_ok else 'cancel'}: PPO model "
            f"{'loaded' if ppo_ok else 'not found'}"
        )
        st.markdown(
            f":material/{'check_circle' if reg_ok else 'cancel'}: Regression model "
            f"{'loaded' if reg_ok else 'not found'}"
        )
    except Exception:
        st.caption("Status unavailable")

    try:
        from database.history_db import HistoryDB
        n = HistoryDB().count()
        st.markdown(f":material/database: {n:,} training records")
    except Exception:
        pass

    st.caption("Phases 1–10 complete")

pg.run()
