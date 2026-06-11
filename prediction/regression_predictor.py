"""
Regression Predictor (Phase 4).

Trains three sklearn models on execution history to predict — for every
(task, VM) pair — before the PPO agent makes its scheduling decision:

  1. Execution time (seconds)          — GradientBoostingRegressor
  2. Energy consumption (Joules)       — GradientBoostingRegressor
  3. SLA violation risk (probability)  — GradientBoostingClassifier

The PPO state vector is then enriched with these predictions, giving the
agent forward-looking information it cannot derive from raw VM states alone.

The predictor does NOT choose the VM.  It only predicts outcomes.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor

from config.settings import (
    REGRESSION_MIN_SAMPLES,
    MODELS_DIR,
    VM_CONFIGS,
)
from database.history_db import HistoryDB
from models.task import TaskType, all_task_types
from models.vm import VMState


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TASK_TYPES = all_task_types()
_VM_IDS = [cfg["vm_id"] for cfg in VM_CONFIGS]

_TASK_ENCODER = LabelEncoder().fit(_TASK_TYPES)
_VM_ENCODER = LabelEncoder().fit(_VM_IDS)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_features(
    task_type: str,
    vm_id: str,
    cpu_util: float,
    ram_util: float,
    queue_length: int,
) -> np.ndarray:
    """
    Build a single feature row for one (task, VM) pair.

    Features
    --------
    task_type_enc   : int     label-encoded task type
    vm_id_enc       : int     label-encoded VM id
    cpu_util        : float   current CPU utilization [0,1]
    ram_util        : float   current RAM utilization [0,1]
    queue_length    : int     tasks waiting in VM queue
    vm_vcpu         : int     VM capacity indicator
    vm_ram_gb       : float   VM capacity indicator
    """
    task_enc = int(_TASK_ENCODER.transform([task_type])[0])
    vm_enc = int(_VM_ENCODER.transform([vm_id])[0])

    # Lookup static VM capacity
    vm_cfg = next((c for c in VM_CONFIGS if c["vm_id"] == vm_id), VM_CONFIGS[0])
    vcpu = vm_cfg["vcpu"]
    ram_gb = vm_cfg["ram_gb"]

    return np.array([
        task_enc,
        vm_enc,
        cpu_util,
        ram_util,
        float(queue_length),
        float(vcpu),
        float(ram_gb),
    ], dtype=np.float32)


def build_features_batch(rows: List[dict]) -> np.ndarray:
    """Build feature matrix from a list of dicts (each has task/vm fields)."""
    return np.vstack([
        build_features(
            r["task_type"], r["vm_id"],
            r["cpu_util"], r["ram_util"], r["queue_length"]
        )
        for r in rows
    ])


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class RegressionPredictor:
    """
    Wraps three separate sklearn pipelines.

    State
    -----
    is_trained : bool   True once fit() has been called with enough data.
    """

    _MODEL_FILE = MODELS_DIR / "regression_predictor.joblib"

    def __init__(self, db: Optional[HistoryDB] = None):
        self._db = db
        self.is_trained: bool = False
        self._sla_trained: bool = False

        # Three pipelines
        self._pipe_time = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                subsample=0.8, random_state=42,
            )),
        ])
        self._pipe_energy = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                subsample=0.8, random_state=42,
            )),
        ])
        self._pipe_sla = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                subsample=0.8, random_state=42,
            )),
        ])

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def fit(self, df: Optional[pd.DataFrame] = None) -> bool:
        """
        Train all three models.

        Parameters
        ----------
        df : DataFrame | None
            If None, fetches from the attached HistoryDB.
            Columns required: task_type, vm_id, cpu_util, ram_util,
                              queue_length, exec_time_s, energy_j, sla_violated.

        Returns
        -------
        bool : True if training succeeded, False if too few samples.
        """
        if df is None:
            if self._db is None:
                raise RuntimeError("No DataFrame and no HistoryDB attached.")
            df = self._db.fetch_for_regression(min_rows=REGRESSION_MIN_SAMPLES)

        if df is None or len(df) < REGRESSION_MIN_SAMPLES:
            return False

        X = build_features_batch(df.to_dict("records"))
        y_time = df["exec_time_s"].values.astype(np.float32)
        y_energy = df["energy_j"].values.astype(np.float32)
        y_sla = df["sla_violated"].values.astype(int)

        self._pipe_time.fit(X, y_time)
        self._pipe_energy.fit(X, y_energy)

        # Classifier requires at least 2 classes; skip if only one class present
        if len(np.unique(y_sla)) >= 2:
            self._pipe_sla.fit(X, y_sla)
            self._sla_trained = True
        else:
            self._sla_trained = False

        self.is_trained = True
        return True

    # ------------------------------------------------------------------ #
    # Prediction                                                           #
    # ------------------------------------------------------------------ #

    def predict_one(
        self,
        task_type: str,
        vm_id: str,
        cpu_util: float,
        ram_util: float,
        queue_length: int,
    ) -> Tuple[float, float, float]:
        """
        Predict outcomes for a single (task, VM) pair.

        Returns
        -------
        (exec_time_s, energy_j, sla_risk)
            sla_risk is the probability of violation [0.0, 1.0].
            Falls back to heuristic estimates when not trained.
        """
        if not self.is_trained:
            return self._heuristic(task_type, vm_id, cpu_util, ram_util, queue_length)

        x = build_features(task_type, vm_id, cpu_util, ram_util, queue_length).reshape(1, -1)
        t_hat = float(self._pipe_time.predict(x)[0])
        e_hat = float(self._pipe_energy.predict(x)[0])
        if self._sla_trained:
            sla_proba = float(self._pipe_sla.predict_proba(x)[0][1])
        else:
            # Heuristic: estimate SLA risk from CPU load and queue depth
            sla_proba = min(cpu_util * 0.3 + queue_length * 0.05, 1.0)
        return max(0.1, t_hat), max(0.0, e_hat), min(max(0.0, sla_proba), 1.0)

    def predict_all_vms(
        self,
        task_type: str,
        vm_states: Dict[str, VMState],
    ) -> Dict[str, Tuple[float, float, float]]:
        """
        Predict outcomes for task → every VM.  Returns dict keyed by vm_id.
        This is what gets injected into the PPO state vector.
        """
        results: Dict[str, Tuple[float, float, float]] = {}
        for vm_id, state in vm_states.items():
            results[vm_id] = self.predict_one(
                task_type=task_type,
                vm_id=vm_id,
                cpu_util=state.cpu_utilization,
                ram_util=state.ram_utilization,
                queue_length=state.queue_length,
            )
        return results

    # ------------------------------------------------------------------ #
    # Heuristics (used before enough history is available)                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _heuristic(
        task_type: str,
        vm_id: str,
        cpu_util: float,
        ram_util: float,
        queue_length: int,
    ) -> Tuple[float, float, float]:
        """
        Physics-based heuristic estimates for cold-start.

        Execution time scales with current load:
            t = base_runtime / (1 - 0.8 * avg_util)
        Energy:
            E = t * power_max * avg_util
        SLA risk increases with load and queue.
        """
        from models.task import get_task_profile, TaskType as TT
        from config.settings import SLA_MAX_EXECUTION_TIME

        try:
            tt = TT(task_type)
            profile = get_task_profile(tt)
        except ValueError:
            return (60.0, 1000.0, 0.5)

        avg_util = (cpu_util + ram_util) / 2.0
        slowdown = 1.0 / max(0.05, 1.0 - 0.8 * avg_util)
        base_t = profile["base_runtime_s"]
        queue_delay = queue_length * base_t * 0.1
        t_hat = (base_t * slowdown) + queue_delay

        vm_cfg = next((c for c in VM_CONFIGS if c["vm_id"] == vm_id), VM_CONFIGS[0])
        e_hat = t_hat * vm_cfg["power_max_w"] * max(0.1, cpu_util)

        deadline = SLA_MAX_EXECUTION_TIME.get(task_type, base_t * 2)
        sla_risk = min(1.0, t_hat / deadline)

        return (t_hat, e_hat, sla_risk)

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, path: Optional[Path] = None) -> None:
        p = Path(path or self._MODEL_FILE)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "pipe_time": self._pipe_time,
            "pipe_energy": self._pipe_energy,
            "pipe_sla": self._pipe_sla,
            "is_trained": self.is_trained,
            "sla_trained": self._sla_trained,
        }, p)

    def load(self, path: Optional[Path] = None) -> bool:
        p = Path(path or self._MODEL_FILE)
        if not p.exists():
            return False
        state = joblib.load(p)
        self._pipe_time = state["pipe_time"]
        self._pipe_energy = state["pipe_energy"]
        self._pipe_sla = state["pipe_sla"]
        self.is_trained = state.get("is_trained", True)
        self._sla_trained = state.get("sla_trained", self.is_trained)
        return True

    def __repr__(self) -> str:
        return f"RegressionPredictor(trained={self.is_trained})"
