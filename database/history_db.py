"""
History Database — SQLite-backed execution log.

Stores every completed task execution.  Feeds both:
  • Regression predictor  (feature/target pairs)
  • PPO experience replay (state/action/reward tuples)

Schema
------
executions table:
  id, task_type, vm_id, cpu_util, ram_util, queue_length,
  exec_time_s, energy_j, sla_violated, reward, timestamp, scheduler

"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, List, Optional

import pandas as pd

from config.settings import DATABASE_PATH


# ---------------------------------------------------------------------------
# Table DDL
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS executions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type     TEXT    NOT NULL,
    vm_id         TEXT    NOT NULL,
    cpu_util      REAL    NOT NULL,
    ram_util      REAL    NOT NULL,
    queue_length  INTEGER NOT NULL,
    exec_time_s   REAL    NOT NULL,
    energy_j      REAL    NOT NULL,
    sla_violated  INTEGER NOT NULL,   -- 0 or 1
    reward        REAL    NOT NULL,
    scheduler     TEXT    NOT NULL DEFAULT 'ppo',
    timestamp     REAL    NOT NULL    -- simulation clock, not wall-clock
);

CREATE INDEX IF NOT EXISTS idx_task_type ON executions (task_type);
CREATE INDEX IF NOT EXISTS idx_vm_id     ON executions (vm_id);
CREATE INDEX IF NOT EXISTS idx_scheduler ON executions (scheduler);
"""


# ---------------------------------------------------------------------------
# DB helper
# ---------------------------------------------------------------------------

class HistoryDB:
    """
    Thin SQLite wrapper for execution history.

    All writes are single-row inserts; reads return pandas DataFrames
    so the regression predictor can consume them directly.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self._path = Path(db_path or DATABASE_PATH)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------ #
    # Initialisation                                                       #
    # ------------------------------------------------------------------ #

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_DDL)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ #
    # Write                                                                #
    # ------------------------------------------------------------------ #

    def record(
        self,
        task_type: str,
        vm_id: str,
        cpu_util: float,
        ram_util: float,
        queue_length: int,
        exec_time_s: float,
        energy_j: float,
        sla_violated: bool,
        reward: float,
        timestamp: float,
        scheduler: str = "ppo",
    ) -> None:
        sql = """
            INSERT INTO executions
            (task_type, vm_id, cpu_util, ram_util, queue_length,
             exec_time_s, energy_j, sla_violated, reward, scheduler, timestamp)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """
        with self._connect() as conn:
            conn.execute(sql, (
                task_type, vm_id,
                round(cpu_util, 4), round(ram_util, 4), queue_length,
                round(exec_time_s, 4), round(energy_j, 2),
                int(sla_violated), round(reward, 4),
                scheduler, round(timestamp, 2),
            ))

    def record_from_task(self, task, vm_state, reward: float,
                         scheduler: str = "ppo") -> None:
        """Convenience: record directly from Task + VMState objects."""
        self.record(
            task_type=task.task_type.value,
            vm_id=task.assigned_vm_id or "",
            cpu_util=vm_state.cpu_utilization,
            ram_util=vm_state.ram_utilization,
            queue_length=vm_state.queue_length,
            exec_time_s=task.actual_runtime_s or 0.0,
            energy_j=task.energy_consumed_j or 0.0,
            sla_violated=task.sla_violated,
            reward=reward,
            timestamp=task.finish_time or 0.0,
            scheduler=scheduler,
        )

    # ------------------------------------------------------------------ #
    # Read                                                                 #
    # ------------------------------------------------------------------ #

    def fetch_all(self, scheduler: Optional[str] = None) -> pd.DataFrame:
        """Return all records (optionally filtered by scheduler)."""
        sql = "SELECT * FROM executions"
        params: tuple = ()
        if scheduler:
            sql += " WHERE scheduler = ?"
            params = (scheduler,)
        with self._connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        return df

    def fetch_for_regression(self, min_rows: int = 0) -> pd.DataFrame:
        """
        Return rows suitable for regression training.
        Features: task_type (encoded), vm_id (encoded), cpu_util,
                  ram_util, queue_length.
        Targets: exec_time_s, energy_j, sla_violated.
        """
        df = self.fetch_all()
        if len(df) < min_rows:
            return pd.DataFrame()
        return df[[
            "task_type", "vm_id",
            "cpu_util", "ram_util", "queue_length",
            "exec_time_s", "energy_j", "sla_violated",
        ]]

    def count(self, scheduler: Optional[str] = None) -> int:
        sql = "SELECT COUNT(*) FROM executions"
        params: tuple = ()
        if scheduler:
            sql += " WHERE scheduler = ?"
            params = (scheduler,)
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return row[0]

    def fetch_metrics_summary(self) -> pd.DataFrame:
        """Aggregate metrics per scheduler for the evaluation page."""
        sql = """
            SELECT
                scheduler,
                COUNT(*)                    AS total_tasks,
                AVG(exec_time_s)            AS avg_exec_time,
                SUM(energy_j)               AS total_energy_j,
                AVG(cpu_util)               AS avg_cpu_util,
                AVG(ram_util)               AS avg_ram_util,
                SUM(sla_violated) * 1.0 /
                    COUNT(*)                AS sla_violation_rate,
                AVG(reward)                 AS avg_reward
            FROM executions
            GROUP BY scheduler
        """
        with self._connect() as conn:
            df = pd.read_sql_query(sql, conn)
        return df

    # ------------------------------------------------------------------ #
    # Maintenance                                                          #
    # ------------------------------------------------------------------ #

    def clear(self, scheduler: Optional[str] = None) -> None:
        """Delete all records, or only records from one scheduler."""
        if scheduler:
            sql = "DELETE FROM executions WHERE scheduler = ?"
            with self._connect() as conn:
                conn.execute(sql, (scheduler,))
        else:
            with self._connect() as conn:
                conn.execute("DELETE FROM executions")

    def __repr__(self) -> str:
        return f"HistoryDB({self._path}, rows={self.count()})"
