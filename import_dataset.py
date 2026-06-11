"""
Import cloud_workload_dataset.csv into the Intelli Scheduler history database.

Column mapping:
  Data_Source          -> task_type  (mapped to new 9-type names below)
  CPU_Utilization (%)  -> cpu_util   (divided by 100)
  Memory_Consumption   -> ram_util   (divided by 8000 MB max)
  Task_Execution_Time  -> exec_time_s (divided by 1000, ms -> s)
  Task_Waiting_Time    -> queue_length (binned: 0-200ms=0, 200-500ms=1, 500ms+=2)
  Error_Rate (%)       -> sla_violated (>2.5% = violation)
  Scheduler_Type       -> scheduler  (FCFS->fcfs, Round Robin->round_robin, else->ppo)
  cpu_util + time      -> energy_j   (linear power model: P_idle=80W, P_max=200W)
  vm_id                -> inferred from Memory_Consumption:
                          <2000MB=VM1, <4000MB=VM2, <7000MB=VM3, else=VM4
"""

import pandas as pd
from database.history_db import HistoryDB
from prediction.regression_predictor import RegressionPredictor

# ── Column mapping constants ─────────────────────────────────────────────────

# Map CSV Data_Source values to the new 9 task type names
TASK_TYPE_MAP = {
    "IoT":           "IoT Sensor",
    "Social Media":  "Social Media Feed",
    "Cloud":         "Big Data Analytics",
    "Enterprise DB": "Database Query",
}

VALID_TASK_TYPES = set(TASK_TYPE_MAP.keys())

SCHEDULER_MAP = {
    "FCFS":                   "fcfs",
    "Round Robin":            "round_robin",
    "Priority-Based":         "ppo",
    "ASB-Dynamic-CapsNet":    "ppo",
}

# Linear power model for a reference VM (VM2: P_idle=80W, P_max=200W)
P_IDLE = 80.0
P_MAX  = 200.0

def infer_vm(mem_mb: float) -> str:
    if mem_mb < 2000:   return "VM1"
    if mem_mb < 4000:   return "VM2"
    if mem_mb < 7000:   return "VM3"
    return "VM4"

def estimate_energy(cpu_util: float, exec_time_s: float) -> float:
    power = P_IDLE + (P_MAX - P_IDLE) * cpu_util
    return round(power * exec_time_s, 2)

def bin_queue_length(wait_ms: float) -> int:
    if wait_ms < 200:  return 0
    if wait_ms < 500:  return 1
    return 2

# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Loading cloud_workload_dataset.csv ...")
    df = pd.read_csv("cloud_workload_dataset.csv")
    print(f"  {len(df):,} rows loaded.")

    db = HistoryDB()
    before = db.count()
    print(f"  DB rows before import: {before:,}")

    imported = 0
    skipped  = 0

    for idx, row in df.iterrows():
        raw_type = row["Data_Source"]
        if raw_type not in VALID_TASK_TYPES:
            skipped += 1
            continue

        task_type    = TASK_TYPE_MAP[raw_type]
        cpu_util     = float(row["CPU_Utilization (%)"]) / 100.0
        ram_util     = float(row["Memory_Consumption (MB)"]) / 8000.0
        exec_time_s  = float(row["Task_Execution_Time (ms)"]) / 1000.0
        queue_length = bin_queue_length(float(row["Task_Waiting_Time (ms)"]))
        sla_violated = float(row["Error_Rate (%)"]) > 2.5
        scheduler    = SCHEDULER_MAP.get(row["Scheduler_Type"], "ppo")
        vm_id        = infer_vm(float(row["Memory_Consumption (MB)"]))
        energy_j     = estimate_energy(cpu_util, exec_time_s)
        timestamp    = float(idx)   # sequential simulation clock

        db.record(
            task_type    = task_type,
            vm_id        = vm_id,
            cpu_util     = cpu_util,
            ram_util     = ram_util,
            queue_length = queue_length,
            exec_time_s  = exec_time_s,
            energy_j     = energy_j,
            sla_violated = sla_violated,
            reward       = 0.0,        # real logs have no RL reward signal
            timestamp    = timestamp,
            scheduler    = scheduler,
        )
        imported += 1

    after = db.count()
    print(f"\n  Imported : {imported:,} rows")
    print(f"  Skipped  : {skipped:,} rows (unknown Data_Source)")
    print(f"  DB total : {after:,} rows (was {before:,})")

    # Re-train regression predictor on combined data
    print("\nRe-training regression predictor on combined dataset ...")
    pred = RegressionPredictor(db)
    ok = pred.fit()
    if ok:
        pred.save()
        print("  Predictor re-trained and saved.")
    else:
        print("  Not enough data to train (need >= 50 rows).")

    print("\nDone. Your dataset is now live in the system.")
    print("  Dashboard -> Experiment History -> shows all records")
    print("  Dashboard -> Live Simulation    -> uses updated predictor")

if __name__ == "__main__":
    main()
