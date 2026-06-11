"""
Central configuration for the Hybrid Regression-Assisted PPO Cloud Scheduler.
All tunable constants live here so every module imports from one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
MODELS_DIR = OUTPUTS_DIR / "models"
RESULTS_DIR = OUTPUTS_DIR / "results"
DATABASE_PATH = BASE_DIR / "database" / "history.db"

# ---------------------------------------------------------------------------
# VM Definitions
# Each entry: (vm_id, vcpu, ram_gb, disk_gb, bandwidth_mbps, power_idle_w, power_max_w)
# ---------------------------------------------------------------------------
VM_CONFIGS = [
    {"vm_id": "VM1", "vcpu": 2,  "ram_gb": 4,  "disk_gb": 50,  "bandwidth_mbps": 100, "power_idle_w": 80,  "power_max_w": 150},
    {"vm_id": "VM2", "vcpu": 4,  "ram_gb": 8,  "disk_gb": 100, "bandwidth_mbps": 200, "power_idle_w": 120, "power_max_w": 220},
    {"vm_id": "VM3", "vcpu": 8,  "ram_gb": 16, "disk_gb": 200, "bandwidth_mbps": 400, "power_idle_w": 200, "power_max_w": 380},
    {"vm_id": "VM4", "vcpu": 16, "ram_gb": 32, "disk_gb": 500, "bandwidth_mbps": 800, "power_idle_w": 350, "power_max_w": 650},
]

NUM_VMS = len(VM_CONFIGS)

# ---------------------------------------------------------------------------
# SLA Thresholds
# ---------------------------------------------------------------------------
SLA_MAX_EXECUTION_TIME = {
    "IoT Sensor":          2.0,
    "Web Request":         3.0,
    "Database Query":      4.0,
    "Social Media Feed":   5.5,
    "Batch ETL":           8.0,   # VM1 runtime ~9.1s -> violates; VM2+ passes
    "Image Recognition":  11.0,   # VM1 runtime ~13.1s -> violates; VM2+ passes
    "Video Encoding":     15.0,   # VM1 runtime ~21.3s -> violates; VM2+ passes
    "Big Data Analytics": 30.0,   # VM1 runtime ~38.7s -> violates; VM3+ passes
    "ML Model Training":  45.0,   # VM1 runtime ~60.8s -> violates; VM2+ passes
}

SLA_MAX_QUEUE_LENGTH = 5          # tasks waiting per VM before penalty
SLA_MAX_CPU_UTILIZATION = 0.90    # 90 %
SLA_MAX_RAM_UTILIZATION = 0.90

# ---------------------------------------------------------------------------
# PPO Hyper-parameters
# ---------------------------------------------------------------------------
PPO_LR_ACTOR = 3e-4
PPO_LR_CRITIC = 1e-3
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_EPSILON = 0.2
PPO_ENTROPY_COEF = 0.02
PPO_VALUE_LOSS_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
PPO_UPDATE_EPOCHS = 10
PPO_MINI_BATCH_SIZE = 64
PPO_ROLLOUT_LENGTH = 2048         # steps collected before each update
PPO_TOTAL_EPISODES = 1_000
PPO_HIDDEN_SIZE = 128

# ---------------------------------------------------------------------------
# Regression Predictor
# ---------------------------------------------------------------------------
REGRESSION_RETRAIN_INTERVAL = 100  # retrain every N episodes
REGRESSION_MIN_SAMPLES = 50        # minimum history rows before training

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
SIMULATION_TASKS_PER_EPISODE = 20
SIMULATION_TIME_STEP = 1.0         # seconds per step
SIMULATION_MAX_STEPS = 500

# ---------------------------------------------------------------------------
# Reward weights (used in reward_function.py)
# ---------------------------------------------------------------------------
REWARD_W_EXEC_TIME = 1.0
REWARD_W_ENERGY = 0.5
REWARD_W_SLA = 1.0
REWARD_W_UTILIZATION = 0.3
REWARD_W_BALANCE = 0.4
REWARD_W_RIGHTSIZING = 0.8   # penalise over-provisioning (big VM for tiny task)
PENALTY_SLA_VIOLATION = -10.0
PENALTY_OVERLOAD = -3.0
PENALTY_LONG_WAIT = -2.0
REWARD_QUEUE_ONTIME   =  2.0   # bonus per queued task that completes before deadline
PENALTY_QUEUE_LATE    = -2.0   # per queued task that misses its deadline
PENALTY_QUEUE_DEPTH   = -0.4   # per task in queue beyond SLA_MAX_QUEUE_LENGTH

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
EVAL_WORKLOAD_SEED = 42
EVAL_NUM_TASKS = 200
