"""Generate reward curve from training DB records."""
import os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import numpy as np
from database.history_db import HistoryDB
from visualization.plotter import Plotter

TASKS_PER_EPISODE = 20

db = HistoryDB()
records = db.fetch_all(scheduler="ppo")
if records.empty:
    print("No PPO records found.")
else:
    print("PPO task records in DB:", len(records))
    rewards = records["reward"].tolist()
    # Group into per-episode averages
    n_ep = len(rewards) // TASKS_PER_EPISODE
    ep_rewards = [
        float(np.mean(rewards[i*TASKS_PER_EPISODE:(i+1)*TASKS_PER_EPISODE]))
        for i in range(n_ep)
    ]
    print("Episodes reconstructed:", len(ep_rewards))
    plotter = Plotter()
    plotter.plot_reward_curve(ep_rewards)
    print("Reward curve saved to outputs/plots/ppo_reward_curve.png")
