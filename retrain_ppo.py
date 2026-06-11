"""Re-train PPO agent from scratch with current system settings."""
import sys, os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
from simulation.simulator import TrainingSimulator
from config.settings import MODELS_DIR
import shutil

def cb(ep, avg_r, metrics):
    if ep % 100 == 0:
        sla = metrics["sla_violation_rate"]
        ms  = metrics["makespan"]
        print(f"  Ep {ep:4d} | avg_reward={avg_r:+.3f} | SLA_viol={sla:.1%} | makespan={ms:.1f}s")

print("Starting PPO re-training - 2000 episodes x 20 tasks...")
sim = TrainingSimulator(total_episodes=2000, tasks_per_episode=20, callback=cb)
rewards = sim.run()

best     = max(rewards)
best_ep  = rewards.index(best) + 1
print(f"Training complete. Final avg reward: {rewards[-1]:.3f}")
print(f"Best avg reward:   {best:.3f} at episode {best_ep}")

# Promote best checkpoint to the active model
best_path  = MODELS_DIR / "ppo_agent_best.pt"
final_path = MODELS_DIR / "ppo_agent.pt"
if best_path.exists():
    shutil.copy(best_path, final_path)
    print(f"Best checkpoint (ep {best_ep}) promoted to ppo_agent.pt")
