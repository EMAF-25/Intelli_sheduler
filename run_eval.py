"""Run evaluation: PPO vs FCFS vs Round Robin."""
from evaluation.evaluator import Evaluator
from database.history_db import HistoryDB

db = HistoryDB()
ev = Evaluator(db=db)
print("Running evaluation: PPO vs FCFS vs Round Robin...")
results = ev.run()
print("Results summary:")
for name, m in results.items():
    sla = m["sla_violation_rate"]
    ms  = m["makespan"]
    en  = m["total_energy_j"]
    n   = m["num_tasks"]
    print("  %s: SLA=%.1f%%  makespan=%.1fs  energy=%.0fJ  tasks=%d" % (name, sla*100, ms, en, n))
ev.save_results(results)
ev.plot(results)
print("Results saved to outputs/")
