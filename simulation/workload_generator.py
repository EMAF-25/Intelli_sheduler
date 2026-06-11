"""
Workload Generator.

Produces reproducible or stochastic streams of Tasks for the simulator,
FCFS, and Round Robin.  The same seed guarantees identical workloads
across all schedulers during evaluation.
"""

from __future__ import annotations

import random
from typing import Iterator, List, Optional

from models.task import Task, TaskType
from task_catalog.catalog import TaskCatalog


# ---------------------------------------------------------------------------
# Arrival patterns
# ---------------------------------------------------------------------------

class WorkloadGenerator:
    """
    Generates task arrival streams for simulation episodes.

    Parameters
    ----------
    n_tasks : int
        Total tasks per episode / evaluation run.
    arrival_rate : float
        Mean tasks per simulation second (Poisson process).
    seed : int | None
        Fixed seed for reproducibility.
    task_distribution : dict | None
        Custom probability distribution over TaskType.value names.
        If None, uniform distribution is used.
    """

    _DEFAULT_DIST = {
        TaskType.IOT_SENSOR.value:          0.15,
        TaskType.WEB_REQUEST.value:         0.15,
        TaskType.DATABASE_QUERY.value:      0.12,
        TaskType.SOCIAL_MEDIA_FEED.value:   0.12,
        TaskType.BATCH_ETL.value:           0.11,
        TaskType.IMAGE_RECOGNITION.value:   0.10,
        TaskType.VIDEO_ENCODING.value:      0.10,
        TaskType.BIG_DATA_ANALYTICS.value:  0.08,
        TaskType.ML_TRAINING.value:         0.07,
    }

    def __init__(
        self,
        n_tasks: int = 200,
        arrival_rate: float = 1.0,
        seed: Optional[int] = None,
        task_distribution: Optional[dict] = None,
    ):
        self.n_tasks = n_tasks
        self.arrival_rate = arrival_rate
        self.seed = seed
        self._dist = task_distribution or self._DEFAULT_DIST
        self._rng = random.Random(seed)
        self._catalog = TaskCatalog()

        # Normalise distribution weights
        total = sum(self._dist.values())
        self._types = list(self._dist.keys())
        self._weights = [v / total for v in self._dist.values()]

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def generate(self, noise: bool = True) -> List[Task]:
        """
        Generate a complete workload batch.

        Submit times are drawn from a Poisson arrival process:
        inter-arrival time ~ Exponential(1/arrival_rate).
        """
        tasks: List[Task] = []
        t = 0.0
        for _ in range(self.n_tasks):
            inter_arrival = self._rng.expovariate(self.arrival_rate)
            t += inter_arrival
            task_type_name = self._rng.choices(self._types, weights=self._weights, k=1)[0]
            task = self._catalog.create_task(
                task_type_name, submit_time=round(t, 3), noise=noise
            )
            tasks.append(task)
        return tasks

    def stream(self, noise: bool = True) -> Iterator[Task]:
        """Lazy generator — yields one task at a time."""
        t = 0.0
        for _ in range(self.n_tasks):
            inter_arrival = self._rng.expovariate(self.arrival_rate)
            t += inter_arrival
            task_type_name = self._rng.choices(self._types, weights=self._weights, k=1)[0]
            yield self._catalog.create_task(
                task_type_name, submit_time=round(t, 3), noise=noise
            )

    def reset(self) -> None:
        """Reset RNG to reproduce the same sequence."""
        self._rng = random.Random(self.seed)

    # ------------------------------------------------------------------ #
    # Convenience factory                                                  #
    # ------------------------------------------------------------------ #

    @classmethod
    def for_evaluation(cls, n_tasks: int = 200, seed: int = 42) -> "WorkloadGenerator":
        """
        Standard evaluation workload: fixed seed, realistic distribution.
        All three schedulers (PPO, FCFS, RR) must use the SAME generator
        instance (reset between runs) so the workload is identical.
        """
        return cls(n_tasks=n_tasks, arrival_rate=0.8, seed=seed)

    @classmethod
    def for_training(cls, n_tasks: int = 20, seed: Optional[int] = None) -> "WorkloadGenerator":
        """Per-episode training workload — random by default."""
        return cls(n_tasks=n_tasks, arrival_rate=1.0, seed=seed)
