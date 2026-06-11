"""
Task Catalog — 9 task types spanning all 4 VM tiers.

VM1 tier : IoT Sensor, Web Request
VM2 tier : Database Query, Social Media Feed
VM3 tier : Batch ETL, Image Recognition, Video Encoding
VM4 tier : Big Data Analytics, ML Model Training
"""

from __future__ import annotations

import random
from typing import List, Optional

from models.task import Task, TaskType, all_task_types, get_task_profile


_NOISE_STD = 0.05


class TaskCatalog:
    CATALOG: dict[str, str] = {
        "1": TaskType.IOT_SENSOR.value,
        "2": TaskType.WEB_REQUEST.value,
        "3": TaskType.DATABASE_QUERY.value,
        "4": TaskType.SOCIAL_MEDIA_FEED.value,
        "5": TaskType.BATCH_ETL.value,
        "6": TaskType.IMAGE_RECOGNITION.value,
        "7": TaskType.VIDEO_ENCODING.value,
        "8": TaskType.BIG_DATA_ANALYTICS.value,
        "9": TaskType.ML_TRAINING.value,
    }

    DESCRIPTIONS: dict[str, str] = {
        TaskType.IOT_SENSOR.value:
            "Ultra-light sensor data ingestion — ideal for VM1.",
        TaskType.WEB_REQUEST.value:
            "Low-latency HTTP request handling — short burst, ideal for VM1.",
        TaskType.DATABASE_QUERY.value:
            "Relational query with moderate I/O — ideal for VM2.",
        TaskType.SOCIAL_MEDIA_FEED.value:
            "Feed ranking and NLP analytics — medium CPU, ideal for VM2.",
        TaskType.BATCH_ETL.value:
            "Extract-Transform-Load pipeline over large datasets — ideal for VM3.",
        TaskType.IMAGE_RECOGNITION.value:
            "CNN inference on image batches — GPU-comparable CPU load, ideal for VM3.",
        TaskType.VIDEO_ENCODING.value:
            "Multi-stream video transcode — high CPU and I/O, ideal for VM3.",
        TaskType.BIG_DATA_ANALYTICS.value:
            "Distributed analytics (Spark-style) over large corpora — ideal for VM4.",
        TaskType.ML_TRAINING.value:
            "Full model training run — maximum CPU and RAM demand, ideal for VM4.",
    }

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def create_task(self, task_type_name: str, submit_time: float = 0.0,
                    noise: bool = True) -> Task:
        task_type = self._resolve_type(task_type_name)
        task = Task(task_type=task_type, submit_time=submit_time)
        if noise:
            _apply_noise(task)
        return task

    def create_batch(self, task_type_names: List[str], start_submit_time: float = 0.0,
                     inter_arrival: float = 1.0, noise: bool = True) -> List[Task]:
        tasks, t = [], start_submit_time
        for name in task_type_names:
            tasks.append(self.create_task(name, submit_time=t, noise=noise))
            t += inter_arrival
        return tasks

    def random_task(self, submit_time: float = 0.0, noise: bool = True) -> Task:
        return self.create_task(random.choice(all_task_types()),
                                submit_time=submit_time, noise=noise)

    def random_batch(self, n: int, start_submit_time: float = 0.0,
                     inter_arrival: float = 1.0, noise: bool = True,
                     seed: Optional[int] = None) -> List[Task]:
        rng = random.Random(seed)
        tasks, t = [], start_submit_time
        for _ in range(n):
            tasks.append(self.create_task(rng.choice(all_task_types()),
                                          submit_time=t, noise=noise))
            t += inter_arrival
        return tasks

    # ------------------------------------------------------------------ #
    # Display helpers                                                      #
    # ------------------------------------------------------------------ #

    def display(self) -> None:
        print("\n" + "=" * 72)
        print(f"{'TASK CATALOG':^72}")
        print("=" * 72)
        fmt = "{:<3} {:<22} {:<10} {:<8} {:<6}"
        print(fmt.format("#", "Task Type", "CPU Demand", "Deadline", "VM Tier"))
        print("-" * 72)
        for num, name in self.CATALOG.items():
            p = get_task_profile(TaskType(name))
            print(fmt.format(num, name, f"{p['cpu_demand']:.0%}",
                             f"{p['deadline_s']}s", f"VM{p['ideal_vm_tier']+1}"))
        print("=" * 72 + "\n")

    def as_list(self) -> List[dict]:
        rows = []
        for num, name in self.CATALOG.items():
            p = get_task_profile(TaskType(name))
            rows.append({
                "No.":            num,
                "Task Type":      name,
                "Description":    self.DESCRIPTIONS[name],
                "CPU Demand":     f"{p['cpu_demand']:.0%}",
                "RAM (GB)":       p["ram_demand_gb"],
                "Base Runtime (s)": p["base_runtime_s"],
                "Deadline (s)":   p["deadline_s"],
                "Ideal VM":       f"VM{p['ideal_vm_tier']+1}",
            })
        return rows

    # ------------------------------------------------------------------ #
    # Internal                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_type(name: str) -> TaskType:
        name_clean = name.strip()
        if name_clean in TaskCatalog.CATALOG:
            return TaskType(TaskCatalog.CATALOG[name_clean])
        name_lower = name_clean.lower()
        for tt in TaskType:
            if tt.value.lower() == name_lower:
                return tt
        raise ValueError(f"Unknown task type: '{name}'. Choose from: {all_task_types()}")


# ---------------------------------------------------------------------------
# Noise injection
# ---------------------------------------------------------------------------

def _apply_noise(task: Task) -> None:
    profile = task.profile
    factor = lambda: max(0.5, 1.0 + random.gauss(0, _NOISE_STD))
    task._cpu_jitter     = min(profile["cpu_demand"] * factor(), 1.0)
    task._ram_jitter     = max(0.1, profile["ram_demand_gb"] * factor())
    task._runtime_jitter = max(0.1, profile["base_runtime_s"] * factor())


def effective_cpu_demand(task: Task) -> float:
    return getattr(task, "_cpu_jitter", task.cpu_demand)


def effective_ram_demand(task: Task) -> float:
    return getattr(task, "_ram_jitter", task.ram_demand_gb)


def effective_runtime(task: Task) -> float:
    return getattr(task, "_runtime_jitter", task.base_runtime_s)
