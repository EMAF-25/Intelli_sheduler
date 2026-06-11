"""
Task model — 9 task types spanning all 4 VM tiers.

Each task has a hidden workload profile and an `ideal_vm_tier` (0=VM1 … 3=VM4).
The reward function penalises mismatches between chosen VM tier and ideal tier.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class TaskStatus(str, Enum):
    PENDING   = "pending"
    QUEUED    = "queued"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"


class TaskType(str, Enum):
    # VM1 tier (2 vCPU / 4 GB)
    IOT_SENSOR    = "IoT Sensor"
    WEB_REQUEST   = "Web Request"
    # VM2 tier (4 vCPU / 8 GB)
    DATABASE_QUERY    = "Database Query"
    SOCIAL_MEDIA_FEED = "Social Media Feed"
    # VM3 tier (8 vCPU / 16 GB)
    BATCH_ETL         = "Batch ETL"
    IMAGE_RECOGNITION = "Image Recognition"
    VIDEO_ENCODING    = "Video Encoding"
    # VM4 tier (16 vCPU / 32 GB)
    BIG_DATA_ANALYTICS = "Big Data Analytics"
    ML_TRAINING        = "ML Model Training"


# ideal_vm_tier: 0=VM1, 1=VM2, 2=VM3, 3=VM4
# Profiles calibrated so that on the ideal VM the task completes well within deadline.
# On a VM two tiers below, speedup < 0.5 and the task will breach its deadline.
_TASK_PROFILES: dict[TaskType, dict] = {
    TaskType.IOT_SENSOR: {
        "cpu_demand":    0.12,
        "ram_demand_gb": 0.5,
        "io_demand_gb":  0.1,
        "workload_length": 20,
        "deadline_s":    2.0,
        "base_runtime_s": 0.5,
        "ideal_vm_tier": 0,
    },
    TaskType.WEB_REQUEST: {
        "cpu_demand":    0.22,
        "ram_demand_gb": 1.0,
        "io_demand_gb":  0.2,
        "workload_length": 40,
        "deadline_s":    3.0,
        "base_runtime_s": 1.0,
        "ideal_vm_tier": 0,
    },
    TaskType.DATABASE_QUERY: {
        "cpu_demand":    0.38,
        "ram_demand_gb": 2.5,
        "io_demand_gb":  1.5,
        "workload_length": 100,
        "deadline_s":    4.0,
        "base_runtime_s": 2.5,
        "ideal_vm_tier": 1,
    },
    TaskType.SOCIAL_MEDIA_FEED: {
        "cpu_demand":    0.52,
        "ram_demand_gb": 3.5,
        "io_demand_gb":  2.0,
        "workload_length": 160,
        "deadline_s":    5.5,
        "base_runtime_s": 4.0,
        "ideal_vm_tier": 1,
    },
    TaskType.BATCH_ETL: {
        "cpu_demand":    0.65,
        "ram_demand_gb": 5.5,
        "io_demand_gb":  4.0,
        "workload_length": 300,
        "deadline_s":    8.0,
        "base_runtime_s": 7.0,
        "ideal_vm_tier": 2,
    },
    TaskType.IMAGE_RECOGNITION: {
        "cpu_demand":    0.73,
        "ram_demand_gb": 7.0,
        "io_demand_gb":  3.0,
        "workload_length": 400,
        "deadline_s":    11.0,
        "base_runtime_s": 9.0,
        "ideal_vm_tier": 2,
    },
    TaskType.VIDEO_ENCODING: {
        "cpu_demand":    0.82,
        "ram_demand_gb": 9.0,
        "io_demand_gb":  6.0,
        "workload_length": 600,
        "deadline_s":    15.0,
        "base_runtime_s": 13.0,
        "ideal_vm_tier": 2,
    },
    TaskType.BIG_DATA_ANALYTICS: {
        "cpu_demand":    0.88,
        "ram_demand_gb": 13.0,
        "io_demand_gb":  10.0,
        "workload_length": 1000,
        "deadline_s":    30.0,
        "base_runtime_s": 22.0,
        "ideal_vm_tier": 3,
    },
    TaskType.ML_TRAINING: {
        "cpu_demand":    0.95,
        "ram_demand_gb": 18.0,
        "io_demand_gb":  8.0,
        "workload_length": 2000,
        "deadline_s":    45.0,
        "base_runtime_s": 32.0,
        "ideal_vm_tier": 3,
    },
}


@dataclass
class Task:
    task_type: TaskType
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    status: TaskStatus = TaskStatus.PENDING

    assigned_vm_id: Optional[str] = None
    submit_time: float = 0.0
    start_time: Optional[float] = None
    finish_time: Optional[float] = None

    actual_runtime_s: Optional[float] = None
    energy_consumed_j: Optional[float] = None
    sla_violated: bool = False

    @property
    def profile(self) -> dict:
        return _TASK_PROFILES[self.task_type]

    @property
    def deadline_s(self) -> float:
        return self.profile["deadline_s"]

    @property
    def base_runtime_s(self) -> float:
        return self.profile["base_runtime_s"]

    @property
    def cpu_demand(self) -> float:
        return self.profile["cpu_demand"]

    @property
    def ram_demand_gb(self) -> float:
        return self.profile["ram_demand_gb"]

    @property
    def io_demand_gb(self) -> float:
        return self.profile["io_demand_gb"]

    @property
    def ideal_vm_tier(self) -> int:
        return self.profile["ideal_vm_tier"]

    @property
    def waiting_time(self) -> float:
        if self.start_time is not None:
            return max(0.0, self.start_time - self.submit_time)
        return 0.0

    @property
    def turnaround_time(self) -> Optional[float]:
        if self.finish_time is not None:
            return self.finish_time - self.submit_time
        return None

    def to_dict(self) -> dict:
        return {
            "task_id":         self.task_id,
            "task_type":       self.task_type.value,
            "status":          self.status.value,
            "assigned_vm_id":  self.assigned_vm_id,
            "submit_time":     self.submit_time,
            "start_time":      self.start_time,
            "finish_time":     self.finish_time,
            "actual_runtime_s":  self.actual_runtime_s,
            "energy_consumed_j": self.energy_consumed_j,
            "sla_violated":    self.sla_violated,
            "waiting_time":    self.waiting_time,
            "turnaround_time": self.turnaround_time,
        }

    def __repr__(self) -> str:
        return (f"Task(id={self.task_id}, type={self.task_type.value}, "
                f"status={self.status.value}, vm={self.assigned_vm_id})")


def get_task_profile(task_type: TaskType) -> dict:
    return _TASK_PROFILES[task_type]


def all_task_types() -> list[str]:
    return [t.value for t in TaskType]
