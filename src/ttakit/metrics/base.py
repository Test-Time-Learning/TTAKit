"""Metric computer protocol. Streaming semantics so the runner never has
to hold all predictions in memory.

Default-per-task dispatch is a dict mapping TaskType to a metric class;
`register_metric` populates it via decorator. We keep `default_metric_for_task`
here (not in registry.py) because it's a task-dispatched lookup, not the
free-form plugin lookup.
"""
from __future__ import annotations

import abc
from typing import Optional, Protocol

from ..specs import TaskType


class MetricComputer(Protocol):
    def reset(self) -> None: ...
    def update(self, preds, labels) -> None: ...
    def compute(self) -> dict: ...


class BaseMetric(abc.ABC):
    """Optional base class for metric implementations. Not required —
    anything that satisfies the Protocol above works.
    """

    def __init__(self, num_classes: int,
                 class_names: Optional[tuple[str, ...]] = None):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()

    @abc.abstractmethod
    def reset(self) -> None: ...
    @abc.abstractmethod
    def update(self, preds, labels) -> None: ...
    @abc.abstractmethod
    def compute(self) -> dict: ...


_DEFAULT_METRIC_FOR_TASK: dict[str, type] = {}


def set_default_metric_for_task(task_type: TaskType, cls: type) -> None:
    _DEFAULT_METRIC_FOR_TASK[task_type] = cls


def default_metric_for_task(task_type: TaskType) -> type:
    if task_type not in _DEFAULT_METRIC_FOR_TASK:
        raise KeyError(
            f"No default metric registered for task_type='{task_type}'. "
            f"Registered: {sorted(_DEFAULT_METRIC_FOR_TASK)}"
        )
    return _DEFAULT_METRIC_FOR_TASK[task_type]
