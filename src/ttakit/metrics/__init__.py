from . import classification  # register side-effects
from . import segmentation  # register side-effects
from . import detection  # register side-effects
from .base import MetricComputer, default_metric_for_task

__all__ = ["MetricComputer", "default_metric_for_task"]
