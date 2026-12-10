"""Source baseline for the Faster R-CNN family. Separate file so its
``adapter_code_hash`` is independent of the DETR / classification variants.
Subclasses ``_SourceBase`` from ``source.py``; prediction is the detector's
NMS'd output via ``model.predict()``.
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from .source import _SourceBase


@register_adapter("source", task_type="detection", arch="faster_rcnn")
class SourceDetectionRCNN(_SourceBase):
    task_type = "detection"

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor):
        self.model(x)                 # populates the source model's RoI cache
        return self.model.predict()   # NMS'd, [0,1]-normalized detections
