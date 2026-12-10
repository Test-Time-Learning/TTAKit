"""Source baseline for semantic segmentation. Separate file so its
``adapter_code_hash`` is independent of the classification / detection variants.
Subclasses ``_SourceBase`` from ``source.py``. No adaptation — forward and wrap.
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ..specs import SegmentationPrediction
from .source import _SourceBase


@register_adapter("source", task_type="segmentation")
class SourceSegmentation(_SourceBase):
    task_type = "segmentation"

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> SegmentationPrediction:
        logits = self.model(x)  # (B, C, H, W)
        return SegmentationPrediction(class_map=logits.argmax(dim=1))
