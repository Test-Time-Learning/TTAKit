"""Source baseline for detection. Separate file so its ``adapter_code_hash`` is
independent of the classification / segmentation variants. Subclasses
``_SourceBase`` from ``source.py``. No adaptation — forward and postprocess.
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ._common import det_postprocess
from .source import _SourceBase


@register_adapter("source", task_type="detection")
class SourceDetection(_SourceBase):
    task_type = "detection"

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor):
        # Detection forward contract: (logits [B,Q,C+1], boxes [B,Q,4] cxcywh).
        logits, boxes = self.model(x)
        return det_postprocess(logits, boxes)
