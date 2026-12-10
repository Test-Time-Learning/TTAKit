"""TENT for semantic segmentation. Separate file so its ``adapter_code_hash``
is independent of the classification / detection variants. Shares ``_TENTBase``
(entropy minimization over norm affine) with ``tent.py``; the only differences
are the softmax axis (class dim of ``(B, C, H, W)``) and the prediction wrap.
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ..specs import SegmentationPrediction
from .tent import _TENTBase


@register_adapter("tent", task_type="segmentation")
class TENTSegmentation(_TENTBase):
    task_type = "segmentation"

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)  # (B, C, H, W)

    def _entropy_dim(self) -> int:
        return 1

    def _wrap(self, logits: torch.Tensor) -> SegmentationPrediction:
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())
