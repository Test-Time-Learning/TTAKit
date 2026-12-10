"""TENT for detection. Separate file so its ``adapter_code_hash`` is independent
of the classification / segmentation variants. Shares ``_TENTBase`` with
``tent.py``.

Minimizes the mean per-query class-distribution entropy. The detector forward
yields ``(logits [B,Q,C+1], boxes [B,Q,4])``; ``_softmax_entropy`` over the last
dim (C+1) averages across the (B, Q) query axes — each object query is one
"sample". Adapts the norm affine the loader exposes (DETR freezes ResNet BN, so
this is the transformer LayerNorms).
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ._common import det_postprocess
from .tent import _TENTBase


@register_adapter("tent", task_type="detection")
class TENTDetection(_TENTBase):
    task_type = "detection"

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        logits, boxes = self.model(x)
        self._last_boxes = boxes  # stashed so _wrap reuses the same forward
        return logits

    def _entropy_dim(self) -> int:
        return -1  # softmax over class dim; mean over (B, Q) via _softmax_entropy

    def _wrap(self, logits: torch.Tensor):
        return det_postprocess(logits, self._last_boxes)
