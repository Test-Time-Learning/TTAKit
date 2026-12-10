"""SAR for semantic segmentation. Separate file so its ``adapter_code_hash`` is
independent of the classification / detection variants. Subclasses
``SARClassification`` from ``sar.py``.

Sharpness-aware (SAM) two-step update plus per-pixel reliable-sample selection:
``(B, C, H, W)`` logits are flattened to ``(B*H*W, C)`` so the entropy threshold
and the EMA recovery trigger operate per pixel exactly as they do per image in
classification.

分割版 SAR:SAM 两步更新 + 逐像素可靠样本筛选。把 ``(B, C, H, W)`` 摊平为
``(B*H*W, C)``,使熵阈值与 EMA 恢复触发逐像素生效。
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ..specs import SegmentationPrediction
from ._common import flatten_pixels
from .sar import SARClassification


@register_adapter("sar", task_type="segmentation")
class SARSegmentation(SARClassification):
    task_type = "segmentation"

    def _loss_logits(self, x: torch.Tensor) -> torch.Tensor:
        return flatten_pixels(self.model(x))

    def _predict(self, x: torch.Tensor) -> SegmentationPrediction:
        logits = self.model(x)
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())
