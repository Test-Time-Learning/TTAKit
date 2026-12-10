"""EATA for semantic segmentation. Separate file so its ``adapter_code_hash`` is
independent of the classification / detection variants. Subclasses
``EATAClassification`` from ``eata.py``.

Reliability filtering, redundancy filtering, entropy reweighting and the
identity-Fisher anchor all run unchanged — pixels are treated as samples by
flattening ``(B, C, H, W)`` to ``(B*H*W, C)`` for the filtering math. The Fisher
anchor (L2-to-source on norm affine) is what keeps long continual seg streams
from collapsing.

分割版 EATA:可靠性筛选/冗余筛选/熵重加权/identity-Fisher 锚点全部原样运行——把
``(B, C, H, W)`` 摊平成 ``(B*H*W, C)``,将像素当作样本。
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ..specs import SegmentationPrediction
from ._common import flatten_pixels
from .eata import EATAClassification


@register_adapter("eata", task_type="segmentation")
class EATASegmentation(EATAClassification):
    task_type = "segmentation"

    def _logits2d(self, x: torch.Tensor) -> torch.Tensor:
        return flatten_pixels(self.model(x))

    def _predict(self, x: torch.Tensor) -> SegmentationPrediction:
        logits = self.model(x)
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())
