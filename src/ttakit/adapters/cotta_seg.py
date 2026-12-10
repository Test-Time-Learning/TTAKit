"""CoTTA for semantic segmentation. Separate file so its ``adapter_code_hash``
is independent of the classification / detection variants. Subclasses
``CoTTAClassification`` from ``cotta.py``.

Identical mean-teacher / stochastic-restore machinery as the classification
variant; only the prediction axis changes. The teacher is a bare backbone
deepcopy, so its forward goes through ``seg_forward`` to extract + upsample
logits (HF SegFormer returns a ``ModelOutput`` at 1/4 resolution). The student
path uses ``self.model(x)``, which the :class:`SourceModel` already returns at
input resolution.

分割版 CoTTA:mean-teacher / 随机恢复机制与分类版完全一致,仅预测轴不同。teacher
是 backbone 的 deepcopy(裸模块),故其前向走 ``seg_forward`` 取出并上采样 logits。
"""
from __future__ import annotations

import torch
from torch import nn

from ..registry import register_adapter
from ..specs import SegmentationPrediction
from ._common import seg_forward
from .cotta import CoTTAClassification


@register_adapter("cotta", task_type="segmentation")
class CoTTASegmentation(CoTTAClassification):
    task_type = "segmentation"
    _softmax_dim = 1

    def _forward_logits(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return seg_forward(module, x)

    def _unaugment_probs(self, probs: torch.Tensor, info) -> torch.Tensor:
        """``probs`` is ``(B, C, H, W)``. Flip the width axis back for the
        hflipped samples so the per-pixel softmax is spatially aligned with the
        original view before CoTTA averages the augmented teacher predictions.
        Without this the augmentation-averaged pseudo-label would mix pixel
        (i, j) with the mirror pixel (i, W-j) — silently wrong for dense tasks.
        """
        if info is not None and bool(info.any()):
            probs = probs.clone()
            probs[info] = torch.flip(probs[info], dims=(-1,))
        return probs

    def _wrap(self, logits: torch.Tensor) -> SegmentationPrediction:
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())
