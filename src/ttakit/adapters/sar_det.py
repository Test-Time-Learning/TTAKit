"""SAR for detection. Separate file so its ``adapter_code_hash`` is independent
of the classification / segmentation variants. Subclasses ``SARClassification``
from ``sar.py``.

Sharpness-aware (SAM) two-step update + per-query reliable-sample selection and
the EMA recovery trigger: ``(B, Q, C+1)`` class logits are flattened to
``(B*Q, C+1)`` so each object query is one sample, exactly as SAR-seg treats
each pixel. Adapts the detector's norm affine (DETR transformer LayerNorms).

检测版 SAR:SAM 两步更新 + 逐 query 可靠样本筛选 + EMA 恢复触发。把
``(B, Q, C+1)`` 类别 logits 摊平为 ``(B*Q, C+1)``,每个 object query 即一个样本。
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ._common import det_postprocess
from .sar import SARClassification


@register_adapter("sar", task_type="detection")
class SARDetection(SARClassification):
    task_type = "detection"

    def _loss_logits(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(x)
        return logits.reshape(-1, logits.shape[-1])

    def _predict(self, x: torch.Tensor):
        logits, boxes = self.model(x)
        return det_postprocess(logits, boxes)
