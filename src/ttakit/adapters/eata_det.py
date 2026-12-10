"""EATA for detection. Separate file so its ``adapter_code_hash`` is independent
of the classification / segmentation variants. Subclasses ``EATAClassification``
from ``eata.py``.

Each object query is treated as a sample: the detector's ``(B, Q, C+1)`` class
logits are flattened to ``(B*Q, C+1)`` so the entropy threshold, redundancy
filtering, entropy reweighting and identity-Fisher anchor all run unchanged (the
detection analog of EATA-seg's per-pixel filtering). Adapts the norm affine the
loader exposes (DETR transformer LayerNorms).

检测版 EATA:每个 object query 视为一个样本,把 ``(B, Q, C+1)`` 类别 logits 摊平
为 ``(B*Q, C+1)``,熵阈值/冗余筛选/熵重加权/identity-Fisher 锚点原样运行。
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ._common import det_postprocess
from .eata import EATAClassification


@register_adapter("eata", task_type="detection")
class EATADetection(EATAClassification):
    task_type = "detection"

    def _logits2d(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(x)
        return logits.reshape(-1, logits.shape[-1])

    def _predict(self, x: torch.Tensor):
        logits, boxes = self.model(x)
        return det_postprocess(logits, boxes)
