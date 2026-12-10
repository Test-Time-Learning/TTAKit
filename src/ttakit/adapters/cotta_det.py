"""CoTTA for detection. Separate file so its ``adapter_code_hash`` is
independent of the classification / segmentation variants. Subclasses
``CoTTAClassification`` from ``cotta.py``.

Mean-teacher consistency over the per-query class distribution: the EMA
teacher's softmax (``dim=-1`` of ``(B, Q, C+1)``) is the soft target, the
student matches it with soft cross-entropy, and stochastic restoration pulls
params back toward source. Prediction (class + box) comes from the teacher.

Augmentation-averaging is disabled by default (``augmentations: 0``): CoTTA's
geometric augmentations (hflip) would desynchronize the query→object
correspondence the box predictions rely on, so the detection variant keeps the
plain mean-teacher consistency.

检测版 CoTTA:对每个 query 的类别分布做 mean-teacher 一致性。默认关闭增广平均
(``augmentations: 0``):几何增广会打乱框预测依赖的 query→目标对应。
"""
from __future__ import annotations

import torch
from torch import nn

from ..registry import register_adapter
from ._common import det_postprocess, soft_cross_entropy
from .cotta import CoTTAClassification


@register_adapter("cotta", task_type="detection")
class CoTTADetection(CoTTAClassification):
    task_type = "detection"
    _softmax_dim = -1

    @staticmethod
    def _pair(out):
        return (out[0], out[1]) if isinstance(out, tuple) else (out.logits,
                                                                out.pred_boxes)

    def _forward_logits(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return self._pair(module(x))[0]

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            target_probs = self._teacher_probs(x)
            logits, _ = self._pair(self.model(x))
            loss = soft_cross_entropy(logits, target_probs, dim=self._softmax_dim)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._update_teacher()
            self._stochastic_restore()

        with torch.no_grad():
            logits_t, boxes_t = self._pair(self.teacher(x))
        return det_postprocess(logits_t, boxes_t)
