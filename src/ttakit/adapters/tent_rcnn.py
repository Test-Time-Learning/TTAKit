"""TENT for the Faster R-CNN family. Separate file so its ``adapter_code_hash``
is independent of the DETR / classification / segmentation variants. Shares
``_TENTBase`` with ``tent.py``.

Minimizes the mean per-proposal class-distribution entropy. The R-CNN forward
yields ``(class_logits [P, 91], box_regression [P, 364])``; each RPN proposal is
one "sample", so ``_softmax_entropy`` over the last dim averages across the P
proposals. **Faithfulness win over the DETR port:** torchvision's R-CNN backbone
has real ``nn.BatchNorm2d``, so TENT adapts genuine BN affine here (on DETR the
``bn_affine`` selector could only reach transformer LayerNorms).
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from .tent import _TENTBase


@register_adapter("tent", task_type="detection", arch="faster_rcnn")
class TENTDetectionRCNN(_TENTBase):
    task_type = "detection"

    def _bn_configure(self, backbone) -> None:
        # Online detection is batch_size=1: estimating BatchNorm statistics from a
        # single image's spatial map (the default TENT trick) is unreliable and
        # collapses the detector. Keep the source running statistics (BN stays in
        # eval-stat mode) and adapt only the affine via entropy — the standard
        # stable choice for batch-1 norm-TTA. (On DETR this issue never arose:
        # its backbone BN is frozen and TENT only touched LayerNorm.)
        pass

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        class_logits, _ = self.model(x)   # (P, 91); caches RoI internals
        return class_logits

    def _entropy_dim(self) -> int:
        return -1  # softmax over class dim; mean over P proposals

    def _wrap(self, logits: torch.Tensor):
        return self.model.predict()       # NMS'd detections from the last forward
