"""EATA for the Faster R-CNN family. Separate file so its ``adapter_code_hash``
is independent of the other variants. Subclasses ``EATAClassification`` from
``eata.py``.

Each RPN proposal is treated as a sample: the R-CNN head's ``(P, 91)`` class
logits are already ``(samples, C)``, so EATA's entropy threshold, redundancy
filtering, entropy reweighting and identity-Fisher anchor all run unchanged
(the two-stage analog of EATA-det's per-query / EATA-seg's per-pixel filtering).
Adapts the backbone BN affine (real BatchNorm here).
"""
from __future__ import annotations

from typing import Any

import torch

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..source_models.torchvision_det import (
    restore_bn_running_stats,
    snapshot_bn_running_stats,
)
from .eata import EATAClassification


@register_adapter("eata", task_type="detection", arch="faster_rcnn")
class EATADetectionRCNN(EATAClassification):
    task_type = "detection"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        # The base disables BN running stats (batch-statistics TENT trick), which
        # collapses a detector at batch_size=1; snapshot the source stats first,
        # then restore eval-stat BN after the base configures (adapt affine only).
        bb = model.backbone if hasattr(model, "backbone") else model
        self._bn_snap = snapshot_bn_running_stats(bb)
        super().__init__(model, config)
        restore_bn_running_stats(self.backbone, self._bn_snap)

    def reset(self) -> None:
        super().reset()
        restore_bn_running_stats(self.backbone, self._bn_snap)

    def _logits2d(self, x: torch.Tensor) -> torch.Tensor:
        class_logits, _ = self.model(x)    # (P, 91) — already per-sample
        return class_logits

    def _predict(self, x: torch.Tensor):
        self.model(x)
        return self.model.predict()
