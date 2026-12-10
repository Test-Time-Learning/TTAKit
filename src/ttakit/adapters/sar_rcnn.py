"""SAR for the Faster R-CNN family. Separate file so its ``adapter_code_hash``
is independent of the other variants. Subclasses ``SARClassification`` from
``sar.py``.

Sharpness-aware (SAM) two-step update + per-proposal reliable-sample selection +
the EMA recovery trigger: the R-CNN head's ``(P, 91)`` class logits are already
``(samples, C)``, so each RPN proposal is one sample (as SAR-seg treats a pixel,
SAR-det a query). Adapts the backbone BN affine (real BatchNorm here).

SAM needs **two forwards** per step (perturb weights, recompute). On a two-stage
detector the RPN proposal *count* changes after the perturbation, so the base
SAR loop's ``reliable & (...)`` would compare mismatched-length masks. We
override the loop to **pin the first forward's proposals** and reuse them via
``head_on`` for the perturbed second forward, so both share one proposal set.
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
from ._common import softmax_entropy_per_sample
from .sar import SARClassification


@register_adapter("sar", task_type="detection", arch="faster_rcnn")
class SARDetectionRCNN(SARClassification):
    task_type = "detection"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        # See EATADetectionRCNN: keep eval-stat BN (source running stats) so the
        # batch-1 online protocol doesn't collapse on batch statistics.
        bb = model.backbone if hasattr(model, "backbone") else model
        self._bn_snap = snapshot_bn_running_stats(bb)
        super().__init__(model, config)
        restore_bn_running_stats(self.backbone, self._bn_snap)

    def reset(self) -> None:
        super().reset()
        restore_bn_running_stats(self.backbone, self._bn_snap)

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self.optimizer.zero_grad()
            cl, _ = self.model(x)                       # first forward
            c = self.model._cache
            pin = (c["image_tensors"], c["proposals"], c["image_sizes"])
            ent = softmax_entropy_per_sample(cl, dim=-1)
            reliable = ent < self._margin(cl)
            if not bool(reliable.any()):
                continue
            ent[reliable].mean().backward()
            self.optimizer.first_step(zero_grad=True)

            # Second forward on the SAME pinned proposals (perturbed weights).
            cl2, _br, *_ = self.model.head_on(self.model.detector, *pin)
            ent2 = softmax_entropy_per_sample(cl2, dim=-1)
            reliable2 = reliable & (ent2 < self._margin(cl2))
            if not bool(reliable2.any()):
                self.optimizer.restore(zero_grad=True)
                continue
            loss2 = ent2[reliable2].mean()
            value = float(loss2.detach().item())
            self.ema = (value if self.ema is None
                        else self.ema_decay * self.ema
                        + (1.0 - self.ema_decay) * value)
            loss2.backward()
            self.optimizer.second_step(zero_grad=True)
            if self.ema < self.reset_constant_em:
                self.reset()
                break

        with torch.no_grad():
            self.model(x)
            return self.model.predict()
