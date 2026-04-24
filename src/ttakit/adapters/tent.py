"""TENT (Wang et al., ICLR 2021): test-time entropy minimization.

One file, three registrations. Shared core in `_TENTBase`; task-specific
subclasses only differ in how they read logits out of the source model's
forward and how they wrap the prediction.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import (
    ClassificationPrediction,
    DetectionPrediction,
    SegmentationPrediction,
)
from .base import TTAMethod
from .mixins import BNAdaptMixin, EntropyMinMixin


class _TENTBase(BNAdaptMixin, EntropyMinMixin, TTAMethod):
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.momentum = float(config.get("momentum", 0.9))

        backbone = model.backbone if hasattr(model, "backbone") else model
        self._bn_configure(backbone)
        self._bn_snapshot(backbone)

        params = list(model.tta_params(self.tta_param_selector))
        if not params:
            raise RuntimeError(
                "TENT found no trainable BN/LN/GN affine params. "
                "Source model needs at least one such layer."
            )
        self.optimizer = torch.optim.SGD(
            params, lr=self.lr, momentum=self.momentum
        )
        self._pristine_optimizer_state = self.optimizer.state_dict()

    # Subclasses override these three hooks only.
    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits suitable for entropy minimization over `dim=-1`."""
        raise NotImplementedError

    def _entropy_dim(self) -> int:
        """Axis to softmax over. -1 for cls; 1 for seg (B,C,H,W)."""
        return -1

    def _wrap(self, logits: torch.Tensor):
        raise NotImplementedError

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            logits = self._forward_logits(x)
            loss = self._softmax_entropy(logits, dim=self._entropy_dim())
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        with torch.no_grad():
            logits = self._forward_logits(x)
        return self._wrap(logits)

    def reset(self) -> None:
        backbone = (self.model.backbone if hasattr(self.model, "backbone")
                    else self.model)
        self._bn_restore(backbone)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)


@register_adapter("tent", task_type="classification")
class TENTClassification(_TENTBase):
    task_type = "classification"

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)  # (B, C)

    def _entropy_dim(self) -> int:
        return -1

    def _wrap(self, logits: torch.Tensor) -> ClassificationPrediction:
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )


@register_adapter("tent", task_type="segmentation")
class TENTSegmentation(_TENTBase):
    task_type = "segmentation"

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)  # (B, C, H, W)

    def _entropy_dim(self) -> int:
        return 1

    def _wrap(self, logits: torch.Tensor) -> SegmentationPrediction:
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())


@register_adapter("tent", task_type="detection")
class TENTDetection(_TENTBase):
    """Detection TENT is non-trivial (which logits? per-box? per-proposal?).
    We scaffold registration so `get_adapter('tent', 'detection')` succeeds,
    but the body is deferred to M5. Calling `adapt_and_predict` raises.
    """
    task_type = "detection"

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "TENT for detection is scheduled for M5. The right axis to "
            "entropy-minimize over (class logits per proposal? per pixel?) "
            "depends on the detector head and must be co-designed with the "
            "transformers/ultralytics loader."
        )

    def _wrap(self, logits: torch.Tensor) -> DetectionPrediction:
        raise NotImplementedError
