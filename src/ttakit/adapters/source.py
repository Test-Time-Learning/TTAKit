"""Source baseline: no adaptation. This is the reference row for every
leaderboard — any adapter that can't beat Source has no reason to exist.

One file covers all three task types because the logic is trivial:
forward the input, wrap the output in the task-appropriate Prediction.
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ..specs import (
    ClassificationPrediction,
    DetectionPrediction,
    SegmentationPrediction,
)
from .base import TTAMethod


class _SourceBase(TTAMethod):
    is_online = True
    requires_gradient = False
    requires_source_data = False
    tta_param_selector = "none"

    def reset(self) -> None:
        pass


@register_adapter("source", task_type="classification")
class SourceClassification(_SourceBase):
    task_type = "classification"

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        logits = self.model(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1),
            logits=logits,
        )


@register_adapter("source", task_type="detection")
class SourceDetection(_SourceBase):
    task_type = "detection"

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> DetectionPrediction:
        # The detection source model's forward is loader-defined.
        # Loaders that target this adapter must return a DetectionPrediction
        # or a tuple (boxes, class_ids, scores, masks?) — this baseline
        # does not normalize; task-specific loaders do.
        out = self.model(x)
        if isinstance(out, DetectionPrediction):
            return out
        boxes, class_ids, scores, *rest = out
        masks = rest[0] if rest else None
        return DetectionPrediction(
            boxes=list(boxes), class_ids=list(class_ids),
            scores=list(scores), masks=masks,
        )


@register_adapter("source", task_type="segmentation")
class SourceSegmentation(_SourceBase):
    task_type = "segmentation"

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> SegmentationPrediction:
        logits = self.model(x)  # (B, C, H, W)
        return SegmentationPrediction(class_map=logits.argmax(dim=1))
