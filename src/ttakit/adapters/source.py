"""Source baseline: no adaptation. This is the reference row for every
leaderboard — any adapter that can't beat Source has no reason to exist.

Classification + the shared ``_SourceBase`` core live here. Task variants are in
their own files so developing one task never changes another's
``adapter_code_hash``: segmentation in ``source_seg.py``, detection in
``source_det.py`` (both subclass ``_SourceBase`` from here).
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from ..specs import ClassificationPrediction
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
