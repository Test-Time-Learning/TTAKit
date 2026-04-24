"""Classification metric: top-1 error, top-1 accuracy, per-class counts.

Keeping it streaming (no stored per-batch predictions) matters because
continual pipelines can iterate hundreds of thousands of samples.
"""
from __future__ import annotations

from typing import Optional

import torch

from ..registry import register_metric
from ..specs import ClassificationLabel, ClassificationPrediction
from .base import BaseMetric, set_default_metric_for_task


@register_metric("classification_error")
class ClassificationErrorMetric(BaseMetric):
    def reset(self) -> None:
        self._n: int = 0
        self._correct: int = 0
        self._per_class_total = torch.zeros(self.num_classes, dtype=torch.long)
        self._per_class_correct = torch.zeros(self.num_classes, dtype=torch.long)

    def update(self, preds: ClassificationPrediction,
               labels: ClassificationLabel) -> None:
        p = preds.class_ids.detach().cpu()
        y = labels.class_ids.detach().cpu()
        if p.shape != y.shape:
            raise ValueError(f"pred/label shape mismatch: {p.shape} vs {y.shape}")
        correct = (p == y)
        self._n += int(y.numel())
        self._correct += int(correct.sum().item())
        # Per-class bookkeeping — tolerant of preds outside [0, C).
        mask = (y >= 0) & (y < self.num_classes)
        y_in = y[mask]
        c_in = correct[mask]
        if y_in.numel():
            self._per_class_total.index_add_(
                0, y_in, torch.ones_like(y_in, dtype=torch.long)
            )
            self._per_class_correct.index_add_(
                0, y_in, c_in.to(torch.long)
            )

    def compute(self) -> dict:
        if self._n == 0:
            return {"samples": 0, "accuracy": 0.0, "error": 0.0}
        acc = self._correct / self._n
        per_class_acc = (self._per_class_correct.float()
                         / self._per_class_total.clamp_min(1).float())
        # Macro accuracy only over classes that were actually seen.
        seen = self._per_class_total > 0
        macro = float(per_class_acc[seen].mean().item()) if seen.any() else 0.0
        return {
            "samples": self._n,
            "accuracy": float(acc) * 100.0,
            "error": (1.0 - float(acc)) * 100.0,
            "macro_accuracy": macro * 100.0,
        }


set_default_metric_for_task("classification", ClassificationErrorMetric)
