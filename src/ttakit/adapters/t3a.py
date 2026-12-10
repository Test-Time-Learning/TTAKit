"""T3A: test-time template adjustment.

T3A is parameter-free: it stores low-entropy feature prototypes observed
online and builds a temporary linear classifier from the selected supports.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    FeatureLogitExtractor,
    backbone_of,
    l2_normalize,
    softmax_entropy_per_sample,
)
from .base import TTAMethod


@register_adapter("t3a", task_type="classification")
class T3AClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = False
    requires_source_data = False
    tta_param_selector = "none"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.backbone = backbone_of(model)
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        if self.extractor.classifier is None:
            raise RuntimeError(
                "T3A needs a final nn.Linear classifier to initialize supports."
            )
        self.num_classes = int(
            config.get("num_classes")
            or model.spec.num_classes
            or self.extractor.classifier.out_features
        )
        self.filter_k = int(config.get("filter_k", config.get("filter_K", 100)))
        self.max_supports = int(config.get("max_supports", 20000))
        self._init_warmup_supports()

    def _init_warmup_supports(self) -> None:
        classifier = self.extractor.classifier
        assert classifier is not None
        supports = classifier.weight.detach().clone()
        logits = classifier(supports)
        labels = F.one_hot(
            logits.argmax(dim=-1),
            num_classes=self.num_classes,
        ).float()
        entropies = softmax_entropy_per_sample(logits, dim=-1).detach()
        self._warmup_supports = supports
        self._warmup_labels = labels
        self._warmup_entropies = entropies
        self.supports = supports
        self.labels = labels
        self.entropies = entropies

    def _append_supports(self, feats: torch.Tensor, logits: torch.Tensor) -> None:
        probs = torch.softmax(logits.detach(), dim=-1)
        labels = F.one_hot(
            probs.argmax(dim=-1),
            num_classes=self.num_classes,
        ).to(dtype=feats.dtype)
        entropies = softmax_entropy_per_sample(logits.detach(), dim=-1)
        self.supports = torch.cat([self.supports.to(feats), feats.detach()], dim=0)
        self.labels = torch.cat([self.labels.to(feats), labels], dim=0)
        self.entropies = torch.cat([self.entropies.to(feats), entropies], dim=0)
        if self.max_supports > 0 and self.supports.shape[0] > self.max_supports:
            keep = torch.argsort(self.entropies)[:self.max_supports]
            self.supports = self.supports[keep]
            self.labels = self.labels[keep]
            self.entropies = self.entropies[keep]

    def _select_supports(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.filter_k < 0:
            return self.supports, self.labels
        indices = []
        y_hat = self.labels.argmax(dim=-1)
        all_idx = torch.arange(self.entropies.shape[0], device=self.entropies.device)
        for class_id in range(self.num_classes):
            class_idx = all_idx[y_hat == class_id]
            if class_idx.numel() == 0:
                continue
            order = torch.argsort(self.entropies[class_idx])
            indices.append(class_idx[order[:self.filter_k]])
        if not indices:
            return self.supports, self.labels
        keep = torch.cat(indices, dim=0)
        self.supports = self.supports[keep]
        self.labels = self.labels[keep]
        self.entropies = self.entropies[keep]
        return self.supports, self.labels

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        source_logits, feats = self.extractor(x)
        self._append_supports(feats, source_logits)
        supports, labels = self._select_supports()
        supports = l2_normalize(supports, dim=1)
        weights = supports.t().matmul(labels.to(supports))
        logits = feats.matmul(l2_normalize(weights, dim=0))
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.supports = self._warmup_supports.detach().clone()
        self.labels = self._warmup_labels.detach().clone()
        self.entropies = self._warmup_entropies.detach().clone()
