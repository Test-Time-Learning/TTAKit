"""AdaBN / test-time normalization baseline.

The adapter performs prediction in train mode with BatchNorm layers forced
to use target-batch statistics. It does not backpropagate or mutate affine
parameters, making it a useful low-risk baseline.
"""
from __future__ import annotations

from typing import Any

import torch

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import BN_LAYERS, backbone_of, clone_state
from .base import TTAMethod


@register_adapter("adabn", task_type="classification")
class AdaBNClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = False
    requires_source_data = False
    tta_param_selector = "none"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.backbone = backbone_of(model)
        self._source_state = clone_state(self.backbone)
        self._configure()

    def _configure(self) -> None:
        self.backbone.train()
        self.backbone.requires_grad_(False)
        for module in self.backbone.modules():
            if isinstance(module, BN_LAYERS):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        logits = self.model(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self._configure()
