"""MEMO: marginal entropy minimization over test-time augmentations."""
from __future__ import annotations

import copy
import math
from typing import Any

import torch

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    backbone_of,
    clone_state,
    configure_for_norm_tta,
    named_tta_params,
    tensor_augment,
)
from .base import TTAMethod


def _marginal_entropy(logits: torch.Tensor, groups: int) -> torch.Tensor:
    batch = logits.shape[0] // groups
    log_probs = torch.log_softmax(logits.view(groups, batch, -1), dim=-1)
    avg_log_probs = torch.logsumexp(log_probs, dim=0) - math.log(groups)
    avg_probs = avg_log_probs.exp()
    return -(avg_probs * avg_log_probs).sum(dim=-1).mean()


@register_adapter("memo", task_type="classification")
class MEMOClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "all"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.momentum = float(config.get("momentum", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.augmentations = int(config.get("augmentations", 8))
        self.episodic = bool(config.get("episodic", True))
        self.hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.noise_std = float(config.get("augment_noise_std", 0.0))
        self.translate = int(config.get("augment_translate", 0))
        self.param_selector = str(config.get("param_selector",
                                             self.tta_param_selector))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))
        if "max_batch_size" in config:
            self.max_batch_size = int(config["max_batch_size"])

        self.backbone = backbone_of(model)
        configure_for_norm_tta(
            self.backbone,
            train_all=(self.param_selector == "all"),
        )
        self._source_state = clone_state(self.backbone)
        named_params = named_tta_params(
            self.backbone, self.param_selector, self.skip_keywords
        )
        if not named_params:
            raise RuntimeError(
                f"MEMO found no trainable params for selector "
                f"{self.param_selector!r}."
            )
        for _, param in self.backbone.named_parameters():
            param.requires_grad_(False)
        for _, param in named_params:
            param.requires_grad_(True)

        self.optimizer = torch.optim.SGD(
            [param for _, param in named_params],
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

    def _augment_stack(self, x: torch.Tensor) -> torch.Tensor:
        # Official MEMO builds the marginal over N *pure augmented* views only
        # (`[aug(image) for _ in range(B)]`) — no clean copy. Including the clean
        # view biases the marginal toward the un-augmented (already-confident)
        # prediction, which on corrupted data just sharpens the wrong label.
        views = [
            tensor_augment(
                x,
                hflip_prob=self.hflip_prob,
                noise_std=self.noise_std,
                translate=self.translate,
            )
            for _ in range(max(1, self.augmentations))
        ]
        return torch.cat(views, dim=0)

    def _adapt_once(self, x: torch.Tensor) -> None:
        x_aug = self._augment_stack(x)
        logits = self.model(x_aug)
        loss = _marginal_entropy(logits, self.augmentations)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            logits = self.model(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
