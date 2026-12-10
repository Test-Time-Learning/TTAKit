"""DeYO: entropy minimization with destructive-transform PLPD filtering."""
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
    destructive_augment,
    named_tta_params,
    softmax_entropy_per_sample,
)
from .base import TTAMethod


@register_adapter("deyo", task_type="classification")
class DeYOClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.momentum = float(config.get("momentum", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.deyo_margin = config.get("deyo_margin")
        self.deyo_margin_factor = float(config.get("deyo_margin_factor", 0.5))
        self.margin_e0 = config.get("margin_e0")
        self.margin_e0_factor = float(config.get("margin_e0_factor", 0.4))
        self.filter_ent = bool(config.get("filter_ent", True))
        self.filter_plpd = bool(config.get("filter_plpd", True))
        self.plpd_threshold = float(config.get("plpd_threshold", 0.0))
        self.reweight_ent = float(config.get("reweight_ent", 1.0))
        self.reweight_plpd = float(config.get("reweight_plpd", 1.0))
        self.aug_type = str(config.get("aug_type", "occ"))
        self.occlusion_ratio = float(config.get("occlusion_ratio", 0.25))
        self.patch_len = int(config.get("patch_len", 4))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))

        self.backbone = backbone_of(model)
        configure_for_norm_tta(self.backbone, train_all=False)
        self._source_state = clone_state(self.backbone)
        named_params = named_tta_params(
            self.backbone, self.tta_param_selector, self.skip_keywords
        )
        if not named_params:
            raise RuntimeError(
                "DeYO found no trainable BN/LN/GN affine params."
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

    def _entropy_margin(self, logits: torch.Tensor) -> float:
        if self.deyo_margin is not None:
            return float(self.deyo_margin)
        return self.deyo_margin_factor * math.log(int(logits.shape[-1]))

    def _weight_margin(self, logits: torch.Tensor) -> float:
        if self.margin_e0 is not None:
            return float(self.margin_e0)
        return self.margin_e0_factor * math.log(int(logits.shape[-1]))

    def _adapt_once(self, x: torch.Tensor) -> None:
        logits = self.model(x)
        entropies = softmax_entropy_per_sample(logits, dim=-1)
        if self.filter_ent:
            keep1 = entropies < self._entropy_margin(logits)
        else:
            keep1 = torch.ones_like(entropies, dtype=torch.bool)
        if not bool(keep1.any()):
            self.optimizer.zero_grad(set_to_none=True)
            return

        x_prime = destructive_augment(
            x[keep1],
            aug_type=self.aug_type,
            occlusion_ratio=self.occlusion_ratio,
            patch_len=self.patch_len,
        )
        with torch.no_grad():
            logits_prime = self.model(x_prime)
        probs = torch.softmax(logits[keep1], dim=-1)
        probs_prime = torch.softmax(logits_prime, dim=-1)
        cls = probs.argmax(dim=-1, keepdim=True)
        plpd = probs.gather(1, cls).squeeze(1) - probs_prime.gather(1, cls).squeeze(1)
        if self.filter_plpd:
            keep2 = plpd > self.plpd_threshold
        else:
            keep2 = torch.ones_like(plpd, dtype=torch.bool)
        selected_entropy = entropies[keep1][keep2]
        selected_plpd = plpd[keep2]
        if selected_entropy.numel() == 0:
            self.optimizer.zero_grad(set_to_none=True)
            return

        coeff = selected_entropy.new_zeros(selected_entropy.shape)
        if self.reweight_ent:
            coeff = coeff + self.reweight_ent * torch.exp(
                (self._weight_margin(logits) - selected_entropy.detach()).clamp(max=20.0)
            )
        if self.reweight_plpd:
            coeff = coeff + self.reweight_plpd * torch.exp(
                selected_plpd.detach().clamp(max=20.0)
            )
        if not self.reweight_ent and not self.reweight_plpd:
            coeff = torch.ones_like(selected_entropy)
        loss = (selected_entropy * coeff).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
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
