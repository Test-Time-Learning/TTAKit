"""SANTA-style source-anchored feature consistency adaptation."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    FeatureLogitExtractor,
    backbone_of,
    clone_state,
    configure_for_norm_tta,
    l2_normalize,
    named_tta_params,
    symmetric_cross_entropy,
    tensor_augment,
)
from .base import TTAMethod


@register_adapter("santa", task_type="classification")
class SANTAClassification(TTAMethod):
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
        self.lambda_ce_trg = float(config.get("lambda_ce_trg", 1.0))
        self.lambda_cont = float(config.get("lambda_cont", 1.0))
        self.temperature = float(config.get("temperature", 0.1))
        self.param_selector = str(config.get("param_selector",
                                             self.tta_param_selector))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))
        self.hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.noise_std = float(config.get("augment_noise_std", 0.0))
        self.translate = int(config.get("augment_translate", 0))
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
                f"SANTA found no trainable params for selector "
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

        self.anchor = copy.deepcopy(self.backbone)
        self.anchor.eval()
        self.anchor.requires_grad_(False)
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        self.anchor_extractor = FeatureLogitExtractor(
            _BackboneSource(self.anchor),
            self.anchor,
        )

    def _prototype_contrast(
        self,
        feats: torch.Tensor,
        aug_feats: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.extractor.classifier_weight
        if weight is None or weight.shape[-1] != feats.shape[-1]:
            return feats.new_zeros(())
        proto = l2_normalize(weight.to(feats), dim=-1)
        feat_norm = l2_normalize(feats, dim=-1)
        aug_norm = l2_normalize(aug_feats, dim=-1)
        nearest = feat_norm.matmul(proto.t()).argmax(dim=-1)
        temp = max(self.temperature, 1e-6)
        logits = feat_norm.matmul(proto.t()) / temp
        logits_aug = aug_norm.matmul(proto.t()) / temp
        return 0.5 * (
            F.cross_entropy(logits, nearest)
            + F.cross_entropy(logits_aug, nearest)
        )

    def _adapt_once(self, x: torch.Tensor) -> None:
        aug_x = tensor_augment(
            x,
            hflip_prob=self.hflip_prob,
            noise_std=self.noise_std,
            translate=self.translate,
        )
        logits, feats = self.extractor(x)
        logits_aug, feats_aug = self.extractor(aug_x)
        with torch.no_grad():
            anchor_logits, _ = self.anchor_extractor(x)
        loss_self = 0.5 * (
            symmetric_cross_entropy(logits, anchor_logits, dim=-1)
            + symmetric_cross_entropy(logits_aug, anchor_logits, dim=-1)
        )
        loss_cont = self._prototype_contrast(feats, feats_aug)
        loss = self.lambda_ce_trg * loss_self + self.lambda_cont * loss_cont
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
        self.anchor.load_state_dict(self._source_state, strict=False)
        self.anchor.eval()
        self.anchor.requires_grad_(False)


class _BackboneSource(SourceModel):
    def __init__(self, backbone):
        spec = type("_Spec", (), {"num_classes": 0})()
        super().__init__(spec)  # type: ignore[arg-type]
        self.backbone = backbone

    def forward(self, x: torch.Tensor):
        return self.backbone(x)

    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        return raw_inputs

    def tta_params(self, selector: str):
        return iter(())
