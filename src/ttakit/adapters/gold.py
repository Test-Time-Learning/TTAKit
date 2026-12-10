"""GOLD: Guided Online Low-rank Directional adaptation.

This is a source-free classification implementation of Lai et al. (CVPR
2026).  It keeps the backbone mostly fixed, adapts features through a
low-rank classifier-sensitive subspace, and maintains that subspace online
with high-confidence AGOP updates.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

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


@register_adapter("gold", task_type="classification")
class GOLDClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.beta = float(config.get("beta", 0.9))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.lambda_ce_trg = float(config.get("lambda_ce_trg", 1.0))
        self.lambda_cont = float(config.get("lambda_cont", 1.0))
        self.temperature = float(config.get("temperature", 0.1))
        self.rank = int(config.get("rank", config.get("top_r", 64)))
        self.agop_momentum = float(config.get("agop_momentum",
                                              config.get("alpha", 0.1)))
        self.confidence_threshold = float(
            config.get("confidence_threshold", config.get("conf_thresh", 0.8))
        )
        self.eig_every = int(config.get("eig_every",
                                        config.get("update_every", 50)))
        self.adapter_lr_scale = float(config.get("adapter_lr_scale", 1.0))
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
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        if self.extractor.classifier is None:
            raise RuntimeError(
                "GOLD requires a final nn.Linear classifier so it can capture "
                "pre-classifier features and initialize the golden subspace."
            )

        classifier_weight = self.extractor.classifier.weight.detach()
        self.feature_dim = int(classifier_weight.shape[1])
        self.active_rank = max(1, min(self.rank, self.feature_dim))
        self.adapter_S = nn.Parameter(
            torch.zeros(
                self.active_rank,
                device=classifier_weight.device,
                dtype=classifier_weight.dtype,
            )
        )

        self._initial_agop = self._classifier_agop(classifier_weight)
        self.M_online = self._initial_agop.clone()
        self.V = torch.empty(
            self.feature_dim,
            self.active_rank,
            device=classifier_weight.device,
            dtype=torch.float32,
        )
        self._update_eig()
        self._batch_counter = 0

        named_params = named_tta_params(
            self.backbone, self.param_selector, self.skip_keywords
        )
        for _, param in self.backbone.named_parameters():
            param.requires_grad_(False)
        for _, param in named_params:
            param.requires_grad_(True)

        param_groups: list[dict[str, Any]] = []
        if named_params:
            param_groups.append(
                {
                    "params": [param for _, param in named_params],
                    "lr": self.lr,
                }
            )
        param_groups.append(
            {
                "params": [self.adapter_S],
                "lr": self.lr * self.adapter_lr_scale,
            }
        )
        self.optimizer = torch.optim.Adam(
            param_groups,
            lr=self.lr,
            betas=(self.beta, 0.999),
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.eval()
        self.teacher.requires_grad_(False)

    @staticmethod
    def _classifier_agop(weight: torch.Tensor) -> torch.Tensor:
        weight_f = weight.detach().float()
        return weight_f.t().matmul(weight_f)

    @torch.no_grad()
    def _update_teacher(self) -> None:
        for teacher_param, student_param in zip(
            self.teacher.parameters(), self.backbone.parameters()
        ):
            teacher_param.data.mul_(self.teacher_decay).add_(
                student_param.data,
                alpha=1.0 - self.teacher_decay,
            )

    @torch.no_grad()
    def _update_eig(self) -> None:
        matrix = 0.5 * (self.M_online + self.M_online.t())
        vals, vecs = torch.linalg.eigh(matrix.float())
        idx = torch.argsort(vals, descending=True)[:self.active_rank]
        self.V = vecs[:, idx].contiguous()

    def _student_forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, features = self.extractor(x)
        features = features.flatten(1) if features.ndim > 2 else features
        if features.shape[-1] != self.feature_dim:
            raise RuntimeError(
                "GOLD captured feature dimension "
                f"{features.shape[-1]}, expected {self.feature_dim}."
            )
        adapted = self._apply_adapter(features)
        classifier = self.extractor.classifier
        assert classifier is not None
        logits = classifier(adapted)
        return logits, features, adapted

    def _apply_adapter(self, features: torch.Tensor) -> torch.Tensor:
        basis = self.V.to(device=features.device, dtype=features.dtype)
        scale = (1.0 + self.adapter_S.to(features)).view(1, -1)
        projected = features.matmul(basis)
        delta = (projected * scale - projected).matmul(basis.t())
        return features + delta

    @torch.no_grad()
    def _compute_batch_agop(
        self,
        features: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor | None:
        classifier = self.extractor.classifier
        if classifier is None:
            return None
        weight = classifier.weight.detach()
        if weight.shape[-1] != features.shape[-1]:
            return None
        probs = torch.softmax(logits.detach(), dim=-1)
        max_probs, pseudo = probs.max(dim=-1)
        mask = max_probs >= self.confidence_threshold
        if int(mask.sum().item()) < 2:
            return None
        grads = weight[pseudo[mask]].float()
        return grads.t().matmul(grads) / float(grads.shape[0])

    @torch.no_grad()
    def _update_agop(self, batch_agop: torch.Tensor | None) -> None:
        if batch_agop is None:
            return
        batch_agop = batch_agop.to(self.M_online.device)
        alpha = self.agop_momentum
        self.M_online.mul_(1.0 - alpha).add_(batch_agop, alpha=alpha)
        self._batch_counter += 1
        if self._batch_counter % max(1, self.eig_every) == 0:
            self._update_eig()

    def _prototype_contrast(
        self,
        features: torch.Tensor,
        aug_features: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.extractor.classifier_weight
        if weight is None or weight.shape[-1] != features.shape[-1]:
            return features.new_zeros(())
        proto = l2_normalize(weight.to(features), dim=-1)
        feat_norm = l2_normalize(features, dim=-1)
        aug_norm = l2_normalize(aug_features, dim=-1)
        nearest = feat_norm.matmul(proto.t()).argmax(dim=-1)
        temp = max(self.temperature, 1e-6)
        logits_feat = feat_norm.matmul(proto.t()) / temp
        logits_aug = aug_norm.matmul(proto.t()) / temp
        return 0.5 * (
            F.cross_entropy(logits_feat, nearest)
            + F.cross_entropy(logits_aug, nearest)
        )

    def _adapt_once(self, x: torch.Tensor) -> None:
        aug_x = tensor_augment(
            x,
            hflip_prob=self.hflip_prob,
            noise_std=self.noise_std,
            translate=self.translate,
        )
        logits, features, adapted = self._student_forward(x)
        logits_aug, _, adapted_aug = self._student_forward(aug_x)
        with torch.no_grad():
            teacher_logits = self.teacher(x)

        loss_self = 0.5 * (
            symmetric_cross_entropy(logits, teacher_logits, dim=-1)
            + symmetric_cross_entropy(logits_aug, teacher_logits, dim=-1)
        )
        loss_cont = self._prototype_contrast(adapted, adapted_aug)
        loss = self.lambda_ce_trg * loss_self + self.lambda_cont * loss_cont

        batch_agop = self._compute_batch_agop(features.detach(), logits.detach())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self._update_agop(batch_agop)
        self._update_teacher()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            logits_student, _, _ = self._student_forward(x)
            logits_teacher = self.teacher(x)
            logits = logits_student + logits_teacher
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.adapter_S.data.zero_()
        self.M_online = self._initial_agop.clone()
        self._update_eig()
        self._batch_counter = 0
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher.load_state_dict(self._source_state, strict=False)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
