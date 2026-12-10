"""BECoTTA-style input-dependent blending of low-rank experts."""
from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    FeatureLogitExtractor,
    backbone_of,
    clone_state,
    configure_for_norm_tta,
    named_tta_params,
    soft_cross_entropy,
    tensor_augment,
)
from .base import TTAMethod


@register_adapter("becotta", task_type="classification")
class BECoTTAClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "none"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.beta = float(config.get("beta", 0.9))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.num_experts = int(config.get("num_experts", 8))
        self.rank = int(config.get("rank", 8))
        self.expert_scale = float(config.get("expert_scale", 1.0))
        self.router_temperature = float(config.get("router_temperature", 1.0))
        self.lambda_ce_trg = float(config.get("lambda_ce_trg", 1.0))
        self.lambda_entropy = float(config.get("lambda_entropy", 0.1))
        self.lambda_synergy = float(config.get("lambda_synergy", 0.1))
        self.balance_weight = float(config.get("balance_weight", 1.0))
        self.train_norm = bool(config.get("train_norm", False))
        self.hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.noise_std = float(config.get("augment_noise_std", 0.0))
        if "max_batch_size" in config:
            self.max_batch_size = int(config["max_batch_size"])

        self.backbone = backbone_of(model)
        if self.train_norm:
            configure_for_norm_tta(self.backbone, train_all=False)
        else:
            self.backbone.eval()
            self.backbone.requires_grad_(False)
        self._source_state = clone_state(self.backbone)
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        if self.extractor.classifier is None:
            raise RuntimeError(
                "BECoTTA requires a final nn.Linear classifier so it can "
                "insert low-rank experts before the classifier."
            )
        classifier_weight = self.extractor.classifier.weight.detach()
        self.feature_dim = int(classifier_weight.shape[1])
        self.active_rank = max(1, min(self.rank, self.feature_dim))
        device = classifier_weight.device
        dtype = classifier_weight.dtype

        self.expert_a = nn.Parameter(
            torch.randn(
                self.num_experts,
                self.feature_dim,
                self.active_rank,
                device=device,
                dtype=dtype,
            ) * 0.01
        )
        self.expert_b = nn.Parameter(
            torch.randn(
                self.num_experts,
                self.active_rank,
                self.feature_dim,
                device=device,
                dtype=dtype,
            ) * 0.02   # nonzero up-proj (official SimpleAdapter trunc_normal std=.02).
                       # zeros → delta≡0 (output==source) AND ∂loss/∂expert_a≡0
                       # (dead gradient) → method never adapts.
        )
        self.router = nn.Linear(self.feature_dim, self.num_experts).to(
            device=device,
            dtype=dtype,
        )
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self._adapter_state = {
            "expert_a": self.expert_a.detach().clone(),
            "expert_b": self.expert_b.detach().clone(),
            "router": copy.deepcopy(self.router.state_dict()),
        }

        trainable = [self.expert_a, self.expert_b, *self.router.parameters()]
        if self.train_norm:
            norm_params = named_tta_params(self.backbone, "bn_affine")
            for _, param in self.backbone.named_parameters():
                param.requires_grad_(False)
            for _, param in norm_params:
                param.requires_grad_(True)
            trainable.extend([param for _, param in norm_params])
        self.optimizer = torch.optim.Adam(
            trainable,
            lr=self.lr,
            betas=(self.beta, 0.999),
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.eval()
        self.teacher.requires_grad_(False)

    def _forward_adapted(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, features = self.extractor(x)
        features = features.flatten(1) if features.ndim > 2 else features
        if features.shape[-1] != self.feature_dim:
            raise RuntimeError(
                "BECoTTA captured feature dimension "
                f"{features.shape[-1]}, expected {self.feature_dim}."
            )
        router_logits = self.router(features)
        routing = torch.softmax(
            router_logits / max(self.router_temperature, 1e-6),
            dim=-1,
        )
        low_rank = torch.einsum("bd,edr->ber", features, self.expert_a)
        deltas = torch.einsum("ber,erh->beh", low_rank, self.expert_b)
        delta = (deltas * routing.unsqueeze(-1)).sum(dim=1)
        classifier = self.extractor.classifier
        assert classifier is not None
        logits = classifier(features + self.expert_scale * delta)
        return logits, routing

    @staticmethod
    def _entropy(logits: torch.Tensor) -> torch.Tensor:
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        return -(probs * log_probs).sum(dim=-1).mean()

    def _synergy_loss(self, routing: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        assignment_entropy = -(
            routing * torch.log(routing.clamp_min(eps))
        ).sum(dim=-1).mean()
        mean_routing = routing.mean(dim=0)
        balance_entropy = -(
            mean_routing * torch.log(mean_routing.clamp_min(eps))
        ).sum()
        return assignment_entropy - self.balance_weight * balance_entropy

    @torch.no_grad()
    def _update_teacher(self) -> None:
        if not self.train_norm:
            return
        decay = 0.999
        for teacher_param, student_param in zip(
            self.teacher.parameters(), self.backbone.parameters()
        ):
            teacher_param.data.mul_(decay).add_(
                student_param.data,
                alpha=1.0 - decay,
            )

    def _adapt_once(self, x: torch.Tensor) -> None:
        aug_x = tensor_augment(
            x,
            hflip_prob=self.hflip_prob,
            noise_std=self.noise_std,
        )
        logits, routing = self._forward_adapted(x)
        logits_aug, routing_aug = self._forward_adapted(aug_x)
        with torch.no_grad():
            teacher_probs = torch.softmax(self.teacher(x), dim=-1)
        loss = self.lambda_ce_trg * 0.5 * (
            soft_cross_entropy(logits, teacher_probs, dim=-1)
            + soft_cross_entropy(logits_aug, teacher_probs, dim=-1)
        )
        if self.lambda_entropy > 0:
            loss = loss + self.lambda_entropy * self._entropy(logits)
        if self.lambda_synergy > 0:
            loss = loss + self.lambda_synergy * 0.5 * (
                self._synergy_loss(routing)
                + self._synergy_loss(routing_aug)
            )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self._update_teacher()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            logits, _ = self._forward_adapted(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.expert_a.data.copy_(self._adapter_state["expert_a"])
        self.expert_b.data.copy_(self._adapter_state["expert_b"])
        self.router.load_state_dict(self._adapter_state["router"])
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher.load_state_dict(self._source_state, strict=False)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
