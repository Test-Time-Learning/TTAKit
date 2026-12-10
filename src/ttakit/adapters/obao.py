"""OBAO-style online CTTA with replay and class-relation preservation."""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    FeatureLogitExtractor,
    BN_LAYERS,
    backbone_of,
    clone_state,
    named_tta_params,
    softmax_entropy_per_sample,
    symmetric_cross_entropy,
    tensor_augment,
)
from .base import TTAMethod


@dataclass
class _ReplayItem:
    x: torch.Tensor
    y: int
    entropy: float


class _EntropyReplay:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.items: list[_ReplayItem] = []

    def add(self, x: torch.Tensor, y: torch.Tensor, entropy: torch.Tensor) -> None:
        for idx in range(x.shape[0]):
            item = _ReplayItem(
                x=x[idx].detach().cpu(),
                y=int(y[idx].item()),
                entropy=float(entropy[idx].item()),
            )
            if len(self.items) < self.capacity:
                self.items.append(item)
                continue
            worst = max(range(len(self.items)), key=lambda i: self.items[i].entropy)
            if item.entropy < self.items[worst].entropy:
                self.items[worst] = item

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.items:
            return None, None
        count = min(batch_size, len(self.items))
        items = random.sample(self.items, count)
        xs = torch.stack([item.x for item in items], dim=0).to(device)
        ys = torch.tensor([item.y for item in items], device=device, dtype=torch.long)
        return xs, ys


@register_adapter("obao", task_type="classification")
class OBAOClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "all"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.optimizer_name = str(config.get("optimizer", "adam")).lower()
        self.momentum = float(config.get("momentum", 0.9))
        self.beta = float(config.get("beta", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.lambda_ce_trg = float(config.get("lambda_ce_trg", 1.0))
        self.lambda_ce_low_ent = float(config.get("lambda_ce_low_ent", 1.0))
        self.lambda_crp = float(config.get("lambda_crp", 1.0))
        self.entropy_margin_factor = float(config.get("entropy_margin_factor", 0.1))
        self.buffer_size = int(config.get("buffer_size", 1024))
        self.buffer_batch_size = int(config.get("buffer_batch_size", 64))
        self.restore_prob = float(config.get("restore_prob", 0.0))
        self.param_selector = str(config.get("param_selector",
                                             self.tta_param_selector))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))
        self.hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.noise_std = float(config.get("augment_noise_std", 0.0))
        if "max_batch_size" in config:
            self.max_batch_size = int(config["max_batch_size"])

        self.backbone = backbone_of(model)
        self._configure_model()
        self._source_state = clone_state(self.backbone)
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        classifier_params = set()
        if self.extractor.classifier is not None:
            classifier_params = {
                id(param)
                for param in self.extractor.classifier.parameters()
            }
        named_params = [
            (name, param)
            for name, param in named_tta_params(
                self.backbone,
                self.param_selector,
                self.skip_keywords,
            )
            if id(param) not in classifier_params
        ]
        if not named_params:
            raise RuntimeError(
                f"OBAO found no trainable params for selector "
                f"{self.param_selector!r}."
            )
        self._train_param_names = [name for name, _ in named_params]
        self._source_params = {
            name: param.detach().clone()
            for name, param in self.backbone.named_parameters()
        }
        for _, param in self.backbone.named_parameters():
            param.requires_grad_(False)
        for _, param in named_params:
            param.requires_grad_(True)
        self.optimizer = self._build_optimizer([param for _, param in named_params])
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.memory = _EntropyReplay(self.buffer_size)
        self.num_classes = int(model.spec.num_classes or config.get("num_classes") or 0)
        if self.num_classes <= 0:
            self.num_classes = self._infer_num_classes()
        self.class_relation = self._initial_class_relation()

    def _configure_model(self) -> None:
        """Match OBAO's official eval-mode setup with test-time BN stats."""
        self.backbone.eval()
        self.backbone.requires_grad_(self.param_selector == "all")
        for module in self.backbone.modules():
            if isinstance(module, BN_LAYERS):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None
                if module.weight is not None:
                    module.weight.requires_grad_(True)
                if module.bias is not None:
                    module.bias.requires_grad_(True)
            elif isinstance(module, nn.BatchNorm1d):
                module.train()

    def _build_optimizer(self, params: list[torch.nn.Parameter]):
        if self.optimizer_name == "adam":
            return torch.optim.Adam(
                params,
                lr=self.lr,
                betas=(self.beta, 0.999),
                weight_decay=self.weight_decay,
            )
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
            )
        raise ValueError(f"Unsupported OBAO optimizer {self.optimizer_name!r}.")

    def _infer_num_classes(self) -> int:
        weight = self.extractor.classifier_weight
        if weight is not None:
            return int(weight.shape[0])
        with torch.no_grad():
            for module in reversed(list(self.backbone.modules())):
                if isinstance(module, torch.nn.Linear):
                    return int(module.out_features)
        raise RuntimeError("OBAO could not infer num_classes.")

    def _initial_class_relation(self) -> torch.Tensor | None:
        weight = self.extractor.classifier_weight
        if weight is None:
            return None
        proto = F.normalize(weight.detach().float(), dim=-1)
        sim = proto.matmul(proto.t())
        eye = torch.eye(sim.shape[0], device=sim.device)
        return eye + (1.0 - eye) * sim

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
    def _stochastic_restore(self) -> None:
        if self.restore_prob <= 0:
            return
        for name, param in self.backbone.named_parameters():
            if name not in self._train_param_names:
                continue
            source = self._source_params[name].to(param)
            mask = torch.rand_like(param, dtype=torch.float32) < self.restore_prob
            param.data.copy_(torch.where(mask, source, param.data))

    def _class_relation_loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if self.class_relation is None or features.numel() == 0:
            return features.new_zeros(())
        present = labels.unique(sorted=True)
        if present.numel() < 2:
            return features.new_zeros(())
        protos = []
        kept = []
        for label in present:
            mask = labels == label
            if bool(mask.any()):
                protos.append(features[mask].mean(dim=0))
                kept.append(int(label.item()))
        if len(protos) < 2:
            return features.new_zeros(())
        proto = F.normalize(torch.stack(protos, dim=0), dim=-1)
        sim = proto.matmul(proto.t())
        target = self.class_relation.to(sim)[kept][:, kept]
        numerator = (target * sim).sum()
        denom = torch.sqrt(target.pow(2).sum() * sim.pow(2).sum()).clamp_min(1e-6)
        return -numerator / denom

    def _adapt_once(self, x: torch.Tensor) -> None:
        aug_x = tensor_augment(
            x,
            hflip_prob=self.hflip_prob,
            noise_std=self.noise_std,
        )
        logits, _ = self.extractor(x)
        logits_aug, _ = self.extractor(aug_x)
        with torch.no_grad():
            teacher_logits = self.teacher(x)
            ensemble = logits.detach() + teacher_logits
            pseudo = ensemble.argmax(dim=-1)
            entropy = softmax_entropy_per_sample(logits.detach(), dim=-1)
            low_entropy = entropy < self.entropy_margin_factor * math.log(
                self.num_classes
            )
            if bool(low_entropy.any()):
                self.memory.add(x[low_entropy], pseudo[low_entropy], entropy[low_entropy])

        loss_self = 0.5 * (
            symmetric_cross_entropy(logits, teacher_logits, dim=-1)
            + symmetric_cross_entropy(logits_aug, teacher_logits, dim=-1)
        )
        loss = self.lambda_ce_trg * loss_self

        mem_x, mem_y = self.memory.sample(self.buffer_batch_size, x.device)
        if mem_x is not None and mem_y is not None and self.lambda_ce_low_ent > 0:
            logits_mem, feats_mem = self.extractor(mem_x)
            loss = loss + self.lambda_ce_low_ent * F.cross_entropy(
                logits_mem,
                mem_y,
            )
            if self.lambda_crp > 0:
                loss = loss + self.lambda_crp * self._class_relation_loss(
                    feats_mem,
                    mem_y,
                )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self._update_teacher()
        self._stochastic_restore()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            logits = self.model(x) + self.teacher(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher.load_state_dict(self._source_state, strict=False)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.memory = _EntropyReplay(self.buffer_size)
