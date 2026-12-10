"""RoTTA: robust test-time adaptation in dynamic streams."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    BN_LAYERS,
    backbone_of,
    clone_state,
    soft_cross_entropy_per_sample,
    tensor_augment,
)
from .base import TTAMethod


class _RobustBN(nn.Module):
    def __init__(self, bn: nn.modules.batchnorm._BatchNorm, alpha: float):
        super().__init__()
        self.alpha = alpha
        self.eps = bn.eps
        mean = bn.running_mean
        var = bn.running_var
        if mean is None:
            mean = torch.zeros(bn.num_features)
        if var is None:
            var = torch.ones(bn.num_features)
        self.register_buffer("source_mean", mean.detach().clone())
        self.register_buffer("source_var", var.detach().clone())
        self.weight = nn.Parameter(
            bn.weight.detach().clone()
            if bn.weight is not None else torch.ones(bn.num_features)
        )
        self.bias = nn.Parameter(
            bn.bias.detach().clone()
            if bn.bias is not None else torch.zeros(bn.num_features)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            dims = [0] + list(range(2, x.ndim))
            batch_var, batch_mean = torch.var_mean(x, dim=dims, unbiased=False)
            mean = (1.0 - self.alpha) * self.source_mean + self.alpha * batch_mean
            var = (1.0 - self.alpha) * self.source_var + self.alpha * batch_var
            self.source_mean.copy_(mean.detach())
            self.source_var.copy_(var.detach())
        else:
            mean = self.source_mean
            var = self.source_var
        shape = (1, -1) + (1,) * max(0, x.ndim - 2)
        mean = mean.view(*shape)
        var = var.view(*shape)
        weight = self.weight.view(*shape)
        bias = self.bias.view(*shape)
        return (x - mean) / torch.sqrt(var + self.eps) * weight + bias


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    if not name:
        raise ValueError("Cannot replace root module")
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


@dataclass
class _MemoryItem:
    data: torch.Tensor
    label: int
    uncertainty: float
    age: int = 0


class _CSTUMemory:
    def __init__(self, capacity: int, num_classes: int,
                 lambda_t: float, lambda_u: float):
        self.capacity = capacity
        self.num_classes = num_classes
        self.per_class = max(1.0, capacity / max(1, num_classes))
        self.lambda_t = lambda_t
        self.lambda_u = lambda_u
        self.data: list[list[_MemoryItem]] = [[] for _ in range(num_classes)]

    def _score(self, item: _MemoryItem) -> float:
        age = item.age / max(1, self.capacity)
        uncertainty = item.uncertainty / max(1e-6, math.log(self.num_classes))
        return self.lambda_t / (1.0 + math.exp(-age)) + self.lambda_u * uncertainty

    def _occupancy(self) -> int:
        return sum(len(items) for items in self.data)

    def _majority_classes(self) -> list[int]:
        counts = [len(items) for items in self.data]
        max_count = max(counts) if counts else 0
        return [idx for idx, count in enumerate(counts) if count == max_count]

    def _remove_from(self, classes: list[int], new_item: _MemoryItem) -> bool:
        worst: tuple[float, int, int] | None = None
        for class_id in classes:
            for idx, item in enumerate(self.data[class_id]):
                score = self._score(item)
                if worst is None or score >= worst[0]:
                    worst = (score, class_id, idx)
        if worst is None:
            return True
        if worst[0] > self._score(new_item):
            _, class_id, idx = worst
            self.data[class_id].pop(idx)
            return True
        return False

    def add(self, item: _MemoryItem) -> None:
        label = max(0, min(self.num_classes - 1, item.label))
        class_items = self.data[label]
        if len(class_items) < self.per_class:
            if self._occupancy() < self.capacity:
                class_items.append(item)
            elif self._remove_from(self._majority_classes(), item):
                class_items.append(item)
        elif self._remove_from([label], item):
            class_items.append(item)
        for class_list in self.data:
            for old in class_list:
                old.age += 1

    def tensors(self, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor]:
        xs = []
        ages = []
        for class_list in self.data:
            for item in class_list:
                xs.append(item.data.to(device))
                ages.append(item.age / max(1, self.capacity))
        if not xs:
            return None, torch.empty(0, device=device)
        return torch.stack(xs, dim=0), torch.tensor(ages, device=device)


@register_adapter("rotta", task_type="classification")
class RoTTAClassification(TTAMethod):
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
        self.alpha = float(config.get("alpha", 0.05))
        self.teacher_momentum = float(config.get("teacher_momentum", 0.001))
        self.memory_size = int(config.get("memory_size", 64))
        self.update_frequency = int(config.get("update_frequency",
                                                self.memory_size))
        self.lambda_t = float(config.get("lambda_t", 1.0))
        self.lambda_u = float(config.get("lambda_u", 1.0))
        self.hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.noise_std = float(config.get("augment_noise_std", 0.0))
        self.num_classes = int(config.get("num_classes")
                               or model.spec.num_classes
                               or 1000)

        self.backbone = backbone_of(model)
        self._replace_bn()
        self.backbone.train()
        self.backbone.requires_grad_(False)
        params = []
        for module in self.backbone.modules():
            if isinstance(module, _RobustBN):
                module.requires_grad_(True)
                params.extend([module.weight, module.bias])
        if not params:
            raise RuntimeError("RoTTA needs BatchNorm layers for RobustBN.")
        self._source_state = clone_state(self.backbone)
        self.optimizer = torch.optim.SGD(
            params,
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.memory = _CSTUMemory(
            self.memory_size,
            self.num_classes,
            self.lambda_t,
            self.lambda_u,
        )
        self.current_instance = 0

    def _replace_bn(self) -> None:
        names = [
            name for name, module in self.backbone.named_modules()
            if isinstance(module, BN_LAYERS)
        ]
        for name in names:
            module = self.backbone.get_submodule(name)
            _set_submodule(self.backbone, name, _RobustBN(module, self.alpha))

    @staticmethod
    def _timeliness_weight(ages: torch.Tensor) -> torch.Tensor:
        return torch.exp(-ages) / (1.0 + torch.exp(-ages))

    @torch.no_grad()
    def _update_teacher(self) -> None:
        for teacher_param, student_param in zip(
            self.teacher.parameters(), self.backbone.parameters()
        ):
            teacher_param.data.mul_(1.0 - self.teacher_momentum).add_(
                student_param.data,
                alpha=self.teacher_momentum,
            )

    def _update_model(self, device: torch.device) -> None:
        memory_x, ages = self.memory.tensors(device)
        if memory_x is None:
            return
        self.backbone.train()
        # RoTTA: the teacher (EMA model) must run in train mode here so its
        # RobustBN layers update their EMA running statistics on the memory
        # batch — this is how the prediction model (the teacher) tracks the
        # shifting test distribution. The official `update_model` sets
        # `model_ema.train()`. Without it the teacher stays frozen on
        # source-domain BN stats and the student/teacher loop diverges
        # (collapse to ~random under continual). Restored to eval at the next
        # adapt_and_predict.
        self.teacher.train()
        with torch.no_grad():
            teacher_logits = self.teacher(memory_x)
            target_probs = torch.softmax(teacher_logits, dim=-1)
        aug_x = tensor_augment(
            memory_x,
            hflip_prob=self.hflip_prob,
            noise_std=self.noise_std,
        )
        student_logits = self.model(aug_x)
        losses = soft_cross_entropy_per_sample(student_logits, target_probs, dim=-1)
        loss = (losses * self._timeliness_weight(ages).to(losses)).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self._update_teacher()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        with torch.no_grad():
            self.teacher.eval()
            logits = self.teacher(x)
            probs = torch.softmax(logits, dim=-1)
            labels = probs.argmax(dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-6))).sum(dim=-1)
        for idx in range(x.shape[0]):
            self.memory.add(
                _MemoryItem(
                    data=x[idx].detach().cpu(),
                    label=int(labels[idx].item()),
                    uncertainty=float(entropy[idx].item()),
                )
            )
            self.current_instance += 1
            if self.current_instance % max(1, self.update_frequency) == 0:
                self._update_model(x.device)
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
        self.memory = _CSTUMemory(
            self.memory_size,
            self.num_classes,
            self.lambda_t,
            self.lambda_u,
        )
        self.current_instance = 0
