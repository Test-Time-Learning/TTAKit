"""DSS: continual TTA via dynamic sample selection."""
from __future__ import annotations

import copy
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
    soft_cross_entropy,
    tensor_augment,
)
from .base import TTAMethod


@register_adapter("dss", task_type="classification")
class DSSClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "all"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.momentum = float(config.get("momentum", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.threshold_momentum = float(config.get("threshold_momentum", 0.999))
        self.initial_threshold = config.get("initial_threshold")
        self.sharpen_temperature = float(config.get("sharpen_temperature", 0.6))
        self.negative_threshold = float(config.get("negative_threshold", 0.05))
        self.negative_weight = float(config.get("negative_weight", 1.0))
        self.positive_weight = float(config.get("positive_weight", 1.0))
        self.restore_prob = float(config.get("restore_prob", 0.01))
        self.augmentations = int(config.get("augmentations", 4))
        self.augment_noise_std = float(config.get("augment_noise_std", 0.0))
        self.augment_hflip_prob = float(config.get("augment_hflip_prob", 0.5))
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
                f"DSS found no trainable params for selector "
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
        self.optimizer = torch.optim.SGD(
            [param for _, param in named_params],
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        num_classes = int(model.spec.num_classes or config.get("num_classes") or 0)
        if num_classes <= 0:
            num_classes = self._infer_num_classes()
        self.num_classes = num_classes
        self._uniform_threshold = 1.0 / float(num_classes)
        threshold = (
            float(self.initial_threshold)
            if self.initial_threshold is not None
            else self._uniform_threshold
        )
        self.time_p = torch.tensor(threshold)
        self._last_domain_threshold = float(threshold)

    def _infer_num_classes(self) -> int:
        last_linear = None
        for module in self.backbone.modules():
            if isinstance(module, torch.nn.Linear):
                last_linear = module
        if last_linear is None:
            raise RuntimeError("DSS could not infer num_classes.")
        return int(last_linear.out_features)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        return tensor_augment(
            x,
            hflip_prob=self.augment_hflip_prob,
            noise_std=self.augment_noise_std,
        )

    @torch.no_grad()
    def _teacher_probs(self, x: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.teacher(x), dim=-1)
        for _ in range(max(0, self.augmentations)):
            probs = probs + torch.softmax(self.teacher(self._augment(x)), dim=-1)
        return probs / float(self.augmentations + 1)

    @torch.no_grad()
    def _update_thresholds(self, teacher_probs: torch.Tensor) -> torch.Tensor:
        probs = teacher_probs.detach()
        max_probs = probs.max(dim=-1).values
        pseudo = probs.argmax(dim=-1)
        mean_conf = max_probs.mean().detach().cpu()
        self.time_p.mul_(self.threshold_momentum).add_(
            mean_conf,
            alpha=1.0 - self.threshold_momentum,
        )
        delta = torch.zeros(probs.shape[-1], device=probs.device, dtype=probs.dtype)
        delta.scatter_add_(0, pseudo, max_probs)
        delta = delta / float(max(1, probs.shape[0]))
        class_scale = delta / delta.max().clamp_min(1e-6)
        time_p = self.time_p.to(device=probs.device, dtype=probs.dtype)
        thresholds = (time_p * class_scale).clamp(
            min=0.05,
            max=0.95,
        )
        return thresholds.to(device=teacher_probs.device, dtype=teacher_probs.dtype)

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

    @staticmethod
    def _sharpen(probs: torch.Tensor, temperature: float) -> torch.Tensor:
        power = max(temperature, 1e-6)
        sharpened = probs.clamp_min(1e-8).pow(power)
        return sharpened / sharpened.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _positive_learning_loss(
        self,
        logits: torch.Tensor,
        teacher_probs: torch.Tensor,
    ) -> torch.Tensor:
        targets = self._sharpen(teacher_probs, self.sharpen_temperature)
        return soft_cross_entropy(logits, targets, dim=-1)

    def _negative_learning_loss(
        self,
        logits: torch.Tensor,
        teacher_probs: torch.Tensor,
    ) -> torch.Tensor:
        student_probs = torch.softmax(logits, dim=-1)
        complementary = (teacher_probs < self.negative_threshold).to(student_probs)
        per_class = -complementary * torch.log((1.0 - student_probs).clamp_min(1e-6))
        denom = complementary.sum(dim=-1).clamp_min(1.0)
        return (per_class.sum(dim=-1) / denom).mean()

    def _adapt_once(self, x: torch.Tensor) -> None:
        teacher_probs = self._teacher_probs(x)
        confidences, pseudo = teacher_probs.max(dim=-1)
        thresholds = self._update_thresholds(teacher_probs)
        high = confidences >= thresholds[pseudo]
        logits = self.model(x)

        loss = logits.new_zeros(())
        if bool(high.any()):
            loss = loss + self.positive_weight * self._positive_learning_loss(
                logits[high],
                teacher_probs[high],
            )
        if self.negative_weight > 0:
            loss = loss + self.negative_weight * self._negative_learning_loss(
                logits,
                teacher_probs,
            )
        if not loss.requires_grad:
            loss = soft_cross_entropy(logits, teacher_probs, dim=-1)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self._update_teacher()
        self._stochastic_restore()

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            probs = self._teacher_probs(x)
            logits = torch.log(probs.clamp_min(1e-8))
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
        threshold = (
            float(self.initial_threshold)
            if self.initial_threshold is not None
            else self._uniform_threshold
        )
        self.time_p.fill_(threshold)
        self._last_domain_threshold = float(threshold)

    def on_domain_change(self, old, new) -> None:
        self._last_domain_threshold = float(self.time_p.item())
        threshold = 0.5 * (self._last_domain_threshold + self._uniform_threshold)
        self.time_p.fill_(threshold)
