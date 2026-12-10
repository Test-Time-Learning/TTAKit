"""CoTTA: continual test-time adaptation with an EMA teacher.

Classification implementation of Wang et al. (CVPR 2022) plus the shared
``CoTTAClassification`` core. The adapter keeps the three CoTTA ingredients that
matter for long streams: mean-teacher pseudo labels, optional augmentation-
averaged teacher predictions, and stochastic restoration to source weights.

Task variants live in their own files so developing one task never changes
another's ``adapter_code_hash``: segmentation in ``cotta_seg.py``, detection in
``cotta_det.py`` (both subclass ``CoTTAClassification`` from here).
"""
from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    backbone_of,
    clone_state,
    configure_for_norm_tta,
    named_tta_params,
    soft_cross_entropy,
)
from .base import TTAMethod


@register_adapter("cotta", task_type="classification")
class CoTTAClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "all"

    # Axis the softmax / consistency loss runs over. -1 for classification
    # logits (B, C); overridden to 1 for segmentation maps (B, C, H, W).
    # softmax / 一致性损失所在的轴。分类 logits (B, C) 用 -1；分割图
    # (B, C, H, W) 在子类里改成 1。
    _softmax_dim = -1

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.momentum = float(config.get("momentum", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.restore_prob = float(config.get("restore_prob", 0.01))
        self.augmentations = int(config.get("augmentations", 4))
        self.augment_noise_std = float(config.get("augment_noise_std", 0.0))
        self.augment_hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.param_selector = str(config.get("param_selector",
                                             self.tta_param_selector))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))

        self.backbone = backbone_of(model)
        configure_for_norm_tta(
            self.backbone,
            train_all=(self.param_selector == "all"),
        )

        named_params = named_tta_params(
            self.backbone, self.param_selector, self.skip_keywords
        )
        if not named_params:
            raise RuntimeError(
                f"CoTTA found no trainable params for selector "
                f"{self.param_selector!r}."
            )
        self._train_param_names = [name for name, _ in named_params]
        self._source_state = clone_state(self.backbone)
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
        self.teacher.load_state_dict(self._source_state, strict=False)
        self.teacher.eval()
        self.teacher.requires_grad_(False)

    def _forward_logits(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return module(x)

    def _augment(self, x: torch.Tensor):
        """Return ``(augmented_x, info)``. ``info`` carries the per-sample hflip
        mask so dense subclasses can invert the geometry on the teacher's
        prediction before it is averaged (see ``_unaugment_probs``)."""
        out = x
        flip_mask = None
        if out.ndim == 4 and self.augment_hflip_prob > 0:
            flip_mask = (torch.rand(out.shape[0], device=out.device)
                         < self.augment_hflip_prob)
            if bool(flip_mask.any()):
                out = out.clone()
                out[flip_mask] = torch.flip(out[flip_mask], dims=(-1,))
        if self.augment_noise_std > 0:
            out = out + torch.randn_like(out) * self.augment_noise_std
        return out, flip_mask

    def _unaugment_probs(self, probs: torch.Tensor, info) -> torch.Tensor:
        """Undo the geometric augmentation on the teacher's probabilities before
        averaging. Classification labels are hflip-invariant, so the base is a
        no-op; dense subclasses (segmentation) flip the spatial axis back so the
        averaged pseudo-label is pixel-aligned with the original view."""
        return probs

    @torch.no_grad()
    def _teacher_probs(self, x: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(
            self._forward_logits(self.teacher, x), dim=self._softmax_dim
        )
        for _ in range(max(0, self.augmentations)):
            aug_x, info = self._augment(x)
            p = torch.softmax(
                self._forward_logits(self.teacher, aug_x), dim=self._softmax_dim
            )
            probs = probs + self._unaugment_probs(p, info)
        return probs / float(self.augmentations + 1)

    def _wrap(self, logits: torch.Tensor):
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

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
            source = self._source_params[name].to(device=param.device,
                                                  dtype=param.dtype)
            mask = torch.rand_like(param, dtype=torch.float32) < self.restore_prob
            param.data.copy_(torch.where(mask, source, param.data))

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            target_probs = self._teacher_probs(x)
            logits = self.model(x)
            loss = soft_cross_entropy(logits, target_probs, dim=self._softmax_dim)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._update_teacher()
            self._stochastic_restore()

        with torch.no_grad():
            logits = self._forward_logits(self.teacher, x)
        return self._wrap(logits)

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher.load_state_dict(self._source_state, strict=False)
        self.teacher.eval()
        self.teacher.requires_grad_(False)

