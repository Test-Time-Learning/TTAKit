"""SAR: sharpness-aware and reliable entropy minimization.

Classification implementation of Niu et al. (ICLR 2023). The adapter
keeps the paper's two stabilizers: entropy-based reliable sample
selection and a SAM-style two-step update. It also implements SAR's
EMA-based recovery trigger by restoring the source state when the
adaptation entropy collapses below a small threshold.

Classification + the shared ``_SAM`` optimizer and ``SARClassification`` core
live here. Task variants are in their own files so developing one task never
changes another's ``adapter_code_hash``: segmentation in ``sar_seg.py``,
detection in ``sar_det.py``.
"""
from __future__ import annotations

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
    softmax_entropy_per_sample,
)
from .base import TTAMethod


class _SAM(torch.optim.Optimizer):
    """Small SAM wrapper used by SAR.

    The base optimizer is intentionally restricted to SGD here because
    the original SAR recipe reports SGD-style settings and the harness
    does not need a general optimizer factory yet.
    """

    def __init__(self, params, *, lr: float, momentum: float,
                 rho: float, adaptive: bool, weight_decay: float):
        defaults = dict(rho=rho, adaptive=adaptive)
        super().__init__(params, defaults)
        self.base_optimizer = torch.optim.SGD(
            self.param_groups,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        if grad_norm is None:
            if zero_grad:
                self.zero_grad()
            return
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for param in group["params"]:
                if param.grad is None:
                    continue
                self.state[param]["old_p"] = param.data.clone()
                weight = torch.abs(param) if group["adaptive"] else 1.0
                param.add_(weight * param.grad * scale.to(param))
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for param in group["params"]:
                old_p = self.state[param].pop("old_p", None)
                if old_p is not None:
                    param.data = old_p
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def restore(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for param in group["params"]:
                old_p = self.state[param].pop("old_p", None)
                if old_p is not None:
                    param.data = old_p
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        norms = []
        shared_device = None
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                shared_device = param.device if shared_device is None else shared_device
                weight = torch.abs(param) if group["adaptive"] else 1.0
                norms.append((weight * param.grad).norm(p=2).to(shared_device))
        if not norms:
            return None
        return torch.norm(torch.stack(norms), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
        self.base_optimizer.state = self.state


@register_adapter("sar", task_type="classification")
class SARClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 2.5e-4))
        self.momentum = float(config.get("momentum", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.rho = float(config.get("rho", 0.5))
        self.adaptive = bool(config.get("adaptive", False))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.margin_factor = float(config.get("margin_factor", 0.4))
        self.margin_e0 = config.get("margin_e0")
        self.reset_constant_em = float(config.get("reset_constant_em", 0.2))
        self.ema_decay = float(config.get("ema_decay", 0.9))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))

        self.backbone = backbone_of(model)
        configure_for_norm_tta(self.backbone, train_all=False)
        self._source_state = clone_state(self.backbone)

        named_params = named_tta_params(
            self.backbone, self.tta_param_selector, self.skip_keywords
        )
        if not named_params:
            raise RuntimeError(
                "SAR found no trainable BN/LN/GN affine params. "
                "Source model needs normalization affine parameters."
            )
        for _, param in named_params:
            param.requires_grad_(True)
        self.optimizer = _SAM(
            [param for _, param in named_params],
            lr=self.lr,
            momentum=self.momentum,
            rho=self.rho,
            adaptive=self.adaptive,
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = self.optimizer.state_dict()
        self.ema: float | None = None

    def _margin(self, logits: torch.Tensor) -> float:
        if self.margin_e0 is not None:
            return float(self.margin_e0)
        num_classes = int(logits.shape[-1])
        return self.margin_factor * math.log(num_classes)

    def _loss_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Forward and return a ``(N, C)`` matrix for the entropy / SAM steps.

        Classification is already ``(B, C)``; the segmentation subclass
        flattens ``(B, C, H, W)`` so reliable-pixel selection is per pixel.

        前向并返回用于熵 / SAM 步骤的 ``(N, C)`` 矩阵。分类本就是 ``(B, C)``；
        分割子类摊平 ``(B, C, H, W)``，使可靠像素筛选按像素进行。
        """
        return self.model(x)

    def _predict(self, x: torch.Tensor):
        logits = self.model(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self.optimizer.zero_grad()
            logits = self._loss_logits(x)
            entropies = softmax_entropy_per_sample(logits, dim=-1)
            reliable = entropies < self._margin(logits)
            if not bool(reliable.any()):
                continue

            loss = entropies[reliable].mean()
            loss.backward()
            self.optimizer.first_step(zero_grad=True)

            logits_second = self._loss_logits(x)
            entropies_second = softmax_entropy_per_sample(logits_second, dim=-1)
            reliable_second = reliable & (entropies_second < self._margin(logits_second))
            if not bool(reliable_second.any()):
                self.optimizer.restore(zero_grad=True)
                continue

            loss_second = entropies_second[reliable_second].mean()
            value = float(loss_second.detach().item())
            self.ema = (
                value if self.ema is None
                else self.ema_decay * self.ema + (1.0 - self.ema_decay) * value
            )
            loss_second.backward()
            self.optimizer.second_step(zero_grad=True)
            if self.ema < self.reset_constant_em:
                self.reset()
                break

        with torch.no_grad():
            return self._predict(x)

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.ema = None
