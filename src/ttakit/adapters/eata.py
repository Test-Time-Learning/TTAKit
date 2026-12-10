"""EATA: efficient test-time adaptation with reliability filtering.

This implementation keeps EATA's online ETA core: entropy filtering,
redundancy filtering against a moving probability vector, entropy
reweighting, and an optional Fisher regularizer hook. It does not require
source data by default, so it can run directly inside this harness.

Classification + the shared ``EATAClassification`` core live here. Task variants
are in their own files so developing one task never changes another's
``adapter_code_hash``: segmentation in ``eata_seg.py``, detection in
``eata_det.py``.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn.functional as F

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


@register_adapter("eata", task_type="classification")
class EATAClassification(TTAMethod):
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
        self.margin_factor = float(config.get("margin_factor", 0.4))
        self.e_margin = config.get("e_margin")
        self.d_margin = float(config.get("d_margin", 0.05))
        self.prob_ema_decay = float(config.get("prob_ema_decay", 0.9))
        self.fisher_alpha = float(config.get("fisher_alpha", 0.0))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))

        self.backbone = backbone_of(model)
        configure_for_norm_tta(self.backbone, train_all=False)
        self._source_state = clone_state(self.backbone)

        named_params = named_tta_params(
            self.backbone, self.tta_param_selector, self.skip_keywords
        )
        if not named_params:
            raise RuntimeError(
                "EATA found no trainable BN/LN/GN affine params."
            )
        for _, param in self.backbone.named_parameters():
            param.requires_grad_(False)
        for _, param in named_params:
            param.requires_grad_(True)
        self._param_names = [name for name, _ in named_params]
        self._source_params = {
            name: param.detach().clone()
            for name, param in self.backbone.named_parameters()
        }

        self.optimizer = torch.optim.SGD(
            [param for _, param in named_params],
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.current_model_probs: torch.Tensor | None = None
        self.fishers = config.get("fishers")

    def _margin(self, logits: torch.Tensor) -> float:
        if self.e_margin is not None:
            return float(self.e_margin)
        return self.margin_factor * math.log(int(logits.shape[-1]))

    @torch.no_grad()
    def _update_probs(self, probs: torch.Tensor) -> None:
        if probs.numel() == 0:
            return
        mean_probs = probs.mean(dim=0)
        if self.current_model_probs is None:
            self.current_model_probs = mean_probs.detach()
        else:
            self.current_model_probs.mul_(self.prob_ema_decay).add_(
                mean_probs.detach(),
                alpha=1.0 - self.prob_ema_decay,
            )

    def _fisher_loss(self) -> torch.Tensor | float:
        # EATA's anti-forgetting regularizer. The original code returned 0
        # whenever `self.fishers` was None — and nothing in the harness ever
        # estimates a Fisher matrix (no clean/source loader), so the term was
        # always inactive and "EATA" degenerated to filtered TENT (which
        # collapses under continual label shift). Fall back to an IDENTITY
        # Fisher = plain L2-to-source anchor on the trainable affine params,
        # which is the missing stabiliser. (When a real estimated Fisher is
        # supplied via config it is used instead, matching the paper.)
        if self.fisher_alpha <= 0:
            return 0.0
        params = dict(self.backbone.named_parameters())
        loss: torch.Tensor | float = 0.0
        for name in self._param_names:
            param = params[name]
            source_param = self._source_params[name].to(param)
            if self.fishers and name in self.fishers:
                fisher = self.fishers[name][0].to(param)
            else:
                fisher = 1.0  # identity Fisher ⇒ L2-to-source (EWC w/ I)
            loss = loss + self.fisher_alpha * (
                fisher * (param - source_param).pow(2)
            ).sum()
        return loss

    def _logits2d(self, x: torch.Tensor) -> torch.Tensor:
        """Forward and return a ``(N, C)`` matrix for reliability filtering.

        Classification logits are already ``(B, C)``; the segmentation
        subclass flattens ``(B, C, H, W)`` so each pixel is one sample.

        前向并返回用于可靠性筛选的 ``(N, C)`` 矩阵。分类 logits 本就是
        ``(B, C)``；分割子类把 ``(B, C, H, W)`` 摊平成"每像素一个样本"。
        """
        return self.model(x)

    def _predict(self, x: torch.Tensor):
        logits = self.model(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def _adapt_once(self, x: torch.Tensor) -> None:
        logits = self._logits2d(x)
        entropies = softmax_entropy_per_sample(logits, dim=-1)
        margin = self._margin(logits)
        reliable = entropies < margin
        if not bool(reliable.any()):
            self.optimizer.zero_grad(set_to_none=True)
            return

        probs = torch.softmax(logits[reliable], dim=-1)
        selected_entropy = entropies[reliable]
        if self.current_model_probs is not None:
            sims = F.cosine_similarity(
                self.current_model_probs.to(probs).unsqueeze(0),
                probs,
                dim=-1,
            )
            nonredundant = sims.abs() < self.d_margin
            probs_for_update = probs[nonredundant]
            selected_entropy = selected_entropy[nonredundant]
        else:
            probs_for_update = probs

        self._update_probs(probs_for_update.detach())
        if selected_entropy.numel() == 0:
            self.optimizer.zero_grad(set_to_none=True)
            return

        coeff = torch.exp((margin - selected_entropy.detach()).clamp(max=20.0))
        loss = (selected_entropy * coeff).mean()
        fisher_loss = self._fisher_loss()
        if isinstance(fisher_loss, torch.Tensor):
            loss = loss + fisher_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            return self._predict(x)

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.current_model_probs = None
