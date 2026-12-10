"""LAME: Laplacian adjusted maximum-likelihood estimation.

LAME is parameter-free. It adjusts batch predictions by optimizing class
probabilities under a graph smoothness prior over test features.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import FeatureLogitExtractor, backbone_of
from .base import TTAMethod


def _affinity(feats: torch.Tensor, kind: str, knn: int, sigma: float) -> torch.Tensor:
    feats = F.normalize(feats, p=2, dim=-1)
    if kind == "linear":
        kernel = feats.matmul(feats.t()).clamp_min(0.0)
    else:
        dist = torch.cdist(feats, feats, p=2)
        if kind == "knn":
            neighbors = min(knn + 1, feats.shape[0])
            idx = dist.topk(neighbors, dim=-1, largest=False).indices[:, 1:]
            kernel = torch.zeros_like(dist)
            kernel.scatter_(dim=-1, index=idx, value=1.0)
        elif kind == "rbf":
            if sigma <= 0:
                kth = min(max(1, knn), feats.shape[0])
                sigma_t = dist.topk(kth, dim=-1, largest=False).values[:, -1].mean()
                sigma_t = sigma_t.clamp_min(1e-6)
            else:
                sigma_t = torch.as_tensor(sigma, device=feats.device,
                                          dtype=feats.dtype)
            kernel = torch.exp(-dist.pow(2) / (2.0 * sigma_t.pow(2)))
        else:
            raise ValueError(f"Unknown LAME affinity {kind!r}")
    kernel.fill_diagonal_(0.0)
    return 0.5 * (kernel + kernel.t())


def _laplacian_optimize(
    probs: torch.Tensor,
    feats: torch.Tensor,
    *,
    affinity: str,
    knn: int,
    sigma: float,
    bound_lambda: float,
    max_steps: int,
    tol: float,
) -> torch.Tensor:
    if probs.shape[0] <= 1:
        return probs
    unary = -torch.log(probs.clamp_min(1e-10))
    kernel = _affinity(feats, affinity, knn, sigma)
    y = probs
    old_energy: torch.Tensor | None = None
    for _ in range(max_steps):
        pairwise = bound_lambda * kernel.matmul(y)
        y = torch.softmax(-unary + pairwise, dim=-1)
        energy = (
            unary * y
            - bound_lambda * pairwise * y
            + y * torch.log(y.clamp_min(1e-20))
        ).sum()
        if old_energy is not None:
            delta = torch.abs(energy - old_energy)
            if bool(delta <= tol * torch.abs(old_energy).clamp_min(1.0)):
                break
        old_energy = energy
    return y


@register_adapter("lame", task_type="classification")
class LAMEClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = False
    requires_source_data = False
    tta_param_selector = "none"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.backbone = backbone_of(model)
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        self.affinity = str(config.get("affinity", "rbf"))
        self.knn = int(config.get("knn", 5))
        self.sigma = float(config.get("sigma", 0.0))
        self.bound_lambda = float(config.get("bound_lambda", 1.0))
        self.max_steps = int(config.get("max_steps", 100))
        self.tol = float(config.get("tol", 1e-8))

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        logits, feats = self.extractor(x)
        probs = torch.softmax(logits, dim=-1)
        adapted = _laplacian_optimize(
            probs,
            feats.detach(),
            affinity=self.affinity,
            knn=self.knn,
            sigma=self.sigma,
            bound_lambda=self.bound_lambda,
            max_steps=self.max_steps,
            tol=self.tol,
        )
        return ClassificationPrediction(
            class_ids=adapted.argmax(dim=-1).detach(),
            logits=torch.log(adapted.clamp_min(1e-12)).detach(),
        )

    def reset(self) -> None:
        return None
