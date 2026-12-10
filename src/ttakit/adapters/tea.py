"""TEA: test-time energy adaptation."""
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
)
from .base import TTAMethod


@register_adapter("tea", task_type="classification")
class TEAClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-3))
        self.beta = float(config.get("beta", 0.9))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.steps = int(config.get("steps",
                                     config.get("adapt_steps_per_batch", 1)))
        self.sgld_steps = int(config.get("sgld_steps", 20))
        self.sgld_lr = float(config.get("sgld_lr", 0.1))
        self.sgld_std = float(config.get("sgld_std", 0.01))
        self.reinit_freq = float(config.get("reinit_freq", 0.05))
        self.buffer_size = int(config.get("buffer_size", 1024))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))

        self.backbone = backbone_of(model)
        configure_for_norm_tta(self.backbone, train_all=False)
        self._source_state = clone_state(self.backbone)
        named_params = named_tta_params(
            self.backbone, self.tta_param_selector, self.skip_keywords
        )
        if not named_params:
            raise RuntimeError("TEA found no trainable BN/LN/GN affine params.")
        for _, param in self.backbone.named_parameters():
            param.requires_grad_(False)
        for _, param in named_params:
            param.requires_grad_(True)
        self.optimizer = torch.optim.Adam(
            [param for _, param in named_params],
            lr=self.lr,
            betas=(self.beta, 0.999),
            weight_decay=self.weight_decay,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.replay_buffer: torch.Tensor | None = None

    @staticmethod
    def _energy(logits: torch.Tensor) -> torch.Tensor:
        return logits.logsumexp(dim=-1)

    def _init_random(self, shape, device, dtype) -> torch.Tensor:
        return torch.empty(shape, device=device, dtype=dtype).uniform_(-1.0, 1.0)

    def _ensure_buffer(self, x: torch.Tensor) -> None:
        if self.replay_buffer is not None:
            return
        shape = (self.buffer_size, *x.shape[1:])
        self.replay_buffer = torch.empty(shape, dtype=x.dtype).uniform_(-1.0, 1.0)

    def _sample_q(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_buffer(x)
        assert self.replay_buffer is not None
        batch_size = x.shape[0]
        device = x.device
        inds = torch.randint(0, self.replay_buffer.shape[0], (batch_size,))
        buffer_samples = self.replay_buffer[inds].to(device=device, dtype=x.dtype)
        random_samples = self._init_random(x.shape, device, x.dtype)
        choose_random = torch.rand(batch_size, device=device) < self.reinit_freq
        view_shape = (batch_size,) + (1,) * (x.ndim - 1)
        init = torch.where(choose_random.view(view_shape), random_samples, buffer_samples)
        x_k = init.detach().clone().requires_grad_(True)
        self.backbone.eval()
        for _ in range(max(0, self.sgld_steps)):
            energy = self._energy(self.model(x_k)).sum()
            grad = torch.autograd.grad(energy, [x_k], retain_graph=False)[0]
            x_k.data.add_(self.sgld_lr * grad)
            if self.sgld_std > 0:
                x_k.data.add_(torch.randn_like(x_k) * self.sgld_std)
        final = x_k.detach()
        self.replay_buffer[inds] = final.detach().cpu()
        self.backbone.train()
        return final

    def _adapt_once(self, x: torch.Tensor) -> None:
        x_fake = self._sample_q(x)
        logits_real = self.model(x)
        logits_fake = self.model(x_fake)
        energy_real = self._energy(logits_real).mean()
        energy_fake = self._energy(logits_fake).mean()
        loss = -(energy_real - energy_fake)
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
        self.replay_buffer = None
