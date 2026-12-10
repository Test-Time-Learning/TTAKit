"""Sensitivity-Guided Pruning (SGP) for the Faster R-CNN family — Wang et al.,
"Efficient Test-time Adaptive Object Detection via Sensitivity-Guided Pruning"
(CVPR 2025 Oral). New file → its own ``adapter_code_hash``.

SGP measures each backbone channel's **domain sensitivity** — how far its test
activation has drifted from the source statistics — and suppresses the most
domain-variant channels while aligning feature distributions to source, so
adaptation concentrates on domain-invariant channels. We realize it on
torchvision Faster R-CNN's real-BatchNorm backbone:

  * sensitivity ``s_c = |mean_test_c − running_mean_c| / sqrt(running_var_c)``
    per channel of every backbone BN input (BN buffers are the source stats);
  * **feature-distribution alignment** — L1 of test mean/var to source mean/var
    (the ActMAD anchor), the method's adaptation objective;
  * **soft pruning** — a sensitivity-weighted L1 penalty on high-sensitivity
    channels' activation magnitude, pushing them toward inactivity;
  * **stochastic channel reactivation** — a per-channel Bernoulli mask randomly
    exempts channels from the suppression each step, so no channel is
    permanently pruned. Adapts the backbone; head frozen.

Documented compromise: "pruning" is realized as a gradient-friendly soft
activation-sparsity penalty (suitable for an online TTA loop), not literal weight
removal; the efficiency/FLOPs angle of the paper is not reproduced.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ._common import clone_state
from .base import TTAMethod


def _has_running_stats(module) -> bool:
    rm = getattr(module, "running_mean", None)
    rv = getattr(module, "running_var", None)
    return isinstance(rm, torch.Tensor) and isinstance(rv, torch.Tensor)


@register_adapter("sgp", task_type="detection", arch="faster_rcnn")
class SGPDetectionRCNN(TTAMethod):
    task_type = "detection"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "backbone"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.momentum = float(config.get("momentum", 0.9))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.align_weight = float(config.get("align_weight", 1.0))
        self.var_weight = float(config.get("var_weight", 1.0))
        self.sparsity_weight = float(config.get("sparsity_weight", 0.1))
        self.reactivate_prob = float(config.get("reactivate_prob", 0.1))

        self.detector = model.detector
        self.backbone = model.backbone
        self.detector.requires_grad_(False)
        self._source_state = clone_state(self.detector)

        self._captured: dict[int, torch.Tensor] = {}
        self._targets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles: list = []
        for m in self.backbone.modules():
            if _has_running_stats(m):
                k = id(m)
                self._targets[k] = (m.running_mean.detach().clone(),
                                    m.running_var.detach().clone())
                self._handles.append(m.register_forward_pre_hook(self._hook(k)))
        if not self._targets:
            raise RuntimeError("SGP-rcnn found no BN layers with source stats.")

        params = list(model.tta_params(self.tta_param_selector))
        for p in params:
            p.requires_grad_(True)
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())

    def _hook(self, key):
        def h(_module, inputs):
            if inputs:
                self._captured[key] = inputs[0]
        return h

    def _losses(self):
        align = None
        sparsity = None
        for k, xin in self._captured.items():
            dims = (0,) + tuple(range(2, xin.ndim))
            mean = xin.mean(dims)
            var = xin.var(dims, unbiased=False)
            tm, tv = self._targets[k]
            tm, tv = tm.to(mean), tv.to(var)
            a = F.l1_loss(mean, tm) + self.var_weight * F.l1_loss(var, tv)
            align = a if align is None else align + a
            # per-channel domain sensitivity (detached) + stochastic reactivation
            sens = (mean.detach() - tm).abs() / (tv.sqrt() + 1e-5)
            mask = (torch.rand_like(sens) >= self.reactivate_prob).float()
            chan_mag = xin.abs().mean(dims)            # per-channel activation magnitude
            s = (sens * mask * chan_mag).mean()
            sparsity = s if sparsity is None else sparsity + s
        n = max(len(self._captured), 1)
        return align / n, sparsity / n

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self._captured.clear()
            self.model(x)
            align, sparsity = self._losses()
            loss = self.align_weight * align + self.sparsity_weight * sparsity
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        with torch.no_grad():
            self.model(x)
        return self.model.predict()

    def reset(self) -> None:
        self.detector.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self._captured.clear()
