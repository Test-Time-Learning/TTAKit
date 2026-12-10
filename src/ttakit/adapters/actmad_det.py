"""ActMAD: Activation Matching for test-time Adaptation, for object detection.

Mirza et al., CVPR 2023 ("ActMAD: Activation Matching to Align Distributions for
Test-Time-Training"). ActMAD aligns the *activation distribution* of the test
stream to the source distribution by matching per-channel feature statistics
(mean and variance) at several points in the network, and backpropagates that
discrepancy into the model. It is task-agnostic — the paper demonstrates it on
classification and on KITTI-fog object detection — because it never touches the
task head or loss; it only reshapes intermediate features.

In-scope source statistics — no source data needed. Vanilla ActMAD estimates the
target mean/variance on clean source data. This harness forbids source-data-
requiring methods, so we use the statistics the detector already ships: every
BatchNorm / FrozenBatchNorm layer stores its source-domain ``running_mean`` /
``running_var`` as buffers. We hook each such layer's *input*, measure the test
batch's per-channel mean/var, and L1-match them to those stored source stats.
Because a layer's input depends only on parameters *upstream* of it, the
gradient flows into the backbone feature extractor — exactly the part ActMAD
adapts — while the (downstream) detection transformer/head receives no gradient
and stays put. ``requires_source_data = False``.

This fits DETR: its ResNet backbone uses FrozenBatchNorm2d (source stats live in
buffers), so ActMAD reshapes the ResNet features feeding the frozen detector.

----

ActMAD(CVPR 2023):通过匹配网络若干处的逐通道激活统计量(均值/方差)把测试流的
激活分布对齐到源分布,并反传该差异。任务无关(分类与 KITTI-fog 检测均验证过),
因为它只重塑中间特征、不碰任务头。本框架禁止"需源数据"方法,故复用检测器自带的
源统计:每个 BN/FrozenBN 层以 buffer 存有源域 ``running_mean``/``running_var``;
我们 hook 其输入,测当前 batch 的逐通道均值/方差,L1 对齐到这些源统计。由于某层
输入只依赖其上游参数,梯度流入 backbone 特征提取器(正是 ActMAD 自适应的部分),
下游检测 transformer/头无梯度、保持不变。DETR 的 ResNet 用 FrozenBatchNorm2d,
源统计在 buffer 中,故 ActMAD 重塑喂给冻结检测器的 ResNet 特征。
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ._common import clone_state, det_postprocess
from .base import TTAMethod


def _has_running_stats(module) -> bool:
    """True for layers carrying source running statistics (BN / FrozenBN)."""
    rm = getattr(module, "running_mean", None)
    rv = getattr(module, "running_var", None)
    return isinstance(rm, torch.Tensor) and isinstance(rv, torch.Tensor)


@register_adapter("actmad", task_type="detection")
class ActMADDetection(TTAMethod):
    task_type = "detection"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "all"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.momentum = float(config.get("momentum", 0.9))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.var_weight = float(config.get("var_weight", 1.0))

        self.backbone = model.backbone if hasattr(model, "backbone") else model
        self.backbone.eval()
        self._source_state = clone_state(self.backbone)

        # Hook every stats-carrying norm layer; stash its source mean/var as the
        # alignment target and capture its input activation at forward time.
        self._captured: dict[int, torch.Tensor] = {}
        self._targets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles: list = []
        for module in self.backbone.modules():
            if _has_running_stats(module):
                key = id(module)
                self._targets[key] = (
                    module.running_mean.detach().clone(),
                    module.running_var.detach().clone(),
                )
                self._handles.append(
                    module.register_forward_pre_hook(self._make_hook(key))
                )
        if not self._targets:
            raise RuntimeError(
                "ActMAD found no BatchNorm/FrozenBatchNorm layers carrying "
                "source running statistics to align to."
            )

        params = [p for p in model.tta_params(self.tta_param_selector)
                  if p.requires_grad]
        if not params:
            raise RuntimeError("ActMAD found no trainable parameters.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())

    def _make_hook(self, key: int):
        def hook(module, inputs):
            if inputs:
                self._captured[key] = inputs[0]
        return hook

    def _alignment_loss(self) -> torch.Tensor:
        loss = None
        for key, x in self._captured.items():
            dims = (0,) + tuple(range(2, x.ndim))
            mean = x.mean(dims)
            var = x.var(dims, unbiased=False)
            tgt_mean, tgt_var = self._targets[key]
            tgt_mean = tgt_mean.to(mean.device, mean.dtype)
            tgt_var = tgt_var.to(var.device, var.dtype)
            term = (F.l1_loss(mean, tgt_mean)
                    + self.var_weight * F.l1_loss(var, tgt_var))
            loss = term if loss is None else loss + term
        return loss / max(len(self._captured), 1)

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self._captured.clear()
            self.model(x)                       # forward -> hooks capture inputs
            loss = self._alignment_loss()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

        with torch.no_grad():
            logits, boxes = self.model(x)
        return det_postprocess(logits, boxes)

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self._captured.clear()
