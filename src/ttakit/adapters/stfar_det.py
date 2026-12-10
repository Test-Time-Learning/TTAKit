"""STFAR: Self-Training And Feature-Alignment Regularization for test-time
object detection.

Chen et al. (2023), "STFAR: Improving Object Detection Robustness at Test-Time
by Self-Training and Feature Alignment Regularization". Two ingredients:
  * **Self-training** — an EMA teacher emits confident pseudo-detections; the
    student distills them. We use the query-aligned distillation from
    Mean-Teacher-det (teacher = EMA of student → object-query slots correspond,
    so class CE + box L1 per query, no Hungarian matcher).
  * **Feature-alignment regularization** — the test stream's per-channel feature
    statistics are pulled back to the source distribution. We align the input
    activations of the detector's BN / FrozenBN layers to their stored source
    ``running_mean``/``running_var`` (the ActMAD-det mechanism), needing no
    source data.

Loss = distillation + ``align_weight`` · feature-alignment.

**Backbone-only adaptation (faithful to the paper).** STFAR updates *only the
backbone* and keeps the detection head frozen — verbatim, "STFAR only updates
the backbone weights during TTA as it allows reusing RPN and RCNN networks";
its Table 5 shows updating *all* weights is inferior. On DETR the analogue is:
adapt the ResNet conv backbone, freeze the transformer encoder/decoder and the
class/box heads (DETR's RPN+RCNN equivalent). Both losses' gradients therefore
flow into the backbone only, and the feature-alignment term — anchored to the
ResNet's FrozenBN running stats, which *are* the source-domain statistics
computed offline during source training — keeps that backbone self-training
from drifting. (This is also what fixes the catastrophic collapse seen when the
whole detector was trained at batch 1.)

Documented compromises vs. the original (Faster R-CNN): (1) the paper aligns
**Gaussian mean + full covariance** via symmetric-KL over global *and*
RoI-foreground features; we align **mean + variance** (L1) over the global
backbone features only (DETR has no RoI, and full-covariance KL would need an
offline pass to estimate source covariances) — the mean/var targets still come
from the source-trained FrozenBN stats. (2) Self-training uses the query-aligned
distillation (no Hungarian matcher) rather than weak/strong-aug pseudo-labels.
(3) lr follows the shared detection grid rather than the paper's per-dataset lr.

----

STFAR(2023):检测测试时自训练 + 特征对齐。自训练用 Mean-Teacher-det 的按 query
对齐蒸馏(EMA teacher 出高置信伪框,student 逐 query 学 cls CE + box L1);特征对齐
把 BN/FrozenBN 输入激活的逐通道均值/方差拉回源 running 统计(ActMAD-det 机制,无需
源数据)。损失 = 蒸馏 + align_weight·特征对齐。

**仅更新 backbone(忠于原文)**:原文只更新 backbone、冻结检测头(Table 5 表明更新
全部权重更差)。DETR 上对应:只调 ResNet conv backbone,冻结 transformer
encoder/decoder 与 class/box 头(DETR 的 RPN+RCNN 等价物)。两个损失只回传到
backbone,对齐项锚定 ResNet FrozenBN 的 running 统计(即源训练离线得到的源域统计),
防止 backbone 自训练漂移——这也修复了此前整网 batch=1 训练导致的崩溃。

与原文(Faster R-CNN)的已注明妥协:(1) 原文对全局 + RoI 前景特征用高斯均值+全协方差
的对称 KL;我们只对全局 backbone 特征对齐均值+方差(L1)(DETR 无 RoI,全协方差 KL 需
离线估源协方差)。(2) 自训练用按 query 对齐蒸馏而非弱/强增广伪标签。(3) lr 用统一检测
网格而非原文按数据集的 lr。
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
from .mixins import TeacherStudentMixin


def _pair(out):
    return (out[0], out[1]) if isinstance(out, tuple) else (out.logits, out.pred_boxes)


def _has_running_stats(m) -> bool:
    rm, rv = getattr(m, "running_mean", None), getattr(m, "running_var", None)
    return isinstance(rm, torch.Tensor) and isinstance(rv, torch.Tensor)


@register_adapter("stfar", task_type="detection")
class STFARDetection(TeacherStudentMixin, TTAMethod):
    task_type = "detection"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "backbone"  # paper updates backbone only, head frozen

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-5))
        self.momentum = float(config.get("momentum", 0.9))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.conf_threshold = float(config.get("conf_threshold", 0.5))
        self.box_weight = float(config.get("box_weight", 1.0))
        self.bg_weight = float(config.get("bg_weight", 0.1))
        self.align_weight = float(config.get("align_weight", 0.1))
        self.var_weight = float(config.get("var_weight", 1.0))

        self.backbone = model.backbone if hasattr(model, "backbone") else model
        self.backbone.eval()
        # Faithful to STFAR: adapt the conv backbone only, freeze the head.
        self.backbone.requires_grad_(False)
        self._source_state = clone_state(self.backbone)

        self._captured: dict[int, torch.Tensor] = {}
        self._targets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles = []
        for m in self.backbone.modules():
            if _has_running_stats(m):
                k = id(m)
                self._targets[k] = (m.running_mean.detach().clone(),
                                    m.running_var.detach().clone())
                self._handles.append(m.register_forward_pre_hook(self._hook(k)))

        params = list(model.tta_params(self.tta_param_selector))
        for p in params:
            p.requires_grad_(True)
        if not params:
            raise RuntimeError("STFAR found no backbone params to adapt.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr, momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.backbone)

    def _hook(self, key):
        def h(module, inputs):
            if inputs:
                self._captured[key] = inputs[0]
        return h

    def _align_loss(self) -> torch.Tensor:
        loss = None
        for k, xin in self._captured.items():
            dims = (0,) + tuple(range(2, xin.ndim))
            mean, var = xin.mean(dims), xin.var(dims, unbiased=False)
            tm, tv = self._targets[k]
            term = (F.l1_loss(mean, tm.to(mean)) +
                    self.var_weight * F.l1_loss(var, tv.to(var)))
            loss = term if loss is None else loss + term
        return loss / max(len(self._captured), 1) if loss is not None else None

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            with torch.no_grad():
                logits_t, boxes_t = _pair(self.teacher(x))
                fg = logits_t.softmax(dim=-1)[..., :-1]
                scores_t, labels_t = fg.max(dim=-1)
                conf = scores_t > self.conf_threshold

            self._captured.clear()
            logits_s, boxes_s = self.model(x)
            no_obj = logits_s.shape[-1] - 1
            loss = logits_s.sum() * 0.0
            if bool(conf.any()):
                loss = loss + F.cross_entropy(logits_s[conf], labels_t[conf])
                loss = loss + self.box_weight * F.l1_loss(
                    boxes_s[conf], boxes_t[conf].detach())
            bg = ~conf
            if self.bg_weight > 0 and bool(bg.any()):
                tgt = torch.full((int(bg.sum()),), no_obj, dtype=torch.long,
                                 device=x.device)
                loss = loss + self.bg_weight * F.cross_entropy(logits_s[bg], tgt)
            align = self._align_loss()
            if align is not None:
                loss = loss + self.align_weight * align

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.backbone, self.teacher_decay)

        with torch.no_grad():
            logits_t, boxes_t = _pair(self.teacher(x))
        return det_postprocess(logits_t, boxes_t)

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher = self._teacher_init(self.backbone)
        self._captured.clear()
