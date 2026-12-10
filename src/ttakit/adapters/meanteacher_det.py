"""Mean-Teacher self-training for test-time object detection.

The dominant paradigm in source-free / test-time object detection (SFOD,
STFAR, and the mean-teacher line of work): an EMA *teacher* produces confident
pseudo-detections on the incoming frame, a *student* is trained to reproduce
them, and the teacher is then nudged toward the student by exponential moving
average. It is detection-native — unlike entropy minimization (TENT), which
barely moves a DETR because the "no-object" class dominates the per-query
distribution.

Design choice — **query-aligned distillation, no Hungarian matcher.** Because
the teacher is an EMA copy of the student, the two networks share object-query
slots: query ``q`` of the teacher corresponds to query ``q`` of the student.
That lets us distill per query without re-running DETR's bipartite matching:

  * teacher query confident (max foreground prob > τ) → student learns its class
    (cross-entropy) and its box (L1 on cxcywh);
  * teacher query background → student is pushed toward the no-object class.

This keeps the method architecture-agnostic (it only needs the detection
forward contract ``(logits [B,Q,C+1], boxes [B,Q,4] cxcywh)``) so it runs on
DETR and on any toy detector following the same contract. It adapts the norm
affine the loader exposes — DETR freezes its ResNet BatchNorm, so in practice
these are the transformer LayerNorms (same params TENT-det touches).

----

检测专用的 Mean-Teacher 自训练:EMA teacher 产生高置信伪检测,student 学习之,
再以 EMA 把 teacher 拉向 student。关键设计——**按 query 对齐蒸馏,免匈牙利匹配**:
teacher 是 student 的 EMA,二者 object-query 槽位一一对应,故无需重跑 DETR 的
二分匹配;teacher 某 query 高置信→student 学其类别(CE)与框(L1);teacher 判为
背景→student 推向 no-object 类。方法与架构无关(只依赖检测前向约定),DETR/玩具
检测器皆可;适配 loader 暴露的归一化 affine(DETR 冻结 ResNet BN,故为 transformer
LayerNorm)。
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
    """Normalize a detector forward output to ``(logits, boxes)``."""
    if isinstance(out, tuple):
        return out[0], out[1]
    return out.logits, out.pred_boxes


@register_adapter("meanteacher", task_type="detection")
class MeanTeacherDetection(TeacherStudentMixin, TTAMethod):
    task_type = "detection"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.momentum = float(config.get("momentum", 0.9))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.conf_threshold = float(config.get("conf_threshold", 0.5))
        self.box_weight = float(config.get("box_weight", 1.0))
        self.bg_weight = float(config.get("bg_weight", 0.1))

        self.backbone = model.backbone if hasattr(model, "backbone") else model
        self._source_state = clone_state(self.backbone)

        params = list(model.tta_params(self.tta_param_selector))
        if not params:
            raise RuntimeError(
                "MeanTeacher-det found no trainable norm-affine params. The "
                "detector needs at least one BN/LN/GN affine layer."
            )
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())

        self.teacher = self._teacher_init(self.backbone)

    def _teacher_pair(self, x: torch.Tensor):
        return _pair(self.teacher(x))

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            with torch.no_grad():
                logits_t, boxes_t = self._teacher_pair(x)
                fg = logits_t.softmax(dim=-1)[..., :-1]      # drop no-object
                scores_t, labels_t = fg.max(dim=-1)          # (B, Q)
                conf = scores_t > self.conf_threshold        # (B, Q)

            logits_s, boxes_s = self.model(x)                # student, grad on
            no_obj = logits_s.shape[-1] - 1
            loss = logits_s.sum() * 0.0                      # keeps graph if empty

            if bool(conf.any()):
                sel_logits = logits_s[conf]                  # (M, C+1)
                loss = loss + F.cross_entropy(sel_logits, labels_t[conf])
                loss = loss + self.box_weight * F.l1_loss(
                    boxes_s[conf], boxes_t[conf].detach())
            bg = ~conf
            if self.bg_weight > 0 and bool(bg.any()):
                bg_logits = logits_s[bg]                     # (K, C+1)
                bg_target = torch.full((bg_logits.shape[0],), no_obj,
                                       dtype=torch.long, device=x.device)
                loss = loss + self.bg_weight * F.cross_entropy(
                    bg_logits, bg_target)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.backbone, self.teacher_decay)

        with torch.no_grad():
            logits_t, boxes_t = self._teacher_pair(x)
        return det_postprocess(logits_t, boxes_t)

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher = self._teacher_init(self.backbone)
