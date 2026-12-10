"""STFAR for the Faster R-CNN family — the architecture this method was designed
for (Chen et al., 2023, two-stage detector). Separate file so its
``adapter_code_hash`` is independent of the DETR port (``stfar_det.py``).

Faithful ingredients on torchvision Faster R-CNN:
  * **Backbone-only adaptation** — the paper updates only the backbone and keeps
    RPN + RoI head frozen (Table 5: updating all weights is inferior). We adapt
    the ResNet-FPN feature extractor (``tta_param_selector="backbone"``); RPN +
    box head stay frozen.
  * **Self-training** — an EMA teacher's confident proposals (foreground prob > τ,
    background = index 0) supervise the student via class CE + box L1, using the
    shared-proposals trick (teacher features pooled on the student's proposals,
    so per-proposal outputs correspond without a matcher).
  * **Feature-alignment regularization** — global per-channel mean/var of every
    backbone BatchNorm input is L1-aligned to that layer's stored source
    ``running_mean``/``running_var`` (real source-domain stats; the ActMAD
    mechanism), anchoring the backbone against drift.

Documented compromises vs. the original Faster-R-CNN STFAR: (1) the paper aligns
**Gaussian mean + full covariance** via symmetric-KL over global *and* foreground
RoI features; the foreground-RoI source stats need an offline pass over COCO-clean
(forbidden here), so we (a) keep the source-anchored **global** BN alignment and
(b) substitute an **online EMA** of the stream's own foreground RoI features as a
self-consistency target for the foreground term (mean + L1, not full-cov KL).
(2) lr follows the shared detection grid, not the paper's per-dataset lr.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..source_models.torchvision_det import frcnn_box_deltas_for, frcnn_foreground
from ._common import clone_state
from .base import TTAMethod
from .mixins import TeacherStudentMixin


def _has_running_stats(module) -> bool:
    rm = getattr(module, "running_mean", None)
    rv = getattr(module, "running_var", None)
    return isinstance(rm, torch.Tensor) and isinstance(rv, torch.Tensor)


@register_adapter("stfar", task_type="detection", arch="faster_rcnn")
class STFARDetectionRCNN(TeacherStudentMixin, TTAMethod):
    task_type = "detection"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "backbone"   # paper updates backbone only, head frozen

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
        self.align_weight = float(config.get("align_weight", 0.1))
        self.var_weight = float(config.get("var_weight", 1.0))
        self.roi_align_weight = float(config.get("roi_align_weight", 0.01))
        self.roi_ema_decay = float(config.get("roi_ema_decay", 0.9))

        self.detector = model.detector
        self.backbone = model.backbone           # feature extractor (has real BN)
        # Faithful: freeze the whole detector, then re-enable the backbone only.
        self.detector.requires_grad_(False)
        self._source_state = clone_state(self.detector)

        # Global feature-alignment hooks on backbone BN inputs -> source stats.
        self._captured: dict[int, torch.Tensor] = {}
        self._targets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles: list = []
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
            raise RuntimeError("STFAR-rcnn found no backbone params to adapt.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.detector)
        self._roi_ema: torch.Tensor | None = None

    def _hook(self, key):
        def h(_module, inputs):
            if inputs:
                self._captured[key] = inputs[0]
        return h

    def _align_loss(self) -> torch.Tensor | None:
        loss = None
        for k, xin in self._captured.items():
            dims = (0,) + tuple(range(2, xin.ndim))
            mean, var = xin.mean(dims), xin.var(dims, unbiased=False)
            tm, tv = self._targets[k]
            term = (F.l1_loss(mean, tm.to(mean))
                    + self.var_weight * F.l1_loss(var, tv.to(var)))
            loss = term if loss is None else loss + term
        return loss / max(len(self._captured), 1) if loss is not None else None

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self._captured.clear()
            cl_s, br_s = self.model(x)            # student (grad); backbone hooks fire
            cache = self.model._cache
            with torch.no_grad():
                cl_t, br_t, *_ = self.model.head_on(
                    self.teacher, cache["image_tensors"], cache["proposals"],
                    cache["image_sizes"])
                scores_t, labels_t = frcnn_foreground(cl_t)
                conf = scores_t > self.conf_threshold

            loss = cl_s.sum() * 0.0
            if bool(conf.any()):
                loss = loss + F.cross_entropy(cl_s[conf], labels_t[conf])
                box_s = frcnn_box_deltas_for(br_s, labels_t)[conf]
                box_t = frcnn_box_deltas_for(br_t, labels_t)[conf].detach()
                loss = loss + self.box_weight * F.l1_loss(box_s, box_t)
            bg = ~conf
            if self.bg_weight > 0 and bool(bg.any()):
                bg_target = torch.zeros(int(bg.sum()), dtype=torch.long,
                                        device=x.device)
                loss = loss + self.bg_weight * F.cross_entropy(cl_s[bg], bg_target)

            align = self._align_loss()
            if align is not None:
                loss = loss + self.align_weight * align

            # Foreground RoI alignment (online-EMA self-consistency substitute).
            if self.roi_align_weight > 0 and bool(conf.any()):
                fg_feat = cache["box_head_out"][conf].mean(dim=0)
                if self._roi_ema is None:
                    self._roi_ema = fg_feat.detach()
                loss = loss + self.roi_align_weight * F.l1_loss(
                    fg_feat, self._roi_ema)
                self._roi_ema = (self.roi_ema_decay * self._roi_ema
                                 + (1 - self.roi_ema_decay) * fg_feat.detach())

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.detector, self.teacher_decay)

        with torch.no_grad():
            self.model(x)
            cache = self.model._cache
            cl_t, br_t, *_ = self.model.head_on(
                self.teacher, cache["image_tensors"], cache["proposals"],
                cache["image_sizes"])
        return self.model.postprocess(self.detector, cl_t, br_t,
                                      cache["proposals"], cache["image_sizes"])

    def reset(self) -> None:
        self.detector.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher = self._teacher_init(self.detector)
        self._captured.clear()
        self._roi_ema = None
