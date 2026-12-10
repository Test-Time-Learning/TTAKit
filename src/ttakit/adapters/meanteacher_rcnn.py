"""Mean-Teacher self-training for the Faster R-CNN family. Separate file so its
``adapter_code_hash`` is independent of the DETR variant (``meanteacher_det.py``).

Two-stage detectors have no DETR query slots, and an EMA teacher's own RPN
yields different proposals than the student — so there is no per-slot
correspondence to distill across. We use the **shared-proposals trick**
(``source_model.head_on``): pool the teacher's features on the *student's*
proposals, giving aligned per-proposal ``(class_logits, box_regression)`` for a
matcher-free distillation. Teacher confident proposal (foreground prob > τ,
background = index 0) → student learns its class (CE) + box (L1 on the
class-specific regression deltas); non-confident → pushed to background. Adapts
the backbone BN affine; prediction comes from the teacher (on shared proposals).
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


@register_adapter("meanteacher", task_type="detection", arch="faster_rcnn")
class MeanTeacherDetectionRCNN(TeacherStudentMixin, TTAMethod):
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

        self.detector = model.detector
        self._source_state = clone_state(self.detector)
        params = list(model.tta_params(self.tta_param_selector))
        if not params:
            raise RuntimeError("MeanTeacher-rcnn found no BN affine params.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.detector)

    def _teacher_on_student_proposals(self, cache):
        return self.model.head_on(self.teacher, cache["image_tensors"],
                                  cache["proposals"], cache["image_sizes"])

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            cl_s, br_s = self.model(x)              # student (grad); caches state
            cache = self.model._cache
            with torch.no_grad():
                cl_t, br_t, *_ = self._teacher_on_student_proposals(cache)
                scores_t, labels_t = frcnn_foreground(cl_t)   # COCO ids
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
                                        device=x.device)   # background = index 0
                loss = loss + self.bg_weight * F.cross_entropy(cl_s[bg], bg_target)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.detector, self.teacher_decay)

        with torch.no_grad():
            self.model(x)
            cache = self.model._cache
            cl_t, br_t, *_ = self._teacher_on_student_proposals(cache)
        return self.model.postprocess(self.detector, cl_t, br_t,
                                      cache["proposals"], cache["image_sizes"])

    def reset(self) -> None:
        self.detector.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher = self._teacher_init(self.detector)
