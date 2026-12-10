"""FullyTTA / IoU-Filter for the Faster R-CNN family (Ruan & Tang, CVPRW 2024,
"Fully Test-time Adaptation for Object Detection"). New file → its own
``adapter_code_hash``.

FullyTTA self-trains a detector on its own pseudo-detections, with the key idea
that pseudo-box quality should be judged by an **IoU-based indicator
complementary to confidence**, not confidence alone. An EMA teacher proposes
labels on the student's proposals (shared-proposals trick); we then keep a
confident proposal only if it has **localization consensus** — a same-class
confident proposal that highly overlaps it (IoU > ``iou_keep``). The student is
trained (class CE + box L1) on the surviving high-quality pseudo-labels. Adapts
the backbone (the OSHOT/FullyTTA line fine-tunes the feature extractor).

Documented compromise: the original uses learned IoU indicators; torchvision
Faster R-CNN has no IoU head, so we use geometric IoU agreement among the
teacher's confident proposals as the localization-quality signal.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..source_models.torchvision_det import frcnn_box_deltas_for, frcnn_foreground
from ._common import clone_state
from .base import TTAMethod
from .mixins import TeacherStudentMixin


@register_adapter("ioufilter", task_type="detection", arch="faster_rcnn")
class IoUFilterDetectionRCNN(TeacherStudentMixin, TTAMethod):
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
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.conf_threshold = float(config.get("conf_threshold", 0.5))
        self.iou_keep = float(config.get("iou_keep", 0.6))
        self.box_weight = float(config.get("box_weight", 1.0))

        self.detector = model.detector
        self.detector.requires_grad_(False)
        self._source_state = clone_state(self.detector)
        params = list(model.tta_params(self.tta_param_selector))
        for p in params:
            p.requires_grad_(True)
        if not params:
            raise RuntimeError("IoU-Filter-rcnn found no backbone params.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.detector)

    def _iou_filter(self, proposals: torch.Tensor, conf: torch.Tensor,
                    labels: torch.Tensor) -> torch.Tensor:
        """Keep confident proposals that have a same-class, high-IoU neighbor
        (localization consensus). Falls back to plain confidence if there are
        fewer than two confident proposals to cross-check."""
        keep = torch.zeros_like(conf)
        idx = conf.nonzero(as_tuple=True)[0]
        if idx.numel() < 2:
            return conf
        boxes, labs = proposals[idx], labels[idx]
        iou = box_iou(boxes, boxes)
        iou.fill_diagonal_(0)
        same = labs[:, None] == labs[None, :]
        agree = ((iou > self.iou_keep) & same).any(dim=1)
        keep[idx[agree]] = True
        return keep

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            cl_s, br_s = self.model(x)
            cache = self.model._cache
            with torch.no_grad():
                cl_t, br_t, *_ = self.model.head_on(
                    self.teacher, cache["image_tensors"], cache["proposals"],
                    cache["image_sizes"])
                scores_t, labels_t = frcnn_foreground(cl_t)
                conf = scores_t > self.conf_threshold
                keep = self._iou_filter(cache["proposals"][0], conf, labels_t)

            loss = cl_s.sum() * 0.0
            if bool(keep.any()):
                loss = loss + F.cross_entropy(cl_s[keep], labels_t[keep])
                box_s = frcnn_box_deltas_for(br_s, labels_t)[keep]
                box_t = frcnn_box_deltas_for(br_t, labels_t)[keep].detach()
                loss = loss + self.box_weight * F.l1_loss(box_s, box_t)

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
