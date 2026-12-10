"""CoTTA for the Faster R-CNN family. Separate file so its ``adapter_code_hash``
is independent of the DETR variant (``cotta_det.py``).

Mean-teacher consistency over the per-proposal class distribution, using the
shared-proposals trick (teacher features pooled on the student's proposals, so
the soft target aligns per proposal). Stochastic restoration pulls the adapted
BN affine back toward source to bound long-stream drift. Geometric augmentation
is omitted (as in ``cotta_det.py``): hflip would desynchronize the proposal↔box
correspondence two-stage box regression relies on. Adapts the backbone BN affine
(``all``-param CoTTA collapses a detector under batch-1 online updates).
Prediction comes from the teacher.
"""
from __future__ import annotations

import copy
from typing import Any

import torch

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ._common import clone_state, soft_cross_entropy
from .base import TTAMethod
from .mixins import TeacherStudentMixin


@register_adapter("cotta", task_type="detection", arch="faster_rcnn")
class CoTTADetectionRCNN(TeacherStudentMixin, TTAMethod):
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
        self.restore_prob = float(config.get("restore_prob", 0.01))

        self.detector = model.detector
        self._source_state = clone_state(self.detector)
        self._params = list(model.tta_params(self.tta_param_selector))
        if not self._params:
            raise RuntimeError("CoTTA-rcnn found no BN affine params.")
        self._source_params = [p.detach().clone() for p in self._params]
        self.optimizer = torch.optim.SGD(self._params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.detector)

    def _teacher_target(self, cache) -> torch.Tensor:
        cl_t, _br, *_ = self.model.head_on(
            self.teacher, cache["image_tensors"], cache["proposals"],
            cache["image_sizes"])
        return cl_t.softmax(dim=-1)

    @torch.no_grad()
    def _stochastic_restore(self) -> None:
        if self.restore_prob <= 0:
            return
        for p, src in zip(self._params, self._source_params):
            mask = (torch.rand_like(p) < self.restore_prob)
            p.data = torch.where(mask, src.to(p.device), p.data)

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            cl_s, _br_s = self.model(x)
            cache = self.model._cache
            with torch.no_grad():
                target = self._teacher_target(cache)
            loss = soft_cross_entropy(cl_s, target, dim=-1)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.detector, self.teacher_decay)
            self._stochastic_restore()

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
        self._source_params = [p.detach().clone() for p in self._params]
        self.teacher = self._teacher_init(self.detector)
