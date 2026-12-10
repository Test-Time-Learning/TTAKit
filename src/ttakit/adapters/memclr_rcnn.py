"""MemCLR for the Faster R-CNN family (VS et al., WACV 2023) — its native home.
Separate file so its ``adapter_code_hash`` is independent of the DETR port
(``memclr_det.py``).

**Native win over the DETR port.** MemCLR contrasts *instance* (object) features.
On two-stage detectors the natural instance embedding is the RoI feature: we use
the L2-normalized ``box_head_out`` (1024-d per proposal), a real instance
representation — unlike the DETR port, which had to fall back on the per-query
class-probability vector as a pseudo-embedding. With the shared-proposals trick
(teacher features pooled on the student's proposals), student proposal ``i`` and
teacher proposal ``i`` are the same object, giving clean positives.

MoCo-style InfoNCE: for teacher-confident proposals, the student embedding is
pulled to the teacher embedding (positive) against in-batch + memory-bank
negatives; the teacher (EMA) embeddings are pushed to a FIFO memory bank. Adapts
the backbone BN affine; prediction comes from the teacher.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..source_models.torchvision_det import frcnn_foreground
from ._common import clone_state, l2_normalize
from .base import TTAMethod
from .mixins import TeacherStudentMixin


@register_adapter("memclr", task_type="detection", arch="faster_rcnn")
class MemCLRDetectionRCNN(TeacherStudentMixin, TTAMethod):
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
        self.temperature = float(config.get("temperature", 0.1))
        self.memory_size = int(config.get("memory_size", 256))

        self.detector = model.detector
        self._source_state = clone_state(self.detector)
        params = list(model.tta_params(self.tta_param_selector))
        if not params:
            raise RuntimeError("MemCLR-rcnn found no BN affine params.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr,
                                         momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(
            self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.detector)
        self._memory: torch.Tensor | None = None   # (K, 1024) detached teacher embs

    def _push_memory(self, emb: torch.Tensor) -> None:
        emb = emb.detach()
        self._memory = emb if self._memory is None else torch.cat([self._memory, emb], 0)
        if self._memory.shape[0] > self.memory_size:
            self._memory = self._memory[-self.memory_size:]

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            cl_s, _br_s = self.model(x)
            cache = self.model._cache
            with torch.no_grad():
                cl_t, _br_t, _bf_t, box_head_t, _ = self.model.head_on(
                    self.teacher, cache["image_tensors"], cache["proposals"],
                    cache["image_sizes"])
                scores_t, _labels_t = frcnn_foreground(cl_t)
                conf = scores_t > self.conf_threshold
                z_t_full = l2_normalize(box_head_t, dim=-1)

            z_s = l2_normalize(cache["box_head_out"], dim=-1)   # (P, 1024) grad
            loss = z_s.sum() * 0.0
            if bool(conf.any()):
                zs = z_s[conf]                                  # (M, 1024)
                zt = z_t_full[conf]                             # (M, 1024) detached
                keys = zt if self._memory is None else torch.cat([zt, self._memory], 0)
                sim = (zs @ keys.t()) / self.temperature        # (M, M+K)
                target = torch.arange(zs.shape[0], device=x.device)
                loss = loss + F.cross_entropy(sim, target)
                self._push_memory(zt)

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
        self._memory = None
