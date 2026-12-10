"""MemCLR: Memory-based Contrastive Learning for test-time object detection.

VS et al., WACV 2023 ("Towards Online Domain Adaptive Object Detection" /
MemCLR). A mean-teacher detector with a **memory bank of instance features** and
a contrastive consistency objective: the student's per-object representation is
pulled toward the EMA teacher's representation of the same object and pushed away
from a memory of other instances.

Implementation fitting the harness detection contract ``(logits [B,Q,C+1],
boxes [B,Q,4])``: each object query's foreground class distribution
(``softmax(logits)[...,:-1]``, L2-normalized) is used as its instance embedding.
For teacher-confident queries (EMA teacher → query slots correspond to the
student's), a MoCo-style InfoNCE makes the student embedding match the teacher
embedding (positive) against in-batch + memory-bank negatives. The teacher EMA
is updated and its confident embeddings are pushed to the memory bank. Adapts
the transformer LayerNorm affine; prediction from the teacher.

----

MemCLR(WACV 2023):带实例特征记忆库的 mean-teacher 检测 TTA + 对比一致性。按本框架
检测约定,用每个 object query 的前景类别分布(softmax 去掉 no-object 后 L2 归一化)
作实例 embedding;对 teacher 高置信 query(EMA→query 槽位对应)做 MoCo 式 InfoNCE,
student embedding 对齐 teacher(正样本),以 batch 内 + 记忆库为负样本。更新 EMA 并把
teacher 置信 embedding 入库。适配 transformer LayerNorm;预测取 teacher。
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ._common import det_postprocess, l2_normalize
from .base import TTAMethod
from .mixins import BNAdaptMixin, TeacherStudentMixin


def _pair(out):
    return (out[0], out[1]) if isinstance(out, tuple) else (out.logits, out.pred_boxes)


@register_adapter("memclr", task_type="detection")
class MemCLRDetection(BNAdaptMixin, TeacherStudentMixin, TTAMethod):
    task_type = "detection"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-5))
        self.momentum = float(config.get("momentum", 0.9))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.conf_threshold = float(config.get("conf_threshold", 0.5))
        self.temperature = float(config.get("temperature", 0.1))
        self.memory_size = int(config.get("memory_size", 256))

        self.backbone = model.backbone if hasattr(model, "backbone") else model
        self._bn_configure(self.backbone)
        self._bn_snapshot(self.backbone)
        params = list(model.tta_params(self.tta_param_selector))
        if not params:
            raise RuntimeError("MemCLR found no norm-affine params to adapt.")
        self.optimizer = torch.optim.SGD(params, lr=self.lr, momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.teacher = self._teacher_init(self.backbone)
        self._memory: torch.Tensor | None = None   # (K, C) detached teacher embs

    @staticmethod
    def _embed(logits: torch.Tensor) -> torch.Tensor:
        # (B, Q, C+1) -> (B, Q, C) foreground prob, L2-normalized instance embed.
        return l2_normalize(logits.softmax(dim=-1)[..., :-1], dim=-1)

    def _push_memory(self, emb: torch.Tensor) -> None:
        emb = emb.detach()
        self._memory = emb if self._memory is None else torch.cat([self._memory, emb], 0)
        if self._memory.shape[0] > self.memory_size:
            self._memory = self._memory[-self.memory_size:]

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            with torch.no_grad():
                logits_t, _ = _pair(self.teacher(x))
                fg = logits_t.softmax(dim=-1)[..., :-1]
                scores_t, _ = fg.max(dim=-1)
                conf = scores_t > self.conf_threshold           # (B, Q)
                z_t_full = self._embed(logits_t)

            logits_s, boxes_s = self.model(x)
            loss = logits_s.sum() * 0.0
            if bool(conf.any()):
                z_s = self._embed(logits_s)[conf]                # (M, C) grad
                z_t = z_t_full[conf]                             # (M, C) detached
                keys = z_t if self._memory is None else torch.cat([z_t, self._memory], 0)
                sim = (z_s @ keys.t()) / self.temperature        # (M, M+K)
                target = torch.arange(z_s.shape[0], device=x.device)
                loss = loss + F.cross_entropy(sim, target)
                self._push_memory(z_t)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.backbone, self.teacher_decay)

        with torch.no_grad():
            logits_t, boxes_t = _pair(self.teacher(x))
        return det_postprocess(logits_t, boxes_t)

    def reset(self) -> None:
        self._bn_restore(self.backbone)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.teacher = self._teacher_init(self.backbone)
        self._memory = None
