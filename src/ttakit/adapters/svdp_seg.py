"""SVDP: Sparse Visual Domain Prompts for continual test-time segmentation.

Yang et al., AAAI 2024 ("Exploring Sparse Visual Prompt for Domain Adaptive
Dense Prediction"). SVDP adapts dense prediction at test time by learning an
*input-space* visual prompt that is applied **sparsely** — only where the model
is uncertain — and trains it (plus the norm affine) with mean-teacher pseudo
labels over the continual stream.

Implementation on SegFormer:
  * a learnable prompt ``P`` (1, 3, H, W), lazily sized to the input, added to
    the image only at high-uncertainty pixels (top ``sparsity`` fraction by the
    teacher's per-pixel entropy) — this is the "sparse" part;
  * an EMA teacher provides the pseudo-label target; the student (image + sparse
    prompt) is trained with soft cross-entropy + entropy; the prompt and the
    LayerNorm affine are the trainable parameters;
  * prediction comes from the prompted student.

----

SVDP(AAAI 2024):面向密集预测的稀疏视觉域提示。学习一个输入空间的视觉 prompt,
仅在模型不确定的像素(按 teacher 逐像素熵取 top 比例)稀疏施加,用 mean-teacher
伪标签训练 prompt + 归一化 affine,持续分割 TTA。预测来自加了稀疏 prompt 的 student。
"""
from __future__ import annotations

import copy
from typing import Any, Optional

import torch

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import SegmentationPrediction
from ._common import (
    backbone_of,
    clone_state,
    configure_for_norm_tta,
    seg_forward,
    soft_cross_entropy,
    softmax_entropy_per_sample,
)
from .base import TTAMethod
from .mixins import TeacherStudentMixin


@register_adapter("svdp", task_type="segmentation")
class SVDPSegmentation(TeacherStudentMixin, TTAMethod):
    task_type = "segmentation"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.prompt_lr = float(config.get("prompt_lr", 1e-2))
        self.momentum = float(config.get("momentum", 0.9))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.teacher_decay = float(config.get("teacher_decay", 0.999))
        self.sparsity = float(config.get("sparsity", 0.5))   # fraction prompted
        self.entropy_weight = float(config.get("entropy_weight", 1.0))

        self.backbone = backbone_of(model)
        configure_for_norm_tta(self.backbone, train_all=False)  # LN affine grad
        self._source_state = clone_state(self.backbone)
        self._affine = [p for p in model.tta_params(self.tta_param_selector)]
        self.teacher = self._teacher_init(self.backbone)

        self.prompt: Optional[torch.nn.Parameter] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self._pristine_optimizer_state = None

    def _ensure_prompt(self, x: torch.Tensor) -> None:
        if self.prompt is not None and self.prompt.shape[-2:] == x.shape[-2:]:
            return
        self.prompt = torch.nn.Parameter(torch.zeros(1, x.shape[1], *x.shape[-2:],
                                                     device=x.device))
        self.optimizer = torch.optim.SGD(
            [{"params": [self.prompt], "lr": self.prompt_lr},
             {"params": self._affine, "lr": self.lr}],
            momentum=self.momentum)
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

    def _sparse_mask(self, entropy: torch.Tensor) -> torch.Tensor:
        # entropy: (B, H, W) -> (B, 1, H, W) keeping the top `sparsity` fraction.
        b = entropy.shape[0]
        flat = entropy.reshape(b, -1)
        k = max(1, int(self.sparsity * flat.shape[1]))
        thresh = flat.kthvalue(flat.shape[1] - k + 1, dim=1, keepdim=True).values
        mask = (flat >= thresh).reshape(entropy.shape).unsqueeze(1).to(entropy.dtype)
        return mask

    def _prompted(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return x + mask * self.prompt

    def adapt_and_predict(self, x: torch.Tensor) -> SegmentationPrediction:
        self._ensure_prompt(x)
        for _ in range(self.steps):
            with torch.no_grad():
                t_logits = seg_forward(self.teacher, x)
                t_prob = t_logits.softmax(dim=1)
                ent = softmax_entropy_per_sample(t_logits, dim=1)   # (B,H,W)
            mask = self._sparse_mask(ent)
            s_logits = self.model(self._prompted(x, mask))
            loss = soft_cross_entropy(s_logits, t_prob, dim=1)
            loss = loss + self.entropy_weight * softmax_entropy_per_sample(
                s_logits, dim=1).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._teacher_update(self.teacher, self.backbone, self.teacher_decay)

        with torch.no_grad():
            ent = softmax_entropy_per_sample(seg_forward(self.teacher, x), dim=1)
            mask = self._sparse_mask(ent)
            logits = self.model(self._prompted(x, mask))
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.teacher = self._teacher_init(self.backbone)
        self.prompt = None
        self.optimizer = None
