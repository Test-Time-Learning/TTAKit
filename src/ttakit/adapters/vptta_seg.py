"""VPTTA: Visual Prompt-based Test-Time Adaptation for segmentation.

Chen et al., CVPR 2024 ("Each Test Image Deserves A Specific Prompt"). VPTTA is
a *single-image* (episodic) method: for each test image it learns a small
**low-frequency visual prompt** (added to the low-frequency amplitude of the
input's Fourier spectrum) by a few entropy-minimization warm-up steps, applies
it, and predicts — then moves on. A light EMA "memory" warm-starts the next
image's prompt (the paper's prompt memory bank, simplified to an EMA here).

It never updates the backbone — only the input-space prompt — so it is gradient-
based but episodic and cheap. Faithful core: low-freq FFT prompt + per-image
entropy warm-up.

----

VPTTA(CVPR 2024):单图(episodic)分割 TTA。对每张测试图,在其傅里叶低频幅度上加
一个可学习的低频视觉 prompt,用若干步熵最小化 warm-up 学到,施加后预测;用一个
EMA"记忆"为下一张图 warm-start prompt(论文的 prompt memory bank,这里简化为 EMA)。
不更新 backbone,只学输入 prompt。
"""
from __future__ import annotations

from typing import Any, Optional

import torch

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import SegmentationPrediction
from ._common import backbone_of, softmax_entropy_per_sample
from .base import TTAMethod


@register_adapter("vptta", task_type="segmentation")
class VPTTASegmentation(TTAMethod):
    task_type = "segmentation"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "none"   # only the input prompt is learned

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.prompt_lr = float(config.get("prompt_lr", 1e-2))
        self.warmup_steps = int(config.get("warmup_steps",
                                           config.get("steps", 4)))
        self.low_freq_ratio = float(config.get("low_freq_ratio", 0.1))
        self.memory_decay = float(config.get("memory_decay", 0.9))

        self.backbone = backbone_of(model)
        self.backbone.eval()
        self.backbone.requires_grad_(False)
        self._prompt_mem: Optional[torch.Tensor] = None   # EMA warm-start

    def _bands(self, x: torch.Tensor) -> tuple[int, int]:
        h, w = x.shape[-2:]
        kh = max(1, int(self.low_freq_ratio * h))
        kw = max(1, int(self.low_freq_ratio * (w // 2 + 1)))
        return kh, kw

    def _apply_prompt(self, x: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        X = torch.fft.rfft2(x, norm="ortho")
        amp, pha = X.abs(), X.angle()
        kh, kw = prompt.shape[-2:]
        amp = amp.clone()
        amp[..., :kh, :kw] = amp[..., :kh, :kw] + prompt
        return torch.fft.irfft2(torch.polar(amp, pha), s=x.shape[-2:], norm="ortho")

    def adapt_and_predict(self, x: torch.Tensor) -> SegmentationPrediction:
        kh, kw = self._bands(x)
        init = (self._prompt_mem if self._prompt_mem is not None
                and self._prompt_mem.shape[-2:] == (kh, kw)
                else torch.zeros(1, x.shape[1], kh, kw, device=x.device))
        prompt = torch.nn.Parameter(init.clone())
        opt = torch.optim.Adam([prompt], lr=self.prompt_lr)
        for _ in range(max(1, self.warmup_steps)):
            logits = self.model(self._apply_prompt(x, prompt))
            loss = softmax_entropy_per_sample(logits, dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            p = prompt.detach()
            self._prompt_mem = (p if self._prompt_mem is None
                                or self._prompt_mem.shape != p.shape
                                else self.memory_decay * self._prompt_mem
                                + (1 - self.memory_decay) * p)
            logits = self.model(self._apply_prompt(x, prompt.detach()))
        return SegmentationPrediction(class_map=logits.argmax(dim=1).detach())

    def reset(self) -> None:
        self._prompt_mem = None
