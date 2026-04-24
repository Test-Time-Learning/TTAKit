"""Load a source model from Hugging Face Hub via timm.

timm supports HF Hub natively: model_name='hf-hub:org/name@revision'
pulls the checkpoint, resolves pretrained_cfg, and returns an nn.Module.
"""
from __future__ import annotations

from typing import Any, Iterator

import torch
import torchvision.transforms as T
from torch import nn
from PIL import Image

from ..registry import register_source_model_loader
from ..specs import SourceModelSpec
from .base import SourceModel


class TimmHFSourceModel(SourceModel):
    def __init__(self, spec: SourceModelSpec, backbone: nn.Module):
        super().__init__(spec)
        self.backbone = backbone
        self.backbone.eval()
        self.transform = T.Compose([
            T.Resize(spec.input_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(spec.input_size),
            T.ToTensor(),
            T.Normalize(mean=list(spec.normalization_mean),
                        std=list(spec.normalization_std)),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        device = next(self.backbone.parameters()).device
        if isinstance(raw_inputs, torch.Tensor):
            return raw_inputs.to(device)
        if isinstance(raw_inputs, Image.Image):
            raw_inputs = [raw_inputs]
        tensors = [self.transform(img.convert("RGB")) for img in raw_inputs]
        return torch.stack(tensors, dim=0).to(device)

    def tta_params(self, selector: str) -> Iterator[nn.Parameter]:
        if selector == "none":
            return iter([])
        if selector == "all":
            return self.backbone.parameters()
        if selector in ("bn_affine", "bn_all"):
            params = []
            for m in self.backbone.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                                  nn.GroupNorm, nn.LayerNorm)):
                    if m.weight is not None:
                        params.append(m.weight)
                    if m.bias is not None:
                        params.append(m.bias)
            return iter(params)
        if selector == "prompt":
            raise NotImplementedError(
                "Prompt-tuning TTA needs a prompt-injection wrapper; "
                "see adapters/tpt.py (not yet scaffolded).")
        raise ValueError(f"Unknown tta_param_selector '{selector}'")


@register_source_model_loader("timm")
def load_timm_hf(spec: SourceModelSpec) -> SourceModel:
    if spec.task_type != "classification":
        raise ValueError(
            f"timm loader only supports task_type='classification', got "
            f"'{spec.task_type}'. Use transformers/ultralytics for det/seg."
        )
    import timm
    model_name = spec.timm_model_name or f"hf-hub:{spec.hf_repo}@{spec.revision}"
    backbone = timm.create_model(model_name, pretrained=True,
                                 num_classes=spec.num_classes)
    return TimmHFSourceModel(spec, backbone)
