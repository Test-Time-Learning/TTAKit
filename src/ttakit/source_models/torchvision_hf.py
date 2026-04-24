"""Load a source model from a 1-repo-per-model HF checkpoint whose arch is
not in timm. We download `model.safetensors` from the repo root at the
pinned revision, then load its state_dict into a local arch.

Used for our `TTA-{DATASET_BASE}-{MODEL}` naming convention where each
canonical TTA source model has its own HF repo.
"""
from __future__ import annotations

from typing import Any, Iterator

import torch
import torchvision.transforms as T
from torch import nn
from PIL import Image

from ..registry import register_source_model_loader
from ..specs import SourceModelSpec
from .archs import wrn_40_2_augmix
from .base import SourceModel


# Archs callable by `SourceModelSpec.arch` — registered here so the
# publishing scripts and the loader share the same lookup.
_ARCH_REGISTRY: dict[str, callable] = {
    "wrn_40_2_augmix": wrn_40_2_augmix,
}


def register_arch(name: str):
    def deco(fn):
        if name in _ARCH_REGISTRY:
            raise ValueError(f"Arch '{name}' already registered")
        _ARCH_REGISTRY[name] = fn
        return fn
    return deco


def build_arch(arch: str, num_classes: int) -> nn.Module:
    if arch not in _ARCH_REGISTRY:
        raise KeyError(f"Unknown arch '{arch}'. Known: {sorted(_ARCH_REGISTRY)}")
    return _ARCH_REGISTRY[arch](num_classes=num_classes)


class TorchvisionHFSourceModel(SourceModel):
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
        raise ValueError(f"Unknown tta_param_selector '{selector}'")


@register_source_model_loader("torchvision_hf")
def load_torchvision_hf(spec: SourceModelSpec) -> SourceModel:
    if spec.arch is None:
        raise ValueError("torchvision_hf loader requires `arch` in the spec.")

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors

    weights_path = hf_hub_download(
        repo_id=spec.hf_repo,
        filename="model.safetensors",
        revision=spec.revision,
    )
    state_dict = load_safetensors(weights_path)

    model = build_arch(spec.arch, num_classes=spec.num_classes)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"state_dict mismatch: missing={missing}, unexpected={unexpected}"
        )
    return TorchvisionHFSourceModel(spec, model)
