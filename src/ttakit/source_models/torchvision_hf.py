"""Load a source model from a 1-repo-per-model HF checkpoint whose arch is
not in timm. We download `model.safetensors` from the repo root at the
pinned revision, then load its state_dict into a local arch.

Used for our `TTA-{DATASET_BASE}-{MODEL}` naming convention where each
canonical TTA source model has its own HF repo.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterator

import torch
import torchvision.transforms as T
from torch import nn
from PIL import Image

from ..registry import register_source_model_loader
from ..specs import SourceModelSpec
from .archs import wrn_40_2_augmix
from .base import SourceModel


def _resnet50(num_classes: int) -> nn.Module:
    from torchvision.models import resnet50
    return resnet50(weights=None, num_classes=num_classes)


def _resnet18(num_classes: int) -> nn.Module:
    from torchvision.models import resnet18
    return resnet18(weights=None, num_classes=num_classes)


def _resnet101(num_classes: int) -> nn.Module:
    from torchvision.models import resnet101
    return resnet101(weights=None, num_classes=num_classes)


def _timm_arch(timm_name: str) -> Callable[[int], nn.Module]:
    """Build a timm arch (weightless) — state_dict is loaded from the HF repo
    by the torchvision_hf loader, so the arch must match the published weights.
    Used for ViT / ConvNeXt / etc. across datasets (num_classes routes the head)."""
    def builder(num_classes: int) -> nn.Module:
        import timm
        return timm.create_model(timm_name, pretrained=False,
                                 num_classes=num_classes)
    return builder


# Archs callable by `SourceModelSpec.arch` — registered here so the
# publishing scripts and the loader share the same lookup.
_ARCH_REGISTRY: dict[str, Callable[[int], nn.Module]] = {
    "resnet50": _resnet50,
    "resnet18": _resnet18,
    "resnet101": _resnet101,
    "wrn_40_2_augmix": wrn_40_2_augmix,
    # timm archs (ViT / ConvNeXt) — same builder for any dataset; the
    # published weights + num_classes determine the concrete model.
    "vit_base_patch16_224": _timm_arch("vit_base_patch16_224"),
    "vit_small_patch16_224": _timm_arch("vit_small_patch16_224"),
    "convnext_tiny": _timm_arch("convnext_tiny"),
    # Vendored RobustBench archs (literature-standard CIFAR-TTA source models).
    "wrn_28_10": lambda num_classes: __import__(
        "ttakit.source_models.archs.rb_models", fromlist=["WideResNet"]
    ).WideResNet(depth=28, widen_factor=10, num_classes=num_classes),
    "resnext29_augmix": lambda num_classes: __import__(
        "ttakit.source_models.archs.rb_models", fromlist=["Hendrycks2020AugMixResNeXtNet"]
    ).Hendrycks2020AugMixResNeXtNet(num_classes=num_classes),
}


def register_arch(name: str):
    def deco(fn):
        if name in _ARCH_REGISTRY:
            raise ValueError(f"Arch '{name}' already registered")
        _ARCH_REGISTRY[name] = fn
        return fn
    return deco


def build_arch(arch: str, num_classes: int) -> nn.Module:
    # `chenyaofo:<name>` builds a CIFAR arch (ResNet/MobileNet/RepVGG/VGG/
    # ShuffleNet/ViT) from the VENDORED chenyaofo/pytorch-cifar-models code
    # (src/.../archs/cifar_models). Weights load from our WNJXYK HF mirror —
    # fully self-contained, no torch.hub / network at runtime (works offline).
    if arch.startswith("chenyaofo:"):
        from .archs import cifar_models
        return getattr(cifar_models, arch.split(":", 1)[1])(pretrained=False)
    if arch not in _ARCH_REGISTRY:
        raise KeyError(f"Unknown arch '{arch}'. Known: {sorted(_ARCH_REGISTRY)}")
    return _ARCH_REGISTRY[arch](num_classes=num_classes)


_PREPROCESS_WORKERS = int(os.environ.get("TTAKIT_PREPROCESS_WORKERS", "4"))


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
        # PIL/torchvision transforms drop the GIL inside C extensions, so a
        # ThreadPoolExecutor genuinely parallelizes per-image work. The single-
        # threaded list-comp version was the wall-clock bottleneck on
        # ImageNet-C (each 224×224 transform takes a few ms). Set
        # TTAKIT_PREPROCESS_WORKERS=0 to disable (for debug/tests).
        self._preprocess_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=_PREPROCESS_WORKERS, thread_name_prefix="preproc")
            if _PREPROCESS_WORKERS > 0
            else None
        )

    def _apply_transform(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img.convert("RGB"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        device = next(self.backbone.parameters()).device
        if isinstance(raw_inputs, torch.Tensor):
            return raw_inputs.to(device)
        if isinstance(raw_inputs, Image.Image):
            raw_inputs = [raw_inputs]
        if self._preprocess_pool is not None and len(raw_inputs) > 1:
            tensors = list(self._preprocess_pool.map(self._apply_transform, raw_inputs))
        else:
            tensors = [self._apply_transform(img) for img in raw_inputs]
        return torch.stack(tensors, dim=0).to(device)

    def __deepcopy__(self, memo: dict) -> "TorchvisionHFSourceModel":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "_preprocess_pool":
                # ThreadPoolExecutor contains non-picklable SimpleQueues.
                # Teacher copies only call forward(), not preprocess(), so
                # setting the pool to None is safe.
                setattr(result, k, None)
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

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
