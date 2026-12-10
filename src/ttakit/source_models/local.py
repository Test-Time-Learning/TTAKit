"""Local source-model shim: wrap an arbitrary `nn.Module` into a SourceModel
so Library users can drop in their own model without going through HF.

The wrapper is deliberately permissive:
  - If `preprocess` is None, inputs pass through unchanged (module must
    already accept what the Dataset yields).
  - `tta_params_fn` defaults to a BN/LN/GN-affine sweep, matching the
    behavior Framework users get from `bn_affine` on timm_hf.
  - `task_type` is declared by the caller; we don't try to infer.
"""
from __future__ import annotations

from typing import Any, Callable, Iterator, Optional

import torch
from torch import nn

from ..specs import SourceModelSpec, TaskType
from .base import SourceModel


def _default_bn_affine(backbone: nn.Module) -> Iterator[nn.Parameter]:
    for m in backbone.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                          nn.GroupNorm, nn.LayerNorm)):
            if m.weight is not None:
                yield m.weight
            if m.bias is not None:
                yield m.bias


class LocalSourceModel(SourceModel):
    """Wrap an arbitrary nn.Module. Library-only; Framework runs must use
    an HF-pinned loader so the result is reproducible.
    """

    def __init__(self,
                 module: nn.Module,
                 task_type: TaskType = "classification",
                 preprocess: Optional[Callable[[Any], torch.Tensor]] = None,
                 tta_params_fn: Optional[Callable[[nn.Module],
                                                   Iterator[nn.Parameter]]] = None,
                 spec: Optional[SourceModelSpec] = None):
        spec = spec or SourceModelSpec(
            name="local",
            hf_repo="local",
            revision="unpinned",
            framework="local",
            task_type=task_type,
            num_classes=getattr(module, "num_classes", 0) or 0,
        )
        super().__init__(spec)
        self.backbone = module
        self._user_preprocess = preprocess
        self._user_tta_params = tta_params_fn

    def forward(self, x: torch.Tensor) -> Any:
        return self.backbone(x)

    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        device = next(self.backbone.parameters()).device
        if self._user_preprocess is not None:
            out = self._user_preprocess(raw_inputs)
            return out.to(device) if isinstance(out, torch.Tensor) else out
        if isinstance(raw_inputs, torch.Tensor):
            return raw_inputs.to(device)
        raise TypeError(
            "LocalSourceModel.preprocess: `raw_inputs` is not a Tensor and no "
            "`preprocess` callable was given. Pass preprocess= when wrapping, "
            "or yield tensors from your dataloader."
        )

    def tta_params(self, selector: str) -> Iterator[nn.Parameter]:
        if self._user_tta_params is not None:
            return self._user_tta_params(self.backbone)
        if selector == "none":
            return iter([])
        if selector == "all":
            return self.backbone.parameters()
        if selector in ("bn_affine", "bn_all"):
            return _default_bn_affine(self.backbone)
        if selector == "backbone":
            # Conv/feature backbone only, detection head frozen. If the wrapped
            # module exposes a `.backbone` submodule use it; otherwise fall back
            # to every parameter.
            bb = getattr(self.backbone, "backbone", None)
            return bb.parameters() if bb is not None else self.backbone.parameters()
        raise ValueError(f"Local wrapper does not know selector '{selector}'")
