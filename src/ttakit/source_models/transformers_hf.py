"""Load a source model from Hugging Face Hub via ``transformers``.

This loader covers the structured-output tasks that ``timm`` cannot:
segmentation (SegFormer / Mask2Former-style heads) now, detection later.
It pins ``(hf_repo, revision)`` exactly like every other loader so two
methods compared on the leaderboard share an identical starting point.

Segmentation forward contract: return ``(B, num_classes, H, W)`` logits at
the *input* resolution. HF semantic-seg heads (e.g. SegFormer) emit logits
at H/4 × W/4, so we bilinearly upsample to the input grid here — the
segmentation adapters and the mIoU metric both assume input-resolution
logits, and the metric further resizes to native label resolution.

----

通过 ``transformers`` 从 HF Hub 加载源模型，覆盖 ``timm`` 处理不了的结构化
输出任务：现支持分割（SegFormer / Mask2Former 类头），检测后续补。与其它
loader 一样精确钉死 ``(hf_repo, revision)``，保证 leaderboard 上方法间起点一致。

分割 forward 约定：返回输入分辨率下的 ``(B, num_classes, H, W)`` logits。HF
语义分割头（如 SegFormer）输出 H/4 × W/4 的 logits，这里双线性上采样回输入
网格 —— 分割 adapter 与 mIoU 指标都假定 logits 在输入分辨率，指标再缩放到
原生标签分辨率。
"""
from __future__ import annotations

from typing import Any, Iterator

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch import nn

from ..registry import register_source_model_loader
from ..specs import SourceModelSpec
from .base import SourceModel


class TransformersSegSourceModel(SourceModel):
    """SegFormer-style semantic segmenter wrapped as a :class:`SourceModel`."""

    def __init__(self, spec: SourceModelSpec, backbone: nn.Module):
        super().__init__(spec)
        self.backbone = backbone
        self.backbone.eval()
        self.transform = T.Compose([
            T.Resize((spec.input_size, spec.input_size),
                     interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=list(spec.normalization_mean),
                        std=list(spec.normalization_std)),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        logits = out.logits if hasattr(out, "logits") else out
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(
                logits, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return logits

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
            # SegFormer normalizes with LayerNorm; ResNet-backed heads use BN.
            # Either way we sweep the affine of every norm layer.
            # SegFormer 用 LayerNorm，ResNet 头用 BN —— 都扫归一化层的 affine。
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


class TransformersDetSourceModel(SourceModel):
    """DETR-style object detector wrapped as a :class:`SourceModel`.

    ``forward(x)`` returns the raw ``(logits, pred_boxes)`` pair — ``logits``
    ``(B, Q, num_labels+1)`` (last class = "no object"), ``pred_boxes``
    ``(B, Q, 4)`` normalized cxcywh — per the detection forward contract.
    Adapters compute their loss from ``logits`` and build a
    :class:`DetectionPrediction` via ``adapters._common.det_postprocess``.

    Preprocessing uses the model's own HF image processor (aspect-preserving
    resize), so the normalized [0,1] box space is shared with the benchmark's
    labels and mAP is valid without ever exposing original image sizes.

    DETR freezes its ResNet BatchNorm, so the ``bn_affine`` selector adapts the
    transformer's trainable LayerNorms (what tent-det updates).
    """

    def __init__(self, spec: SourceModelSpec, backbone: nn.Module, processor):
        super().__init__(spec)
        self.backbone = backbone
        self.backbone.eval()
        self.processor = processor

    def forward(self, x: torch.Tensor):
        out = self.backbone(pixel_values=x)
        return out.logits, out.pred_boxes

    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        device = next(self.backbone.parameters()).device
        if isinstance(raw_inputs, torch.Tensor):
            return raw_inputs.to(device)
        if isinstance(raw_inputs, Image.Image):
            raw_inputs = [raw_inputs]
        imgs = [im.convert("RGB") for im in raw_inputs]
        pv = self.processor(images=imgs, return_tensors="pt").pixel_values
        return pv.to(device)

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
                    if m.weight is not None and m.weight.requires_grad:
                        params.append(m.weight)
                    if m.bias is not None and m.bias.requires_grad:
                        params.append(m.bias)
            return iter(params)
        if selector == "backbone":
            # Only the ResNet conv backbone (DETR's feature extractor). The
            # transformer encoder/decoder + class/box heads — DETR's analogue of
            # Faster R-CNN's RPN+RCNN — stay frozen. Used by STFAR, whose paper
            # updates backbone weights only.
            return iter([p for n, p in self.backbone.named_parameters()
                         if "backbone.conv_encoder" in n])
        raise ValueError(f"Unknown tta_param_selector '{selector}'")


@register_source_model_loader("transformers")
def load_transformers_hf(spec: SourceModelSpec) -> SourceModel:
    if spec.task_type == "segmentation":
        from transformers import AutoModelForSemanticSegmentation

        backbone = AutoModelForSemanticSegmentation.from_pretrained(
            spec.hf_repo, revision=spec.revision
        )
        return TransformersSegSourceModel(spec, backbone)

    if spec.task_type == "detection":
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        # use_pretrained_backbone=False: the backbone weights are already in the
        # checkpoint, so don't make transformers fetch the timm ImageNet backbone
        # (timm/resnet50.a1_in1k) separately — that download breaks offline loads.
        # The hosted config sets this too; passing it here guards stale caches.
        backbone = AutoModelForObjectDetection.from_pretrained(
            spec.hf_repo, revision=spec.revision, use_pretrained_backbone=False
        )
        processor = AutoImageProcessor.from_pretrained(
            spec.hf_repo, revision=spec.revision
        )
        return TransformersDetSourceModel(spec, backbone, processor)

    raise ValueError(
        f"transformers loader does not handle task_type='{spec.task_type}'. "
        f"Use timm/torchvision_hf for classification."
    )
