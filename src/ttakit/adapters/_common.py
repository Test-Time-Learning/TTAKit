"""Shared helpers for classification TTA adapters."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..source_models.base import SourceModel
from ..specs import DetectionPrediction


NORM_LAYERS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
)
BN_LAYERS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def backbone_of(model: SourceModel) -> nn.Module:
    return model.backbone if hasattr(model, "backbone") else model


def clone_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().clone()
        for k, v in module.state_dict().items()
    }


def find_last_linear(module: nn.Module) -> tuple[str, nn.Linear] | tuple[None, None]:
    """Return the last ``nn.Linear`` in module traversal order."""
    found_name: Optional[str] = None
    found_module: Optional[nn.Linear] = None
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear):
            found_name = name
            found_module = child
    if found_module is None:
        return None, None
    return found_name, found_module


class FeatureLogitExtractor:
    """Capture the feature tensor entering the final linear classifier.

    This gives prototype-style methods a model-agnostic path for common
    ResNet/WideResNet/MLP classifiers without changing the SourceModel API.
    If no final linear layer exists, callers can fall back to logits.
    """

    def __init__(self, model: SourceModel, backbone: nn.Module):
        self.model = model
        self.name, self.classifier = find_last_linear(backbone)
        self.features: Optional[torch.Tensor] = None
        self._handle = None
        if self.classifier is not None:
            self._handle = self.classifier.register_forward_pre_hook(self._hook)

    def _hook(self, module: nn.Module, args) -> None:
        if not args:
            self.features = None
            return
        feats = args[0]
        if isinstance(feats, torch.Tensor):
            self.features = feats.flatten(1) if feats.ndim > 2 else feats
        else:
            self.features = None

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.features = None
        logits = self.model(x)
        feats = self.features
        if feats is None:
            feats = logits.flatten(1) if logits.ndim > 2 else logits
        return logits, feats

    @property
    def has_classifier(self) -> bool:
        return self.classifier is not None

    @property
    def classifier_weight(self) -> torch.Tensor | None:
        return None if self.classifier is None else self.classifier.weight


def configure_for_norm_tta(backbone: nn.Module, *, train_all: bool) -> None:
    """Put a backbone in train mode and expose the intended TTA params."""
    backbone.train()
    backbone.requires_grad_(train_all)
    for module in backbone.modules():
        if isinstance(module, BN_LAYERS):
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
        if isinstance(module, NORM_LAYERS):
            if module.weight is not None:
                module.weight.requires_grad_(True)
            if module.bias is not None:
                module.bias.requires_grad_(True)


def named_tta_params(backbone: nn.Module, selector: str,
                     skip_keywords: Iterable[str] = ()) -> list[tuple[str, nn.Parameter]]:
    """Return named parameters for selectors used by this harness."""
    skip = tuple(skip_keywords)
    seen: set[int] = set()
    out: list[tuple[str, nn.Parameter]] = []

    def keep(name: str, param: nn.Parameter) -> None:
        if any(s and s in name for s in skip):
            return
        ident = id(param)
        if ident in seen:
            return
        seen.add(ident)
        out.append((name, param))

    if selector == "all":
        for name, param in backbone.named_parameters():
            keep(name, param)
        return out

    if selector in ("bn_affine", "bn_all"):
        for module_name, module in backbone.named_modules():
            if any(s and s in module_name for s in skip):
                continue
            if isinstance(module, NORM_LAYERS):
                for param_name, param in module.named_parameters(recurse=False):
                    if param_name in ("weight", "bias"):
                        full_name = (
                            f"{module_name}.{param_name}"
                            if module_name else param_name
                        )
                        keep(full_name, param)
        return out

    if selector == "none":
        return []
    raise ValueError(f"Unknown tta_param_selector '{selector}'")


def softmax_entropy_per_sample(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    log_probs = torch.log_softmax(logits, dim=dim)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=dim)


def entropy_mean(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return softmax_entropy_per_sample(logits, dim=dim).mean()


def soft_cross_entropy(logits: torch.Tensor,
                       target_probs: torch.Tensor,
                       dim: int = -1) -> torch.Tensor:
    log_probs = torch.log_softmax(logits, dim=dim)
    return -(target_probs * log_probs).sum(dim=dim).mean()


def soft_cross_entropy_per_sample(logits: torch.Tensor,
                                  target_probs: torch.Tensor,
                                  dim: int = -1) -> torch.Tensor:
    log_probs = torch.log_softmax(logits, dim=dim)
    return -(target_probs * log_probs).sum(dim=dim)


def symmetric_cross_entropy(logits_a: torch.Tensor,
                            logits_b: torch.Tensor,
                            dim: int = -1) -> torch.Tensor:
    probs_a = torch.softmax(logits_a, dim=dim)
    probs_b = torch.softmax(logits_b, dim=dim)
    return 0.5 * (
        soft_cross_entropy(logits_a, probs_b.detach(), dim=dim)
        + soft_cross_entropy(logits_b.detach(), probs_a, dim=dim)
    )


def tensor_augment(
    x: torch.Tensor,
    *,
    hflip_prob: float = 0.5,
    noise_std: float = 0.0,
    translate: int = 0,
) -> torch.Tensor:
    """Small differentiable tensor augmentation for already-normalized inputs."""
    out = x
    if out.ndim == 4 and hflip_prob > 0:
        mask = torch.rand(out.shape[0], device=out.device) < hflip_prob
        if bool(mask.any()):
            out = out.clone()
            out[mask] = torch.flip(out[mask], dims=(-1,))
    if out.ndim == 4 and translate > 0:
        shift_y = int(torch.randint(-translate, translate + 1, ()).item())
        shift_x = int(torch.randint(-translate, translate + 1, ()).item())
        if shift_y or shift_x:
            out = torch.roll(out, shifts=(shift_y, shift_x), dims=(-2, -1))
    if noise_std > 0:
        out = out + torch.randn_like(out) * noise_std
    return out


def destructive_augment(
    x: torch.Tensor,
    *,
    aug_type: str = "occ",
    occlusion_ratio: float = 0.25,
    patch_len: int = 4,
) -> torch.Tensor:
    """Prediction-destroying transform used by DeYO-style PLPD filtering."""
    out = x.detach().clone()
    if out.ndim == 4 and aug_type == "occ":
        h, w = out.shape[-2:]
        size = max(1, int(min(h, w) * occlusion_ratio))
        row = max(0, (h - size) // 2)
        col = max(0, (w - size) // 2)
        fill = out.flatten(2).mean(dim=-1).view(out.shape[0], out.shape[1], 1, 1)
        out[:, :, row:row + size, col:col + size] = fill
        return out
    if out.ndim == 4 and aug_type == "pixel":
        flat = out.flatten(2)
        perm = torch.randperm(flat.shape[-1], device=out.device)
        return flat[:, :, perm].view_as(out)
    if out.ndim == 4 and aug_type == "patch":
        h, w = out.shape[-2:]
        patch = max(1, min(patch_len, h, w))
        h_crop = (h // patch) * patch
        w_crop = (w // patch) * patch
        cropped = out[:, :, :h_crop, :w_crop]
        b, c, _, _ = cropped.shape
        patches = cropped.view(b, c, h_crop // patch, patch, w_crop // patch, patch)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c, patch, patch)
        perm = torch.argsort(torch.rand(b, patches.shape[1], device=out.device), dim=-1)
        patches = patches[torch.arange(b, device=out.device).unsqueeze(1), perm]
        shuffled = patches.view(b, h_crop // patch, w_crop // patch, c, patch, patch)
        shuffled = shuffled.permute(0, 3, 1, 4, 2, 5).reshape(b, c, h_crop, w_crop)
        out[:, :, :h_crop, :w_crop] = shuffled
        return out
    if out.ndim >= 2:
        flat = out.flatten(1)
        perm = torch.randperm(flat.shape[-1], device=out.device)
        return flat[:, perm].view_as(out)
    return out


def l2_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(x, p=2, dim=dim)


# ---------------------------------------------------------------- segmentation
#
# Segmentation adapters share two needs the classification path never had:
#   1. a model's raw forward may return a HuggingFace ``ModelOutput`` (with a
#      ``.logits`` field at 1/4 resolution) rather than a plain logits tensor;
#   2. per-pixel reliability filtering (EATA / SAR) is cleanest when the
#      ``(B, C, H, W)`` map is flattened to a ``(B*H*W, C)`` "pixels as samples"
#      matrix, which lets the classification filtering code run verbatim.
#
# 分割 adapter 比分类多两个需求：(1) 模型 forward 可能返回 HF ``ModelOutput``
# （``.logits`` 在 1/4 分辨率）而非纯张量；(2) EATA / SAR 的逐像素可靠性筛选，
# 把 ``(B, C, H, W)`` 摊平成 ``(B*H*W, C)``（"像素即样本"）后即可复用分类逻辑。


def logits_of(out) -> torch.Tensor:
    """Extract a logits tensor from a model output.

    Accepts a plain tensor (local conv segmenters) or a HuggingFace
    ``ModelOutput`` exposing ``.logits`` (transformers SegFormer / etc.).

    从模型输出里取出 logits 张量：纯张量直接返回；HF ``ModelOutput`` 取
    其 ``.logits``。
    """
    return out.logits if hasattr(out, "logits") else out


def seg_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward ``module`` and return ``(B, C, H, W)`` logits at ``x``'s size.

    Used when an adapter must forward a *bare* backbone (e.g. a CoTTA EMA
    teacher that is a ``deepcopy`` of the backbone, not a :class:`SourceModel`).
    Handles HF ``ModelOutput`` extraction and bilinear upsampling so the
    teacher matches the student's resolution.

    用于 adapter 需要前向一个"裸" backbone 的场景（如 CoTTA 的 EMA teacher 是
    backbone 的 deepcopy，而非 :class:`SourceModel`）。负责取出 HF
    ``ModelOutput`` 的 logits，并双线性上采样到与 ``x`` 一致的分辨率。
    """
    logits = logits_of(module(x))
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
    return logits


def flatten_pixels(logits: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W)`` → ``(B*H*W, C)`` so per-pixel == per-sample.

    Lets classification reliability filters (entropy threshold, redundancy,
    SAM steps) operate unchanged on segmentation logits.

    把 ``(B, C, H, W)`` 摊平为 ``(B*H*W, C)``，使"逐像素"等价于"逐样本"，
    从而分类的可靠性筛选逻辑可原样作用于分割 logits。
    """
    c = logits.shape[1]
    return logits.permute(0, 2, 3, 1).reshape(-1, c)


# ---------------------------------------------------------------- detection
#
# Detection forward contract: a detection SourceModel.forward(x) returns a
# (logits, boxes) tuple -- logits is (B, Q, C) per-query class scores (DETR
# convention: last class = "no object"), boxes is (B, Q, 4) normalized cxcywh.
# Adapters compute their loss from logits and turn the pair into a
# DetectionPrediction via det_postprocess -- everything stays in
# resolution-independent [0,1] space (no original-size leak).


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def det_postprocess(logits: torch.Tensor, boxes: torch.Tensor,
                    score_thresh: float = 0.0,
                    has_no_object: bool = True) -> DetectionPrediction:
    """(B, Q, C) logits + (B, Q, 4) cxcywh -> per-image DetectionPrediction
    (xyxy in [0,1])."""
    probs = logits.softmax(dim=-1)
    if has_no_object:
        probs = probs[..., :-1]                 # drop the no-object class
    scores, labels = probs.max(dim=-1)          # (B, Q)
    xyxy = cxcywh_to_xyxy(boxes).clamp(0.0, 1.0)
    out_boxes, out_labels, out_scores = [], [], []
    for b in range(logits.shape[0]):
        keep = scores[b] > score_thresh
        out_boxes.append(xyxy[b][keep].detach())
        out_labels.append(labels[b][keep].detach())
        out_scores.append(scores[b][keep].detach())
    return DetectionPrediction(boxes=out_boxes, class_ids=out_labels,
                               scores=out_scores)


def det_entropy_mean(logits: torch.Tensor) -> torch.Tensor:
    """Mean per-query softmax entropy over the full class distribution.

    Flattens (B, Q, C) -> (B*Q, C) so each object query is one sample -- the
    detection analog of per-pixel entropy in segmentation.
    """
    flat = logits.reshape(-1, logits.shape[-1])
    return softmax_entropy_per_sample(flat, dim=-1).mean()
