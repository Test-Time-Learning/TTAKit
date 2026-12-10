"""Faster R-CNN (ResNet-50-FPN, COCO) source model — the two-stage detector
family, alongside the DETR family in ``transformers_hf.py``.

Why a second detector: detection TTA is architecture-bound. Two-stage methods
(STFAR, MemCLR, FullyTTA, Sensitivity-Guided Pruning) are designed around RPN
proposals + RoI features + a real BatchNorm backbone — none of which DETR
exposes (DETR has FrozenBN + set prediction). torchvision's
``fasterrcnn_resnet50_fpn`` built with ``weights=None`` uses a real
``nn.BatchNorm2d`` backbone (53 layers), giving TENT/SAR/etc. a genuine BN
adaptation surface, and exposes RPN/RoI internals for the native methods.

TTA-friendly forward: torchvision's ``GeneralizedRCNN.forward`` only returns
post-NMS detections, discarding the pre-NMS head outputs that TTA needs. We
reimplement the forward path via the submodules
(``transform → backbone → rpn → roi_heads.box_roi_pool → box_head →
box_predictor``) so the adapter sees ``(class_logits [P, 91], box_regression
[P, 91*4])`` *with gradient*, plus a cache of RoI features / proposals for the
native methods. ``forward_with``/``postprocess`` take an explicit detector so a
mean-teacher (EMA copy) can run the identical path.

Coordinate / id conventions (differ from DETR — the two error-prone spots):
- background is class **index 0** (DETR's no-object is the LAST class);
- ``roi_heads.postprocess_detections`` returns labels already as COCO ids
  1..90 (background offset preserved) — matching the benchmark's DETR id space,
  so no remap is needed;
- boxes come out in the transform's *resized* pixel space; we divide by the
  resized ``image_size`` to land in the normalized [0,1] xyxy space the metric
  and benchmark labels share (no original-size leak).

----

Faster R-CNN(ResNet-50-FPN, COCO)源模型 —— 两阶段检测家族,与 DETR 家族并列。
torchvision 默认 forward 只给 NMS 后结果,这里按子模块手动重跑前向以暴露
RoI 头的 ``(class_logits, box_regression)``(带梯度)+ RoI 特征/proposal 缓存。
背景类是 index 0(DETR 是最后一类);``postprocess_detections`` 输出的 label
已是 COCO id 1..90,与基准的 DETR id 空间一致,无需重映射;框为 resize 后像素
空间,除以 resize 尺寸归一化到 [0,1] xyxy。
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterator

import torch
import torchvision.transforms as T
from PIL import Image
from torch import nn

from ..registry import register_source_model_loader
from ..specs import DetectionPrediction, SourceModelSpec
from .base import SourceModel

_NORM_LAYERS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                nn.GroupNorm, nn.LayerNorm)


# -- R-CNN head conventions (shared by the *_rcnn adapters) ----------------
# Faster R-CNN's class index 0 is background (DETR's no-object is the LAST
# class), and box_regression is class-specific ([P, K*4]). These helpers keep
# that convention in one place.

def frcnn_foreground(class_logits: torch.Tensor):
    """``class_logits [P, K]`` → ``(scores [P], coco_labels [P])`` after dropping
    background (index 0). Labels are COCO ids 1..K-1 (matches the benchmark)."""
    probs = class_logits.softmax(dim=-1)[:, 1:]
    scores, idx = probs.max(dim=-1)
    return scores, idx + 1


def frcnn_box_deltas_for(box_regression: torch.Tensor,
                         labels: torch.Tensor) -> torch.Tensor:
    """Class-specific ``box_regression [P, K*4]`` → ``[P, 4]`` deltas for the
    given per-proposal class ``labels`` (COCO id, indexes the K columns)."""
    p = box_regression.shape[0]
    br = box_regression.view(p, -1, 4)
    return br[torch.arange(p, device=br.device), labels.clamp(min=0, max=br.shape[1] - 1)]


_BN = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def snapshot_bn_running_stats(backbone: nn.Module) -> dict:
    """Capture BN ``running_mean``/``running_var`` keyed by module id."""
    return {id(m): (m.running_mean.detach().clone(), m.running_var.detach().clone())
            for m in backbone.modules()
            if isinstance(m, _BN) and m.running_mean is not None}


def restore_bn_running_stats(backbone: nn.Module, snap: dict) -> None:
    """Put the source running stats back and switch BN to eval-stat mode.

    The entropy adapters' shared bases call ``configure_for_norm_tta``, which
    *disables* running stats (the TENT batch-statistics trick). That collapses a
    detector under the batch-size-1 online protocol (BN over one image's spatial
    map is unreliable). Re-instating the stored source stats and keeping BN in
    eval-stat mode is the standard stable choice for batch-1 norm-TTA; only the
    affine then adapts."""
    for m in backbone.modules():
        if id(m) in snap:
            rm, rv = snap[id(m)]
            m.running_mean, m.running_var = rm.clone(), rv.clone()
            m.track_running_stats = False
    backbone.eval()


class TorchvisionDetSourceModel(SourceModel):
    """torchvision Faster R-CNN wrapped to the detection contract.

    ``forward(x)`` returns ``(class_logits [P, 91], box_regression [P, 364])``
    for the *batch* of proposals (online protocol is batch_size=1, so one image
    → its P RPN proposals). The pre-NMS head outputs + RoI internals of the
    last forward are stashed in ``self._cache`` for native adapters. The final
    NMS'd, [0,1]-normalized detections come from ``predict()``.
    """

    def __init__(self, spec: SourceModelSpec, detector: nn.Module):
        super().__init__(spec)
        self.detector = detector
        self.detector.eval()
        # The FPN-wrapped ResNet feature extractor — where the real BatchNorm
        # lives. Exposed as ``backbone`` so _common BN helpers / mixins find it.
        self.backbone = detector.backbone
        self._cache: dict[str, Any] = {}

    # -- forward path (RoI-exposing) -------------------------------------
    def _forward_module(self, detector: nn.Module, x: torch.Tensor):
        image_list = [img for img in x]
        images, _ = detector.transform(image_list, None)
        features = detector.backbone(images.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])
        proposals, _ = detector.rpn(images, features, None)
        box_feats = detector.roi_heads.box_roi_pool(
            features, proposals, images.image_sizes)
        box_head_out = detector.roi_heads.box_head(box_feats)
        class_logits, box_regression = detector.roi_heads.box_predictor(box_head_out)
        cache = {
            "features": features, "proposals": proposals,
            "box_feats": box_feats, "box_head_out": box_head_out,
            "image_sizes": images.image_sizes,
            "image_tensors": images.tensors,
            "class_logits": class_logits, "box_regression": box_regression,
        }
        return class_logits, box_regression, cache

    def head_on(self, detector: nn.Module, image_tensors: torch.Tensor,
                proposals: list, image_sizes: list):
        """Run ``detector``'s backbone + RoI head on **given** proposals.

        The shared-proposals trick for teacher/student methods: a mean-teacher
        (EMA copy) has a different backbone, so its own RPN yields different
        proposals and there is no slot correspondence (unlike DETR queries).
        Pooling the teacher's features on the *student's* proposals makes per-
        proposal class/box outputs correspond, so distillation/contrastive
        losses align without a matcher. Returns
        ``(class_logits, box_regression, box_feats, box_head_out, features)``.
        """
        features = detector.backbone(image_tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])
        box_feats = detector.roi_heads.box_roi_pool(
            features, proposals, image_sizes)
        box_head_out = detector.roi_heads.box_head(box_feats)
        class_logits, box_regression = detector.roi_heads.box_predictor(box_head_out)
        return class_logits, box_regression, box_feats, box_head_out, features

    def forward(self, x: torch.Tensor):
        class_logits, box_regression, cache = self._forward_module(self.detector, x)
        self._cache = cache
        return class_logits, box_regression

    def forward_with(self, detector: nn.Module, x: torch.Tensor):
        """Run an explicit detector (e.g. an EMA teacher) through the same path.
        Returns ``(class_logits, box_regression, cache)``."""
        return self._forward_module(detector, x)

    # -- prediction (NMS, [0,1] xyxy) -----------------------------------
    @torch.no_grad()
    def postprocess(self, detector: nn.Module, class_logits: torch.Tensor,
                    box_regression: torch.Tensor, proposals: list,
                    image_sizes: list) -> DetectionPrediction:
        boxes_l, scores_l, labels_l = detector.roi_heads.postprocess_detections(
            class_logits, box_regression, proposals, image_sizes)
        out_boxes, out_labels, out_scores = [], [], []
        for boxes, scores, labels, (h, w) in zip(
                boxes_l, scores_l, labels_l, image_sizes):
            scale = boxes.new_tensor([w, h, w, h])
            out_boxes.append((boxes / scale).clamp(0.0, 1.0).detach())
            out_labels.append(labels.detach())
            out_scores.append(scores.detach())
        return DetectionPrediction(boxes=out_boxes, class_ids=out_labels,
                                   scores=out_scores)

    def predict(self) -> DetectionPrediction:
        c = self._cache
        return self.postprocess(self.detector, c["class_logits"],
                                c["box_regression"], c["proposals"],
                                c["image_sizes"])

    # -- harness interface ----------------------------------------------
    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        device = next(self.detector.parameters()).device
        if isinstance(raw_inputs, torch.Tensor):
            return raw_inputs.to(device)
        if isinstance(raw_inputs, Image.Image):
            raw_inputs = [raw_inputs]
        # torchvision's GeneralizedRCNNTransform does resize + ImageNet-normalize
        # internally, so hand it un-normalized [0,1] CHW tensors (avoid
        # double-normalization). batch_size=1 → the stack is trivially valid.
        ts = [T.functional.to_tensor(im.convert("RGB")) for im in raw_inputs]
        return torch.stack(ts).to(device)

    def tta_params(self, selector: str) -> Iterator[nn.Parameter]:
        if selector == "none":
            return iter([])
        if selector == "all":
            return self.detector.parameters()
        if selector == "backbone":
            # Feature extractor only (FPN + ResNet); RPN + RoI head frozen —
            # the STFAR-faithful surface for two-stage detectors.
            return self.backbone.parameters()
        if selector in ("bn_affine", "bn_all"):
            params = []
            for m in self.backbone.modules():
                if isinstance(m, _NORM_LAYERS):
                    if m.weight is not None:
                        params.append(m.weight)
                    if m.bias is not None:
                        params.append(m.bias)
            return iter(params)
        raise ValueError(f"Unknown tta_param_selector '{selector}'")


@register_source_model_loader("torchvision_det")
def load_torchvision_det(spec: SourceModelSpec) -> SourceModel:
    """Build ``fasterrcnn_resnet50_fpn`` with a real-BatchNorm backbone and load
    re-hosted COCO weights from HF (``model.safetensors`` at the repo root).

    ``weights_backbone=None`` keeps the 53 trainable ``nn.BatchNorm2d`` layers
    (vs the FrozenBN of the pretrained-backbone path) — the whole point of the
    R-CNN family. The COCO weights load tolerantly (``strict=False``) to absorb
    ``num_batches_tracked`` and any FrozenBN/BN buffer-name differences.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    num_classes = spec.num_classes or 91
    detector = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=num_classes)

    weights_path = hf_hub_download(
        repo_id=spec.hf_repo, filename="model.safetensors", revision=spec.revision)
    state_dict = load_safetensors(weights_path)
    detector.load_state_dict(state_dict, strict=False)
    return TorchvisionDetSourceModel(spec, detector)
