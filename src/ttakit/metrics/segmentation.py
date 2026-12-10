"""Semantic-segmentation metric: mean IoU via a streaming confusion matrix.

mIoU is **not** per-batch averageable — the union of a class can span many
batches — so we accumulate a single ``num_classes × num_classes`` confusion
matrix online and derive IoU / accuracy once at ``compute()``. This is the
standard Cityscapes / ADE20K evaluation.

Two segmentation-specific concerns the classification metric never had:

  - **ignore_index** (255 by convention): label pixels marked ignore are
    dropped from the confusion matrix entirely.
  - **resolution mismatch**: the adapter never sees labels (label-hiding), so
    the model emits a prediction at *its* resolution while the ground truth is
    kept at native resolution. ``update`` resizes the prediction to the label
    grid with nearest-neighbour before accumulating — the most faithful mIoU
    and the place where model-resolution and eval-resolution are decoupled.

----

语义分割指标：用流式混淆矩阵算 mean IoU。mIoU 不能按 batch 平均（一个类别的
并集可能横跨多个 batch），因此在线累加一个 ``num_classes × num_classes`` 混淆
矩阵，在 ``compute()`` 时再导出 IoU / 准确率。这是 Cityscapes / ADE20K 的标准
评估方式。

分割相比分类多两个关注点：(1) ``ignore_index``（约定 255）：被标记为 ignore
的像素完全不计入混淆矩阵;(2) 分辨率不一致：adapter 看不到标签（label-hiding），
所以模型按"自己的"分辨率出预测，而 GT 保持原生分辨率。``update`` 在累加前用
最近邻把预测缩放到标签网格 —— 既得到最忠实的 mIoU，也是"模型分辨率"与"评估
分辨率"解耦的地方。
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from ..registry import register_metric
from ..specs import SegmentationLabel, SegmentationPrediction
from .base import BaseMetric, set_default_metric_for_task


@register_metric("miou")
class MIoUMetric(BaseMetric):
    # Pixels with this label id are excluded from scoring (Cityscapes/ADE20K).
    # 带此标签 id 的像素不计分（Cityscapes/ADE20K 约定）。
    ignore_index: int = 255

    def __init__(self, num_classes: int,
                 class_names: Optional[tuple[str, ...]] = None,
                 ignore_index: int = 255):
        self.ignore_index = ignore_index
        super().__init__(num_classes=num_classes, class_names=class_names)

    def reset(self) -> None:
        # Confusion matrix rows = ground truth, cols = prediction.
        # 混淆矩阵：行 = 真值，列 = 预测。
        self._confusion = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64
        )
        self._images: int = 0

    def update(self, preds: SegmentationPrediction,
               labels: SegmentationLabel) -> None:
        pred = preds.class_map.detach()
        gt = labels.class_map.detach()
        if pred.ndim == 2:  # (H, W) → (1, H, W)
            pred = pred.unsqueeze(0)
        if gt.ndim == 2:
            gt = gt.unsqueeze(0)

        # Align prediction to the label grid (nearest — labels are discrete).
        # 将预测对齐到标签网格（最近邻 —— 标签是离散的）。
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(
                pred.unsqueeze(1).float(), size=gt.shape[-2:], mode="nearest"
            ).squeeze(1).long()

        pred = pred.reshape(-1).cpu()
        gt = gt.reshape(-1).cpu()

        # Keep only valid ground-truth pixels (drop ignore_index + out-of-range).
        # 仅保留有效真值像素（剔除 ignore_index 与越界）。
        valid = (gt != self.ignore_index) & (gt >= 0) & (gt < self.num_classes)
        gt = gt[valid]
        pred = pred[valid].clamp_(0, self.num_classes - 1)

        if gt.numel():
            idx = gt * self.num_classes + pred
            binned = torch.bincount(
                idx, minlength=self.num_classes * self.num_classes
            )
            self._confusion += binned.reshape(
                self.num_classes, self.num_classes
            ).to(self._confusion)
        self._images += int(preds.class_map.shape[0]
                            if preds.class_map.ndim >= 3 else 1)

    def compute(self) -> dict:
        conf = self._confusion.double()
        tp = conf.diag()
        gt_per_class = conf.sum(dim=1)
        pred_per_class = conf.sum(dim=0)
        union = gt_per_class + pred_per_class - tp

        seen = gt_per_class > 0           # classes actually present in GT
        iou = torch.where(union > 0, tp / union.clamp_min(1), torch.zeros_like(tp))
        # Per-class recall (a.k.a. mean accuracy term).
        acc_per_class = torch.where(
            gt_per_class > 0, tp / gt_per_class.clamp_min(1), torch.zeros_like(tp)
        )

        total = conf.sum()
        miou = float(iou[seen].mean().item()) * 100.0 if seen.any() else 0.0
        mean_acc = (float(acc_per_class[seen].mean().item()) * 100.0
                    if seen.any() else 0.0)
        pixel_acc = float((tp.sum() / total.clamp_min(1)).item()) * 100.0

        return {
            "samples": self._images,
            "miou": miou,
            "pixel_acc": pixel_acc,
            "mean_acc": mean_acc,
        }


set_default_metric_for_task("segmentation", MIoUMetric)
