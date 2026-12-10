"""Object-detection metric: COCO mean Average Precision.

mAP is a global ranking metric — it cannot be averaged per batch — so we
accumulate every image's (predictions, ground-truth) into a
``torchmetrics.detection.MeanAveragePrecision`` and compute once at the end.

Boxes are in **normalized [0,1] xyxy** coordinates (see the detection
``forward`` contract / ``hf_detection``): the adapter never receives original
image sizes, so both predictions and labels live in the resolution-independent
[0,1] space. IoU — and therefore mAP — is invariant to that shared rescaling.

----

目标检测指标:COCO mean Average Precision。mAP 是全局排序指标,不能按 batch
平均,所以把每张图的 (预测, 真值) 累加进
``torchmetrics.detection.MeanAveragePrecision``,最后统一 compute。

框坐标统一为 **归一化 [0,1] 的 xyxy**(见检测 ``forward`` 契约 /
``hf_detection``):adapter 拿不到原图尺寸,预测与标签都在分辨率无关的 [0,1]
空间;IoU(以及 mAP)对这种共同缩放不变。
"""
from __future__ import annotations

from typing import Optional

from ..registry import register_metric
from ..specs import DetectionLabel, DetectionPrediction
from .base import BaseMetric, set_default_metric_for_task


@register_metric("coco_map")
class CocoMapMetric(BaseMetric):
    def __init__(self, num_classes: int,
                 class_names: Optional[tuple[str, ...]] = None):
        super().__init__(num_classes=num_classes, class_names=class_names)

    def reset(self) -> None:
        from torchmetrics.detection import MeanAveragePrecision
        # Fresh accumulator. box_format xyxy matches our normalized boxes.
        self._map = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
        self._images: int = 0

    def update(self, preds: DetectionPrediction,
               labels: DetectionLabel) -> None:
        n = len(preds.boxes)
        tm_preds, tm_targets = [], []
        for i in range(n):
            tm_preds.append({
                "boxes": preds.boxes[i].detach().cpu().float(),
                "scores": preds.scores[i].detach().cpu().float(),
                "labels": preds.class_ids[i].detach().cpu().long(),
            })
            tm_targets.append({
                "boxes": labels.boxes[i].detach().cpu().float(),
                "labels": labels.class_ids[i].detach().cpu().long(),
            })
        if tm_preds:
            self._map.update(tm_preds, tm_targets)
        self._images += n

    def compute(self) -> dict:
        if self._images == 0:
            return {"samples": 0, "map": 0.0, "map_50": 0.0, "map_75": 0.0}
        res = self._map.compute()

        def pct(key: str) -> float:
            v = res.get(key)
            if v is None:
                return 0.0
            v = float(v.item()) if hasattr(v, "item") else float(v)
            # torchmetrics returns -1 when a metric is undefined (e.g. no GT
            # at that area scale); surface 0.0 rather than a negative.
            return max(v, 0.0) * 100.0

        return {
            "samples": self._images,
            "map": pct("map"),          # mAP @ IoU[.50:.95]
            "map_50": pct("map_50"),
            "map_75": pct("map_75"),
            "map_small": pct("map_small"),
            "map_medium": pct("map_medium"),
            "map_large": pct("map_large"),
        }


set_default_metric_for_task("detection", CocoMapMetric)
