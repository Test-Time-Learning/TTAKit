"""Object-detection benchmark backed by an HF datasets repo (COCO schema).

Each row carries an image and an ``objects`` struct with COCO-style boxes:
``{image: Image, objects: {bbox: [[x,y,w,h], ...], category: [int, ...]}}``
(the objects column name is ``label_column``; box format is COCO **xywh** in
absolute pixels). We convert to the harness contract — **normalized [0,1] xyxy**
— so predictions (also normalized, see the detection forward contract) and
labels share a resolution-independent space and mAP needs no original sizes.

Detection uses ``batch_size: 1`` (images are variable-resolution and the
detector's processor resizes per image).

----

基于 HF datasets 的目标检测 benchmark(COCO schema)。每行含图像与 ``objects``
结构(COCO xywh 绝对像素框)。这里转成 harness 约定的 **归一化 [0,1] xyxy**,
使预测(同为归一化)与标签处于分辨率无关空间,mAP 无需原图尺寸。检测用
``batch_size: 1``(图像尺寸不一,检测器按图缩放)。
"""
from __future__ import annotations

from typing import Iterator

import torch

from ..registry import register_benchmark
from ..specs import BenchmarkSpec, DetectionLabel, StreamSpec
from .base import Batch, ShiftBenchmark
from .sampling import build_indices

_CATEGORY_KEYS = ("category", "category_id", "label", "labels", "categories")


@register_benchmark("hf_detection")
class HFDetectionBenchmark(ShiftBenchmark):
    """Streams (image, objects) rows from an HF datasets repo.

    YAML expectations::

        name: hf_detection
        hf_repo: WNJXYK/TTA-COCO-C
        revision: v1.0
        task_type: detection
        num_classes: 80
        image_column: image
        label_column: objects     # struct with bbox (xywh px) + category
        streams: [...]
    """

    def __init__(self, spec: BenchmarkSpec):
        super().__init__(spec)
        if spec.task_type != "detection":
            raise ValueError(
                f"hf_detection expects task_type='detection', got "
                f"'{spec.task_type}'"
            )
        if spec.sampling.type != "uniform":
            raise ValueError(
                "hf_detection supports only uniform sampling (dirichlet/"
                "tweak_one need per-sample class labels)."
            )

    def iter_stream(self, stream: StreamSpec, batch_size: int) -> Iterator[Batch]:
        from datasets import load_dataset

        ds = load_dataset(self.spec.hf_repo, name=stream.config_name,
                          split=stream.split, revision=self.spec.revision)
        obj_col = self.spec.label_column
        image_col = self.spec.image_column
        indices = build_indices([0] * ds.num_rows, stream, self.spec.sampling,
                                run_seed=self.run_seed)

        step = 0
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            rows = ds.select(chunk)
            images = list(rows[image_col])
            box_list, cls_list = [], []
            for img, objs in zip(images, rows[obj_col]):
                b, c = self._to_norm_xyxy(img, objs)
                box_list.append(b)
                cls_list.append(c)
            yield Batch(
                inputs=images,
                labels=DetectionLabel(boxes=box_list, class_ids=cls_list),
                stream=stream,
                step=step,
            )
            step += 1

    @staticmethod
    def _to_norm_xyxy(img, objs) -> tuple[torch.Tensor, torch.Tensor]:
        w, h = img.size
        bboxes = objs.get("bbox", []) if isinstance(objs, dict) else []
        cats = None
        if isinstance(objs, dict):
            for k in _CATEGORY_KEYS:
                if k in objs:
                    cats = objs[k]
                    break
        cats = cats or []
        boxes, labels = [], []
        for (x, y, bw, bh), cid in zip(bboxes, cats):
            boxes.append([x / w, y / h, (x + bw) / w, (y + bh) / h])
            labels.append(int(cid))
        if boxes:
            return (torch.tensor(boxes, dtype=torch.float32),
                    torch.tensor(labels, dtype=torch.long))
        return (torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long))
