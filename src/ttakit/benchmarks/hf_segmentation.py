"""Semantic-segmentation benchmark backed by an HF datasets repo.

Each row carries an image and a dense label map (HF schema
``{image: Image, mask: Image(mode=L)}``; the mask column name is set per
benchmark via ``label_column``). One ``(config_name, split)`` pair maps to
one stream — e.g. ACDC's ``fog / night / rain / snow`` domains, or a
corruption × severity pair for Cityscapes-C / ADE20K-C.

Label convention: pixel values are 0-based class ids with ``255`` reserved
for *ignore* (matched by :class:`MIoUMetric`). We do **not** remap ids here —
the hosted dataset is expected to already store train-ids.

Sampling: segmentation has no single per-image class label, so only
``uniform`` sampling is supported (the seg-TTA standard); ``dirichlet`` /
``tweak_one`` raise, since their index builders need per-sample classes.

Batching: images are always stackable (the loader resizes to a square
input), but ground-truth masks are kept at native resolution. They stack
when the dataset has a uniform image size (Cityscapes / ACDC); for
variable-size datasets (ADE20K) run with ``batch_size: 1`` — the standard
full-resolution seg-TTA setting anyway.

----

基于 HF datasets 的语义分割 benchmark。每行含一张图像和稠密标签图（HF schema
``{image: Image, mask: Image(mode=L)}``，mask 列名由 ``label_column`` 配置）。
一个 ``(config_name, split)`` 对应一条 stream —— 如 ACDC 的 fog/night/rain/snow
域，或 Cityscapes-C / ADE20K-C 的 腐化×严重度 对。

标签约定：像素值是 0 起的类别 id，``255`` 保留为 ignore（由 :class:`MIoUMetric`
处理）。这里不做 id 重映射 —— 假定托管数据集已存 train-id。

采样：分割没有"每图一个类别标签"，因此仅支持 ``uniform``（分割 TTA 的标准做
法）；``dirichlet`` / ``tweak_one`` 会报错（其索引构造器需要逐样本类别）。

批处理：图像总能堆叠（loader 缩放为方形输入），但 GT mask 保持原生分辨率。
数据集尺寸统一时（Cityscapes / ACDC）可堆叠;尺寸可变时（ADE20K）用
``batch_size: 1`` —— 这本就是全分辨率分割 TTA 的标准设定。
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import torch

from ..registry import register_benchmark
from ..specs import BenchmarkSpec, SegmentationLabel, StreamSpec
from .base import Batch, ShiftBenchmark
from .sampling import build_indices


@register_benchmark("hf_segmentation")
class HFSegmentationBenchmark(ShiftBenchmark):
    """Streams (image, mask) pairs from an HF datasets repo.

    YAML expectations::

        name: hf_segmentation
        hf_repo: WNJXYK/TTA-ACDC
        revision: v1.0
        task_type: segmentation
        num_classes: 19
        image_column: image
        label_column: mask
        streams:
          - {domain: fog,   split: test, config_name: fog}
          - {domain: night, split: test, config_name: night}
    """

    def __init__(self, spec: BenchmarkSpec):
        super().__init__(spec)
        if spec.task_type != "segmentation":
            raise ValueError(
                f"hf_segmentation expects task_type='segmentation', "
                f"got '{spec.task_type}'"
            )
        if spec.sampling.type != "uniform":
            raise ValueError(
                f"hf_segmentation supports only uniform sampling (got "
                f"'{spec.sampling.type}'): dirichlet/tweak_one need per-sample "
                f"class labels, which dense segmentation maps don't provide."
            )

    def iter_stream(self, stream: StreamSpec, batch_size: int) -> Iterator[Batch]:
        from datasets import load_dataset

        ds = load_dataset(
            self.spec.hf_repo,
            name=stream.config_name,
            split=stream.split,
            revision=self.spec.revision,
        )

        image_col = self.spec.image_column
        label_col = self.spec.label_column

        # Uniform sampling only needs the row count; pass a length-N dummy.
        # 均匀采样只需行数；传一个长度为 N 的占位序列即可。
        indices = build_indices(
            [0] * ds.num_rows, stream, self.spec.sampling, run_seed=self.run_seed
        )

        step = 0
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            rows = ds.select(chunk)
            images = list(rows[image_col])
            masks = [self._mask_to_tensor(m) for m in rows[label_col]]
            yield Batch(
                inputs=images,
                labels=SegmentationLabel(class_map=self._stack_masks(masks)),
                stream=stream,
                step=step,
            )
            step += 1

    @staticmethod
    def _mask_to_tensor(mask) -> torch.Tensor:
        """PIL ``L``-mode mask → ``(H, W)`` int64 tensor of class ids."""
        if isinstance(mask, torch.Tensor):
            return mask.long()
        arr = np.array(mask)
        if arr.ndim == 3:  # palette / RGB mask → take first channel
            arr = arr[..., 0]
        return torch.from_numpy(arr).long()

    @staticmethod
    def _stack_masks(masks: list[torch.Tensor]) -> torch.Tensor:
        shapes = {tuple(m.shape) for m in masks}
        if len(shapes) > 1:
            raise ValueError(
                "Segmentation masks in a batch have differing sizes "
                f"{sorted(shapes)}; this dataset is not uniform-resolution. "
                "Run with batch_size: 1 (the standard full-resolution seg-TTA "
                "setting) so each image is scored at its native resolution."
            )
        return torch.stack(masks, dim=0)
