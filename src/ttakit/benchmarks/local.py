"""Local benchmark shim: wrap an arbitrary iterable/DataLoader of (x, y)
into a ShiftBenchmark so Library users can reuse the runner loop without
HF pinning.

v1: single-stream, classification-only. Detection/segmentation shims are
M8 because their label formats are messy.
"""
from __future__ import annotations

from typing import Iterable, Iterator, Optional

import torch

from ..specs import (BenchmarkSpec, ClassificationLabel, StreamSpec,
                      TaskType)
from .base import Batch, ShiftBenchmark


class LocalClassificationBenchmark(ShiftBenchmark):
    """Single-stream classification benchmark backed by an iterable of
    `(inputs, labels)` pairs. `inputs` is whatever the user's source model's
    `preprocess` accepts; `labels` must be a 1-D LongTensor of class ids.
    """

    def __init__(self,
                 iterable: Iterable,
                 num_classes: int,
                 domain: str = "local",
                 class_names: Optional[tuple[str, ...]] = None):
        spec = BenchmarkSpec(
            name="local_classification",
            hf_repo="local",
            revision="unpinned",
            task_type="classification",
            num_classes=num_classes,
            class_names=class_names,
            streams=(StreamSpec(domain=domain, split="all"),),
        )
        super().__init__(spec)
        self._iterable = iterable

    def iter_stream(self, stream: StreamSpec,
                     batch_size: int) -> Iterator[Batch]:
        step = 0
        for item in self._iterable:
            inputs, labels = item
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels, dtype=torch.long)
            yield Batch(
                inputs=inputs,
                labels=ClassificationLabel(class_ids=labels.to(torch.long)),
                stream=stream,
                step=step,
            )
            step += 1
