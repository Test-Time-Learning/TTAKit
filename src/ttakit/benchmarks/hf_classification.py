"""Generic image-classification benchmark backed by an HF datasets repo.

The HF dataset is expected to expose one (config_name, split) per stream,
each yielding rows with an image column and a label column. Revision is
pinned at the BenchmarkSpec level so every run hashes identically.
"""
from __future__ import annotations

import random
from typing import Iterator

import torch

from ..registry import register_benchmark
from ..specs import BenchmarkSpec, ClassificationLabel, StreamSpec
from .base import Batch, ShiftBenchmark


@register_benchmark("hf_classification")
class HFClassificationBenchmark(ShiftBenchmark):
    """Streams images from an HF datasets repo.

    YAML expectations:
      hf_repo: <org>/<dataset>
      revision: <tag or sha>
      image_column: 'image'
      label_column: 'label'
      streams:
        - {domain: gaussian_noise, severity: 5, split: 'severity_5',
           config_name: 'gaussian_noise'}
    """

    def __init__(self, spec: BenchmarkSpec):
        super().__init__(spec)
        if spec.task_type != "classification":
            raise ValueError(
                f"hf_classification expects task_type='classification', "
                f"got '{spec.task_type}'"
            )

    def iter_stream(self, stream: StreamSpec, batch_size: int) -> Iterator[Batch]:
        from datasets import load_dataset

        ds = load_dataset(
            self.spec.hf_repo,
            name=stream.config_name,
            split=stream.split,
            revision=self.spec.revision,
        )

        indices = list(range(len(ds)))
        rng = random.Random(stream.seed)
        rng.shuffle(indices)

        step = 0
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            rows = ds.select(chunk)
            images = [r[self.spec.image_column] for r in rows]
            class_ids = torch.tensor(
                [int(r[self.spec.label_column]) for r in rows],
                dtype=torch.long,
            )
            yield Batch(
                inputs=images,
                labels=ClassificationLabel(class_ids=class_ids),
                stream=stream,
                step=step,
            )
            step += 1
