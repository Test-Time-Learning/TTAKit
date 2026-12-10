"""Generic image-classification benchmark backed by an HF datasets repo.

The HF dataset is expected to expose one (config_name, split) per stream,
each yielding rows with an image column and a label column. Revision is
pinned at the BenchmarkSpec level so every run hashes identically.

`BenchmarkSpec.sampling` shapes the order/composition of the stream —
uniform (i.i.d.), Dirichlet(α) temporal correlation, or ODS tweak-one
label shift. See `sampling.py` for the index builders.
"""
from __future__ import annotations

from typing import Iterator

import torch

from ..registry import register_benchmark
from ..specs import BenchmarkSpec, ClassificationLabel, StreamSpec
from .base import Batch, ShiftBenchmark
from .sampling import build_indices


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
      sampling:                 # optional, defaults to uniform
        type: dirichlet
        dirichlet_alpha: 0.1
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

        # Pull the label column directly — `ds[col]` returns the underlying
        # Arrow column without triggering per-row Image feature decoding, so
        # we avoid scanning every PIL image just to read class IDs (this was
        # the dominant cost on ImageNet-C: 50000 image decodes × 15 streams).
        label_col = self.spec.label_column
        image_col = self.spec.image_column
        labels = [int(v) for v in ds[label_col]]
        indices = build_indices(labels, stream, self.spec.sampling,
                                run_seed=self.run_seed)

        step = 0
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            rows = ds.select(chunk)
            # Same trick on the batch: ask for the image column directly so
            # `datasets` only decodes the 64 images we actually need.
            images = list(rows[image_col])
            class_ids = torch.tensor(
                [int(v) for v in rows[label_col]],
                dtype=torch.long,
            )
            yield Batch(
                inputs=images,
                labels=ClassificationLabel(class_ids=class_ids),
                stream=stream,
                step=step,
            )
            step += 1
