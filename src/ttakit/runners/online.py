"""Online runner — consumes StreamEvents from a pipeline and drives an
adapter + metric. One per-stream metric and one aggregate metric.

Runner also enforces the label-hiding contract: the adapter only ever
receives the preprocessed tensor `x`, never the labels. This is easy to
get subtly wrong (leaking labels through a loss function or a sidechannel
attribute) — we funnel the handoff through a single `adapt_and_predict`
call, and forbid any other.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from ..adapters.base import TTAMethod
from ..benchmarks.base import ShiftBenchmark
from ..metrics.base import MetricComputer
from ..pipelines.base import Pipeline
from ..source_models.base import SourceModel
from ..specs import ProtocolSpec, StreamSpec


@dataclass
class RunOutput:
    per_stream: dict[str, dict]           # stream.id -> metric compute()
    aggregate: dict                       # metric over all streams
    wall_clock_s: float
    samples: int

    def to_json_dict(self) -> dict:
        return {
            "per_stream": self.per_stream,
            "aggregate": self.aggregate,
            "wall_clock_s": self.wall_clock_s,
            "samples": self.samples,
        }


class OnlineRunner:
    """Drive `pipeline × benchmark × protocol` into `method`.

    `method` is expected to be instantiated already, with the SourceModel
    it wraps. This lets Library callers reuse the same runner.
    """

    def __init__(self,
                 method: TTAMethod,
                 source_model: SourceModel,
                 metric_factory,
                 protocol: ProtocolSpec):
        self.method = method
        self.source_model = source_model
        self.metric_factory = metric_factory
        self.protocol = protocol

    def run(self, pipeline: Pipeline, benchmark: ShiftBenchmark) -> RunOutput:
        aggregate = self.metric_factory()
        per_stream: dict[str, MetricComputer] = {}
        prev_stream: Optional[StreamSpec] = None
        total_samples = 0
        t0 = time.time()

        for event in pipeline.iter(benchmark, self.protocol):
            stream = event.stream
            if stream.id not in per_stream:
                per_stream[stream.id] = self.metric_factory()

            if event.should_reset:
                self.method.reset()
            if event.is_domain_boundary and prev_stream is not None:
                self.method.on_domain_change(prev_stream, stream)
            if self.method._last_stream != stream:
                self.method.on_stream_start(stream)
                self.method._last_stream = stream

            preds, n = self._process_batch(event.batch)
            total_samples += n
            per_stream[stream.id].update(preds, event.batch.labels)
            aggregate.update(preds, event.batch.labels)
            prev_stream = stream

        return RunOutput(
            per_stream={sid: m.compute() for sid, m in per_stream.items()},
            aggregate=aggregate.compute(),
            wall_clock_s=time.time() - t0,
            samples=total_samples,
        )

    def _process_batch(self, batch) -> tuple[Any, int]:
        x = self.source_model.preprocess(batch.inputs)
        n = x.shape[0] if hasattr(x, "shape") else len(batch.inputs)
        # Chunk to the adapter's max_batch_size if any.
        cap = self.method.max_batch_size
        if cap is None or n <= cap:
            return self.method.adapt_and_predict(x), n

        preds_chunks = [self.method.adapt_and_predict(x[i:i + cap])
                         for i in range(0, n, cap)]
        return _concat_predictions(preds_chunks), n


def _concat_predictions(chunks):
    """Join task-specific Prediction dataclasses along the batch axis."""
    from ..specs import (ClassificationPrediction, DetectionPrediction,
                          SegmentationPrediction)
    first = chunks[0]
    if isinstance(first, ClassificationPrediction):
        return ClassificationPrediction(
            class_ids=torch.cat([c.class_ids for c in chunks], dim=0),
            logits=(torch.cat([c.logits for c in chunks], dim=0)
                    if first.logits is not None else None),
        )
    if isinstance(first, SegmentationPrediction):
        return SegmentationPrediction(
            class_map=torch.cat([c.class_map for c in chunks], dim=0),
        )
    if isinstance(first, DetectionPrediction):
        return DetectionPrediction(
            boxes=sum((c.boxes for c in chunks), []),
            class_ids=sum((c.class_ids for c in chunks), []),
            scores=sum((c.scores for c in chunks), []),
            masks=(sum((c.masks for c in chunks), [])
                   if first.masks is not None else None),
        )
    raise TypeError(f"Cannot concat prediction type {type(first).__name__}")


def run_stream_set(method: TTAMethod, source_model: SourceModel,
                   benchmark: ShiftBenchmark, pipeline: Pipeline,
                   protocol: ProtocolSpec,
                   metric_factory) -> RunOutput:
    """Convenience entry for the Library/Framework shells."""
    return OnlineRunner(method, source_model, metric_factory, protocol
                         ).run(pipeline, benchmark)
