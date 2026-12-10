"""Benchmark abstraction. A benchmark declares streams
(domain × severity × seed) and yields batches from each.

`evaluate()` is the benchmark's judgement on a set of predictions — but in
practice the runner uses the task-type-dispatched `MetricComputer` directly,
and this hook is only for benchmarks that need to inject custom scoring
(e.g. per-class severity weighting). Default delegates to the metric.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Iterator

from ..specs import BenchmarkSpec, StreamSpec


@dataclass
class Batch:
    inputs: Any           # list[PIL.Image] or Tensor or dict — loader-defined
    labels: Any           # ClassificationLabel | DetectionLabel | SegmentationLabel
    stream: StreamSpec
    step: int             # batch index within the stream


class ShiftBenchmark(abc.ABC):
    spec: BenchmarkSpec

    # Per-run seed mixed into sample-draw RNGs so each of the 5 leaderboard
    # seeds re-samples the stream. Set by the orchestrator before each seed's
    # run; not part of the (hashable) spec, so the benchmark hash is unchanged.
    run_seed: int = 0

    def __init__(self, spec: BenchmarkSpec):
        self.spec = spec

    @property
    def task_type(self) -> str:
        return self.spec.task_type

    def streams(self) -> tuple[StreamSpec, ...]:
        return self.spec.streams

    @abc.abstractmethod
    def iter_stream(self, stream: StreamSpec, batch_size: int) -> Iterator[Batch]:
        """Yield Batches in stream order."""

    def evaluate(self, preds, labels) -> dict:
        """Default: delegate to the task-type default metric.

        Benchmarks with custom scoring (e.g. CIFAR-10-C averages across
        severities; robustness-weighted aggregations) override this.
        """
        from ..metrics.base import default_metric_for_task
        metric = default_metric_for_task(self.spec.task_type)(
            num_classes=self.spec.num_classes,
            class_names=self.spec.class_names,
        )
        metric.update(preds, labels)
        return metric.compute()


def load_benchmark(spec: BenchmarkSpec) -> ShiftBenchmark:
    from ..registry import get_benchmark
    cls = get_benchmark(spec.name)
    return cls(spec)
