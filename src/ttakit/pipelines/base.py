"""Pipeline abstraction. A pipeline turns (benchmark, protocol) into a
sequence of (stream, batch, should_reset) events.

Separation from ProtocolSpec is deliberate: the protocol sets per-step
behavior (batch size, adapt steps), the pipeline sets per-stream scheduling
(order of domains, when to reset). Continual/gradual/dirichlet/... papers
all vary the pipeline, not the protocol — making pipeline a first-class
plugin is what makes them comparable.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Iterator

from ..benchmarks.base import Batch, ShiftBenchmark
from ..specs import PipelineSpec, ProtocolSpec, StreamSpec


@dataclass
class StreamEvent:
    stream: StreamSpec
    batch: Batch
    should_reset: bool          # runner must reset() adapter before the batch
    is_domain_boundary: bool    # runner fires on_domain_change()


class Pipeline(abc.ABC):
    def __init__(self, spec: PipelineSpec):
        self.spec = spec

    @abc.abstractmethod
    def iter(self,
             benchmark: ShiftBenchmark,
             protocol: ProtocolSpec) -> Iterator[StreamEvent]:
        """Yield StreamEvent for every batch of every scheduled stream."""

    def _filter_streams(self,
                        benchmark: ShiftBenchmark) -> tuple[StreamSpec, ...]:
        """Apply PipelineSpec's `domains`/`severities` allow-lists."""
        streams = benchmark.streams()
        if self.spec.domains is not None:
            keep = set(self.spec.domains)
            streams = tuple(s for s in streams if s.domain in keep)
        if self.spec.severities is not None:
            keep_sev = set(self.spec.severities)
            streams = tuple(
                s for s in streams
                if s.severity is None or s.severity in keep_sev
            )
        return streams


def build_pipeline(spec: PipelineSpec) -> Pipeline:
    from ..registry import get_pipeline
    return get_pipeline(spec.type)(spec)
