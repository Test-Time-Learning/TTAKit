"""Episodic pipeline: reset the adapter *at every batch*.

Corresponds to TENT paper's "episodic" setting — each batch is treated as
an independent TTA problem. Comparison against the online pipeline
isolates the adapter's ability to benefit from state accumulated across
batches of the same stream.
"""
from __future__ import annotations

from typing import Iterator

from ..benchmarks.base import ShiftBenchmark
from ..registry import register_pipeline
from ..specs import ProtocolSpec
from .base import Pipeline, StreamEvent


@register_pipeline("episodic")
class EpisodicPipeline(Pipeline):
    def iter(self, benchmark: ShiftBenchmark,
             protocol: ProtocolSpec) -> Iterator[StreamEvent]:
        streams = self._filter_streams(benchmark)
        previous = None
        for stream in streams:
            first = True
            for batch in benchmark.iter_stream(stream, protocol.batch_size):
                yield StreamEvent(
                    stream=stream,
                    batch=batch,
                    should_reset=True,           # every batch
                    is_domain_boundary=first and previous is not None
                                       and previous.domain != stream.domain,
                )
                first = False
            previous = stream
