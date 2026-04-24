"""Online single-stream pipeline. Each stream runs independently; the
adapter accumulates state within a stream and resets at stream boundaries
(if `reset_policy != 'never'`).
"""
from __future__ import annotations

from typing import Iterator

from ..benchmarks.base import ShiftBenchmark
from ..registry import register_pipeline
from ..specs import ProtocolSpec
from .base import Pipeline, StreamEvent


@register_pipeline("online")
class OnlinePipeline(Pipeline):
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
                    should_reset=first and self.spec.reset_policy != "never",
                    is_domain_boundary=first and previous is not None
                                       and previous.domain != stream.domain,
                )
                first = False
            previous = stream
