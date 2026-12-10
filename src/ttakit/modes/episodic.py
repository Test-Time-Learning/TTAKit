"""Episodic mode — reset the adapter at every batch.

Corresponds to TENT's "episodic" setting: each batch is an independent
TTA problem, with no state carried over. Useful both as a
reproduction of published baselines and as an ablation — the gap
between ``episodic`` and ``online`` measures how much the adapter
actually benefits from accumulating state across batches.

----

Episodic 模式 —— 每个 batch 都重置 adapter。

对应 TENT 的 "episodic" 设定：每个 batch 都是独立的 TTA 任务，状态不跨
batch 共享。既用于复现论文里的 episodic 基线，也作为消融实验 —— episodic
和 online 之间的差距，度量了 adapter 真正从"跨 batch 累积状态"里获得的
收益。
"""
from __future__ import annotations

from typing import Iterator

from ..benchmarks.base import ShiftBenchmark
from ..registry import register_mode
from .base import Mode, StreamEvent, batch_sample_count, trim_batch


@register_mode("episodic")
class EpisodicMode(Mode):
    """Yield every batch with ``should_reset=True``.

    ``reset_policy`` on the protocol is effectively overridden by this
    mode — "episodic" means "reset every batch" by definition, so there
    is no meaningful choice left at the policy level.

    ----

    每个 batch 都以 ``should_reset=True`` 产出。此模式下，协议上的
    ``reset_policy`` 实际上被强制覆盖 —— "episodic" 本身就意味着"每 batch
    重置"，策略层面没有可选项。
    """
    def iter(self, benchmark: ShiftBenchmark) -> Iterator[StreamEvent]:
        streams = self.scheduled_streams(benchmark)
        previous = None
        for stream in streams:
            first = True
            samples_seen = 0
            for batch in benchmark.iter_stream(stream, self.spec.batch_size):
                if self.spec.per_domain_samples is not None:
                    remaining = self.spec.per_domain_samples - samples_seen
                    if remaining <= 0:
                        break
                    batch = trim_batch(batch, remaining)
                yield StreamEvent(
                    stream=stream,
                    batch=batch,
                    # Every batch — the whole point of episodic.
                    # 每 batch 必重置 —— 这就是 episodic 的本意。
                    should_reset=True,
                    # Still track domain boundaries so adapters that listen
                    # to on_domain_change can react (e.g. logging).
                    # 仍然追踪 domain 边界，让关心 on_domain_change 的 adapter
                    # 有机会响应（例如做日志）。
                    is_domain_boundary=(first and previous is not None
                                         and previous.domain != stream.domain),
                )
                first = False
                samples_seen += batch_sample_count(batch)
            previous = stream
