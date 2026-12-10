"""Online / continual mode — iterate each scheduled stream, one at a time.

One driver class (:class:`SequentialMode`) serves both ``online`` and
``continual`` modes; they differ only in the default ``reset_policy``.
Both register the same class under different names so leaderboard hashes
stay distinguishable (``mode`` is part of ProtocolSpec, hence part of
the protocol hash).

``reset_policy`` governs *when* the adapter's :meth:`reset` is called:

  - ``"never"``      : keep state across all streams (CoTTA-style continual).
  - ``"per_stream"`` : reset at every stream boundary (TENT online default).
  - ``"per_domain"`` : reset when ``stream.domain`` changes (keeps state across
                       severities of the same domain).
  - ``"every_n"``    : reset every ``reset_every_n`` batches.

----

Online / continual 模式 —— 每次跑一条流。

单个驱动类 :class:`SequentialMode` 同时服务 ``online`` 和 ``continual``
两种 mode；它们只在默认 ``reset_policy`` 上不同。同一个类在两个名字下
分别注册，好让 leaderboard hash 保持可区分（``mode`` 是 ProtocolSpec 的
字段，参与 protocol hash）。

``reset_policy`` 决定 adapter 的 :meth:`reset` *什么时候*被调用：

  - ``"never"``      ：所有流共享状态（CoTTA 的 continual 风格）。
  - ``"per_stream"`` ：每条流开头重置（TENT online 默认）。
  - ``"per_domain"`` ：当 ``stream.domain`` 变化时重置（同 domain 的不同
                       severity 共享状态）。
  - ``"every_n"``    ：每 ``reset_every_n`` 个 batch 重置一次。
"""
from __future__ import annotations

from typing import Iterator, Optional

from ..benchmarks.base import ShiftBenchmark
from ..registry import register_mode
from ..specs import StreamSpec
from .base import Mode, StreamEvent, batch_sample_count, trim_batch


def _should_reset(policy: str, every_n: Optional[int],
                   first_of_stream: bool, first_of_domain: bool,
                   batch_idx: int) -> bool:
    """Pure decision function: should we reset before this batch?

    Isolated from :class:`SequentialMode` so it is trivially unit-testable
    and so the policy enum has one canonical implementation. The runner
    does NOT look at ``reset_policy`` directly — it only honors the
    ``should_reset`` bit on the StreamEvent.

    ----

    纯决策函数：这个 batch 之前要不要重置？独立于 :class:`SequentialMode`
    方便单元测试；同时让 reset_policy 枚举只有一份权威实现。runner 不直接
    看 ``reset_policy``——它只根据 StreamEvent.should_reset 来行动。
    """
    if policy == "never":
        return False
    if policy == "per_stream":
        return first_of_stream
    if policy == "per_domain":
        return first_of_domain
    if policy == "every_n":
        if not every_n or every_n <= 0:
            return False
        return batch_idx % every_n == 0
    # Unknown policy — fail safe by not resetting. Callers should have
    # validated the value upstream (Literal in ProtocolSpec helps).
    # 未知策略时保守地不重置。上游应已经通过 ProtocolSpec 的 Literal 约束
    # 做过校验。
    return False


@register_mode("online")
@register_mode("continual")
class SequentialMode(Mode):
    """Walk streams sequentially, one batch at a time.

    Both ``online`` and ``continual`` bind to this class. The difference
    is purely in the default ``reset_policy`` the user writes in YAML
    (``per_stream`` for online, ``never`` for continual) — mechanically
    they use the same driver.

    ----

    顺序遍历所有 stream，每次一个 batch。``online`` 与 ``continual`` 都绑
    到这个类；区别仅在于用户 YAML 里写的默认 ``reset_policy``（online 用
    ``per_stream``，continual 用 ``never``），机械上走的是同一套驱动。
    """
    def iter(self, benchmark: ShiftBenchmark) -> Iterator[StreamEvent]:
        streams = self.scheduled_streams(benchmark)
        prev_stream: StreamSpec | None = None
        # Global batch index across ALL streams, used by reset_every_n.
        # 跨所有流的全局 batch 计数，用于 reset_every_n。
        global_batch = 0

        for stream in streams:
            first_of_stream = True
            first_of_domain = (prev_stream is None
                                or prev_stream.domain != stream.domain)
            samples_seen = 0
            # We flip is_domain_boundary only on the first batch of the
            # new stream, AND only if the domain actually changed from
            # the previous stream (otherwise running two severities of
            # the same domain back-to-back would spuriously fire it).
            # is_domain_boundary 只在"新 stream 的首 batch"并且"domain 确实
            # 变了"时才置位。不然对同一 domain 跑两个 severity 会误触发。
            is_boundary = (prev_stream is not None
                            and prev_stream.domain != stream.domain)

            for batch in benchmark.iter_stream(stream, self.spec.batch_size):
                if self.spec.per_domain_samples is not None:
                    remaining = self.spec.per_domain_samples - samples_seen
                    if remaining <= 0:
                        break
                    batch = trim_batch(batch, remaining)
                reset = _should_reset(
                    self.spec.reset_policy, self.spec.reset_every_n,
                    first_of_stream=first_of_stream,
                    first_of_domain=first_of_domain,
                    batch_idx=global_batch,
                )
                yield StreamEvent(
                    stream=stream, batch=batch,
                    should_reset=reset,
                    is_domain_boundary=first_of_stream and is_boundary,
                )
                first_of_stream = False
                first_of_domain = False
                global_batch += 1
                samples_seen += batch_sample_count(batch)

            prev_stream = stream
