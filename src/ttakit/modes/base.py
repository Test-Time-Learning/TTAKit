"""Mode abstraction — the ordering half of ProtocolSpec.

A *mode* turns a ``(benchmark, protocol)`` pair into a sequence of
``(stream, batch, should_reset, is_domain_boundary)`` events. Different
modes capture different evaluation patterns in the TTA literature:

- ``online``    — one stream at a time, reset per ProtocolSpec.reset_policy.
- ``episodic``  — reset at every batch (TENT's memoryless setting).
- ``continual`` — shares the online driver, usually with reset_policy=never.
- ``gradual``   — severity schedule within a domain (CoTTA gradual).
- ``interleaved`` — batches mix across domains (RoTTA).

Sampling distribution (Dirichlet, tweak-one, ...) is a *separate* concern,
handled at benchmark-iteration time by SamplingSpec — it shapes per-sample
weights within a stream before the mode driver ever sees them. Keeping
the two orthogonal is the whole reason this module exists.

----

模式（Mode）抽象 —— ProtocolSpec 的"排序"那一半。

一个 mode 把 ``(benchmark, protocol)`` 组合翻译成一串
``(stream, batch, should_reset, is_domain_boundary)`` 事件。不同 mode 对应
TTA 文献里的不同评估方式：

- ``online``     ：逐流评估，按 ProtocolSpec.reset_policy 重置。
- ``episodic``   ：每 batch 重置（TENT 的无记忆设定）。
- ``continual``  ：与 online 共享驱动，通常 reset_policy=never。
- ``gradual``    ：domain 内 severity 渐变（CoTTA gradual）。
- ``interleaved``：batch 间跨 domain 混合（RoTTA）。

采样分布（Dirichlet、tweak-one）是*另一件事*，在 benchmark 迭代时由
SamplingSpec 处理 —— 它在 mode driver 还没看到流之前，就已经塑造了流内
样本的顺序。把这两件事解耦正是本模块存在的意义。
"""
from __future__ import annotations

import abc
import dataclasses
from dataclasses import dataclass
from typing import Iterator

from ..benchmarks.base import Batch, ShiftBenchmark
from ..specs import ProtocolSpec, StreamSpec


@dataclass
class StreamEvent:
    """One unit of work the runner consumes.

    Mode drivers yield these; the runner reads them and fires the right
    adapter lifecycle hooks (``reset`` / ``on_domain_change`` /
    ``on_stream_start``) before each batch.

    ----

    runner 消费的最小工作单元。Mode driver 产出 StreamEvent；runner 读取后，
    在每个 batch 前按需触发 adapter 的生命周期钩子（``reset`` /
    ``on_domain_change`` / ``on_stream_start``）。
    """
    # The stream this batch belongs to.
    # 该 batch 所属的流。
    stream: StreamSpec
    # The preprocessed batch data (inputs + labels + step index).
    # 预处理好的 batch 数据（inputs + labels + 步数）。
    batch: Batch
    # Runner must call method.reset() before this batch's adapt_and_predict.
    # runner 在这个 batch 的 adapt_and_predict 之前必须调用 method.reset()。
    should_reset: bool
    # Runner fires method.on_domain_change(prev_stream, stream).
    # runner 触发 method.on_domain_change(prev_stream, stream)。
    is_domain_boundary: bool


def batch_sample_count(batch: Batch) -> int:
    """Best-effort batch size for protocol-level sample caps."""
    labels = batch.labels
    if hasattr(labels, "class_ids"):
        return int(len(labels.class_ids))
    if hasattr(labels, "class_map"):
        return int(labels.class_map.shape[0])
    if hasattr(labels, "boxes"):
        return int(len(labels.boxes))
    return int(len(batch.inputs))


def trim_batch(batch: Batch, max_samples: int) -> Batch:
    """Return a copy of `batch` containing at most `max_samples` examples."""
    if batch_sample_count(batch) <= max_samples:
        return batch

    labels = batch.labels
    if hasattr(labels, "class_ids") and hasattr(labels.class_ids, "__getitem__"):
        labels = dataclasses.replace(labels, class_ids=labels.class_ids[:max_samples])
    elif hasattr(labels, "class_map") and hasattr(labels.class_map, "__getitem__"):
        labels = dataclasses.replace(labels, class_map=labels.class_map[:max_samples])
    elif hasattr(labels, "boxes"):
        updates = {
            "boxes": labels.boxes[:max_samples],
            "class_ids": labels.class_ids[:max_samples],
        }
        if getattr(labels, "masks", None) is not None:
            updates["masks"] = labels.masks[:max_samples]
        labels = dataclasses.replace(labels, **updates)

    return dataclasses.replace(
        batch,
        inputs=batch.inputs[:max_samples],
        labels=labels,
    )


class Mode(abc.ABC):
    """Base class for stream-ordering drivers.

    Subclass + ``@register_mode("name")`` to add a new mode. The single
    abstract method :meth:`iter` yields :class:`StreamEvent` values; the
    helper :meth:`_filter_streams` applies the protocol-level
    ``domains`` / ``severities`` allow-lists.

    ----

    流排序驱动的基类。子类 + ``@register_mode("name")`` 即可新增一种 mode。
    唯一抽象方法 :meth:`iter` 产出 :class:`StreamEvent`；辅助方法
    :meth:`_filter_streams` 负责应用协议级的 ``domains`` / ``severities``
    允许列表。
    """
    def __init__(self, spec: ProtocolSpec):
        self.spec = spec

    @abc.abstractmethod
    def iter(self, benchmark: ShiftBenchmark) -> Iterator[StreamEvent]:
        """Yield StreamEvent for every batch of every scheduled stream.

        为"被调度到的每条流的每个 batch"产出一个 StreamEvent。
        """

    def _filter_streams(self,
                        benchmark: ShiftBenchmark) -> tuple[StreamSpec, ...]:
        """Apply ProtocolSpec's ``domains`` / ``severities`` allow-lists.

        Subclasses should call this instead of ``benchmark.streams()``
        directly so users can control which streams run via the protocol
        YAML (e.g. ``domains: [fog]`` for a smoke test).

        应用 ProtocolSpec 的 ``domains`` / ``severities`` 允许列表。子类应该
        走这个方法而不是直接访问 ``benchmark.streams()``，以便用户在协议
        YAML 里通过 ``domains: [fog]`` 做小范围冒烟测试。
        """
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

    def scheduled_streams(self,
                          benchmark: ShiftBenchmark) -> tuple[StreamSpec, ...]:
        """Streams that this mode will schedule after protocol filters."""
        return self._filter_streams(benchmark)


def build_mode(spec: ProtocolSpec) -> Mode:
    """Factory: look up the registered mode class and construct it.

    Called once per run — both the Library path (via ``TTA.evaluate``)
    and the Framework path (via ``orchestrator.run_from_config``) go
    through this single factory.

    ----

    工厂函数：按名称查找已注册的 mode 类并构造实例。每次运行调用一次。
    Library 路径（经 ``TTA.evaluate``）和 Framework 路径（经
    ``orchestrator.run_from_config``）都走这同一个工厂。
    """
    from ..registry import get_mode
    return get_mode(spec.mode)(spec)
