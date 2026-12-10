"""Online runner — consumes StreamEvents from a mode and drives an
adapter + metrics.

One :class:`OnlineRunner` per seed. It owns one aggregate metric
computer plus one per-stream metric computer, and funnels the
``(Batch, Adapter)`` handoff through a single :meth:`_process_batch`
so the label-hiding contract stays airtight.

Label-hiding contract
---------------------
The adapter only ever sees the preprocessed tensor ``x``, never the
labels. This is easy to get subtly wrong (leaking labels through a loss
function, an attribute sidechannel, or a shared RNG). We funnel
everything through :meth:`_process_batch`; any future changes that want
to pass more data to the adapter must go through there too.

----

Online 运行器 —— 消费某个 mode 产出的 StreamEvent，驱动 adapter + 指标。

每个 seed 一个 :class:`OnlineRunner`。它持有一个聚合 metric 计算器 + 每个
stream 一个 metric 计算器，并通过 :meth:`_process_batch` 统一承接
``(Batch, Adapter)`` 的数据交接，从而让"标签屏蔽"契约守得严密。

标签屏蔽契约
-----------
adapter 只能看到预处理后的张量 ``x``，永远不能看到标签。这是非常容易悄悄
泄露的地方（通过 loss、属性侧信道、共享 RNG 都可能漏）。我们把所有交接都
走 :meth:`_process_batch`；未来任何"想给 adapter 更多信息"的改动都必须也
走这里。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import torch

from ..adapters.base import TTAMethod
from ..benchmarks.base import ShiftBenchmark
from ..metrics.base import MetricComputer
from ..modes.base import Mode
from ..source_models.base import SourceModel
from ..specs import ProtocolSpec, StreamSpec


@dataclass
class RunOutput:
    """Per-seed run summary.

    Written to disk by :func:`results.write_result`, minus the
    per-stream :class:`MetricComputer` objects which are reduced to
    plain dicts via ``compute()``.

    ----

    单个 seed 的运行总结。会被 :func:`results.write_result` 写入磁盘 ——
    per-stream 的 :class:`MetricComputer` 会先通过 ``compute()`` 规约成普通
    dict。
    """
    # stream.id -> metric.compute() dict.
    # stream.id -> metric.compute() 字典。
    per_stream: dict[str, dict]
    # Metric over all streams (weighted by #samples).
    # 跨全部 stream 的聚合指标（按样本数加权）。
    aggregate: dict

    # End-to-end wall-clock (IO + preprocess + adapt + metric update).
    # Includes a final ``cuda.synchronize()`` so the number does not
    # under-report trailing async CUDA work.
    #
    # 端到端墙钟时间（IO + 预处理 + adapt + metric 更新）。最后会做一次
    # ``cuda.synchronize()``，避免异步 CUDA 工作被漏掉。
    # ``None`` in performance mode (profile=False) — timing is not measured
    # there so the per-batch CUDA syncs can be skipped (faster, higher GPU
    # utilization). Populated only by the dedicated efficiency/profile pass.
    wall_clock_s: Optional[float]

    # Wall-clock time spent inside ``adapt_and_predict`` only, summed
    # across all batches. CUDA runs synchronize around the adapter call
    # so asynchronous GPU work is not under-reported. For the ``source``
    # adapter this is a forward pass; for TTA methods it includes
    # forward + backward + param update + inference re-forward.
    #
    # 仅 ``adapt_and_predict`` 内部的墙钟时间，按 batch 求和。CUDA 下会在
    # adapter 调用前后同步，避免异步 GPU 工作被低估。``source`` adapter 下
    # 就是一次前向；TTA 方法下包含前向 + 反向 + 参数更新 + 预测前向。
    adapter_time_s: Optional[float]

    samples: int

    # Peak allocated GPU memory (MB) observed during this seed's
    # :meth:`OnlineRunner.run`. Comes from
    # ``torch.cuda.max_memory_allocated()`` AFTER a per-seed
    # ``reset_peak_memory_stats()``. Includes source-model weights +
    # adapter state + activations at peak. ``None`` on CPU-only runs.
    #
    # 本 seed 内 :meth:`OnlineRunner.run` 期间观测到的显存峰值（MB）。来自
    # ``torch.cuda.max_memory_allocated()``，前提是该 seed 之前已经
    # ``reset_peak_memory_stats()``。包含 source model 权重 + adapter 状态 +
    # 峰值激活。CPU-only 时为 ``None``。
    peak_gpu_mem_mb: Optional[float]

    def to_json_dict(self) -> dict:
        return {
            "per_stream": self.per_stream,
            "aggregate": self.aggregate,
            "wall_clock_s": self.wall_clock_s,
            "adapter_time_s": self.adapter_time_s,
            "samples": self.samples,
            "peak_gpu_mem_mb": self.peak_gpu_mem_mb,
        }


class OnlineRunner:
    """Drive ``mode × benchmark`` through ``method`` and accumulate metrics.

    ``method`` is expected to be instantiated already, with the
    :class:`SourceModel` it wraps. This lets Library callers (through
    :class:`api.TTA`) reuse the exact same runner as the Framework path.

    ----

    用 ``mode × benchmark`` 驱动 ``method`` 并累积指标。

    ``method`` 必须已经实例化好（含它包装的 :class:`SourceModel`）。
    这样一来，库调用（通过 :class:`api.TTA`）也能复用与 Framework 路径
    完全相同的 runner。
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

    def run(self, mode: Mode, benchmark: ShiftBenchmark,
             progress: Optional[Any] = None, profile: bool = True) -> RunOutput:
        """Drive the mode driver; emit stream-level progress if ``progress``.

        ``progress`` is duck-typed — only
        ``on_stream_done(stream_idx, stream, metrics, samples, elapsed_s)``
        is called here (the orchestrator handles run / seed hooks).

        ``profile`` toggles efficiency measurement. When ``True`` (the
        dedicated profile pass) the adapter call is wrapped in
        ``cuda.synchronize()`` and wall-clock / adapter-time / peak-mem are
        recorded. When ``False`` (performance mode) those syncs are skipped so
        CUDA can pipeline batches asynchronously — faster and higher GPU
        utilization — and the timing fields come back ``None``. Accuracy is
        identical either way (a sync barrier never changes computation).

        ----

        驱动 mode。``profile`` 控制是否测效率：``True``（专门的 profile 跑）会
        在 adapter 调用前后 ``cuda.synchronize()`` 并记录墙钟/adapter 时间/显存
        峰值；``False``（性能模式）跳过这些同步，让 CUDA 异步流水线跑得更快、
        GPU 利用率更高，时间字段返回 ``None``。两种模式精度完全一致（同步屏障
        不改变计算）。
        """
        aggregate = self.metric_factory()
        per_stream: dict[str, MetricComputer] = {}
        prev_stream: Optional[StreamSpec] = None
        total_samples = 0

        use_cuda = torch.cuda.is_available()
        if use_cuda and profile:
            # Sync before t0 so any stale GPU work from previous seeds
            # doesn't bleed into this seed's wall-clock.
            # 在 t0 前做同步，防止上个 seed 的 GPU 工作污染本 seed 的墙钟。
            torch.cuda.synchronize()
        t_wall_0 = time.perf_counter()

        # Accumulator for adapter wall time. CUDA runs synchronize
        # around each adapter call inside _process_batch; this avoids
        # retaining CUDA Event handles on long benchmark runs.
        #
        # 统计 adapter 墙钟时间。CUDA 下在 _process_batch 内围绕 adapter 调用
        # 做同步；这样长 benchmark 不会持有 CUDA Event 句柄。
        adapter_time_s = 0.0

        # Per-stream progress bookkeeping (wall-clock only; not
        # GPU-sync'd batch-by-batch — sync cost >> info gain for a
        # live "8.4s / 1189 smp/s" readout).
        #
        # 每 stream 的进度记账（只用墙钟，不按 batch 做 GPU 同步 —— 对实时
        # "8.4s / 1189 smp/s" 的显示而言，同步开销远大于收益）。
        stream_idx = -1
        current_stream_id: Optional[str] = None
        stream_t0 = t_wall_0
        stream_samples_t0 = 0

        def _emit_stream_done() -> None:
            # Fires for the previous stream (if any). Called on stream
            # transition and once more after the final stream.
            # 为"刚结束的那条流"发出 on_stream_done。在流切换时调用，以及
            # 最后一条流结束后再调用一次。
            if current_stream_id is None or progress is None:
                return
            progress.on_stream_done(
                stream_idx=stream_idx,
                stream=prev_stream,
                metrics=per_stream[current_stream_id].compute(),
                samples=total_samples - stream_samples_t0,
                elapsed_s=time.perf_counter() - stream_t0,
            )

        for event in mode.iter(benchmark):
            stream = event.stream

            # Detect stream transition and snap per-stream bookkeeping.
            # 检测流切换，并刷新 per-stream 记账。
            if stream.id != current_stream_id:
                _emit_stream_done()
                current_stream_id = stream.id
                stream_idx += 1
                stream_t0 = time.perf_counter()
                stream_samples_t0 = total_samples

            if stream.id not in per_stream:
                per_stream[stream.id] = self.metric_factory()

            # Lifecycle hooks, in the order the mode told us.
            # 按 mode 指示的顺序触发生命周期钩子。
            if event.should_reset:
                self.method.reset()
            if event.is_domain_boundary and prev_stream is not None:
                self.method.on_domain_change(prev_stream, stream)
            if self.method._last_stream != stream:
                self.method.on_stream_start(stream)
                self.method._last_stream = stream

            preds, n, batch_timing = self._process_batch(
                event.batch, use_cuda, profile)
            if batch_timing is not None:
                adapter_time_s += batch_timing
            total_samples += n
            per_stream[stream.id].update(preds, event.batch.labels)
            aggregate.update(preds, event.batch.labels)
            prev_stream = stream

        # Final stream — the in-loop call only fires on transitions, so
        # we emit one more after the loop ends.
        # 最后一条流 —— 循环里的调用只在"切换时"触发，所以结束后再发一次。
        _emit_stream_done()

        # Efficiency numbers only in profile mode; None otherwise.
        if use_cuda and profile:
            peak_gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            peak_gpu_mem_mb = None
        wall_clock_s = (time.perf_counter() - t_wall_0) if profile else None
        adapter_time = adapter_time_s if profile else None

        return RunOutput(
            per_stream={sid: m.compute() for sid, m in per_stream.items()},
            aggregate=aggregate.compute(),
            wall_clock_s=wall_clock_s,
            adapter_time_s=adapter_time,
            samples=total_samples,
            peak_gpu_mem_mb=peak_gpu_mem_mb,
        )

    def _process_batch(self, batch, use_cuda: bool,
                       profile: bool = True) -> tuple[Any, int, Any]:
        """Run adapter on a preprocessed batch, returning ``(preds, n, timing)``.

        ``timing`` is adapter-only seconds. CUDA runs synchronize before
        and after the adapter call so the timing reflects completed GPU
        work, not just Python enqueue time. Preprocess is excluded so
        the number reflects adapter work, not data-pipeline overhead.

        Chunking: if ``method.max_batch_size`` is smaller than the
        protocol batch, we split ``x`` into sub-batches, call
        ``adapt_and_predict`` on each, and concatenate. This is the
        "method-level cap" knob — gradient-heavy TTA methods can
        coexist with a ``batch_size: 64`` protocol without OOM.

        ----

        在预处理完的 batch 上运行 adapter，返回 ``(preds, n, timing)``。
        ``timing`` 是 adapter 所花的秒数。CUDA 下在 adapter 调用前后同步，
        让计时反映已完成的 GPU 工作，而不是 Python 入队时间。仅 adapter
        调用被计时 —— 预处理不算在内，这样这个数字反映的是 adapter 本身的
        开销，而不是数据管线。

        分块：若 ``method.max_batch_size`` 小于协议 batch，则把 ``x`` 切成子
        batch，分别调 ``adapt_and_predict``，然后拼接。这就是"方法级上限"
        这颗旋钮 —— 让"梯度很重"的 TTA 方法也能和 ``batch_size: 64`` 的协议
        共存而不 OOM。
        """
        x = self.source_model.preprocess(batch.inputs)
        n = x.shape[0] if hasattr(x, "shape") else len(batch.inputs)
        cap = self.method.max_batch_size

        # Performance mode: no per-batch CUDA sync → CUDA pipelines batches
        # asynchronously (faster, higher GPU util); return no timing.
        if not profile:
            if cap is None or n <= cap:
                preds = self.method.adapt_and_predict(x)
            else:
                chunks = [self.method.adapt_and_predict(x[i:i + cap])
                          for i in range(0, n, cap)]
                preds = _concat_predictions(chunks)
            return preds, n, None

        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if cap is None or n <= cap:
            preds = self.method.adapt_and_predict(x)
        else:
            chunks = [self.method.adapt_and_predict(x[i:i + cap])
                      for i in range(0, n, cap)]
            preds = _concat_predictions(chunks)
        if use_cuda:
            torch.cuda.synchronize()
        return preds, n, time.perf_counter() - t0


def _concat_predictions(chunks):
    """Join task-specific Prediction dataclasses along the batch axis.

    Classification & Segmentation stack tensors; Detection concatenates
    per-image lists (since N_i varies per image). If you add a new
    Prediction type, add a branch here — the runner has no other
    concat path.

    ----

    沿 batch 轴拼接分任务的 Prediction。分类 / 分割用 torch.cat 堆张量；
    检测由于每图 N_i 不同，拼的是 list。新增 Prediction 类型时必须在这里
    加一个分支 —— runner 没有别的拼接路径。
    """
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
                   benchmark: ShiftBenchmark, mode: Mode,
                   protocol: ProtocolSpec,
                   metric_factory) -> RunOutput:
    """One-shot convenience entry used by the Library/Framework shells.

    Equivalent to ``OnlineRunner(method, source_model, metric_factory,
    protocol).run(mode, benchmark)`` — exists so callers don't have to
    remember the two-step instantiate-then-run dance.

    ----

    一次性便捷入口，Library/Framework 外层调用使用。等价于
    ``OnlineRunner(method, source_model, metric_factory, protocol)
    .run(mode, benchmark)`` —— 让调用方不必记"先构造再 run"的两步写法。
    """
    return OnlineRunner(method, source_model, metric_factory, protocol
                         ).run(mode, benchmark)
