"""Library facade: ``TTA.wrap(model, adapter=..., task_type=...)`` in five lines.

This is the surface the "I just want to adapt my model" user sees. It
deliberately hides ProtocolSpec — you can supply it, but the defaults
get you running in one call.

Framework users bypass this and go through ``orchestrator.run_from_config``.
Shared kernel: both end up calling the same ``runners.online`` loop.

----

Library 门面 —— ``TTA.wrap(model, adapter=..., task_type=...)`` 五行起跑。

这是"我只想把我的模型接上 TTA"这类用户看到的 API。刻意隐藏了 ProtocolSpec
—— 你可以显式传入，但默认值能让你一行就跑起来。

Framework 用户不走这里，而是走 ``orchestrator.run_from_config``。但两者共享
同一个内核 —— 最终都会进入 ``runners.online`` 的同一个循环。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import torch
from torch import nn

from .adapters.base import TTAMethod
from .benchmarks.local import LocalClassificationBenchmark
from .metrics.base import default_metric_for_task
from .modes.base import build_mode
from .registry import get_adapter, get_metric
from .runners.online import OnlineRunner
from .source_models.base import SourceModel
from .source_models.local import LocalSourceModel
from .specs import ProtocolSpec, TaskType


@dataclass
class EvaluationResult:
    """Return value of :meth:`TTA.evaluate`.

    Mirrors :class:`runners.online.RunOutput` but in a Library-friendly
    shape (no spec hashes, no leaderboard bookkeeping).

    :meth:`TTA.evaluate` 的返回值。结构与 :class:`runners.online.RunOutput`
    相似，但去掉了 spec hash、leaderboard 相关字段 —— 库场景下用起来更轻。
    """
    # Aggregate metric dict (e.g. {"error": 23.4, "accuracy": 76.6}).
    # 聚合指标字典（如 {"error": 23.4, "accuracy": 76.6}）。
    metrics: dict
    # Per-stream metrics. With a single dataloader this usually has one
    # entry (the Library path synthesizes a single StreamSpec).
    # 按 stream 细分的指标。库场景下单 dataloader 通常只有一项（LocalBenchmark
    # 会合成一个 StreamSpec）。
    per_stream: dict
    # End-to-end wall clock (seconds).
    # 端到端墙钟时间（秒）。
    wall_clock_s: float
    # GPU time inside adapt_and_predict only (CPU fallback uses perf_counter).
    # 仅 adapt_and_predict 内部的 GPU 时间（CPU 回退时用 perf_counter）。
    adapter_time_s: float
    samples: int
    # Peak GPU allocation (MB) during the run; None on CPU.
    # 运行期间 GPU 显存峰值（MB）；CPU 下为 None。
    peak_gpu_mem_mb: Optional[float]

    def __repr__(self) -> str:
        return (f"EvaluationResult(samples={self.samples}, "
                f"metrics={self.metrics}, wall={self.wall_clock_s:.1f}s)")


class TTA:
    """Library facade around a ``(SourceModel, TTAMethod)`` pair.

    Instantiate via :meth:`TTA.wrap`. Afterwards:

      - :meth:`adapt_and_predict` — one manual step, returns Prediction.
      - :meth:`evaluate`          — full loop with a metric.
      - :meth:`reset` / :meth:`on_domain_change` — lifecycle hooks.

    ----

    围绕 ``(SourceModel, TTAMethod)`` 组合的库门面。通过 :meth:`TTA.wrap`
    构造。之后有三类方法：

      - :meth:`adapt_and_predict`：一次手动更新 + 预测，返回 Prediction。
      - :meth:`evaluate`         ：整体评估循环 + 指标。
      - :meth:`reset` / :meth:`on_domain_change`：生命周期钩子。
    """

    def __init__(self, source_model: SourceModel, method: TTAMethod,
                 task_type: TaskType):
        self.source_model = source_model
        self.method = method
        self.task_type = task_type

    # ------------------------------------------------------------ factory

    @classmethod
    def wrap(cls,
             model: nn.Module,
             adapter: str = "source",
             task_type: TaskType = "classification",
             config: Optional[dict] = None,
             preprocess: Optional[Callable[[Any], torch.Tensor]] = None,
             tta_params_fn: Optional[Callable] = None) -> "TTA":
        """Wrap an arbitrary ``nn.Module`` (or pre-built SourceModel).

        Accepts either:

        - A raw ``nn.Module`` (most users) — wrapped in a
          :class:`LocalSourceModel` with the given ``preprocess`` / ``tta_params_fn``.
        - A :class:`SourceModel` instance — used as-is.

        ``adapter`` is the registry key; combined with ``task_type`` it selects
        a concrete :class:`TTAMethod` subclass.

        ----

        将任意 ``nn.Module``（或已构建好的 SourceModel）包装成 TTA 对象。

        支持两种输入：

        - 裸 ``nn.Module``（多数用户）—— 会用提供的 ``preprocess`` /
          ``tta_params_fn`` 包装成 :class:`LocalSourceModel`。
        - 已构造好的 :class:`SourceModel` —— 直接使用。

        ``adapter`` 是注册键，与 ``task_type`` 共同决定要实例化的
        :class:`TTAMethod` 子类。
        """
        if isinstance(model, SourceModel):
            source = model
        else:
            source = LocalSourceModel(
                module=model, task_type=task_type,
                preprocess=preprocess, tta_params_fn=tta_params_fn,
            )
        adapter_cls = get_adapter(adapter, task_type)
        method = adapter_cls(source, config or {})
        return cls(source, method, task_type)

    # -------------------------------------------------------- single-batch

    def adapt_and_predict(self, inputs: Any):
        """Run one adapt+predict step on a single batch.

        ``inputs`` is whatever your ``preprocess`` callable accepts (typically
        a tensor or a list of PIL images). Returns a task-typed Prediction
        dataclass (e.g. :class:`ClassificationPrediction`).

        ----

        对单个 batch 做一次 adapt + predict。``inputs`` 是 ``preprocess`` 接受
        的任何形式（通常是张量或 PIL 图像列表）。返回对应任务类型的
        Prediction dataclass（例如 :class:`ClassificationPrediction`）。
        """
        x = self.source_model.preprocess(inputs)
        return self.method.adapt_and_predict(x)

    # --------------------------------------------------------- convenience

    def evaluate(self,
                 dataloader: Iterable,
                 num_classes: Optional[int] = None,
                 metric: Optional[str] = None,
                 protocol: Optional[ProtocolSpec] = None,
                 class_names: Optional[tuple[str, ...]] = None
                 ) -> EvaluationResult:
        """Run the adapter over an iterable of ``(inputs, labels)`` pairs.

        Library-only convenience: builds a transient :class:`LocalClassificationBenchmark`,
        picks a default metric, drives the same :class:`OnlineRunner` the
        Framework path uses. Classification-only in v1 — detection and
        segmentation must go through the Framework path.

        ----

        对 ``(inputs, labels)`` 可迭代对象跑一遍 adapter。Library 专用便捷入口：
        内部会构造一个临时 :class:`LocalClassificationBenchmark`、挑一个默认
        指标、然后驱动与 Framework 路径同一套 :class:`OnlineRunner`。v1 仅支持
        分类；检测和分割需要走 Framework 路径。
        """
        if self.task_type != "classification":
            raise NotImplementedError(
                "Library evaluate() is classification-only in v1. "
                "For det/seg, use the Framework path (orchestrator + YAML)."
            )
        if num_classes is None:
            # Try to infer from the source model; error clearly if we can't.
            # 先尝试从 source model 推断；推不出时报清晰错误。
            num_classes = self.source_model.spec.num_classes or 0
            if num_classes == 0:
                raise ValueError(
                    "num_classes could not be inferred; pass num_classes="
                )

        benchmark = LocalClassificationBenchmark(
            iterable=dataloader, num_classes=num_classes,
            class_names=class_names,
        )
        # Default protocol: batch_size=1 means "take whatever the iterable
        # yields as one batch" — the local benchmark already batched it.
        # 默认协议：batch_size=1 表示"可迭代对象给我什么就当一个 batch"——
        # LocalBenchmark 已经在可迭代对象那层批好了。
        protocol = protocol or ProtocolSpec(batch_size=1)

        metric_cls = (get_metric(metric) if metric
                      else default_metric_for_task(self.task_type))

        def metric_factory():
            return metric_cls(num_classes=num_classes, class_names=class_names)

        runner = OnlineRunner(self.method, self.source_model,
                               metric_factory, protocol)
        output = runner.run(build_mode(protocol), benchmark)
        return EvaluationResult(
            metrics=output.aggregate,
            per_stream=output.per_stream,
            wall_clock_s=output.wall_clock_s,
            adapter_time_s=output.adapter_time_s,
            samples=output.samples,
            peak_gpu_mem_mb=output.peak_gpu_mem_mb,
        )

    # -------------------------------------------------------- lifecycle

    def reset(self) -> None:
        """Restore the adapter to its pristine state.

        Use between independent streams when you want memoryless evaluation
        (e.g. sweeping over corruption types).

        把 adapter 恢复到最初状态。在独立流之间评估（如扫过多种腐化类型）
        时调用，保证每条流互不影响。
        """
        self.method.reset()

    def on_stream_start(self, stream) -> None:
        """Signal the adapter that a new stream just started.

        Most adapters ignore this; some (CoTTA, SAR) use it.

        告诉 adapter 新 stream 开始了。大多 adapter 忽略；CoTTA / SAR 等会用。
        """
        self.method.on_stream_start(stream)

    def on_domain_change(self, old, new) -> None:
        """Signal a continual-mode domain boundary without resetting state.

        标记 continual 模式下跨 domain 的边界，但不重置状态。
        """
        self.method.on_domain_change(old, new)


def apply_tta(model: nn.Module, adapter: str = "source",
               task_type: TaskType = "classification",
               config: Optional[dict] = None,
               preprocess: Optional[Callable] = None) -> TTA:
    """Functional alias — ``from ttakit import apply_tta``.

    Equivalent to :meth:`TTA.wrap` with the same args. Some users prefer
    the function-call aesthetic; both paths produce an identical object.

    ----

    函数式别名 —— ``from ttakit import apply_tta``。与 :meth:`TTA.wrap` 参数
    完全一致。有些用户更喜欢函数调用的写法，两条路径产出完全一样的对象。
    """
    return TTA.wrap(model=model, adapter=adapter, task_type=task_type,
                     config=config, preprocess=preprocess)
