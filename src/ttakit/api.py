"""Library facade: `TTA.wrap(model, adapter=..., task_type=...)` in five lines.

This is the surface the 'I just want to adapt my model' user sees. It
deliberately hides ProtocolSpec/PipelineSpec — you can supply them, but
the defaults get you running in one call.

Framework users bypass this and go through `orchestrator.run_from_config`.
Shared kernel: both end up calling the same `runners.online` loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import torch
from torch import nn

from .adapters.base import TTAMethod
from .benchmarks.local import LocalClassificationBenchmark
from .metrics.base import default_metric_for_task
from .pipelines.base import build_pipeline
from .registry import get_adapter, get_metric
from .runners.online import OnlineRunner
from .source_models.base import SourceModel
from .source_models.local import LocalSourceModel
from .specs import PipelineSpec, ProtocolSpec, TaskType


@dataclass
class EvaluationResult:
    metrics: dict
    per_stream: dict
    wall_clock_s: float
    samples: int

    def __repr__(self) -> str:
        return (f"EvaluationResult(samples={self.samples}, "
                f"metrics={self.metrics}, wall={self.wall_clock_s:.1f}s)")


class TTA:
    """Library facade around a (SourceModel, TTAMethod) pair.

    Instantiate via `TTA.wrap(...)`. Afterwards:
      - `tta.adapt_and_predict(x)`  — one manual step, returns Prediction
      - `tta.evaluate(dataloader)`  — full loop with metric
      - `tta.reset()` / `tta.on_domain_change(old, new)` — lifecycle hooks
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
        x = self.source_model.preprocess(inputs)
        return self.method.adapt_and_predict(x)

    # --------------------------------------------------------- convenience

    def evaluate(self,
                 dataloader: Iterable,
                 num_classes: Optional[int] = None,
                 metric: Optional[str] = None,
                 pipeline: Optional[PipelineSpec] = None,
                 protocol: Optional[ProtocolSpec] = None,
                 class_names: Optional[tuple[str, ...]] = None
                 ) -> EvaluationResult:
        """Run the adapter over an iterable of `(inputs, labels)` pairs."""
        if self.task_type != "classification":
            raise NotImplementedError(
                "Library evaluate() is classification-only in v1. "
                "For det/seg, use the Framework path (orchestrator + YAML)."
            )
        if num_classes is None:
            num_classes = self.source_model.spec.num_classes or 0
            if num_classes == 0:
                raise ValueError(
                    "num_classes could not be inferred; pass num_classes="
                )

        benchmark = LocalClassificationBenchmark(
            iterable=dataloader, num_classes=num_classes,
            class_names=class_names,
        )
        protocol = protocol or ProtocolSpec(batch_size=1)  # iterable drives batch
        pipeline = pipeline or PipelineSpec(type="online")

        metric_cls = (get_metric(metric) if metric
                      else default_metric_for_task(self.task_type))

        def metric_factory():
            return metric_cls(num_classes=num_classes, class_names=class_names)

        runner = OnlineRunner(self.method, self.source_model,
                               metric_factory, protocol)
        output = runner.run(build_pipeline(pipeline), benchmark)
        return EvaluationResult(
            metrics=output.aggregate,
            per_stream=output.per_stream,
            wall_clock_s=output.wall_clock_s,
            samples=output.samples,
        )

    # -------------------------------------------------------- lifecycle

    def reset(self) -> None:
        self.method.reset()

    def on_stream_start(self, stream) -> None:
        self.method.on_stream_start(stream)

    def on_domain_change(self, old, new) -> None:
        self.method.on_domain_change(old, new)


def apply_tta(model: nn.Module, adapter: str = "source",
               task_type: TaskType = "classification",
               config: Optional[dict] = None,
               preprocess: Optional[Callable] = None) -> TTA:
    """Functional alias. `from ttakit import apply_tta`."""
    return TTA.wrap(model=model, adapter=adapter, task_type=task_type,
                     config=config, preprocess=preprocess)
