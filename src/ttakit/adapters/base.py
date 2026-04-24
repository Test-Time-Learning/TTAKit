"""TTAMethod interface. Adapters are stateful across a stream;
the runner calls lifecycle hooks (on_stream_start, on_domain_change, reset)
according to the pipeline + protocol.

`task_type` is a class attribute so the runner can sanity-check that the
adapter subclass actually matches the benchmark. A TENTClassification is
different from a TENTSegmentation; sharing the name 'tent' via registry
`(name, task_type)` key is enough and the class itself must match.
"""
from __future__ import annotations

import abc
from typing import Any, Optional

import torch

from ..source_models.base import SourceModel
from ..specs import StreamSpec, TaskType


class TTAMethod(abc.ABC):
    # Task fingerprint — subclasses MUST set this.
    task_type: TaskType = "classification"

    # Declarative capabilities — used by the runner and leaderboard
    # to flag incompatible (method, protocol) pairs.
    is_online: bool = True
    requires_gradient: bool = False
    requires_source_data: bool = False
    tta_param_selector: str = "none"  # see SourceModel.tta_params

    # Hard cap on batch size. None = no cap. Runner chunks the protocol's
    # batch if adapter's max_batch_size is smaller (e.g. gradient-heavy
    # methods that OOM past some size).
    max_batch_size: Optional[int] = None

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        self.model = model
        self.config = config
        # Runner bookkeeping; do not touch from subclasses.
        self._last_stream: Optional[StreamSpec] = None

    @abc.abstractmethod
    def adapt_and_predict(self, x: torch.Tensor):
        """Return a Prediction dataclass appropriate for `task_type`.

        For classification that's `ClassificationPrediction`. Internal
        adapter state may be mutated.
        """

    def on_stream_start(self, stream: StreamSpec) -> None:
        """Called before the first batch of a new stream."""

    def on_domain_change(self, old: StreamSpec, new: StreamSpec) -> None:
        """Called when a continual pipeline crosses a domain boundary."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Restore adapter state to the pristine (just-loaded) source model."""
