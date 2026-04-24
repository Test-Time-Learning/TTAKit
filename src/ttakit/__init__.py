"""TTA Evaluation Harness — toolkit + framework for test-time adaptation.

Library surface (most users):
    from ttakit import TTA, apply_tta

    tta = TTA.wrap(my_model, adapter="tent", task_type="classification")
    result = tta.evaluate(my_dataloader)

Framework surface (reproductions & leaderboard):
    ttakit run --config configs/reproductions/tent_cifar10c.yaml
"""
from __future__ import annotations

__version__ = "0.0.1"

# Side-effect: register all built-in adapters / benchmarks / loaders /
# metrics / pipelines so string-based config works out of the box.
from . import adapters  # noqa: F401
from . import benchmarks  # noqa: F401
from . import metrics  # noqa: F401
from . import pipelines  # noqa: F401
from . import source_models  # noqa: F401

from .api import TTA, EvaluationResult, apply_tta
from .specs import (
    BenchmarkSpec,
    ClassificationLabel,
    ClassificationPrediction,
    DetectionLabel,
    DetectionPrediction,
    PipelineSpec,
    ProtocolSpec,
    SegmentationLabel,
    SegmentationPrediction,
    SourceModelSpec,
    StreamSpec,
    TaskType,
)

__all__ = [
    "__version__",
    "TTA",
    "EvaluationResult",
    "apply_tta",
    # Specs
    "SourceModelSpec",
    "BenchmarkSpec",
    "ProtocolSpec",
    "PipelineSpec",
    "StreamSpec",
    "TaskType",
    # Predictions / labels
    "ClassificationPrediction",
    "ClassificationLabel",
    "DetectionPrediction",
    "DetectionLabel",
    "SegmentationPrediction",
    "SegmentationLabel",
]
