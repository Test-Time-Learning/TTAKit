"""Specs are frozen, hashable descriptions of the five evaluation axes:
source model, benchmark, protocol, pipeline, and stream.

Every run result carries these spec hashes so the leaderboard can group
apples-to-apples comparisons. `task_type` is a first-class axis that
flows through every spec and every plugin registration.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import torch

TaskType = Literal["classification", "detection", "segmentation"]


def _stable_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ specs

@dataclass(frozen=True)
class SourceModelSpec:
    name: str
    hf_repo: str
    revision: str
    framework: Literal["timm", "transformers", "torchvision", "open_clip",
                        "ultralytics", "torchvision_hf", "local"] = "timm"
    task_type: TaskType = "classification"
    arch: Optional[str] = None            # arch name for non-timm loaders
    timm_model_name: Optional[str] = None
    input_size: int = 224
    num_classes: int = 1000
    normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


@dataclass(frozen=True)
class StreamSpec:
    domain: str
    split: str
    config_name: Optional[str] = None
    severity: Optional[int] = None
    seed: int = 0

    @property
    def id(self) -> str:
        sev = f"_sev{self.severity}" if self.severity is not None else ""
        return f"{self.domain}{sev}"


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    hf_repo: str
    revision: str
    task_type: TaskType
    num_classes: int
    class_names: Optional[tuple[str, ...]] = None
    image_column: str = "image"
    label_column: str = "label"
    streams: tuple[StreamSpec, ...] = ()

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


@dataclass(frozen=True)
class ProtocolSpec:
    """Adapter-facing knobs: what the TTA method is allowed to see per step.

    Separate from PipelineSpec (scheduler-facing: what order streams come in,
    when to reset). This split matters because papers conflate the two.
    """
    batch_size: int
    adapt_steps_per_batch: int = 1
    max_batch_size: Optional[int] = None  # chunked to respect adapter limits
    class_prior: Literal["uniform", "dirichlet"] = "uniform"

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


@dataclass(frozen=True)
class PipelineSpec:
    """Scheduler-facing: which streams in what order, and when to reset.

    `type` drives which registered pipeline class builds the schedule.
    `custom_params` lets new pipelines take their own arbitrary config
    without changing this dataclass.
    """
    type: Literal["online", "episodic", "continual", "gradual",
                   "dirichlet", "random_interleave", "temporal_correlated",
                   "custom"] = "online"
    domains: Optional[tuple[str, ...]] = None
    severities: Optional[tuple[int, ...]] = None
    per_domain_samples: Optional[int] = None
    within_domain_order: Literal["fixed_seed", "class_sorted"] = "fixed_seed"
    domain_transition: Literal["abrupt", "gradual"] = "abrupt"
    reset_policy: Literal["never", "per_domain", "per_stream",
                           "every_n"] = "never"
    reset_every_n: Optional[int] = None
    seed: int = 0
    custom_builder: Optional[str] = None
    custom_params: tuple[tuple[str, Any], ...] = ()

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


# ----------------------------------------------------------- predictions

@dataclass
class ClassificationPrediction:
    class_ids: torch.Tensor              # (B,) int64
    logits: Optional[torch.Tensor] = None  # (B, C) float32


@dataclass
class ClassificationLabel:
    class_ids: torch.Tensor              # (B,) int64


@dataclass
class DetectionPrediction:
    boxes: list                          # list[Tensor(N_i, 4)] xyxy
    class_ids: list                      # list[Tensor(N_i,)]
    scores: list                         # list[Tensor(N_i,)]
    masks: Optional[list] = None         # list[Tensor(N_i, H, W)] or None


@dataclass
class DetectionLabel:
    boxes: list                          # list[Tensor(N_i, 4)]
    class_ids: list                      # list[Tensor(N_i,)]
    masks: Optional[list] = None


@dataclass
class SegmentationPrediction:
    class_map: torch.Tensor              # (B, H, W) int64


@dataclass
class SegmentationLabel:
    class_map: torch.Tensor              # (B, H, W) int64; ignore_index=255
