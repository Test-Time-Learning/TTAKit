"""Source model abstraction. Every TTA method consumes a SourceModel;
the harness pins it by (hf_repo, revision) so that method-to-method
comparisons share the exact same starting point.

`forward` returns `Any` because detection/segmentation heads emit structured
outputs rather than logits. Task-specific adapters know how to consume the
shape that their matching loader produces.
"""
from __future__ import annotations

import abc
from typing import Any, Iterator

import torch
from torch import nn

from ..specs import SourceModelSpec


class SourceModel(abc.ABC, nn.Module):
    spec: SourceModelSpec

    def __init__(self, spec: SourceModelSpec):
        super().__init__()
        self.spec = spec

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> Any:
        """Forward raw inputs. Shape of the return value is task-specific:
          - classification : (B, num_classes) logits
          - detection      : loader-defined structured output
          - segmentation   : (B, num_classes, H, W) logits
        """

    @abc.abstractmethod
    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        """Raw inputs → batched model-ready tensor on the model's device.

        `raw_inputs` is whatever the benchmark yields in `Batch.inputs`.
        For v1 this is typically a list[PIL.Image] or already a Tensor, but
        loaders are free to accept other modalities.
        """

    @abc.abstractmethod
    def tta_params(self, selector: str) -> Iterator[nn.Parameter]:
        """Return the subset of parameters a TTA method is allowed to update.

        Selectors are harness-standardized:
          - 'none'       : no params (Source baseline)
          - 'bn_affine'  : BatchNorm/LayerNorm/GroupNorm weight+bias only
          - 'bn_all'     : BN running stats + affine (materialized elsewhere)
          - 'all'        : every parameter
          - 'prompt'     : prompt/prefix tokens only (prompt-tuning TTA)
        """


def load_source_model(spec: SourceModelSpec) -> SourceModel:
    """Dispatch to the registered loader for the spec's framework."""
    from ..registry import get_source_model_loader
    loader = get_source_model_loader(spec.framework)
    return loader(spec)
