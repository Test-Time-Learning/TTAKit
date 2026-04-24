"""Cross-task adapter building blocks.

Mixins, not inheritance. A task-specific adapter class composes the
pieces it needs; nothing forces a classification adapter to carry BN
state if it doesn't want to.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

import torch
from torch import nn


class BNAdaptMixin:
    """Configure BatchNorm to use *batch* statistics instead of the stored
    running estimates, and snapshot state so reset() can restore.

    Call `_bn_configure(backbone)` in __init__ after optimizer params are
    selected. Call `_bn_snapshot(backbone)` to capture the pristine state;
    call `_bn_restore(backbone)` from reset().
    """
    _bn_pristine_state: dict[str, torch.Tensor]

    def _bn_configure(self, backbone: nn.Module) -> None:
        for m in backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                # Key TENT trick: use batch stats, not running stats.
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

    def _bn_snapshot(self, backbone: nn.Module) -> None:
        self._bn_pristine_state = copy.deepcopy(backbone.state_dict())

    def _bn_restore(self, backbone: nn.Module) -> None:
        backbone.load_state_dict(self._bn_pristine_state, strict=False)


class EntropyMinMixin:
    """Softmax entropy loss, independent of task shape."""

    @staticmethod
    def _softmax_entropy(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Mean per-sample entropy. Accepts any shape; averages over `dim`
        for softmax and over remaining dims for the mean.
        """
        log_probs = torch.log_softmax(logits, dim=dim)
        probs = log_probs.exp()
        return -(probs * log_probs).sum(dim=dim).mean()


class TeacherStudentMixin:
    """EMA teacher maintenance — shared by CoTTA / Mean-Teacher-det / etc.

    Subclasses hold `self.teacher: nn.Module` (deepcopy of backbone) and call
    `_teacher_update(student, decay)` after each step.
    """

    def _teacher_init(self, student: nn.Module) -> nn.Module:
        teacher = copy.deepcopy(student)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
        return teacher

    @staticmethod
    def _teacher_update(teacher: nn.Module, student: nn.Module,
                        decay: float = 0.999) -> None:
        with torch.no_grad():
            for pt, ps in zip(teacher.parameters(), student.parameters()):
                pt.data.mul_(decay).add_(ps.data, alpha=1 - decay)
