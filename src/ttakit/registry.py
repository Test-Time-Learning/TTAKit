"""Plugin registry. Five buckets — adapters, benchmarks, source-model
loaders, metrics, modes — all populated by import-time decorators.

Adapters are keyed by `(name, task_type, arch)` so the same method name can
register separate implementations per task (classification / detection /
segmentation) AND per architecture within a task. `arch=None` is the generic
variant (DETR detection, all classification/segmentation); an arch-specific
variant (e.g. `arch="faster_rcnn"`) takes precedence when the source model's
`arch` matches, otherwise lookup falls back to the generic `arch=None` entry.
"""
from __future__ import annotations

from typing import Callable, Optional, Type

from .specs import TaskType

_ADAPTERS: dict[tuple[str, str, Optional[str]], Type] = {}
_BENCHMARKS: dict[str, Type] = {}
_SOURCE_MODEL_LOADERS: dict[str, Callable] = {}
_METRICS: dict[str, Callable] = {}
_MODES: dict[str, Type] = {}


# -------------------------------------------------------------- adapters

def register_adapter(name: str, task_type: TaskType, arch: Optional[str] = None):
    def deco(cls):
        key = (name, task_type, arch)
        if key in _ADAPTERS:
            raise ValueError(f"Adapter {key!r} already registered")
        _ADAPTERS[key] = cls
        return cls
    return deco


def get_adapter(name: str, task_type: TaskType, arch: Optional[str] = None):
    # Prefer the arch-specific variant; fall back to the generic (arch=None) one.
    if arch is not None and (name, task_type, arch) in _ADAPTERS:
        return _ADAPTERS[(name, task_type, arch)]
    key = (name, task_type, None)
    if key not in _ADAPTERS:
        same_name = sorted({tt for (n, tt, _a) in _ADAPTERS if n == name})
        if same_name:
            raise KeyError(
                f"Adapter '{name}' has no '{task_type}' variant. "
                f"Registered task_types for '{name}': {same_name}"
            )
        raise KeyError(
            f"Unknown adapter '{name}'. Known: {sorted({n for (n, _t, _a) in _ADAPTERS})}"
        )
    return _ADAPTERS[key]


def list_adapters() -> list[tuple[str, str, Optional[str]]]:
    return sorted(_ADAPTERS, key=lambda k: (k[0], k[1], k[2] or ""))


# -------------------------------------------------------------- benchmarks

def register_benchmark(name: str):
    def deco(cls):
        if name in _BENCHMARKS:
            raise ValueError(f"Benchmark '{name}' already registered")
        _BENCHMARKS[name] = cls
        return cls
    return deco


def get_benchmark(name: str):
    if name not in _BENCHMARKS:
        raise KeyError(f"Unknown benchmark '{name}'. Known: {sorted(_BENCHMARKS)}")
    return _BENCHMARKS[name]


def list_benchmarks() -> list[str]:
    return sorted(_BENCHMARKS)


# -------------------------------------------------------- source model loaders

def register_source_model_loader(framework: str):
    """Keyed by framework ('timm', 'transformers', 'open_clip', 'local', ...).
    The loader's SourceModelSpec carries task_type; the loader may gate on it.
    """
    def deco(fn):
        if framework in _SOURCE_MODEL_LOADERS:
            raise ValueError(f"Loader for '{framework}' already registered")
        _SOURCE_MODEL_LOADERS[framework] = fn
        return fn
    return deco


def get_source_model_loader(framework: str):
    if framework not in _SOURCE_MODEL_LOADERS:
        raise KeyError(
            f"No loader for framework '{framework}'. "
            f"Known: {sorted(_SOURCE_MODEL_LOADERS)}"
        )
    return _SOURCE_MODEL_LOADERS[framework]


# -------------------------------------------------------------- metrics

def register_metric(name: str):
    def deco(cls):
        if name in _METRICS:
            raise ValueError(f"Metric '{name}' already registered")
        _METRICS[name] = cls
        return cls
    return deco


def get_metric(name: str):
    if name not in _METRICS:
        raise KeyError(f"Unknown metric '{name}'. Known: {sorted(_METRICS)}")
    return _METRICS[name]


def list_metrics() -> list[str]:
    return sorted(_METRICS)


# -------------------------------------------------------------- modes

def register_mode(name: str):
    """Register a protocol-mode driver class by its mode enum value."""
    def deco(cls):
        if name in _MODES and _MODES[name] is not cls:
            raise ValueError(f"Mode '{name}' already registered to a different class")
        _MODES[name] = cls
        return cls
    return deco


def get_mode(name: str):
    if name not in _MODES:
        raise KeyError(f"Unknown mode '{name}'. Known: {sorted(_MODES)}")
    return _MODES[name]


def list_modes() -> list[str]:
    return sorted(_MODES)
