"""Plugin registry. Five buckets — adapters, benchmarks, source-model
loaders, metrics, pipelines — all populated by import-time decorators.

Adapters are keyed by `(name, task_type)` so the same method name can
register three separate implementations (classification / detection /
segmentation) from one file.
"""
from __future__ import annotations

from typing import Callable, Type

from .specs import TaskType

_ADAPTERS: dict[tuple[str, str], Type] = {}
_BENCHMARKS: dict[str, Type] = {}
_SOURCE_MODEL_LOADERS: dict[str, Callable] = {}
_METRICS: dict[str, Callable] = {}
_PIPELINES: dict[str, Type] = {}


# -------------------------------------------------------------- adapters

def register_adapter(name: str, task_type: TaskType):
    def deco(cls):
        key = (name, task_type)
        if key in _ADAPTERS:
            raise ValueError(f"Adapter {key!r} already registered")
        _ADAPTERS[key] = cls
        return cls
    return deco


def get_adapter(name: str, task_type: TaskType):
    key = (name, task_type)
    if key not in _ADAPTERS:
        same_name = sorted(tt for (n, tt) in _ADAPTERS if n == name)
        if same_name:
            raise KeyError(
                f"Adapter '{name}' has no '{task_type}' variant. "
                f"Registered task_types for '{name}': {same_name}"
            )
        raise KeyError(
            f"Unknown adapter '{name}'. Known: {sorted({n for (n, _) in _ADAPTERS})}"
        )
    return _ADAPTERS[key]


def list_adapters() -> list[tuple[str, str]]:
    return sorted(_ADAPTERS)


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


# -------------------------------------------------------------- pipelines

def register_pipeline(type_: str):
    def deco(cls):
        if type_ in _PIPELINES:
            raise ValueError(f"Pipeline '{type_}' already registered")
        _PIPELINES[type_] = cls
        return cls
    return deco


def get_pipeline(type_: str):
    if type_ not in _PIPELINES:
        raise KeyError(f"Unknown pipeline '{type_}'. Known: {sorted(_PIPELINES)}")
    return _PIPELINES[type_]


def list_pipelines() -> list[str]:
    return sorted(_PIPELINES)
