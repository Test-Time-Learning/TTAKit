"""YAML config loader. Merges a reproduction YAML with the user's
`~/.config/ttakit/user.yaml` and `TTAKIT_HF_ORG` env var so the public
reproductions can refer to `{hf_org}` placeholders.

A reproduction YAML looks like:

    source_model: configs/source_models/rn50_bn_in1k.yaml
    benchmark:    configs/benchmarks/cifar10_c.yaml
    adapter:      configs/adapters/tent.yaml
    protocol:     configs/protocols/batch64_1step.yaml
    pipeline:     configs/pipelines/online_single.yaml

Each referenced file is a flat dict of kwargs for the matching spec.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from .specs import (
    BenchmarkSpec,
    PipelineSpec,
    ProtocolSpec,
    SourceModelSpec,
    StreamSpec,
)


DEFAULT_USER_CONFIG = Path.home() / ".config" / "ttakit" / "user.yaml"


def _load_yaml(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def _substitute(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, str):
        out = obj
        for k, v in mapping.items():
            out = out.replace("{" + k + "}", v)
        return out
    if isinstance(obj, dict):
        return {k: _substitute(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, mapping) for v in obj]
    return obj


def _resolve_mapping(user_yaml: Optional[Path] = None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    path = user_yaml or DEFAULT_USER_CONFIG
    if path.exists():
        mapping.update({k: str(v) for k, v in _load_yaml(path).items()})
    if os.environ.get("TTAKIT_HF_ORG"):
        mapping["hf_org"] = os.environ["TTAKIT_HF_ORG"]
    mapping.setdefault("hf_org", "LOCAL_DEV")
    return mapping


# ---------------------------------------------------------------- specs

def _streams_from_list(lst) -> tuple[StreamSpec, ...]:
    return tuple(StreamSpec(**item) for item in (lst or ()))


def load_source_model_spec(raw: dict) -> SourceModelSpec:
    raw = dict(raw)
    for k in ("normalization_mean", "normalization_std"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])
    return SourceModelSpec(**raw)


def load_benchmark_spec(raw: dict) -> BenchmarkSpec:
    raw = dict(raw)
    raw["streams"] = _streams_from_list(raw.get("streams"))
    if "class_names" in raw and isinstance(raw["class_names"], list):
        raw["class_names"] = tuple(raw["class_names"])
    return BenchmarkSpec(**raw)


def load_protocol_spec(raw: dict) -> ProtocolSpec:
    return ProtocolSpec(**raw)


def load_pipeline_spec(raw: dict) -> PipelineSpec:
    raw = dict(raw)
    for k in ("domains", "severities"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])
    if "custom_params" in raw and isinstance(raw["custom_params"], dict):
        raw["custom_params"] = tuple(raw["custom_params"].items())
    return PipelineSpec(**raw)


# ------------------------------------------------------------- top-level

@dataclass
class RunConfig:
    source_model: SourceModelSpec
    benchmark: BenchmarkSpec
    protocol: ProtocolSpec
    pipeline: PipelineSpec
    adapter: str
    adapter_config: dict
    seeds: tuple[int, ...]


def _resolve(path_or_inline: Any, base: Path, mapping: dict[str, str]) -> dict:
    if isinstance(path_or_inline, dict):
        return _substitute(path_or_inline, mapping)
    p = Path(path_or_inline)
    if not p.is_absolute():
        p = base / p
    return _substitute(_load_yaml(p), mapping)


def load_run_config(path: str | Path,
                     user_yaml: Optional[Path] = None) -> RunConfig:
    path = Path(path).resolve()
    base = path.parent.parent if path.parent.name else path.parent
    mapping = _resolve_mapping(user_yaml)
    raw = _substitute(_load_yaml(path), mapping)

    # All refs are resolved relative to the repo root (the parent of the
    # reproductions/ directory by convention).
    root = path
    for _ in range(4):
        if (root.parent / "configs").exists():
            root = root.parent
            break
        root = root.parent

    adapter_raw = _resolve(raw["adapter"], root, mapping)
    return RunConfig(
        source_model=load_source_model_spec(_resolve(raw["source_model"], root, mapping)),
        benchmark=load_benchmark_spec(_resolve(raw["benchmark"], root, mapping)),
        protocol=load_protocol_spec(_resolve(raw["protocol"], root, mapping)),
        pipeline=load_pipeline_spec(_resolve(raw["pipeline"], root, mapping)),
        adapter=adapter_raw["name"],
        adapter_config={k: v for k, v in adapter_raw.items() if k != "name"},
        seeds=tuple(raw.get("seeds", [0])),
    )
