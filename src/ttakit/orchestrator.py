"""Orchestrator: takes a RunConfig, sets seeds, instantiates the pieces,
drives the runner, writes a RunResult per seed.

Framework-only. Library callers should go through `api.TTA`.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .adapters.base import TTAMethod
from .benchmarks.base import load_benchmark
from .config import RunConfig
from .metrics.base import default_metric_for_task
from .pipelines.base import build_pipeline
from .registry import get_adapter, get_metric
from .results import RunResult, write_result
from .runners.online import OnlineRunner
from .source_models.base import load_source_model


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_from_config(cfg: RunConfig,
                     results_dir: str | Path = "results",
                     metric_name: Optional[str] = None) -> list[Path]:
    """Run cfg once per seed; write one JSON per seed. Returns the paths."""
    source_model = load_source_model(cfg.source_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_model.to(device)

    benchmark = load_benchmark(cfg.benchmark)
    task_type = cfg.benchmark.task_type
    if cfg.source_model.task_type != task_type:
        raise ValueError(
            f"source_model.task_type={cfg.source_model.task_type!r} disagrees "
            f"with benchmark.task_type={task_type!r}"
        )

    metric_cls = (get_metric(metric_name) if metric_name
                   else default_metric_for_task(task_type))

    def metric_factory():
        return metric_cls(
            num_classes=cfg.benchmark.num_classes,
            class_names=cfg.benchmark.class_names,
        )

    pipeline = build_pipeline(cfg.pipeline)

    written: list[Path] = []
    adapter_cls = get_adapter(cfg.adapter, task_type)

    for seed in cfg.seeds:
        _seed_everything(seed)
        method: TTAMethod = adapter_cls(source_model, cfg.adapter_config)
        runner = OnlineRunner(method, source_model, metric_factory, cfg.protocol)
        output = runner.run(pipeline, benchmark)
        result = RunResult.from_run(
            adapter_name=cfg.adapter, adapter_task_type=task_type,
            source_model=cfg.source_model, benchmark=cfg.benchmark,
            protocol=cfg.protocol, pipeline=cfg.pipeline,
            seed=seed, output=output,
            leaderboard_eligible=True,
        )
        written.append(write_result(result, results_dir))
    return written
