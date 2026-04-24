"""Run-result schema + writer. Every framework run emits one JSON file
under `results/`, pinned by the four-way spec hash so runs at different
commits but identical configs collide on disk (good: we want to know).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from . import __version__
from .runners.online import RunOutput
from .specs import (
    BenchmarkSpec,
    PipelineSpec,
    ProtocolSpec,
    SourceModelSpec,
)


@dataclass
class RunResult:
    ttakit_version: str
    adapter_name: str
    adapter_task_type: str
    source_model: dict
    benchmark: dict
    protocol: dict
    pipeline: dict
    seed: int
    hashes: dict
    metrics_aggregate: dict
    metrics_per_stream: dict
    wall_clock_s: float
    samples: int
    hardware: dict
    leaderboard_eligible: bool
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                  time.gmtime()))

    @classmethod
    def from_run(cls,
                 adapter_name: str, adapter_task_type: str,
                 source_model: SourceModelSpec, benchmark: BenchmarkSpec,
                 protocol: ProtocolSpec, pipeline: PipelineSpec,
                 seed: int,
                 output: RunOutput,
                 leaderboard_eligible: bool = True) -> "RunResult":
        return cls(
            ttakit_version=__version__,
            adapter_name=adapter_name,
            adapter_task_type=adapter_task_type,
            source_model=asdict(source_model),
            benchmark=asdict(benchmark),
            protocol=asdict(protocol),
            pipeline=asdict(pipeline),
            seed=seed,
            hashes={
                "source_model": source_model.hash(),
                "benchmark": benchmark.hash(),
                "protocol": protocol.hash(),
                "pipeline": pipeline.hash(),
            },
            metrics_aggregate=output.aggregate,
            metrics_per_stream=output.per_stream,
            wall_clock_s=output.wall_clock_s,
            samples=output.samples,
            hardware=_hardware_fingerprint(),
            leaderboard_eligible=leaderboard_eligible,
        )

    def filename(self) -> str:
        h = self.hashes
        return (f"{self.adapter_name}__{self.source_model.get('name', 'model')}"
                f"__{self.benchmark.get('name', 'bench')}"
                f"__{h['protocol']}_{h['pipeline']}__seed{self.seed}.json")


def _hardware_fingerprint() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def write_result(result: RunResult, results_dir: str | Path = "results") -> Path:
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    target = path / result.filename()
    with target.open("w") as f:
        json.dump(asdict(result), f, indent=2, default=str)
    return target
