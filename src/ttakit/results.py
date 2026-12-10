"""Run-result schema + writer.

Every Framework run emits one JSON file under ``results/``, named by
the adapter + source-model + benchmark name + protocol hash + seed.
Runs at different commits but identical specs collide on disk — which
is exactly what we want: the same spec should produce the same result
file regardless of where in history it was invoked.

----

运行结果的 schema + 写盘器。

每次 Framework 运行会在 ``results/`` 下生成一个 JSON，文件名由 adapter +
source-model + benchmark 名 + protocol hash + seed 组成。即使是在不同 git
commit 跑出来的，只要 spec 相同，两次运行的文件名就一致 —— 这是我们期望
的：相同的 spec 无论何时跑都应产出同名结果文件。
"""
from __future__ import annotations

import json
import os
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
    ProtocolSpec,
    SourceModelSpec,
)


@dataclass
class RunResult:
    """Leaderboard-eligible record of one ``(spec, seed)`` evaluation.

    Serialized as-is (via :func:`dataclasses.asdict`) into a JSON file
    whose name encodes the spec hashes and seed. Consumers (the
    leaderboard site, :func:`cli.merge.merge_cmd`) read this schema.

    ----

    一次 ``(spec, seed)`` 评估的 leaderboard 记录。通过
    :func:`dataclasses.asdict` 直接序列化为 JSON；文件名里编码了 spec hash
    和 seed。消费方（leaderboard 站点、:func:`cli.merge.merge_cmd`）按这个
    schema 读取。
    """
    ttakit_version: str
    adapter_name: str
    adapter_task_type: str
    # "performance" — one per seed, accuracy only (no timing); the per-batch
    # CUDA syncs are skipped so these runs are fast and parallelizable.
    # "efficiency" — one per (spec) group, seed 0, carries the timing/memory
    # `compute` + `hardware` block (and accuracy too, as a sanity check).
    result_kind: str
    # Specs stored as dicts (not dataclasses) so the JSON round-trips
    # cleanly even if the dataclass definitions change in future versions.
    # Specs 存为 dict 而不是 dataclass，这样即使未来 dataclass 定义变了，
    # JSON 也能干净地双向序列化。
    source_model: dict
    benchmark: dict
    # Human-readable benchmark / protocol identifiers (leaf YAML
    # basenames, e.g. ``cifar10_c`` / ``online_batch64``). Used by
    # :meth:`filename` to compose the on-disk name. ``inline`` when the
    # sub-config came in as a dict instead of a path.
    # benchmark / protocol 的可读 ID（叶子 YAML 文件名，如 ``cifar10_c`` /
    # ``online_batch64``），用于 :meth:`filename` 拼磁盘文件名；子配置以 dict
    # 内联时为 ``inline``。
    benchmark_id: str
    protocol_id: str
    adapter_config: dict
    protocol: dict
    seed: int
    # Precomputed spec hashes — these are what the leaderboard matches
    # on. Duplicated from the nested specs for grep-ability.
    # 预先算好的 spec hash —— leaderboard 按这些字段匹配。与嵌套 spec 里的
    # 内容重复，单独列出方便直接 grep。
    hashes: dict
    metrics_aggregate: dict
    metrics_per_stream: dict
    parameters: dict
    # Resource-use block. See :func:`_build_compute` for field
    # semantics. ``wall_clock_s`` and ``adapter_time_s`` have ~few-%
    # run-to-run noise (CPU freq, thermal, cuDNN autotune);
    # ``peak_gpu_mem_mb`` is stable across runs at a fixed seed.
    #
    # 资源消耗块。各字段语义见 :func:`_build_compute`。``wall_clock_s`` 和
    # ``adapter_time_s`` 有几个百分点的跨次噪声（CPU 频率、温度、cuDNN
    # autotune）；``peak_gpu_mem_mb`` 在固定 seed 下跨次稳定。
    # ``None`` (and dropped from the JSON entirely) in performance files;
    # populated only in the efficiency/profile file.
    compute: Optional[dict]
    samples: int
    hardware: Optional[dict]
    leaderboard_eligible: bool
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                  time.gmtime()))

    @classmethod
    def from_run(cls,
                 adapter_name: str, adapter_task_type: str,
                 source_model: SourceModelSpec, benchmark: BenchmarkSpec,
                 protocol: ProtocolSpec,
                 benchmark_id: str, protocol_id: str,
                 seed: int,
                 output: RunOutput,
                 adapter_config: Optional[dict] = None,
                 adapter_code_hash: Optional[str] = None,
                 parameters: Optional[dict] = None,
                 leaderboard_eligible: bool = True,
                 result_kind: str = "performance") -> "RunResult":
        """Pack a runner's :class:`RunOutput` + specs + seed into one record.

        Call site: the orchestrator, once per seed.

        把 runner 的 :class:`RunOutput` + specs + seed 打包成一条记录。调用
        点：orchestrator，每个 seed 一次。
        """
        is_efficiency = result_kind == "efficiency"
        return cls(
            ttakit_version=__version__,
            adapter_name=adapter_name,
            adapter_task_type=adapter_task_type,
            result_kind=result_kind,
            source_model=asdict(source_model),
            benchmark=asdict(benchmark),
            benchmark_id=benchmark_id,
            protocol_id=protocol_id,
            adapter_config=dict(adapter_config or {}),
            protocol=asdict(protocol),
            seed=seed,
            hashes={
                "source_model": source_model.hash(),
                "benchmark": benchmark.hash(),
                "protocol": protocol.hash(),
                "adapter_code": adapter_code_hash or "unknown",
            },
            metrics_aggregate=output.aggregate,
            metrics_per_stream=output.per_stream,
            parameters=dict(parameters or {}),
            # Efficiency block only in the profile file; dropped from JSON in
            # performance files (see write_result).
            compute=_build_compute(output) if is_efficiency else None,
            samples=output.samples,
            hardware=_hardware_fingerprint() if is_efficiency else None,
            leaderboard_eligible=leaderboard_eligible,
        )

    def filename(self) -> str:
        """Deterministic result path, organized into a directory hierarchy:
        ``{adapter}/{model}/{benchmark_id}/{protocol_id}/{suffix}.json``
        where ``{suffix}`` is ``seed{N}`` (performance) or ``profile``
        (efficiency).

        Two runs sharing every field land on the same file (and overwrite).
        That's a feature — re-running a spec should produce the same
        artifact, not accumulate duplicates. Identity comes from human-readable
        IDs (leaf YAML basenames); the JSON still carries the three spec hashes
        for leaderboard joins.

        ----

        确定性结果路径，按目录分层组织：
        ``{adapter}/{model}/{benchmark_id}/{protocol_id}/{suffix}.json``，
        其中 ``{suffix}`` 为 ``seed{N}``（性能）或 ``profile``（效率）。
        同 spec 重跑覆盖同一文件；三个 spec hash 在 JSON 内供 join。
        """
        suffix = ("profile" if self.result_kind == "efficiency"
                  else f"seed{self.seed}")
        return (f"{self.adapter_name}/{self.source_model.get('name', 'model')}"
                f"/{self.benchmark_id}/{self.protocol_id}/{suffix}.json")


def _build_compute(output: RunOutput) -> dict:
    """Pack the runner's resource-use numbers into one leaderboard block.

    Derives ``samples_per_sec`` from ``samples / wall_clock_s`` (None
    when wall_clock_s is 0, which shouldn't happen in practice but we
    guard for it anyway).

    ----

    把 runner 的资源消耗数字打包成一个块。``samples_per_sec`` 由
    ``samples / wall_clock_s`` 推导而来（当 wall_clock_s 为 0 时为 None；
    理论上不会出现，但保险起见判一下）。
    """
    samples_per_sec = (output.samples / output.wall_clock_s
                        if output.wall_clock_s > 0 else None)
    return {
        "wall_clock_s": output.wall_clock_s,
        "adapter_time_s": output.adapter_time_s,
        "samples": output.samples,
        "samples_per_sec": samples_per_sec,
        "peak_gpu_mem_mb": output.peak_gpu_mem_mb,
    }


def _hardware_fingerprint() -> dict:
    """Best-effort hardware description.

    Not part of the hash — the leaderboard accepts results from
    different GPUs with the same spec. Stamped for reproducibility
    debugging only.

    ----

    尽力而为的硬件信息。不参与 hash —— leaderboard 接受同 spec 但不同 GPU
    的结果。只用于复现性 debug 时做参考。
    """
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
    """Serialize ``result`` to ``results_dir/{result.filename()}``.

    Creates ``results_dir`` if it doesn't exist. Uses ``default=str`` in
    ``json.dump`` so any stray non-JSON-native value (Path, etc.) is
    stringified rather than raising.

    ----

    把 ``result`` 序列化到 ``results_dir/{result.filename()}``。目录不存在则
    创建。``json.dump`` 用 ``default=str`` 兜底任何非 JSON 原生类型（如
    Path），遇到时字符串化而不是抛错。
    """
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    payload = asdict(result)
    # Performance files carry no efficiency block — drop the keys entirely
    # (rather than leaving nulls) so the schema is clean per result_kind.
    for k in ("compute", "hardware"):
        if payload.get(k) is None:
            payload.pop(k, None)
    target = path / result.filename()
    target.parent.mkdir(parents=True, exist_ok=True)  # adapter/model/bench/proto/
    tmp = target.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, target)  # atomic on POSIX
    return target
