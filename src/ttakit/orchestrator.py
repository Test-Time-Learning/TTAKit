"""Orchestrator — turn a RunConfig into per-seed result JSONs.

Takes a :class:`RunConfig`, seeds the world, instantiates the four
ingredients (source model, benchmark, adapter, mode), drives the runner
once per seed, and writes one result JSON per seed to ``results/``.

Framework-only. Library callers should go through :class:`api.TTA`,
which shares the runner but skips filesystem side-effects and spec
hashing.

----

Orchestrator —— 把 RunConfig 转换成"每个 seed 一份"的结果 JSON。

接收 :class:`RunConfig`，播种随机数，实例化四件组件（source model、
benchmark、adapter、mode），对每个 seed 驱动 runner 一次，写一份结果 JSON
到 ``results/``。

仅 Framework 路径使用。库调用走 :class:`api.TTA` —— 它与本模块共享 runner，
但跳过了文件系统副作用和 spec 哈希。
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .adapters.base import TTAMethod
from .benchmarks.base import load_benchmark
from .config import RunConfig
from .metrics.base import default_metric_for_task
from .modes.base import build_mode
from .registry import get_adapter, get_metric
from .results import RunResult, write_result
from .runners.online import OnlineRunner
from .source_models.base import load_source_model


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch (CPU + all CUDA devices).

    Called once per seed at the top of the main loop. Not enough by
    itself for bitwise determinism (cuDNN autotune, async CUDA) but
    is what every TTA paper actually uses.

    ----

    对 Python / NumPy / PyTorch（CPU + 所有 CUDA 设备）统一播种。每个 seed
    循环最顶端调用一次。做不到位级确定性（cuDNN autotune、异步 CUDA 等都
    有影响），但这是 TTA 论文实际采用的做法。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_from_config(cfg: RunConfig,
                     results_dir: str | Path = "results",
                     metric_name: Optional[str] = None,
                     progress: Optional[Any] = None,
                     run_mode: str = "full",
                     skip_existing: bool = False) -> list[Path]:
    """Run ``cfg`` once per seed; write one JSON per seed.

    ``progress`` is duck-typed — if provided, we call ``on_run_start``,
    ``on_seed_start``, ``on_seed_done``, ``on_run_done`` here and the
    runner calls ``on_stream_done`` from inside its loop. The CLI
    passes a :class:`PrettyProgress`; programmatic callers leave it
    ``None`` for silent execution.

    Returns the list of paths written, in seed order.

    ----

    按 ``cfg`` 跑每个 seed 一次，每个 seed 写一份 JSON。

    ``progress`` 是 duck type —— 传入后，这里会调用 ``on_run_start`` /
    ``on_seed_start`` / ``on_seed_done`` / ``on_run_done``，runner 内部会
    调用 ``on_stream_done``。CLI 传 :class:`PrettyProgress`；程序化调用时留
    ``None`` 即可静默执行。

    返回按 seed 顺序写出的文件路径列表。
    """
    # Pristine source model — loaded once and kept un-mutated. Each seed gets a
    # fresh deepcopy below, so one seed's in-place adaptation (BN affine, IABN
    # swaps, hooks, optimizer-driven weight updates) can never leak into the
    # next seed. This removes the cross-seed STATE CONTAMINATION that otherwise
    # masqueraded as seed variance on the leaderboard.
    pristine_source_model = load_source_model(cfg.source_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pristine_source_model.to(device)

    benchmark = load_benchmark(cfg.benchmark)
    task_type = cfg.benchmark.task_type
    # Guard against YAML typos — e.g. pairing a seg benchmark with a cls
    # source model. Catch it before we start burning GPU time.
    # 防住 YAML 的笔误 —— 比如把分割 benchmark 与分类 source model 配错。
    # 在花 GPU 之前就报错。
    if cfg.source_model.task_type != task_type:
        raise ValueError(
            f"source_model.task_type={cfg.source_model.task_type!r} disagrees "
            f"with benchmark.task_type={task_type!r}"
        )

    metric_cls = (get_metric(metric_name) if metric_name
                   else default_metric_for_task(task_type))

    def metric_factory():
        # One metric instance per stream (and one aggregate). Factory
        # pattern lets the runner spin up fresh computers at will.
        # 每个 stream 一个 metric 实例（+ 一个聚合实例）。工厂模式让 runner
        # 按需新建 metric 计算器。
        return metric_cls(
            num_classes=cfg.benchmark.num_classes,
            class_names=cfg.benchmark.class_names,
        )

    # Built once — mode driver is stateless across seeds, only the
    # per-seed adapter/metric need fresh instances.
    # 构造一次即可 —— mode driver 跨 seed 无状态，只有 adapter/metric 需要
    # 每个 seed 新建实例。
    mode = build_mode(cfg.protocol)

    written: list[Path] = []
    adapter_cls = get_adapter(cfg.adapter, task_type, cfg.source_model.arch)
    try:
        adapter_file = Path(inspect.getfile(adapter_cls))
        adapter_code_hash = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    except (TypeError, OSError):
        adapter_code_hash = "unknown"

    # Build the run plan. Performance: one accuracy-only run per seed (no
    # timing → fast, parallelizable). Efficiency: one timed profile run on
    # seed 0 per spec group. ``run_mode`` selects which to emit.
    if run_mode not in ("full", "performance", "efficiency"):
        raise ValueError(f"run_mode must be full/performance/efficiency, "
                         f"got {run_mode!r}")
    run_plan: list[tuple[int, bool, str]] = []  # (seed, profile, result_kind)
    if run_mode in ("full", "performance"):
        run_plan += [(s, False, "performance") for s in cfg.seeds]
    if run_mode in ("full", "efficiency"):
        run_plan.append(((cfg.seeds[0] if cfg.seeds else 0), True, "efficiency"))

    if progress is not None:
        progress.on_run_start(
            seeds_total=len(run_plan),
            streams_total=len(mode.scheduled_streams(benchmark)),
        )

    results_root = Path(results_dir)
    model_name = cfg.source_model.name
    for seed_idx, (seed, profile, result_kind) in enumerate(run_plan):
        # Idempotent / work-stealing: skip an item whose result file already
        # exists (lets multiple machines churn the same list, and makes
        # restarts cheap). Path mirrors RunResult.filename().
        if skip_existing:
            suffix = "profile" if result_kind == "efficiency" else f"seed{seed}"
            existing = (results_root / cfg.adapter / model_name
                        / cfg.benchmark_id / cfg.protocol_id / f"{suffix}.json")
            if existing.exists():
                written.append(existing)
                continue
        _seed_everything(seed)
        # Fresh, un-adapted model for this seed (Fix: no cross-seed
        # contamination). And tell the benchmark which run seed we're on so its
        # sample-draw RNGs re-sample the stream for genuine seed variance.
        source_model = copy.deepcopy(pristine_source_model)
        benchmark.run_seed = seed
        if torch.cuda.is_available() and profile:
            # Reset peak-memory stats BEFORE building the adapter so the
            # profile's peak_gpu_mem_mb is a clean allocator running-max.
            # Source model is already on GPU and will show up in the peak —
            # that's intentional (it's part of what "running this setup" costs).
            torch.cuda.reset_peak_memory_stats()
        if progress is not None:
            progress.on_seed_start(seed_idx=seed_idx, seed_value=seed)

        method: TTAMethod = adapter_cls(source_model, cfg.adapter_config)
        parameter_stats = _parameter_stats(source_model, method)
        runner = OnlineRunner(method, source_model, metric_factory, cfg.protocol)
        output = runner.run(mode, benchmark, progress=progress, profile=profile)
        result = RunResult.from_run(
            adapter_name=cfg.adapter, adapter_task_type=task_type,
            source_model=cfg.source_model, benchmark=cfg.benchmark,
            protocol=cfg.protocol,
            benchmark_id=cfg.benchmark_id, protocol_id=cfg.protocol_id,
            seed=seed, output=output,
            adapter_config=cfg.adapter_config,
            adapter_code_hash=adapter_code_hash,
            parameters=parameter_stats,
            leaderboard_eligible=True,
            result_kind=result_kind,
        )
        path = write_result(result, results_dir)
        written.append(path)

        if progress is not None:
            progress.on_seed_done(output=output, path=path)

    if progress is not None:
        progress.on_run_done()
    return written


def _parameter_stats(source_model, method: TTAMethod) -> dict:
    """Count model and optimizer parameters after adapter configuration."""
    total_source = sum(param.numel() for param in source_model.parameters())

    optimizer = getattr(method, "optimizer", None)
    optimizer_params = []
    if optimizer is not None:
        seen: set[int] = set()
        for group in getattr(optimizer, "param_groups", ()):
            for param in group.get("params", ()):
                ident = id(param)
                if ident in seen:
                    continue
                seen.add(ident)
                optimizer_params.append(param)

    optimizer_param_count = sum(param.numel() for param in optimizer_params)
    return {
        "source_total": int(total_source),
        "optimizer": int(optimizer_param_count),
    }
