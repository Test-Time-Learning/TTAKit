"""`ttakit run` — Level 1 Framework entry: reproduction YAML -> results/*.json."""
from __future__ import annotations

from dataclasses import replace

import click

from ..config import load_run_config
from ..orchestrator import run_from_config
from ..progress import PrettyProgress


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to a reproduction YAML.")
@click.option("--results-dir", default="results", show_default=True)
@click.option("--metric", default=None,
              help="Override metric name (default: task-type default).")
@click.option("--severity", "severity_values", multiple=True,
              type=click.IntRange(1, 5),
              help="Override protocol severities. Repeat for multiple values.")
@click.option("--all-severities", is_flag=True,
              help="Clear any protocol severity filter.")
@click.option("--seeds", "seed_values", multiple=True, type=int,
              help="Override config seeds. Repeat for multiple seeds (e.g. --seeds 0 --seeds 1).")
@click.option("--quiet", is_flag=True,
              help="Suppress per-stream progress (still prints save paths).")
@click.option("--perf-only", is_flag=True,
              help="Performance only: one accuracy file per seed, no timing "
                   "(skips per-batch CUDA sync → faster, parallelizable).")
@click.option("--profile-only", is_flag=True,
              help="Efficiency only: one timed profile file (seed 0). Run this "
                   "alone on an exclusive GPU for accurate timing.")
@click.option("--skip-existing", is_flag=True,
              help="Skip any (seed/profile) whose result JSON already exists "
                   "(idempotent restarts; lets several GPUs share one work list).")
@click.option("--source-model", "source_model_path", default=None,
              type=click.Path(exists=True),
              help="Override the config's source_model with this YAML "
                   "(model-axis runs: same method/benchmark/protocol, new model).")
def run_cmd(config_path: str, results_dir: str,
             metric: str | None, severity_values: tuple[int, ...],
             all_severities: bool, seed_values: tuple[int, ...], quiet: bool,
             perf_only: bool, profile_only: bool, skip_existing: bool,
             source_model_path: str | None) -> None:
    """Run a pinned reproduction config.

    Default (``full``): one performance JSON per seed + one efficiency
    (profile) JSON. Use ``--perf-only`` / ``--profile-only`` to split the two
    so performance can be parallelized and efficiency measured in isolation.
    """
    if perf_only and profile_only:
        raise click.UsageError("Use either --perf-only or --profile-only, not both.")
    run_mode = ("performance" if perf_only
                else "efficiency" if profile_only else "full")
    cfg = load_run_config(config_path)
    if source_model_path:
        import yaml
        from ..config import load_source_model_spec
        with open(source_model_path) as f:
            cfg = replace(cfg, source_model=load_source_model_spec(yaml.safe_load(f)))
    if all_severities and severity_values:
        raise click.UsageError("Use either --severity or --all-severities, not both.")
    if all_severities:
        cfg = replace(cfg, protocol=replace(cfg.protocol, severities=None))
    elif severity_values:
        cfg = replace(
            cfg,
            protocol=replace(cfg.protocol, severities=tuple(severity_values)),
        )
    if seed_values:
        cfg = replace(cfg, seeds=tuple(seed_values))
    progress = None if quiet else PrettyProgress(
        adapter_name=cfg.adapter,
        source_name=cfg.source_model.name,
        benchmark_name=cfg.benchmark.name,
    )
    paths = run_from_config(cfg, results_dir=results_dir,
                             metric_name=metric, progress=progress,
                             run_mode=run_mode, skip_existing=skip_existing)
    if quiet:
        for p in paths:
            click.echo(str(p))
