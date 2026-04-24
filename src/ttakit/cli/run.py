"""`ttakit run` — Level 1 Framework entry: reproduction YAML -> results/*.json."""
from __future__ import annotations

import click

from ..config import load_run_config
from ..orchestrator import run_from_config


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to a reproduction YAML.")
@click.option("--results-dir", default="results", show_default=True)
@click.option("--metric", default=None,
              help="Override metric name (default: task-type default).")
def run_cmd(config_path: str, results_dir: str, metric: str | None) -> None:
    """Run a pinned reproduction config and write one JSON per seed."""
    cfg = load_run_config(config_path)
    paths = run_from_config(cfg, results_dir=results_dir, metric_name=metric)
    for p in paths:
        click.echo(str(p))
