"""`ttakit` CLI entry point."""
from __future__ import annotations

import click

from . import merge, quick_try, run


@click.group()
@click.version_option()
def cli() -> None:
    """TTA Evaluation Harness."""


cli.add_command(run.run_cmd, name="run")
cli.add_command(quick_try.quick_try_cmd, name="quick-try")
cli.add_command(merge.merge_cmd, name="merge")


if __name__ == "__main__":
    cli()
