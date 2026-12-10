"""Pretty CLI progress for `ttakit run`.

Stream-level progress lines while each seed runs, a one-line aggregate
(+ save-path) when each seed finishes, and a cross-seed summary block
when the run ends. Library callers (e.g. `TTA.wrap().evaluate()`) get
no output — orchestrator only invokes this if a progress object is
passed in, and the CLI is the only place that does.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

import click


class PrettyProgress:
    """Stateful printer wired into the orchestrator + runner loop.

    Callbacks (in order):
      - `on_run_start(seeds_total, streams_total)`
      - for each seed: `on_seed_start(seed_idx, seed_value)`
          - repeated: `on_stream_done(stream_idx, stream, metrics,
                                       samples, elapsed_s)`
          - `on_seed_done(output, result, path)`
      - `on_run_done()` — draws the cross-seed summary if `n > 1`.
    """

    # Column widths tuned for CIFAR-C-style names (longest = 22 chars).
    NAME_W = 22

    def __init__(self,
                 adapter_name: str,
                 source_name: str,
                 benchmark_name: str) -> None:
        self.adapter_name = adapter_name
        self.source_name = source_name
        self.benchmark_name = benchmark_name
        self.seeds_total = 0
        self.streams_total = 0
        self._current_seed_idx = 0
        self._seed_records: list[dict] = []

    # ------------------------------------------------------- lifecycle

    def on_run_start(self, seeds_total: int, streams_total: int) -> None:
        self.seeds_total = seeds_total
        self.streams_total = streams_total
        title = (click.style("▶ ", fg="cyan", bold=True)
                 + click.style(self.adapter_name, bold=True)
                 + click.style(" on ", dim=True)
                 + click.style(self.source_name, bold=True))
        # fg=white+dim combined turns near-invisible on many terminals;
        # use a plain cyan here so the scale of the run still reads clearly.
        sub = click.style(
            f"{seeds_total} seeds × {streams_total} streams",
            fg="cyan",
        )
        click.echo()
        click.echo(f"  {title}  {click.style('·', dim=True)}  {sub}")
        click.echo()

    def on_seed_start(self, seed_idx: int, seed_value: int) -> None:
        self._current_seed_idx = seed_idx

    def on_stream_done(self,
                        stream_idx: int,
                        stream: Any,
                        metrics: dict,
                        samples: int,
                        elapsed_s: float) -> None:
        prefix = self._seed_prefix()
        name = f"{stream.domain}_sev{stream.severity}"
        err = metrics.get("error", 0.0)
        sps = samples / elapsed_s if elapsed_s > 0 else 0.0
        dim_dot = click.style("·", dim=True)
        click.echo(
            f"  {prefix} {dim_dot} {name:<{self.NAME_W}}  "
            f"err {err:>5.2f}%   "
            f"{elapsed_s:>5.1f}s   "
            f"{sps:>5.0f} smp/s"
        )

    def on_seed_done(self,
                      output: Any,
                      path: Path) -> None:
        prefix = self._seed_prefix()
        check = click.style("✓", fg="green", bold=True)
        agg = output.aggregate
        err = agg.get("error", 0.0)
        peak_mb = output.peak_gpu_mem_mb
        peak_str = f"{peak_mb:.0f} MB" if peak_mb is not None else "—"
        sps = (output.samples / output.wall_clock_s
               if output.wall_clock_s > 0 else 0.0)

        # 1) aggregate headline — bold label + bright err, to stand out
        #    from the dim stream rows above.
        label = click.style(f"{'aggregate':<{self.NAME_W}}", bold=True)
        err_str = click.style(f"error {err:>5.2f}%", fg="cyan", bold=True)
        click.echo(f"  {prefix} {check} {label}  {err_str}")
        # 2) compute detail — labels dim, numbers bold+yellow so the
        #    resource costs pop alongside the cyan error headline.
        def _num(s: str) -> str:
            return click.style(s, fg="yellow", bold=True)

        dot = click.style("·", dim=True)
        detail = (
            click.style("wall ", dim=True) + _num(f"{output.wall_clock_s:.1f}s")
            + f"  {dot} " + click.style("adapter ", dim=True)
            + _num(f"{output.adapter_time_s:.1f}s")
            + f"  {dot} " + click.style("peak ", dim=True) + _num(peak_str)
            + f"  {dot} " + _num(f"{sps:.0f}")
            + click.style(" smp/s", dim=True)
        )
        click.echo(f"            {detail}")
        # 3) save path
        arrow = click.style("saved →", fg="green")
        click.echo(f"            {arrow} {path}")
        click.echo()

        # Record for cross-seed aggregation
        self._seed_records.append({
            "error": err, "accuracy": agg.get("accuracy", 0.0),
            "wall_clock_s": output.wall_clock_s,
            "adapter_time_s": output.adapter_time_s,
            "peak_gpu_mem_mb": peak_mb,
            "samples_per_sec": sps,
        })

    def on_run_done(self) -> None:
        if len(self._seed_records) <= 1:
            return
        self._draw_summary()

    # ---------------------------------------------------------- helpers

    def _seed_prefix(self) -> str:
        w = len(str(self.seeds_total))
        plain = f"seed {self._current_seed_idx + 1:>{w}d}/{self.seeds_total}"
        return click.style(plain, fg="cyan")

    def _draw_summary(self) -> None:
        n = len(self._seed_records)
        records = self._seed_records

        def mstd(vals: list[float]) -> tuple[float, float, float, float]:
            m = statistics.fmean(vals)
            s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            return m, s, min(vals), max(vals)

        errs = [r["error"] for r in records]
        accs = [r["accuracy"] for r in records]
        walls = [r["wall_clock_s"] for r in records]
        adapts = [r["adapter_time_s"] for r in records]
        spss = [r["samples_per_sec"] for r in records]
        peaks = [r["peak_gpu_mem_mb"] for r in records
                 if r["peak_gpu_mem_mb"] is not None]

        em, es, emin, emax = mstd(errs)
        am, as_, _, _ = mstd(accs)
        wm, ws, _, _ = mstd(walls)
        adm, ads, _, _ = mstd(adapts)
        sm, ss, _, _ = mstd(spss)

        WIDTH = 64
        rule = click.style("═" * WIDTH, dim=True)
        title = (click.style(self.adapter_name, bold=True)
                 + click.style(" on ", dim=True)
                 + click.style(self.source_name, bold=True)
                 + click.style(f"   ·   {n} seeds", dim=True))

        click.echo(f"  {rule}")
        click.echo(f"   {title}")
        click.echo(f"  {rule}")

        def row(label: str, value: str, *, emph: bool = False) -> None:
            # Pad the raw label first, then style — ANSI codes in a styled
            # string inflate f-string width counts and break alignment.
            padded = f"{label:<13}"
            if emph:
                padded = click.style(padded, bold=True)
            click.echo(f"   {padded} {value}")

        # Key result — just bold, to stay readable on bright terminals.
        row("error",
            click.style(f"{em:6.2f} ± {es:4.2f} %", bold=True)
            + "    "
            + click.style(f"range {emin:.2f} – {emax:.2f}", dim=True),
            emph=True)
        row("accuracy",     f"{am:6.2f} ± {as_:4.2f} %")
        row("wall",
            f"{wm:6.1f} ± {ws:4.1f} s    "
            + click.style(f"total {sum(walls):.1f} s", dim=True))
        adapter_pct = 100.0 * adm / wm if wm > 0 else 0.0
        row("adapter",
            f"{adm:6.1f} ± {ads:4.1f} s    "
            + click.style(f"{adapter_pct:.0f}% of wall", dim=True))
        row("throughput",   f"{sm:6.0f} ± {ss:4.0f} smp/s")
        if peaks:
            pm, ps, _, _ = mstd(peaks)
            row("peak GPU",  f"{pm:6.0f} ± {ps:4.0f} MB")

        click.echo(f"  {rule}")
        click.echo()
