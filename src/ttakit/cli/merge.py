"""`ttakit merge` — combine a directory of per-seed JSONs into a
leaderboard-ready record with median/mean across seeds.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import click


@click.command()
@click.option("--results-dir", default="results", show_default=True)
@click.option("--output", "output_path", default="results/merged.json",
              show_default=True)
def merge_cmd(results_dir: str, output_path: str) -> None:
    """Aggregate per-seed results into median/mean per (config) group."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    out_name = Path(output_path).name
    # Recurse — results are organized as adapter/model/benchmark/protocol/*.json.
    for p in Path(results_dir).rglob("*.json"):
        if p.name == out_name:
            continue
        try:
            with p.open() as f:
                rec = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if "hashes" not in rec:
            continue
        key = (rec.get("adapter_name"),
                rec["hashes"]["source_model"],
                rec["hashes"]["benchmark"],
                rec["hashes"]["protocol"])
        groups[key].append(rec)

    merged = []
    for key, recs in groups.items():
        # Performance = accuracy seeds; efficiency = the single profile run.
        # Records predating result_kind are treated as performance (they also
        # carried a compute block, used as a fallback below).
        perf = [r for r in recs if r.get("result_kind") != "efficiency"]
        eff = [r for r in recs if r.get("result_kind") == "efficiency"]
        errors = [r["metrics_aggregate"].get("error") for r in perf
                   if isinstance(r.get("metrics_aggregate"), dict)
                   and "error" in r["metrics_aggregate"]]
        entry = {
            "adapter_name": key[0],
            "hashes": dict(zip(
                ("source_model", "benchmark", "protocol"), key[1:])),
            "seeds": sorted(r["seed"] for r in perf),
            "n_seeds": len(perf),
        }
        base = (perf or eff or recs)[0]
        if isinstance(base.get("adapter_config"), dict):
            entry["adapter_config"] = base["adapter_config"]
        if isinstance(base.get("parameters"), dict):
            entry["parameters"] = base["parameters"]
        if errors:
            entry["error_median"] = statistics.median(errors)
            entry["error_mean"] = statistics.fmean(errors)
            entry["error_std"] = statistics.pstdev(errors) if len(errors) > 1 else 0.0
            entry["error_min"] = min(errors)
            entry["error_max"] = max(errors)
        # Efficiency: take the dedicated profile run's compute block directly
        # (one isolated measurement — no per-seed averaging). Fall back to
        # aggregating legacy per-seed compute when no profile file exists.
        if eff and isinstance(eff[0].get("compute"), dict):
            entry["compute"] = eff[0]["compute"]
            entry["efficiency_seed"] = eff[0].get("seed")
        else:
            entry["compute"] = _aggregate_compute(perf)
        merged.append(entry)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)
    click.echo(f"Wrote {len(merged)} groups -> {output_path}")


_COMPUTE_FIELDS = (
    "wall_clock_s",
    "adapter_time_s",
    "samples_per_sec",
    "peak_gpu_mem_mb",
)


def _aggregate_compute(recs: list[dict]) -> dict:
    """Mean/std over per-seed compute blocks. Skip fields that any seed
    reports as None (e.g. peak_gpu_mem_mb on a CPU-only seed), or that
    no seed populated (old JSONs predating the compute block).
    """
    out: dict = {}
    for field in _COMPUTE_FIELDS:
        vals = []
        for r in recs:
            block = r.get("compute")
            if not isinstance(block, dict):
                continue
            v = block.get(field)
            if v is None:
                vals = []
                break
            vals.append(v)
        if not vals:
            continue
        out[f"{field}_mean"] = statistics.fmean(vals)
        out[f"{field}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out
