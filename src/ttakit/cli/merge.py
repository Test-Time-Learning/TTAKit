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
    for p in Path(results_dir).glob("*.json"):
        if p.name == Path(output_path).name:
            continue
        with p.open() as f:
            rec = json.load(f)
        key = (rec.get("adapter_name"),
                rec["hashes"]["source_model"],
                rec["hashes"]["benchmark"],
                rec["hashes"]["protocol"],
                rec["hashes"]["pipeline"])
        groups[key].append(rec)

    merged = []
    for key, recs in groups.items():
        errors = [r["metrics_aggregate"].get("error") for r in recs
                   if "error" in r["metrics_aggregate"]]
        entry = {
            "adapter_name": key[0],
            "hashes": dict(zip(
                ("source_model", "benchmark", "protocol", "pipeline"), key[1:])),
            "seeds": sorted(r["seed"] for r in recs),
            "n_seeds": len(recs),
        }
        if errors:
            entry["error_median"] = statistics.median(errors)
            entry["error_mean"] = statistics.fmean(errors)
            entry["error_min"] = min(errors)
            entry["error_max"] = max(errors)
        merged.append(entry)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)
    click.echo(f"Wrote {len(merged)} groups -> {output_path}")
