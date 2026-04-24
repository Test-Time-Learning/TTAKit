"""`ttakit verify` — check local HF caches match `checkpoints/MANIFEST.json`.

This is the reproducibility tripwire: if a HF dataset gets silently
re-uploaded at the same revision tag, our result JSONs would show no
divergence in spec hashes but the underlying data would have moved.
Comparing cached sha256 against the manifest catches that.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import click


def _sha256_of_dir(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode())
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


@click.command()
@click.option("--manifest", default="checkpoints/MANIFEST.json",
              show_default=True, type=click.Path())
@click.option("--strict", is_flag=True,
              help="Non-zero exit on any mismatch.")
def verify_cmd(manifest: str, strict: bool) -> None:
    """Verify each (hf_repo, revision) entry's on-disk sha256."""
    path = Path(manifest)
    if not path.exists():
        click.echo(f"[verify] no manifest at {path} — nothing to check")
        return
    entries = json.loads(path.read_text())

    ok = 0
    fail = 0
    for entry in entries:
        cache = Path(entry["local_path"]).expanduser()
        if not cache.exists():
            click.echo(f"  MISSING   {entry['hf_repo']}@{entry['revision']} "
                       f"({cache})")
            fail += 1
            continue
        sha = _sha256_of_dir(cache)
        if sha != entry["sha256"]:
            click.echo(f"  MISMATCH  {entry['hf_repo']}@{entry['revision']}")
            click.echo(f"            manifest: {entry['sha256']}")
            click.echo(f"            actual  : {sha}")
            fail += 1
        else:
            ok += 1
    click.echo(f"[verify] {ok} ok, {fail} failed")
    if strict and fail:
        raise SystemExit(1)
