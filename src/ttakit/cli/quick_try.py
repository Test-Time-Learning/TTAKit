"""`ttakit quick-try` — Level 3: adapt a local model on a local folder
of images, print `source error vs tta error`.

v1 restrictions:
  - classification only
  - `--model` must be a `torch.save(module)` (full-module pickle)
  - `--data` is an ImageFolder (class-per-subdir)
"""
from __future__ import annotations

import time
from pathlib import Path

import click
import torch
from PIL import Image
from torch import nn

from ..api import TTA
from ..registry import list_adapters


def _iter_imagefolder(root: Path, preprocess, batch_size: int):
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    paths = []
    labels = []
    for c in classes:
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                paths.append(p)
                labels.append(cls_to_idx[c])
    if not paths:
        raise click.ClickException(f"No images found under {root}")

    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        lab = labels[start:start + batch_size]
        images = [Image.open(p).convert("RGB") for p in chunk]
        tensors = torch.stack([preprocess(img) for img in images], dim=0)
        yield tensors, torch.tensor(lab, dtype=torch.long)


def _default_preprocess(size: int = 224):
    import torchvision.transforms as T
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


@click.command()
@click.option("--model", "model_path", required=True, type=click.Path(exists=True))
@click.option("--data", "data_dir", required=True, type=click.Path(exists=True))
@click.option("--adapter", default="tent", show_default=True)
@click.option("--task", "task_type", default="classification", show_default=True,
              type=click.Choice(["classification"]))
@click.option("--num-classes", type=int, default=None,
              help="Number of classes. Inferred from subdirs if omitted.")
@click.option("--batch-size", type=int, default=32, show_default=True)
@click.option("--input-size", type=int, default=224, show_default=True)
@click.option("--lr", type=float, default=1e-3, show_default=True)
def quick_try_cmd(model_path: str, data_dir: str, adapter: str, task_type: str,
                   num_classes: int | None, batch_size: int, input_size: int,
                   lr: float) -> None:
    """Compare Source vs `--adapter` on a local ImageFolder in ~10 seconds."""
    if (adapter, task_type) not in list_adapters():
        raise click.ClickException(
            f"Adapter ({adapter!r}, {task_type!r}) not registered. "
            f"Known: {list_adapters()}"
        )

    module: nn.Module = torch.load(model_path, map_location="cpu",
                                    weights_only=False)
    if not isinstance(module, nn.Module):
        raise click.ClickException("--model must be a pickled nn.Module")
    module.eval()

    root = Path(data_dir)
    classes = [d.name for d in root.iterdir() if d.is_dir()]
    if num_classes is None:
        num_classes = len(classes)

    preprocess = _default_preprocess(input_size)

    def loader():
        return _iter_imagefolder(root, preprocess, batch_size)

    click.echo(f"[quick-try] images: {sum(1 for _ in loader())} batches, "
               f"{num_classes} classes")

    t0 = time.time()
    source = TTA.wrap(module, adapter="source", task_type=task_type)
    src_result = source.evaluate(loader(), num_classes=num_classes)
    t_src = time.time() - t0

    t0 = time.time()
    tta = TTA.wrap(module, adapter=adapter, task_type=task_type,
                    config={"lr": lr})
    tta_result = tta.evaluate(loader(), num_classes=num_classes)
    t_tta = time.time() - t0

    click.echo("")
    click.echo(f"  Source error : {src_result.metrics['error']:.2f}%  "
               f"({t_src:.1f}s)")
    click.echo(f"  {adapter:<6} error : {tta_result.metrics['error']:.2f}%  "
               f"({t_tta:.1f}s)")
    delta = src_result.metrics["error"] - tta_result.metrics["error"]
    arrow = "↓" if delta > 0 else "↑"
    click.echo(f"  Δ            : {arrow} {abs(delta):.2f} pp")
