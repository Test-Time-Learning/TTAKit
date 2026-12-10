# TTA Evaluation Harness

One repository, two roles:

1. **Toolkit** — put any PyTorch model into test-time adaptation in five lines.
2. **Framework** — run paper-grade reproductions with pinned source models,
   pinned datasets, and a leaderboard you can actually submit to.

Both modes share the same kernel, so a TENT that wins on the leaderboard is
literally the same code you get in your notebook.

> Status: **pre-alpha (v0.0.1)**. Classification is supported end-to-end;
> detection and segmentation plumbing is present but implementations land
> in M3/M4.

---

## Install

```bash
# once published:
pip install ttakit          # Library + Framework, classification ready
pip install ttakit[yolo]    # + ultralytics (AGPL, opt-in)
pip install ttakit[dev]     # + pytest, ruff

# from source (development):
uv pip install -e .
```

Python 3.10+, PyTorch 2.1+.

---

## Level 2 — Library (most common)

Got a trained model and a shifted stream? Wrap it.

```python
from ttakit import TTA

tta = TTA.wrap(
    model=my_nn_module,          # any nn.Module
    adapter="tent",              # or "source", "cotta", "shot", ...
    task_type="classification",
    config={"lr": 1e-3, "steps": 1},
)

# Manual loop
for x, y in my_dataloader:
    preds = tta.adapt_and_predict(x)   # -> ClassificationPrediction

# Or the convenience loop with a built-in metric
result = tta.evaluate(my_dataloader, num_classes=10)
# -> EvaluationResult(metrics={'error': 23.4, 'accuracy': 76.6, 'samples': 10000, ...})

tta.reset()    # restore BN/affine to pristine
```

What you get:

- No YAML, no HF, no `results/` side-effects.
- The same adapters that ship in Framework mode.
- `eligible_for_leaderboard=False` — Library runs are not reproducible.

---

## Level 3 — Quick-try (one-liner)

ImageFolder + `torch.save(module)` pickle → a Source-vs-TTA error comparison
in ~10 seconds:

```bash
ttakit quick-try \
    --model path/to/model.pt \
    --data  path/to/images/ \        # ImageFolder layout
    --adapter tent \
    --task classification
```

---

## Level 1 — Framework (canonical eval, leaderboard)

Reproduce a published result:

```bash
ttakit run --config configs/reproductions/tent_cifar10c.yaml
```

Each seed writes one JSON into `results/`. Aggregate with:

```bash
ttakit merge --results-dir results/ --output results/merged.json
```

Canonical assets are published under `WNJXYK/TTA-*` and pinned by
`revision` in every spec — no env vars, no user config, nothing to set.

### Canonical repo naming

| Kind | Pattern | Example |
|---|---|---|
| Dataset (corruption / shift set) | `WNJXYK/TTA-{DATASET}` | `WNJXYK/TTA-CIFAR-10-C` |
| Source model (1 checkpoint / repo) | `WNJXYK/TTA-{DATASET_BASE}-{MODEL}` | `WNJXYK/TTA-CIFAR-10-AugMix-WRN40` |

`DATASET_BASE` is the **clean** training set (e.g. `CIFAR-10`), not the
corrupted evaluation set. Every such repo is tagged `v1.0` (or later) —
specs pin exact `revision`, never `main`. Publishing scripts live in
`scripts/publish_*.py`; they default to a local dry-run and require an
explicit `--push` flag to upload.

---

## Boundary

| Feature | Library | Framework |
|---|---|---|
| Source model | any `nn.Module` | HF-pinned (`hf_repo + revision`) |
| Data | any iterable / folder | HF schema |
| Output | returned dict | `results/*.json` + spec hashes |
| Leaderboard | ✗ | ✓ |
| Protocol spec | optional | required |
| Reproducibility guarantee | none | yes |

---

## Repo layout (abridged)

```
src/ttakit/
├── api.py               # Library facade: TTA.wrap(), apply_tta()
├── specs.py             # frozen hashable specs + Prediction/Label
├── registry.py          # 5 registries (adapter keyed by (name, task_type))
├── adapters/            # one file per method; subclasses per task_type
├── source_models/       # base + timm_hf + local
├── benchmarks/          # base + hf_classification + local
├── metrics/             # streaming metric computers
├── modes/               # online/episodic/continual/gradual/...
├── runners/             # the one loop that drives everything
├── config.py results.py orchestrator.py
└── cli/                 # run / quick-try / merge

configs/
├── source_models/ benchmarks/ adapters/ protocols/
└── reproductions/       # full stacks you can submit

results/                 # per-run JSONs, committed
leaderboard/             # static site built from results/
```

See `plan.md` for the full architecture and milestone schedule.

---

## Task support

| Task | v1 status |
|---|---|
| Classification (incl. CLIP) | ✓ |
| Detection (incl. instance seg) | M3 / M5 |
| Segmentation (semantic) | M4 / M6 |

Other tasks (depth / flow / pose / panoptic / video / NLP) plug in by adding
a `TaskType` value, a `MetricComputer`, and a loader — no core changes.

---

## License

Apache 2.0. The `[yolo]` optional dep pulls AGPL-licensed `ultralytics`;
keep it out of your install unless that license suits your use.

---

## Contributing

- `plan.md` is the single source of truth for architecture decisions.
- New adapter? One file in `adapters/`, one class per supported `task_type`,
  decorated with `@register_adapter(name, task_type=...)`.
- New benchmark? Pin `(hf_repo, revision)`; subclass `ShiftBenchmark`;
  yield `Batch(inputs, labels, stream, step)` from `iter_stream`.
- New metric? Implement the `MetricComputer` protocol; `@register_metric("name")`.
- Run `pytest tests/test_smoke.py` before opening a PR.
