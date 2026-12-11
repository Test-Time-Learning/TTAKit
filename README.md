# UNITE

Code for the AAAI 2027 paper *"UNITE: Unified Test-Time Adaptation
Benchmark across Tasks, Architectures, Protocols and Metrics"* (Zhou et al.,
Nanjing University).

UNITE is a unified benchmark for studying whether test-time adaptation (TTA)
conclusions transfer across evaluation environments. It integrates 24
adaptation methods spanning classification, semantic segmentation, and object
detection, evaluated under diverse model architectures, stream protocols,
task-native metrics, and computational budgets. All experiments are
reproducible with a single command against pinned source models and datasets,
and the benchmark's evaluation kernel is also exposed as a library API for
direct use in applications.

## Scope

| Task | Benchmarks | Metrics | Methods |
|---|---|---|---|
| Classification | CIFAR-10-C, CIFAR-100-C, ImageNet-C | error | tent, t3a, adabn, eata, sar, deyo, cotta, rotta, note, ods, santa, lame, gold, rmt, adacontrast |
| Segmentation | Cityscapes-C, ADE20K-C | mIoU | tent, cotta, eata, sar, diga, svdp, vptta |
| Detection (DETR) | COCO-C | COCO mAP | tent, cotta, eata, sar, mean-teacher, actmad, stfar, memclr |
| Detection (Faster R-CNN) | COCO-C | COCO mAP | tent, cotta, eata, sar, actmad, mean-teacher, stfar, memclr, iou-filter, sgp |

Each task additionally includes a non-adapted source baseline.

Stream protocols include online, continual, gradual, episodic, interleaved,
and Dirichlet label-shift variants. Every result records the hashes of the
source-model, benchmark, and protocol specifications together with a hash of
the adapter implementation, so each leaderboard entry is traceable to an
exact, re-runnable configuration.

## Installation

```bash
uv pip install -e .
```

Python 3.10+, PyTorch 2.1+.

## Running the benchmark

Each experiment is a pinned YAML composing a source model, a benchmark, an
adapter, and a protocol:

```bash
ttakit run --config configs/reproductions/tent_cifar10c_online.yaml
```

One JSON result is written per seed under `results/`; runs are aggregated with
`ttakit merge`. Canonical source models and corrupted evaluation sets are
published on Hugging Face (`WNJXYK/TTA-*`) and pinned by revision in every
specification. A full grid of reproduction configs (method × dataset ×
protocol) is provided under `configs/reproductions/`.

## Using the API

The same evaluation kernel is available as a library, without the framework's
configuration or result-writing machinery:

```python
from ttakit import TTA

tta = TTA.wrap(
    model=my_nn_module,
    adapter="tent",
    task_type="classification",
    config={"lr": 1e-3, "steps": 1},
)

for x, y in stream:
    preds = tta.adapt_and_predict(x)   # adapt, then predict
```

## Repository structure

```
src/ttakit/
├── api.py            # library facade
├── specs.py          # frozen, hashable experiment specifications
├── registry.py       # adapter / benchmark / loader / metric / mode registries
├── adapters/         # one file per (method, task)
├── source_models/    # model loaders (timm, torchvision, transformers, local)
├── benchmarks/       # benchmark streams and sampling schemes
├── metrics/          # streaming metrics (error, mIoU, COCO mAP)
├── modes/            # stream protocols (online, continual, gradual, ...)
├── runners/          # the label-hiding-safe evaluation loop
└── cli/              # run / merge / quick-try

configs/              # pinned leaf specs + full reproduction stacks
tests/                # asset-free smoke tests
```

New methods, benchmarks, metrics, and protocols can be added without core
changes; see `tests/test_smoke.py` for a minimal registration example.

## Citation

```bibtex
@inproceedings{zhou2027unite,
  title     = {UNITE: Unified Test-Time Adaptation Benchmark across Tasks,
               Architectures, Protocols and Metrics},
  author    = {Zhou, Zhi and Yu, Kun-Yang and Tian, Shi-Yu and Yang, Ming and Li, Yu-Feng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Apache 2.0.
