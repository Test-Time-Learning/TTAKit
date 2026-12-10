"""Generate segmentation reproduction configs.

Core comparison set (source, tent, cotta, eata, sar) × three seg benchmarks
(ACDC, Cityscapes-C, ADE20K-C). Continual is the standard seg-TTA protocol;
ACDC additionally gets an online (per-domain reset) variant.

Run from the repo root:  python scripts/gen_seg_reproductions.py
"""
from pathlib import Path

ROOT = Path("configs/reproductions")
ROOT.mkdir(exist_ok=True)

# adapter name -> adapter config (seg-specific hyperparams; source is shared).
ADAPTERS = {
    "source": "configs/adapters/source.yaml",
    "tent":   "configs/adapters/tent_seg.yaml",
    "cotta":  "configs/adapters/cotta_seg.yaml",
    "eata":   "configs/adapters/eata_seg.yaml",
    "sar":    "configs/adapters/sar_seg.yaml",
}

# dataset code -> (source_model, benchmark)
DATASETS = {
    "cityscapesc": (
        "configs/source_models/segformer_b5_cityscapes.yaml",
        "configs/benchmarks/cityscapes_c.yaml",
    ),
    "ade20kc": (
        "configs/source_models/segformer_b5_ade20k.yaml",
        "configs/benchmarks/ade20k_c.yaml",
    ),
}

# protocol code -> protocol config. All seg protocols are batch_size=1.
PROTOCOLS = {
    "cont":   "configs/protocols/continual_batch1.yaml",
    "online": "configs/protocols/online_batch1.yaml",
}

# Which (dataset, protocol) pairs to emit. (ACDC dropped — only the two -C sets.)
COMBOS = [
    ("cityscapesc", "cont"),
    ("ade20kc", "cont"),
]

SEEDS = [0, 1, 2, 3, 4]

TEMPLATE = (
    "source_model: {source_model}\n"
    "benchmark:    {benchmark}\n"
    "adapter:      {adapter}\n"
    "protocol:     {protocol}\n"
    "seeds: {seeds}\n"
)


def main() -> None:
    n = 0
    for ds_code, proto_code in COMBOS:
        source_model, benchmark = DATASETS[ds_code]
        protocol = PROTOCOLS[proto_code]
        for method, adapter in ADAPTERS.items():
            path = ROOT / f"{method}_{ds_code}_{proto_code}.yaml"
            path.write_text(TEMPLATE.format(
                source_model=source_model,
                benchmark=benchmark,
                adapter=adapter,
                protocol=protocol,
                seeds=SEEDS,
            ))
            n += 1
    print(f"wrote {n} segmentation reproduction configs to {ROOT}/")


if __name__ == "__main__":
    main()
