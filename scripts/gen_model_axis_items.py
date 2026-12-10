"""Generate model-axis work items: smallest model per dataset gets ALL methods,
others get the representative subset; BN-specific methods skip LayerNorm models.
Item format: method|dataset_code|protocol|model_config|kind|seed
Reuses configs/reproductions/<method>_<dataset>_<protocol>.yaml + --source-model override."""
# Canonical 16-method leaderboard set. memo/tea/becotta/obao/dss were dropped:
# memo/tea/becotta/obao: weak or broken; dss: ~10x slower than next slowest
# method on ImageNet (impractical for comprehensive eval), removed board-wide.
FULL = ["source","tent","adabn","eata","sar","lame","t3a","deyo","cotta",
        "adacontrast","rotta","rmt","gold","santa","note","ods"]
REPR = ["source","adabn","tent","eata","sar","cotta","note","ods","lame","t3a"]
# methods that need BatchNorm (running stats / IABN) — skip on LayerNorm models
BN_ONLY = {"adabn","note","rotta"}
PROTOCOLS = ["online","cont","dir01","dir10"]
SEEDS = range(5)
# (model_config, dataset_code, is_smallest, is_LN)
MODELS = [
 ("shufflenetv2-cifar10","cifar10c",True,False),
 ("augmix-wrn40-cifar10","cifar10c",False,False),
 ("wrn-28-10-cifar10","cifar10c",False,False),
 ("vit-b16-cifar10","cifar10c",False,True),
 ("shufflenetv2-cifar100","cifar100c",True,False),
 ("augmix-wrn40-cifar100","cifar100c",False,False),
 ("resnext29-cifar100","cifar100c",False,False),
 ("vit-b16-cifar100","cifar100c",False,True),
 ("resnet18-imagenet","imagenetc",True,False),
 ("resnet50-imagenet","imagenetc",False,False),
 ("convnext-tiny-imagenet","imagenetc",False,True),
 ("vit-b16-imagenet","imagenetc",False,True),
]
perf, prof = [], []
for model, ds, smallest, ln in MODELS:
    methods = FULL if smallest else REPR
    if ln:
        methods = [m for m in methods if m not in BN_ONLY]
    for m in methods:
        for p in PROTOCOLS:
            for s in SEEDS:
                perf.append(f"{m}|{ds}|{p}|{model}|perf|{s}")
            prof.append(f"{m}|{ds}|{p}|{model}|profile|0")
open("results/_axis_perf_items.txt","w").write("\n".join(perf)+"\n")
open("results/_axis_prof_items.txt","w").write("\n".join(prof)+"\n")
print(f"perf items: {len(perf)} | profile items: {len(prof)}")
from collections import Counter
c=Counter(it.split('|')[3] for it in perf)
for model,*_ in MODELS: print(f"  {model:<24} {c[model]} perf")
