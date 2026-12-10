#!/usr/bin/env bash
# Run all methods × datasets for the continual+dirichlet-1.0 combo.
set -uo pipefail

METHODS=(source tent adabn eata sar lame t3a deyo memo tea
         cotta adacontrast rotta rmt becotta dss gold santa obao note)
DATASETS=(cifar10c cifar100c imagenetc)
SUFFIX=dir10

LOG="results/run_${SUFFIX}.log"
mkdir -p results
echo "=== run_${SUFFIX}.sh started at $(date) ===" | tee -a "$LOG"

for method in "${METHODS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        cfg="configs/reproductions/${method}_${dataset}_${SUFFIX}.yaml"
        echo "--- ${method} / ${dataset} / ${SUFFIX} ---" | tee -a "$LOG"
        uv run ttakit run --config "$cfg" 2>&1 | tee -a "$LOG" || \
            echo "FAILED: $cfg" | tee -a "$LOG"
    done
done

echo "=== run_${SUFFIX}.sh done at $(date) ===" | tee -a "$LOG"
