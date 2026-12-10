#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ONE="${ROOT_DIR}/scripts/run_cifar10_method.sh"

if [[ $# -gt 0 ]]; then
  METHODS=("$@")
else
  METHODS=(${METHODS:-source tent adabn eata sar lame t3a deyo cotta adacontrast rotta rmt gold santa note ods})
fi

for method in "${METHODS[@]}"; do
  "${RUN_ONE}" "${method}"
done
