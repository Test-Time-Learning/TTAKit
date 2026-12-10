#!/usr/bin/env bash
set -euo pipefail

RESULTS_DIR="${RESULTS_DIR:-results/imagenetc_hf}"
SEVERITIES="${SEVERITIES:-${1:-5}}"
SEVERITIES="${SEVERITIES//,/ }"

read -r -a SEVERITY_VALUES <<< "${SEVERITIES}"
SEVERITY_FLAGS=()
for severity in "${SEVERITY_VALUES[@]}"; do
  SEVERITY_FLAGS+=(--severity "${severity}")
done

uv run ttakit run \
  --config configs/reproductions/source_imagenetc.yaml \
  --results-dir "${RESULTS_DIR}" \
  "${SEVERITY_FLAGS[@]}" \
  --quiet

uv run ttakit run \
  --config configs/reproductions/tent_imagenetc.yaml \
  --results-dir "${RESULTS_DIR}" \
  "${SEVERITY_FLAGS[@]}" \
  --quiet
