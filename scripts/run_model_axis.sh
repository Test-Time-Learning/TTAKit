#!/usr/bin/env bash
# Model-axis runner. Items ($1): "method|ds|proto|model_config|kind|seed".
# Runs ttakit on the existing reproduction config with --source-model override.
# Results -> $2 (filename includes the model name, so models don't collide).
set -uo pipefail
ITEMS_FILE="$1"; RESULTS_DIR="$2"
GPUS="${GPUS:-0 1}"; CIFAR_K="${CIFAR_K:-6}"; IN_K="${IN_K:-1}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT_DIR}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
TTAKIT="${ROOT_DIR}/.venv/bin/ttakit"; [[ -x "${TTAKIT}" ]] || TTAKIT="uv run ttakit"
LOGDIR="${RESULTS_DIR}/_axis_logs"; mkdir -p "${LOGDIR}"; MAIN_LOG="${LOGDIR}/run.log"
run_one() {
  IFS='|' read -r m ds p model kind s <<< "$2"
  local cfg="configs/reproductions/${m}_${ds}_${p}.yaml"
  local src="configs/source_models/${model//-/_}.yaml"
  [[ -f "$cfg" && -f "$src" ]] || { echo "--- MISSING ${cfg} / ${src} ---" | tee -a "${MAIN_LOG}"; return 0; }
  if [[ "${kind}" == "perf" ]]; then local flag="--perf-only --seeds ${s}" tag="${m}@${model}/${p} s${s}" log="${LOGDIR}/${m}_${model}_${p}_s${s}.log";
  else local flag="--profile-only" tag="${m}@${model}/${p} PROF" log="${LOGDIR}/${m}_${model}_${p}_prof.log"; fi
  echo "--- $(date +%H:%M:%S) START ${tag} [gpu$1] ---" | tee -a "${MAIN_LOG}"
  if env CUDA_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
       ${TTAKIT} run --config "${cfg}" --source-model "${src}" ${flag} --skip-existing --results-dir "${RESULTS_DIR}" --quiet > "${log}" 2>&1; then
    echo "--- $(date +%H:%M:%S) DONE  ${tag} [gpu$1] ---" | tee -a "${MAIN_LOG}"
  else echo "*** $(date +%H:%M:%S) FAILED ${tag} [gpu$1] ***" | tee -a "${MAIN_LOG}"; fi
}
export -f run_one; export LOGDIR MAIN_LOG RESULTS_DIR ROOT_DIR TTAKIT HF_ENDPOINT HF_HUB_OFFLINE HF_DATASETS_OFFLINE
run_phase() { local list="$1" K="$2"; [[ -z "${list}" ]] && return 0; local gi=0
  for g in ${GPUS}; do awk -v off="${gi}" -v n="$(echo ${GPUS}|wc -w)" 'NR%n==off' <<< "${list}" \
      | xargs -d '\n' -P "${K}" -I{} bash -c 'run_one "$0" "$1"' "${g}" "{}" & gi=$((gi+1)); done; wait; }
echo "=== model-axis run $(date) | items=$(wc -l <"${ITEMS_FILE}") | GPUS=[${GPUS}] ===" | tee -a "${MAIN_LOG}"
run_phase "$(grep -E '\|cifar' "${ITEMS_FILE}")"      "${CIFAR_K}"
run_phase "$(grep -E '\|imagenetc\|' "${ITEMS_FILE}")" "${IN_K}"
echo "=== model-axis run finished $(date) ===" | tee -a "${MAIN_LOG}"
