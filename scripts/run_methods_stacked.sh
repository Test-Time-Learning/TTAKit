#!/usr/bin/env bash
# Stacked multi-method PERF runner. Items file ($1): "method|ds|proto|kind|seed".
# Results -> $2. CIFAR_K / IN_K per-GPU concurrency. profile items -> 1/GPU.
set -uo pipefail
ITEMS_FILE="$1"; RESULTS_DIR="$2"
GPUS="${GPUS:-0 1}"; CIFAR_K="${CIFAR_K:-6}"; IN_K="${IN_K:-1}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT_DIR}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
TTAKIT="${ROOT_DIR}/.venv/bin/ttakit"; [[ -x "${TTAKIT}" ]] || TTAKIT="uv run ttakit"
LOGDIR="${RESULTS_DIR}/_logs"; mkdir -p "${LOGDIR}"; MAIN_LOG="${LOGDIR}/run.log"
run_one() {
  IFS='|' read -r m ds p kind s <<< "$2"
  local cfg="configs/reproductions/${m}_${ds}_${p}.yaml"
  [[ -f "$cfg" ]] || { echo "--- MISSING ${cfg} ---" | tee -a "${MAIN_LOG}"; return 0; }
  if [[ "${kind}" == "perf" ]]; then local flag="--perf-only --seeds ${s}" tag="${m}/${ds}/${p} s${s}" log="${LOGDIR}/${m}_${ds}_${p}_seed${s}.log";
  else local flag="--profile-only" tag="${m}/${ds}/${p} PROF" log="${LOGDIR}/${m}_${ds}_${p}_profile.log"; fi
  echo "--- $(date +%H:%M:%S) START ${tag} [gpu$1] ---" | tee -a "${MAIN_LOG}"
  if env CUDA_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
       ${TTAKIT} run --config "${cfg}" ${flag} --skip-existing --results-dir "${RESULTS_DIR}" --quiet > "${log}" 2>&1; then
    echo "--- $(date +%H:%M:%S) DONE  ${tag} [gpu$1] ---" | tee -a "${MAIN_LOG}"
  else echo "*** $(date +%H:%M:%S) FAILED ${tag} [gpu$1] ***" | tee -a "${MAIN_LOG}"; fi
}
export -f run_one; export LOGDIR MAIN_LOG RESULTS_DIR ROOT_DIR TTAKIT HF_ENDPOINT HF_HUB_OFFLINE HF_DATASETS_OFFLINE
run_phase() {
  local list="$1" K="$2"; [[ -z "${list}" ]] && return 0; local gi=0
  for g in ${GPUS}; do
    awk -v off="${gi}" -v n="$(echo ${GPUS}|wc -w)" 'NR%n==off' <<< "${list}" \
      | xargs -d '\n' -P "${K}" -I{} bash -c 'run_one "$0" "$1"' "${g}" "{}" &
    gi=$((gi+1)); done
  wait
}
echo "=== methods run started $(date) | items=$(wc -l <"${ITEMS_FILE}") | GPUS=[${GPUS}] CIFAR_K=${CIFAR_K} IN_K=${IN_K} ===" | tee -a "${MAIN_LOG}"
run_phase "$(grep -E '\|cifar' "${ITEMS_FILE}")"     "${CIFAR_K}"
run_phase "$(grep -E '\|imagenetc\|' "${ITEMS_FILE}")" "${IN_K}"
echo "=== methods run finished $(date) ===" | tee -a "${MAIN_LOG}"
