#!/usr/bin/env bash
# Stacked ODS runner. Reads work items (one per line: "ds|proto|kind|seed")
# from $1, writes results to $2. Performance items are PACKED onto each GPU
# (multiple concurrent processes — safe because perf mode measures no timing);
# profile items run one-per-GPU (isolated timing). Concurrency per GPU:
#   CIFAR perf  -> CIFAR_K (default 6)   ImageNet perf -> IN_K (default 4)
#   profile     -> 1
set -uo pipefail
ITEMS_FILE="$1"; RESULTS_DIR="$2"
GPUS="${GPUS:-0 1}"; CIFAR_K="${CIFAR_K:-6}"; IN_K="${IN_K:-4}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT_DIR}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
# Call the venv's ttakit directly (no `uv run` → no network sync, works offline).
TTAKIT="${ROOT_DIR}/.venv/bin/ttakit"; [[ -x "${TTAKIT}" ]] || TTAKIT="uv run ttakit"
LOGDIR="${RESULTS_DIR}/_ods_logs"; mkdir -p "${LOGDIR}"; MAIN_LOG="${LOGDIR}/run.log"

run_one() {  # $1=gpu  $2=item
  IFS='|' read -r ds p kind s <<< "$2"
  local cfg="configs/reproductions/ods_${ds}_${p}.yaml"
  if [[ "${kind}" == "perf" ]]; then local flag="--perf-only --seeds ${s}" tag="${ds}/${p} s${s}" log="${LOGDIR}/${ds}_${p}_seed${s}.log";
  else local flag="--profile-only" tag="${ds}/${p} PROFILE" log="${LOGDIR}/${ds}_${p}_profile.log"; fi
  echo "--- $(date +%H:%M:%S) START ${tag} [gpu$1] ---" | tee -a "${MAIN_LOG}"
  if env CUDA_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
       ${TTAKIT} run --config "${cfg}" ${flag} --results-dir "${RESULTS_DIR}" --quiet > "${log}" 2>&1; then
    echo "--- $(date +%H:%M:%S) DONE  ${tag} [gpu$1] ---" | tee -a "${MAIN_LOG}"
  else echo "*** $(date +%H:%M:%S) FAILED ${tag} [gpu$1] ***" | tee -a "${MAIN_LOG}"; fi
}
export -f run_one; export LOGDIR MAIN_LOG RESULTS_DIR ROOT_DIR TTAKIT HF_ENDPOINT HF_HUB_OFFLINE HF_DATASETS_OFFLINE

# Run a newline-list ($1) with K-per-GPU concurrency, round-robined across GPUS.
run_phase() {
  local list="$1" K="$2"; [[ -z "${list}" ]] && return 0
  local gi=0
  for g in ${GPUS}; do
    # items for this GPU = every Nth line (N=#GPUs), offset gi
    awk -v off="${gi}" -v n="$(echo ${GPUS}|wc -w)" 'NR%n==off' <<< "${list}" \
      | xargs -d '\n' -P "${K}" -I{} bash -c 'run_one "$0" "$1"' "${g}" "{}" &
    gi=$((gi+1))
  done
  wait
}

echo "=== stacked run started $(date) | items=$(wc -l <"${ITEMS_FILE}") | GPUS=[${GPUS}] CIFAR_K=${CIFAR_K} IN_K=${IN_K} ===" | tee -a "${MAIN_LOG}"
run_phase "$(grep -E '^cifar.*\|perf\|' "${ITEMS_FILE}")"      "${CIFAR_K}"
run_phase "$(grep -E '^imagenetc\|.*\|perf\|' "${ITEMS_FILE}")" "${IN_K}"
run_phase "$(grep -E '\|profile\|' "${ITEMS_FILE}")"            1
echo "=== stacked run finished $(date) ===" | tee -a "${MAIN_LOG}"
