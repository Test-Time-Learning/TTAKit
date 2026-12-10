#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_cifar10_method.sh METHOD [extra ttakit run args...]

Default full run:
  - uses configs/reproductions/METHOD_cifar10c.yaml
  - keeps the reproduction YAML seeds/protocol
  - results: results/cifar10c/METHOD

Useful overrides:
  FULL=0                         Generate a temporary reduced config.
  SEEDS=0,1                      Seeds for FULL=0 mode.
  DOMAINS=gaussian_noise,fog     Domains for FULL=0 mode.
  PER_DOMAIN_SAMPLES=512         Sample cap for FULL=0 mode.
  BATCH_SIZE=64                  Protocol batch size for FULL=0 mode.
  STEPS=1                        adapt_steps_per_batch for FULL=0 mode.
  RESULTS_DIR=results/foo        Override output directory.
  QUIET=1                        Pass --quiet to ttakit run.

Examples:
  scripts/run_cifar10_method.sh tent
  scripts/run_cifar10_method.sh rotta
  FULL=0 DOMAINS=gaussian_noise PER_DOMAIN_SAMPLES=512 scripts/run_cifar10_method.sh eata
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

METHOD="$1"
shift

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

FULL="${FULL:-1}"
QUIET="${QUIET:-0}"

if [[ "${FULL}" == "1" ]]; then
  CONFIG="configs/reproductions/${METHOD}_cifar10c.yaml"
  RESULTS_DIR="${RESULTS_DIR:-results/cifar10c/${METHOD}}"
  if [[ ! -f "${CONFIG}" ]]; then
    echo "Missing reproduction config: ${CONFIG}" >&2
    exit 2
  fi
else
  ADAPTER_CONFIG="configs/adapters/${METHOD}.yaml"
  if [[ ! -f "${ADAPTER_CONFIG}" ]]; then
    echo "Missing adapter config: ${ADAPTER_CONFIG}" >&2
    exit 2
  fi

  RESULTS_DIR="${RESULTS_DIR:-results/cifar10c_quick/${METHOD}}"
  BATCH_SIZE="${BATCH_SIZE:-64}"
  STEPS="${STEPS:-1}"
  SEEDS="${SEEDS:-0}"
  DOMAINS="${DOMAINS:-gaussian_noise}"
  PER_DOMAIN_SAMPLES="${PER_DOMAIN_SAMPLES:-512}"

  case "${METHOD}" in
    cotta|rotta|rmt)
      MODE="continual"
      RESET_POLICY="never"
      ;;
    *)
      MODE="online"
      RESET_POLICY="per_stream"
      ;;
  esac

  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
  PROTOCOL_CONFIG="${TMP_DIR}/protocol.yaml"
  CONFIG="${TMP_DIR}/${METHOD}_cifar10c.yaml"

  {
    echo "batch_size: ${BATCH_SIZE}"
    echo "adapt_steps_per_batch: ${STEPS}"
    echo "max_batch_size: null"
    echo
    echo "mode: ${MODE}"
    echo "reset_policy: ${RESET_POLICY}"
    echo "seed: 0"
    if [[ "${PER_DOMAIN_SAMPLES}" != "0" && "${PER_DOMAIN_SAMPLES}" != "all" ]]; then
      echo "per_domain_samples: ${PER_DOMAIN_SAMPLES}"
    fi
    if [[ "${DOMAINS}" != "all" && -n "${DOMAINS}" ]]; then
      echo "domains:"
      IFS=', ' read -r -a DOMAIN_VALUES <<< "${DOMAINS}"
      for domain in "${DOMAIN_VALUES[@]}"; do
        [[ -n "${domain}" ]] && echo "  - ${domain}"
      done
    fi
  } > "${PROTOCOL_CONFIG}"

  SEED_LIST="${SEEDS// /,}"
  cat > "${CONFIG}" <<EOF
source_model: configs/source_models/augmix_wrn40_cifar10.yaml
benchmark:    configs/benchmarks/cifar10_c.yaml
adapter:      ${ADAPTER_CONFIG}
protocol:     ${PROTOCOL_CONFIG}
seeds: [${SEED_LIST}]
EOF
fi

QUIET_ARGS=()
if [[ "${QUIET}" == "1" ]]; then
  QUIET_ARGS+=(--quiet)
fi

echo "method=${METHOD}"
echo "config=${CONFIG}"
echo "results_dir=${RESULTS_DIR}"

uv run ttakit run \
  --config "${CONFIG}" \
  --results-dir "${RESULTS_DIR}" \
  "${QUIET_ARGS[@]}" \
  "$@"
