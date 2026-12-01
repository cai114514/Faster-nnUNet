#!/usr/bin/env bash
# Reproduce the frozen RBA benchmark & verification for Faster-nnUNet.
#
# Usage:
#   ASSETS=/path/to/nnunet_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh [time|check|final]
#
# Expected layout under $ASSETS:
#   $ASSETS/env/bin/python                      (Python 3.11 + PyTorch 2.8.0+cu128 + nnUNet deps, WITHOUT pip-installed nnunetv2)
#   $ASSETS/data/nnUNet_raw/Dataset009_Spleen
#   $ASSETS/data/nnUNet_preprocessed/Dataset009_Spleen
set -euo pipefail

MODE="${1:-check}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ASSETS:?Please set ASSETS=/path/to/nnunet_assets}"

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/repro_ws}"
REF_COMMIT="9920db74331c3a8a6813357c9ba4fde5e5104998"
OPT_REF="${OPT_REF:-rba-final-verified}"

mkdir -p "${WORK_DIR}/targets"

# 1. Materialize reference (upstream 9920db74) and candidate (rba-final-verified / 035dd614) trees
if [ ! -d "${WORK_DIR}/targets/reference/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/targets/reference"
  git -C "${WORK_DIR}/targets/reference" checkout --detach "${REF_COMMIT}"
fi

if [ ! -d "${WORK_DIR}/nnunet/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/nnunet"
  git -C "${WORK_DIR}/nnunet" checkout --detach "${OPT_REF}"
fi

# 2. Link frozen judge & calibration assets into workspace root
ln -sfn "${REPO_ROOT}/bench" "${WORK_DIR}/bench"
ln -sfn "${REPO_ROOT}/numerics" "${WORK_DIR}/numerics"
ln -sfn "${REPO_ROOT}/task" "${WORK_DIR}/task"
cp -f "${REPO_ROOT}/configs/sw_fused.json" "${WORK_DIR}/sw_fused.json"

PYTHON="${ASSETS}/env/bin/python"
export ASSETS

cd "${WORK_DIR}"
echo "[reproduce] WORK_DIR=${WORK_DIR}"
echo "[reproduce] ASSETS=${ASSETS}"
echo "[reproduce] MODE=${MODE}"

case "${MODE}" in
  time)
    "${PYTHON}" bench/bench.py time --tree nnunet --config sw_fused.json --out runs/repro_time
    ;;
  check)
    "${PYTHON}" bench/bench.py check --tree nnunet --config sw_fused.json --out runs/repro_check
    ;;
  final)
    touch "${WORK_DIR}/task/final-evaluation"
    trap 'mv -f "${WORK_DIR}/task/final-evaluation" "${WORK_DIR}/task/.final-evaluation.done" 2>/dev/null || true' EXIT
    "${PYTHON}" bench/bench.py check --final --tree nnunet --config sw_fused.json --out runs/repro_final
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected: time | check | final)" >&2
    exit 1
    ;;
esac
