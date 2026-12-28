#!/usr/bin/env bash
# check_smem_bank_conflicts.sh — Opt-in Nsight Compute shared-memory bank-conflict audit (A2-K6).
# Metric: sm__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm
# Usage: bash scripts/bench/check_smem_bank_conflicts.sh [--max-sec N] <binary> [args...]
set -euo pipefail

MAX_SEC=30
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: check_smem_bank_conflicts.sh [--max-sec <=30] <binary> [args...]"
  echo "Audits sm__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm via ncu."
  exit 0
fi

if [[ "${1:-}" == "--max-sec" ]]; then
  MAX_SEC="${2:-30}"
  shift 2
fi
if ! [[ "${MAX_SEC}" =~ ^[0-9]+$ ]] || (( MAX_SEC < 1 || MAX_SEC > 30 )); then
  echo "ERROR: --max-sec must be an integer in [1, 30] (got: ${MAX_SEC})" >&2
  exit 2
fi

TARGET="${1:-}"
if [[ -z "${TARGET}" ]]; then
  echo "ERROR: missing target CUDA binary (use --help for usage)" >&2
  exit 2
fi
if [[ ! -x "${TARGET}" ]]; then
  echo "ERROR: target binary not found or not executable: ${TARGET}" >&2
  exit 2
fi
shift

if NCU_BIN="$(command -v ncu)"; then
  :
else
  NCU_BIN=""
fi
if [[ -z "${NCU_BIN}" && -x "/usr/local/cuda-13.5/bin/ncu" ]]; then
  NCU_BIN="/usr/local/cuda-13.5/bin/ncu"
fi
if [[ -z "${NCU_BIN}" ]]; then
  echo "ERROR: ncu (Nsight Compute) not found on PATH or /usr/local/cuda-13.5/bin/ncu" >&2
  exit 1
fi

METRIC="sm__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm"
echo "[bank-conflicts] Auditing ${TARGET} with ${NCU_BIN} (timeout=${MAX_SEC}s, metric=${METRIC})..."
timeout "${MAX_SEC}s" nice -n 15 ionice -c 3 "${NCU_BIN}" \
  --metrics "${METRIC}" \
  --csv \
  --target-processes all \
  "${TARGET}" "$@"
