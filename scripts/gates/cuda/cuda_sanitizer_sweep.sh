#!/usr/bin/env bash
# cuda_sanitizer_sweep.sh — Manifest-driven compute-sanitizer sweep (A2-K7).
# Runs memcheck, synccheck, and racecheck (plus initcheck --leak-check full with --full).
# Usage: bash scripts/gates/cuda/cuda_sanitizer_sweep.sh [--full] [--manifest <file>] [--self-test]
set -euo pipefail

FULL=0
SELF_TEST=0
MANIFEST=""
MAX_SEC=30

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full)
      FULL=1
      shift
      ;;
    --manifest)
      MANIFEST="${2:-}"
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --help|-h)
      echo "Usage: cuda_sanitizer_sweep.sh [--full] [--manifest <file>] [--self-test]"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if CS_BIN="$(command -v compute-sanitizer)"; then
  :
else
  CS_BIN=""
fi
if [[ -z "${CS_BIN}" && -x "/usr/local/cuda-13.5/bin/compute-sanitizer" ]]; then
  CS_BIN="/usr/local/cuda-13.5/bin/compute-sanitizer"
fi
if [[ -z "${CS_BIN}" ]]; then
  echo "ERROR: compute-sanitizer not found on PATH or /usr/local/cuda-13.5/bin/compute-sanitizer" >&2
  exit 1
fi

if (( SELF_TEST == 1 )); then
  TMP_M="$(mktemp /tmp/es_cs_manifest_XXXXXX.txt)"
  trap 'rm -f "${TMP_M}"' EXIT
  echo "# self-test comment" > "${TMP_M}"
  echo "/nonexistent/es_sanitizer_missing_bin" >> "${TMP_M}"
  if bash "$0" --manifest "${TMP_M}" >/dev/null 2>&1; then
    echo "[FAIL] cuda_sanitizer_sweep --self-test: missing binary did not fail closed" >&2
    exit 1
  fi
  echo "[PASS] cuda_sanitizer_sweep --self-test (tool=${CS_BIN}, missing-binary fails closed)"
  exit 0
fi

if [[ -z "${MANIFEST}" || ! -f "${MANIFEST}" ]]; then
  echo "ERROR: --manifest <existing-file> is required (one executable path per line)" >&2
  exit 2
fi

TOOLS=("memcheck" "synccheck" "racecheck")
if (( FULL == 1 )); then
  TOOLS+=("initcheck")
fi

TARGETS=0
FAILS=0
while IFS= read -r line || [[ -n "${line}" ]]; do
  line="${line%%#*}"
  line="$(echo "${line}" | awk '{$1=$1; print}')"
  [[ -z "${line}" ]] && continue
  TARGETS=$((TARGETS + 1))
  if [[ ! -x "${line}" ]]; then
    echo "[FAIL] missing or non-executable target: ${line}" >&2
    FAILS=$((FAILS + 1))
    continue
  fi
  for tool in "${TOOLS[@]}"; do
    EXTRA_ARGS=()
    if [[ "${tool}" == "initcheck" ]]; then
      EXTRA_ARGS=(--leak-check full)
    fi
    echo "[sanitizer] ${tool}: ${line}"
    if ! timeout "${MAX_SEC}s" nice -n 15 ionice -c 3 "${CS_BIN}" --tool "${tool}" "${EXTRA_ARGS[@]}" --error-exitcode 1 "${line}"; then
      echo "[FAIL] ${tool} failed on ${line}" >&2
      FAILS=$((FAILS + 1))
    fi
  done
done < "${MANIFEST}"

if (( TARGETS == 0 )); then
  echo "ERROR: manifest contains 0 targets: ${MANIFEST}" >&2
  exit 2
fi
if (( FAILS > 0 )); then
  echo "[FAIL] cuda_sanitizer_sweep: ${FAILS} failure(s) across ${TARGETS} target(s)" >&2
  exit 1
fi
echo "[PASS] cuda_sanitizer_sweep: 0 failures across ${TARGETS} target(s) (${TOOLS[*]})"
