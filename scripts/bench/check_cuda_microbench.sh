#!/usr/bin/env bash
# check_cuda_microbench.sh — Run CUDA --bench tests (or parse a saved log) and enforce
# per-arch microbenchmark floors from cuda_microbench_floors.json.
# Pure bash + jq + awk.
set -euo pipefail
trap 'echo "[cuda-bench:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ESV_ROOT="${ESV_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

usage() {
  echo "Usage: $0 <arch> [floors_json]" >&2
  echo "       $0 --from-log <log_file> <arch> [floors_json]" >&2
  exit 1
}

FROM_LOG=""
if (( $# >= 1 )) && [[ "$1" == "--from-log" ]]; then
  (( $# >= 3 && $# <= 4 )) || usage
  FROM_LOG="$2"
  ARCH="$3"
  FLOORS_JSON="${4:-${SCRIPT_DIR}/cuda_microbench_floors.json}"
else
  (( $# >= 1 && $# <= 2 )) || usage
  ARCH="$1"
  FLOORS_JSON="${2:-${SCRIPT_DIR}/cuda_microbench_floors.json}"
fi

if [[ ! -r "$FLOORS_JSON" ]]; then
  echo "[cuda-bench:FAIL] floors JSON not readable: ${FLOORS_JSON}" >&2
  exit 1
fi
if ! jq -e 'type == "object"' "$FLOORS_JSON" >/dev/null 2>&1; then
  echo "[cuda-bench:FAIL] invalid floors JSON: ${FLOORS_JSON}" >&2
  exit 1
fi

# Assert non-empty rule list for arch.
RULE_COUNT="$(jq -r --arg a "$ARCH" '(.arches[$a] // []) | if type == "array" then length else 0 end' "$FLOORS_JSON")"
if ! [[ "$RULE_COUNT" =~ ^[0-9]+$ ]] || (( RULE_COUNT == 0 )); then
  echo "[cuda-bench:FAIL] arch '${ARCH}' not found or has 0 rules in ${FLOORS_JSON}" >&2
  exit 1
fi

TMP_LOG=""
cleanup() {
  if [[ -n "$TMP_LOG" && -f "$TMP_LOG" ]]; then
    rm -f "$TMP_LOG"
  fi
}
trap cleanup EXIT

LOG_FILE=""
if [[ -n "$FROM_LOG" ]]; then
  if [[ ! -r "$FROM_LOG" ]]; then
    echo "[cuda-bench:FAIL] log file not readable: ${FROM_LOG}" >&2
    exit 1
  fi
  LOG_FILE="$FROM_LOG"
else
  TEST_DIR="${ESV_ROOT}/build/tests/${ARCH}"
  if [[ ! -d "$TEST_DIR" ]]; then
    echo "[cuda-bench:FAIL] test binary directory not found: ${TEST_DIR}" >&2
    exit 1
  fi
  BINS=()
  for f in "${TEST_DIR}"/test_*; do
    if [[ -f "$f" && -x "$f" ]]; then
      BINS+=("$f")
    fi
  done
  if (( ${#BINS[@]} < 5 )); then
    echo "[cuda-bench:FAIL] expected at least 5 executable test_* binaries in ${TEST_DIR}, found ${#BINS[@]}" >&2
    exit 1
  fi
  TMP_LOG="$(mktemp /tmp/esv_cuda_microbench_XXXXXX.log)"
  LOG_FILE="$TMP_LOG"
  for bin in "${BINS[@]}"; do
    echo "[cuda-bench] Running ${bin} --bench..."
    if ! "$bin" --bench >>"$LOG_FILE" 2>&1; then
      echo "[cuda-bench:FAIL] test binary failed: ${bin} --bench" >&2
      tail -n 30 "$LOG_FILE" >&2 || true
      exit 1
    fi
  done
fi

is_number() {
  [[ "$1" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]]
}

# Parse BENCH <name> <value> lines into an associative array (last occurrence wins if repeated).
declare -A OBSERVED=()
while IFS=$'\t' read -r b_name b_val; do
  [[ -n "$b_name" ]] && OBSERVED["$b_name"]="$b_val"
done < <(awk '
  $1 == "BENCH" && NF >= 3 {
    if ($3 ~ /^[-+]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/) {
      printf "%s\t%s\n", $2, $3
    }
  }
' "$LOG_FILE")

printf '\n=== CUDA Microbenchmark Gate (%s) ===\n' "$ARCH"
printf 'Floors: %s\n' "$FLOORS_JSON"
printf 'Source: %s\n' "$LOG_FILE"
printf '%-32s %12s %14s %8s\n' "METRIC" "OBSERVED" "FLOOR" "STATUS"
printf '%-32s %12s %14s %8s\n' "--------------------------------" "------------" "--------------" "--------"

FAILS=0
CHECKED=0

while IFS=$'\t' read -r m_name op floor; do
  CHECKED=$((CHECKED + 1))
  floor_str="${op} ${floor}"
  status="PASS"
  reason=""

  if [[ -z "${OBSERVED[$m_name]+x}" ]] || ! is_number "${OBSERVED[$m_name]}"; then
    status="FAIL"
    reason="missing"
    obs_disp="MISSING"
  else
    obs_disp="${OBSERVED[$m_name]}"
    if ! is_number "$floor"; then
      status="FAIL"
      reason="invalid floor"
    else
      case "$op" in
        "<=")
          awk -v o="$obs_disp" -v f="$floor" 'BEGIN{exit !((o + 0.0) <= (f + 0.0))}' || { status="FAIL"; reason="above floor"; }
          ;;
        ">=")
          awk -v o="$obs_disp" -v f="$floor" 'BEGIN{exit !((o + 0.0) >= (f + 0.0))}' || { status="FAIL"; reason="below floor"; }
          ;;
        "==")
          awk -v o="$obs_disp" -v f="$floor" 'BEGIN{exit !((o + 0.0) == (f + 0.0))}' || { status="FAIL"; reason="not equal"; }
          ;;
        *)
          status="FAIL"
          reason="bad op:${op}"
          ;;
      esac
    fi
  fi

  if [[ "$status" != "PASS" ]]; then
    FAILS=$((FAILS + 1))
    printf '%-32s %12s %14s %8s  (%s)\n' "$m_name" "$obs_disp" "$floor_str" "$status" "$reason"
  else
    printf '%-32s %12s %14s %8s\n' "$m_name" "$obs_disp" "$floor_str" "$status"
  fi
done < <(jq -r --arg a "$ARCH" '.arches[$a][] | [.metric, .op, (.floor | tostring)] | @tsv' "$FLOORS_JSON")

if (( CHECKED == 0 )); then
  echo "[cuda-bench:FAIL] zero rules evaluated for arch '${ARCH}'" >&2
  exit 1
fi

if (( FAILS > 0 )); then
  echo "[cuda-bench:FAIL] ${FAILS}/${CHECKED} microbench metrics failed for '${ARCH}'" >&2
  exit 1
fi

echo "[cuda-bench:PASS] ${CHECKED}/${CHECKED} microbench metrics passed for '${ARCH}'"
