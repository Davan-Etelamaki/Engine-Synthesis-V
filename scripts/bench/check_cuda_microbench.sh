#!/usr/bin/env bash
# check_cuda_microbench.sh — Run CUDA --bench tests (or parse a saved log) and enforce
# per-arch microbenchmark floors from cuda_microbench_floors.json.
# Pure bash + jq + awk.
set -euo pipefail
trap 'echo "[cuda-bench:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ESV_ROOT="${ESV_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

usage() {
  echo "Usage: $0 [--filter <subdir>] <arch> [floors_json]" >&2
  echo "       $0 --from-log <log_file> <arch> [floors_json]" >&2
  echo "       $0 --self-test" >&2
  exit 1
}

run_self_test() {
  local self_bin="${BASH_SOURCE[0]}"
  local tmp_dir=""
  tmp_dir="$(mktemp -d /tmp/esv_cuda_mb_selftest_XXXXXX)"
  trap 'rm -rf "${tmp_dir}"' RETURN

  local floors="${tmp_dir}/floors.json"
  cat >"$floors" <<'EOF'
{
  "schema_version": 1,
  "arches": {
    "sm_test": [
      { "metric": "m_gbs", "op": ">=", "floor": 100.0 },
      { "metric": "m_us", "op": "<=", "floor": 20.0 },
      { "metric": "m_eq", "op": "==", "floor": 0 }
    ]
  }
}
EOF

  # Positive control 1: --from-log with all metrics passing
  local log_ok="${tmp_dir}/ok.log"
  cat >"$log_ok" <<'EOF'
BENCH m_gbs 125.5
BENCH m_us 14.2
BENCH m_eq 0
EOF
  bash "$self_bin" --from-log "$log_ok" sm_test "$floors" >/dev/null

  # Positive control 2: recursive discovery + --filter + LD_LIBRARY_PATH propagation
  local fake_root="${tmp_dir}/esv"
  local bin_dir="${fake_root}/build/tests/sm_test/nemochonk"
  mkdir -p "${fake_root}/bin" "$bin_dir" "${fake_root}/build/tests/sm_test/empty"
  cat >"${bin_dir}/test_fake_nc" <<'EOF'
#!/usr/bin/env bash
if [[ "${LD_LIBRARY_PATH:-}" != *"/esv/bin"* ]]; then
  echo "LD_LIBRARY_PATH missing ESV_ROOT/bin: ${LD_LIBRARY_PATH:-}" >&2
  exit 2
fi
echo "BENCH m_gbs 110.0"
echo "BENCH m_us 15.0"
echo "BENCH m_eq 0"
EOF
  chmod +x "${bin_dir}/test_fake_nc"
  ESV_ROOT="$fake_root" bash "$self_bin" --filter nemochonk sm_test "$floors" >/dev/null

  # Sabotage 1: missing metric -> must fail RED
  local log_miss="${tmp_dir}/miss.log"
  printf 'BENCH m_gbs 125.5\nBENCH m_eq 0\n' >"$log_miss"
  local out_miss="" rc_miss=0
  set +e
  out_miss="$(bash "$self_bin" --from-log "$log_miss" sm_test "$floors" 2>&1)"
  rc_miss=$?
  set -e
  if (( rc_miss == 0 )) || ! grep -q "missing" <<<"$out_miss"; then
    echo "[cuda-bench:SELF-TEST FAIL] missing metric did not fail RED (rc=${rc_miss})" >&2
    return 1
  fi

  # Sabotage 2: >= below floor -> must fail RED
  local log_low="${tmp_dir}/low.log"
  printf 'BENCH m_gbs 99.9\nBENCH m_us 14.2\nBENCH m_eq 0\n' >"$log_low"
  local out_low="" rc_low=0
  set +e
  out_low="$(bash "$self_bin" --from-log "$log_low" sm_test "$floors" 2>&1)"
  rc_low=$?
  set -e
  if (( rc_low == 0 )) || ! grep -q "below floor" <<<"$out_low"; then
    echo "[cuda-bench:SELF-TEST FAIL] >= below floor did not fail RED (rc=${rc_low})" >&2
    return 1
  fi

  # Sabotage 3: <= above floor -> must fail RED
  local log_high="${tmp_dir}/high.log"
  printf 'BENCH m_gbs 125.5\nBENCH m_us 20.1\nBENCH m_eq 0\n' >"$log_high"
  local out_high="" rc_high=0
  set +e
  out_high="$(bash "$self_bin" --from-log "$log_high" sm_test "$floors" 2>&1)"
  rc_high=$?
  set -e
  if (( rc_high == 0 )) || ! grep -q "above floor" <<<"$out_high"; then
    echo "[cuda-bench:SELF-TEST FAIL] <= above floor did not fail RED (rc=${rc_high})" >&2
    return 1
  fi

  # Sabotage 4: zero binaries found -> must fail RED
  local out_zero="" rc_zero=0
  set +e
  out_zero="$(ESV_ROOT="$fake_root" bash "$self_bin" --filter empty sm_test "$floors" 2>&1)"
  rc_zero=$?
  set -e
  if (( rc_zero == 0 )) || ! grep -q "found 0" <<<"$out_zero"; then
    echo "[cuda-bench:SELF-TEST FAIL] zero binaries did not fail RED (rc=${rc_zero})" >&2
    return 1
  fi

  echo "=== check_cuda_microbench.sh --self-test ==="
  echo "  [PASS] Positive control: --from-log (all rules pass)"
  echo "  [PASS] Positive control: recursive find + --filter nemochonk + LD_LIBRARY_PATH"
  echo "  [PASS] Sabotage RED: missing metric"
  echo "  [PASS] Sabotage RED: >= below floor"
  echo "  [PASS] Sabotage RED: <= above floor"
  echo "  [PASS] Sabotage RED: zero binaries found"
  echo "[cuda-bench:SELF-TEST PASS]"
}

FROM_LOG=""
FILTER=""
GPU_DRIFT_GATE=0
POSITIONAL=()
while (( $# > 0 )); do
  case "$1" in
    --self-test)
      run_self_test
      exit 0
      ;;
    --gpu-drift-gate)
      GPU_DRIFT_GATE=1
      shift
      ;;
    --from-log)
      (( $# >= 2 )) || usage
      FROM_LOG="$2"
      shift 2
      ;;
    --filter)
      (( $# >= 2 )) || usage
      FILTER="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "[cuda-bench:FAIL] unknown option: $1" >&2
      usage
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ -n "$FILTER" && "$FILTER" == *".."* ]]; then
  echo "[cuda-bench:FAIL] invalid --filter path: ${FILTER}" >&2
  exit 1
fi

(( ${#POSITIONAL[@]} >= 1 && ${#POSITIONAL[@]} <= 2 )) || usage
ARCH="${POSITIONAL[0]}"
FLOORS_JSON="${POSITIONAL[1]:-${SCRIPT_DIR}/cuda_microbench_floors.json}"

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
  if [[ -n "$FILTER" ]]; then
    TEST_DIR="${TEST_DIR}/${FILTER}"
  fi
  if [[ ! -d "$TEST_DIR" ]]; then
    echo "[cuda-bench:FAIL] test binary directory not found: ${TEST_DIR}" >&2
    exit 1
  fi
  BINS=()
  while IFS= read -r f; do
    [[ -n "$f" ]] && BINS+=("$f")
  done < <(find "${TEST_DIR}" -type f -name 'test_*' -executable | sort)
  MIN_BINS=5
  if [[ -n "$FILTER" ]]; then
    MIN_BINS=1
  fi
  if (( ${#BINS[@]} < MIN_BINS )); then
    echo "[cuda-bench:FAIL] expected at least ${MIN_BINS} executable test_* binaries in ${TEST_DIR}, found ${#BINS[@]}" >&2
    exit 1
  fi
  TMP_LOG="$(mktemp /tmp/esv_cuda_microbench_XXXXXX.log)"
  LOG_FILE="$TMP_LOG"
  RUN_LD_LIB="${ESV_ROOT}/bin${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  PROC_BENCH_BIN="${ESV_ROOT}/bin/es-proc-bench"
  for bin in "${BINS[@]}"; do
    echo "[cuda-bench] Running ${bin} --bench..."
    if [[ "$GPU_DRIFT_GATE" -eq 1 && -x "$PROC_BENCH_BIN" ]]; then
      if ! LD_LIBRARY_PATH="$RUN_LD_LIB" "$PROC_BENCH_BIN" --min-samples 1 --warmup 0 --duration-ms 0 --gpu-drift-gate -- "$bin" --bench >>"$LOG_FILE" 2>&1; then
        echo "[cuda-bench:FAIL] es-proc-bench --gpu-drift-gate failed for: ${bin} --bench" >&2
        tail -n 30 "$LOG_FILE" >&2 || true
        exit 1
      fi
    elif ! LD_LIBRARY_PATH="$RUN_LD_LIB" "$bin" --bench >>"$LOG_FILE" 2>&1; then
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
