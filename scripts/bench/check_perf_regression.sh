#!/usr/bin/env bash
# check_perf_regression.sh — Enforce absolute performance floors, baseline relative
# regression limits, and host/statistical integrity (via compare_bench.sh single source):
# A-B-B-A drift, Tukey central-only (raw p99 preserved), Scott-half mValue, Welch t / MWU / TOST,
# clocksource == tsc, constant_tsc/nonstop_tsc, and >=100x timer granularity.
# Pure bash + jq + awk (zero dynamic interpreters).
set -euo pipefail
trap 'echo "[perf-gate:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
COMPARE_SH="${SCRIPT_DIR}/compare_bench.sh"

ALPHA="0.05"
MAX_DRIFT_PCT="3.0"
STAT_THRESHOLD="2.0"
CLOCKSOURCE_FILE="/sys/devices/system/clocksource/clocksource0/current_clocksource"
CPUINFO_FILE="/proc/cpuinfo"
TIMER_RES_NS=""
MIN_SAMPLE_NS=""
STRICT_HOST_CHECKS=0
SELF_TEST=0

usage() {
  echo "Usage: $0 [options] <suite_key> <report_json> [floors_json] [baseline_json] | --self-test" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --alpha) ALPHA="$2"; shift 2 ;;
    --max-drift-pct) MAX_DRIFT_PCT="$2"; shift 2 ;;
    --threshold) STAT_THRESHOLD="$2"; shift 2 ;;
    --clocksource-file) CLOCKSOURCE_FILE="$2"; shift 2 ;;
    --cpuinfo-file) CPUINFO_FILE="$2"; shift 2 ;;
    --timer-res-ns) TIMER_RES_NS="$2"; shift 2 ;;
    --min-sample-ns) MIN_SAMPLE_NS="$2"; shift 2 ;;
    --strict-host-checks) STRICT_HOST_CHECKS=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) usage ;;
    *) break ;;
  esac
done

run_self_test() {
  local tmp="" pass=0 fail=0 rc=0 out=""
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/es_pr_st_XXXXXX")"
  trap 'rm -rf "$tmp"' RETURN
  printf 'tsc\n' > "${tmp}/cs_ok"
  printf 'hpet\n' > "${tmp}/cs_bad"
  printf 'flags : fpu constant_tsc nonstop_tsc\n' > "${tmp}/cpu_ok"
  cat > "${tmp}/floors.json" <<'EOF'
{"suites":{"s":[{"name":"tps","jq_path":".metrics.tps","op":">=","floor":100,"max_rel_drop_pct":5.0}]}}
EOF
  cat > "${tmp}/base.json" <<'EOF'
{"metrics":{"tps":200},"timer_res_ns":1000,"wall_ms_samples":[10.0,10.1,9.9,10.0,10.04,9.96,10.02,9.98,10.01,9.99,10.02,9.98,10.03,9.97,10.0,10.0,10.01,9.99,10.02,9.98],"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.0},{"label":"B","value":10.03},{"label":"A","value":10.01}]}
EOF
  cat > "${tmp}/cand_ok.json" <<'EOF'
{"metrics":{"tps":201},"timer_res_ns":1000,"wall_ms_samples":[10.01,10.08,9.92,10.0,10.03,9.97,10.01,9.99,10.02,9.98,10.0,10.0,10.03,9.97,10.01,9.99,10.02,9.98,10.0,10.0],"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.01},{"label":"B","value":10.02},{"label":"A","value":10.02}]}
EOF
  cat > "${tmp}/cand_drift.json" <<'EOF'
{"metrics":{"tps":201},"timer_res_ns":1000,"wall_ms_samples":[10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0],"abba_blocks":[{"label":"A","value":10.0},{"label":"B","value":10.0},{"label":"B","value":10.8},{"label":"A","value":10.8}]}
EOF
  if out="$(bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --strict-host-checks s "${tmp}/cand_ok.json" "${tmp}/floors.json" "${tmp}/base.json" 2>&1)"; then
    pass=$((pass + 1)); echo "[PASS] st: check_perf_regression positive control"
  else
    fail=$((fail + 1)); echo "[FAIL] st: positive control failed: ${out}" >&2
  fi
  rc=0
  bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_bad" --cpuinfo-file "${tmp}/cpu_ok" s "${tmp}/cand_ok.json" "${tmp}/floors.json" "${tmp}/base.json" >/dev/null 2>&1 || rc=$?
  if (( rc != 0 )); then
    pass=$((pass + 1))
    echo "[PASS] st: non-tsc clocksource rejected"
  else
    fail=$((fail + 1))
    echo "[FAIL] st: non-tsc accepted" >&2
  fi
  rc=0
  bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" s "${tmp}/cand_drift.json" "${tmp}/floors.json" "${tmp}/base.json" >/dev/null 2>&1 || rc=$?
  if (( rc != 0 )); then
    pass=$((pass + 1))
    echo "[PASS] st: ABBA drift rejected"
  else
    fail=$((fail + 1))
    echo "[FAIL] st: ABBA drift accepted" >&2
  fi
  rc=0
  bash "$SCRIPT_PATH" --clocksource-file "${tmp}/cs_ok" --cpuinfo-file "${tmp}/cpu_ok" --timer-res-ns 200000 s "${tmp}/cand_ok.json" "${tmp}/floors.json" "${tmp}/base.json" >/dev/null 2>&1 || rc=$?
  if (( rc != 0 )); then
    pass=$((pass + 1))
    echo "[PASS] st: <100x timer granularity rejected"
  else
    fail=$((fail + 1))
    echo "[FAIL] st: <100x granularity accepted" >&2
  fi
  echo "=== check_perf_regression.sh self-test: PASS=${pass} FAIL=${fail} ==="
  (( fail == 0 ))
}

if (( SELF_TEST == 1 )); then
  run_self_test
  exit $?
fi

(( $# >= 2 && $# <= 4 )) || usage

SUITE_KEY="$1"
REPORT_JSON="$2"
FLOORS_JSON="${3:-${SCRIPT_DIR}/perf_floors.json}"
BASELINE_EXPLICIT=0
if (( $# >= 4 )) && [[ -n "$4" ]]; then
  BASELINE_JSON="$4"
  BASELINE_EXPLICIT=1
else
  BASELINE_JSON="${SCRIPT_DIR}/baselines/${SUITE_KEY}.json"
fi

if [[ ! -x "$COMPARE_SH" && ! -f "$COMPARE_SH" ]]; then
  echo "[perf-gate:FAIL] missing shared statistical helper: ${COMPARE_SH}" >&2
  exit 1
fi

if [[ ! -r "$REPORT_JSON" ]]; then
  echo "[perf-gate:FAIL] report JSON not readable: ${REPORT_JSON}" >&2
  exit 1
fi
if [[ ! -r "$FLOORS_JSON" ]]; then
  echo "[perf-gate:FAIL] floors JSON not readable: ${FLOORS_JSON}" >&2
  exit 1
fi
if ! jq -e 'type == "object"' "$REPORT_JSON" >/dev/null 2>&1; then
  echo "[perf-gate:FAIL] invalid report JSON: ${REPORT_JSON}" >&2
  exit 1
fi
if ! jq -e 'type == "object"' "$FLOORS_JSON" >/dev/null 2>&1; then
  echo "[perf-gate:FAIL] invalid floors JSON: ${FLOORS_JSON}" >&2
  exit 1
fi

HAS_BASELINE=0
if [[ -r "$BASELINE_JSON" ]]; then
  if ! jq -e 'type == "object"' "$BASELINE_JSON" >/dev/null 2>&1; then
    echo "[perf-gate:FAIL] invalid baseline JSON: ${BASELINE_JSON}" >&2
    exit 1
  fi
  HAS_BASELINE=1
elif (( BASELINE_EXPLICIT == 1 )); then
  echo "[perf-gate:FAIL] explicit baseline JSON not readable: ${BASELINE_JSON}" >&2
  exit 1
fi

# Assert extracted metric list for suite_key is non-empty.
RULE_COUNT="$(jq -r --arg s "$SUITE_KEY" '(.suites[$s] // []) | if type == "array" then length else 0 end' "$FLOORS_JSON")"
if ! [[ "$RULE_COUNT" =~ ^[0-9]+$ ]] || (( RULE_COUNT == 0 )); then
  echo "[perf-gate:FAIL] suite '${SUITE_KEY}' not found or has 0 rules in ${FLOORS_JSON}" >&2
  exit 1
fi

is_number() {
  [[ "$1" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]]
}

printf '\n=== Performance Regression Gate: %s ===\n' "$SUITE_KEY"
printf 'Report:   %s\n' "$REPORT_JSON"
printf 'Floors:   %s\n' "$FLOORS_JSON"
if (( HAS_BASELINE == 1 )); then
  printf 'Baseline: %s\n' "$BASELINE_JSON"
else
  printf 'Baseline: (none)\n'
fi
printf '%-30s %12s %14s %18s %8s\n' "METRIC" "OBSERVED" "FLOOR" "BASELINE_DELTA" "STATUS"
printf '%-30s %12s %14s %18s %8s\n' "------------------------------" "------------" "--------------" "------------------" "--------"

FAILS=0
CHECKED=0

while IFS=$'\t' read -r m_name jq_path op floor max_rel; do
  CHECKED=$((CHECKED + 1))
  obs_raw="$(jq -r "(${jq_path}) | if . == null then \"__NULL__\" elif (type == \"number\") then tostring else \"__NONNUM__\" end" "$REPORT_JSON" 2>/dev/null || printf '__ERR__')"
  floor_str="${op} ${floor}"
  delta_str="n/a"
  status="PASS"
  reason=""

  if [[ "$obs_raw" == "__NULL__" || "$obs_raw" == "__NONNUM__" || "$obs_raw" == "__ERR__" ]] || ! is_number "$obs_raw"; then
    status="FAIL"
    reason="missing/non-numeric"
    obs_disp="MISSING"
  else
    obs_disp="$obs_raw"
    if ! is_number "$floor"; then
      status="FAIL"
      reason="invalid floor"
    else
      awk_rc=0
      case "$op" in
        ">=")
          awk -v o="$obs_raw" -v f="$floor" 'BEGIN{exit !((o + 0.0) >= (f + 0.0))}' || awk_rc=$?
          if (( awk_rc >= 2 )); then
            status="FAIL"
            reason="awk_err:${awk_rc}"
          elif (( awk_rc == 1 )); then
            status="FAIL"
            reason="below floor"
          fi
          ;;
        "<=")
          awk -v o="$obs_raw" -v f="$floor" 'BEGIN{exit !((o + 0.0) <= (f + 0.0))}' || awk_rc=$?
          if (( awk_rc >= 2 )); then
            status="FAIL"
            reason="awk_err:${awk_rc}"
          elif (( awk_rc == 1 )); then
            status="FAIL"
            reason="above floor"
          fi
          ;;
        "==")
          awk -v o="$obs_raw" -v f="$floor" 'BEGIN{exit !((o + 0.0) == (f + 0.0))}' || awk_rc=$?
          if (( awk_rc >= 2 )); then
            status="FAIL"
            reason="awk_err:${awk_rc}"
          elif (( awk_rc == 1 )); then
            status="FAIL"
            reason="not equal"
          fi
          ;;
        *)
          status="FAIL"
          reason="bad op:${op}"
          ;;
      esac
    fi

    if (( HAS_BASELINE == 1 )) && [[ "$max_rel" != "null" ]] && is_number "$max_rel"; then
      base_raw="$(jq -r "(${jq_path}) | if . == null then \"__NULL__\" elif (type == \"number\") then tostring else \"__NONNUM__\" end" "$BASELINE_JSON" 2>/dev/null || printf '__ERR__')"
      bpos_rc=0
      if is_number "$base_raw"; then
        awk -v b="$base_raw" 'BEGIN{exit !((b + 0.0) > 0.0)}' || bpos_rc=$?
        if (( bpos_rc >= 2 )); then
          status="FAIL"
          reason="awk_err:${bpos_rc}"
          delta_str="err"
        fi
      else
        bpos_rc=1
      fi
      if (( bpos_rc == 0 )); then
        delta_str="$(awk -v o="$obs_raw" -v b="$base_raw" 'BEGIN{printf "%+.2f%%", ((o - b) / b) * 100.0}')"
        rel_rc=0
        case "$op" in
          ">=")
            awk -v o="$obs_raw" -v b="$base_raw" -v m="$max_rel" 'BEGIN{exit !((o + 0.0) >= (b + 0.0) * (1.0 - (m + 0.0) / 100.0))}' || rel_rc=$?
            if (( rel_rc >= 2 )); then
              status="FAIL"
              reason="awk_err:${rel_rc}"
            elif (( rel_rc == 1 )); then
              status="FAIL"
              reason="rel drop >${max_rel}%"
            fi
            ;;
          "<=")
            awk -v o="$obs_raw" -v b="$base_raw" -v m="$max_rel" 'BEGIN{exit !((o + 0.0) <= (b + 0.0) * (1.0 + (m + 0.0) / 100.0))}' || rel_rc=$?
            if (( rel_rc >= 2 )); then
              status="FAIL"
              reason="awk_err:${rel_rc}"
            elif (( rel_rc == 1 )); then
              status="FAIL"
              reason="rel spike >${max_rel}%"
            fi
            ;;
          "==")
            awk -v o="$obs_raw" -v b="$base_raw" 'BEGIN{exit !((o + 0.0) == (b + 0.0))}' || rel_rc=$?
            if (( rel_rc >= 2 )); then
              status="FAIL"
              reason="awk_err:${rel_rc}"
            elif (( rel_rc == 1 )); then
              status="FAIL"
              reason="baseline mismatch"
            fi
            ;;
        esac
      elif (( bpos_rc == 1 )); then
        delta_str="base:missing"
      fi
    fi
  fi

  if [[ "$status" != "PASS" ]]; then
    FAILS=$((FAILS + 1))
    printf '%-30s %12s %14s %18s %8s  (%s)\n' "$m_name" "$obs_disp" "$floor_str" "$delta_str" "$status" "$reason"
  else
    printf '%-30s %12s %14s %18s %8s\n' "$m_name" "$obs_disp" "$floor_str" "$delta_str" "$status"
  fi
done < <(jq -r --arg s "$SUITE_KEY" '.suites[$s][] | [.name, .jq_path, .op, (.floor | tostring), (if has("max_rel_drop_pct") and .max_rel_drop_pct != null then (.max_rel_drop_pct | tostring) else "null" end)] | @tsv' "$FLOORS_JSON")

# Delegate statistical & host-timer integrity checks to compare_bench.sh (single source of truth).
shared_args=(
  --threshold "$STAT_THRESHOLD"
  --alpha "$ALPHA"
  --max-drift-pct "$MAX_DRIFT_PCT"
  --clocksource-file "$CLOCKSOURCE_FILE"
  --cpuinfo-file "$CPUINFO_FILE"
)
[[ -n "$TIMER_RES_NS" ]] && shared_args+=(--timer-res-ns "$TIMER_RES_NS")
[[ -n "$MIN_SAMPLE_NS" ]] && shared_args+=(--min-sample-ns "$MIN_SAMPLE_NS")
(( STRICT_HOST_CHECKS == 1 )) && shared_args+=(--strict-host-checks)

if (( HAS_BASELINE == 1 )); then
  if ! bash "$COMPARE_SH" "${shared_args[@]}" --stat-analyze "$BASELINE_JSON" "$REPORT_JSON"; then
    FAILS=$((FAILS + 1))
  fi
else
  if ! bash "$COMPARE_SH" "${shared_args[@]}" --check-host "$REPORT_JSON"; then
    FAILS=$((FAILS + 1))
  fi
fi

if (( CHECKED == 0 )); then
  echo "[perf-gate:FAIL] zero rules evaluated for suite '${SUITE_KEY}'" >&2
  exit 1
fi

if (( FAILS > 0 )); then
  echo "[perf-gate:FAIL] ${FAILS}/${CHECKED} metrics/checks failed for suite '${SUITE_KEY}'" >&2
  exit 1
fi

echo "[perf-gate:PASS] ${CHECKED}/${CHECKED} metrics + host/stat checks passed for suite '${SUITE_KEY}'"
