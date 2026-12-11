#!/usr/bin/env bash
# check_perf_regression.sh — Enforce absolute performance floors and optional baseline
# relative regression limits on benchmark report JSONs.
# Pure bash + jq + awk.
set -euo pipefail
trap 'echo "[perf-gate:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  echo "Usage: $0 <suite_key> <report_json> [floors_json] [baseline_json]" >&2
  exit 1
}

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
      case "$op" in
        ">=")
          awk -v o="$obs_raw" -v f="$floor" 'BEGIN{exit !((o + 0.0) >= (f + 0.0))}' || { status="FAIL"; reason="below floor"; }
          ;;
        "<=")
          awk -v o="$obs_raw" -v f="$floor" 'BEGIN{exit !((o + 0.0) <= (f + 0.0))}' || { status="FAIL"; reason="above floor"; }
          ;;
        "==")
          awk -v o="$obs_raw" -v f="$floor" 'BEGIN{exit !((o + 0.0) == (f + 0.0))}' || { status="FAIL"; reason="not equal"; }
          ;;
        *)
          status="FAIL"
          reason="bad op:${op}"
          ;;
      esac
    fi

    if (( HAS_BASELINE == 1 )) && [[ "$max_rel" != "null" ]] && is_number "$max_rel"; then
      base_raw="$(jq -r "(${jq_path}) | if . == null then \"__NULL__\" elif (type == \"number\") then tostring else \"__NONNUM__\" end" "$BASELINE_JSON" 2>/dev/null || printf '__ERR__')"
      if is_number "$base_raw" && awk -v b="$base_raw" 'BEGIN{exit !((b + 0.0) > 0.0)}'; then
        delta_str="$(awk -v o="$obs_raw" -v b="$base_raw" 'BEGIN{printf "%+.2f%%", ((o - b) / b) * 100.0}')"
        case "$op" in
          ">=")
            if ! awk -v o="$obs_raw" -v b="$base_raw" -v m="$max_rel" 'BEGIN{exit !((o + 0.0) >= (b + 0.0) * (1.0 - (m + 0.0) / 100.0))}'; then
              status="FAIL"
              reason="rel drop >${max_rel}%"
            fi
            ;;
          "<=")
            if ! awk -v o="$obs_raw" -v b="$base_raw" -v m="$max_rel" 'BEGIN{exit !((o + 0.0) <= (b + 0.0) * (1.0 + (m + 0.0) / 100.0))}'; then
              status="FAIL"
              reason="rel spike >${max_rel}%"
            fi
            ;;
          "==")
            if ! awk -v o="$obs_raw" -v b="$base_raw" 'BEGIN{exit !((o + 0.0) == (b + 0.0))}'; then
              status="FAIL"
              reason="baseline mismatch"
            fi
            ;;
        esac
      else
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

if (( CHECKED == 0 )); then
  echo "[perf-gate:FAIL] zero rules evaluated for suite '${SUITE_KEY}'" >&2
  exit 1
fi

if (( FAILS > 0 )); then
  echo "[perf-gate:FAIL] ${FAILS}/${CHECKED} metrics failed for suite '${SUITE_KEY}'" >&2
  exit 1
fi

echo "[perf-gate:PASS] ${CHECKED}/${CHECKED} metrics passed for suite '${SUITE_KEY}'"
