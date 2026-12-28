#!/usr/bin/env bash
# compare_bench.sh — Pure jq + awk benchmark comparator with regression gating.
# Usage: compare_bench.sh [--threshold PCT] <baseline.json> <candidate.json>
set -euo pipefail
trap 'echo "[compare:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

THRESHOLD="2.0"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threshold) THRESHOLD="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--threshold PCT] <baseline.json> <candidate.json>"
      exit 0 ;;
    *) break ;;
  esac
done

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 [--threshold PCT] <baseline.json> <candidate.json>" >&2
  exit 2
fi

BASE_JSON="$1"
CAND_JSON="$2"
[[ -r "$BASE_JSON" ]] || { echo "[compare] ERROR: cannot read $BASE_JSON" >&2; exit 2; }
[[ -r "$CAND_JSON" ]] || { echo "[compare] ERROR: cannot read $CAND_JSON" >&2; exit 2; }

# Metric specs: key|direction (higher=higher-is-better, lower=lower-is-better)|unit
METRIC_SPECS=(
  "boot_ms|lower|ms"
  "kv_pool_tokens|higher|tok"
  "d0_long_decode_tps|higher|tok/s"
  "d0_long_ttft_ms|lower|ms"
  "d0_long_itl_p50_ms|lower|ms"
  "d0_long_itl_p95_ms|lower|ms"
  "prefill_cold_ms|lower|ms"
  "prefill_cold_tps|higher|tok/s"
  "prefill_cold_e2e_ms|lower|ms"
  "prefill_warm_ttft_ms|lower|ms"
  "prefill_cache_speedup|info|x"
  "d2_ev_off_decode_tps|higher|tok/s"
  "d3_ev_off_decode_tps|higher|tok/s"
  "d3_ev_off_accept_pct|higher|%"
  "d3_ev_off_speedup|higher|x"
  "d3_ev_on_decode_tps|higher|tok/s"
  "d3_ev_on_accept_pct|higher|%"
  "d3_ev_on_speedup|higher|x"
  "lane2_agg_tps|higher|tok/s"
  "lane4_agg_tps|higher|tok/s"
  "warm_long_decode_tps|higher|tok/s"
  "warm_long_ttft_ms|lower|ms"
  "warm_long_itl_p50_ms|lower|ms"
  "warm_long_itl_p95_ms|lower|ms"
  "prefill_2k_ms|lower|ms"
  "prefill_2k_tps|higher|tok/s"
)

base_meta="$(jq -r '"\(.host // "?") (\(.arch // "?")) sha=\(.sha12 // "?") ts=\(.timestamp // "?")"' "$BASE_JSON")"
cand_meta="$(jq -r '"\(.host // "?") (\(.arch // "?")) sha=\(.sha12 // "?") ts=\(.timestamp // "?")"' "$CAND_JSON")"

echo "### Benchmark Comparison (regression threshold: ${THRESHOLD}%)"
echo "- **Baseline**: \`${BASE_JSON}\` — ${base_meta}"
echo "- **Candidate**: \`${CAND_JSON}\` — ${cand_meta}"
echo ""
echo "| Metric | Baseline | Candidate | Delta % | Verdict |"
echo "|---|---:|---:|---:|---|"

regressions=0
compared=0

for spec in "${METRIC_SPECS[@]}"; do
  IFS='|' read -r key dir unit <<<"$spec"
  bhas="$(jq -r --arg k "$key" 'if (.metrics | type) == "object" and (.metrics | has($k)) then "1" else "0" end' "$BASE_JSON")"
  chas="$(jq -r --arg k "$key" 'if (.metrics | type) == "object" and (.metrics | has($k)) then "1" else "0" end' "$CAND_JSON")"
  if [[ "$bhas" != "$chas" ]]; then
    echo "[compare] ERROR: metric '${key}' missing in $([[ "$bhas" == "0" ]] && echo "baseline" || echo "candidate")" >&2
    exit 2
  fi
  [[ "$bhas" == "1" ]] || continue
  bval="$(jq -r --arg k "$key" '.metrics[$k] | if type == "number" then tostring else "NON_NUMERIC" end' "$BASE_JSON")"
  cval="$(jq -r --arg k "$key" '.metrics[$k] | if type == "number" then tostring else "NON_NUMERIC" end' "$CAND_JSON")"
  if [[ ! "$bval" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ || ! "$cval" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]]; then
    echo "[compare] ERROR: non-numeric metric '${key}' (baseline=${bval}, candidate=${cval})" >&2
    exit 2
  fi

  compared=$((compared + 1))
  res="$(awk -v b="$bval" -v c="$cval" -v dir="$dir" -v thr="$THRESHOLD" 'BEGIN {
    if (b == 0) {
      delta = (c == 0) ? 0.0 : 100.0
    } else {
      delta = ((c - b) / b) * 100.0
    }
    verdict = "OK"
    if (dir == "info") {
      verdict = "INFO"
    } else if (dir == "higher") {
      if (delta < -thr) verdict = "REGRESSION"
      else if (delta > thr) verdict = "IMPROVED"
    } else {
      if (delta > thr) verdict = "REGRESSION"
      else if (delta < -thr) verdict = "IMPROVED"
    }
    printf "%.2f|%s\n", delta, verdict
  }')"
  IFS='|' read -r delta verdict <<<"$res"
  sign=""
  awk_rc=0
  if awk -v d="$delta" 'BEGIN{exit !(d > 0)}'; then
    sign="+"
  else
    awk_rc=$?
    if [[ "${awk_rc}" -ge 2 ]]; then
      echo "ERROR: awk comparison failed rc=${awk_rc} for delta=${delta}" >&2
      exit 1
    fi
  fi
  printf '| `%s` (%s) | %.2f | %.2f | %s%s%% | **%s** |\n' "$key" "$unit" "$bval" "$cval" "$sign" "$delta" "$verdict"
  if [[ "$verdict" == "REGRESSION" ]]; then
    regressions=$((regressions + 1))
  fi
done

# Stage profile diffs (when both reports include metrics.esv_profile_stages)
stage_keys="$(jq -rn --slurpfile b "$BASE_JSON" --slurpfile c "$CAND_JSON" '
  (($b[0].metrics.esv_profile_stages // {}) | keys) as $bk |
  (($c[0].metrics.esv_profile_stages // {}) | keys) as $ck |
  ($bk - ($bk - $ck))[]
')"
if [[ -n "$stage_keys" ]]; then
  echo ""
  echo "#### Stage Profile Diff (ms)"
  echo "| Stage | Baseline | Candidate | Delta % |"
  echo "|---|---:|---:|---:|"
  while IFS= read -r sk; do
    [[ -n "$sk" ]] || continue
    sb="$(jq -r --arg k "$sk" '.metrics.esv_profile_stages[$k] // empty' "$BASE_JSON")"
    sc="$(jq -r --arg k "$sk" '.metrics.esv_profile_stages[$k] // empty' "$CAND_JSON")"
    [[ "$sb" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ && "$sc" =~ ^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]] || continue
    sdelta="$(awk -v b="$sb" -v c="$sc" 'BEGIN { if (b == 0) printf "%.2f", (c == 0 ? 0.0 : 100.0); else printf "%.2f", ((c - b) / b) * 100.0 }')"
    ssign=""
    awk_rc=0
    if awk -v d="$sdelta" 'BEGIN{exit !(d > 0)}'; then
      ssign="+"
    else
      awk_rc=$?
      if [[ "${awk_rc}" -ge 2 ]]; then
        echo "ERROR: awk comparison failed rc=${awk_rc} for stage delta=${sdelta}" >&2
        exit 1
      fi
    fi
    printf '| `%s` | %.3f | %.3f | %s%s%% |\n' "$sk" "$sb" "$sc" "$ssign" "$sdelta"
  done <<<"$stage_keys"
fi

echo ""
# Optional statistical diff via es-proc-bench when both JSON reports provide wall_ms_samples.
PROC_BENCH_BIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/bin/es-proc-bench"
if [[ -x "$PROC_BENCH_BIN" ]] && jq -e '(.wall_ms_samples | type == "array" and length >= 2)' "$BASE_JSON" >/dev/null && jq -e '(.wall_ms_samples | type == "array" and length >= 2)' "$CAND_JSON" >/dev/null; then
  echo "#### es-proc-bench Statistical Diff"
  "$PROC_BENCH_BIN" --stat-diff "$BASE_JSON" "$CAND_JSON" --threshold-pct "$THRESHOLD"
  echo ""
fi
if (( compared == 0 )); then
  echo "**ERROR**: No overlapping numeric metrics found between baseline and candidate." >&2
  exit 2
fi

cand_gates_ok="$(jq -r 'if (.gates | type) == "object" and (.gates.all_passed | type) == "boolean" then (.gates.all_passed | tostring) else "missing_or_non_bool" end' "$CAND_JSON")"
if [[ "$cand_gates_ok" != "true" ]]; then
  echo "**VERDICT: FAIL** (candidate gates.all_passed=${cand_gates_ok} != true; regressions=${regressions} across ${compared} metrics)"
  exit 1
fi

if (( regressions > 0 )); then
  echo "**VERDICT: FAIL** (${regressions} regression(s) across ${compared} metrics, threshold=${THRESHOLD}%)"
  exit 1
else
  echo "**VERDICT: PASS** (0 regressions across ${compared} metrics, threshold=${THRESHOLD}%)"
  exit 0
fi
