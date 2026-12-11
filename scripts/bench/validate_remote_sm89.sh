#!/usr/bin/env bash
# validate_remote_sm89.sh — Remote SSH single-boot validation & benchmark on sm_89 host (e.g., RTX 4090).
# Uses /tmp/engine-synthesis-v on port 8891.
# Pure bash + curl + jq + awk (event-driven waits, /proc GPU info).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

REMOTE_HOST="${REMOTE_HOST:?Set REMOTE_HOST=user@host (e.g. REMOTE_HOST=ops@gpu-host)}"
REMOTE_MODEL="${REMOTE_MODEL:?Set REMOTE_MODEL=/path/to/model_dir on remote host}"
REMOTE_SSH_KEY="${REMOTE_SSH_KEY:-}"
REMOTE_ROOT="${REMOTE_ESV_ROOT:-/tmp/engine-synthesis-v}"
REMOTE_PORT="${REMOTE_PORT:-8891}"
REMOTE_BATCH="${REMOTE_BATCH:-2}"
REMOTE_SEQ="${REMOTE_SEQ:-16384}"
REMOTE_TOTAL_KV="${REMOTE_TOTAL_KV:-32768}"
REMOTE_CACHE="${REMOTE_CACHE_MODE:-NVFP4}"
OUT_DIR="${ESV_BENCH_OUT:-${ESV_ROOT}/bench_results}"
mkdir -p "$OUT_DIR"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
if [[ -n "$REMOTE_SSH_KEY" ]]; then
  SSH_OPTS=(-i "$REMOTE_SSH_KEY" "${SSH_OPTS[@]}")
fi
TS_SLUG="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_SHA12="$(get_sha12)"
REMOTE_COMMON="/tmp/esv_bench_common_${TS_SLUG}_$$.sh"
SM89_HOST_HOST="$REMOTE_HOST"

cleanup_remote() {
  ssh "${SSH_OPTS[@]}" "$SM89_HOST_HOST" "rm -f '${REMOTE_COMMON}'" 2>/dev/null || true
}
trap cleanup_remote EXIT
trap 'cleanup_remote; exit 130' INT
trap 'cleanup_remote; exit 143' TERM

echo "[sm89-bench] Uploading common.sh to ${SM89_HOST_HOST}:${REMOTE_COMMON}..."
scp "${SSH_OPTS[@]}" -q "${SCRIPT_DIR}/common.sh" "${SM89_HOST_HOST}:${REMOTE_COMMON}"

echo "[sm89-host-bench] Running single-boot validation on ${SM89_HOST_HOST}:${REMOTE_PORT}..."
REMOTE_JSON="$(ssh "${SSH_OPTS[@]}" "$SM89_HOST_HOST" bash -s -- \
  "$REMOTE_ROOT" "$REMOTE_MODEL" "$REMOTE_PORT" "$REMOTE_BATCH" "$REMOTE_SEQ" "$REMOTE_TOTAL_KV" "$REMOTE_CACHE" "$TS_SLUG" "$LOCAL_SHA12" "$REMOTE_COMMON" <<'REMOTE_EOF'
set -euo pipefail
export ESV_ROOT="$1"
MODEL_DIR="$2"
export ESV_PORT="$3"
BATCH="$4"
SEQ="$5"
TOTAL_KV="$6"
CACHE_MODE="$7"
TS_SLUG="$8"
export ESV_SHA12_OVERRIDE="$9"
REMOTE_COMMON_PATH="${10}"
export ESV_HOST="127.0.0.1"
export ESV_BASE_URL="http://127.0.0.1:${ESV_PORT}"

# shellcheck source=/dev/null
source "$REMOTE_COMMON_PATH"

LOG_FILE="/tmp/esv_sm89-host_bench_${TS_SLUG}.log"
SERVED_NAME="sm89-host-esv"
IFS='|' read -r GPU_NAME GPU_ARCH <<<"$(detect_gpu_info)"
HOST_NAME="$(hostname -s 2>/dev/null || echo sm89-host)"

make_payload() {
  local prompt="$1" max_toks="$2"
  jq -nc --arg m "$SERVED_NAME" --arg p "$prompt" --argjson mt "$max_toks" '{
    model: $m,
    messages: [{role: "user", content: $p}],
    max_tokens: $mt,
    temperature: 0.0,
    top_k: 1,
    seed: 42,
    enable_thinking: false,
    stream: true
  }'
}

gen_prefill_2k() {
  awk 'BEGIN {
    print "Read the telemetry log below and answer the question at the end."
    for (i = 1; i <= 58; i++) {
      if (i == 29) {
        print "MARKER 029: The remote beacon identifier is AURORA-4090 and status is NOMINAL."
      }
      printf "Entry %03d: Worker lane-%d completed kernel tile %d at %.1f GB/s with cache hit ratio 0.%02d.\n",
        i, (i % 8), i * 11, 880.0 + (i % 41), 80 + (i % 19)
    }
    print "Question: What is the remote beacon identifier in MARKER 029? Reply with only the identifier."
  }'
}

start_engine "$MODEL_DIR" "$SERVED_NAME" "$BATCH" "$SEQ" "$TOTAL_KV" "$CACHE_MODE" "$LOG_FILE"
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"profile_stages":false}'

# 1. short_paris
PARIS_PROMPT="What is the capital of France? Answer in one short sentence."
PARIS_RES="$(run_sse_bench "$(make_payload "${PARIS_PROMPT}" 32)")"
PARIS_TEXT="$(jq -r '.text' <<<"$PARIS_RES")"
PARIS_OK=false
grep -qi "Paris" <<<"$PARIS_TEXT" && PARIS_OK=true

# 2. Warmup + timed warm long_form_192
LONG_PROMPT="Explain how tensor parallelism, paged KV caches, and quantized weights interact on a single 24GB GPU."
_warmup="$(run_sse_bench "$(make_payload "Warmup: ${LONG_PROMPT}" 32)")"
WARM_LONG_RES="$(run_sse_bench "$(make_payload "${LONG_PROMPT}" 192)")"
WARM_LONG_TPS="$(jq -r '.decode_tps' <<<"$WARM_LONG_RES")"
WARM_LONG_TTFT="$(jq -r '.ttft_ms' <<<"$WARM_LONG_RES")"
WARM_LONG_P50="$(jq -r '.itl_p50_ms' <<<"$WARM_LONG_RES")"
WARM_LONG_P95="$(jq -r '.itl_p95_ms' <<<"$WARM_LONG_RES")"
WARM_LONG_TOKS="$(jq -r '.completion_tokens' <<<"$WARM_LONG_RES")"

# 3. prefill_2k with needle AURORA-4090
PRE2K_RES="$(run_sse_bench "$(make_payload "$(gen_prefill_2k)" 16)")"
BENCH_AFTER="$(get_benchmark)"
PRE2K_TOK="$(jq -r '.last_prefill_tokens // 0' <<<"$BENCH_AFTER")"
PRE2K_MS="$(jq -r '.last_prefill_ms // 0' <<<"$BENCH_AFTER")"
PRE2K_TPS="$(jq -r '.last_prefill_tps // 0' <<<"$BENCH_AFTER")"
PRE2K_OK=false
grep -q "AURORA-4090" <<<"$(jq -r '.text' <<<"$PRE2K_RES")" && PRE2K_OK=true

# 4. Gate 5: d=3 Hybrid MTP (draft_tokens:3, ev_draft_enabled:true)
set_knobs '{"draft_tokens":3,"ev_draft_enabled":true,"profile_stages":false}'
_d3_warmup="$(run_sse_bench "$(make_payload "Warmup cache: ${LONG_PROMPT}" 32)")"
D3_PARIS_RES="$(run_sse_bench "$(make_payload "${PARIS_PROMPT}" 32)")"
D3_PARIS_TEXT="$(jq -r '.text' <<<"$D3_PARIS_RES")"
D3_PARIS_MATCH=false
if [[ "$D3_PARIS_TEXT" == "$PARIS_TEXT" ]]; then
  D3_PARIS_MATCH=true
else
  echo "[sm89-host-bench] PARIS_DIFF (d3_ev_on): d0=$(jq -Rs . <<<"$PARIS_TEXT") d3=$(jq -Rs . <<<"$D3_PARIS_TEXT")" >&2
fi

D3_LONG_RES="$(run_sse_bench "$(make_payload "Technical deep dive: ${LONG_PROMPT}" 192)")"
D3_TPS="$(jq -r '.decode_tps' <<<"$D3_LONG_RES")"
D3_TTFT="$(jq -r '.ttft_ms' <<<"$D3_LONG_RES")"
D3_P50="$(jq -r '.itl_p50_ms' <<<"$D3_LONG_RES")"
D3_P95="$(jq -r '.itl_p95_ms' <<<"$D3_LONG_RES")"
D3_TOKS="$(jq -r '.completion_tokens' <<<"$D3_LONG_RES")"
D3_ACC_PCT="$(jq -r '.accept_pct' <<<"$D3_LONG_RES")"
D3_ACC_TOKS="$(jq -r '.accepted_prediction_tokens' <<<"$D3_LONG_RES")"
D3_PROP_TOKS="$(jq -r '.proposed_prediction_tokens' <<<"$D3_LONG_RES")"
D3_SPEEDUP="$(awk -v d3="$D3_TPS" -v d0="$WARM_LONG_TPS" 'BEGIN{printf "%.3f", (d0 > 0) ? d3 / d0 : 0}')"

D3_ON_JSON="$(jq -nc \
  --argjson paris_match "$D3_PARIS_MATCH" \
  --argjson tps "$D3_TPS" --argjson ttft "$D3_TTFT" \
  --argjson p50 "$D3_P50" --argjson p95 "$D3_P95" \
  --argjson toks "$D3_TOKS" \
  --argjson acc_pct "$D3_ACC_PCT" --argjson acc_toks "$D3_ACC_TOKS" --argjson prop_toks "$D3_PROP_TOKS" \
  --argjson speedup "$D3_SPEEDUP" '{
    paris_exact_match: $paris_match,
    decode_tps: $tps,
    ttft_ms: $ttft,
    itl_p50_ms: $p50,
    itl_p95_ms: $p95,
    completion_tokens: $toks,
    accept_pct: $acc_pct,
    accepted_tokens: $acc_toks,
    proposed_tokens: $prop_toks,
    speedup_vs_d0: $speedup
  }')"

G5_MTP_OK=false
if [[ "$D3_PARIS_MATCH" == "true" ]] && (( D3_TOKS >= 64 && D3_PROP_TOKS > 0 )) \
  && awk -v a="$D3_ACC_PCT" 'BEGIN{exit !(a >= 50.0)}'; then
  G5_MTP_OK=true
fi

# 5. 64-step decode stage profile probe (captures real decode [ESV_PROFILE], separate from timed gates)
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"profile_stages":true}'
_prof_res="$(run_sse_bench "$(make_payload "Decode profile (${TS_SLUG}): ${LONG_PROMPT}" 64)")"
BENCH_PROF="$(get_benchmark)"
STAGES_JSON="$(parse_esv_profile "$LOG_FILE" "$BENCH_PROF")"
set_knobs '{"profile_stages":false}'
stop_engine

LONG_OK=false
(( WARM_LONG_TOKS >= 64 )) && LONG_OK=true

GATES_JSON="$(jq -nc \
  --argjson boot true --argjson paris "$PARIS_OK" --argjson long_ok "$LONG_OK" \
  --argjson pre2k "$PRE2K_OK" --argjson g5_mtp "$G5_MTP_OK" '{
    gate1_boot: $boot,
    gate2_short_paris: $paris,
    gate3_warm_long_192: $long_ok,
    gate4_prefill_2k_needle: $pre2k,
    gate5_d3_hybrid_mtp: $g5_mtp,
    all_passed: ($boot and $paris and $long_ok and $pre2k and $g5_mtp)
  }')"

METRICS_JSON="$(jq -nc \
  --argjson boot_ms "$ESV_BOOT_MS" \
  --argjson tps "$WARM_LONG_TPS" --argjson ttft "$WARM_LONG_TTFT" \
  --argjson p50 "$WARM_LONG_P50" --argjson p95 "$WARM_LONG_P95" \
  --argjson p2k_tok "$PRE2K_TOK" --argjson p2k_ms "$PRE2K_MS" --argjson p2k_tps "$PRE2K_TPS" \
  --argjson d3_on "$D3_ON_JSON" \
  --argjson stages "$STAGES_JSON" '{
    boot_ms: $boot_ms,
    warm_long_decode_tps: $tps,
    warm_long_ttft_ms: $ttft,
    warm_long_itl_p50_ms: $p50,
    warm_long_itl_p95_ms: $p95,
    prefill_2k_tokens: $p2k_tok,
    prefill_2k_ms: $p2k_ms,
    prefill_2k_tps: $p2k_tps,
    d3_ev_on_paris_exact_match: $d3_on.paris_exact_match,
    d3_ev_on_decode_tps: $d3_on.decode_tps,
    d3_ev_on_accept_pct: $d3_on.accept_pct,
    d3_ev_on_speedup: $d3_on.speedup_vs_d0,
    d3_ev_on: $d3_on,
    esv_profile_stages: $stages
  }')"

build_report_json "$HOST_NAME" "$GPU_ARCH" "$GPU_NAME" "sm89-host_single_boot" "$MODEL_DIR" "$GATES_JSON" "$METRICS_JSON"
REMOTE_EOF
)"

R_SHA12="$(jq -r '.sha12 // "unknown"' <<<"$REMOTE_JSON")"
R_ARCH="$(jq -r '.arch // "sm_89"' <<<"$REMOTE_JSON")"
OUT_JSON="${OUT_DIR}/sm89-host_${TS_SLUG}_${R_SHA12}.json"
printf '%s\n' "$REMOTE_JSON" >"$OUT_JSON"

fmt_v() { [[ "$1" == "true" ]] && printf 'PASS' || printf 'FAIL'; }
cat <<EOF

### sm89-host E2E Validation & Benchmark (${R_SHA12}, ${R_ARCH})
Report: \`${OUT_JSON}\`

| Gate | Key Metrics | Verdict |
|---|---|---|
| 1. Boot | boot=$(jq -r '.metrics.boot_ms' "$OUT_JSON") ms | **$(fmt_v "$(jq -r '.gates.gate1_boot' "$OUT_JSON")")** |
| 2. short_paris | contains Paris | **$(fmt_v "$(jq -r '.gates.gate2_short_paris' "$OUT_JSON")")** |
| 3. warm long_form_192 | $(jq -r '.metrics.warm_long_decode_tps' "$OUT_JSON") tok/s (TTFT $(jq -r '.metrics.warm_long_ttft_ms' "$OUT_JSON") ms, ITL p50/p95=$(jq -r '.metrics.warm_long_itl_p50_ms' "$OUT_JSON")/$(jq -r '.metrics.warm_long_itl_p95_ms' "$OUT_JSON") ms) | **$(fmt_v "$(jq -r '.gates.gate3_warm_long_192' "$OUT_JSON")")** |
| 4. prefill_2k (AURORA-4090) | $(jq -r '.metrics.prefill_2k_tokens' "$OUT_JSON") tok / $(jq -r '.metrics.prefill_2k_ms' "$OUT_JSON") ms ($(jq -r '.metrics.prefill_2k_tps' "$OUT_JSON") tok/s) | **$(fmt_v "$(jq -r '.gates.gate4_prefill_2k_needle' "$OUT_JSON")")** |
| 5. d=3 Hybrid MTP (ev=on) | $(jq -r '.metrics.d3_ev_on_decode_tps' "$OUT_JSON") tok/s ($(jq -r '.metrics.d3_ev_on_accept_pct' "$OUT_JSON")% acc, $(jq -r '.metrics.d3_ev_on_speedup' "$OUT_JSON")x vs d=0, paris=$(jq -r '.metrics.d3_ev_on_paris_exact_match' "$OUT_JSON")) | **$(fmt_v "$(jq -r '.gates.gate5_d3_hybrid_mtp' "$OUT_JSON")")** |
EOF

[[ "$(jq -r '.gates.all_passed' "$OUT_JSON")" == "true" ]]
if [[ "${ESV_SKIP_PERF_FLOOR:-0}" != "1" ]]; then
  "${SCRIPT_DIR}/check_perf_regression.sh" sm89-host_sm89 "$OUT_JSON"
fi
