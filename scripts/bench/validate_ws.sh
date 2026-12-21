#!/usr/bin/env bash
# validate_ws.sh — Single-boot Workstation (sm_120) E2E validation & benchmark suite.
# Pure bash + curl + jq + awk (event-driven waits, /proc GPU info).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

MODEL_DIR="${ESV_MODEL_DIR:-${MODEL_DIR:-}}"
if [[ -z "${MODEL_DIR}" ]]; then
  echo "ERROR: ESV_MODEL_DIR (or MODEL_DIR) must be set to a local model directory." >&2
  exit 2
fi
SERVED_NAME="${ESV_SERVED_NAME:-workstation}"
ESV_PORT="${ESV_PORT:-8891}"
ESV_BASE_URL="http://${ESV_HOST}:${ESV_PORT}"
BATCH="${ESV_BATCH:-6}"
SEQ="${ESV_SEQ:-393216}"
TOTAL_KV="${ESV_TOTAL_KV_TOKENS:-2359296}"
CACHE_MODE="${ESV_CACHE_MODE:-NVFP4}"
REGIME="${ESV_REGIME:-ws_single_boot}"
OUT_DIR="${ESV_BENCH_OUT:-${ESV_ROOT}/bench_results}"
mkdir -p "$OUT_DIR"

ACTIVE_TMP_DIR=""
ACTIVE_PIDS=()
cleanup_ws() {
  for p in "${ACTIVE_PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
  done
  ACTIVE_PIDS=()
  if [[ -n "$ACTIVE_TMP_DIR" && -d "$ACTIVE_TMP_DIR" ]]; then
    rm -rf "$ACTIVE_TMP_DIR"
  fi
  ACTIVE_TMP_DIR=""
  stop_engine
}
trap cleanup_ws EXIT
trap 'cleanup_ws; exit 130' INT
trap 'cleanup_ws; exit 143' TERM

TS_SLUG="$(date -u +%Y%m%dT%H%M%SZ)"
SHA12="$(get_sha12)"
LOG_FILE="/tmp/esv_ws_bench_${TS_SLUG}.log"
OUT_JSON="${OUT_DIR}/ws_${TS_SLUG}_${SHA12}.json"

IFS='|' read -r GPU_NAME GPU_ARCH <<<"$(detect_gpu_info)"
HOST_NAME="$(hostname -s 2>/dev/null || echo workstation)"

make_chat_payload() {
  local prompt="$1" max_toks="$2" stream="$3"
  jq -nc --arg m "$SERVED_NAME" --arg p "$prompt" \
    --argjson mt "$max_toks" --argjson st "$stream" '{
      model: $m,
      messages: [{role: "user", content: $p}],
      max_tokens: $mt,
      temperature: 0.0,
      top_k: 1,
      seed: 42,
      enable_thinking: false,
      stream: $st
    }'
}

gen_prefill_10k() {
  awk 'BEGIN {
    print "You are analyzing an archival engineering log. Read carefully and answer the question at the end."
    for (i = 1; i <= 212; i++) {
      if (i == 106) {
        print "CRITICAL RECORD 106: The classified project codename is FALCON-9472 and its primary checksum is verified."
      }
      printf "Record %04d: Subsystem node-%02d processed paged attention block %d with bandwidth %.1f GB/s and residual norm 0.%03d across staged recurrence channels.\n",
        i, (i % 32), i * 17, 1200.0 + (i % 97), (i * 37) % 1000
    }
    print "Question: What is the classified project codename mentioned in CRITICAL RECORD 106? Reply with only the codename."
  }'
}

run_multilane() {
  local n_lanes="$1" max_toks="$2"
  local tmp_dir pids=() t0_ns t1_ns
  tmp_dir="$(mktemp -d /tmp/esv_lanes_XXXXXX)"
  ACTIVE_TMP_DIR="$tmp_dir"
  ACTIVE_PIDS=()
  t0_ns="$(date +%s%N)"
  for i in $(seq 1 "$n_lanes"); do
    local p payload
    p="Lane ${i}: Write a concise technical paragraph explaining GPU warp scheduling and memory coalescing for matrix multiplication."
    payload="$(make_chat_payload "$p" "$max_toks" true)"
    ( run_sse_bench "$payload" >"${tmp_dir}/lane_${i}.json" ) &
    pids+=($!)
    ACTIVE_PIDS+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  ACTIVE_PIDS=()
  t1_ns="$(date +%s%N)"
  local wall_ms
  wall_ms="$(awk -v a="$t0_ns" -v b="$t1_ns" 'BEGIN{printf "%.3f", (b - a)/1e6}')"
  jq -sc --argjson w "$wall_ms" --argjson n "$n_lanes" '{
    lanes: $n,
    wall_ms: $w,
    ok_lanes: ([.[] | select(.completion_tokens > 0)] | length),
    total_tokens: ([.[].completion_tokens] | add // 0),
    per_lane_tps: [.[].decode_tps],
    agg_tps: (if $w > 0 then ((([.[].completion_tokens] | add // 0) * 1000.0 / $w) * 100 | round) / 100 else 0 end)
  }' "${tmp_dir}"/lane_*.json
  rm -rf "$tmp_dir"
  ACTIVE_TMP_DIR=""
}

echo "[ws-bench] Booting engine on :${ESV_PORT} (model=${MODEL_DIR}, kv=${TOTAL_KV})..."
start_engine "$MODEL_DIR" "$SERVED_NAME" "$BATCH" "$SEQ" "$TOTAL_KV" "$CACHE_MODE" "$LOG_FILE"
trap cleanup_ws EXIT
trap 'cleanup_ws; exit 130' INT
trap 'cleanup_ws; exit 143' TERM

# --- Gate 1: Boot & KV pool capacity ---
BENCH_BOOT="$(get_benchmark)"
KV_POOL_TOKENS="$(jq -r '.total_kv_tokens // 0' <<<"$BENCH_BOOT")"
EXPECTED_KV_POOL="${TOTAL_KV}"
if (( EXPECTED_KV_POOL <= 0 )); then
  EXPECTED_KV_POOL=$(( BATCH * SEQ ))
fi
G1_PASS=false
(( KV_POOL_TOKENS >= EXPECTED_KV_POOL )) && G1_PASS=true

# --- Gate 2: d=0 baseline (profile_stages=false so CUDA graphs run at full speed) ---
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"profile_stages":false}'
PARIS_PROMPT="What is the capital of France? Answer in one short sentence."
D0_PARIS_RES="$(run_sse_bench "$(make_chat_payload "$PARIS_PROMPT" 32 true)")"
D0_PARIS_TEXT="$(jq -r '.text' <<<"$D0_PARIS_RES")"
G2_PARIS_OK=false
grep -qi "Paris" <<<"$D0_PARIS_TEXT" && G2_PARIS_OK=true

LONG_PROMPT_BASE="Explain how paged KV cache, radix prefix caching, and speculative decoding accelerate large language model inference in clear technical detail."
D0_LONG_RES="$(run_sse_bench "$(make_chat_payload "$LONG_PROMPT_BASE" 256 true)")"
D0_LONG_TPS="$(jq -r '.decode_tps' <<<"$D0_LONG_RES")"
D0_LONG_TTFT="$(jq -r '.ttft_ms' <<<"$D0_LONG_RES")"
D0_LONG_P50="$(jq -r '.itl_p50_ms' <<<"$D0_LONG_RES")"
D0_LONG_P95="$(jq -r '.itl_p95_ms' <<<"$D0_LONG_RES")"
D0_LONG_TOKS="$(jq -r '.completion_tokens' <<<"$D0_LONG_RES")"
G2_PASS=false
[[ "$G2_PARIS_OK" == "true" ]] && (( D0_LONG_TOKS >= 64 )) && G2_PASS=true

# --- Gate 3: Prefill (~10.5k) + Prefix Cache ---
PREFILL_PROMPT="$(gen_prefill_10k)"
PREFILL_PAYLOAD="$(make_chat_payload "$PREFILL_PROMPT" 16 true)"
PRE_BEFORE="$(get_benchmark)"
RADIX_HITS_BEFORE="$(jq -r '.radix_prefix_hits // 0' <<<"$PRE_BEFORE")"

COLD_RES="$(run_sse_bench "$PREFILL_PAYLOAD")"
BENCH_COLD="$(get_benchmark)"
COLD_PT="$(jq -r '.last_prefill_tokens // 0' <<<"$BENCH_COLD")"
COLD_MS="$(jq -r '.last_prefill_ms // 0' <<<"$BENCH_COLD")"
COLD_TPS="$(jq -r '.last_prefill_tps // 0' <<<"$BENCH_COLD")"
COLD_E2E_MS="$(jq -r '.total_ms' <<<"$COLD_RES")"
COLD_TTFT_MS="$(jq -r '.ttft_ms' <<<"$COLD_RES")"

WARM_RES="$(run_sse_bench "$PREFILL_PAYLOAD")"
BENCH_WARM="$(get_benchmark)"
WARM_TEXT="$(jq -r '.text' <<<"$WARM_RES")"
WARM_TTFT_MS="$(jq -r '.ttft_ms' <<<"$WARM_RES")"
RADIX_HITS_AFTER="$(jq -r '.radix_prefix_hits // 0' <<<"$BENCH_WARM")"
CACHE_SPEEDUP="$(awk -v c="$COLD_TTFT_MS" -v w="$WARM_TTFT_MS" 'BEGIN{printf "%.2f", (w > 0) ? c / w : 0}')"
G3_RECALL_OK=false
grep -q "FALCON-9472" <<<"$WARM_TEXT" && G3_RECALL_OK=true
G3_CACHE_OK=false
if (( RADIX_HITS_AFTER > RADIX_HITS_BEFORE )) || awk -v s="$CACHE_SPEEDUP" 'BEGIN{exit !(s > 1.2)}'; then
  G3_CACHE_OK=true
fi
G3_PASS=false
[[ "$G3_RECALL_OK" == "true" && "$G3_CACHE_OK" == "true" ]] && G3_PASS=true

# Capture 10-stage [ESV_PROFILE] breakdown on a cache-busted prefill, then immediately turn off profile_stages.
set_knobs '{"profile_stages":true}'
_prof_res="$(run_sse_bench "$(make_chat_payload "Profile probe (${TS_SLUG}): ${PREFILL_PROMPT}" 4 true)")"
BENCH_PROF="$(get_benchmark)"
PROFILE_STAGES_JSON="$(parse_esv_profile "$LOG_FILE" "$BENCH_PROF")"
set_knobs '{"profile_stages":false}'

# --- Gate 4: d=3 Hybrid MTP (ev_draft=false and ev_draft=true) ---
REPLAY_SNIPPET='fn compute_block_checksum(data []u32, stride int) u64 {
    mut acc := u64(0x9e3779b97f4a7c15)
    for i := 0; i < data.len; i += stride {
        v := u64(data[i]) ^ (acc >> 13)
        acc = (acc * u64(0xbf58476d1ce4e5b9)) ^ v
    }
    return acc ^ (acc >> 31)
}'
REPLAY_PROMPT="Repeat the following V function verbatim with no extra commentary:
${REPLAY_SNIPPET}"

run_d3_mode() {
  local ev_flag="$1" tag="$2"
  set_knobs "{\"draft_tokens\":3,\"ev_draft_enabled\":${ev_flag}}"
  local paris_res paris_txt paris_match=false
  paris_res="$(run_sse_bench "$(make_chat_payload "$PARIS_PROMPT" 32 true)")"
  paris_txt="$(jq -r '.text' <<<"$paris_res")"
  if [[ "$paris_txt" == "$D0_PARIS_TEXT" ]]; then
    paris_match=true
  else
    echo "[ws-bench] PARIS_DIFF (${tag}): d0=$(jq -Rs . <<<"$D0_PARIS_TEXT") d3=$(jq -Rs . <<<"$paris_txt")" >&2
  fi

  local fresh_prompt long_res replay_res tps acc_pct speedup rep_acc rep_prop
  fresh_prompt="Fresh run (${tag}): ${LONG_PROMPT_BASE}"
  long_res="$(run_sse_bench "$(make_chat_payload "$fresh_prompt" 256 true)")"
  tps="$(jq -r '.decode_tps' <<<"$long_res")"
  acc_pct="$(jq -r '.accept_pct' <<<"$long_res")"
  speedup="$(awk -v d3="$tps" -v d0="$D0_LONG_TPS" 'BEGIN{printf "%.3f", (d0 > 0) ? d3 / d0 : 0}')"

  replay_res="$(run_sse_bench "$(make_chat_payload "$REPLAY_PROMPT" 160 true)")"
  rep_acc="$(jq -r '.accept_pct' <<<"$replay_res")"
  rep_prop="$(jq -r '.proposed_prediction_tokens' <<<"$replay_res")"

  jq -nc \
    --argjson paris_match "$paris_match" \
    --argjson tps "$tps" \
    --argjson acc_pct "$acc_pct" \
    --argjson acc_toks "$(jq -r '.accepted_prediction_tokens' <<<"$long_res")" \
    --argjson prop_toks "$(jq -r '.proposed_prediction_tokens' <<<"$long_res")" \
    --argjson speedup "$speedup" \
    --argjson itl_p50 "$(jq -r '.itl_p50_ms' <<<"$long_res")" \
    --argjson itl_p95 "$(jq -r '.itl_p95_ms' <<<"$long_res")" \
    --argjson rep_acc "$rep_acc" \
    --argjson rep_prop "$rep_prop" '{
      paris_exact_match: $paris_match,
      decode_tps: $tps,
      accept_pct: $acc_pct,
      accepted_tokens: $acc_toks,
      proposed_tokens: $prop_toks,
      speedup_vs_d0: $speedup,
      itl_p50_ms: $itl_p50,
      itl_p95_ms: $itl_p95,
      replay_accept_pct: $rep_acc,
      replay_proposed: $rep_prop
    }'
}

D3_OFF_JSON="$(run_d3_mode false "ev_off")"
D3_ON_JSON="$(run_d3_mode true "ev_on")"

G4_PASS=false
if [[ "$(jq -r '.paris_exact_match' <<<"$D3_OFF_JSON")" == "true" ]] \
  && [[ "$(jq -r '.paris_exact_match' <<<"$D3_ON_JSON")" == "true" ]] \
  && awk -v a1="$(jq -r '.accept_pct' <<<"$D3_OFF_JSON")" \
         -v a2="$(jq -r '.accept_pct' <<<"$D3_ON_JSON")" \
         -v t1="$(jq -r '.decode_tps' <<<"$D3_OFF_JSON")" \
         -v t2="$(jq -r '.decode_tps' <<<"$D3_ON_JSON")" \
         -v d0="$D0_LONG_TPS" \
         'BEGIN{exit !(a1 >= 45.0 && a2 >= 48.0 && t1 > d0 && t2 > d0)}'; then
  G4_PASS=true
fi

# --- Gate 5: Multi-lane concurrency (2 & 4 streams) ---
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false}'
LANE2_JSON="$(run_multilane 2 96)"
LANE4_JSON="$(run_multilane 4 96)"
G5_PASS=false
if (( $(jq -r '.ok_lanes' <<<"$LANE2_JSON") == 2 )) && (( $(jq -r '.ok_lanes' <<<"$LANE4_JSON") == 4 )); then
  G5_PASS=true
fi

# --- Gate 6: Structured JSON & Tool-call check ---
JSON_REQ="$(jq -nc --arg m "$SERVED_NAME" '{
  model: $m,
  messages: [{role: "user", content: "Return a JSON object with keys city and country for Tokyo, Japan."}],
  response_format: {type: "json_object"},
  max_tokens: 64, temperature: 0.0, enable_thinking: false, stream: false
}')"
JSON_RESP="$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$JSON_REQ" "${ESV_BASE_URL}/v1/chat/completions")"
JSON_CONTENT="$(jq -r '.choices[0].message.content // ""' <<<"$JSON_RESP")"
G6_JSON_OK=false
jq -e 'type == "object"' <<<"$JSON_CONTENT" >/dev/null 2>&1 && G6_JSON_OK=true

TOOL_REQ="$(jq -nc --arg m "$SERVED_NAME" '{
  model: $m,
  messages: [{role: "user", content: "Call get_weather for Tokyo."}],
  tools: [{type: "function", function: {name: "get_weather", description: "Get weather for a city", parameters: {type: "object", properties: {city: {type: "string"}}, required: ["city"]}}}],
  tool_choice: "auto",
  max_tokens: 96, temperature: 0.0, enable_thinking: false, stream: false
}')"
TOOL_RESP="$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$TOOL_REQ" "${ESV_BASE_URL}/v1/chat/completions")"
TOOL_CALLS_N="$(jq -r '(.choices[0].message.tool_calls // []) | length' <<<"$TOOL_RESP")"
G6_TOOL_OK=false
(( TOOL_CALLS_N >= 1 )) && G6_TOOL_OK=true
G6_PASS=false
[[ "$G6_JSON_OK" == "true" && "$G6_TOOL_OK" == "true" ]] && G6_PASS=true

stop_engine

GATES_JSON="$(jq -nc \
  --argjson g1 "$G1_PASS" --argjson g2 "$G2_PASS" --argjson g3 "$G3_PASS" \
  --argjson g4 "$G4_PASS" --argjson g5 "$G5_PASS" --argjson g6 "$G6_PASS" \
  --argjson g3_rec "$G3_RECALL_OK" --argjson g3_cac "$G3_CACHE_OK" \
  --argjson g6_json "$G6_JSON_OK" --argjson g6_tool "$G6_TOOL_OK" '{
    gate1_boot_kv: $g1,
    gate2_d0_baseline: $g2,
    gate3_prefill_cache: $g3,
    gate3_needle_recall: $g3_rec,
    gate3_cache_hit: $g3_cac,
    gate4_d3_hybrid_mtp: $g4,
    gate5_multilane: $g5,
    gate6_structured_tools: $g6,
    gate6_json_valid: $g6_json,
    gate6_tool_call: $g6_tool,
    all_passed: ($g1 and $g2 and $g3 and $g4 and $g5 and $g6)
  }')"

METRICS_JSON="$(jq -nc \
  --argjson boot_ms "$ESV_BOOT_MS" \
  --argjson kv_pool "$KV_POOL_TOKENS" \
  --argjson d0_tps "$D0_LONG_TPS" --argjson d0_ttft "$D0_LONG_TTFT" \
  --argjson d0_p50 "$D0_LONG_P50" --argjson d0_p95 "$D0_LONG_P95" \
  --argjson pre_tok "$COLD_PT" --argjson pre_ms "$COLD_MS" --argjson pre_tps "$COLD_TPS" \
  --argjson pre_e2e "$COLD_E2E_MS" --argjson warm_ttft "$WARM_TTFT_MS" --argjson cache_spd "$CACHE_SPEEDUP" \
  --argjson d3_off "$D3_OFF_JSON" --argjson d3_on "$D3_ON_JSON" \
  --argjson l2 "$LANE2_JSON" --argjson l4 "$LANE4_JSON" \
  --argjson stages "$PROFILE_STAGES_JSON" '{
    boot_ms: $boot_ms,
    kv_pool_tokens: $kv_pool,
    d0_long_decode_tps: $d0_tps,
    d0_long_ttft_ms: $d0_ttft,
    d0_long_itl_p50_ms: $d0_p50,
    d0_long_itl_p95_ms: $d0_p95,
    prefill_cold_tokens: $pre_tok,
    prefill_cold_ms: $pre_ms,
    prefill_cold_tps: $pre_tps,
    prefill_cold_e2e_ms: $pre_e2e,
    prefill_warm_ttft_ms: $warm_ttft,
    prefill_cache_speedup: $cache_spd,
    d3_ev_off_decode_tps: $d3_off.decode_tps,
    d3_ev_off_accept_pct: $d3_off.accept_pct,
    d3_ev_off_speedup: $d3_off.speedup_vs_d0,
    d3_ev_off_replay_accept_pct: $d3_off.replay_accept_pct,
    d3_ev_on_decode_tps: $d3_on.decode_tps,
    d3_ev_on_accept_pct: $d3_on.accept_pct,
    d3_ev_on_speedup: $d3_on.speedup_vs_d0,
    d3_ev_on_replay_accept_pct: $d3_on.replay_accept_pct,
    lane2_agg_tps: $l2.agg_tps,
    lane4_agg_tps: $l4.agg_tps,
    d3_ev_off: $d3_off,
    d3_ev_on: $d3_on,
    multilane_2: $l2,
    multilane_4: $l4,
    esv_profile_stages: $stages
  }')"

build_report_json "$HOST_NAME" "$GPU_ARCH" "$GPU_NAME" "$REGIME" "$MODEL_DIR" "$GATES_JSON" "$METRICS_JSON" >"$OUT_JSON"

fmt_v() { [[ "$1" == "true" ]] && printf 'PASS' || printf 'FAIL'; }
cat <<EOF

### Workstation E2E Validation & Benchmark (${SHA12}, ${GPU_ARCH})
Report: \`${OUT_JSON}\`

| Gate | Key Metrics | Verdict |
|---|---|---|
| 1. Boot & KV Pool | boot=${ESV_BOOT_MS} ms, kv_pool=${KV_POOL_TOKENS} tok | **$(fmt_v "$G1_PASS")** |
| 2. d=0 Baseline | paris=${G2_PARIS_OK}, long_256=${D0_LONG_TPS} tok/s (TTFT ${D0_LONG_TTFT} ms, ITL p50/p95=${D0_LONG_P50}/${D0_LONG_P95} ms) | **$(fmt_v "$G2_PASS")** |
| 3. Prefill + Cache | cold=${COLD_PT} tok / ${COLD_MS} ms (${COLD_TPS} tok/s, e2e ${COLD_E2E_MS} ms); warm TTFT=${WARM_TTFT_MS} ms (${CACHE_SPEEDUP}x), recall=${G3_RECALL_OK} | **$(fmt_v "$G3_PASS")** |
| 4. d=3 Hybrid MTP | ev=off: $(jq -r '.decode_tps' <<<"$D3_OFF_JSON") tok/s ($(jq -r '.accept_pct' <<<"$D3_OFF_JSON")%, $(jq -r '.speedup_vs_d0' <<<"$D3_OFF_JSON")x, paris=$(jq -r '.paris_exact_match' <<<"$D3_OFF_JSON")); ev=on: $(jq -r '.decode_tps' <<<"$D3_ON_JSON") tok/s ($(jq -r '.accept_pct' <<<"$D3_ON_JSON")%, $(jq -r '.speedup_vs_d0' <<<"$D3_ON_JSON")x, paris=$(jq -r '.paris_exact_match' <<<"$D3_ON_JSON")) | **$(fmt_v "$G4_PASS")** |
| 5. Multi-lane | 2-lane agg=$(jq -r '.agg_tps' <<<"$LANE2_JSON") tok/s; 4-lane agg=$(jq -r '.agg_tps' <<<"$LANE4_JSON") tok/s | **$(fmt_v "$G5_PASS")** |
| 6. JSON & Tools | json_valid=${G6_JSON_OK}, tool_call=${G6_TOOL_OK} | **$(fmt_v "$G6_PASS")** |
EOF

[[ "$(jq -r '.gates.all_passed' "$OUT_JSON")" == "true" ]]
"${SCRIPT_DIR}/check_perf_regression.sh" ws_sm120 "$OUT_JSON"
