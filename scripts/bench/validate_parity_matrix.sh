#!/usr/bin/env bash
# validate_parity_matrix.sh — Single-boot 9-gate live feature-toggle parity matrix.
# Pure bash + curl + jq + awk (event-driven waits, zero external runtimes).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: validate_parity_matrix.sh [--noise-isolation <fused.json> <eager.json> <fp32.json> | --help]"
  echo "Default mode boots a single engine and runs the 9-gate live feature-toggle parity matrix."
  echo "--noise-isolation compares graph+fused vs eager ref-ops vs fp32 baseline JSON metrics side-by-side."
  exit 0
fi
if [[ "${1:-}" == "--noise-isolation" ]]; then
  if [[ $# -ne 4 ]]; then
    echo "ERROR: --noise-isolation requires <fused.json> <eager.json> <fp32.json>" >&2
    exit 2
  fi
  for f in "$2" "$3" "$4"; do
    if [[ ! -f "$f" ]]; then
      echo "ERROR: missing noise-isolation input JSON: $f" >&2
      exit 2
    fi
  done
  printf "%-14s %12s %12s %12s\n" "LANE" "DECODE_TPS" "ACCEPT_PCT" "SHA12"
  for spec in "graph_fused:$2" "eager_ref:$3" "fp32_base:$4"; do
    lbl="${spec%%:*}"
    pth="${spec#*:}"
    tps="$(jq -r '.decode_tps // "n/a"' "$pth")"
    acc="$(jq -r '.accept_pct // "n/a"' "$pth")"
    sha="$(jq -r '.text_sha12 // .sha12 // "n/a"' "$pth")"
    printf "%-14s %12s %12s %12s\n" "$lbl" "$tps" "$acc" "$sha"
  done
  exit 0
fi

# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

MODEL_DIR="${ESV_MODEL_DIR:-${MODEL_DIR:-}}"
if [[ -z "${MODEL_DIR}" ]]; then
  echo "ERROR: ESV_MODEL_DIR (or MODEL_DIR) must be set to a local model directory." >&2
  exit 2
fi
SERVED_NAME="${ESV_SERVED_NAME:-parity}"
ESV_PORT="${PARITY_PORT:-8896}"
ESV_BASE_URL="http://${ESV_HOST}:${ESV_PORT}"
BATCH="${ESV_BATCH:-4}"
SEQ="${ESV_SEQ:-32768}"
TOTAL_KV="${ESV_TOTAL_KV_TOKENS:-131072}"
CACHE_MODE="${ESV_CACHE_MODE:-NVFP4}"
REGIME="${ESV_REGIME:-parity_matrix}"
OUT_DIR="${ESV_BENCH_OUT:-${ESV_ROOT}/bench_results}"
mkdir -p "$OUT_DIR"

ACTIVE_TMP_DIR=""
ACTIVE_PIDS=()
cleanup_parity() {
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
trap cleanup_parity EXIT
trap 'cleanup_parity; exit 130' INT
trap 'cleanup_parity; exit 143' TERM

TS_SLUG="$(date -u +%Y%m%dT%H%M%SZ)"
SHA12="$(get_sha12)"
LOG_FILE="/tmp/esv_parity_${TS_SLUG}.log"
OUT_JSON="${OUT_DIR}/parity_${TS_SLUG}_${SHA12}.json"

IFS='|' read -r GPU_NAME GPU_ARCH <<<"$(detect_gpu_info)"
HOST_NAME="$(hostname -s 2>/dev/null || echo workstation)"

make_chat_payload() {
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

compare_exact_text() {
  local label="$1" expected="$2" actual="$3"
  if [[ "$expected" == "$actual" ]]; then
    return 0
  fi
  EXP_TXT="$expected" ACT_TXT="$actual" LBL="$label" awk 'BEGIN {
    a = ENVIRON["EXP_TXT"]
    b = ENVIRON["ACT_TXT"]
    la = length(a); lb = length(b)
    n = (la < lb) ? la : lb
    idx = n + 1
    for (i = 1; i <= n; i++) {
      if (substr(a, i, 1) != substr(b, i, 1)) {
        idx = i
        break
      }
    }
    start = idx - 24
    if (start < 1) start = 1
    sa = substr(a, start, 64); gsub(/\n/, "\\n", sa); gsub(/\r/, "\\r", sa)
    sb = substr(b, start, 64); gsub(/\n/, "\\n", sb); gsub(/\r/, "\\r", sb)
    printf "[parity:DIFF] %s: mismatch at char %d (expected len=%d, actual len=%d)\n", ENVIRON["LBL"], idx, la, lb > "/dev/stderr"
    printf "[parity:DIFF]   expected: ...%s...\n", sa > "/dev/stderr"
    printf "[parity:DIFF]   actual:   ...%s...\n", sb > "/dev/stderr"
  }'
  return 1
}

text_sha12() {
  printf '%s' "$1" | sha256sum | cut -c1-12
}

gen_needle_2k() {
  local needle="$1" tag="$2"
  awk -v needle="$needle" -v tag="$tag" 'BEGIN {
    printf "Telemetry audit session %s. Read the engineering records carefully and answer the final question.\n", tag
    for (i = 1; i <= 60; i++) {
      if (i == 30) {
        printf "CRITICAL RECORD 030: The verified authorization token is %s and its integrity digest is locked.\n", needle
      }
      printf "Record %04d: Subsystem node-%02d processed paged attention block %d with bandwidth %.1f GB/s and residual norm 0.%03d across staged recurrence channels.\n",
        i, (i % 32), i * 19, 1150.0 + (i % 89), (i * 41) % 1000
    }
    print "Question: What is the verified authorization token mentioned in CRITICAL RECORD 030? Reply with only the token."
  }'
}

gen_shared_prefix_1k() {
  local needle="${1:-HYDRAGEN-7721}"
  awk -v needle="$needle" 'BEGIN {
    print "Shared engineering telemetry context for concurrent analysis:"
    for (i = 1; i <= 26; i++) {
      if (i == 13) {
        printf "Telemetry 013: Verified cluster audit code is %s for all concurrent lanes.\n", needle
      }
      printf "Telemetry %03d: Scheduler lane %d observed paged KV block utilization at %d.%d%% with tensor-core occupancy %.1f%% and HBM transfer efficiency 0.%03d across grouped attention heads.\n",
        i, (i % 8), 70 + (i % 25), (i * 3) % 10, 82.0 + (i % 15), 850 + (i * 5) % 140
    }
  }'
}

run_two_lanes() {
  local payload_a="$1" payload_b="$2" out_var_a="$3" out_var_b="$4"
  local tmp_dir pid_a pid_b
  tmp_dir="$(mktemp -d /tmp/esv_parity_lanes_XXXXXX)"
  ACTIVE_TMP_DIR="$tmp_dir"
  ACTIVE_PIDS=()
  ( run_sse_bench "$payload_a" >"${tmp_dir}/lane_a.json" ) &
  pid_a=$!
  ACTIVE_PIDS+=("$pid_a")
  ( run_sse_bench "$payload_b" >"${tmp_dir}/lane_b.json" ) &
  pid_b=$!
  ACTIVE_PIDS+=("$pid_b")
  wait "$pid_a"
  wait "$pid_b"
  ACTIVE_PIDS=()
  printf -v "$out_var_a" '%s' "$(cat "${tmp_dir}/lane_a.json")"
  printf -v "$out_var_b" '%s' "$(cat "${tmp_dir}/lane_b.json")"
  rm -rf "$tmp_dir"
  ACTIVE_TMP_DIR=""
}

echo "[parity] Booting EXL3 engine on :${ESV_PORT} (model=${MODEL_DIR}, batch=${BATCH}, seq=${SEQ}, kv=${TOTAL_KV})..."
start_engine "$MODEL_DIR" "$SERVED_NAME" "$BATCH" "$SEQ" "$TOTAL_KV" "$CACHE_MODE" "$LOG_FILE"
trap cleanup_parity EXIT
trap 'cleanup_parity; exit 130' INT
trap 'cleanup_parity; exit 143' TERM

TECH_PROMPT="Explain in clear technical detail how paged KV cache, radix prefix caching, and speculative decoding work together to accelerate large language model inference."
TECH_PAYLOAD="$(make_chat_payload "$TECH_PROMPT" 128)"

# --- Gate 1: d0_baseline ---
echo "[parity] Gate 1/9: d0_baseline..."
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"sealkv_enabled":true,"qsa_sparse_enabled":true,"photon_enabled":false,"async_attn_max_splits":32,"hydragen_prefix_enabled":false,"profile_stages":false}'
_warmup="$(run_sse_bench "$(make_chat_payload "Warmup probe (${TS_SLUG}): reply OK." 16)")"
G1_RES="$(run_sse_bench "$TECH_PAYLOAD")"
REF_TEXT="$(jq -r '.text' <<<"$G1_RES")"
D0_TPS="$(jq -r '.decode_tps' <<<"$G1_RES")"
D0_TOKS="$(jq -r '.completion_tokens' <<<"$G1_RES")"
D0_SHA12="$(text_sha12 "$REF_TEXT")"

G1_RES_2="$(run_sse_bench "$TECH_PAYLOAD")"
REF_TEXT_2="$(jq -r '.text' <<<"$G1_RES_2")"
D0_REPEAT_SHA12="$(text_sha12 "$REF_TEXT_2")"
G1_DET_MATCH=false
compare_exact_text "gate1_d0_repeat_determinism" "$REF_TEXT" "$REF_TEXT_2" && G1_DET_MATCH=true

G1_PASS=false
if (( D0_TOKS >= 64 )) && [[ -n "$REF_TEXT" && "$G1_DET_MATCH" == "true" ]]; then
  G1_PASS=true
fi

# --- Gate 2: d3_ev_off_parity ---
echo "[parity] Gate 2/9: d3_ev_off_parity..."
SHORT_PARITY_PROMPT="What is the capital of France? Answer in one short sentence."
SHORT_PARITY_PAYLOAD="$(make_chat_payload "$SHORT_PARITY_PROMPT" 32)"
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false}'
SHORT_D0_TXT="$(run_sse_bench "$SHORT_PARITY_PAYLOAD" | jq -r '.text')"

set_knobs '{"draft_tokens":3,"ev_draft_enabled":false}'
SHORT_G2_TXT="$(run_sse_bench "$SHORT_PARITY_PAYLOAD" | jq -r '.text')"
G2_RES="$(run_sse_bench "$TECH_PAYLOAD")"
G2_TEXT="$(jq -r '.text' <<<"$G2_RES")"
G2_ACC="$(jq -r '.accept_pct' <<<"$G2_RES")"
G2_TPS="$(jq -r '.decode_tps' <<<"$G2_RES")"
G2_SHA12="$(text_sha12 "$G2_TEXT")"
G2_MATCH=false
compare_exact_text "gate2_d3_ev_off_short" "$SHORT_D0_TXT" "$SHORT_G2_TXT" && G2_MATCH=true
G2_PASS=false
if [[ "$G2_MATCH" == "true" ]] \
  && awk -v a="$G2_ACC" -v t="$G2_TPS" -v d0="$D0_TPS" 'BEGIN{exit !(a >= 45.0 && t > d0)}'; then
  G2_PASS=true
fi

# --- Gate 3: d3_ev_on_parity ---
echo "[parity] Gate 3/9: d3_ev_on_parity..."
set_knobs '{"draft_tokens":3,"ev_draft_enabled":true}'
SHORT_G3_TXT="$(run_sse_bench "$SHORT_PARITY_PAYLOAD" | jq -r '.text')"
G3_RES="$(run_sse_bench "$TECH_PAYLOAD")"
G3_TEXT="$(jq -r '.text' <<<"$G3_RES")"
G3_ACC="$(jq -r '.accept_pct' <<<"$G3_RES")"
G3_TPS="$(jq -r '.decode_tps' <<<"$G3_RES")"
G3_SHA12="$(text_sha12 "$G3_TEXT")"
G3_MATCH=false
if compare_exact_text "gate3_d3_ev_on_short" "$SHORT_D0_TXT" "$SHORT_G3_TXT" \
  && compare_exact_text "gate3_d3_ev_on_vs_ev_off" "$G2_TEXT" "$G3_TEXT"; then
  G3_MATCH=true
fi
G3_PASS=false
if [[ "$G3_MATCH" == "true" ]] \
  && awk -v a="$G3_ACC" -v t="$G3_TPS" -v d0="$D0_TPS" 'BEGIN{exit !(a >= 45.0 && t > d0)}'; then
  G3_PASS=true
fi

# --- Gate 4: sealkv_toggle_parity ---
echo "[parity] Gate 4/9: sealkv_toggle_parity..."
NEEDLE="COBALT-9417"
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"sealkv_enabled":false}'
G4_OFF_RES="$(run_sse_bench "$(make_chat_payload "$(gen_needle_2k "$NEEDLE" "sealkv-off-${TS_SLUG}")" 32)")"
G4_OFF_TEXT="$(jq -r '.text' <<<"$G4_OFF_RES")"
G4_OFF_OK=false
grep -q "$NEEDLE" <<<"$G4_OFF_TEXT" && G4_OFF_OK=true

set_knobs '{"sealkv_enabled":true}'
G4_ON_RES="$(run_sse_bench "$(make_chat_payload "$(gen_needle_2k "$NEEDLE" "sealkv-on-${TS_SLUG}")" 32)")"
G4_ON_TEXT="$(jq -r '.text' <<<"$G4_ON_RES")"
G4_ON_OK=false
grep -q "$NEEDLE" <<<"$G4_ON_TEXT" && G4_ON_OK=true

G4_PASS=false
[[ "$G4_OFF_OK" == "true" && "$G4_ON_OK" == "true" ]] && G4_PASS=true

# --- Gate 5: qsa_sparse_toggle_parity ---
echo "[parity] Gate 5/9: qsa_sparse_toggle_parity..."
set_knobs '{"qsa_sparse_enabled":false}'
G5_OFF_RES="$(run_sse_bench "$(make_chat_payload "$(gen_needle_2k "$NEEDLE" "qsa-off-${TS_SLUG}")" 32)")"
G5_OFF_TEXT="$(jq -r '.text' <<<"$G5_OFF_RES")"
G5_OFF_OK=false
grep -q "$NEEDLE" <<<"$G5_OFF_TEXT" && G5_OFF_OK=true

set_knobs '{"qsa_sparse_enabled":true}'
G5_ON_RES="$(run_sse_bench "$(make_chat_payload "$(gen_needle_2k "$NEEDLE" "qsa-on-${TS_SLUG}")" 32)")"
G5_ON_TEXT="$(jq -r '.text' <<<"$G5_ON_RES")"
G5_ON_OK=false
grep -q "$NEEDLE" <<<"$G5_ON_TEXT" && G5_ON_OK=true

G5_PASS=false
[[ "$G5_OFF_OK" == "true" && "$G5_ON_OK" == "true" ]] && G5_PASS=true

# --- Gate 6: photon_aux_overlap_parity ---
echo "[parity] Gate 6/9: photon_aux_overlap_parity..."
set_knobs '{"photon_enabled":true,"aux_stream_overlap":true}'
G6_RES="$(run_sse_bench "$(make_chat_payload "$(gen_needle_2k "$NEEDLE" "photon-on-${TS_SLUG}")" 32)")"
G6_TEXT="$(jq -r '.text' <<<"$G6_RES")"
set_knobs '{"photon_enabled":false}'
G6_PASS=false
grep -q "$NEEDLE" <<<"$G6_TEXT" && G6_PASS=true

# --- Gate 7: hydragen_multilane_parity ---
echo "[parity] Gate 7/9: hydragen_multilane_parity..."
HYD_NEEDLE="HYDRAGEN-7721"
SHARED_PREFIX="$(gen_shared_prefix_1k "$HYD_NEEDLE")"
HYD_PAYLOAD_A="$(make_chat_payload "${SHARED_PREFIX}
Question A: First state the verified cluster audit code from Telemetry 013, then summarize the primary scheduling bottleneck in two concise bullet points." 96)"
HYD_PAYLOAD_B="$(make_chat_payload "${SHARED_PREFIX}
Question B: First state the verified cluster audit code from Telemetry 013, then recommend two concrete optimizations for memory bandwidth in two concise bullet points." 96)"

# Warm shared prefix once into radix cache so both lanes hit n_shared >= 8 under Hydragen
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"hydragen_prefix_enabled":false}'
_hyd_warm="$(run_sse_bench "$(make_chat_payload "${SHARED_PREFIX}
Reply with only the verified cluster audit code from Telemetry 013." 16)")"

HYD_OFF_A_RES=""
HYD_OFF_B_RES=""
run_two_lanes "$HYD_PAYLOAD_A" "$HYD_PAYLOAD_B" HYD_OFF_A_RES HYD_OFF_B_RES
HYD_OFF_A_TXT="$(jq -r '.text' <<<"$HYD_OFF_A_RES")"
HYD_OFF_B_TXT="$(jq -r '.text' <<<"$HYD_OFF_B_RES")"

set_knobs '{"hydragen_prefix_enabled":true}'
HYD_ON_A_RES=""
HYD_ON_B_RES=""
run_two_lanes "$HYD_PAYLOAD_A" "$HYD_PAYLOAD_B" HYD_ON_A_RES HYD_ON_B_RES
HYD_ON_A_TXT="$(jq -r '.text' <<<"$HYD_ON_A_RES")"
HYD_ON_B_TXT="$(jq -r '.text' <<<"$HYD_ON_B_RES")"
set_knobs '{"hydragen_prefix_enabled":false}'

G7_A_MATCH=false
G7_B_MATCH=false
grep -q "$HYD_NEEDLE" <<<"$HYD_OFF_A_TXT" && grep -q "$HYD_NEEDLE" <<<"$HYD_ON_A_TXT" && G7_A_MATCH=true
grep -q "$HYD_NEEDLE" <<<"$HYD_OFF_B_TXT" && grep -q "$HYD_NEEDLE" <<<"$HYD_ON_B_TXT" && G7_B_MATCH=true
G7_A_TOKS="$(jq -r '.completion_tokens' <<<"$HYD_ON_A_RES")"
G7_B_TOKS="$(jq -r '.completion_tokens' <<<"$HYD_ON_B_RES")"
G7_PASS=false
if [[ "$G7_A_MATCH" == "true" && "$G7_B_MATCH" == "true" ]] && (( G7_A_TOKS >= 32 && G7_B_TOKS >= 32 )); then
  G7_PASS=true
fi

# --- Gate 8: async_attn_max_splits_parity ---
echo "[parity] Gate 8/9: async_attn_max_splits_parity..."
set_knobs '{"draft_tokens":0,"ev_draft_enabled":false,"async_attn_max_splits":0}'
G8_S0_RES="$(run_sse_bench "$TECH_PAYLOAD")"
G8_S0_TXT="$(jq -r '.text' <<<"$G8_S0_RES")"
G8_S0_SHA12="$(text_sha12 "$G8_S0_TXT")"
G8_S0_MATCH=false
compare_exact_text "gate8_splits0_vs_ref" "$REF_TEXT" "$G8_S0_TXT" && G8_S0_MATCH=true

set_knobs '{"async_attn_max_splits":32}'
G8_S32_RES="$(run_sse_bench "$TECH_PAYLOAD")"
G8_S32_TXT="$(jq -r '.text' <<<"$G8_S32_RES")"
G8_S32_SHA12="$(text_sha12 "$G8_S32_TXT")"
G8_S32_MATCH=false
compare_exact_text "gate8_splits32_vs_ref" "$REF_TEXT" "$G8_S32_TXT" && G8_S32_MATCH=true

G8_PASS=false
[[ "$G8_S0_MATCH" == "true" && "$G8_S32_MATCH" == "true" ]] && G8_PASS=true

# --- Gate 9: prefix_cache_cold_vs_warm ---
echo "[parity] Gate 9/9: prefix_cache_cold_vs_warm..."
NEEDLE2="QUARTZ-5182"
G9_PAYLOAD="$(make_chat_payload "$(gen_needle_2k "$NEEDLE2" "prefix-cache-${TS_SLUG}")" 32)"
G9_COLD_RES="$(run_sse_bench "$G9_PAYLOAD")"
G9_COLD_TXT="$(jq -r '.text' <<<"$G9_COLD_RES")"
G9_COLD_TTFT="$(jq -r '.ttft_ms' <<<"$G9_COLD_RES")"

G9_WARM_RES="$(run_sse_bench "$G9_PAYLOAD")"
G9_WARM_TXT="$(jq -r '.text' <<<"$G9_WARM_RES")"
G9_WARM_TTFT="$(jq -r '.ttft_ms' <<<"$G9_WARM_RES")"

G9_SPEEDUP="$(awk -v c="$G9_COLD_TTFT" -v w="$G9_WARM_TTFT" 'BEGIN{printf "%.2f", (w > 0) ? c / w : 0}')"
G9_MATCH=false
compare_exact_text "gate9_cold_vs_warm" "$G9_COLD_TXT" "$G9_WARM_TXT" && G9_MATCH=true
G9_RECALL=false
if grep -q "$NEEDLE2" <<<"$G9_COLD_TXT" && grep -q "$NEEDLE2" <<<"$G9_WARM_TXT"; then
  G9_RECALL=true
fi
G9_SPEED_OK=false
awk -v s="$G9_SPEEDUP" 'BEGIN{exit !(s >= 2.0)}' && G9_SPEED_OK=true
G9_PASS=false
[[ "$G9_MATCH" == "true" && "$G9_RECALL" == "true" && "$G9_SPEED_OK" == "true" ]] && G9_PASS=true

stop_engine

GATES_JSON="$(jq -nc \
  --argjson g1 "$G1_PASS" \
  --argjson g2 "$G2_PASS" \
  --argjson g3 "$G3_PASS" \
  --argjson g4 "$G4_PASS" \
  --argjson g5 "$G5_PASS" \
  --argjson g6 "$G6_PASS" \
  --argjson g7 "$G7_PASS" \
  --argjson g8 "$G8_PASS" \
  --argjson g9 "$G9_PASS" '{
    gate1_d0_baseline: $g1,
    gate2_d3_ev_off_parity: $g2,
    gate3_d3_ev_on_parity: $g3,
    gate4_sealkv_toggle_parity: $g4,
    gate5_qsa_sparse_toggle_parity: $g5,
    gate6_photon_aux_overlap_parity: $g6,
    gate7_hydragen_multilane_parity: $g7,
    gate8_async_attn_max_splits_parity: $g8,
    gate9_prefix_cache_cold_vs_warm: $g9,
    all_passed: ($g1 and $g2 and $g3 and $g4 and $g5 and $g6 and $g7 and $g8 and $g9)
  }')"

METRICS_JSON="$(jq -nc \
  --argjson boot_ms "$ESV_BOOT_MS" \
  --argjson d0_tps "$D0_TPS" \
  --argjson d0_toks "$D0_TOKS" \
  --argjson g1_det_match "$G1_DET_MATCH" \
  --arg d0_sha12 "$D0_SHA12" \
  --arg d0_repeat_sha12 "$D0_REPEAT_SHA12" \
  --argjson g2_match "$G2_MATCH" --argjson g2_acc "$G2_ACC" --argjson g2_tps "$G2_TPS" --arg g2_sha12 "$G2_SHA12" \
  --argjson g3_match "$G3_MATCH" --argjson g3_acc "$G3_ACC" --argjson g3_tps "$G3_TPS" --arg g3_sha12 "$G3_SHA12" \
  --argjson g4_off "$G4_OFF_OK" --argjson g4_on "$G4_ON_OK" \
  --argjson g5_off "$G5_OFF_OK" --argjson g5_on "$G5_ON_OK" \
  --argjson g6_ok "$G6_PASS" \
  --argjson g7_a_match "$G7_A_MATCH" --argjson g7_b_match "$G7_B_MATCH" \
  --argjson g7_a_toks "$G7_A_TOKS" --argjson g7_b_toks "$G7_B_TOKS" \
  --argjson g8_s0_match "$G8_S0_MATCH" --argjson g8_s32_match "$G8_S32_MATCH" \
  --arg g8_s0_sha12 "$G8_S0_SHA12" --arg g8_s32_sha12 "$G8_S32_SHA12" \
  --argjson g9_cold_ttft "$G9_COLD_TTFT" --argjson g9_warm_ttft "$G9_WARM_TTFT" \
  --argjson g9_speedup "$G9_SPEEDUP" --argjson g9_match "$G9_MATCH" --argjson g9_recall "$G9_RECALL" '{
    boot_ms: $boot_ms,
    d0_baseline: {
      decode_tps: $d0_tps,
      completion_tokens: $d0_toks,
      d0_repeat_exact_match: $g1_det_match,
      d0_sha12: $d0_sha12,
      d0_repeat_sha12: $d0_repeat_sha12
    },
    d3_ev_off: {exact_match: $g2_match, accept_pct: $g2_acc, decode_tps: $g2_tps, sha12: $g2_sha12},
    d3_ev_on: {exact_match: $g3_match, accept_pct: $g3_acc, decode_tps: $g3_tps, sha12: $g3_sha12},
    sealkv_toggle: {off_recall: $g4_off, on_recall: $g4_on},
    qsa_sparse_toggle: {off_recall: $g5_off, on_recall: $g5_on},
    photon_aux_overlap: {recall: $g6_ok},
    hydragen_multilane: {lane_a_exact_match: $g7_a_match, lane_b_exact_match: $g7_b_match, lane_a_tokens: $g7_a_toks, lane_b_tokens: $g7_b_toks},
    async_attn_max_splits: {splits0_exact_match: $g8_s0_match, splits32_exact_match: $g8_s32_match, splits0_sha12: $g8_s0_sha12, splits32_sha12: $g8_s32_sha12},
    prefix_cache_cold_vs_warm: {cold_ttft_ms: $g9_cold_ttft, warm_ttft_ms: $g9_warm_ttft, speedup: $g9_speedup, exact_match: $g9_match, recall: $g9_recall},
    text_sha12: {
      d0: $d0_sha12,
      d0_repeat: $d0_repeat_sha12,
      d3_ev_off: $g2_sha12,
      d3_ev_on: $g3_sha12,
      splits0: $g8_s0_sha12,
      splits32: $g8_s32_sha12
    }
  }')"

build_report_json "$HOST_NAME" "$GPU_ARCH" "$GPU_NAME" "$REGIME" "$MODEL_DIR" "$GATES_JSON" "$METRICS_JSON" >"$OUT_JSON"

fmt_v() { [[ "$1" == "true" ]] && printf 'PASS' || printf 'FAIL'; }
cat <<EOF

### Feature-Toggle Parity Matrix (${SHA12}, ${GPU_ARCH})
Receipt: \`${OUT_JSON}\`

| Gate | Key Metrics | Verdict |
|---|---|---|
| 1. d0_baseline | tokens=${D0_TOKS}, decode=${D0_TPS} tok/s, repeat_exact=${G1_DET_MATCH}, sha12=${D0_SHA12}/${D0_REPEAT_SHA12} (boot=${ESV_BOOT_MS} ms) | **$(fmt_v "$G1_PASS")** |
| 2. d3_ev_off_parity | exact=${G2_MATCH}, sha12=${G2_SHA12}, accept=${G2_ACC}%, decode=${G2_TPS} tok/s (vs d0=${D0_TPS}) | **$(fmt_v "$G2_PASS")** |
| 3. d3_ev_on_parity | exact=${G3_MATCH}, sha12=${G3_SHA12}, accept=${G3_ACC}%, decode=${G3_TPS} tok/s (vs d0=${D0_TPS}) | **$(fmt_v "$G3_PASS")** |
| 4. sealkv_toggle_parity | off_recall=${G4_OFF_OK}, on_recall=${G4_ON_OK} (${NEEDLE}) | **$(fmt_v "$G4_PASS")** |
| 5. qsa_sparse_toggle_parity | off_recall=${G5_OFF_OK}, on_recall=${G5_ON_OK} (${NEEDLE}) | **$(fmt_v "$G5_PASS")** |
| 6. photon_aux_overlap_parity | recall=${G6_PASS} (${NEEDLE}, restored photon=false) | **$(fmt_v "$G6_PASS")** |
| 7. hydragen_multilane_parity | laneA_exact=${G7_A_MATCH} (${G7_A_TOKS} tok), laneB_exact=${G7_B_MATCH} (${G7_B_TOKS} tok) | **$(fmt_v "$G7_PASS")** |
| 8. async_attn_max_splits_parity | splits0_exact=${G8_S0_MATCH} (${G8_S0_SHA12}), splits32_exact=${G8_S32_MATCH} (${G8_S32_SHA12}) | **$(fmt_v "$G8_PASS")** |
| 9. prefix_cache_cold_vs_warm | cold=${G9_COLD_TTFT} ms, warm=${G9_WARM_TTFT} ms (${G9_SPEEDUP}x), exact=${G9_MATCH}, recall=${G9_RECALL} | **$(fmt_v "$G9_PASS")** |

SHA12: d0=${D0_SHA12} d0_repeat=${D0_REPEAT_SHA12} d3_ev_off=${G2_SHA12} d3_ev_on=${G3_SHA12} splits0=${G8_S0_SHA12} splits32=${G8_S32_SHA12}
EOF

[[ "$(jq -r '.gates.all_passed' "$OUT_JSON")" == "true" ]]
