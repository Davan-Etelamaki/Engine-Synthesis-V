#!/usr/bin/env bash
# validate_orin.sh — Real-weights E2E validation for EmbeddingGemma-2 EXL3 on Jetson Orin (sm_87).
# Pure bash + curl + jq + awk (ZERO Python, ZERO sleep).
#
# Usage:
#   ORIN_PRE_CUTOVER=1 ./scripts/bench/validate_orin.sh   # boot :8011 on Orin, compare cos vs incumbent :8010
#   ORIN_PRE_CUTOVER=0 ./scripts/bench/validate_orin.sh   # validate live :8010 on Orin
set -euo pipefail

ORIN_HOST="${ORIN_HOST:?Set ORIN_HOST=user@host (e.g. ORIN_HOST=ops@orin-host)}"
ORIN_MODEL="${ORIN_MODEL:?Set ORIN_MODEL=/path/to/embeddinggemma-2-exl3 on remote host}"
ORIN_SSH_KEY="${ORIN_SSH_KEY:-}"
ORIN_BIN="${ORIN_BIN:-/opt/engine-synthesis-v/bin/engine-synthesis}"
ORIN_LIB="${ORIN_LIB:-/opt/engine-synthesis-v/bin}"
ORIN_PRE_CUTOVER="${ORIN_PRE_CUTOVER:-1}"
ORIN_POOLING="${ORIN_POOLING:-last}"
ORIN_PORT="${ORIN_PORT:-8011}"
ORIN_REF_PORT="${ORIN_REF_PORT:-8010}"
MIN_COS="${ORIN_MIN_COS:-0.990}"

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10)
if [[ -n "$ORIN_SSH_KEY" ]]; then
  SSH_OPTS=(-i "$ORIN_SSH_KEY" "${SSH_OPTS[@]}")
fi

echo "[orin-validate] host=${ORIN_HOST} pre_cutover=${ORIN_PRE_CUTOVER} model=${ORIN_MODEL} pooling=${ORIN_POOLING}"

ssh "${SSH_OPTS[@]}" "$ORIN_HOST" bash -s -- \
  "$ORIN_BIN" "$ORIN_LIB" "$ORIN_MODEL" "$ORIN_PRE_CUTOVER" "$ORIN_POOLING" "$ORIN_PORT" "$ORIN_REF_PORT" "$MIN_COS" <<'REMOTE_EOF'
set -euo pipefail
BIN="$1"
LIBDIR="$2"
MODEL="$3"
PRE_CUTOVER="$4"
POOLING="$5"
TEST_PORT="$6"
REF_PORT="$7"
MIN_COS="$8"

TARGET_PORT="$REF_PORT"
TMP_PID=""
LOG_FILE="/tmp/esv_orin_validate_$$.log"

cleanup() {
  if [ -n "$TMP_PID" ] && kill -0 "$TMP_PID" 2>/dev/null; then
    kill "$TMP_PID" 2>/dev/null || true
    wait "$TMP_PID" 2>/dev/null || true
  fi
  rm -f "$LOG_FILE" /tmp/esv_orin_v1_$$.txt /tmp/esv_orin_v2_$$.txt /tmp/esv_orin_ref_$$.txt
}
trap cleanup EXIT

if [ "$PRE_CUTOVER" = "1" ]; then
  TARGET_PORT="$TEST_PORT"
  : > "$LOG_FILE"
  LD_LIBRARY_PATH="$LIBDIR" "$BIN" --serve \
    --model-dir "$MODEL" \
    --served-name embeddinggemma-2 \
    --pooling "$POOLING" \
    --host 127.0.0.1 --port "$TARGET_PORT" >"$LOG_FILE" 2>&1 &
  TMP_PID=$!
  if ! timeout 60 bash -c "tail -n +1 -f '$LOG_FILE' | grep -m1 'HTTP server listening'" >/dev/null; then
    echo "[orin-validate:FAIL] server failed to start on :${TARGET_PORT}"
    cat "$LOG_FILE"
    exit 1
  fi
fi

BASE="http://127.0.0.1:${TARGET_PORT}"
REF="http://127.0.0.1:${REF_PORT}"

# 1. /health, /admin, /v1/models
HEALTH="$(curl -sf --max-time 60 "${BASE}/health")"
echo "$HEALTH" | jq -e '.status == "ok"' >/dev/null || { echo "[orin-validate:FAIL] /health: $HEALTH"; exit 1; }
ADMIN_CODE="$(curl -s --max-time 60 -o /dev/null -w '%{http_code}' "${BASE}/admin")"
[ "$ADMIN_CODE" = "200" ] || { echo "[orin-validate:FAIL] /admin HTTP $ADMIN_CODE"; exit 1; }
MODELS="$(curl -sf --max-time 60 "${BASE}/v1/models")"
echo "$MODELS" | jq -e '.data[0].id == "embeddinggemma-2"' >/dev/null || { echo "[orin-validate:FAIL] /v1/models: $MODELS"; exit 1; }
echo "[PASS] health_admin_models"

vec_cos() {
  awk 'NR==FNR { a[NR]=$1; n=NR; next } { dot += a[FNR]*$1; na += a[FNR]*a[FNR]; nb += $1*$1 } END { if (na<=0 || nb<=0) print 0; else printf "%.6f", dot/(sqrt(na)*sqrt(nb)) }' "$1" "$2"
}

vec_norm() {
  awk '{ s += $1*$1 } END { printf "%.6f", sqrt(s) }' "$1"
}

# 2. 5 Real Probes: unit norm, determinism (2 runs), and cosine similarity vs incumbent :8010
PROBES=(
  "hello"
  "task: search result | query: What is the capital of France?"
  "title: none | text: Paris is the capital and largest city of France."
  "task: code retrieval | query: fn main() { println('hello world') }"
  "The quick brown fox jumps over the lazy dog near the riverbank."
)

MIN_REF_COS="1.000000"
for i in "${!PROBES[@]}"; do
  P="${PROBES[$i]}"
  BODY="$(jq -nc --arg inp "$P" '{model:"embeddinggemma-2", input:$inp}')"
  R1="$(curl -sf --max-time 60 "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d "$BODY")"
  R2="$(curl -sf --max-time 60 "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d "$BODY")"
  LEN1="$(jq -r '.data[0].embedding | length' <<<"$R1")"
  [ "$LEN1" = "768" ] || { echo "[orin-validate:FAIL] probe $i len=$LEN1 != 768"; exit 1; }
  jq -r '.data[0].embedding[]' <<<"$R1" > "/tmp/esv_orin_v1_$$.txt"
  jq -r '.data[0].embedding[]' <<<"$R2" > "/tmp/esv_orin_v2_$$.txt"
  N1="$(vec_norm "/tmp/esv_orin_v1_$$.txt")"
  DET="$(vec_cos "/tmp/esv_orin_v1_$$.txt" "/tmp/esv_orin_v2_$$.txt")"
  awk -v n="$N1" 'BEGIN { d = n - 1.0; if (d < 0) d = -d; exit (d < 0.001) ? 0 : 1 }' || { echo "[orin-validate:FAIL] probe $i norm=$N1"; exit 1; }
  awk -v d="$DET" 'BEGIN { exit (d >= 0.999999) ? 0 : 1 }' || { echo "[orin-validate:FAIL] probe $i det_cos=$DET"; exit 1; }
  if [ "$PRE_CUTOVER" = "1" ]; then
    RREF="$(curl -sf --max-time 60 "${REF}/v1/embeddings" -H "Content-Type: application/json" -d "$BODY")"
    jq -r '.data[0].embedding[]' <<<"$RREF" > "/tmp/esv_orin_ref_$$.txt"
    RCOS="$(vec_cos "/tmp/esv_orin_v1_$$.txt" "/tmp/esv_orin_ref_$$.txt")"
    MIN_REF_COS="$(awk -v a="$MIN_REF_COS" -v b="$RCOS" 'BEGIN { printf "%.6f", (b < a) ? b : a }')"
    awk -v c="$RCOS" -v m="$MIN_COS" 'BEGIN { exit (c >= m) ? 0 : 1 }' || { echo "[orin-validate:FAIL] probe $i cos_vs_incumbent=$RCOS < $MIN_COS"; exit 1; }
    echo "[PASS] probe_${i} len=768 norm=${N1} det=${DET} cos_vs_8010=${RCOS}"
  else
    echo "[PASS] probe_${i} len=768 norm=${N1} det=${DET}"
  fi
done

# 3. MRL dimensions 128/256/512/768 + invalid dim 999
P0="${PROBES[1]}"
R768="$(curl -sf --max-time 60 "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d "$(jq -nc --arg inp "$P0" '{model:"embeddinggemma-2", input:$inp, dimensions:768}')")"
jq -r '.data[0].embedding[]' <<<"$R768" > "/tmp/esv_orin_v1_$$.txt"
for d in 128 256 512 768; do
  RD="$(curl -sf --max-time 60 "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d "$(jq -nc --arg inp "$P0" --argjson d "$d" '{model:"embeddinggemma-2", input:$inp, dimensions:$d}')")"
  LD="$(jq -r '.data[0].embedding | length' <<<"$RD")"
  [ "$LD" = "$d" ] || { echo "[orin-validate:FAIL] MRL dim=$d got len=$LD"; exit 1; }
  jq -r '.data[0].embedding[]' <<<"$RD" > "/tmp/esv_orin_v2_$$.txt"
  ND="$(vec_norm "/tmp/esv_orin_v2_$$.txt")"
  awk -v n="$ND" 'BEGIN { d = n - 1.0; if (d < 0) d = -d; exit (d < 0.001) ? 0 : 1 }' || { echo "[orin-validate:FAIL] MRL dim=$d norm=$ND"; exit 1; }
  head -n "$d" "/tmp/esv_orin_v1_$$.txt" > "/tmp/esv_orin_ref_$$.txt"
  NCOS="$(vec_cos "/tmp/esv_orin_v2_$$.txt" "/tmp/esv_orin_ref_$$.txt")"
  awk -v c="$NCOS" 'BEGIN { exit (c >= 0.9999) ? 0 : 1 }' || { echo "[orin-validate:FAIL] MRL dim=$d nesting cos=$NCOS"; exit 1; }
done
BAD_CODE="$(curl -s --max-time 60 -o /dev/null -w '%{http_code}' "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d '{"model":"embeddinggemma-2","input":"hello","dimensions":999}')"
[ "$BAD_CODE" = "400" ] || { echo "[orin-validate:FAIL] invalid dim 999 HTTP $BAD_CODE != 400"; exit 1; }
echo "[PASS] mrl_128_256_512_768_and_invalid_400"

# 4. Batch input + warm latency + RSS
RBATCH="$(curl -sf --max-time 60 "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d '{"model":"embeddinggemma-2","input":["hello","world"]}')"
BLEN="$(jq -r '.data | length' <<<"$RBATCH")"
[ "$BLEN" = "2" ] || { echo "[orin-validate:FAIL] batch len=$BLEN != 2"; exit 1; }

T0="$(date +%s%3N)"
for _ in 1 2 3 4 5; do
  curl -sf --max-time 60 "${BASE}/v1/embeddings" -H "Content-Type: application/json" -d "$(jq -nc --arg inp "$P0" '{model:"embeddinggemma-2", input:$inp}')" >/dev/null
done
T1="$(date +%s%3N)"
AVG_MS="$(awk -v t0="$T0" -v t1="$T1" 'BEGIN { printf "%.1f", (t1 - t0) / 5.0 }')"
RSS_KB="0"
if [ -n "$TMP_PID" ] && [ -r "/proc/${TMP_PID}/status" ]; then
  RSS_KB="$(awk '/^VmRSS:/ { print $2 }' "/proc/${TMP_PID}/status")"
fi
RSS_MB="$(awk -v k="$RSS_KB" 'BEGIN { printf "%.1f", k / 1024.0 }')"
echo "[PASS] batch_and_perf avg_ms=${AVG_MS} rss_mb=${RSS_MB} min_cos_vs_8010=${MIN_REF_COS}"
echo "[orin-validate:PASS] ALL REAL-WEIGHTS GATES PASSED"
REMOTE_EOF
