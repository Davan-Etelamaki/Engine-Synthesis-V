#!/usr/bin/env bash
# validate_system_one.sh — Live 48-parallel System One API + Dynamic Context Sizing validation.
# Pure bash + curl + jq + awk (ZERO Python, event-driven waits).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ESV_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export ESV_ROOT
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
trap 'echo "[s1-val:ERR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

MODEL_DIR="${ESV_MODEL_DIR:-${MODEL_DIR:-}}"
if [[ -z "${MODEL_DIR}" ]]; then
  echo "ERROR: ESV_MODEL_DIR (or MODEL_DIR) must be set to a local model directory." >&2
  exit 2
fi
PORT="${S1_PORT:-8895}"
SERVED_NAME="${S1_SERVED_NAME:-engine-synthesis}"
BATCH="${S1_BATCH:-6}"
SEQ="${S1_SEQ:-393216}"
TOTAL_KV="${S1_TOTAL_KV:-0}"
CACHE_MODE="${S1_CACHE_MODE:-NVFP4}"
PARALLEL_N="${S1_PARALLEL:-48}"
MIN_SLOTS="${S1_MIN_SLOTS:-24}"
EXPECT_KV="${S1_EXPECT_KV:-2359296}"
export ESV_HOST="127.0.0.1"
export ESV_PORT="${PORT}"
export ESV_BASE_URL="http://127.0.0.1:${PORT}"
LOG="/tmp/esv_s1_validate_${PORT}.log"
TMP_DIR="/tmp/esv_s1_run_${PORT}_$$"
mkdir -p "$TMP_DIR"

cleanup() {
  stop_engine
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

start_engine "$MODEL_DIR" "$SERVED_NAME" "$BATCH" "$SEQ" "$TOTAL_KV" "$CACHE_MODE" "$LOG"
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
BASE="${ESV_BASE_URL}"

# 1. Verify /health, /v1/model, /admin/benchmark & /api/system-one/config dynamic slots + KV pool
HEALTH=$(curl_clean -f "${BASE}/health")
MODEL_INFO=$(curl_clean -f "${BASE}/v1/model")
BENCH_INFO=$(curl_clean -f "${BASE}/admin/benchmark")
MAX_BATCH=$(printf '%s' "$MODEL_INFO" | jq -r '.parameters.max_batch_size // 0')
TOTAL_KV=$(printf '%s' "$BENCH_INFO" | jq -r '.total_kv_tokens // 0')
SERVED_MODEL=$(printf '%s' "$HEALTH" | jq -r '.served_name // "engine-synthesis"')
echo "[s1-val] /v1/model + /admin/benchmark: served=${SERVED_MODEL} max_batch_size=${MAX_BATCH} total_kv_tokens=${TOTAL_KV}"
if (( MAX_BATCH < MIN_SLOTS )); then
  echo "[s1-val:FAIL] expected dynamic max_batch_size >= ${MIN_SLOTS}, got ${MAX_BATCH}"
  exit 1
fi
if (( EXPECT_KV > 0 && TOTAL_KV < EXPECT_KV )); then
  echo "[s1-val:FAIL] expected total_kv_tokens >= ${EXPECT_KV}, got ${TOTAL_KV}"
  exit 1
fi

CFG_JSON=$(curl_clean -f "${BASE}/api/system-one/config")
CFG_READY=$(printf '%s' "$CFG_JSON" | jq -r '.ready')
CFG_CONTRACT=$(printf '%s' "$CFG_JSON" | jq -r '.contract')
CFG_SLOTS=$(printf '%s' "$CFG_JSON" | jq -r '.concurrency.max_slots')
echo "[s1-val] /api/system-one/config: ready=${CFG_READY} contract=${CFG_CONTRACT} max_slots=${CFG_SLOTS}"
[[ "$CFG_READY" == "true" ]]
[[ "$CFG_CONTRACT" == "typesafe-2026-09-18" ]]

MODELS_JSON=$(curl_clean -f "${BASE}/v1/models")
M_CNT=$(printf '%s' "$MODELS_JSON" | jq -r '.models | length')
D_CNT=$(printf '%s' "$MODELS_JSON" | jq -r '.data | length')
echo "[s1-val] /v1/models: models[]=${M_CNT} data[]=${D_CNT}"
(( M_CNT >= 2 && D_CNT >= 1 ))

# 2. CORS OPTIONS preflight (204)
CORS_CODE=$(curl_clean -o /dev/null -w '%{http_code}' -X OPTIONS "${BASE}/v1/systemone")
echo "[s1-val] OPTIONS /v1/systemone: HTTP ${CORS_CODE}"
[[ "$CORS_CODE" == "204" ]]

# 3. Error & Idempotency Contract Checks
CODE_415=$(curl_clean -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: text/plain' -d '{}' "${BASE}/v1/systemone")
[[ "$CODE_415" == "415" ]]

CODE_DUP=$(curl_clean -o "${TMP_DIR}/dup.json" -D "${TMP_DIR}/dup.hdr" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' \
  -d '{"model":"engine-synthesis","state":"a","state":"b","questions":{"q":{"type":"noul","instructions":"ok?"}}}' \
  "${BASE}/v1/systemone")
[[ "$CODE_DUP" == "422" ]]
grep -qi "X-System-One-Error-Code: invalid_request" "${TMP_DIR}/dup.hdr"

CODE_UNSUP=$(curl_clean -o /dev/null -D "${TMP_DIR}/unsup.hdr" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' \
  -d '{"model":"no-such-model-xyz","state":"hi","questions":{"q":{"type":"noul","instructions":"ok?"}}}' \
  "${BASE}/v1/systemone")
[[ "$CODE_UNSUP" == "422" ]]
grep -qi "X-System-One-Error-Code: unsupported_model" "${TMP_DIR}/unsup.hdr"

CODE_IMG=$(curl_clean -o /dev/null -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' \
  -d '{"model":"engine-synthesis","state":"hi","images":[{"mediaType":"image/png","base64":"AA=="}],"questions":{"q":{"type":"noul","instructions":"ok?"}}}' \
  "${BASE}/v1/systemone")
[[ "$CODE_IMG" == "422" ]]

BIG_BODY=$(printf '{"model":"engine-synthesis","state":"%*s","questions":{"q":{"type":"noul","instructions":"ok?"}}}' 70000 "")
CODE_413=$(printf '%s' "$BIG_BODY" | curl_clean -o /dev/null -D "${TMP_DIR}/big.hdr" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' --data-binary @- "${BASE}/v1/systemone")
[[ "$CODE_413" == "413" ]]
grep -qi "X-System-One-Error-Code: request_too_large" "${TMP_DIR}/big.hdr"

IDEM_BODY='{"model":"engine-synthesis","state":"Customer was charged twice for order #991.","questions":{"dup":{"type":"noul","instructions":"Does this report a duplicate charge?"}}}'
CODE_ID1=$(curl_clean -o "${TMP_DIR}/id1.json" -D "${TMP_DIR}/id1.hdr" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: idem-test-key-001' \
  -d "$IDEM_BODY" "${BASE}/v1/systemone")
[[ "$CODE_ID1" == "200" ]]
REQ_ID1=$(grep -i '^X-Request-Id:' "${TMP_DIR}/id1.hdr" | awk '{print $2}' | tr -d '\r')

CODE_ID2=$(curl_clean -o "${TMP_DIR}/id2.json" -D "${TMP_DIR}/id2.hdr" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: idem-test-key-001' \
  -d "$IDEM_BODY" "${BASE}/v1/systemone")
[[ "$CODE_ID2" == "200" ]]
grep -qi '^X-Idempotency-Replayed: true' "${TMP_DIR}/id2.hdr"
REQ_ID2=$(grep -i '^X-Request-Id:' "${TMP_DIR}/id2.hdr" | awk '{print $2}' | tr -d '\r')
[[ "$REQ_ID1" == "$REQ_ID2" ]]
cmp -s "${TMP_DIR}/id1.json" "${TMP_DIR}/id2.json"

CODE_CONFLICT=$(curl_clean -o /dev/null -D "${TMP_DIR}/conf.hdr" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: idem-test-key-001' \
  -d '{"model":"engine-synthesis","state":"Different body","questions":{"dup":{"type":"noul","instructions":"Different?"}}}' \
  "${BASE}/v1/systemone")
[[ "$CODE_CONFLICT" == "409" ]]
grep -qi 'X-System-One-Error-Code: idempotency_conflict' "${TMP_DIR}/conf.hdr"
echo "[s1-val] Contract & Idempotency checks: PASS (415/413/422-dup/422-model/422-img/200-replay/409-conflict)"

# 4. Dynamic Context Sizing Header Probes across OpenAI Chat + Responses + Completions
curl_clean -D "${TMP_DIR}/ctx_chat.hdr" -o "${TMP_DIR}/ctx_chat.json" -X POST \
  -H 'Content-Type: application/json' \
  -d '{"model":"engine-synthesis","messages":[{"role":"user","content":"Hello world"}],"max_completion_tokens":32,"n":2,"temperature":0}' \
  "${BASE}/v1/chat/completions"
CTX_CHAT=$(grep -i '^X-ESV-Max-Context-Tokens:' "${TMP_DIR}/ctx_chat.hdr" | awk '{print $2}' | tr -d '\r')
RES_CHAT=$(grep -i '^X-ESV-Reserved-Pages:' "${TMP_DIR}/ctx_chat.hdr" | awk '{print $2}' | tr -d '\r')

curl_clean -D "${TMP_DIR}/ctx_resp.hdr" -o "${TMP_DIR}/ctx_resp.json" -X POST \
  -H 'Content-Type: application/json' \
  -d '{"model":"engine-synthesis","input":"Say ok","max_output_tokens":16,"temperature":0}' \
  "${BASE}/v1/responses"
CTX_RESP=$(grep -i '^X-ESV-Max-Context-Tokens:' "${TMP_DIR}/ctx_resp.hdr" | awk '{print $2}' | tr -d '\r')
RES_RESP=$(grep -i '^X-ESV-Reserved-Pages:' "${TMP_DIR}/ctx_resp.hdr" | awk '{print $2}' | tr -d '\r')
echo "[s1-val] Dynamic context sizing: chat(max_completion_tokens=32,n=2)->max_ctx=${CTX_CHAT},pages=${RES_CHAT} | responses(max_output_tokens=16)->max_ctx=${CTX_RESP},pages=${RES_RESP}"
(( CTX_CHAT > 32 && CTX_CHAT < 256 && RES_CHAT >= 1 && RES_CHAT <= 4 ))
(( CTX_RESP > 16 && CTX_RESP < 256 && RES_RESP >= 1 && RES_RESP <= 3 ))

# 5. Fire PARALLEL_N (48) concurrent System One requests (mix of multi-question choice+score+noul & clairic extraction)
echo "[s1-val] Launching ${PARALLEL_N} parallel System One requests..."
T0=$(date +%s%N)
PIDS=()
for idx in $(seq 1 "$PARALLEL_N"); do
  (
    mode=$(( idx % 4 ))
    if (( mode == 0 )); then
      # Clairic extraction
      BODY='{"model":"clairic","state":"INVOICE INV-2291\nFrom: Northwind Supply\nTotal due: 1080.00","fields":{"invoice_number":{"type":"text"},"total":{"type":"number","decimals":2}}}'
    elif (( mode == 1 )); then
      # Multi-question billing ticket (choice + score + noul)
      BODY=$(printf '{"model":"engine-synthesis","state":"Ticket #%d: I was charged twice for order #4412 and need a refund immediately.","questions":{"team":{"type":"choice","instructions":"Which team should handle this ticket?","options":{"billing":"Payments, invoices, and duplicate charges","support":"Technical bugs and outages"}},"urgency":{"type":"score","instructions":"Rate ticket urgency.","levels":["Low priority","Standard review","Urgent attention"]},"duplicate":{"type":"noul","instructions":"Does the customer report a duplicate charge?"}}}' "$idx")
    elif (( mode == 2 )); then
      # Production outage ticket (choice + score + noul)
      BODY=$(printf '{"model":"engine-synthesis","state":"Ticket #%d: CRITICAL: Production database cluster is completely unreachable and all customers see 503 errors.","questions":{"team":{"type":"choice","instructions":"Which team should handle this ticket?","options":{"operations":"Production outages and infrastructure failures","billing":"Invoice and payment questions"}},"severity":{"type":"score","instructions":"Rate incident severity.","levels":["Routine request","Degraded service","Total outage"]},"outage":{"type":"noul","instructions":"Is this a production outage?"}}}' "$idx")
    else
      # Standalone noul + choice routing
      BODY=$(printf '{"model":"engine-synthesis","state":"Request #%d: How do I reset my password in the settings menu?","questions":{"route":{"type":"choice","instructions":"Pick best queue.","options":{"self_serve":"Password resets and account settings","security":"Active account breach or fraud","billing":"Payment failures"}},"urgent":{"type":"noul","instructions":"Is this an active security breach?"}}}' "$idx")
    fi
    code=$(curl_clean -o "${TMP_DIR}/req_${idx}.json" -D "${TMP_DIR}/req_${idx}.hdr" -w '%{http_code}' -X POST \
      -H 'Content-Type: application/json' -H "Idempotency-Key: s1-par-${idx}" \
      -d "$BODY" "${BASE}/v1/systemone")
    printf '%s %s\n' "$mode" "$code" > "${TMP_DIR}/req_${idx}.status"
  ) &
  PIDS+=($!)
done

for p in "${PIDS[@]}"; do
  wait "$p"
done
T1=$(date +%s%N)
WALL_MS=$(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.1f", (b-a)/1e6}')
RPS=$(awk -v n="$PARALLEL_N" -v ms="$WALL_MS" 'BEGIN{printf "%.2f", (ms>0)?(n*1000.0/ms):0}')

OK_CNT=0
ACC_OK=0
ACC_TOT=0
PROB_OK=0
PROB_TOT=0
for idx in $(seq 1 "$PARALLEL_N"); do
  read -r mode code < "${TMP_DIR}/req_${idx}.status"
  if [[ "$code" != "200" ]]; then
    echo "[s1-val:FAIL] req ${idx} (mode=${mode}) returned HTTP ${code}: $(cat "${TMP_DIR}/req_${idx}.json")"
    continue
  fi
  OK_CNT=$((OK_CNT + 1))
  F="${TMP_DIR}/req_${idx}.json"
  if (( mode == 0 )); then
    inv=$(jq -r '.fields.invoice_number // .data.invoice_number // ""' "$F")
    tot=$(jq -r '.fields.total // .data.total // 0' "$F")
    ACC_TOT=$((ACC_TOT + 1))
    if [[ "$inv" == *"2291"* ]]; then
      ACC_OK=$((ACC_OK + 1))
    elif (( idx == 4 )); then
      echo "[s1-val:DEBUG] mode=0 sample: $(cat "$F")"
    fi
  elif (( mode == 1 )); then
    ch=$(jq -r '.answers.team.choice // ""' "$F")
    psum=$(jq -r '[.answers.team.probabilities[]] | add' "$F")
    noul=$(jq -r '.answers.duplicate.noul // -1' "$F")
    has_conf=$(jq -r '.answers.duplicate | has("confidence")' "$F")
    PROB_TOT=$((PROB_TOT + 1))
    if awk -v s="$psum" 'BEGIN{exit !(s > 0.999 && s < 1.001)}' && [[ "$has_conf" == "false" ]]; then PROB_OK=$((PROB_OK + 1)); fi
    ACC_TOT=$((ACC_TOT + 1))
    if [[ "$ch" == "billing" ]] && awk -v p="$noul" 'BEGIN{exit !(p >= 0.5)}'; then ACC_OK=$((ACC_OK + 1)); fi
  elif (( mode == 2 )); then
    ch=$(jq -r '.answers.team.choice // ""' "$F")
    sev=$(jq -r '.answers.severity.score // -1' "$F")
    leg=$(jq -r '.answers.severity.legend["2"] // ""' "$F")
    noul=$(jq -r '.answers.outage.noul // -1' "$F")
    PROB_TOT=$((PROB_TOT + 1))
    if [[ "$leg" == "Total outage" ]] && awk -v s="$sev" 'BEGIN{exit !(s >= 0.0 && s <= 2.0)}'; then PROB_OK=$((PROB_OK + 1)); fi
    ACC_TOT=$((ACC_TOT + 1))
    if [[ "$ch" == "operations" ]] && awk -v p="$noul" 'BEGIN{exit !(p >= 0.5)}'; then ACC_OK=$((ACC_OK + 1)); fi
  else
    ch=$(jq -r '.answers.route.choice // ""' "$F")
    noul=$(jq -r '.answers.urgent.noul // 1' "$F")
    ACC_TOT=$((ACC_TOT + 1))
    if [[ "$ch" == "self_serve" ]] && awk -v p="$noul" 'BEGIN{exit !(p <= 0.5)}'; then ACC_OK=$((ACC_OK + 1)); fi
  fi
done

echo "[s1-val] ${PARALLEL_N}-parallel System One summary: HTTP_200=${OK_CNT}/${PARALLEL_N} | prob_schema_ok=${PROB_OK}/${PROB_TOT} | accuracy=${ACC_OK}/${ACC_TOT} | wall=${WALL_MS} ms (${RPS} req/s)"
(( OK_CNT == PARALLEL_N ))
(( PROB_OK == PROB_TOT ))
(( ACC_OK * 10 >= ACC_TOT * 8 ))

# 6. Fire OAI_DEC_PARALLEL (24) parallel OpenAI Decisions API (POST /v1/decisions) requests
OAI_DEC_PARALLEL="${OAI_DEC_PARALLEL:-24}"
echo "[s1-val] Launching ${OAI_DEC_PARALLEL} parallel OpenAI Decisions API (/v1/decisions) requests..."
T0_OAI=$(date +%s%N)
OAI_PIDS=()
for idx in $(seq 1 "$OAI_DEC_PARALLEL"); do
  (
    mode=$(( idx % 3 ))
    if (( mode == 0 )); then
      BODY=$(printf '{"model":"gpt-6-luna","input":[{"role":"developer","content":"Classify customer support tickets."},{"role":"user","content":[{"type":"input_text","text":"I was charged twice for order #%d and need an immediate refund."},{"type":"input_json","data":{"ticket_id":%d,"duplicate_charge":true,"amount":89.50}}]},{"type":"function_call","call_id":"call_%d","name":"check_ledger","arguments":"{\\"ticket_id\\":%d}"},{"type":"function_call_output","call_id":"call_%d","output":"{\\"status\\":\\"duplicate_detected\\"}"}],"questions":[{"type":"predicate","name":"is_duplicate","instructions":"Does the customer report a duplicate charge?"},{"type":"choice","name":"team","instructions":"Which team should handle this ticket?","choices":[{"value":"billing","description":"Payments, refunds, and duplicate charges"},{"value":"support","description":"Technical bugs and general help"}]},{"type":"score","name":"urgency","instructions":"Rate ticket urgency.","levels":[{"label":"low","description":"Can wait"},{"label":"medium","description":"Standard SLA"},{"label":"high","description":"Immediate action"}]}]}' "$idx" "$idx" "$idx" "$idx" "$idx")
    elif (( mode == 1 )); then
      BODY=$(printf '{"model":"gpt-6-luna","input":[{"role":"user","content":[{"type":"input_text","text":"CRITICAL: Production database cluster is completely unreachable and all customers see 503 errors."},{"type":"input_json","data":{"incident_id":%d,"http_status":503}}]}],"questions":[{"type":"predicate","name":"is_outage","instructions":"Is this a production outage?"},{"type":"choice","name":"team","instructions":"Which team should handle this incident?","choices":[{"value":"operations","description":"Production outages and infrastructure failures"},{"value":"billing","description":"Invoice and payment questions"}]},{"type":"score","name":"severity","instructions":"Rate incident severity.","levels":[{"label":"routine","description":"Routine request"},{"label":"degraded","description":"Degraded service"},{"label":"outage","description":"Total outage"}]}]}' "$idx")
    else
      BODY=$(printf '{"model":"gpt-6-luna","input":"Request #%d: How do I reset my password in the settings menu?","questions":[{"type":"choice","name":"route","instructions":"Pick the best queue.","choices":["self_serve","security","billing"]},{"type":"predicate","name":"is_breach","instructions":"Is this an active security breach?"}]}' "$idx")
    fi
    code=$(curl_clean -o "${TMP_DIR}/oai_${idx}.json" -D "${TMP_DIR}/oai_${idx}.hdr" -w '%{http_code}' -X POST \
      -H 'Content-Type: application/json' \
      -d "$BODY" "${BASE}/v1/decisions")
    printf '%s %s\n' "$mode" "$code" > "${TMP_DIR}/oai_${idx}.status"
  ) &
  OAI_PIDS+=($!)
done

for p in "${OAI_PIDS[@]}"; do
  wait "$p"
done
T1_OAI=$(date +%s%N)
OAI_WALL_MS=$(awk -v a="$T0_OAI" -v b="$T1_OAI" 'BEGIN{printf "%.1f", (b-a)/1e6}')
OAI_RPS=$(awk -v n="$OAI_DEC_PARALLEL" -v ms="$OAI_WALL_MS" 'BEGIN{printf "%.2f", (ms>0)?(n*1000.0/ms):0}')

OAI_OK=0
OAI_SCHEMA_OK=0
OAI_ACC_OK=0
OAI_ACC_TOT=0
for idx in $(seq 1 "$OAI_DEC_PARALLEL"); do
  read -r mode code < "${TMP_DIR}/oai_${idx}.status"
  if [[ "$code" != "200" ]]; then
    echo "[s1-val:FAIL] oai_dec ${idx} (mode=${mode}) returned HTTP ${code}: $(cat "${TMP_DIR}/oai_${idx}.json")"
    continue
  fi
  OAI_OK=$((OAI_OK + 1))
  F="${TMP_DIR}/oai_${idx}.json"
  obj_t=$(jq -r '.object // ""' "$F")
  has_det=$(jq -r '.usage.input_tokens_details | (has("cached_tokens") and has("cache_write_tokens"))' "$F")
  if (( mode == 0 )); then
    p_dup=$(jq -r '.answers[0].probability // -1' "$F")
    ch=$(jq -r '.answers[1].choice // ""' "$F")
    c_sum=$(jq -r '[.answers[1].probabilities[].probability] | add' "$F")
    s_sum=$(jq -r '[.answers[2].probabilities[].probability] | add' "$F")
    s_lbl=$(jq -r '.answers[2].probabilities[2].label // ""' "$F")
    if [[ "$obj_t" == "decision" ]] && [[ "$has_det" == "true" ]] && [[ "$s_lbl" == "high" ]] && \
       awk -v a="$c_sum" -v b="$s_sum" 'BEGIN{exit !(a > 0.999 && a < 1.001 && b > 0.999 && b < 1.001)}'; then
      OAI_SCHEMA_OK=$((OAI_SCHEMA_OK + 1))
    fi
    OAI_ACC_TOT=$((OAI_ACC_TOT + 1))
    if [[ "$ch" == "billing" ]] && awk -v p="$p_dup" 'BEGIN{exit !(p >= 0.5)}'; then
      OAI_ACC_OK=$((OAI_ACC_OK + 1))
    fi
  elif (( mode == 1 )); then
    p_out=$(jq -r '.answers[0].probability // -1' "$F")
    ch=$(jq -r '.answers[1].choice // ""' "$F")
    c_sum=$(jq -r '[.answers[1].probabilities[].probability] | add' "$F")
    s_sum=$(jq -r '[.answers[2].probabilities[].probability] | add' "$F")
    s_lbl=$(jq -r '.answers[2].probabilities[2].label // ""' "$F")
    if [[ "$obj_t" == "decision" ]] && [[ "$has_det" == "true" ]] && [[ "$s_lbl" == "outage" ]] && \
       awk -v a="$c_sum" -v b="$s_sum" 'BEGIN{exit !(a > 0.999 && a < 1.001 && b > 0.999 && b < 1.001)}'; then
      OAI_SCHEMA_OK=$((OAI_SCHEMA_OK + 1))
    fi
    OAI_ACC_TOT=$((OAI_ACC_TOT + 1))
    if [[ "$ch" == "operations" ]] && awk -v p="$p_out" 'BEGIN{exit !(p >= 0.5)}'; then
      OAI_ACC_OK=$((OAI_ACC_OK + 1))
    fi
  else
    ch=$(jq -r '.answers[0].choice // ""' "$F")
    c_sum=$(jq -r '[.answers[0].probabilities[].probability] | add' "$F")
    p_br=$(jq -r '.answers[1].probability // 1' "$F")
    if [[ "$obj_t" == "decision" ]] && [[ "$has_det" == "true" ]] && \
       awk -v a="$c_sum" 'BEGIN{exit !(a > 0.999 && a < 1.001)}'; then
      OAI_SCHEMA_OK=$((OAI_SCHEMA_OK + 1))
    fi
    OAI_ACC_TOT=$((OAI_ACC_TOT + 1))
    if [[ "$ch" == "self_serve" ]] && awk -v p="$p_br" 'BEGIN{exit !(p <= 0.5)}'; then
      OAI_ACC_OK=$((OAI_ACC_OK + 1))
    fi
  fi
done

echo "[s1-val] ${OAI_DEC_PARALLEL}-parallel OpenAI Decisions summary: HTTP_200=${OAI_OK}/${OAI_DEC_PARALLEL} | schema_ok=${OAI_SCHEMA_OK}/${OAI_DEC_PARALLEL} | accuracy=${OAI_ACC_OK}/${OAI_ACC_TOT} | wall=${OAI_WALL_MS} ms (${OAI_RPS} req/s)"
(( OAI_OK == OAI_DEC_PARALLEL ))
(( OAI_SCHEMA_OK == OAI_DEC_PARALLEL ))
(( OAI_ACC_OK * 10 >= OAI_ACC_TOT * 8 ))

# 7. Token Counting (exact parity) & Compaction
echo "[s1-val] Checking Token Counting (/v1/responses/input_tokens, /v1/messages/count_tokens) & Compaction (/v1/responses/compact)..."
TC_BODY='{"instructions":"Answer concisely in one sentence.","input":"Explain why prefix caching accelerates multi-turn LLM inference.","max_output_tokens":16,"temperature":0.0,"enable_thinking":false}'
TC_COUNT_JSON=$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$TC_BODY" "${BASE}/v1/responses/input_tokens")
TC_OBJ=$(echo "$TC_COUNT_JSON" | jq -r '.object // ""')
TC_IN=$(echo "$TC_COUNT_JSON" | jq -r '.input_tokens // 0')
[[ "$TC_OBJ" == "response.input_tokens" ]]
(( TC_IN > 0 ))

TC_RESP_JSON=$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$TC_BODY" "${BASE}/v1/responses")
TC_RESP_IN=$(echo "$TC_RESP_JSON" | jq -r '.usage.input_tokens // -1')
TC_RESP_ID=$(echo "$TC_RESP_JSON" | jq -r '.id // ""')
echo "[s1-val] /v1/responses/input_tokens=${TC_IN} vs /v1/responses usage.input_tokens=${TC_RESP_IN} (resp_id=${TC_RESP_ID})"
(( TC_IN == TC_RESP_IN ))
[[ -n "$TC_RESP_ID" ]]

# Verify chained previous_response_id token counting parity
TC_CHAIN_BODY=$(printf '{"previous_response_id":"%s","input":"Now summarize that in 5 words.","max_output_tokens":16,"temperature":0.0,"enable_thinking":false}' "$TC_RESP_ID")
TC_CHAIN_COUNT=$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$TC_CHAIN_BODY" "${BASE}/v1/responses/input_tokens" | jq -r '.input_tokens // 0')
TC_CHAIN_RESP_IN=$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$TC_CHAIN_BODY" "${BASE}/v1/responses" | jq -r '.usage.input_tokens // -1')
echo "[s1-val] chained input_tokens=${TC_CHAIN_COUNT} vs usage.input_tokens=${TC_CHAIN_RESP_IN}"
(( TC_CHAIN_COUNT == TC_CHAIN_RESP_IN ))
(( TC_CHAIN_COUNT > TC_IN ))

# Anthropic count_tokens parity
ANTH_TC_IN=$(curl_clean -f -X POST -H 'Content-Type: application/json' \
  -d '{"system":"Be brief.","messages":[{"role":"user","content":"Hello world"}]}' \
  "${BASE}/v1/messages/count_tokens" | jq -r '.input_tokens // 0')
echo "[s1-val] /v1/messages/count_tokens=${ANTH_TC_IN}"
(( ANTH_TC_IN > 0 ))

# Stateless compaction + round-trip into /v1/responses/input_tokens
CMP_JSON=$(curl_clean -f -X POST -H 'Content-Type: application/json' \
  -d '{"instructions":"Keep key facts.","input":[{"role":"user","content":"My server IP is 10.0.0.42 and the deployment code is ZEBRA-7."},{"role":"assistant","content":"Noted: server IP 10.0.0.42, deployment code ZEBRA-7."},{"role":"user","content":"Remember both values for the next turn."}]}' \
  "${BASE}/v1/responses/compact")
CMP_OBJ=$(echo "$CMP_JSON" | jq -r '.object // ""')
CMP_TYPE=$(echo "$CMP_JSON" | jq -r '.output[0].type // ""')
CMP_ENC=$(echo "$CMP_JSON" | jq -r '.output[0].encrypted_content // ""')
echo "[s1-val] /v1/responses/compact object=${CMP_OBJ} item_type=${CMP_TYPE} enc_len=${#CMP_ENC}"
[[ "$CMP_OBJ" == "response.compaction" ]]
[[ "$CMP_TYPE" == "compaction" ]]
(( ${#CMP_ENC} > 0 ))

CMP_RT_BODY=$(jq -nc --arg enc "$CMP_ENC" '{"input":[{"type":"compaction","encrypted_content":$enc},{"role":"user","content":"What is the deployment code?"}]}')
CMP_RT_IN=$(curl_clean -f -X POST -H 'Content-Type: application/json' -d "$CMP_RT_BODY" "${BASE}/v1/responses/input_tokens" | jq -r '.input_tokens // 0')
echo "[s1-val] compaction round-trip input_tokens=${CMP_RT_IN}"
(( CMP_RT_IN > 0 ))

# 8. OpenAI Responses SSE Streaming Spec Parity
echo "[s1-val] Checking OpenAI Responses SSE Streaming (/v1/responses stream=true)..."
SSE_FILE="${TMP_DIR}/responses_sse.txt"
curl_clean -f -N -X POST -H 'Content-Type: application/json' \
  -d '{"instructions":"Reply briefly.","input":"Count from 1 to 5.","max_output_tokens":32,"temperature":0.0,"enable_thinking":false,"stream":true}' \
  "${BASE}/v1/responses" > "$SSE_FILE"
grep -q 'event: response.created' "$SSE_FILE"
grep -q 'event: response.in_progress' "$SSE_FILE"
grep -q 'event: response.output_text.delta' "$SSE_FILE"
grep -q 'event: response.output_text.done' "$SSE_FILE"
grep -q 'event: response.completed' "$SSE_FILE"

SSE_INC_FILE="${TMP_DIR}/responses_sse_inc.txt"
curl_clean -f -N -X POST -H 'Content-Type: application/json' \
  -d '{"input":"Write a 500 word essay about distributed systems and consensus algorithms.","max_output_tokens":4,"temperature":0.0,"enable_thinking":false,"stream":true}' \
  "${BASE}/v1/responses" > "$SSE_INC_FILE"
grep -q 'event: response.created' "$SSE_INC_FILE"
grep -q 'event: response.in_progress' "$SSE_INC_FILE"
grep -q 'event: response.incomplete' "$SSE_INC_FILE"
echo "[s1-val] OpenAI Responses SSE streaming (completed + incomplete lifecycle) PASS"

# 9. OpenAI WebSocket Mode (generate:false warmup + 4 multiplexed cross-lane forks)
echo "[s1-val] Checking OpenAI WebSocket Mode (ws://127.0.0.1:${PORT}/v1/responses)..."
WS_PROBE_BIN="${ESV_ROOT}/bin/ws-probe"
if [[ ! -x "$WS_PROBE_BIN" ]]; then
  echo "[s1-val] Building ${WS_PROBE_BIN}..."
  make -C "${ESV_ROOT}" bin/ws-probe
fi
"$WS_PROBE_BIN" --host 127.0.0.1 --port "$PORT"
stop_engine
echo "[s1-val] ALL SYSTEM ONE, OPENAI DECISIONS, TOKEN COUNTING, COMPACTION, STREAMING & WEBSOCKET GATES PASSED!"

OUT_DIR="${ESV_BENCH_OUT:-${ESV_ROOT}/bench_results}"
mkdir -p "$OUT_DIR"
TS_SLUG="$(date -u +%Y%m%dT%H%M%SZ)"
SHA12="$(get_sha12)"
IFS='|' read -r GPU_NAME GPU_ARCH <<<"$(detect_gpu_info)"
S1_OK_PCT=$(awk -v ok="$OK_CNT" -v tot="$PARALLEL_N" 'BEGIN{printf "%.2f", (tot>0)?(ok*100.0/tot):0}')
DEC_OK_PCT=$(awk -v ok="$OAI_OK" -v tot="$OAI_DEC_PARALLEL" 'BEGIN{printf "%.2f", (tot>0)?(ok*100.0/tot):0}')
OUT_JSON="${OUT_DIR}/s1_${TS_SLUG}_${SHA12}.json"

jq -n \
  --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --arg arch "$GPU_ARCH" \
  --arg gpu "$GPU_NAME" \
  --arg sha12 "$SHA12" \
  --argjson parallel_n "$PARALLEL_N" \
  --argjson s1_wall_ms "$WALL_MS" \
  --argjson s1_rps "$RPS" \
  --argjson s1_ok "$OK_CNT" \
  --argjson s1_ok_pct "$S1_OK_PCT" \
  --argjson s1_acc_ok "$ACC_OK" \
  --argjson s1_acc_tot "$ACC_TOT" \
  --argjson dec_wall_ms "$OAI_WALL_MS" \
  --argjson dec_rps "$OAI_RPS" \
  --argjson dec_ok "$OAI_OK" \
  --argjson dec_ok_pct "$DEC_OK_PCT" \
  '{
    schema_version: 1,
    timestamp: $ts,
    arch: $arch,
    gpu: $gpu,
    sha12: $sha12,
    parallel_n: $parallel_n,
    s1_wall_ms: $s1_wall_ms,
    s1_rps: $s1_rps,
    s1_ok: $s1_ok,
    s1_ok_pct: $s1_ok_pct,
    s1_acc_ok: $s1_acc_ok,
    s1_acc_tot: $s1_acc_tot,
    dec_wall_ms: $dec_wall_ms,
    dec_rps: $dec_rps,
    dec_ok: $dec_ok,
    dec_ok_pct: $dec_ok_pct,
    gates_passed: 9
  }' > "$OUT_JSON"
echo "[s1-val] Report written: ${OUT_JSON}"

SUITE_KEY="s1_sm89-host_sm89"
if [[ "$GPU_ARCH" == "sm_120" ]]; then
  SUITE_KEY="s1_ws_sm120"
fi
"${SCRIPT_DIR}/check_perf_regression.sh" "$SUITE_KEY" "$OUT_JSON"
