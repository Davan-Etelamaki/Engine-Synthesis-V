#!/usr/bin/env bash
# Automated live validation suite for Engine-Synthesis V.
# Pure bash + curl (ZERO Python, ZERO sleep, ZERO nvidia-smi).
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://127.0.0.1:8888}}"
BASE_URL="${BASE_URL%/}"
API_KEY="${API_KEY:-}"
MODEL_NAME="${MODEL_NAME:-default}"
NIAH_TIERS="${NIAH_TIERS:-16384 65536 131072}"
CURL_TIMEOUT="${CURL_TIMEOUT:-180}"

PASS_CNT=0
FAIL_CNT=0
WARN_CNT=0

AUTH_ARGS=()
if [[ -n "$API_KEY" ]]; then
	AUTH_ARGS=(-H "Authorization: Bearer ${API_KEY}")
fi

pass() {
	PASS_CNT=$((PASS_CNT + 1))
	printf '[PASS] %s\n' "$1"
}

fail() {
	FAIL_CNT=$((FAIL_CNT + 1))
	printf '[FAIL] %s\n' "$1" >&2
}

warn() {
	WARN_CNT=$((WARN_CNT + 1))
	printf '[WARN] %s\n' "$1"
}

http_get() {
	local path="$1"
	curl -sS --max-time "$CURL_TIMEOUT" -w '\n%{http_code}' "${AUTH_ARGS[@]}" "${BASE_URL}${path}" || printf '\n000'
}

http_post_json() {
	local path="$1"
	local payload="$2"
	curl -sS --max-time "$CURL_TIMEOUT" -w '\n%{http_code}' \
		-H 'Content-Type: application/json' "${AUTH_ARGS[@]}" \
		-X POST -d "$payload" "${BASE_URL}${path}" || printf '\n000'
}

http_post_file() {
	local path="$1"
	local file="$2"
	curl -sS --max-time "$CURL_TIMEOUT" -w '\n%{http_code}' \
		-H 'Content-Type: application/json' "${AUTH_ARGS[@]}" \
		-X POST --data-binary "@${file}" "${BASE_URL}${path}" || printf '\n000'
}

split_resp_code() {
	printf '%s' "$1" | tail -n 1
}

split_resp_body() {
	printf '%s' "$1" | sed '$d'
}

extract_chat_content() {
	local body="$1"
	if command -v jq >/dev/null 2>&1; then
		printf '%s' "$body" | jq -r '.choices[0].message.content // ""' 2>/dev/null || true
	else
		printf '%s' "$body" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p' | head -n 1
	fi
}

# ---------- 1. Endpoints Health Check ----------
check_endpoints() {
	local resp code body
	for ep in /health /v1/status /v1/telemetry /api/expert-heat /debug/kernel-coverage; do
		resp="$(http_get "$ep")"
		code="$(split_resp_code "$resp")"
		body="$(split_resp_body "$resp")"
		if [[ "$code" == "200" && -n "$body" ]]; then
			pass "GET ${ep} (HTTP 200)"
		elif [[ "$ep" == "/health" || "$ep" == "/v1/status" ]]; then
			fail "GET ${ep} returned HTTP ${code}"
		else
			warn "GET ${ep} returned HTTP ${code}"
		fi
	done

	local mcp_init='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
	resp="$(http_post_json "/mcp" "$mcp_init")"
	code="$(split_resp_code "$resp")"
	body="$(split_resp_body "$resp")"
	if [[ "$code" == "200" && "$body" == *"engine-synthesis-v"* ]]; then
		pass "POST /mcp initialize (HTTP 200)"
	else
		warn "POST /mcp initialize returned HTTP ${code}"
	fi

	local mcp_list='{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
	resp="$(http_post_json "/mcp" "$mcp_list")"
	code="$(split_resp_code "$resp")"
	body="$(split_resp_body "$resp")"
	if [[ "$code" == "200" && "$body" == *"esv_status"* ]]; then
		pass "POST /mcp tools/list (HTTP 200)"
	else
		warn "POST /mcp tools/list returned HTTP ${code}"
	fi
}

# ---------- 2. Lossless Greedy Reproducibility (T=0 x2) ----------
check_greedy_repro() {
	local req='{"model":"'"${MODEL_NAME}"'","temperature":0.0,"seed":42,"max_tokens":48,"stream":false,"messages":[{"role":"user","content":"List the first 8 prime numbers separated by commas."}]}'
	local r1 r2 c1 c2 b1 b2 t1 t2
	r1="$(http_post_json "/v1/chat/completions" "$req")"
	c1="$(split_resp_code "$r1")"
	b1="$(split_resp_body "$r1")"
	r2="$(http_post_json "/v1/chat/completions" "$req")"
	c2="$(split_resp_code "$r2")"
	b2="$(split_resp_body "$r2")"
	if [[ "$c1" != "200" || "$c2" != "200" ]]; then
		fail "greedy reproducibility HTTP codes: run1=${c1} run2=${c2}"
		return
	fi
	t1="$(extract_chat_content "$b1")"
	t2="$(extract_chat_content "$b2")"
	if [[ -n "$t1" && "$t1" == "$t2" ]]; then
		pass "lossless greedy reproducibility (T=0 x2 exact match, ${#t1} chars)"
	else
		fail "greedy reproducibility mismatch: run1='${t1:0:80}' vs run2='${t2:0:80}'"
	fi
}

# ---------- 3. 16K / 64K / 128K Needle-in-a-Haystack Recall ----------
check_niah() {
	local tmp_req
	tmp_req="$(mktemp /tmp/esv_niah_XXXXXX.json)"
	trap 'rm -f "$tmp_req"' RETURN

	local filler="The distributed inference engine schedules paged key-value blocks across VRAM, host RAM, and NVMe tiers while maintaining deterministic decode continuity. "
	local tier needle target_bytes half_bytes cur_bytes resp code body content
	for tier in $NIAH_TIERS; do
		needle="FALCON-9472-${tier}"
		# Approximate ~3.6 bytes per token so the haystack reaches the target token tier.
		target_bytes=$((tier * 36 / 10))
		half_bytes=$((target_bytes / 2))
		{
			printf '{"model":"%s","temperature":0.0,"max_tokens":32,"stream":false,"messages":[{"role":"user","content":"Read the log below and reply ONLY with the exact secret code.\\n' "$MODEL_NAME"
			cur_bytes=0
			while (( cur_bytes < half_bytes )); do
				printf '%s' "$filler"
				cur_bytes=$((cur_bytes + ${#filler}))
			done
			printf '\\nSECRET_CODE=%s\\n' "$needle"
			cur_bytes=0
			while (( cur_bytes < half_bytes )); do
				printf '%s' "$filler"
				cur_bytes=$((cur_bytes + ${#filler}))
			done
			printf '\\nWhat is the exact SECRET_CODE?"}]}'
		} > "$tmp_req"

		resp="$(http_post_file "/v1/chat/completions" "$tmp_req")"
		code="$(split_resp_code "$resp")"
		body="$(split_resp_body "$resp")"
		content="$(extract_chat_content "$body")"
		if [[ "$code" == "200" && "$body" == *"$needle"* ]]; then
			pass "NIAH ${tier} tok tier recalled ${needle}"
		else
			fail "NIAH ${tier} tok tier failed (HTTP ${code}, got='${content:0:80}')"
		fi
	done
}

# ---------- 4. Live Tool-Call Extraction Accuracy (5 Prompts) ----------
check_tool_calls() {
	local tools_json='[
		{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}},
		{"type":"function","function":{"name":"run_sql","description":"Run read-only SQL query","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}}},
		{"type":"function","function":{"name":"create_ticket","description":"Create a support ticket","parameters":{"type":"object","properties":{"title":{"type":"string"},"priority":{"type":"integer"}},"required":["title","priority"]}}},
		{"type":"function","function":{"name":"convert_currency","description":"Convert currency amount","parameters":{"type":"object","properties":{"amount":{"type":"number"},"from":{"type":"string"},"to":{"type":"string"}},"required":["amount","from","to"]}}},
		{"type":"function","function":{"name":"schedule_meeting","description":"Schedule a calendar meeting","parameters":{"type":"object","properties":{"topic":{"type":"string"},"duration_min":{"type":"integer"}},"required":["topic","duration_min"]}}}
	]'

	local prompts=(
		"Check the current weather in Seattle in celsius."
		"Run a SQL query to select id from users with limit 10."
		"Create a priority 1 support ticket titled GPU thermal alert."
		"Convert 250 USD to EUR."
		"Schedule a 30 minute meeting about Q4 release readiness."
	)
	local expected_names=(
		"get_weather"
		"run_sql"
		"create_ticket"
		"convert_currency"
		"schedule_meeting"
	)
	local expected_keys=(
		"city"
		"query"
		"priority"
		"amount"
		"duration_min"
	)

	local idx payload resp code body fname fargs
	for idx in 0 1 2 3 4; do
		payload='{"model":"'"${MODEL_NAME}"'","temperature":0.0,"max_tokens":128,"stream":false,"tools":'"${tools_json}"',"messages":[{"role":"user","content":"'"${prompts[$idx]}"'"}]}'
		resp="$(http_post_json "/v1/chat/completions" "$payload")"
		code="$(split_resp_code "$resp")"
		body="$(split_resp_body "$resp")"
		if [[ "$code" != "200" ]]; then
			fail "tool_call[$idx] (${expected_names[$idx]}) HTTP ${code}"
			continue
		fi
		if command -v jq >/dev/null 2>&1; then
			fname="$(printf '%s' "$body" | jq -r '.choices[0].message.tool_calls[0].function.name // ""' 2>/dev/null || true)"
			fargs="$(printf '%s' "$body" | jq -r '.choices[0].message.tool_calls[0].function.arguments // ""' 2>/dev/null || true)"
			if [[ "$fname" == "${expected_names[$idx]}" ]] && printf '%s' "$fargs" | jq -e "has(\"${expected_keys[$idx]}\")" >/dev/null 2>&1; then
				pass "tool_call[$idx] ${fname} valid JSON args (${expected_keys[$idx]})"
			else
				fail "tool_call[$idx] expected ${expected_names[$idx]}(${expected_keys[$idx]}), got name='${fname}' args='${fargs:0:80}'"
			fi
		else
			if [[ "$body" == *"${expected_names[$idx]}"* && "$body" == *"${expected_keys[$idx]}"* ]]; then
				pass "tool_call[$idx] ${expected_names[$idx]} matched (${expected_keys[$idx]})"
			else
				fail "tool_call[$idx] expected ${expected_names[$idx]}(${expected_keys[$idx]})"
			fi
		fi
	done
}

printf '=== ESV Full Validation Suite: %s ===\n' "$BASE_URL"
check_endpoints
check_greedy_repro
check_niah
check_tool_calls
if [[ "${SKIP_VISION:-0}" != "1" ]]; then
	SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
	if "${SCRIPT_DIR}/validate_vision.sh" "$BASE_URL" "$MODEL_NAME"; then
		pass "vision + video + /v1/responses live suite"
	else
		fail "vision + video + /v1/responses live suite"
	fi
fi
printf '=== Summary: PASS=%d WARN=%d FAIL=%d ===\n' "$PASS_CNT" "$WARN_CNT" "$FAIL_CNT"
if (( FAIL_CNT > 0 )); then
	exit 1
fi
