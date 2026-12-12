#!/usr/bin/env bash
# 6-Gate Live Release E2E Verifier + overlap_check + repeat_check for Engine-Synthesis-V.
# Pure bash + curl + jq + awk (ZERO .py files, ZERO sleep).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

BASE_URL="${BASE_URL:-http://127.0.0.1:8888}"
MODEL_NAME="${MODEL_NAME:-engine-synthesis}"
API_KEY="${API_KEY:-}"
CURL_TIMEOUT="${CURL_TIMEOUT:-120}"
MODE="all"
OVERLAP_LANES="${OVERLAP_LANES:-2}"
REPEAT_RUNS="${REPEAT_RUNS:-3}"
MAX_LOGPROB_DELTA="${MAX_LOGPROB_DELTA:-0.02}"
EXPECT_DFLASH=0

usage() {
	cat <<'EOF'
Usage: e2e_verify.sh [OPTIONS]

Pure bash 6-gate release verifier, overlap_check oracle, and repeat_check oracle.

Options:
  --url URL            Server base URL (default: http://127.0.0.1:8888)
  --model NAME         Served model name (default: engine-synthesis)
  --api-key KEY        Optional Bearer token
  --all                Run all 6 gates (default)
  --overlap-check      Run concurrent overlap NLL/output corruption oracle only
  --repeat-check       Run greedy repeatability / determinism oracle only
  --expect-dflash      After decode probes, query /metrics and assert es_dflash_drafts_total > 0 and es_faulted_jobs_total == 0
  --self-test          Run offline positive + sabotaged negative-control proofs (no server required)
  --dry-run            Print gate plan and exit 0
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--url) BASE_URL="$2"; shift 2 ;;
		--model) MODEL_NAME="$2"; shift 2 ;;
		--api-key) API_KEY="$2"; shift 2 ;;
		--all) MODE="all"; shift ;;
		--overlap-check) MODE="overlap"; shift ;;
		--repeat-check) MODE="repeat"; shift ;;
		--expect-dflash) EXPECT_DFLASH=1; shift ;;
		--self-test) MODE="self_test"; shift ;;
		--dry-run) MODE="dry_run"; shift ;;
		-h|--help) usage; exit 0 ;;
		*) echo "Unknown option: $1" >&2; exit 2 ;;
	esac
done

BASE_URL="${BASE_URL%/}"
PASS_CNT=0
FAIL_CNT=0
SKIP_CNT=0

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

skip() {
	SKIP_CNT=$((SKIP_CNT + 1))
	printf '[SKIP] %s\n' "$1"
}

# Pure bash/awk comparison oracle for repeat_check:
# Returns 0 iff all given output files have identical non-empty text.
compare_repeat_outputs() {
	local base_file="$1"
	shift
	local base_txt
	base_txt="$(cat "$base_file")"
	if [[ -z "$base_txt" ]]; then
		echo "repeat_check: baseline output is empty" >&2
		return 1
	fi
	local idx=2
	for f in "$@"; do
		local cur_txt
		cur_txt="$(cat "$f")"
		if [[ "$cur_txt" != "$base_txt" ]]; then
			echo "repeat_check: run ${idx} diverged from run 1" >&2
			return 1
		fi
		idx=$((idx + 1))
	done
	return 0
}

# Pure bash/awk comparison oracle for overlap_check:
# Compares concurrent output text + per-token logprob series against solo baseline.
# Args: solo_txt_file conc_txt_file solo_lp_file conc_lp_file max_delta
compare_overlap_pair() {
	local solo_txt_f="$1"
	local conc_txt_f="$2"
	local solo_lp_f="$3"
	local conc_lp_f="$4"
	local max_delta="${5:-0.02}"

	local s_txt c_txt
	s_txt="$(cat "$solo_txt_f")"
	c_txt="$(cat "$conc_txt_f")"
	if [[ -z "$s_txt" || "$s_txt" != "$c_txt" ]]; then
		echo "overlap_check: token text diverged under concurrent overlap" >&2
		return 1
	fi

	if [[ -s "$solo_lp_f" && -s "$conc_lp_f" ]]; then
		local lp_ok
		lp_ok="$(awk -v tol="$max_delta" '
			NR == FNR { a[NR] = $1 + 0.0; na = NR; next }
			{ b[FNR] = $1 + 0.0; nb = FNR }
			END {
				if (na != nb || na == 0) { print "0"; exit }
				for (i = 1; i <= na; i++) {
					d = a[i] - b[i];
					if (d < 0) d = -d;
					if (d > tol) { print "0"; exit }
				}
				print "1"
			}
		' "$solo_lp_f" "$conc_lp_f")"
		if [[ "$lp_ok" != "1" ]]; then
			echo "overlap_check: logprob delta exceeded ${max_delta} under concurrent overlap" >&2
			return 1
		fi
	fi
	return 0
}

# Pure bash/awk thermal-gated ABBA counterbalanced A/B check (D12-06 mrig):
# Input file lines: "ARM TPS START_TEMP END_TEMP"
compare_mrig_abba() {
	local rounds_file="$1"
	local max_start_temp="${2:-72}"
	local max_delta_temp="${3:-8}"
	local ok
	ok="$(awk -v max_t="$max_start_temp" -v max_dt="$max_delta_temp" '
		NF >= 4 {
			n++
			arm[n] = $1; tps[n] = $2 + 0.0; st[n] = $3 + 0; et[n] = $4 + 0
			if (st[n] > max_t || (et[n] - st[n]) > max_dt) { print "THERMAL"; exit }
			if (arm[n] == "A") { sa += tps[n]; na++ }
			else if (arm[n] == "B") { sb += tps[n]; nb++ }
		}
		END {
			if (n < 4 || na != nb || na == 0) { print "INSUFFICIENT"; exit }
			if (!(arm[1] != arm[2] && arm[2] == arm[3] && arm[1] == arm[4])) { print "UNBALANCED"; exit }
			print "OK"
		}
	' "$rounds_file")"
	[[ "$ok" == "OK" ]]
}

# Pure bash/awk cross-engine logit parity oracle (D12-07):
# Compares two 1-column logit files for top-1 argmax agreement and max_abs_err <= tol.
compare_oracle_logits() {
	local ref_file="$1"
	local cand_file="$2"
	local max_abs_tol="${3:-0.05}"
	local ok
	ok="$(awk -v tol="$max_abs_tol" '
		NR == FNR { a[NR] = $1 + 0.0; na = NR; next }
		{ b[FNR] = $1 + 0.0; nb = FNR }
		END {
			if (na == 0 || na != nb) { print "0"; exit }
			ra = 1; ca = 1
			for (i = 1; i <= na; i++) {
				if (a[i] > a[ra]) ra = i
				if (b[i] > b[ca]) ca = i
				d = a[i] - b[i]; if (d < 0) d = -d
				if (d > tol) { print "0"; exit }
			}
			if (ra != ca) { print "0"; exit }
			print "1"
		}
	' "$ref_file" "$cand_file")"
	[[ "$ok" == "1" ]]
}

# Pure bash/awk Prometheus /metrics oracle for --expect-dflash:
# Asserts es_dflash_drafts_total > 0 and es_faulted_jobs_total == 0.
check_dflash_metrics_file() {
	local metrics_file="$1"
	local res
	res="$(awk '
		/^[[:space:]]*#/ { next }
		/^es_dflash_drafts_total(\{[^}]*\})?[[:space:]]+/ {
			drafts_seen = 1
			drafts_val += $NF + 0.0
		}
		/^es_faulted_jobs_total(\{[^}]*\})?[[:space:]]+/ {
			faults_seen = 1
			faults_val += $NF + 0.0
		}
		/^es_wiring_alarms_total(\{[^}]*\})?[[:space:]]+/ {
			alarms_seen = 1
			alarms_val += $NF + 0.0
		}
		END {
			if (!drafts_seen) { print "MISSING_DRAFTS"; exit }
			if (!faults_seen) { print "MISSING_FAULTS"; exit }
			if (drafts_val <= 0) { printf "ZERO_DRAFTS:%g\n", drafts_val; exit }
			if (faults_val != 0) { printf "NONZERO_FAULTS:%g\n", faults_val; exit }
			if (alarms_seen && alarms_val != 0) { printf "NONZERO_ALARMS:%g\n", alarms_val; exit }
			printf "OK:%g:%g\n", drafts_val, faults_val
		}
	' "$metrics_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

run_self_test() {
	local tmp
	tmp="$(mktemp -d /tmp/esv_e2e_selftest_XXXXXX)"
	trap 'rm -rf "$tmp"' RETURN

	# 1. repeat_check GREEN arm
	printf 'The answer is 42.' > "${tmp}/r1.txt"
	printf 'The answer is 42.' > "${tmp}/r2.txt"
	printf 'The answer is 42.' > "${tmp}/r3.txt"
	if compare_repeat_outputs "${tmp}/r1.txt" "${tmp}/r2.txt" "${tmp}/r3.txt"; then
		pass "self-test repeat_check GREEN arm (identical greedy outputs)"
	else
		fail "self-test repeat_check GREEN arm unexpectedly failed"
	fi

	# 2. repeat_check RED sabotage arm
	printf 'The answer is 43.' > "${tmp}/r3_bad.txt"
	if compare_repeat_outputs "${tmp}/r1.txt" "${tmp}/r2.txt" "${tmp}/r3_bad.txt" 2>/dev/null; then
		fail "self-test repeat_check RED sabotage arm failed to detect divergence"
	else
		pass "self-test repeat_check RED sabotage arm detected divergent run"
	fi

	# 3. overlap_check GREEN arm (identical text + logprobs within tolerance)
	printf 'hello world' > "${tmp}/solo.txt"
	printf 'hello world' > "${tmp}/conc.txt"
	printf -- '-0.100\n-0.250\n-0.050\n' > "${tmp}/solo.lp"
	printf -- '-0.105\n-0.248\n-0.052\n' > "${tmp}/conc.lp"
	if compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/conc.lp" "0.02"; then
		pass "self-test overlap_check GREEN arm (exact text + logprob delta <= 0.02)"
	else
		fail "self-test overlap_check GREEN arm unexpectedly failed"
	fi

	# 4. overlap_check RED sabotage arm (text corruption)
	printf 'hello CORRUPT' > "${tmp}/conc_bad.txt"
	if compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc_bad.txt" "${tmp}/solo.lp" "${tmp}/conc.lp" "0.02" 2>/dev/null; then
		fail "self-test overlap_check RED text sabotage arm failed to detect corruption"
	else
		pass "self-test overlap_check RED text sabotage arm detected corruption"
	fi

	# 5. overlap_check RED sabotage arm (logprob NLL drift > tolerance)
	printf -- '-0.100\n-0.950\n-0.050\n' > "${tmp}/conc_bad.lp"
	if compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/conc_bad.lp" "0.02" 2>/dev/null; then
		fail "self-test overlap_check RED logprob sabotage arm failed to detect NLL drift"
	else
		pass "self-test overlap_check RED logprob sabotage arm detected NLL drift"
	fi

	# 6. D12-06 mrig ABBA GREEN arm
	printf 'A 100.0 60 64\nB 108.0 61 65\nB 107.5 62 66\nA 100.2 61 65\n' > "${tmp}/mrig_ok.txt"
	if compare_mrig_abba "${tmp}/mrig_ok.txt" 72 8; then
		pass "self-test mrig_abba GREEN arm (counterbalanced ABBA within thermal gate)"
	else
		fail "self-test mrig_abba GREEN arm unexpectedly failed"
	fi

	# 7. D12-06 mrig ABBA RED sabotage arm (thermal breach)
	printf 'A 100.0 80 85\nB 108.0 61 65\nB 107.5 62 66\nA 100.2 61 65\n' > "${tmp}/mrig_hot.txt"
	if compare_mrig_abba "${tmp}/mrig_hot.txt" 72 8; then
		fail "self-test mrig_abba RED thermal sabotage arm failed to reject overheating"
	else
		pass "self-test mrig_abba RED thermal sabotage arm rejected overheating"
	fi

	# 8. D12-07 cross-engine logit oracle GREEN arm
	printf -- '0.50\n2.40\n-1.10\n0.20\n' > "${tmp}/ref_logits.txt"
	printf -- '0.51\n2.39\n-1.08\n0.19\n' > "${tmp}/cand_logits.txt"
	if compare_oracle_logits "${tmp}/ref_logits.txt" "${tmp}/cand_logits.txt" "0.05"; then
		pass "self-test oracle_logits GREEN arm (top-1 match + max_abs_err <= 0.05)"
	else
		fail "self-test oracle_logits GREEN arm unexpectedly failed"
	fi

	# 9. D12-07 cross-engine logit oracle RED sabotage arm (top-1 flip)
	printf -- '2.90\n2.40\n-1.10\n0.20\n' > "${tmp}/cand_bad_logits.txt"
	if compare_oracle_logits "${tmp}/ref_logits.txt" "${tmp}/cand_bad_logits.txt" "0.05"; then
		fail "self-test oracle_logits RED sabotage arm failed to detect top-1 flip"
	else
		pass "self-test oracle_logits RED sabotage arm detected top-1 flip"
	fi

	# 10. --expect-dflash metrics GREEN arm
	printf '# TYPE es_dflash_drafts_total counter\nes_dflash_drafts_total 12\nes_faulted_jobs_total 0\n' > "${tmp}/metrics_ok.txt"
	if check_dflash_metrics_file "${tmp}/metrics_ok.txt" >/dev/null; then
		pass "self-test expect_dflash GREEN arm (drafts > 0, faulted_jobs == 0)"
	else
		fail "self-test expect_dflash GREEN arm unexpectedly failed"
	fi

	# 11. --expect-dflash metrics RED sabotage arm (zero drafts)
	printf 'es_dflash_drafts_total 0\nes_faulted_jobs_total 0\n' > "${tmp}/metrics_zero.txt"
	if check_dflash_metrics_file "${tmp}/metrics_zero.txt" >/dev/null; then
		fail "self-test expect_dflash RED zero-drafts sabotage arm failed to detect zero drafts"
	else
		pass "self-test expect_dflash RED zero-drafts sabotage arm rejected zero drafts"
	fi

	# 12. --expect-dflash metrics RED sabotage arm (faulted jobs > 0)
	printf 'es_dflash_drafts_total 5\nes_faulted_jobs_total 1\n' > "${tmp}/metrics_fault.txt"
	if check_dflash_metrics_file "${tmp}/metrics_fault.txt" >/dev/null; then
		fail "self-test expect_dflash RED faulted-jobs sabotage arm failed to detect faulted jobs"
	else
		pass "self-test expect_dflash RED faulted-jobs sabotage arm rejected faulted jobs"
	fi

	printf '=== e2e_verify.sh self-test summary: PASS=%d FAIL=%d ===\n' "$PASS_CNT" "$FAIL_CNT"
	(( FAIL_CNT == 0 ))
}

if [[ "$MODE" == "dry_run" ]]; then
	echo "[e2e_verify] dry-run plan for ${BASE_URL} (model=${MODEL_NAME}):"
	echo "  Gate 1: /health + /v1/models readiness"
	echo "  Gate 2: temp=0 cold-vs-warm (cached-vs-cold) bit-exactness"
	echo "  Gate 3: repeat_check (${REPEAT_RUNS}x greedy determinism)"
	echo "  Gate 4: overlap_check (${OVERLAP_LANES}-lane concurrent NLL/text corruption oracle)"
	echo "  Gate 5: tool-order canonicalization & prefix-cache invariance"
	echo "  Gate 6: 265K overflow cliff graceful handling + /debug/kernel-coverage zero-fault"
	if (( EXPECT_DFLASH == 1 )); then
		echo "  Gate 7 (--expect-dflash): /metrics asserts es_dflash_drafts_total > 0 and es_faulted_jobs_total == 0"
	fi
	exit 0
fi

if [[ "$MODE" == "self_test" ]]; then
	run_self_test
	exit $?
fi

TMP_DIR="$(mktemp -d /tmp/esv_e2e_verify_XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

post_json() {
	local path="$1"
	local body_file="$2"
	local out_file="$3"
	curl -sS --max-time "$CURL_TIMEOUT" -o "$out_file" -w '%{http_code}' \
		-H 'Content-Type: application/json' "${AUTH_ARGS[@]}" \
		-X POST --data-binary "@${body_file}" "${BASE_URL}${path}" || printf '000'
}

get_json() {
	local path="$1"
	local out_file="$2"
	curl -sS --max-time 30 -o "$out_file" -w '%{http_code}' \
		"${AUTH_ARGS[@]}" "${BASE_URL}${path}" || printf '000'
}

extract_text() {
	jq -r '(.choices[0].message.content // "")' "$1" 2>/dev/null || true
}

extract_logprobs() {
	jq -r '(.choices[0].logprobs.content // [])[] | (.logprob // empty)' "$1" 2>/dev/null || true
}

gate_1_health() {
	local ch cm
	ch="$(get_json "/health" "${TMP_DIR}/health.json")"
	cm="$(get_json "/v1/models" "${TMP_DIR}/models.json")"
	if [[ "$ch" == "200" && "$cm" == "200" ]]; then
		local n_models
		n_models="$(jq -r '(.data // []) | length' "${TMP_DIR}/models.json" 2>/dev/null || echo 0)"
		if (( n_models >= 1 )); then
			pass "Gate 1: /health (200) + /v1/models (200, models=${n_models})"
		else
			fail "Gate 1: /v1/models returned 0 models"
		fi
	else
		fail "Gate 1: /health=${ch} /v1/models=${cm}"
	fi
}

gate_2_cold_vs_warm() {
	local nonce
	nonce="$(date +%s%N)-$$"
	jq -n --arg model "$MODEL_NAME" --arg nonce "$nonce" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:48,stream:false,enable_thinking:false,messages:[{role:"system",content:("Cold-vs-warm nonce " + $nonce + ". Answer deterministically.")},{role:"user",content:"List the first 8 prime numbers separated by commas."}]}' \
		> "${TMP_DIR}/req_g2.json"
	local c1 c2
	c1="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_g2.json" "${TMP_DIR}/res_g2_cold.json")"
	c2="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_g2.json" "${TMP_DIR}/res_g2_warm.json")"
	if [[ "$c1" == "200" && "$c2" == "200" ]]; then
		extract_text "${TMP_DIR}/res_g2_cold.json" > "${TMP_DIR}/g2_cold.txt"
		extract_text "${TMP_DIR}/res_g2_warm.json" > "${TMP_DIR}/g2_warm.txt"
		if compare_repeat_outputs "${TMP_DIR}/g2_cold.txt" "${TMP_DIR}/g2_warm.txt"; then
			pass "Gate 2: temp=0 cold-vs-warm bit-exactness verified"
		else
			fail "Gate 2: temp=0 cold-vs-warm mismatch"
		fi
	else
		fail "Gate 2: HTTP cold=${c1} warm=${c2}"
	fi
}

gate_3_repeat_check() {
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:"Compute 17 * 23 and explain in one short sentence."}]}' \
		> "${TMP_DIR}/req_rep.json"
	local files=()
	local all_ok=1
	for r in $(seq 1 "$REPEAT_RUNS"); do
		local code
		code="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_rep.json" "${TMP_DIR}/res_rep_${r}.json")"
		if [[ "$code" != "200" ]]; then
			all_ok=0
			fail "Gate 3 (repeat_check): run ${r} HTTP ${code}"
		else
			extract_text "${TMP_DIR}/res_rep_${r}.json" > "${TMP_DIR}/rep_${r}.txt"
			files+=("${TMP_DIR}/rep_${r}.txt")
		fi
	done
	if (( all_ok == 1 )) && compare_repeat_outputs "${files[@]}"; then
		pass "Gate 3 (repeat_check): ${REPEAT_RUNS}x greedy runs bit-exact"
	elif (( all_ok == 1 )); then
		fail "Gate 3 (repeat_check): greedy outputs diverged across ${REPEAT_RUNS} runs"
	fi
}

gate_4_overlap_check() {
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:48,logprobs:true,stream:false,enable_thinking:false,messages:[{role:"user",content:"Write the Fibonacci sequence starting 1, 1, 2, 3, 5 up to 10 terms."}]}' \
		> "${TMP_DIR}/req_ov_a.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:48,logprobs:true,stream:false,enable_thinking:false,messages:[{role:"user",content:"List the 7 days of the week in reverse order."}]}' \
		> "${TMP_DIR}/req_ov_b.json"

	local csa csb
	csa="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_ov_a.json" "${TMP_DIR}/res_solo_a.json")"
	csb="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_ov_b.json" "${TMP_DIR}/res_solo_b.json")"
	if [[ "$csa" != "200" || "$csb" != "200" ]]; then
		fail "Gate 4 (overlap_check): solo baseline HTTP a=${csa} b=${csb}"
		return
	fi
	extract_text "${TMP_DIR}/res_solo_a.json" > "${TMP_DIR}/solo_a.txt"
	extract_text "${TMP_DIR}/res_solo_b.json" > "${TMP_DIR}/solo_b.txt"
	extract_logprobs "${TMP_DIR}/res_solo_a.json" > "${TMP_DIR}/solo_a.lp"
	extract_logprobs "${TMP_DIR}/res_solo_b.json" > "${TMP_DIR}/solo_b.lp"

	post_json "/v1/chat/completions" "${TMP_DIR}/req_ov_a.json" "${TMP_DIR}/res_conc_a.json" > "${TMP_DIR}/conc_a.code" &
	local p1=$!
	post_json "/v1/chat/completions" "${TMP_DIR}/req_ov_b.json" "${TMP_DIR}/res_conc_b.json" > "${TMP_DIR}/conc_b.code" &
	local p2=$!
	wait "$p1" "$p2"

	local cca ccb
	cca="$(cat "${TMP_DIR}/conc_a.code")"
	ccb="$(cat "${TMP_DIR}/conc_b.code")"
	if [[ "$cca" != "200" || "$ccb" != "200" ]]; then
		fail "Gate 4 (overlap_check): concurrent HTTP a=${cca} b=${ccb}"
		return
	fi
	extract_text "${TMP_DIR}/res_conc_a.json" > "${TMP_DIR}/conc_a.txt"
	extract_text "${TMP_DIR}/res_conc_b.json" > "${TMP_DIR}/conc_b.txt"
	extract_logprobs "${TMP_DIR}/res_conc_a.json" > "${TMP_DIR}/conc_a.lp"
	extract_logprobs "${TMP_DIR}/res_conc_b.json" > "${TMP_DIR}/conc_b.lp"

	if compare_overlap_pair "${TMP_DIR}/solo_a.txt" "${TMP_DIR}/conc_a.txt" "${TMP_DIR}/solo_a.lp" "${TMP_DIR}/conc_a.lp" "$MAX_LOGPROB_DELTA" \
		&& compare_overlap_pair "${TMP_DIR}/solo_b.txt" "${TMP_DIR}/conc_b.txt" "${TMP_DIR}/solo_b.lp" "${TMP_DIR}/conc_b.lp" "$MAX_LOGPROB_DELTA"; then
		pass "Gate 4 (overlap_check): concurrent 2-lane outputs & logprobs match solo baseline"
	else
		fail "Gate 4 (overlap_check): concurrent overlap corruption detected"
	fi
}

gate_5_tool_order_cache() {
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:128,stream:false,enable_thinking:false,tools:[{type:"function",function:{name:"get_weather",description:"Weather",parameters:{type:"object",properties:{city:{type:"string"}},required:["city"]}}},{type:"function",function:{name:"get_time",description:"Time",parameters:{type:"object",properties:{tz:{type:"string"}},required:["tz"]}}}],messages:[{role:"user",content:"Check the weather in Helsinki using get_weather."}]}' \
		> "${TMP_DIR}/req_t1.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:128,stream:false,enable_thinking:false,tools:[{type:"function",function:{name:"get_time",description:"Time",parameters:{type:"object",properties:{tz:{type:"string"}},required:["tz"]}}},{type:"function",function:{name:"get_weather",description:"Weather",parameters:{type:"object",properties:{city:{type:"string"}},required:["city"]}}}],messages:[{role:"user",content:"Check the weather in Helsinki using get_weather."}]}' \
		> "${TMP_DIR}/req_t2.json"
	local ct1 ct2
	ct1="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_t1.json" "${TMP_DIR}/res_t1.json")"
	ct2="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_t2.json" "${TMP_DIR}/res_t2.json")"
	if [[ "$ct1" == "200" && "$ct2" == "200" ]]; then
		local n1 n2
		n1="$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "${TMP_DIR}/res_t1.json" 2>/dev/null || true)"
		n2="$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "${TMP_DIR}/res_t2.json" 2>/dev/null || true)"
		if [[ "$n1" == "get_weather" && "$n2" == "get_weather" ]]; then
			pass "Gate 5: tool-order canonicalization invariance verified (${n1})"
		else
			fail "Gate 5: tool-order mismatch n1='${n1}' n2='${n2}'"
		fi
	else
		fail "Gate 5: HTTP t1=${ct1} t2=${ct2}"
	fi
}

gate_6_overflow_and_coverage() {
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:270000,stream:false,enable_thinking:false,messages:[{role:"user",content:"Reply OK."}]}' \
		> "${TMP_DIR}/req_ovf.json"
	local covf
	covf="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_ovf.json" "${TMP_DIR}/res_ovf.json")"
	if [[ "$covf" == "200" || "$covf" == "400" ]]; then
		pass "Gate 6a: 265K overflow cliff handled cleanly (HTTP ${covf}, no 500/crash)"
	else
		fail "Gate 6a: 265K overflow cliff returned unexpected HTTP ${covf}"
	fi

	local ccov
	ccov="$(get_json "/debug/kernel-coverage" "${TMP_DIR}/cov.json")"
	if [[ "$ccov" == "200" ]]; then
		local faults gmisses
		faults="$(jq -r '.faulted_jobs // 0' "${TMP_DIR}/cov.json" 2>/dev/null || echo -1)"
		gmisses="$(jq -r '.graph_misses // 0' "${TMP_DIR}/cov.json" 2>/dev/null || echo -1)"
		if [[ "$faults" == "0" && "$gmisses" == "0" ]]; then
			pass "Gate 6b: /debug/kernel-coverage clean (faulted_jobs=0, graph_misses=0)"
		else
			fail "Gate 6b: /debug/kernel-coverage unhealthy (faulted_jobs=${faults}, graph_misses=${gmisses})"
		fi
	else
		skip "Gate 6b: /debug/kernel-coverage returned HTTP ${ccov}"
	fi
}

gate_dflash_metrics() {
	local cm
	cm="$(get_json "/metrics" "${TMP_DIR}/metrics.prom")"
	if [[ "$cm" != "200" ]]; then
		fail "Gate --expect-dflash: /metrics returned HTTP ${cm}"
		return
	fi
	local res=""
	if res="$(check_dflash_metrics_file "${TMP_DIR}/metrics.prom")"; then
		pass "Gate --expect-dflash: /metrics clean (${res})"
	else
		fail "Gate --expect-dflash: /metrics contract failed (${res})"
	fi
}

case "$MODE" in
	overlap)
		gate_4_overlap_check
		;;
	repeat)
		gate_3_repeat_check
		;;
	all)
		gate_1_health
		gate_2_cold_vs_warm
		gate_3_repeat_check
		gate_4_overlap_check
		gate_5_tool_order_cache
		gate_6_overflow_and_coverage
		;;
esac

if (( EXPECT_DFLASH == 1 )); then
	gate_dflash_metrics
fi

printf '=== e2e_verify.sh Summary: PASS=%d SKIP=%d FAIL=%d ===\n' "$PASS_CNT" "$SKIP_CNT" "$FAIL_CNT"
if (( FAIL_CNT > 0 )); then
	exit 1
fi
