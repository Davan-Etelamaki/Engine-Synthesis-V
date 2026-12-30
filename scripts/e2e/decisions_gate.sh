# Pure bash/jq/awk oracle, Gate 16 live verifier, and offline self-test suite for /v1/decisions.
# Sourced by scripts/e2e_verify.sh (do not execute directly).

# Pure bash/jq/awk oracle for Gate 16 (/v1/decisions):
# Args: json_file expected_type [require_cached_gt_0]
# Emits allowlisted structured codes only (zero raw response payload logged).
check_decision_response() {
	local json_file="$1"
	local expected_type="$2"
	local require_cached="${3:-0}"
	local jq_rc=0
	jq -e 'type == "object"' "$json_file" >/dev/null 2>&1 || jq_rc=$?
	if (( jq_rc != 0 )); then
		printf 'INVALID_JSON\n'
		return 1
	fi
	local extracted=""
	extracted="$(jq -r --arg exp "$expected_type" --argjson req_c "$require_cached" '
		if (.answers | type) != "array" or (.answers | length) < 1 then
			"MISSING_ANSWERS"
		else
			.answers[0] as $a
			| if ($a | type) != "object" or ($a.type // "") != $exp then
				"BAD_ANSWER_TYPE"
			  elif $req_c == 1 and (
				((.usage | type) != "object")
				or ((.usage.input_tokens_details | type) != "object")
				or ((.usage.input_tokens_details.cached_tokens | type) != "number")
				or ((.usage.input_tokens_details.cached_tokens | isfinite) | not)
				or (.usage.input_tokens_details.cached_tokens <= 0)
			  ) then
				"NO_CACHE_HIT"
			  elif $exp == "predicate" then
				if ($a.probability | type) != "number" then
					"NON_NUMERIC_PROB"
				elif ($a.probability | isfinite) | not then
					"NON_FINITE_PROB"
				else
					"PRED\t\($a.probability | tostring)"
				end
			  elif $exp == "choice" or $exp == "score" then
				if ($a.probabilities | type) != "array" or ($a.probabilities | length) < 2 then
					"MISSING_PROBABILITIES"
				elif $exp == "score" and (($a.score | type) != "number") then
					"NON_NUMERIC_SCORE"
				elif $exp == "score" and (($a.score | isfinite) | not) then
					"NON_FINITE_SCORE"
				else
					[
						(if $exp == "score" then "SCORE\t\($a.score | tostring)\t\($a.probabilities | length)" else "CHOICE\t\($a.probabilities | length)" end),
						($a.probabilities[] |
							if (type != "object") or ((.probability | type) != "number") then
								"NON_NUMERIC_PROB"
							elif (.probability | isfinite) | not then
								"NON_FINITE_PROB"
							else
								"PROB\t\(.probability | tostring)"
							end)
					] | .[]
				end
			  else
				"BAD_ANSWER_TYPE"
			  end
		end
	' "$json_file" 2>/dev/null)" || jq_rc=$?
	if (( jq_rc != 0 )); then
		printf 'JQ_ERROR:%d\n' "$jq_rc"
		return 1
	fi
	if [[ -z "$extracted" ]]; then
		printf 'INVALID_JSON\n'
		return 1
	fi
	local awk_rc=0 awk_res=""
	awk_res="$(printf '%s\n' "$extracted" | awk -F'\t' -v exp_t="$expected_type" '
		function bad_num(s, v) {
			if (s == "" || s ~ /[^0-9.eE+-]/) return 1
			if (v != v || (v - v) != 0) return 1
			return 0
		}
		$1 == "MISSING_ANSWERS" || $1 == "BAD_ANSWER_TYPE" || $1 == "NO_CACHE_HIT" ||
		$1 == "NON_NUMERIC_PROB" || $1 == "NON_FINITE_PROB" || $1 == "MISSING_PROBABILITIES" ||
		$1 == "NON_NUMERIC_SCORE" || $1 == "NON_FINITE_SCORE" {
			print $1
			err = 1
			exit
		}
		$1 == "PRED" {
			raw = $2; v = raw + 0.0
			if (bad_num(raw, v)) { print "NON_FINITE_PROB"; err = 1; exit }
			if (v < 0.0) { print "NEGATIVE_PROB"; err = 1; exit }
			if (v > 1.0) { print "OUT_OF_RANGE_PROB"; err = 1; exit }
			ok_pred = 1
			next
		}
		$1 == "CHOICE" {
			n_exp = $2 + 0
			mode = "choice"
			next
		}
		$1 == "SCORE" {
			raw_s = $2; score_v = raw_s + 0.0; n_exp = $3 + 0
			if (bad_num(raw_s, score_v)) { print "NON_FINITE_SCORE"; err = 1; exit }
			if (score_v < 0.0 || score_v > (n_exp - 1)) { print "OUT_OF_RANGE_SCORE"; err = 1; exit }
			mode = "score"
			next
		}
		$1 == "PROB" {
			raw = $2; v = raw + 0.0
			if (bad_num(raw, v)) { print "NON_FINITE_PROB"; err = 1; exit }
			if (v < 0.0) { print "NEGATIVE_PROB"; err = 1; exit }
			if (v > 1.0) { print "OUT_OF_RANGE_PROB"; err = 1; exit }
			p_cnt++
			p_sum += v
			next
		}
		{
			print "INVALID_JSON"
			err = 1
			exit
		}
		END {
			if (err) exit
			if (exp_t == "predicate") {
				if (!ok_pred) { print "INVALID_JSON"; exit }
				print "OK:predicate"
				exit
			}
			if (mode != exp_t || n_exp < 2 || p_cnt != n_exp) {
				print "MISSING_PROBABILITIES"
				exit
			}
			if (p_sum < 0.99 || p_sum > 1.01) {
				print "BAD_PROB_SUM"
				exit
			}
			printf "OK:%s:n=%d\n", exp_t, p_cnt
		}
	')" || awk_rc=$?
	if (( awk_rc != 0 )); then
		printf 'AWK_ERROR:%d\n' "$awk_rc"
		return 1
	fi
	printf '%s\n' "$awk_res"
	[[ "$awk_res" == OK:* ]]
}

gate_decisions_repeat() {
	mkdir -p "${TMP_DIR}/g16"
	local awk_rc=0 jq_rc=0
	awk 'BEGIN {
		block = "Telemetry audit note: deterministic ledger replay verified shard consistency, bounded page ownership, explicit epoch guards across cache handoffs, and strict slot isolation across concurrent requests. "
		for (i = 0; i < 20; i++) printf "%s", block
		printf "Final marker: distributed-quorum-check."
	}' > "${TMP_DIR}/g16/shared_in.txt" || awk_rc=$?
	if (( awk_rc != 0 )); then
		fail "Gate 16 (decisions_repeat): shared_in generation failed (awk_rc=${awk_rc})"
		return
	fi

	jq -n --arg model "$MODEL_NAME" --rawfile shared_in "${TMP_DIR}/g16/shared_in.txt" \
		'{model:$model,input:$shared_in,questions:[{type:"predicate",name:"is_distributed",instructions:"Does the text discuss distributed systems or shard consistency?"}]}' \
		> "${TMP_DIR}/g16/req_pred.json" || jq_rc=$?
	if (( jq_rc != 0 )); then
		fail "Gate 16 (decisions_repeat): predicate payload encode failed (jq_rc=${jq_rc})"
		return
	fi

	local r code vres="" p1="" pr="" cmp_ok=""
	for r in 1 2 3; do
		code="$(post_json "/v1/decisions" "${TMP_DIR}/g16/req_pred.json" "${TMP_DIR}/g16/res_pred_${r}.json")"
		if [[ "$code" != "200" ]]; then
			fail "Gate 16 (decisions_repeat): predicate run ${r} HTTP ${code}"
			return
		fi
		if ! vres="$(check_decision_response "${TMP_DIR}/g16/res_pred_${r}.json" "predicate" 0)"; then
			fail "Gate 16 (decisions_repeat): predicate run ${r} rejected (${vres})"
			return
		fi
		jq_rc=0
		pr="$(jq -r '.answers[0].probability | tostring' "${TMP_DIR}/g16/res_pred_${r}.json" 2>/dev/null)" || jq_rc=$?
		if (( jq_rc != 0 )); then
			fail "Gate 16 (decisions_repeat): predicate run ${r} probability extract failed (jq_rc=${jq_rc})"
			return
		fi
		if [[ "$r" == "1" ]]; then
			p1="$pr"
		else
			awk_rc=0
			cmp_ok="$(awk -v a="$p1" -v b="$pr" 'BEGIN { d = a - b; if (d < 0) d = -d; print (d <= 0.0001) ? "1" : "0" }')" || awk_rc=$?
			if (( awk_rc != 0 )) || [[ "$cmp_ok" != "1" ]]; then
				fail "Gate 16 (decisions_repeat): predicate run ${r} drifted beyond 1e-4 (awk_rc=${awk_rc})"
				return
			fi
		fi
	done

	jq_rc=0
	jq -n --arg model "$MODEL_NAME" --rawfile shared_in "${TMP_DIR}/g16/shared_in.txt" \
		'{model:$model,input:$shared_in,questions:[{type:"choice",name:"domain",instructions:"Select the primary topic.",choices:["distributed_systems","cooking","botany"]}]}' \
		> "${TMP_DIR}/g16/req_choice.json" || jq_rc=$?
	if (( jq_rc != 0 )); then
		fail "Gate 16 (decisions_repeat): choice payload encode failed (jq_rc=${jq_rc})"
		return
	fi
	code="$(post_json "/v1/decisions" "${TMP_DIR}/g16/req_choice.json" "${TMP_DIR}/g16/res_choice.json")"
	if [[ "$code" != "200" ]]; then
		fail "Gate 16 (decisions_repeat): choice HTTP ${code}"
		return
	fi
	if ! vres="$(check_decision_response "${TMP_DIR}/g16/res_choice.json" "choice" 1)"; then
		fail "Gate 16 (decisions_repeat): choice shared-prefix check failed (${vres})"
		return
	fi

	jq_rc=0
	jq -n --arg model "$MODEL_NAME" --rawfile shared_in "${TMP_DIR}/g16/shared_in.txt" \
		'{model:$model,input:$shared_in,questions:[{type:"score",name:"rigor",instructions:"Rate the operational rigor described.",levels:["none","low","moderate","high"]}]}' \
		> "${TMP_DIR}/g16/req_score.json" || jq_rc=$?
	if (( jq_rc != 0 )); then
		fail "Gate 16 (decisions_repeat): score payload encode failed (jq_rc=${jq_rc})"
		return
	fi
	code="$(post_json "/v1/decisions" "${TMP_DIR}/g16/req_score.json" "${TMP_DIR}/g16/res_score.json")"
	if [[ "$code" != "200" ]]; then
		fail "Gate 16 (decisions_repeat): score HTTP ${code}"
		return
	fi
	if ! vres="$(check_decision_response "${TMP_DIR}/g16/res_score.json" "score" 1)"; then
		fail "Gate 16 (decisions_repeat): score shared-prefix check failed (${vres})"
		return
	fi
	pass "Gate 16 (decisions_repeat): 1 cold + 2 warm predicate repeats <= 1e-4 + shared-prefix choice/score cached_tokens > 0"
}

dec_expect_ok() {
	local dtmp="$1" label="$2" fname="$3" t="$4" rc_req="$5" out=""
	if out="$(check_decision_response "${dtmp}/${fname}" "$t" "$rc_req")" && [[ "$out" == OK:* ]]; then
		dpass=$((dpass + 1))
		pass "decisions self-test ${label}"
	else
		dfail=$((dfail + 1))
		fail "decisions self-test ${label} got=${out}"
	fi
}

dec_expect_code() {
	local dtmp="$1" label="$2" fname="$3" t="$4" rc_req="$5" want="$6" out=""
	if out="$(check_decision_response "${dtmp}/${fname}" "$t" "$rc_req")"; then
		dfail=$((dfail + 1))
		fail "decisions self-test ${label} unexpectedly passed (${out})"
	elif [[ "$out" == "$want" ]]; then
		dpass=$((dpass + 1))
		pass "decisions self-test ${label} (${want})"
	else
		dfail=$((dfail + 1))
		fail "decisions self-test ${label} want=${want} got=${out}"
	fi
}

run_decisions_self_test() {
	local dtmp dpass=0 dfail=0
	dtmp="$(mktemp -d /tmp/esv_e2e_dec_selftest_XXXXXX)"
	trap '[[ "${FUNCNAME[0]:-}" == "run_decisions_self_test" ]] && rm -rf "$dtmp"' RETURN

	printf '{"answers":[{"type":"predicate","probability":0.73}],"usage":{"input_tokens_details":{"cached_tokens":0}}}\n' > "${dtmp}/01_pred_ok.json"
	printf '{"answers":[{"type":"choice","probabilities":[{"probability":0.25},{"probability":0.75}]}],"usage":{"input_tokens_details":{"cached_tokens":312}}}\n' > "${dtmp}/02_choice_ok.json"
	printf '{"answers":[{"type":"score","score":1.2,"probabilities":[{"probability":0.2},{"probability":0.4},{"probability":0.4}]}],"usage":{"input_tokens_details":{"cached_tokens":312}}}\n' > "${dtmp}/03_score_ok.json"
	printf '{bad json\n' > "${dtmp}/04_invalid.json"
	printf '{"answers":[{"type":"choice","probabilities":[{"probability":0.5},{"probability":0.5}]}]}\n' > "${dtmp}/05_bad_type.json"
	printf '{"answers":[{"type":"choice"}]}\n' > "${dtmp}/06_missing_probs.json"
	printf '{"answers":[{"type":"score","score":0.0,"probabilities":[{"probability":1.0}]}]}\n' > "${dtmp}/07_lt2_probs.json"
	printf '{"answers":[{"type":"choice","probabilities":[{"probability":-0.1},{"probability":1.1}]}]}\n' > "${dtmp}/08_neg_prob.json"
	printf '{"answers":[{"type":"choice","probabilities":[{"probability":0.3},{"probability":0.3}]}]}\n' > "${dtmp}/09_bad_sum.json"
	printf '{"answers":[{"type":"choice","probabilities":[{"probability":"0.5"},{"probability":0.5}]}]}\n' > "${dtmp}/10_choice_str.json"
	printf '{"answers":[{"type":"score","score":0.5,"probabilities":[{"probability":"0.5"},{"probability":0.5}]}]}\n' > "${dtmp}/11_score_str.json"
	printf '{"answers":[{"type":"predicate","probability":1.5}]}\n' > "${dtmp}/12_oor_prob.json"
	printf '{"answers":[{"type":"predicate","probability":1e400}]}\n' > "${dtmp}/13_nonfinite.json"
	printf '{"answers":[{"type":"score","score":9.0,"probabilities":[{"probability":0.2},{"probability":0.3},{"probability":0.5}]}]}\n' > "${dtmp}/14_oor_score.json"
	printf '{"answers":[{"type":"choice","probabilities":[{"probability":0.5},{"probability":0.5}]}],"usage":{"input_tokens_details":{"cached_tokens":0}}}\n' > "${dtmp}/15_no_cache.json"

	dec_expect_ok   "$dtmp" "1/15 GREEN predicate valid"              "01_pred_ok.json"       predicate 0
	dec_expect_ok   "$dtmp" "2/15 GREEN choice valid cached>0"        "02_choice_ok.json"     choice    1
	dec_expect_ok   "$dtmp" "3/15 GREEN score valid cached>0"         "03_score_ok.json"      score     1
	dec_expect_code "$dtmp" "4/15 RED INVALID_JSON"                   "04_invalid.json"       predicate 0 INVALID_JSON
	dec_expect_code "$dtmp" "5/15 RED BAD_ANSWER_TYPE"                "05_bad_type.json"      predicate 0 BAD_ANSWER_TYPE
	dec_expect_code "$dtmp" "6/15 RED MISSING_PROBABILITIES absent"   "06_missing_probs.json" choice    0 MISSING_PROBABILITIES
	dec_expect_code "$dtmp" "7/15 RED MISSING_PROBABILITIES <2"       "07_lt2_probs.json"     score     0 MISSING_PROBABILITIES
	dec_expect_code "$dtmp" "8/15 RED NEGATIVE_PROB -0.1"             "08_neg_prob.json"      choice    0 NEGATIVE_PROB
	dec_expect_code "$dtmp" "9/15 RED BAD_PROB_SUM"                   "09_bad_sum.json"       choice    0 BAD_PROB_SUM
	dec_expect_code "$dtmp" "10/15 RED NON_NUMERIC_PROB choice"       "10_choice_str.json"    choice    0 NON_NUMERIC_PROB
	dec_expect_code "$dtmp" "11/15 RED NON_NUMERIC_PROB score"        "11_score_str.json"     score     0 NON_NUMERIC_PROB
	dec_expect_code "$dtmp" "12/15 RED OUT_OF_RANGE_PROB"             "12_oor_prob.json"      predicate 0 OUT_OF_RANGE_PROB
	dec_expect_code "$dtmp" "13/15 RED NON_FINITE_PROB"               "13_nonfinite.json"     predicate 0 NON_FINITE_PROB
	dec_expect_code "$dtmp" "14/15 RED OUT_OF_RANGE_SCORE"            "14_oor_score.json"     score     0 OUT_OF_RANGE_SCORE
	dec_expect_code "$dtmp" "15/15 RED NO_CACHE_HIT"                  "15_no_cache.json"      choice    1 NO_CACHE_HIT

	rm -rf "$dtmp"
	trap - RETURN
	printf '=== decisions self-test summary: PASS=%d FAIL=%d ===\n' "$dpass" "$dfail"
	(( dfail == 0 ))
}
