# Pure bash/awk comparison oracles and metric validators for e2e_verify.sh.
# Sourced by scripts/e2e_verify.sh (do not execute directly).
set -o pipefail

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

	if [[ ! -r "$solo_lp_f" || ! -r "$conc_lp_f" ]]; then
		echo "overlap_check: empty or missing logprobs (solo=$([[ -r "$solo_lp_f" ]] && echo ok || echo missing), conc=$([[ -r "$conc_lp_f" ]] && echo ok || echo missing))" >&2
		return 1
	fi

	local lp_res lp_rc=0
	lp_res="$(ES_LP_F1="$solo_lp_f" ES_LP_F2="$conc_lp_f" ES_LP_TOL="$max_delta" awk '
		function is_finite_num(s, re,    x) {
			if (s !~ re) return 0
			x = s + 0.0
			return (x == x && x >= -1e308 && x <= 1e308 && (x - x) == 0.0)
		}
		BEGIN {
			f1 = ENVIRON["ES_LP_F1"]
			f2 = ENVIRON["ES_LP_F2"]
			tol_s = ENVIRON["ES_LP_TOL"]
			re = "^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$"
			sub(/^[[:space:]]+/, "", tol_s)
			sub(/[[:space:]]+$/, "", tol_s)
			if (!is_finite_num(tol_s, re) || (tol_s + 0.0) < 0.0) {
				print "INVALID:tol"
				exit 1
			}
			t = tol_s + 0.0
			na = 0
			nb = 0
			invalid = 0
			inv_file = 0
			inv_line = 0
			while ((rc_a = (getline line < f1)) > 0) {
				na++
				v = line
				sub(/^[[:space:]]+/, "", v)
				sub(/[[:space:]]+$/, "", v)
				if (!is_finite_num(v, re)) {
					if (!invalid) { inv_file = 1; inv_line = na }
					invalid++
				} else {
					a[na] = v + 0.0
				}
			}
			close(f1)
			while ((rc_b = (getline line < f2)) > 0) {
				nb++
				v = line
				sub(/^[[:space:]]+/, "", v)
				sub(/[[:space:]]+$/, "", v)
				if (!is_finite_num(v, re)) {
					if (!invalid) { inv_file = 2; inv_line = nb }
					invalid++
				} else {
					b[nb] = v + 0.0
				}
			}
			close(f2)
			if (rc_a < 0 || rc_b < 0) {
				printf "IOERR:rc_a=%d rc_b=%d\n", rc_a, rc_b
				exit 1
			}
			if (invalid > 0) {
				printf "INVALID:file=%d line=%d count=%d na=%d nb=%d\n", inv_file, inv_line, invalid, na, nb
				exit 1
			}
			n_cmp = (na < nb) ? na : nb
			max_d = 0.0
			at_tok = 0
			max_a = 0.0
			max_b = 0.0
			gt_tol = 0
			for (i = 1; i <= n_cmp; i++) {
				d = a[i] - b[i]
				if (d < 0.0) d = -d
				if (d > t) gt_tol++
				if (i == 1 || d > max_d) {
					max_d = d
					at_tok = i
					max_a = a[i]
					max_b = b[i]
				}
			}
			if (na != nb || na == 0) {
				printf "LEN:na=%d nb=%d max_delta=%.6f at_tok=%d a=%.6f b=%.6f gt_tol=%d\n", na, nb, max_d, at_tok, max_a, max_b, gt_tol
				exit 0
			}
			if (gt_tol > 0) {
				printf "DRIFT:na=%d nb=%d max_delta=%.6f at_tok=%d a=%.6f b=%.6f gt_tol=%d\n", na, nb, max_d, at_tok, max_a, max_b, gt_tol
				exit 0
			}
			print "OK"
		}
	')" || lp_rc=$?
	if [[ "$lp_res" == "INVALID:tol" ]]; then
		echo "overlap_check: invalid tolerance (INVALID:tol)" >&2
		return 1
	fi
	if [[ "$lp_res" == INVALID:* ]]; then
		echo "overlap_check: invalid logprob value (tol=${max_delta} ${lp_res#INVALID:})" >&2
		return 1
	fi
	if [[ "$lp_res" == IOERR:* ]]; then
		echo "overlap_check: logprob read error (tol=${max_delta} ${lp_res#IOERR:})" >&2
		return 1
	fi
	if (( lp_rc != 0 )); then
		echo "overlap_check: awk failed (rc=${lp_rc} tol=${max_delta})" >&2
		return 1
	fi
	if [[ "$lp_res" == "OK" ]]; then
		return 0
	fi
	if [[ "$lp_res" == LEN:* ]]; then
		echo "overlap_check: logprob length mismatch (tol=${max_delta} ${lp_res#LEN:})" >&2
		return 1
	fi
	if [[ "$lp_res" == DRIFT:* ]]; then
		echo "overlap_check: logprob delta exceeded ${max_delta} under concurrent overlap (${lp_res#DRIFT:})" >&2
		return 1
	fi
	echo "overlap_check: unexpected logprob comparison result (tol=${max_delta} res=${lp_res})" >&2
	return 1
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

# Returns 0 iff finish_reason is a rejected error/fault/cancellation terminal reason.
is_bad_finish_reason() {
	case "${1:-}" in
		fault|error|cancelled) return 0 ;;
		*) return 1 ;;
	esac
}

# Pure bash/awk Prometheus /metrics oracle for --expect-dflash:
# Asserts es_dflash_drafts_total > 0, es_faulted_jobs_total == 0, and es_wiring_alarms_total == 0.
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
			if (!alarms_seen) { print "MISSING_ALARMS"; exit }
			if (drafts_val <= 0) { printf "ZERO_DRAFTS:%g\n", drafts_val; exit }
			if (faults_val != 0) { printf "NONZERO_FAULTS:%g\n", faults_val; exit }
			if (alarms_val != 0) { printf "NONZERO_ALARMS:%g\n", alarms_val; exit }
			printf "OK:%g:%g\n", drafts_val, faults_val
		}
	' "$metrics_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/jq/awk oracle for Gate 7 (full max_batch concurrency saturation):
# Checks all N response codes == 200, non-empty content/reasoning, no bad finish_reason,
# /health wiring_alarms_total == 0, and /metrics es_faulted_jobs_total == 0.
check_batch_saturation_results() {
	local dir="$1"
	local count="$2"
	local health_file="$3"
	local metrics_file="$4"
	local i code txt fr
	for i in $(seq 1 "$count"); do
		code="$(cat "${dir}/sat_${i}.code" 2>/dev/null || printf '000')"
		if [[ "$code" != "200" ]]; then
			echo "batch_sat: lane ${i} HTTP ${code}" >&2
			return 1
		fi
		fr="$(jq -r '.choices[0].finish_reason // ""' "${dir}/sat_${i}.json" 2>/dev/null || true)"
		if is_bad_finish_reason "$fr"; then
			echo "batch_sat: lane ${i} finish_reason=${fr}" >&2
			return 1
		fi
		txt="$(jq -r '(.choices[0].message.content // "") + (.choices[0].message.reasoning_content // "")' "${dir}/sat_${i}.json" 2>/dev/null || true)"
		if [[ -z "$txt" ]]; then
			echo "batch_sat: lane ${i} empty output" >&2
			return 1
		fi
	done
	local alarms
	alarms="$(jq -r 'if (type == "object") and has("wiring_alarms_total") and ((.wiring_alarms_total | type) == "number") then (.wiring_alarms_total | tostring) else "missing_or_invalid" end' "$health_file" 2>/dev/null || echo "invalid")"
	if [[ "$alarms" != "0" ]]; then
		echo "batch_sat: /health wiring_alarms_total=${alarms}" >&2
		return 1
	fi
	local fault_res
	fault_res="$(awk '
		/^[[:space:]]*#/ { next }
		/^es_faulted_jobs_total(\{[^}]*\})?[[:space:]]+/ {
			seen = 1
			val += $NF + 0.0
		}
		END {
			if (!seen) { print "MISSING_FAULTS"; exit }
			if (val != 0) { printf "NONZERO_FAULTS:%g\n", val; exit }
			print "OK"
		}
	' "$metrics_file")"
	if [[ "$fault_res" != "OK" ]]; then
		echo "batch_sat: /metrics ${fault_res}" >&2
		return 1
	fi
	return 0
}

# Pure bash/jq oracle for Gate 8 (Plain vs DFlash greedy output parity):
# Asserts exact match on both content and reasoning_content, and non-empty combined output.
check_parity_responses() {
	local plain_json="$1"
	local dflash_json="$2"
	local pc pr dc dr
	pc="$(jq -r '.choices[0].message.content // ""' "$plain_json" 2>/dev/null || true)"
	pr="$(jq -r '.choices[0].message.reasoning_content // ""' "$plain_json" 2>/dev/null || true)"
	dc="$(jq -r '.choices[0].message.content // ""' "$dflash_json" 2>/dev/null || true)"
	dr="$(jq -r '.choices[0].message.reasoning_content // ""' "$dflash_json" 2>/dev/null || true)"
	if [[ -z "${pc}${pr}" ]]; then
		echo "parity: plain output is empty" >&2
		return 1
	fi
	if [[ "$pc" != "$dc" || "$pr" != "$dr" ]]; then
		echo "parity: plain vs dflash output diverged" >&2
		return 1
	fi
	return 0
}

# Pure bash/awk oracle for Gate 9 (homogeneous batch scaling):
# Asserts batch_tps / single_tps >= min_ratio (default 1.5).
check_scaling_ratio() {
	local single_tps="$1"
	local batch_tps="$2"
	local min_ratio="${3:-1.5}"
	local ok
	ok="$(awk -v s="$single_tps" -v b="$batch_tps" -v r="$min_ratio" '
		BEGIN {
			if (s <= 0 || b <= 0) { print "0"; exit }
			if ((b / s) >= r) print "1"
			else print "0"
		}
	')"
	[[ "$ok" == "1" ]]
}

# Pure bash/jq oracle for Gate 10a (real OpenAI tool call):
# Asserts tool_calls[0].function.name == expected_name and arguments is valid JSON containing substr.
check_tool_call_response() {
	local json_file="$1"
	local expected_name="$2"
	local expected_substr="$3"
	local name args
	name="$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "$json_file" 2>/dev/null || true)"
	if [[ "$name" != "$expected_name" ]]; then
		echo "tool_call: expected name=${expected_name}, got '${name}'" >&2
		return 1
	fi
	args="$(jq -r '.choices[0].message.tool_calls[0].function.arguments // ""' "$json_file" 2>/dev/null || true)"
	if ! ( set -o pipefail; printf '%s' "$args" | jq -e . >/dev/null 2>&1 ); then
		echo "tool_call: arguments is not valid JSON" >&2
		return 1
	fi
	if ! ( set -o pipefail; printf '%s' "$args" | grep -qi -- "$expected_substr" ); then
		echo "tool_call: arguments missing '${expected_substr}'" >&2
		return 1
	fi
	return 0
}

# Pure bash/jq oracle for Gate 10b (response_format JSON schema / json_object):
# Asserts assistant content is non-empty valid JSON.
check_json_schema_response() {
	local json_file="$1"
	local content
	content="$(jq -r '.choices[0].message.content // ""' "$json_file" 2>/dev/null || true)"
	if [[ -z "$content" ]]; then
		echo "json_schema: empty assistant content" >&2
		return 1
	fi
	if ! ( set -o pipefail; printf '%s' "$content" | jq -e . >/dev/null 2>&1 ); then
		echo "json_schema: assistant content is not valid JSON" >&2
		return 1
	fi
	return 0
}

# Pure bash/jq oracle for Gate 10c (multi-turn KV/GDN nonce recall):
# Asserts assistant content contains the exact nonce.
check_nonce_recall_response() {
	local json_file="$1"
	local nonce="$2"
	local content
	content="$(jq -r '(.choices[0].message.content // "") + (.choices[0].message.reasoning_content // "")' "$json_file" 2>/dev/null || true)"
	if [[ "$content" != *"$nonce"* ]]; then
		echo "nonce_recall: response missing nonce '${nonce}'" >&2
		return 1
	fi
	return 0
}

# Pure bash/jq oracle for Gate 10d (real SSE stream):
# Asserts every data: chunk (except [DONE]) is valid JSON, [DONE] is present,
# non-empty content/reasoning delta was streamed, and finish_reason is non-null.
check_sse_stream_file() {
	local sse_file="$1"
	local done_seen=0
	local has_text=0
	local has_finish=0
	local chunks=0
	local line payload delta fr
	while IFS= read -r line || [[ -n "$line" ]]; do
		line="${line%$'\r'}"
		[[ "$line" == data:* ]] || continue
		payload="${line#data:}"
		payload="${payload# }"
		if [[ "$payload" == "[DONE]" ]]; then
			done_seen=1
			continue
		fi
		if ! ( set -o pipefail; printf '%s' "$payload" | jq -e . >/dev/null 2>&1 ); then
			echo "sse_stream: invalid JSON chunk" >&2
			return 1
		fi
		chunks=$((chunks + 1))
		delta="$(printf '%s' "$payload" | jq -r '(.choices[0].delta.content // "") + (.choices[0].delta.reasoning_content // "")' 2>/dev/null || true)"
		if [[ -n "$delta" ]]; then
			has_text=1
		fi
		fr="$(printf '%s' "$payload" | jq -r '.choices[0].finish_reason // empty' 2>/dev/null || true)"
		if [[ -n "$fr" ]]; then
			if is_bad_finish_reason "$fr"; then
				echo "sse_stream: rejected finish_reason=${fr}" >&2
				return 1
			fi
			has_finish=1
		fi
	done < "$sse_file"
	if (( chunks == 0 || done_seen == 0 || has_text == 0 || has_finish == 0 )); then
		echo "sse_stream: incomplete stream (chunks=${chunks} done=${done_seen} text=${has_text} finish=${has_finish})" >&2
		return 1
	fi
	return 0
}

# Pure bash/awk Prometheus /metrics delta oracle for Gate 11 (DFlash health & acceptance):
# Computes accept_rate strictly from before/after counter deltas (es_draft_accepted_total,
# es_draft_proposed_total) rather than the lifetime cumulative es_draft_accept_rate gauge.
# Asserts:
#   - es_draft_proposed_total and es_draft_accepted_total exist in both snapshots
#   - delta(proposed) > 0, 0 <= delta(accepted) <= delta(proposed)
#   - delta(accepted) / delta(proposed) >= min_accept (default 0.40)
#   - es_dflash_lm32k_active == 0
#   - es_draft_proposed_by_source_total{source="ngram"} == 0
#   - es_faulted_jobs_total == 0
check_dflash_health_delta_metrics() {
	local before_file="$1"
	local after_file="$2"
	local min_accept="${3:-0.40}"
	local res
	res="$(awk -v min_acc="$min_accept" '
		/^[[:space:]]*#/ { next }
		NR == FNR {
			if ($0 ~ /^es_draft_proposed_total(\{[^}]*\})?[[:space:]]+/) { b_pt_seen = 1; b_pt += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_total(\{[^}]*\})?[[:space:]]+/) { b_at_seen = 1; b_at += $NF + 0.0 }
			next
		}
		{
			if ($0 ~ /^es_draft_proposed_total(\{[^}]*\})?[[:space:]]+/) { a_pt_seen = 1; a_pt += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_total(\{[^}]*\})?[[:space:]]+/) { a_at_seen = 1; a_at += $NF + 0.0 }
			if ($0 ~ /^es_dflash_lm32k_active(\{[^}]*\})?[[:space:]]+/) { lm32k_seen = 1; lm32k_val = $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="ngram"[^}]*\}[[:space:]]+/) { ngram_seen = 1; ngram_val += $NF + 0.0 }
			if ($0 ~ /^es_faulted_jobs_total(\{[^}]*\})?[[:space:]]+/) { faults_seen = 1; faults_val += $NF + 0.0 }
		}
		END {
			if (!b_pt_seen || !a_pt_seen || !b_at_seen || !a_at_seen) { print "MISSING_DRAFT_COUNTERS"; exit }
			if (!lm32k_seen) { print "MISSING_LM32K"; exit }
			if (!faults_seen) { print "MISSING_FAULTS"; exit }
			d_prop = a_pt - b_pt
			d_acc = a_at - b_at
			if (d_prop <= 0) { printf "ZERO_DRAFT_DELTA:%g/%g\n", d_acc, d_prop; exit }
			if (d_acc < 0 || d_acc > d_prop) { printf "INVALID_DRAFT_DELTA:%g/%g\n", d_acc, d_prop; exit }
			acc_rate = d_acc / d_prop
			if (acc_rate < min_acc + 0.0) { printf "LOW_ACCEPT_RATE:%.4f:%g/%g\n", acc_rate, d_acc, d_prop; exit }
			if (lm32k_val != 0) { printf "NONZERO_LM32K:%g\n", lm32k_val; exit }
			if (ngram_seen && ngram_val != 0) { printf "NONZERO_NGRAM:%g\n", ngram_val; exit }
			if (faults_val != 0) { printf "NONZERO_FAULTS:%g\n", faults_val; exit }
			printf "OK:accept=%.4f(%g/%g):lm32k=%g:ngram=%g:faults=%g\n", acc_rate, d_acc, d_prop, lm32k_val, ngram_val + 0.0, faults_val
		}
	' "$before_file" "$after_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/awk Prometheus /metrics oracle for Gate 11 (DFlash health & acceptance):
# Asserts:
#   es_draft_accept_rate >= min_accept (default 0.40)
#   es_dflash_lm32k_active == 0
#   es_draft_proposed_by_source_total{source="ngram"} == 0
#   es_faulted_jobs_total == 0
check_dflash_health_metrics() {
	local metrics_file="$1"
	local min_accept="${2:-0.40}"
	local res
	res="$(awk -v min_acc="$min_accept" '
		/^[[:space:]]*#/ { next }
		/^es_draft_accept_rate(\{[^}]*\})?[[:space:]]+/ {
			acc_seen = 1
			acc_val = $NF + 0.0
		}
		/^es_dflash_lm32k_active(\{[^}]*\})?[[:space:]]+/ {
			lm32k_seen = 1
			lm32k_val = $NF + 0.0
		}
		/^es_draft_proposed_by_source_total\{[^}]*source="ngram"[^}]*\}[[:space:]]+/ {
			ngram_seen = 1
			ngram_val += $NF + 0.0
		}
		/^es_faulted_jobs_total(\{[^}]*\})?[[:space:]]+/ {
			faults_seen = 1
			faults_val += $NF + 0.0
		}
		END {
			if (!acc_seen) { print "MISSING_ACCEPT_RATE"; exit }
			if (!lm32k_seen) { print "MISSING_LM32K"; exit }
			if (!faults_seen) { print "MISSING_FAULTS"; exit }
			if (acc_val < min_acc + 0.0) { printf "LOW_ACCEPT_RATE:%g\n", acc_val; exit }
			if (lm32k_val != 0) { printf "NONZERO_LM32K:%g\n", lm32k_val; exit }
			if (ngram_seen && ngram_val != 0) { printf "NONZERO_NGRAM:%g\n", ngram_val; exit }
			if (faults_val != 0) { printf "NONZERO_FAULTS:%g\n", faults_val; exit }
			printf "OK:accept=%g:lm32k=%g:ngram=%g:faults=%g\n", acc_val, lm32k_val, ngram_val + 0.0, faults_val
		}
	' "$metrics_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/awk Prometheus /metrics delta oracle for NemoChonk/MTP-hybrid models without DFlash2.
# Compares before/after /metrics snapshots: asserts es_faulted_jobs_total == 0,
# es_dflash_lm32k_active == 0 (if present), and non-zero speculative draft proposed delta
# WITHOUT asserting cumulative ngram == 0.
check_hybrid_health_delta_metrics() {
	local before_file="$1"
	local after_file="$2"
	local min_proposed_delta="${3:-1}"
	local res
	res="$(awk -v min_p="$min_proposed_delta" '
		/^[[:space:]]*#/ { next }
		NR == FNR {
			if ($0 ~ /^es_draft_proposed_by_source_total\{/) { b_ps_seen = 1; b_ps += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_by_source_total\{/) { b_as += $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="ngram"[^}]*\}[[:space:]]+/) { b_ng += $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_total(\{[^}]*\})?[[:space:]]+/) { b_pt_seen = 1; b_pt += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_total(\{[^}]*\})?[[:space:]]+/) { b_at += $NF + 0.0 }
			next
		}
		{
			if ($0 ~ /^es_draft_proposed_by_source_total\{/) { a_ps_seen = 1; a_ps += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_by_source_total\{/) { a_as += $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="ngram"[^}]*\}[[:space:]]+/) { a_ng += $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_total(\{[^}]*\})?[[:space:]]+/) { a_pt_seen = 1; a_pt += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_total(\{[^}]*\})?[[:space:]]+/) { a_at += $NF + 0.0 }
			if ($0 ~ /^es_dflash_lm32k_active(\{[^}]*\})?[[:space:]]+/) { lm32k_seen = 1; lm32k_val = $NF + 0.0 }
			if ($0 ~ /^es_faulted_jobs_total(\{[^}]*\})?[[:space:]]+/) { faults_seen = 1; faults_val += $NF + 0.0 }
		}
		END {
			if (!faults_seen) { print "MISSING_FAULTS"; exit }
			if (faults_val != 0) { printf "NONZERO_FAULTS:%g\n", faults_val; exit }
			if (lm32k_seen && lm32k_val != 0) { printf "NONZERO_LM32K:%g\n", lm32k_val; exit }
			if (b_ps_seen && a_ps_seen) {
				d_prop = a_ps - b_ps
				d_acc = a_as - b_as
			} else if (b_pt_seen && a_pt_seen) {
				d_prop = a_pt - b_pt
				d_acc = a_at - b_at
			} else {
				print "MISSING_DRAFT_PROPOSED"
				exit
			}
			d_ng = a_ng - b_ng
			if (d_prop < min_p + 0.0) { printf "ZERO_DRAFT_DELTA:%g/%g\n", d_acc, d_prop; exit }
			if (d_acc < 0 || d_acc > d_prop) { printf "INVALID_DRAFT_DELTA:%g/%g\n", d_acc, d_prop; exit }
			printf "OK:hybrid:acc=%g/%g:ngram_delta=%g:faults=0\n", d_acc, d_prop, d_ng
		}
	' "$before_file" "$after_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/jq oracle for Gate 14a (pf_8k hex checksum + word needle exact recall):
# Asserts combined content/reasoning contains BOTH the exact hex checksum and exact word needle.
check_pf8k_hex_and_word_response() {
	local json_file="$1"
	local expected_hex="$2"
	local expected_word="$3"
	local content
	content="$(jq -r '(.choices[0].message.content // "") + (.choices[0].message.reasoning_content // "")' "$json_file" 2>/dev/null || true)"
	if [[ "$content" != *"$expected_hex"* ]]; then
		echo "pf8k_recall: response missing hex checksum '${expected_hex}'" >&2
		return 1
	fi
	if [[ "$content" != *"$expected_word"* ]]; then
		echo "pf8k_recall: response missing word needle '${expected_word}'" >&2
		return 1
	fi
	return 0
}

# Pure bash/awk Prometheus /metrics delta oracle for Gate 14b (per-source MTP telemetry):
# Compares before/after /metrics snapshots and asserts:
#   - es_draft_proposed_by_source_total{source="mtp"} and accepted series exist in both snapshots
#   - delta(mtp proposed) >= min_proposed_delta (prevents silent 0/0)
#   - 0 <= delta(mtp accepted) <= delta(mtp proposed)
# Also reports replay source deltas and es_mtp_skipped_steps_total delta.
check_mtp_source_delta_metrics() {
	local before_file="$1"
	local after_file="$2"
	local min_proposed_delta="${3:-1}"
	local label="${4:-probe}"
	local res
	res="$(awk -v min_p="$min_proposed_delta" -v lbl="$label" '
		/^[[:space:]]*#/ { next }
		NR == FNR {
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="(mtp|gs_mtp_ride)"[^}]*\}[[:space:]]+/) { b_mp_seen = 1; b_mp += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_by_source_total\{[^}]*source="(mtp|gs_mtp_ride)"[^}]*\}[[:space:]]+/) { b_ma_seen = 1; b_ma += $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="replay"[^}]*\}[[:space:]]+/) { b_rp += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_by_source_total\{[^}]*source="replay"[^}]*\}[[:space:]]+/) { b_ra += $NF + 0.0 }
			if ($0 ~ /^es_mtp_skipped_steps_total(\{[^}]*\})?[[:space:]]+/) { b_sk += $NF + 0.0 }
			next
		}
		{
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="(mtp|gs_mtp_ride)"[^}]*\}[[:space:]]+/) { a_mp_seen = 1; a_mp += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_by_source_total\{[^}]*source="(mtp|gs_mtp_ride)"[^}]*\}[[:space:]]+/) { a_ma_seen = 1; a_ma += $NF + 0.0 }
			if ($0 ~ /^es_draft_proposed_by_source_total\{[^}]*source="replay"[^}]*\}[[:space:]]+/) { a_rp += $NF + 0.0 }
			if ($0 ~ /^es_draft_accepted_by_source_total\{[^}]*source="replay"[^}]*\}[[:space:]]+/) { a_ra += $NF + 0.0 }
			if ($0 ~ /^es_mtp_skipped_steps_total(\{[^}]*\})?[[:space:]]+/) { a_sk += $NF + 0.0 }
		}
		END {
			if (!b_mp_seen || !a_mp_seen || !b_ma_seen || !a_ma_seen) {
				printf "MISSING_MTP_METRIC:%s\n", lbl
				exit
			}
			d_mp = a_mp - b_mp
			d_ma = a_ma - b_ma
			d_rp = a_rp - b_rp
			d_ra = a_ra - b_ra
			d_sk = a_sk - b_sk
			if (d_mp < min_p + 0.0) {
				printf "ZERO_MTP_DELTA:%s:mtp=%g/%g:replay=%g/%g\n", lbl, d_ma, d_mp, d_ra, d_rp
				exit
			}
			if (d_ma < 0 || d_ma > d_mp) {
				printf "INVALID_MTP_DELTA:%s:mtp=%g/%g\n", lbl, d_ma, d_mp
				exit
			}
			printf "OK:%s:mtp=%g/%g:replay=%g/%g:mtp_skipped_delta=%g\n", lbl, d_ma, d_mp, d_ra, d_rp, d_sk
		}
	' "$before_file" "$after_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/awk snapshot of NVIDIA Xid count from kernel dmesg ring buffer.
# Outputs integer count when dmesg is readable, or "unavailable" when restricted.
snapshot_dmesg_xids() {
	local out
	if out="$(dmesg 2>/dev/null)"; then
		( set -o pipefail; printf '%s\n' "$out" | awk '/NVRM: Xid/ { c++ } END { print c + 0 }' )
	else
		printf 'unavailable\n'
	fi
}

# Pure bash/awk detector for duplicate reasoning openers ([THINK] or <think>).
# Fails when total opener count >= 2 across the reasoning/output text.
check_duplicate_think_openers_file() {
	local text_file="$1"
	local res
	res="$(awk '
		function count_lit(s, pat,    c, idx, lp) {
			c = 0
			lp = length(pat)
			while ((idx = index(s, pat)) > 0) {
				c++
				s = substr(s, idx + lp)
			}
			return c
		}
		{
			total += count_lit($0, "[THINK]")
			total += count_lit($0, "<think>")
		}
		END {
			if (total >= 2) {
				printf "DUP_THINK_OPENER:%d\n", total
				exit
			}
			printf "OK:%d\n", total + 0
		}
	' "$text_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/awk detector for <unk> token collapse (fails on >= min_fail occurrences, default 3).
check_unk_collapse_file() {
	local text_file="$1"
	local min_fail="${2:-3}"
	local res
	res="$(awk -v mf="$min_fail" '
		{
			s = $0
			while ((idx = index(s, "<unk>")) > 0) {
				total++
				s = substr(s, idx + 5)
			}
		}
		END {
			if (total >= mf) {
				printf "UNK_COLLAPSE:%d\n", total
				exit
			}
			printf "OK:%d\n", total + 0
		}
	' "$text_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Pure bash/awk detector for degenerate repeat loops.
# Default dual-threshold mode fails on >=3x non-overlapping 48+-char OR >=5x 24+-char repeats,
# avoiding false positives on normal short prompt nouns.
check_repeat_ngram_loop_file() {
	local text_file="$1"
	local custom_len="${2:-}"
	local custom_min="${3:-}"
	local res
	res="$(awk -v c_len="$custom_len" -v c_min="$custom_min" '
		function find_repeat(s, L, min_r,    n, max_i, i, sub_s, last_end, cnt) {
			n = length(s)
			if (n < L * min_r) return ""
			max_i = n - L + 1
			for (i = 1; i <= max_i; i++) {
				sub_s = substr(s, i, L)
				if (sub_s ~ /^[[:space:]_=*#-]+$/) continue
				if (i >= last_end[sub_s]) {
					cnt[sub_s]++
					last_end[sub_s] = i + L
					if (cnt[sub_s] >= min_r) {
						gsub(/\n/, "\\n", sub_s)
						return sprintf("REPEAT_LOOP:%dx:%dch:%s", cnt[sub_s], L, sub_s)
					}
				}
			}
			return ""
		}
		{ buf = (NR == 1) ? $0 : (buf "\n" $0) }
		END {
			if (c_len != "" && c_min != "") {
				hit = find_repeat(buf, c_len + 0, c_min + 0)
				if (hit != "") { print hit; exit }
				print "OK:no_loop"
				exit
			}
			hit = find_repeat(buf, 48, 3)
			if (hit != "") { print hit; exit }
			hit = find_repeat(buf, 24, 5)
			if (hit != "") { print hit; exit }
			print "OK:no_loop"
		}
	' "$text_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Combined coherence validator for Gate 15: non-empty, no duplicate think openers,
# no <unk> collapse (>=3), and no degenerate repeat loops (48ch@3x or 24ch@5x).
check_prod_matrix_text_file() {
	local text_file="$1"
	local label="${2:-output}"
	local non_empty
	non_empty="$(awk '/[^[:space:]]/ { print "1"; exit }' "$text_file")"
	if [[ "$non_empty" != "1" ]]; then
		printf 'EMPTY_OUTPUT:%s\n' "$label"
		return 1
	fi
	local think_res unk_res loop_res
	if ! think_res="$(check_duplicate_think_openers_file "$text_file")"; then
		printf '%s:%s\n' "$think_res" "$label"
		return 1
	fi
	if ! unk_res="$(check_unk_collapse_file "$text_file" 3)"; then
		printf '%s:%s\n' "$unk_res" "$label"
		return 1
	fi
	if ! loop_res="$(check_repeat_ngram_loop_file "$text_file")"; then
		printf '%s:%s\n' "$loop_res" "$label"
		return 1
	fi
	printf 'OK:%s:%s:unk=%s:%s\n' "$label" "$think_res" "${unk_res#OK:}" "$loop_res"
	return 0
}

# Pure bash/awk/jq extractor for /v1/responses SSE stream text.
# Deduplicates paired reasoning_summary_text.delta / reasoning_text.delta events
# (preferring summary when present) + output_text.delta; falls back to *.done only if no deltas seen.
extract_responses_sse_text() {
	local sse_file="$1"
	local out_file="$2"
	local json_lines
	json_lines="$(awk '/^data:[[:space:]]*\{/ { sub(/^data:[[:space:]]*/, ""); sub(/\r$/, ""); print }' "$sse_file")"
	if [[ -z "$json_lines" ]]; then
		: > "$out_file"
		return 1
	fi
	local delta_txt="" delta_rc=0
	delta_txt="$( ( set -o pipefail; printf '%s\n' "$json_lines" | jq -Rsrj '
		[split("\n")[] | select(length > 0) | fromjson? // empty] as $evs
		| (if ($evs | any(.type == "response.reasoning_summary_text.delta"))
		   then "response.reasoning_summary_text.delta"
		   else "response.reasoning_text.delta" end) as $r_ev
		| $evs[]
		| if (.type == $r_ev or .type == "response.output_text.delta")
			then (.delta // "")
		  else empty end
	' ) )" || delta_rc=$?
	if [[ "$delta_rc" -ne 0 ]]; then
		: > "$out_file"
		echo "[e2e/checks] extract_responses_sse_text: delta jq failed rc=${delta_rc} for ${sse_file}" >&2
		return "$delta_rc"
	fi
	if [[ -n "$delta_txt" ]]; then
		printf '%s' "$delta_txt" > "$out_file"
		return 0
	fi
	local done_rc=0
	( set -o pipefail; printf '%s\n' "$json_lines" | jq -Rsrj '
		[split("\n")[] | select(length > 0) | fromjson? // empty] as $evs
		| (if ($evs | any(.type == "response.reasoning_summary_text.done"))
		   then "response.reasoning_summary_text.done"
		   else "response.reasoning_text.done" end) as $r_ev
		| $evs[]
		| if (.type == $r_ev or .type == "response.output_text.done")
			then (.text // "")
		  else empty end
	' > "$out_file" ) || done_rc=$?
	if [[ "$done_rc" -ne 0 ]]; then
		echo "[e2e/checks] extract_responses_sse_text: jq failed rc=${done_rc} for ${sse_file}" >&2
		return "$done_rc"
	fi
	if [[ ! -s "$out_file" ]]; then
		echo "[e2e/checks] extract_responses_sse_text: no delta or done text extracted from ${sse_file}" >&2
		return 1
	fi
	return 0
}

# Pure bash/jq/awk alarm oracle for Gate 15:
# Asserts /health eager_fallback == false (and no eager_fallback_stuck alarm),
# and /metrics es_mtp_desync_skips_total == 0, es_wiring_alarms_total == 0, es_faulted_jobs_total == 0.
check_prod_matrix_health_and_metrics() {
	local health_file="$1"
	local metrics_file="$2"
	local eager_fb health_alarms stuck_alarm
	eager_fb="$(jq -r 'if (type == "object") and has("eager_fallback") and ((.eager_fallback | type) == "boolean") then (.eager_fallback | tostring) else "missing_or_invalid" end' "$health_file" 2>/dev/null || echo "invalid")"
	if [[ "$eager_fb" != "false" ]]; then
		printf 'EAGER_FALLBACK:%s\n' "$eager_fb"
		return 1
	fi
	stuck_alarm="$(jq -r '((.wiring_alarms // []) | map(.code // "") | index("eager_fallback_stuck")) != null' "$health_file" 2>/dev/null || echo "false")"
	if [[ "$stuck_alarm" == "true" ]]; then
		printf 'EAGER_FALLBACK_STUCK_ALARM\n'
		return 1
	fi
	health_alarms="$(jq -r 'if (type == "object") and has("wiring_alarms_total") and ((.wiring_alarms_total | type) == "number") then (.wiring_alarms_total | tostring) else "missing_or_invalid" end' "$health_file" 2>/dev/null || echo "invalid")"
	if [[ "$health_alarms" != "0" ]]; then
		printf 'HEALTH_WIRING_ALARMS:%s\n' "$health_alarms"
		return 1
	fi
	local res
	res="$(awk '
		/^[[:space:]]*#/ { next }
		/^es_mtp_desync_skips_total(\{[^}]*\})?[[:space:]]+/ {
			desync_seen = 1
			desync_val += $NF + 0.0
		}
		/^es_wiring_alarms_total(\{[^}]*\})?[[:space:]]+/ {
			alarms_seen = 1
			alarms_val += $NF + 0.0
		}
		/^es_faulted_jobs_total(\{[^}]*\})?[[:space:]]+/ {
			faults_seen = 1
			faults_val += $NF + 0.0
		}
		END {
			if (!desync_seen) { print "MISSING_MTP_DESYNC"; exit }
			if (!alarms_seen) { print "MISSING_WIRING_ALARMS"; exit }
			if (!faults_seen) { print "MISSING_FAULTED_JOBS"; exit }
			if (desync_val != 0) { printf "NONZERO_MTP_DESYNC:%g\n", desync_val; exit }
			if (alarms_val != 0) { printf "NONZERO_WIRING_ALARMS:%g\n", alarms_val; exit }
			if (faults_val != 0) { printf "NONZERO_FAULTED_JOBS:%g\n", faults_val; exit }
			printf "OK:desync=0:alarms=0:faults=0:eager_fallback=false\n"
		}
	' "$metrics_file")"
	printf '%s\n' "$res"
	[[ "$res" == OK:* ]]
}

# Strict /health vision capability parser for Gate 15e.
# Prints "true", "false", or "invalid" (fails closed on non-JSON, non-object,
# empty input, or non-array/non-null .capabilities).
parse_health_has_vision() {
	local health_file="$1"
	local res
	res="$(jq -r 'if (type != "object") then "invalid" elif (has("capabilities") and (.capabilities != null) and ((.capabilities | type) != "array")) then "invalid" elif ((.capabilities // []) | index("vision")) != null then "true" else "false" end' "$health_file" 2>/dev/null || echo "invalid")"
	case "$res" in
		true|false) printf '%s\n' "$res" ;;
		*) printf 'invalid\n' ;;
	esac
}
