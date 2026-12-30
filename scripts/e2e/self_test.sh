# Offline positive + sabotaged negative-control self-test suite for e2e_verify.sh.
# Sourced by scripts/e2e_verify.sh (do not execute directly).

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

	# 5. overlap_check RED sabotage arm (logprob NLL drift > tolerance, exact diagnostics)
	printf -- '-0.100\n-0.950\n-0.100\n' > "${tmp}/conc_bad.lp"
	local ov_err=""
	if ov_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/conc_bad.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED logprob sabotage arm failed to detect NLL drift"
	elif [[ "$ov_err" == "overlap_check: logprob delta exceeded 0.02 under concurrent overlap (na=3 nb=3 max_delta=0.700000 at_tok=2 a=-0.250000 b=-0.950000 gt_tol=2)" ]]; then
		pass "self-test overlap_check RED logprob sabotage arm detected NLL drift with exact diagnostics"
	else
		fail "self-test overlap_check RED logprob sabotage arm emitted unexpected diagnostics: ${ov_err}"
	fi

	# 5b. overlap_check RED sabotage arms (empty solo/conc logprobs must fail closed with na/nb)
	: > "${tmp}/empty.lp"
	printf -- '-0.105\n-0.248\n' > "${tmp}/conc_short.lp"
	local ov_empty_err=""
	if ov_empty_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/empty.lp" "${tmp}/conc_short.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED empty file 1 (na=0 nb=2) arm silently passed"
	elif [[ "$ov_empty_err" == "overlap_check: logprob length mismatch (tol=0.02 na=0 nb=2 max_delta=0.000000 at_tok=0 a=0.000000 b=0.000000 gt_tol=0)" ]]; then
		pass "self-test overlap_check RED empty solo logprobs arm (na=0 nb=2) emitted exact diagnostics"
	else
		fail "self-test overlap_check RED empty file 1 (na=0 nb=2) emitted unexpected diagnostics: ${ov_empty_err}"
	fi
	if compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/empty.lp" "0.02" 2>/dev/null; then
		fail "self-test overlap_check RED empty conc logprobs arm silently passed"
	else
		pass "self-test overlap_check RED empty conc logprobs arm rejected empty logprobs"
	fi
	if compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/empty.lp" "${tmp}/empty.lp" "0.02" 2>/dev/null; then
		fail "self-test overlap_check RED both empty logprobs arm silently passed"
	else
		pass "self-test overlap_check RED both empty logprobs arm rejected empty logprobs"
	fi

	# 5c. overlap_check RED sabotage arm (logprob length mismatch na != nb, exact diagnostics)
	local ov_len_err=""
	if ov_len_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/conc_short.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED length mismatch arm silently passed"
	elif [[ "$ov_len_err" == "overlap_check: logprob length mismatch (tol=0.02 na=3 nb=2 max_delta=0.005000 at_tok=1 a=-0.100000 b=-0.105000 gt_tol=0)" ]]; then
		pass "self-test overlap_check RED length mismatch arm emitted exact diagnostics"
	else
		fail "self-test overlap_check RED length mismatch arm emitted unexpected diagnostics: ${ov_len_err}"
	fi

	# 5d. overlap_check RED sabotage arms (non-numeric, nan, inf-vs-inf, overflow, and awk rc != 0)
	local ov_inv_err=""
	printf -- '-0.100\nnotnum\n-0.050\n' > "${tmp}/lp_nonnum.lp"
	if ov_inv_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/lp_nonnum.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED non-numeric logprob arm silently passed"
	elif [[ "$ov_inv_err" == "overlap_check: invalid logprob value (tol=0.02 file=2 line=2 count=1 na=3 nb=3)" ]]; then
		pass "self-test overlap_check RED non-numeric logprob arm rejected with INVALID diagnostic"
	else
		fail "self-test overlap_check RED non-numeric arm emitted unexpected diagnostics: ${ov_inv_err}"
	fi
	printf -- '-0.100\nnan\n-0.050\n' > "${tmp}/lp_nan.lp"
	if ov_inv_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/lp_nan.lp" "${tmp}/lp_nan.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED nan logprob arm silently passed"
	elif [[ "$ov_inv_err" == "overlap_check: invalid logprob value (tol=0.02 file=1 line=2 count=2 na=3 nb=3)" ]]; then
		pass "self-test overlap_check RED nan logprob arm rejected with INVALID diagnostic"
	else
		fail "self-test overlap_check RED nan arm emitted unexpected diagnostics: ${ov_inv_err}"
	fi
	printf -- '-0.100\n-inf\n-0.050\n' > "${tmp}/lp_inf.lp"
	if ov_inv_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/lp_inf.lp" "${tmp}/lp_inf.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED inf-vs-inf logprob arm silently passed"
	elif [[ "$ov_inv_err" == "overlap_check: invalid logprob value (tol=0.02 file=1 line=2 count=2 na=3 nb=3)" ]]; then
		pass "self-test overlap_check RED inf-vs-inf logprob arm rejected with INVALID diagnostic"
	else
		fail "self-test overlap_check RED inf-vs-inf arm emitted unexpected diagnostics: ${ov_inv_err}"
	fi
	printf -- '-0.100\n1e400\n-0.050\n' > "${tmp}/lp_ovf.lp"
	if ov_inv_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/lp_ovf.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED overflow logprob arm silently passed"
	elif [[ "$ov_inv_err" == "overlap_check: invalid logprob value (tol=0.02 file=2 line=2 count=1 na=3 nb=3)" ]]; then
		pass "self-test overlap_check RED overflow logprob arm rejected with INVALID diagnostic"
	else
		fail "self-test overlap_check RED overflow arm emitted unexpected diagnostics: ${ov_inv_err}"
	fi
	local ov_tol_err=""
	local bad_tol
	for bad_tol in "nan" "-0.01"; do
		if ov_tol_err="$(compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/conc.lp" "$bad_tol" 2>&1)"; then
			fail "self-test overlap_check RED invalid tol=${bad_tol} arm silently passed"
		elif [[ "$ov_tol_err" == "overlap_check: invalid tolerance (INVALID:tol)" ]]; then
			pass "self-test overlap_check RED invalid tol=${bad_tol} arm rejected without leaking value"
		else
			fail "self-test overlap_check RED invalid tol=${bad_tol} emitted unexpected diagnostics: ${ov_tol_err}"
		fi
	done
	mkdir -p "${tmp}/badbin"
	printf '#!/bin/sh\nexit 2\n' > "${tmp}/badbin/awk"
	chmod +x "${tmp}/badbin/awk"
	local ov_awk_err=""
	if ov_awk_err="$(PATH="${tmp}/badbin:${PATH}" compare_overlap_pair "${tmp}/solo.txt" "${tmp}/conc.txt" "${tmp}/solo.lp" "${tmp}/conc.lp" "0.02" 2>&1)"; then
		fail "self-test overlap_check RED awk-failure arm silently passed"
	elif [[ "$ov_awk_err" == "overlap_check: awk failed (rc=2 tol=0.02)" ]]; then
		pass "self-test overlap_check RED awk-failure arm propagated rc=2 cleanly"
	else
		fail "self-test overlap_check RED awk-failure arm emitted unexpected diagnostics: ${ov_awk_err}"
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
	printf '# TYPE es_dflash_drafts_total counter\nes_dflash_drafts_total 12\nes_faulted_jobs_total 0\nes_wiring_alarms_total 0\n' > "${tmp}/metrics_ok.txt"
	if check_dflash_metrics_file "${tmp}/metrics_ok.txt" >/dev/null; then
		pass "self-test expect_dflash GREEN arm (drafts > 0, faulted_jobs == 0, wiring_alarms == 0)"
	else
		fail "self-test expect_dflash GREEN arm unexpectedly failed"
	fi

	# 11. --expect-dflash metrics RED sabotage arm (zero drafts)
	printf 'es_dflash_drafts_total 0\nes_faulted_jobs_total 0\nes_wiring_alarms_total 0\n' > "${tmp}/metrics_zero.txt"
	if check_dflash_metrics_file "${tmp}/metrics_zero.txt" >/dev/null; then
		fail "self-test expect_dflash RED zero-drafts sabotage arm failed to detect zero drafts"
	else
		pass "self-test expect_dflash RED zero-drafts sabotage arm rejected zero drafts"
	fi

	# 12. --expect-dflash metrics RED sabotage arm (faulted jobs > 0)
	printf 'es_dflash_drafts_total 5\nes_faulted_jobs_total 1\nes_wiring_alarms_total 0\n' > "${tmp}/metrics_fault.txt"
	if check_dflash_metrics_file "${tmp}/metrics_fault.txt" >/dev/null; then
		fail "self-test expect_dflash RED faulted-jobs sabotage arm failed to detect faulted jobs"
	else
		pass "self-test expect_dflash RED faulted-jobs sabotage arm rejected faulted jobs"
	fi

	# 12b. --expect-dflash metrics RED sabotage arm (missing es_wiring_alarms_total)
	printf 'es_dflash_drafts_total 5\nes_faulted_jobs_total 0\n' > "${tmp}/metrics_no_alarms.txt"
	local no_alarm_out=""
	if no_alarm_out="$(check_dflash_metrics_file "${tmp}/metrics_no_alarms.txt")"; then
		fail "self-test expect_dflash RED missing-alarms arm silently passed"
	elif [[ "$no_alarm_out" == "MISSING_ALARMS" ]]; then
		pass "self-test expect_dflash RED missing-alarms arm returned MISSING_ALARMS"
	else
		fail "self-test expect_dflash RED missing-alarms arm returned unexpected output: ${no_alarm_out}"
	fi

	# 12c. --expect-dflash metrics RED sabotage arm (nonzero es_wiring_alarms_total)
	printf 'es_dflash_drafts_total 5\nes_faulted_jobs_total 0\nes_wiring_alarms_total 2\n' > "${tmp}/metrics_nz_alarms.txt"
	if check_dflash_metrics_file "${tmp}/metrics_nz_alarms.txt" >/dev/null; then
		fail "self-test expect_dflash RED nonzero-alarms arm failed to reject wiring alarms"
	else
		pass "self-test expect_dflash RED nonzero-alarms arm rejected es_wiring_alarms_total=2"
	fi

	# 13. Gate 7 batch saturation GREEN arm
	mkdir -p "${tmp}/sat_ok"
	printf '200' > "${tmp}/sat_ok/sat_1.code"
	printf '200' > "${tmp}/sat_ok/sat_2.code"
	printf '{"choices":[{"finish_reason":"stop","message":{"content":"ok1"}}]}\n' > "${tmp}/sat_ok/sat_1.json"
	printf '{"choices":[{"finish_reason":"stop","message":{"content":"ok2"}}]}\n' > "${tmp}/sat_ok/sat_2.json"
	printf '{"status":"ok","wiring_alarms_total":0}\n' > "${tmp}/sat_health_ok.json"
	printf 'es_faulted_jobs_total 0\n' > "${tmp}/sat_metrics_ok.prom"
	if check_batch_saturation_results "${tmp}/sat_ok" 2 "${tmp}/sat_health_ok.json" "${tmp}/sat_metrics_ok.prom"; then
		pass "self-test Gate 7 batch_sat GREEN arm (all 200, 0 faults, 0 alarms)"
	else
		fail "self-test Gate 7 batch_sat GREEN arm unexpectedly failed"
	fi

	# 14. Gate 7 batch saturation RED sabotage arm (finish_reason == "fault" | "error" | "cancelled")
	mkdir -p "${tmp}/sat_fault"
	printf '200' > "${tmp}/sat_fault/sat_1.code"
	printf '{"choices":[{"finish_reason":"fault","message":{"content":"err"}}]}\n' > "${tmp}/sat_fault/sat_1.json"
	if check_batch_saturation_results "${tmp}/sat_fault" 1 "${tmp}/sat_health_ok.json" "${tmp}/sat_metrics_ok.prom" 2>/dev/null; then
		fail "self-test Gate 7 batch_sat RED fault-reason sabotage arm failed to reject fault"
	else
		pass "self-test Gate 7 batch_sat RED fault-reason sabotage arm rejected finish_reason=fault"
	fi
	local bad_fr
	for bad_fr in error cancelled; do
		printf '{"choices":[{"finish_reason":"%s","message":{"content":"err"}}]}\n' "$bad_fr" > "${tmp}/sat_fault/sat_1.json"
		if check_batch_saturation_results "${tmp}/sat_fault" 1 "${tmp}/sat_health_ok.json" "${tmp}/sat_metrics_ok.prom" 2>/dev/null; then
			fail "self-test Gate 7 batch_sat RED bad-reason arm failed to reject finish_reason=${bad_fr}"
		else
			pass "self-test Gate 7 batch_sat RED bad-reason arm rejected finish_reason=${bad_fr}"
		fi
	done

	# 15. Gate 7 batch saturation RED sabotage arm (es_faulted_jobs_total == 1)
	printf 'es_faulted_jobs_total 1\n' > "${tmp}/sat_metrics_bad.prom"
	if check_batch_saturation_results "${tmp}/sat_ok" 2 "${tmp}/sat_health_ok.json" "${tmp}/sat_metrics_bad.prom" 2>/dev/null; then
		fail "self-test Gate 7 batch_sat RED metrics-fault sabotage arm failed to reject faulted job"
	else
		pass "self-test Gate 7 batch_sat RED metrics-fault sabotage arm rejected es_faulted_jobs_total=1"
	fi

	# 16. Gate 8 plain vs dflash parity GREEN arm
	printf '{"choices":[{"message":{"content":"42","reasoning_content":"step 1"}}]}\n' > "${tmp}/par_plain.json"
	printf '{"choices":[{"message":{"content":"42","reasoning_content":"step 1"}}]}\n' > "${tmp}/par_dflash.json"
	if check_parity_responses "${tmp}/par_plain.json" "${tmp}/par_dflash.json"; then
		pass "self-test Gate 8 parity GREEN arm (exact content + reasoning match)"
	else
		fail "self-test Gate 8 parity GREEN arm unexpectedly failed"
	fi

	# 17. Gate 8 plain vs dflash parity RED sabotage arm (mismatch)
	printf '{"choices":[{"message":{"content":"43","reasoning_content":"step 1"}}]}\n' > "${tmp}/par_bad.json"
	if check_parity_responses "${tmp}/par_plain.json" "${tmp}/par_bad.json" 2>/dev/null; then
		fail "self-test Gate 8 parity RED sabotage arm failed to detect mismatch"
	else
		pass "self-test Gate 8 parity RED sabotage arm detected plain-vs-dflash mismatch"
	fi

	# 18. Gate 9 batch scaling GREEN arm (2.4x >= 1.5x)
	if check_scaling_ratio "50.0" "120.0" "1.5"; then
		pass "self-test Gate 9 scaling GREEN arm (2.4x >= 1.5x)"
	else
		fail "self-test Gate 9 scaling GREEN arm unexpectedly failed"
	fi

	# 19. Gate 9 batch scaling RED sabotage arm (1.1x < 1.5x)
	if check_scaling_ratio "50.0" "55.0" "1.5"; then
		fail "self-test Gate 9 scaling RED sabotage arm failed to reject 1.1x scaling"
	else
		pass "self-test Gate 9 scaling RED sabotage arm rejected scaling < 1.5x"
	fi

	# 20. Gate 10a tool_calls GREEN arm
	printf '{"choices":[{"message":{"tool_calls":[{"function":{"name":"get_weather","arguments":"{\\"city\\":\\"Tokyo\\"}"}}]}}]}\n' > "${tmp}/tc_ok.json"
	if check_tool_call_response "${tmp}/tc_ok.json" "get_weather" "Tokyo"; then
		pass "self-test Gate 10a tool_calls GREEN arm (valid name + JSON args)"
	else
		fail "self-test Gate 10a tool_calls GREEN arm unexpectedly failed"
	fi

	# 21. Gate 10a tool_calls RED sabotage arm (invalid JSON arguments)
	printf '{"choices":[{"message":{"tool_calls":[{"function":{"name":"get_weather","arguments":"not-json"}}]}}]}\n' > "${tmp}/tc_bad.json"
	if check_tool_call_response "${tmp}/tc_bad.json" "get_weather" "Tokyo" 2>/dev/null; then
		fail "self-test Gate 10a tool_calls RED sabotage arm failed to reject invalid JSON args"
	else
		pass "self-test Gate 10a tool_calls RED sabotage arm rejected invalid tool_calls"
	fi

	# 22. Gate 10b JSON schema GREEN arm
	printf '{"choices":[{"message":{"content":"{\\"status\\":\\"ok\\",\\"count\\":3}"}}]}\n' > "${tmp}/js_ok.json"
	if check_json_schema_response "${tmp}/js_ok.json"; then
		pass "self-test Gate 10b json_schema GREEN arm (valid JSON content)"
	else
		fail "self-test Gate 10b json_schema GREEN arm unexpectedly failed"
	fi

	# 23. Gate 10b JSON schema RED sabotage arm (non-JSON content)
	printf '{"choices":[{"message":{"content":"status is ok"}}]}\n' > "${tmp}/js_bad.json"
	if check_json_schema_response "${tmp}/js_bad.json" 2>/dev/null; then
		fail "self-test Gate 10b json_schema RED sabotage arm failed to reject non-JSON"
	else
		pass "self-test Gate 10b json_schema RED sabotage arm rejected non-JSON content"
	fi

	# 24. Gate 10c nonce recall GREEN arm
	printf '{"choices":[{"message":{"content":"The code is ZEBRA-9472-QUARTZ."}}]}\n' > "${tmp}/nr_ok.json"
	if check_nonce_recall_response "${tmp}/nr_ok.json" "ZEBRA-9472-QUARTZ"; then
		pass "self-test Gate 10c nonce_recall GREEN arm (nonce recalled)"
	else
		fail "self-test Gate 10c nonce_recall GREEN arm unexpectedly failed"
	fi

	# 25. Gate 10c nonce recall RED sabotage arm (missing nonce)
	printf '{"choices":[{"message":{"content":"I do not remember."}}]}\n' > "${tmp}/nr_bad.json"
	if check_nonce_recall_response "${tmp}/nr_bad.json" "ZEBRA-9472-QUARTZ" 2>/dev/null; then
		fail "self-test Gate 10c nonce_recall RED sabotage arm failed to detect missing nonce"
	else
		pass "self-test Gate 10c nonce_recall RED sabotage arm rejected missing nonce"
	fi

	# 26. Gate 10d SSE stream GREEN arm
	printf 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n' > "${tmp}/sse_ok.txt"
	if check_sse_stream_file "${tmp}/sse_ok.txt"; then
		pass "self-test Gate 10d sse_stream GREEN arm (valid chunks + finish_reason + [DONE])"
	else
		fail "self-test Gate 10d sse_stream GREEN arm unexpectedly failed"
	fi

	# 27. Gate 10d SSE stream RED sabotage arm (missing [DONE] / bad finish_reason)
	printf 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}\n\n' > "${tmp}/sse_bad.txt"
	if check_sse_stream_file "${tmp}/sse_bad.txt" 2>/dev/null; then
		fail "self-test Gate 10d sse_stream RED sabotage arm failed to detect missing [DONE]"
	else
		pass "self-test Gate 10d sse_stream RED sabotage arm rejected stream missing [DONE]"
	fi
	for bad_fr in fault error cancelled; do
		printf 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"%s"}]}\n\ndata: [DONE]\n\n' "$bad_fr" > "${tmp}/sse_bad_fr.txt"
		if check_sse_stream_file "${tmp}/sse_bad_fr.txt" 2>/dev/null; then
			fail "self-test Gate 10d sse_stream RED bad-finish_reason arm failed to reject ${bad_fr}"
		else
			pass "self-test Gate 10d sse_stream RED bad-finish_reason arm rejected finish_reason=${bad_fr}"
		fi
	done

	# 28. Gate 11 DFlash health & accept GREEN arm
	printf 'es_draft_accept_rate 0.62\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_ok.prom"
	if check_dflash_health_metrics "${tmp}/g11_ok.prom" >/dev/null; then
		pass "self-test Gate 11 dflash_health GREEN arm (accept=0.62 >= 0.40, lm32k=0, ngram=0, faults=0)"
	else
		fail "self-test Gate 11 dflash_health GREEN arm unexpectedly failed"
	fi

	# 29. Gate 11 DFlash health RED sabotage arm (accept collapse < 0.40)
	printf 'es_draft_accept_rate 0.12\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_low_acc.prom"
	if check_dflash_health_metrics "${tmp}/g11_low_acc.prom" >/dev/null; then
		fail "self-test Gate 11 dflash_health RED accept-collapse arm failed to reject accept_rate=0.12"
	else
		pass "self-test Gate 11 dflash_health RED accept-collapse arm rejected accept_rate < 0.40"
	fi

	# 30. Gate 11 DFlash health RED sabotage arm (lm32k_active != 0)
	printf 'es_draft_accept_rate 0.62\nes_dflash_lm32k_active 1\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_lm32k.prom"
	if check_dflash_health_metrics "${tmp}/g11_lm32k.prom" >/dev/null; then
		fail "self-test Gate 11 dflash_health RED lm32k arm failed to reject lm32k_active=1"
	else
		pass "self-test Gate 11 dflash_health RED lm32k arm rejected lm32k_active != 0"
	fi

	# 31. Gate 11 DFlash health RED sabotage arm (ngram pollution > 0)
	printf 'es_draft_accept_rate 0.62\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 7\nes_faulted_jobs_total 0\n' > "${tmp}/g11_ngram.prom"
	if check_dflash_health_metrics "${tmp}/g11_ngram.prom" >/dev/null; then
		fail "self-test Gate 11 dflash_health RED ngram arm failed to reject ngram > 0"
	else
		pass "self-test Gate 11 dflash_health RED ngram arm rejected ngram pollution"
	fi

	# 32. Gate 11 DFlash health RED sabotage arm (faulted_jobs > 0)
	printf 'es_draft_accept_rate 0.62\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 1\n' > "${tmp}/g11_fault.prom"
	if check_dflash_health_metrics "${tmp}/g11_fault.prom" >/dev/null; then
		fail "self-test Gate 11 dflash_health RED faulted-jobs arm failed to reject faulted_jobs=1"
	else
		pass "self-test Gate 11 dflash_health RED faulted-jobs arm rejected es_faulted_jobs_total != 0"
	fi

	# 33. Gate 14a pf_8k hex + word needle GREEN arm
	printf '{"choices":[{"message":{"content":"Hex=0x04a7780b Word=VERBATIM-CEDAR-8391"}}]}\n' > "${tmp}/g14_ok.json"
	if check_pf8k_hex_and_word_response "${tmp}/g14_ok.json" "0x04a7780b" "VERBATIM-CEDAR-8391"; then
		pass "self-test Gate 14a pf_8k hex+word GREEN arm (both retrieved)"
	else
		fail "self-test Gate 14a pf_8k hex+word GREEN arm unexpectedly failed"
	fi

	# 34. Gate 14a pf_8k hex + word needle RED sabotage arms (missing hex / missing word)
	printf '{"choices":[{"message":{"content":"Hex=0xdeadbeef Word=VERBATIM-CEDAR-8391"}}]}\n' > "${tmp}/g14_nohex.json"
	if check_pf8k_hex_and_word_response "${tmp}/g14_nohex.json" "0x04a7780b" "VERBATIM-CEDAR-8391" 2>/dev/null; then
		fail "self-test Gate 14a pf_8k RED missing-hex arm failed to reject bad hex"
	else
		pass "self-test Gate 14a pf_8k RED missing-hex arm rejected wrong hex checksum"
	fi
	printf '{"choices":[{"message":{"content":"Hex=0x04a7780b Word=MISSING"}}]}\n' > "${tmp}/g14_noword.json"
	if check_pf8k_hex_and_word_response "${tmp}/g14_noword.json" "0x04a7780b" "VERBATIM-CEDAR-8391" 2>/dev/null; then
		fail "self-test Gate 14a pf_8k RED missing-word arm failed to reject missing needle"
	else
		pass "self-test Gate 14a pf_8k RED missing-word arm rejected missing word needle"
	fi

	# 35. Gate 14b per-source MTP delta GREEN arm
	printf 'es_draft_proposed_by_source_total{source="mtp"} 10\nes_draft_accepted_by_source_total{source="mtp"} 6\nes_draft_proposed_by_source_total{source="replay"} 4\nes_draft_accepted_by_source_total{source="replay"} 2\nes_mtp_skipped_steps_total 1\n' > "${tmp}/g14_m_before.prom"
	printf 'es_draft_proposed_by_source_total{source="mtp"} 18\nes_draft_accepted_by_source_total{source="mtp"} 11\nes_draft_proposed_by_source_total{source="replay"} 9\nes_draft_accepted_by_source_total{source="replay"} 6\nes_mtp_skipped_steps_total 1\n' > "${tmp}/g14_m_after.prom"
	if check_mtp_source_delta_metrics "${tmp}/g14_m_before.prom" "${tmp}/g14_m_after.prom" 1 "prose" >/dev/null; then
		pass "self-test Gate 14b mtp_source_delta GREEN arm (non-zero MTP delta 5/8, replay 4/5)"
	else
		fail "self-test Gate 14b mtp_source_delta GREEN arm unexpectedly failed"
	fi

	# 36. Gate 14b per-source MTP delta RED sabotage arm (0/0 silent zero delta)
	if check_mtp_source_delta_metrics "${tmp}/g14_m_before.prom" "${tmp}/g14_m_before.prom" 1 "prose" >/dev/null; then
		fail "self-test Gate 14b mtp_source_delta RED zero-delta arm failed to reject 0/0"
	else
		pass "self-test Gate 14b mtp_source_delta RED zero-delta arm rejected silent 0/0"
	fi

	# 37. Gate 14b per-source MTP delta RED sabotage arm (missing MTP series)
	printf 'es_draft_proposed_by_source_total{source="replay"} 4\n' > "${tmp}/g14_m_missing.prom"
	if check_mtp_source_delta_metrics "${tmp}/g14_m_missing.prom" "${tmp}/g14_m_after.prom" 1 "code" >/dev/null; then
		fail "self-test Gate 14b mtp_source_delta RED missing-metric arm failed to reject absent series"
	else
		pass "self-test Gate 14b mtp_source_delta RED missing-metric arm rejected absent series"
	fi

	# 38. Gate 14b per-source MTP delta RED sabotage arm (accepted > proposed)
	printf 'es_draft_proposed_by_source_total{source="mtp"} 12\nes_draft_accepted_by_source_total{source="mtp"} 15\nes_draft_proposed_by_source_total{source="replay"} 4\nes_draft_accepted_by_source_total{source="replay"} 2\nes_mtp_skipped_steps_total 1\n' > "${tmp}/g14_m_invalid.prom"
	if check_mtp_source_delta_metrics "${tmp}/g14_m_before.prom" "${tmp}/g14_m_invalid.prom" 1 "code" >/dev/null; then
		fail "self-test Gate 14b mtp_source_delta RED invalid-delta arm failed to reject accepted > proposed"
	else
		pass "self-test Gate 14b mtp_source_delta RED invalid-delta arm rejected accepted > proposed"
	fi

	# 39. Gate 15 clean reasoning/output GREEN arm
	printf '[THINK]Considering two-phase commit protocol steps.[/THINK]\nTwo-phase commit coordinates prepare and commit phases across shards.\n' > "${tmp}/g15_clean.txt"
	if check_prod_matrix_text_file "${tmp}/g15_clean.txt" "clean" >/dev/null; then
		pass "self-test Gate 15 coherence GREEN arm (single [THINK], no repeat loop)"
	else
		fail "self-test Gate 15 coherence GREEN arm unexpectedly failed"
	fi

	# 40. Gate 15 duplicate [THINK] opener RED sabotage arm
	printf '[THINK]First thought.[THINK]Second duplicate opener inside stream.\nFinal answer.\n' > "${tmp}/g15_dup_think.txt"
	if check_prod_matrix_text_file "${tmp}/g15_dup_think.txt" "dup_think" >/dev/null; then
		fail "self-test Gate 15 RED duplicate [THINK] arm failed to detect 2 openers"
	else
		pass "self-test Gate 15 RED duplicate [THINK] arm detected duplicate opener"
	fi

	# 41. Gate 15 duplicate <think> opener RED sabotage arm
	printf '<think>First.<think>Second.</think>\nAnswer.\n' > "${tmp}/g15_dup_xml_think.txt"
	if check_duplicate_think_openers_file "${tmp}/g15_dup_xml_think.txt" >/dev/null; then
		fail "self-test Gate 15 RED duplicate <think> arm failed to detect 2 openers"
	else
		pass "self-test Gate 15 RED duplicate <think> arm detected duplicate opener"
	fi

	# 42. Gate 15 refined repeat-loop thresholds (48ch@3x RED, 16ch@3x GREEN, 24ch@5x RED)
	local p48="The distributed consensus coordinator commits log!"
	printf '%s %s %s\n' "$p48" "$p48" "$p48" > "${tmp}/g15_loop_48x3.txt"
	if check_prod_matrix_text_file "${tmp}/g15_loop_48x3.txt" "loop_48x3" >/dev/null; then
		fail "self-test Gate 15 RED 48ch@3x loop arm failed to detect 3x 48+-char repeat"
	else
		pass "self-test Gate 15 RED 48ch@3x loop arm detected 3x 48+-char repeat"
	fi
	printf 'First discuss the coordinator. Next verify the coordinator. Finally stop the coordinator.\n' > "${tmp}/g15_loop_16x3_ok.txt"
	if check_prod_matrix_text_file "${tmp}/g15_loop_16x3_ok.txt" "loop_16x3_ok" >/dev/null; then
		pass "self-test Gate 15 GREEN 16ch@3x normal noun phrase allowed (no false positive)"
	else
		fail "self-test Gate 15 GREEN 16ch@3x arm falsely flagged normal essay phrase"
	fi
	local p24="one limitation remains! "
	printf '%s%s%s%s%s\n' "$p24" "$p24" "$p24" "$p24" "$p24" > "${tmp}/g15_loop_24x5.txt"
	if check_prod_matrix_text_file "${tmp}/g15_loop_24x5.txt" "loop_24x5" >/dev/null; then
		fail "self-test Gate 15 RED 24ch@5x loop arm failed to detect 5x 24+-char repeat"
	else
		pass "self-test Gate 15 RED 24ch@5x loop arm detected 5x 24+-char repeat"
	fi

	# 42b. Gate 15e <unk> collapse detector GREEN & RED arms
	printf 'This image contains a single <unk> artifact but is mostly red.\n' > "${tmp}/g15_unk_ok.txt"
	if check_unk_collapse_file "${tmp}/g15_unk_ok.txt" >/dev/null \
		&& check_prod_matrix_text_file "${tmp}/g15_unk_ok.txt" "unk_ok" >/dev/null; then
		pass "self-test Gate 15e <unk> collapse GREEN arm (single <unk> allowed)"
	else
		fail "self-test Gate 15e <unk> collapse GREEN arm unexpectedly rejected single <unk>"
	fi
	printf 'Output: <unk><unk><unk>\n' > "${tmp}/g15_unk_bad.txt"
	if check_unk_collapse_file "${tmp}/g15_unk_bad.txt" >/dev/null \
		|| check_prod_matrix_text_file "${tmp}/g15_unk_bad.txt" "unk_bad" >/dev/null; then
		fail "self-test Gate 15e <unk> collapse RED arm failed to reject 3x <unk>"
	else
		pass "self-test Gate 15e <unk> collapse RED arm rejected <unk><unk><unk>"
	fi

	# 43. Gate 15 /v1/responses SSE extraction GREEN & RED arms
	printf 'event: response.reasoning_summary_text.delta\ndata: {"type":"response.reasoning_summary_text.delta","delta":"[THINK]Step 1."}\n\nevent: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Commit ensures atomicity."}\n\nevent: response.output_text.done\ndata: {"type":"response.output_text.done","text":"Commit ensures atomicity."}\n\n' > "${tmp}/g15_sse_ok.txt"
	if extract_responses_sse_text "${tmp}/g15_sse_ok.txt" "${tmp}/g15_sse_ok.out" \
		&& check_prod_matrix_text_file "${tmp}/g15_sse_ok.out" "sse_ok" >/dev/null; then
		pass "self-test Gate 15 SSE extract GREEN arm (clean delta stream, no .done double-count)"
	else
		fail "self-test Gate 15 SSE extract GREEN arm unexpectedly failed"
	fi
	printf 'event: response.reasoning_summary_text.delta\ndata: {"type":"response.reasoning_summary_text.delta","delta":"[THINK]A "}\n\nevent: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"[THINK]B"}\n\n' > "${tmp}/g15_sse_bad.txt"
	if extract_responses_sse_text "${tmp}/g15_sse_bad.txt" "${tmp}/g15_sse_bad.out" \
		&& check_prod_matrix_text_file "${tmp}/g15_sse_bad.out" "sse_bad" >/dev/null; then
		fail "self-test Gate 15 SSE extract RED arm failed to reject duplicate [THINK]"
	else
		pass "self-test Gate 15 SSE extract RED arm detected duplicate [THINK] across deltas"
	fi
	# 43b. Paired reasoning_summary_text.delta + reasoning_text.delta dedup (reproduces Gate 15b)
	cat > "${tmp}/g15_sse_paired_ok.txt" <<'EOF'
event: response.reasoning_summary_text.delta
data: {"type":"response.reasoning_summary_text.delta","delta":"[THINK]Case A. If coordinator fails af"}

event: response.reasoning_text.delta
data: {"type":"response.reasoning_text.delta","delta":"[THINK]Case A. If coordinator fails af"}

event: response.reasoning_summary_text.delta
data: {"type":"response.reasoning_summary_text.delta","delta":"ter commit. Case B. If coordinator fails af"}

event: response.reasoning_text.delta
data: {"type":"response.reasoning_text.delta","delta":"ter commit. Case B. If coordinator fails af"}

event: response.reasoning_summary_text.delta
data: {"type":"response.reasoning_summary_text.delta","delta":"ter prepare. Case C. If coordinator fails af"}

event: response.reasoning_text.delta
data: {"type":"response.reasoning_text.delta","delta":"ter prepare. Case C. If coordinator fails af"}

event: response.output_text.delta
data: {"type":"response.output_text.delta","delta":"ter vote, shards block."}
EOF
	if extract_responses_sse_text "${tmp}/g15_sse_paired_ok.txt" "${tmp}/g15_sse_paired_ok.out" \
		&& check_prod_matrix_text_file "${tmp}/g15_sse_paired_ok.out" "sse_paired_ok" >/dev/null \
		&& [[ "$(grep -o 'If coordinator fails af' "${tmp}/g15_sse_paired_ok.out" | wc -l)" -eq 3 ]]; then
		pass "self-test Gate 15 SSE paired reasoning GREEN arm deduplicated 3x phrase and single [THINK]"
	else
		fail "self-test Gate 15 SSE paired reasoning GREEN arm failed"
	fi
	printf 'event: response.reasoning_text.delta\ndata: {"type":"response.reasoning_text.delta","delta":"Only raw reasoning. "}\n\nevent: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Done."}\n\n' > "${tmp}/g15_sse_rtext_only.txt"
	if extract_responses_sse_text "${tmp}/g15_sse_rtext_only.txt" "${tmp}/g15_sse_rtext_only.out" \
		&& [[ "$(cat "${tmp}/g15_sse_rtext_only.out")" == "Only raw reasoning. Done." ]]; then
		pass "self-test Gate 15 SSE reasoning_text-only fallback GREEN arm"
	else
		fail "self-test Gate 15 SSE reasoning_text-only fallback GREEN arm failed"
	fi
	: > "${tmp}/g15_sse_paired_loop.txt"
	for _i in 1 2 3 4 5; do
		printf 'event: response.reasoning_summary_text.delta\ndata: {"type":"response.reasoning_summary_text.delta","delta":" If coordinator fails af"}\n\nevent: response.reasoning_text.delta\ndata: {"type":"response.reasoning_text.delta","delta":" If coordinator fails af"}\n\n' >> "${tmp}/g15_sse_paired_loop.txt"
	done
	if extract_responses_sse_text "${tmp}/g15_sse_paired_loop.txt" "${tmp}/g15_sse_paired_loop.out" \
		&& check_prod_matrix_text_file "${tmp}/g15_sse_paired_loop.out" "sse_paired_loop" >/dev/null; then
		fail "self-test Gate 15 SSE paired 5x loop RED arm failed to reject genuine 5x repeat"
	else
		pass "self-test Gate 15 SSE paired 5x loop RED arm rejected genuine 5x repeat"
	fi

	# 44. Gate 15 /health + /metrics alarm GREEN arm
	printf '{"status":"ok","eager_fallback":false,"wiring_alarms_total":0,"wiring_alarms":[]}\n' > "${tmp}/g15_h_ok.json"
	printf 'es_mtp_desync_skips_total 0\nes_wiring_alarms_total 0\nes_faulted_jobs_total 0\n' > "${tmp}/g15_m_ok.prom"
	if check_prod_matrix_health_and_metrics "${tmp}/g15_h_ok.json" "${tmp}/g15_m_ok.prom" >/dev/null; then
		pass "self-test Gate 15 alarms GREEN arm (desync=0, alarms=0, faults=0, eager_fallback=false)"
	else
		fail "self-test Gate 15 alarms GREEN arm unexpectedly failed"
	fi

	# 45. Gate 15 es_mtp_desync_skips_total 1 RED sabotage arm
	printf 'es_mtp_desync_skips_total 1\nes_wiring_alarms_total 0\nes_faulted_jobs_total 0\n' > "${tmp}/g15_m_desync.prom"
	if check_prod_matrix_health_and_metrics "${tmp}/g15_h_ok.json" "${tmp}/g15_m_desync.prom" >/dev/null; then
		fail "self-test Gate 15 RED mtp_desync arm failed to reject es_mtp_desync_skips_total=1"
	else
		pass "self-test Gate 15 RED mtp_desync arm rejected es_mtp_desync_skips_total=1"
	fi

	# 46. Gate 15 es_wiring_alarms_total 1 RED sabotage arm
	printf 'es_mtp_desync_skips_total 0\nes_wiring_alarms_total 1\nes_faulted_jobs_total 0\n' > "${tmp}/g15_m_alarm.prom"
	if check_prod_matrix_health_and_metrics "${tmp}/g15_h_ok.json" "${tmp}/g15_m_alarm.prom" >/dev/null; then
		fail "self-test Gate 15 RED wiring_alarms arm failed to reject es_wiring_alarms_total=1"
	else
		pass "self-test Gate 15 RED wiring_alarms arm rejected es_wiring_alarms_total=1"
	fi

	# 47. Gate 15 es_faulted_jobs_total 1 RED sabotage arm
	printf 'es_mtp_desync_skips_total 0\nes_wiring_alarms_total 0\nes_faulted_jobs_total 1\n' > "${tmp}/g15_m_fault.prom"
	if check_prod_matrix_health_and_metrics "${tmp}/g15_h_ok.json" "${tmp}/g15_m_fault.prom" >/dev/null; then
		fail "self-test Gate 15 RED faulted_jobs arm failed to reject es_faulted_jobs_total=1"
	else
		pass "self-test Gate 15 RED faulted_jobs arm rejected es_faulted_jobs_total=1"
	fi

	# 48. Gate 15 eager_fallback: true RED sabotage arm
	printf '{"status":"ok","eager_fallback":true,"wiring_alarms_total":0,"wiring_alarms":[]}\n' > "${tmp}/g15_h_eager.json"
	if check_prod_matrix_health_and_metrics "${tmp}/g15_h_eager.json" "${tmp}/g15_m_ok.prom" >/dev/null; then
		fail "self-test Gate 15 RED eager_fallback arm failed to reject eager_fallback=true"
	else
		pass "self-test Gate 15 RED eager_fallback arm rejected eager_fallback=true"
	fi

	# 49. Gate 11/12 MTP-hybrid delta oracle GREEN & RED arms (allows cumulative ngram > 0)
	printf 'es_draft_proposed_by_source_total{source="mtp"} 10\nes_draft_accepted_by_source_total{source="mtp"} 7\nes_draft_proposed_by_source_total{source="ngram"} 5\nes_draft_accepted_by_source_total{source="ngram"} 2\nes_dflash_lm32k_active 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_hyb_before.prom"
	printf 'es_draft_proposed_by_source_total{source="mtp"} 18\nes_draft_accepted_by_source_total{source="mtp"} 12\nes_draft_proposed_by_source_total{source="ngram"} 5\nes_draft_accepted_by_source_total{source="ngram"} 2\nes_dflash_lm32k_active 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_hyb_after.prom"
	if check_hybrid_health_delta_metrics "${tmp}/g11_hyb_before.prom" "${tmp}/g11_hyb_after.prom" 1 >/dev/null; then
		pass "self-test Gate 11/12 hybrid_delta GREEN arm (non-zero delta, cumulative ngram > 0 allowed)"
	else
		fail "self-test Gate 11/12 hybrid_delta GREEN arm unexpectedly failed"
	fi
	if check_hybrid_health_delta_metrics "${tmp}/g11_hyb_before.prom" "${tmp}/g11_hyb_before.prom" 1 >/dev/null; then
		fail "self-test Gate 11/12 hybrid_delta RED zero-delta arm failed to reject 0/0"
	else
		pass "self-test Gate 11/12 hybrid_delta RED zero-delta arm rejected 0/0"
	fi
	printf 'es_draft_proposed_by_source_total{source="mtp"} 18\nes_draft_accepted_by_source_total{source="mtp"} 12\nes_dflash_lm32k_active 0\nes_faulted_jobs_total 1\n' > "${tmp}/g11_hyb_fault.prom"
	if check_hybrid_health_delta_metrics "${tmp}/g11_hyb_before.prom" "${tmp}/g11_hyb_fault.prom" 1 >/dev/null; then
		fail "self-test Gate 11/12 hybrid_delta RED fault arm failed to reject faults=1"
	else
		pass "self-test Gate 11/12 hybrid_delta RED fault arm rejected es_faulted_jobs_total=1"
	fi

	# 50. Gate 11 DFlash delta oracle GREEN & RED arms (ignores stale lifetime es_draft_accept_rate)
	printf 'es_draft_accepted_total 100\nes_draft_proposed_total 150\nes_draft_accept_rate 0.6667\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_df_before.prom"
	printf 'es_draft_accepted_total 112\nes_draft_proposed_total 170\nes_draft_accept_rate 0.6588\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_df_after_ok.prom"
	if check_dflash_health_delta_metrics "${tmp}/g11_df_before.prom" "${tmp}/g11_df_after_ok.prom" "0.40" >/dev/null; then
		pass "self-test Gate 11 dflash_delta GREEN arm (delta 12/20 = 0.60 >= 0.40)"
	else
		fail "self-test Gate 11 dflash_delta GREEN arm unexpectedly failed"
	fi
	printf 'es_draft_accepted_total 101\nes_draft_proposed_total 170\nes_draft_accept_rate 0.5941\nes_dflash_lm32k_active 0\nes_draft_proposed_by_source_total{source="ngram"} 0\nes_faulted_jobs_total 0\n' > "${tmp}/g11_df_after_low.prom"
	if check_dflash_health_delta_metrics "${tmp}/g11_df_before.prom" "${tmp}/g11_df_after_low.prom" "0.40" >/dev/null; then
		fail "self-test Gate 11 dflash_delta RED arm failed to reject low delta (1/20=0.05) despite lifetime 0.59"
	else
		pass "self-test Gate 11 dflash_delta RED arm rejected low delta (1/20=0.05) despite lifetime 0.59"
	fi
	if check_dflash_health_delta_metrics "${tmp}/g11_df_before.prom" "${tmp}/g11_df_before.prom" "0.40" >/dev/null; then
		fail "self-test Gate 11 dflash_delta RED zero-delta arm failed to reject 0/0"
	else
		pass "self-test Gate 11 dflash_delta RED zero-delta arm rejected 0/0"
	fi

	# 51. Receipt emission per mode: only ALL mode binds latest_e2e_receipt.json.
	# Subset modes (including --prod-matrix, invoked by promote_prod.sh after the
	# swap) MUST write distinct receipts and never delete/overwrite the all-mode
	# receipt that review_receipt_gate.sh binds.
	local rcpt_repo="${tmp}/receipt_repo"
	local all_receipt="" all_sha="" prod_receipt="" mode_pair="" mode_name="" mode_file="" receipt_ok=0
	mkdir -p "${rcpt_repo}/src"
	printf 'fn main() {}\n' > "${rcpt_repo}/src/main.v"
	all_receipt="${rcpt_repo}/.reviews/latest_e2e_receipt.json"
	if write_e2e_receipt "${rcpt_repo}" all GREEN 15 0 0 >/dev/null 2>&1 && [[ -f "${all_receipt}" ]]; then
		pass "self-test e2e receipt all-mode emitted at latest_e2e_receipt.json"
	else
		fail "self-test e2e receipt all-mode emission failed"
	fi
	local sha_rc=0
	all_sha="$(sha256sum "${all_receipt}" 2>/dev/null | awk '{print $1}')" || sha_rc=$?
	if [[ "${sha_rc}" -ge 2 ]]; then fail "self-test sha256sum failed rc=${sha_rc} on ${all_receipt}"; fi
	if jq -e '.script == "scripts/e2e_verify.sh" and .mode == "all" and .verdict == "GREEN" and .pass_count == 15 and .fail_count == 0 and .skip_count == 0 and (.source_tree_sha256 | test("^[0-9a-f]{64}$")) and (.timestamp_unix | type == "number") and (.timestamp_utc | type == "string")' "${all_receipt}" >/dev/null 2>&1; then
		pass "self-test e2e receipt all-mode field names/contract"
	else
		fail "self-test e2e receipt all-mode field names/contract"
	fi
	prod_receipt="${rcpt_repo}/.reviews/latest_e2e_prod_matrix_receipt.json"
	if write_e2e_receipt "${rcpt_repo}" prod_matrix GREEN 2 0 0 >/dev/null 2>&1; then
		pass "self-test e2e receipt prod_matrix mode emitted distinct receipt"
	else
		fail "self-test e2e receipt prod_matrix mode emission failed"
	fi
	if [[ -f "${prod_receipt}" && -f "${all_receipt}" ]] \
		&& jq -e '.script == "scripts/e2e_verify.sh" and .mode == "prod_matrix" and .verdict == "GREEN" and .pass_count == 2 and .fail_count == 0 and .skip_count == 0' "${prod_receipt}" >/dev/null 2>&1 \
		&& [[ "$(sha256sum "${all_receipt}" | awk '{print $1}')" == "${all_sha}" ]]; then
		pass "self-test e2e prod_matrix receipt is distinct and leaves all-mode receipt byte-identical"
	else
		fail "self-test e2e prod_matrix receipt shadowed/changed all-mode receipt"
	fi
	for mode_pair in "overlap:latest_e2e_overlap_receipt.json" "repeat:latest_e2e_repeat_receipt.json"; do
		mode_name="${mode_pair%%:*}"
		mode_file="${mode_pair#*:}"
		receipt_ok=0
		if write_e2e_receipt "${rcpt_repo}" "${mode_name}" GREEN 1 0 0 >/dev/null 2>&1 \
			&& [[ -f "${rcpt_repo}/.reviews/${mode_file}" ]] \
			&& jq -e --arg m "${mode_name}" '.mode == $m and .verdict == "GREEN" and .pass_count == 1' "${rcpt_repo}/.reviews/${mode_file}" >/dev/null 2>&1 \
			&& [[ "$(sha256sum "${all_receipt}" | awk '{print $1}')" == "${all_sha}" ]]; then
			receipt_ok=1
		fi
		if [[ "${receipt_ok}" -eq 1 ]]; then
			pass "self-test e2e ${mode_name} receipt is distinct (${mode_file}) and leaves all-mode receipt intact"
		else
			fail "self-test e2e ${mode_name} receipt isolation contract failed"
		fi
	done
	if write_e2e_receipt "${rcpt_repo}" bogus_mode GREEN 1 0 0 >/dev/null 2>&1; then
		fail "self-test e2e unsupported receipt mode failed to reject"
	else
		pass "self-test e2e unsupported receipt mode rejected fail-closed"
	fi

	# 52. Gate 15e strict /health vision capability parser GREEN & fail-closed RED arms
	local vcase_file="${tmp}/g15e_health.json" v_got=""
	local v_ok=1
	for vpair in \
		'{"capabilities":["chat","vision"]}|true' \
		'{"capabilities":["chat"]}|false' \
		'{}|false' \
		'{"capabilities":null}|false' \
		'{bad-json|invalid' \
		'|invalid' \
		'[]|invalid' \
		'{"capabilities":{"vision":true}}|invalid' \
		'{"capabilities":123}|invalid' \
		'{"capabilities":"no_vision"}|invalid'; do
		printf '%s' "${vpair%%|*}" > "${vcase_file}"
		v_got="$(parse_health_has_vision "${vcase_file}")"
		if [[ "${v_got}" != "${vpair#*|}" ]]; then
			fail "self-test Gate 15e parse_health_has_vision expected '${vpair#*|}' got '${v_got}' for '${vpair%%|*}'"
			v_ok=0
		fi
	done
	if (( v_ok == 1 )); then
		pass "self-test Gate 15e parse_health_has_vision strict object/array/error checks"
	fi

	printf '=== e2e_verify.sh self-test summary: PASS=%d FAIL=%d ===\n' "$PASS_CNT" "$FAIL_CNT"
	(( FAIL_CNT == 0 ))
}
