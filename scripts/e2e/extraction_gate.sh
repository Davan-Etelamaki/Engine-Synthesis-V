# Pure bash/jq/awk oracle, Gate 18 live verifier, and offline self-test for /v1/extraction.
# Sourced by scripts/e2e_verify.sh (do not execute directly).
# Emits allowlisted structured codes only (zero raw prompt/response payload logged).

extract_allowlisted_error_code() {
	local resp_file="$1"
	local err_code=""
	err_code="$(jq -r '(.error.code // .error_code // "unknown") | tostring' "${resp_file}" 2>/dev/null)" || err_code="non_json"
	case "${err_code}" in
		extraction_truncated|invalid_model_output|invalid_request|unsupported_model|overloaded|llm_backend_unavailable|internal_error|callback_unwired|method_not_allowed|non_json) ;;
		*) err_code="other" ;;
	esac
	printf '%s\n' "${err_code}"
}

check_extraction_response() {
	local resp_file="$1"
	if [[ ! -s "${resp_file}" ]]; then
		printf 'EMPTY_BODY\n'
		return 1
	fi
	local has_non_ws=""
	has_non_ws="$(awk '/[^[:space:]]/ { print "1"; exit }' "${resp_file}")" || {
		printf 'INVALID_JSON\n'
		return 1
	}
	if [[ "${has_non_ws}" != "1" ]]; then
		printf 'EMPTY_BODY\n'
		return 1
	fi
	local verdict=""
	local jq_rc=0
	verdict="$(jq -r '
		if type != "object" or (.fields | type) != "object" then
			"MISSING_FIELDS"
		elif (.fields.order_id | type) != "string" or ((.fields.order_id | test("(^|[^0-9])77([^0-9]|$)")) | not) then
			"BAD_ORDER_ID"
		elif (.fields.amount | type) != "number" or ((.fields.amount | isfinite) | not) then
			"BAD_AMOUNT"
		else
			"OK\t\(.fields.amount | tostring)"
		end
	' "${resp_file}" 2>/dev/null)" || jq_rc=$?
	if (( jq_rc != 0 )); then
		printf 'INVALID_JSON\n'
		return 1
	fi
	if [[ -z "${verdict}" ]]; then
		printf 'EMPTY_BODY\n'
		return 1
	fi
	if [[ "${verdict}" != OK$'\t'* ]]; then
		printf '%s\n' "${verdict}"
		return 1
	fi
	local amt_val="${verdict#OK$'\t'}"
	local amt_ok=""
	local awk_rc=0
	amt_ok="$(awk -v a="${amt_val}" 'BEGIN { d = a - 19.99; if (d < 0) d = -d; print (d <= 0.010001 ? "OK" : "BAD") }')" || awk_rc=$?
	if (( awk_rc != 0 )) || [[ "${amt_ok}" != "OK" ]]; then
		printf 'AMOUNT_MISMATCH\n'
		return 1
	fi
	printf 'OK\n'
	return 0
}

gate_extraction_smoke() {
	local req_file="${TMP_DIR}/gate18_extraction_req.json"
	local resp_file="${TMP_DIR}/gate18_extraction_resp.json"
	if ! jq -n --arg model "${MODEL_NAME}" \
		'{model:$model,state:"Invoice for Order 77, total amount due is 19.99 USD.",fields:{order_id:{type:"text"},amount:{type:"number",decimals:2}}}' \
		> "${req_file}"; then
		fail "Gate 18: extraction_smoke (jq_build_failed)"
		return
	fi
	local http_code="000"
	local curl_rc=0
	http_code="$(curl -sS --max-time "${CURL_TIMEOUT}" -o "${resp_file}" -w '%{http_code}' \
		-H 'Content-Type: application/json' "${AUTH_ARGS[@]}" \
		-X POST --data-binary "@${req_file}" "${BASE_URL}/v1/extraction")" || curl_rc=$?
	if (( curl_rc != 0 )); then
		fail "Gate 18: extraction_smoke (curl_rc=${curl_rc})"
		return
	fi
	if [[ "${http_code}" != "200" ]]; then
		local err_code=""
		err_code="$(extract_allowlisted_error_code "${resp_file}")"
		fail "Gate 18: extraction_smoke (http=${http_code} code=${err_code})"
		return
	fi
	local verdict=""
	if ! verdict="$(check_extraction_response "${resp_file}")"; then
		fail "Gate 18: extraction_smoke (reason=${verdict})"
		return
	fi
	pass "Gate 18: /v1/extraction smoke (http=200 order_id_matched=true amount_matched=true)"
}

run_extraction_self_test() {
	local st_dir=""
	st_dir="$(mktemp -d /tmp/esv_ext_st_XXXXXX)"
	local st_fail=0
	local out=""
	local rc=0

	printf '%s\n' '{"fields":{"order_id":"ORD-77","amount":19.99}}' > "${st_dir}/ok.json"
	rc=0; out="$(check_extraction_response "${st_dir}/ok.json")" || rc=$?
	if (( rc != 0 )) || [[ "${out}" != "OK" ]]; then
		echo "[SELF-TEST FAIL] extraction valid 200 (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"fields":{"order_id":"77","amount":19.98}}' > "${st_dir}/ok_tol.json"
	rc=0; out="$(check_extraction_response "${st_dir}/ok_tol.json")" || rc=$?
	if (( rc != 0 )) || [[ "${out}" != "OK" ]]; then
		echo "[SELF-TEST FAIL] extraction boundary tol 19.98 (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"error":{"code":"extraction_truncated","message":"limit"}}' > "${st_dir}/err_trunc.json"
	out="$(extract_allowlisted_error_code "${st_dir}/err_trunc.json")"
	if [[ "${out}" != "extraction_truncated" ]]; then
		echo "[SELF-TEST FAIL] extraction allowlisted error code (out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"error":{"code":"raw_secret_leak"}}' > "${st_dir}/err_unk.json"
	out="$(extract_allowlisted_error_code "${st_dir}/err_unk.json")"
	if [[ "${out}" != "other" ]]; then
		echo "[SELF-TEST FAIL] extraction unknown error code (out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"fields":{"order_id":"77","amount":1e999}}' > "${st_dir}/bad_inf.json"
	rc=0; out="$(check_extraction_response "${st_dir}/bad_inf.json")" || rc=$?
	if (( rc == 0 )) || [[ "${out}" != "BAD_AMOUNT" && "${out}" != "INVALID_JSON" ]]; then
		echo "[SELF-TEST FAIL] extraction 1e999 amount (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"fields":{"order_id":"77","amount":"19.99"}}' > "${st_dir}/bad_str.json"
	rc=0; out="$(check_extraction_response "${st_dir}/bad_str.json")" || rc=$?
	if (( rc == 0 )) || [[ "${out}" != "BAD_AMOUNT" ]]; then
		echo "[SELF-TEST FAIL] extraction string amount (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"fields":{"order_id":"77","amount":20.02}}' > "${st_dir}/bad_amt.json"
	rc=0; out="$(check_extraction_response "${st_dir}/bad_amt.json")" || rc=$?
	if (( rc == 0 )) || [[ "${out}" != "AMOUNT_MISMATCH" ]]; then
		echo "[SELF-TEST FAIL] extraction wrong amount (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	printf '%s\n' '{"fields":{"order_id":"1779","amount":19.99}}' > "${st_dir}/bad_oid.json"
	rc=0; out="$(check_extraction_response "${st_dir}/bad_oid.json")" || rc=$?
	if (( rc == 0 )) || [[ "${out}" != "BAD_ORDER_ID" ]]; then
		echo "[SELF-TEST FAIL] extraction 1779 order_id (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	: > "${st_dir}/empty.json"
	rc=0; out="$(check_extraction_response "${st_dir}/empty.json")" || rc=$?
	if (( rc == 0 )) || [[ "${out}" != "EMPTY_BODY" ]]; then
		echo "[SELF-TEST FAIL] extraction empty body (rc=${rc} out=${out})" >&2
		st_fail=1
	fi

	# Verify gate_extraction_smoke never aborts under set -euo pipefail on failure paths.
	local sub_rc=0
	(
		set -euo pipefail
		TMP_DIR="${st_dir}"
		PASS_CNT=0
		FAIL_CNT=0
		curl() {
			local out_f=""
			while [[ $# -gt 0 ]]; do
				if [[ "$1" == "-o" ]]; then
					out_f="$2"
					shift 2
				else
					shift
				fi
			done
			cp "${MOCK_RESP}" "${out_f}"
			printf '%s' "${MOCK_CODE}"
		}
		MOCK_CODE="200" MOCK_RESP="${st_dir}/ok.json" gate_extraction_smoke
		MOCK_CODE="502" MOCK_RESP="${st_dir}/err_trunc.json" gate_extraction_smoke
		MOCK_CODE="200" MOCK_RESP="${st_dir}/empty.json" gate_extraction_smoke
		MOCK_CODE="200" MOCK_RESP="${st_dir}/bad_oid.json" gate_extraction_smoke
		MOCK_CODE="200" MOCK_RESP="${st_dir}/bad_amt.json" gate_extraction_smoke
		(( PASS_CNT == 1 && FAIL_CNT == 4 ))
	) >/dev/null 2>&1 || sub_rc=$?
	if (( sub_rc != 0 )); then
		echo "[SELF-TEST FAIL] gate_extraction_smoke aborted or miscounted under set -euo pipefail" >&2
		st_fail=1
	fi

	rm -rf "${st_dir}"
	if (( st_fail == 0 )); then
		echo "[SELF-TEST PASS] extraction_gate (valid/tol/allowlist/1e999/str/wrong_amt/1779/empty/no_abort)"
		return 0
	fi
	return 1
}
