# Hash-bound receipt filename mapping and atomic writer for e2e_verify.sh.
# Sourced by scripts/e2e_verify.sh (do not execute directly).

# ONLY full mode ("all") is the hash-bound live behavioral receipt consumed by
# review_receipt_gate.sh; subset modes write distinct receipts so they can never
# delete or overwrite the bound all-mode receipt.
e2e_receipt_filename_for_mode() {
	local mode="$1"
	case "${mode}" in
		all) printf 'latest_e2e_receipt.json\n' ;;
		prod_matrix) printf 'latest_e2e_prod_matrix_receipt.json\n' ;;
		overlap) printf 'latest_e2e_overlap_receipt.json\n' ;;
		repeat) printf 'latest_e2e_repeat_receipt.json\n' ;;
		*) return 1 ;;
	esac
}

write_e2e_receipt() {
	local repo_root="$1" mode="$2" verdict="$3" pass_count="$4" skip_count="$5" fail_count="$6" tree_hash_override="${7:-}"
	local receipt_name="" receipt_path="" tmp_path="" hash_script="" tree_hash="" now_unix="" now_utc=""
	if ! receipt_name="$(e2e_receipt_filename_for_mode "${mode}")"; then
		echo "[e2e_verify] FAIL: unsupported mode '${mode}' for e2e receipt emission" >&2
		return 1
	fi
	if [[ -n "${tree_hash_override}" ]]; then
		tree_hash="${tree_hash_override}"
	else
		hash_script="${E2E_SCRIPT_DIR}/gates/release_integrity/review_receipt_gate.sh"
		if [[ ! -f "${hash_script}" ]]; then
			echo "[e2e_verify] FAIL: missing ${hash_script}; cannot emit hash-bound e2e receipt" >&2
			return 1
		fi
		if ! tree_hash="$(bash "${hash_script}" --hash --repo "${repo_root}")"; then
			echo "[e2e_verify] FAIL: review_receipt_gate.sh --hash failed; refusing to emit unbound e2e receipt" >&2
			return 1
		fi
	fi
	if [[ ! "${tree_hash}" =~ ^[0-9a-f]{64}$ ]]; then
		echo "[e2e_verify] FAIL: invalid source tree hash '${tree_hash}'" >&2
		return 1
	fi
	now_unix="$(date +%s)"
	now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	mkdir -p "${repo_root}/.reviews"
	receipt_path="${repo_root}/.reviews/${receipt_name}"
	tmp_path="${receipt_path}.tmp.$$"
	if ! jq -n \
		--arg source_tree_sha256 "${tree_hash}" \
		--arg script "scripts/e2e_verify.sh" \
		--arg mode "${mode}" \
		--arg verdict "${verdict}" \
		--argjson pass_count "${pass_count}" \
		--argjson fail_count "${fail_count}" \
		--argjson skip_count "${skip_count}" \
		--argjson timestamp_unix "${now_unix}" \
		--arg timestamp_utc "${now_utc}" \
		'{source_tree_sha256:$source_tree_sha256,script:$script,mode:$mode,verdict:$verdict,pass_count:$pass_count,fail_count:$fail_count,skip_count:$skip_count,timestamp_unix:$timestamp_unix,timestamp_utc:$timestamp_utc}' \
		> "${tmp_path}"; then
		rm -f "${tmp_path}"
		echo "[e2e_verify] FAIL: jq failed writing ${receipt_path}" >&2
		return 1
	fi
	chmod 644 "${tmp_path}"
	mv -f "${tmp_path}" "${receipt_path}"
	printf '[e2e_verify] wrote %s (verdict=%s mode=%s pass=%d skip=%d fail=%d sha256=%s)\n' \
		"${receipt_path}" "${verdict}" "${mode}" "${pass_count}" "${skip_count}" "${fail_count}" "${tree_hash:0:12}"
}
