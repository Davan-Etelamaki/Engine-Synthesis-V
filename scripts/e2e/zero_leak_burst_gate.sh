# Pure bash/curl/jq/awk Gate 17 (zero_leak_burst) verifier and offline self-test.
# Sourced by scripts/e2e_verify.sh (do not execute directly).
set -o pipefail

ZLB_ACTIVE_PIDS=()

cleanup_zero_leak_burst_pids() {
	local pid=""
	for pid in "${ZLB_ACTIVE_PIDS[@]:-}"; do
		[[ -n "${pid}" ]] || continue
		if command -v pkill >/dev/null 2>&1; then
			pkill -TERM -P "${pid}" 2>/dev/null || true
		fi
		if kill -0 "${pid}" 2>/dev/null; then
			kill -TERM "${pid}" 2>/dev/null || true
		fi
		wait "${pid}" 2>/dev/null || true
	done
	ZLB_ACTIVE_PIDS=()
}

# Normalizes curl double-000 exit output ("000000" -> "000").
normalize_http_code() {
	local c="${1:-000}"
	if [[ "${c}" == "000000" ]]; then
		printf '000\n'
		return 0
	fi
	printf '%s\n' "${c}"
}

# Extracts and sums finite non-negative Prometheus gauge/counter value(s) strictly
# from sample value field ($2 after optional {labels}), ignoring optional timestamp ($3).
# Rejects NaN, Inf, negative values, garbage tokens, overflow, and extra fields.
extract_prom_metric_value() {
	local metrics_file="$1" metric_name="$2"
	local out="" rc=0
	out="$(awk -v m="${metric_name}" '
		function is_valid_nonneg_finite(s,    x) {
			if (s !~ /^\+?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$/) return 0
			x = s + 0.0
			return (x == x && (x - x) == 0.0 && x >= 0.0 && x <= 1e308)
		}
		/^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
		{
			line = $0
			sub(/^[[:space:]]+/, "", line)
			sub(/[[:space:]]+$/, "", line)
			# Split metric token (with optional {labels}) from value + optional int timestamp.
			if (substr(line, 1, length(m)) != m) next
			rest = substr(line, length(m) + 1)
			if (substr(rest, 1, 1) == "{") {
				close_idx = index(rest, "}")
				if (close_idx == 0) { bad = "INVALID"; exit 1 }
				rest = substr(rest, close_idx + 1)
			}
			if (substr(rest, 1, 1) != " " && substr(rest, 1, 1) != "\t") next
			sub(/^[[:space:]]+/, "", rest)
			nf = split(rest, parts, /[[:space:]]+/)
			if (nf < 1 || nf > 2) { bad = "INVALID"; exit 1 }
			val_s = parts[1]
			if (nf == 2 && parts[2] !~ /^[0-9]+$/) { bad = "INVALID"; exit 1 }
			if (val_s ~ /^[-+]?([nN][aA][nN]|[iI][nN][fF]([iI][nN][iI][tT][yY])?)$/) { bad = "NONFINITE"; exit 1 }
			if (val_s !~ /^\+?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$/) { bad = "INVALID"; exit 1 }
			v = val_s + 0.0
			if (v != v || (v - v) != 0.0 || v > 1e308 || v < -1e308 || !is_valid_nonneg_finite(val_s)) { bad = "NONFINITE"; exit 1 }
			seen = 1
			sum += v
			if (sum != sum || (sum - sum) != 0.0 || sum > 1e308 || sum < 0.0) { bad = "NONFINITE"; exit 1 }
		}
		END {
			if (bad != "") { print bad; exit 1 }
			if (!seen) { print "MISSING"; exit 1 }
			printf "%.0f\n", sum
		}
	' "${metrics_file}")" || rc=$?
	if (( rc != 0 )); then
		case "${out}" in
			MISSING|NONFINITE|INVALID) printf '%s\n' "${out}" ;;
			*) printf 'INVALID\n' ;;
		esac
		return 1
	fi
	if [[ -z "${out}" || ! "${out}" =~ ^[0-9]+$ ]]; then
		printf 'INVALID\n'
		return 1
	fi
	printf '%s\n' "${out}"
}

_zlb_read_metric_or_code() {
	local file="$1" name="$2" label="$3" val=""
	if val="$(extract_prom_metric_value "${file}" "${name}")"; then
		printf '%s\n' "${val}"
		return 0
	fi
	printf '%s_%s\n' "${val}" "${label}"
	return 1
}

parse_cgroup_high_bytes_strict() {
	local health_file="$1" out="" jq_rc=0
	out="$(jq -r '
		if (type != "object") then "INVALID"
		elif (has("hardware") | not) or (.hardware == null) then "0"
		elif (.hardware | type) != "object" then "INVALID"
		elif (.hardware | has("cgroup_high_bytes") | not) or (.hardware.cgroup_high_bytes == null) then "0"
		elif (.hardware.cgroup_high_bytes | type) != "number" then "INVALID"
		elif (.hardware.cgroup_high_bytes | isfinite) | not then "INVALID"
		elif (.hardware.cgroup_high_bytes < 0) then "INVALID"
		elif (.hardware.cgroup_high_bytes != (.hardware.cgroup_high_bytes | floor)) then "INVALID"
		else (.hardware.cgroup_high_bytes | floor | tostring)
		end
	' "${health_file}" 2>/dev/null)" || jq_rc=$?
	if (( jq_rc != 0 )) || [[ ! "${out}" =~ ^[0-9]+$ ]]; then
		printf 'INVALID\n'
		return 1
	fi
	printf '%s\n' "${out}"
}

check_zero_leak_burst_metrics_and_rss() {
	local before_prom="$1" after_prom="$2" cgroup_high="$3" aux_mismatch_count="$4"
	local rss_b="" rss_a="" gc_h_b="" gc_h_a="" gc_f_b="" gc_f_a="" faults="" alarms=""
	rss_b="$(_zlb_read_metric_or_code "${before_prom}" "es_rss_anon_bytes" "RSS_ANON_BEFORE")" || { printf '%s\n' "${rss_b}"; return 1; }
	rss_a="$(_zlb_read_metric_or_code "${after_prom}" "es_rss_anon_bytes" "RSS_ANON_AFTER")" || { printf '%s\n' "${rss_a}"; return 1; }
	gc_h_b="$(_zlb_read_metric_or_code "${before_prom}" "es_gc_heap_bytes" "GC_HEAP_BEFORE")" || { printf '%s\n' "${gc_h_b}"; return 1; }
	gc_h_a="$(_zlb_read_metric_or_code "${after_prom}" "es_gc_heap_bytes" "GC_HEAP_AFTER")" || { printf '%s\n' "${gc_h_a}"; return 1; }
	gc_f_b="$(_zlb_read_metric_or_code "${before_prom}" "es_gc_free_bytes" "GC_FREE_BEFORE")" || { printf '%s\n' "${gc_f_b}"; return 1; }
	gc_f_a="$(_zlb_read_metric_or_code "${after_prom}" "es_gc_free_bytes" "GC_FREE_AFTER")" || { printf '%s\n' "${gc_f_a}"; return 1; }
	faults="$(_zlb_read_metric_or_code "${after_prom}" "es_faulted_jobs_total" "FAULTS_AFTER")" || { printf '%s\n' "${faults}"; return 1; }
	alarms="$(_zlb_read_metric_or_code "${after_prom}" "es_wiring_alarms_total" "ALARMS_AFTER")" || { printf '%s\n' "${alarms}"; return 1; }
	if [[ "${rss_b}" == "0" ]]; then
		printf 'ZERO_RSS_ANON_BEFORE\n'
		return 1
	fi
	if [[ "${rss_a}" == "0" ]]; then
		printf 'ZERO_RSS_ANON_AFTER\n'
		return 1
	fi
	if [[ ! "${cgroup_high}" =~ ^[0-9]+$ ]]; then
		printf 'INVALID_CGROUP_HIGH:%s\n' "${cgroup_high}"
		return 1
	fi
	if [[ ! "${aux_mismatch_count}" =~ ^[0-9]+$ ]]; then
		printf 'INVALID_AUX_COUNT:%s\n' "${aux_mismatch_count}"
		return 1
	fi
	if [[ "${faults}" != "0" ]]; then
		printf 'NONZERO_FAULTS:%s\n' "${faults}"
		return 1
	fi
	if [[ "${alarms}" != "0" ]]; then
		printf 'NONZERO_ALARMS:%s\n' "${alarms}"
		return 1
	fi
	if [[ "${aux_mismatch_count}" != "0" ]]; then
		printf 'AUX_RESIZE_MISMATCH:%s\n' "${aux_mismatch_count}"
		return 1
	fi
	local rss_check=""
	rss_check="$(awk -v rb="${rss_b}" -v ra="${rss_a}" -v cg="${cgroup_high}" 'BEGIN {
		limit = (cg > 0) ? (cg * 0.80) : (rb + 3221225472.0)
		mode = (cg > 0) ? "cgroup80" : "base_plus_3gib"
		if (ra > limit) {
			printf "RSS_EXCEEDED:%s:rss_after=%.0f:limit=%.0f:rss_before=%.0f\n", mode, ra, limit, rb
			exit 1
		}
		printf "OK:%s:rss_before=%.0f:rss_after=%.0f:limit=%.0f\n", mode, rb, ra, limit
	}')" || {
		printf '%s\n' "${rss_check}"
		return 1
	}
	printf '%s:gc_heap=%s->%s:gc_free=%s->%s:faults=0:alarms=0:aux_mismatch=0\n' \
		"${rss_check}" "${gc_h_b}" "${gc_h_a}" "${gc_f_b}" "${gc_f_a}"
}

check_zero_leak_burst_http_codes() {
	local dir="$1" total="$2" max_503="${3:-${ZLB_MAX_503:-0}}"
	local i code ok200=0 busy503=0 fr=""
	if [[ ! "${max_503}" =~ ^[0-9]+$ ]]; then
		printf 'INVALID_MAX_503:%s\n' "${max_503}"
		return 1
	fi
	for i in $(seq 1 "${total}"); do
		code="$(normalize_http_code "$(cat "${dir}/req_${i}.code" 2>/dev/null || printf '000')")"
		case "${code}" in
			200)
				ok200=$((ok200 + 1))
				if ! jq -e 'type == "object" and (has("error") | not) and ((.choices | type) == "array") and ((.choices | length) >= 1)' "${dir}/res_${i}.json" >/dev/null 2>&1; then
					printf 'INVALID_200_BODY:req=%d\n' "${i}"
					return 1
				fi
				fr="$(jq -r '.choices[0].finish_reason // ""' "${dir}/res_${i}.json" 2>/dev/null || printf 'invalid')"
				if is_bad_finish_reason "${fr}"; then
					printf 'BAD_FINISH_REASON:req=%d:fr=%s\n' "${i}" "${fr}"
					return 1
				fi
				;;
			503) busy503=$((busy503 + 1)) ;;
			*)
				printf 'BAD_HTTP_CODE:req=%d:code=%s\n' "${i}" "${code}"
				return 1
				;;
		esac
	done
	if (( ok200 == 0 )); then
		printf 'ZERO_HTTP_200:total=%d:busy503=%d\n' "${total}" "${busy503}"
		return 1
	fi
	if (( busy503 > max_503 )); then
		printf 'EXCESS_503:200=%d:503=%d:max=%d\n' "${ok200}" "${busy503}" "${max_503}"
		return 1
	fi
	printf 'OK:200=%d:503=%d\n' "${ok200}" "${busy503}"
}

count_aux_resize_mismatch_text() {
	awk 'index($0, "aux resize returned") > 0 || index($0, "aux rollback returned") > 0 { c++ } END { print c + 0 }'
}

_zlb_check_local_journal_aux() {
	local base_url="$1" since_ts="$2" unit="${ESV_SYSTEMD_UNIT:-engine-synthesis-prod.service}"
	local scope="${ESV_SYSTEMD_SCOPE:-user}" scheme="" port="" main_pid="" listen_line=""
	local -a sc_args=() j_args=()
	case "${scope}" in
		user)
			sc_args=(--user)
			j_args=(--user)
			;;
		system)
			sc_args=()
			j_args=()
			;;
		*)
			printf '[e2e_verify] WARN: invalid ESV_SYSTEMD_SCOPE=%s (expected user|system); skipping local journal check\n' "${scope}" >&2
			echo "0|journal=warn_bad_scope"
			return 0
			;;
	esac
	if [[ ! "${base_url}" =~ ^(https?)://(127\.0\.0\.1|localhost|\[::1\])(:([0-9]+))?(/.*)?$ ]]; then
		echo "0|journal=skipped_remote"
		return 0
	fi
	scheme="${BASH_REMATCH[1]}"
	if [[ -n "${BASH_REMATCH[4]:-}" ]]; then
		port="${BASH_REMATCH[4]}"
	elif [[ "${scheme}" == "https" ]]; then
		port="443"
	else
		port="80"
	fi
	if ! command -v journalctl >/dev/null 2>&1; then
		echo "0|journal=warn_no_cmd"
		return 0
	fi
	if command -v systemctl >/dev/null 2>&1 && command -v ss >/dev/null 2>&1; then
		main_pid="$(systemctl "${sc_args[@]}" show -p MainPID --value "${unit}" 2>/dev/null || printf '')"
		listen_line="$(ss -ltnp "sport = :${port}" 2>/dev/null | awk 'NR>1 {print}' || printf '')"
		if [[ -n "${listen_line}" && -n "${main_pid}" && "${main_pid}" != "0" ]]; then
			if [[ "${listen_line}" != *"pid=${main_pid},"* && "${listen_line}" != *"pid=${main_pid})"* ]]; then
				printf '[e2e_verify] WARN: port %s listener PID does not match %s MainPID=%s; skipping local journal check (possible SSH forward)\n' "${port}" "${unit}" "${main_pid}" >&2
				echo "0|journal=warn_port_pid_mismatch"
				return 0
			fi
		fi
	fi
	local j_rc=0 j_out="" cnt="0"
	j_out="$(journalctl "${j_args[@]}" -u "${unit}" --since "${since_ts}" --no-pager 2>/dev/null)" || j_rc=$?
	if (( j_rc != 0 )); then
		printf '[e2e_verify] WARN: journalctl unavailable for unit %s (rc=%d); skipping local journal check\n' "${unit}" "${j_rc}" >&2
		echo "0|journal=warn_unavailable"
		return 0
	fi
	cnt="$(printf '%s\n' "${j_out}" | count_aux_resize_mismatch_text)"
	echo "${cnt}|journal=checked(${scope}:${unit}:port=${port})"
}

gate_17_zero_leak_burst() {
	local gdir="${TMP_DIR}/g17_zero_leak_burst"
	mkdir -p "${gdir}"
	local wave_size=12 waves=2 total=24 t0=""
	t0="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
	local cm_b ch_b
	cm_b="$(normalize_http_code "$(get_json "/metrics" "${gdir}/metrics_before.prom")")"
	ch_b="$(normalize_http_code "$(get_json "/health" "${gdir}/health_before.json")")"
	if [[ "${cm_b}" != "200" || "${ch_b}" != "200" ]]; then
		fail "Gate 17 (zero_leak_burst): baseline HTTP metrics=${cm_b} health=${ch_b}"
		return
	fi
	local cgroup_high=""
	if ! cgroup_high="$(parse_cgroup_high_bytes_strict "${gdir}/health_before.json")"; then
		fail "Gate 17 (zero_leak_burst): invalid cgroup_high_bytes in /health"
		return
	fi
	local w j idx=0 pid=""
	for w in $(seq 1 "${waves}"); do
		ZLB_ACTIVE_PIDS=()
		for j in $(seq 1 "${wave_size}"); do
			idx=$((idx + 1))
			jq -n --arg model "${MODEL_NAME}" --arg msg "Wave ${w} lane ${j}: reply with one concise sentence about bounded memory pools." \
				'{model:$model,temperature:0.0,max_tokens:32,stream:false,enable_thinking:false,messages:[{role:"user",content:$msg}]}' \
				> "${gdir}/req_${idx}.json"
			post_json "/v1/chat/completions" "${gdir}/req_${idx}.json" "${gdir}/res_${idx}.json" > "${gdir}/req_${idx}.code" &
			ZLB_ACTIVE_PIDS+=($!)
		done
		for pid in "${ZLB_ACTIVE_PIDS[@]}"; do
			wait "${pid}" || true
		done
		ZLB_ACTIVE_PIDS=()
	done
	local http_res=""
	if ! http_res="$(check_zero_leak_burst_http_codes "${gdir}" "${total}" "${ZLB_MAX_503:-0}")"; then
		fail "Gate 17 (zero_leak_burst): burst request error (${http_res})"
		return
	fi
	local cm_a
	cm_a="$(normalize_http_code "$(get_json "/metrics" "${gdir}/metrics_after.prom")")"
	if [[ "${cm_a}" != "200" ]]; then
		fail "Gate 17 (zero_leak_burst): post-burst /metrics HTTP ${cm_a}"
		return
	fi
	local jres="" aux_cnt="0" journal_note=""
	jres="$(_zlb_check_local_journal_aux "${BASE_URL}" "${t0}")"
	aux_cnt="${jres%%|*}"
	journal_note="${jres#*|}"
	local metric_res=""
	if metric_res="$(check_zero_leak_burst_metrics_and_rss "${gdir}/metrics_before.prom" "${gdir}/metrics_after.prom" "${cgroup_high}" "${aux_cnt}")"; then
		pass "Gate 17 (zero_leak_burst): ${waves}x${wave_size} burst ok (${http_res}, ${metric_res}, ${journal_note})"
	else
		fail "Gate 17 (zero_leak_burst): failed (${http_res}, ${metric_res}, ${journal_note})"
	fi
}

run_zero_leak_burst_self_test() {
	local ztmp="" zpass=0 zfail=0 out=""
	ztmp="$(mktemp -d /tmp/esv_e2e_zlb_selftest_XXXXXX)"
	trap 'rm -rf "${ztmp:-}"; trap - RETURN' RETURN
	cat > "${ztmp}/b.prom" <<'EOF'
es_rss_anon_bytes{pool="a"} 600000000
es_rss_anon_bytes{pool="b"} 4e8 1700000000000
es_gc_heap_bytes 500000000
es_gc_free_bytes 100000000
es_faulted_jobs_total 0
es_wiring_alarms_total 0
EOF
	cat > "${ztmp}/a_exact.prom" <<'EOF'
es_rss_anon_bytes 1600000000
es_gc_heap_bytes 520000000
es_gc_free_bytes 120000000
es_faulted_jobs_total 0
es_wiring_alarms_total 0
EOF
	cat > "${ztmp}/a_over1.prom" <<'EOF'
es_rss_anon_bytes 1600000001
es_gc_heap_bytes 520000000
es_gc_free_bytes 120000000
es_faulted_jobs_total 0
es_wiring_alarms_total 0
EOF
	cat > "${ztmp}/a_base_exact.prom" <<'EOF'
es_rss_anon_bytes 4221225472
es_gc_heap_bytes 520000000
es_gc_free_bytes 120000000
es_faulted_jobs_total 0
es_wiring_alarms_total 0
EOF
	cat > "${ztmp}/a_base_over1.prom" <<'EOF'
es_rss_anon_bytes 4221225473
es_gc_heap_bytes 520000000
es_gc_free_bytes 120000000
es_faulted_jobs_total 0
es_wiring_alarms_total 0
EOF
	sed 's/es_rss_anon_bytes 1600000000/es_rss_anon_bytes 0/' "${ztmp}/a_exact.prom" > "${ztmp}/a_zero.prom"
	sed 's/es_rss_anon_bytes 1600000000/es_rss_anon_bytes garbage/' "${ztmp}/a_exact.prom" > "${ztmp}/a_garb.prom"
	sed 's/es_rss_anon_bytes 1600000000/es_rss_anon_bytes NaN/' "${ztmp}/a_exact.prom" > "${ztmp}/a_nan.prom"
	sed 's/es_rss_anon_bytes 1600000000/es_rss_anon_bytes 1e400/' "${ztmp}/a_exact.prom" > "${ztmp}/a_ovf.prom"
	sed 's/es_rss_anon_bytes 1600000000/es_rss_anon_bytes -5/' "${ztmp}/a_exact.prom" > "${ztmp}/a_neg.prom"
	sed 's/es_rss_anon_bytes 1600000000/es_rss_anon_bytes 100 1700000000000 extra/' "${ztmp}/a_exact.prom" > "${ztmp}/a_extra.prom"
	sed 's/es_faulted_jobs_total 0/es_faulted_jobs_total 1/' "${ztmp}/a_exact.prom" > "${ztmp}/a_fault.prom"
	sed 's/es_wiring_alarms_total 0/es_wiring_alarms_total 1/' "${ztmp}/a_exact.prom" > "${ztmp}/a_alarm.prom"
	grep -v '^es_rss_anon_bytes' "${ztmp}/a_exact.prom" > "${ztmp}/a_missing.prom"
	mkdir -p "${ztmp}/h_ok" "${ztmp}/h_503" "${ztmp}/h_zero200" "${ztmp}/h_500" "${ztmp}/h_000000" "${ztmp}/h_badjson" "${ztmp}/h_fault_fr"
	printf '200\n' > "${ztmp}/h_ok/req_1.code"
	printf '{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}\n' > "${ztmp}/h_ok/res_1.json"
	cp "${ztmp}/h_ok/req_1.code" "${ztmp}/h_503/req_1.code"; cp "${ztmp}/h_ok/res_1.json" "${ztmp}/h_503/res_1.json"; printf '503\n' > "${ztmp}/h_503/req_2.code"
	printf '503\n' > "${ztmp}/h_zero200/req_1.code"
	cp "${ztmp}/h_ok/req_1.code" "${ztmp}/h_500/req_1.code"; cp "${ztmp}/h_ok/res_1.json" "${ztmp}/h_500/res_1.json"; printf '500\n' > "${ztmp}/h_500/req_2.code"
	printf '000000\n' > "${ztmp}/h_000000/req_1.code"
	printf '200\n' > "${ztmp}/h_badjson/req_1.code"; printf '{bad\n' > "${ztmp}/h_badjson/res_1.json"
	printf '200\n' > "${ztmp}/h_fault_fr/req_1.code"; printf '{"choices":[{"finish_reason":"fault","message":{"content":"x"}}]}\n' > "${ztmp}/h_fault_fr/res_1.json"
	printf '{"hardware":{"cgroup_high_bytes":2000000000}}\n' > "${ztmp}/cg_ok.json"
	printf '{"hardware":{"cgroup_high_bytes":-1}}\n' > "${ztmp}/cg_neg.json"
	printf '{"hardware":{"cgroup_high_bytes":"bad"}}\n' > "${ztmp}/cg_str.json"

	_zlb_assert_eq() {
		local lbl="$1" got="$2" want="$3"
		if [[ "${got}" == "${want}" ]]; then
			zpass=$((zpass + 1))
			pass "${lbl}"
		else
			zfail=$((zfail + 1))
			fail "${lbl} want=${want} got=${got}"
		fi
	}
	if out="$(check_zero_leak_burst_metrics_and_rss "${ztmp}/b.prom" "${ztmp}/a_exact.prom" "2000000000" "0")" && [[ "${out}" == OK:cgroup80:* ]]; then
		zpass=$((zpass + 1))
		pass "zero_leak_burst GREEN cgroup80 exact+multilabel+sci+ts"
	else
		zfail=$((zfail + 1))
		fail "zero_leak_burst GREEN cgroup80 exact+multilabel+sci+ts got=${out}"
	fi
	if out="$(check_zero_leak_burst_metrics_and_rss "${ztmp}/b.prom" "${ztmp}/a_base_exact.prom" "0" "0")" && [[ "${out}" == OK:base_plus_3gib:* ]]; then
		zpass=$((zpass + 1))
		pass "zero_leak_burst GREEN base_plus_3gib exact"
	else
		zfail=$((zfail + 1))
		fail "zero_leak_burst GREEN base_plus_3gib exact got=${out}"
	fi
	out="$(check_zero_leak_burst_http_codes "${ztmp}/h_ok" 1 0)" || true
	_zlb_assert_eq "zero_leak_burst GREEN http 200" "${out}" "OK:200=1:503=0"
	out="$(check_zero_leak_burst_http_codes "${ztmp}/h_503" 2 1)" || true
	_zlb_assert_eq "zero_leak_burst GREEN http 503 allowed" "${out}" "OK:200=1:503=1"
	out="$(parse_cgroup_high_bytes_strict "${ztmp}/cg_ok.json")" || true
	_zlb_assert_eq "zero_leak_burst GREEN cgroup_high" "${out}" "2000000000"

	local pair="" file="" want=""
	for pair in \
		"a_over1.prom|2000000000|0|RSS_EXCEEDED:cgroup80:" \
		"a_base_over1.prom|0|0|RSS_EXCEEDED:base_plus_3gib:" \
		"a_zero.prom|0|0|ZERO_RSS_ANON_AFTER" \
		"a_garb.prom|0|0|INVALID_RSS_ANON_AFTER" \
		"a_nan.prom|0|0|NONFINITE_RSS_ANON_AFTER" \
		"a_ovf.prom|0|0|NONFINITE_RSS_ANON_AFTER" \
		"a_neg.prom|0|0|INVALID_RSS_ANON_AFTER" \
		"a_extra.prom|0|0|INVALID_RSS_ANON_AFTER" \
		"a_missing.prom|0|0|MISSING_RSS_ANON_AFTER" \
		"a_fault.prom|0|0|NONZERO_FAULTS:1" \
		"a_alarm.prom|0|0|NONZERO_ALARMS:1" \
		"a_exact.prom|2000000000|1|AUX_RESIZE_MISMATCH:1"; do
		IFS='|' read -r file cg_v ax_v want <<< "${pair}"
		if out="$(check_zero_leak_burst_metrics_and_rss "${ztmp}/b.prom" "${ztmp}/${file}" "${cg_v}" "${ax_v}")"; then
			zfail=$((zfail + 1)); fail "zero_leak_burst RED ${file} unexpectedly passed (${out})"
		elif [[ "${out}" == "${want}"* ]]; then
			zpass=$((zpass + 1)); pass "zero_leak_burst RED ${file} (${want})"
		else
			zfail=$((zfail + 1)); fail "zero_leak_burst RED ${file} want=${want} got=${out}"
		fi
	done
	local aux_rb="" aux_rs="" j_rem="" j_https="" j_mm=""
	aux_rb="$(printf 'ERROR: dynamic auto-slots aux rollback returned 6, expected >= 64\n' | count_aux_resize_mismatch_text)"
	_zlb_assert_eq "zero_leak_burst RED aux rollback count" "${aux_rb}" "1"
	aux_rs="$(printf 'WARN: dynamic auto-slots aux resize returned 98, expected 64\n' | count_aux_resize_mismatch_text)"
	_zlb_assert_eq "zero_leak_burst RED aux resize count" "${aux_rs}" "1"
	j_rem="$(_zlb_check_local_journal_aux "https://remote.example.org" "2026-01-01 00:00:00 UTC")"
	_zlb_assert_eq "zero_leak_burst GREEN journal skipped_remote" "${j_rem}" "0|journal=skipped_remote"
	mkdir -p "${ztmp}/bin"
	printf '#!/usr/bin/env bash\necho 4242\n' > "${ztmp}/bin/systemctl"
	printf '#!/usr/bin/env bash\necho "State Recv-Q Send-Q Local Address:Port Peer Address:Port Process"\necho "LISTEN 0 128 127.0.0.1:443 0.0.0.0:* users:((\\"sshd\\",pid=9999,fd=4))"\n' > "${ztmp}/bin/ss"
	printf '#!/usr/bin/env bash\necho "ok"\n' > "${ztmp}/bin/journalctl"
	chmod +x "${ztmp}/bin/systemctl" "${ztmp}/bin/ss" "${ztmp}/bin/journalctl"
	j_mm="$(PATH="${ztmp}/bin:${PATH}" _zlb_check_local_journal_aux "https://127.0.0.1" "2026-01-01 00:00:00 UTC" 2>/dev/null)"
	_zlb_assert_eq "zero_leak_burst GREEN journal port_pid_mismatch" "${j_mm}" "0|journal=warn_port_pid_mismatch"
	printf '#!/usr/bin/env bash\necho "State Recv-Q Send-Q Local Address:Port Peer Address:Port Process"\necho "LISTEN 0 128 127.0.0.1:443 0.0.0.0:* users:((\\"es\\",pid=4242,fd=4))"\n' > "${ztmp}/bin/ss"
	j_https="$(PATH="${ztmp}/bin:${PATH}" ESV_SYSTEMD_SCOPE="system" _zlb_check_local_journal_aux "https://127.0.0.1" "2026-01-01 00:00:00 UTC" 2>/dev/null)"
	if [[ "${j_https}" == "0|journal=checked(system:"*":port=443)" ]]; then
		zpass=$((zpass + 1))
		pass "zero_leak_burst GREEN journal https443+system"
	else
		zfail=$((zfail + 1))
		fail "zero_leak_burst journal https443+system got=${j_https}"
	fi
	for pair in \
		"h_503|2|0|EXCESS_503:200=1:503=1:max=0" \
		"h_zero200|1|1|ZERO_HTTP_200:total=1:busy503=1" \
		"h_500|2|0|BAD_HTTP_CODE:req=2:code=500" \
		"h_000000|1|0|BAD_HTTP_CODE:req=1:code=000" \
		"h_badjson|1|0|INVALID_200_BODY:req=1" \
		"h_fault_fr|1|0|BAD_FINISH_REASON:req=1:fr=fault"; do
		IFS='|' read -r file tot_v m5_v want <<< "${pair}"
		if out="$(check_zero_leak_burst_http_codes "${ztmp}/${file}" "${tot_v}" "${m5_v}")"; then
			zfail=$((zfail + 1)); fail "zero_leak_burst RED ${file} unexpectedly passed (${out})"
		elif [[ "${out}" == "${want}" ]]; then
			zpass=$((zpass + 1)); pass "zero_leak_burst RED ${file} (${want})"
		else
			zfail=$((zfail + 1)); fail "zero_leak_burst RED ${file} want=${want} got=${out}"
		fi
	done
	for file in cg_neg.json cg_str.json; do
		if out="$(parse_cgroup_high_bytes_strict "${ztmp}/${file}")"; then
			zfail=$((zfail + 1)); fail "zero_leak_burst RED ${file} passed (${out})"
		else
			zpass=$((zpass + 1)); pass "zero_leak_burst RED ${file}"
		fi
	done
	printf '=== zero_leak_burst self-test summary: PASS=%d FAIL=%d ===\n' "${zpass}" "${zfail}"
	(( zfail == 0 ))
}
