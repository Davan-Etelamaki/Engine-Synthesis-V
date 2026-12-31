# HTTP helpers and live verification gates (Gates 1-15 + --expect-dflash) for e2e_verify.sh.
# Sourced by scripts/e2e_verify.sh (do not execute directly).

set -o pipefail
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

# Prints "1" if DFlash2 is configured/active on the target server, else "0".
detect_dflash_available() {
	local knobs_file="$1"
	local orig_mode df_dir dr_dir model_hint=""
	orig_mode="$(jq -r '.draft_mode // ""' "$knobs_file" 2>/dev/null || true)"
	df_dir="$(jq -r '.dflash_model_dir // ""' "$knobs_file" 2>/dev/null || true)"
	dr_dir="$(jq -r '.draft_model_dir // ""' "$knobs_file" 2>/dev/null || true)"
	if [[ "$orig_mode" == "dflash" || -n "$df_dir" || -n "$dr_dir" ]]; then
		printf '1\n'
		return 0
	fi
	if [[ "$(get_json "/health" "${TMP_DIR}/detect_df_health.json")" == "200" ]]; then
		model_hint="$(jq -r '.served_name // ""' "${TMP_DIR}/detect_df_health.json" 2>/dev/null || true)"
	fi
	if printf '%s %s' "$MODEL_NAME" "$model_hint" | grep -qiE 'nemochonk|nemo'; then
		printf '0\n'
		return 0
	fi
	printf '0\n'
}

gate_1_health() {
	local ch cm
	ch="$(get_json "/health" "${TMP_DIR}/health.json")"
	cm="$(get_json "/v1/models" "${TMP_DIR}/models.json")"
	if [[ "$ch" == "200" && "$cm" == "200" ]]; then
		local h_status h_alarms img_enabled
		h_status="$(jq -r 'if (type == "object") and has("status") and ((.status | type) == "string") then .status else "missing_or_invalid" end' "${TMP_DIR}/health.json" 2>/dev/null || echo "invalid")"
		if [[ "$h_status" != "ok" ]]; then
			fail "Gate 1: /health status=${h_status} (expected ok)"
			return
		fi
		h_alarms="$(jq -r 'if (type == "object") and has("wiring_alarms_total") and ((.wiring_alarms_total | type) == "number") then (.wiring_alarms_total | tostring) else "missing_or_invalid" end' "${TMP_DIR}/health.json" 2>/dev/null || echo "invalid")"
		if [[ "$h_alarms" != "0" ]]; then
			fail "Gate 1: /health wiring_alarms_total=${h_alarms} (expected 0)"
			return
		fi
		img_enabled="$(jq -r 'if (type == "object") | not then "invalid" elif (has("image_engine") | not) then "false" elif (.image_engine | type) != "object" then "invalid_image_engine" elif (.image_engine | has("enabled") | not) then "invalid_image_engine" elif (.image_engine.enabled | type) != "boolean" then "invalid_image_engine" else (.image_engine.enabled | tostring) end' "${TMP_DIR}/health.json" 2>/dev/null || echo "invalid")"
		if [[ "$img_enabled" == "invalid" || "$img_enabled" == "invalid_image_engine" ]]; then
			fail "Gate 1: /health invalid or malformed image_engine (${img_enabled})"
			return
		fi
		if [[ "$img_enabled" == "true" ]]; then
			local img_models img_cns ca
			img_models="$(jq -r 'if (.image_engine | has("models_count")) and ((.image_engine.models_count | type) == "number") then (.image_engine.models_count | tostring) else "missing_or_invalid" end' "${TMP_DIR}/health.json" 2>/dev/null || echo "invalid")"
			img_cns="$(jq -r 'if (.image_engine | has("controlnets_count")) and ((.image_engine.controlnets_count | type) == "number") then (.image_engine.controlnets_count | tostring) else "missing_or_invalid" end' "${TMP_DIR}/health.json" 2>/dev/null || echo "invalid")"
			if [[ "$img_models" == "missing_or_invalid" || "$img_models" == "invalid" || "$img_cns" == "missing_or_invalid" || "$img_cns" == "invalid" ]]; then
				fail "Gate 1: /health image_engine missing/non-numeric counts (models_count=${img_models}, controlnets_count=${img_cns})"
				return
			fi
			ca="$(get_json "/admin" "${TMP_DIR}/admin.html")"
			if [[ "$ca" != "200" ]]; then
				fail "Gate 1: /admin returned HTTP ${ca} (expected 200 on image-gen host)"
				return
			fi
			if ! (grep -q 'Image Studio' "${TMP_DIR}/admin.html" && grep -q 'id="tab-image"' "${TMP_DIR}/admin.html" && grep -q 'id="img_canvas"' "${TMP_DIR}/admin.html"); then
				fail "Gate 1: /admin missing required Image Studio / tab-image / img_canvas markers"
				return
			fi
		fi
		# Capability-routed /ready and /v1/vram checks (accepts LLM, diffusion, and embedding hosts).
		local crdy cvram
		crdy="$(get_json "/ready" "${TMP_DIR}/ready.json")"
		if [[ "$crdy" != "200" ]]; then
			fail "Gate 1: /ready returned HTTP ${crdy} (expected 200 for active runtime)"
			return
		fi
		cvram="$(get_json "/v1/vram" "${TMP_DIR}/vram.json")"
		if [[ "$cvram" == "500" || "$cvram" == "503" ]]; then
			fail "Gate 1: /v1/vram returned HTTP ${cvram} (NVML probe uninitialized or faulted)"
			return
		fi
		local n_models
		n_models="$(jq -r '(.data // []) | length' "${TMP_DIR}/models.json" 2>/dev/null || echo 0)"
		if (( n_models >= 1 )); then
			if (( ${MODEL_EXPLICIT:-0} == 0 )); then
				local first_model
				first_model="$(jq -r '.data[0].id // empty' "${TMP_DIR}/models.json" 2>/dev/null || true)"
				if [[ -n "$first_model" ]]; then
					MODEL_NAME="$first_model"
				fi
			fi
			pass "Gate 1: /health (200, status=ok, alarms=0) + /v1/models (200, models=${n_models}, model=${MODEL_NAME})"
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
		'{model:$model,temperature:0.0,seed:42,max_tokens:64,logprobs:true,stream:false,enable_thinking:false,messages:[{role:"user",content:"Compute 17 * 23 and explain in one short sentence."}]}' \
		> "${TMP_DIR}/req_rep.json"
	local files=()
	local lp_files=()
	local all_ok=1
	for r in $(seq 1 "$REPEAT_RUNS"); do
		local code
		code="$(post_json "/v1/chat/completions" "${TMP_DIR}/req_rep.json" "${TMP_DIR}/res_rep_${r}.json")"
		if [[ "$code" != "200" ]]; then
			all_ok=0
			fail "Gate 3 (repeat_check): run ${r} HTTP ${code}"
		else
			extract_text "${TMP_DIR}/res_rep_${r}.json" > "${TMP_DIR}/rep_${r}.txt"
			extract_logprobs "${TMP_DIR}/res_rep_${r}.json" > "${TMP_DIR}/rep_${r}.lp"
			files+=("${TMP_DIR}/rep_${r}.txt")
			lp_files+=("${TMP_DIR}/rep_${r}.lp")
		fi
	done
	if (( all_ok == 1 )); then
		if ! compare_repeat_outputs "${files[@]}"; then
			fail "Gate 3 (repeat_check): greedy outputs diverged across ${REPEAT_RUNS} runs"
			return
		fi
		local lp_ok=1
		for r in $(seq 2 "$REPEAT_RUNS"); do
			if ! compare_overlap_pair "${TMP_DIR}/rep_1.txt" "${TMP_DIR}/rep_${r}.txt" "${TMP_DIR}/rep_1.lp" "${TMP_DIR}/rep_${r}.lp" "$MAX_LOGPROB_DELTA"; then
				lp_ok=0
			fi
		done
		if (( lp_ok == 1 )); then
			pass "Gate 3 (repeat_check): ${REPEAT_RUNS}x greedy runs bit-exact (text + logprobs <= ${MAX_LOGPROB_DELTA})"
		else
			fail "Gate 3 (repeat_check): solo greedy logprob spread exceeded ${MAX_LOGPROB_DELTA} across ${REPEAT_RUNS} runs"
		fi
	fi
}

gate_4_overlap_check() {
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:32,logprobs:true,stream:false,enable_thinking:false,messages:[{role:"user",content:"Reply with ONLY the exact sequence: 10, 20, 30, 40, 50, 60, 70, 80, 90, 100"}]}' \
		> "${TMP_DIR}/req_ov_a.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:32,logprobs:true,stream:false,enable_thinking:false,messages:[{role:"user",content:"Reply with ONLY the exact letters: A, B, C, D, E, F, G, H, I, J"}]}' \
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
		local faults ghits gmisses ghr ghr_ok
		faults="$(jq -r 'if (type == "object") and has("faulted_jobs") and ((.faulted_jobs | type) == "number") then (.faulted_jobs | tostring) else "missing_or_invalid" end' "${TMP_DIR}/cov.json" 2>/dev/null || echo "invalid")"
		ghits="$(jq -r 'if (type == "object") and has("graph_hits") and ((.graph_hits | type) == "number") then (.graph_hits | tostring) else "missing_or_invalid" end' "${TMP_DIR}/cov.json" 2>/dev/null || echo "invalid")"
		gmisses="$(jq -r 'if (type == "object") and has("graph_misses") and ((.graph_misses | type) == "number") then (.graph_misses | tostring) else "missing_or_invalid" end' "${TMP_DIR}/cov.json" 2>/dev/null || echo "invalid")"
		ghr="$(jq -r 'if (type == "object") and has("graph_hit_rate") and ((.graph_hit_rate | type) == "number") then (.graph_hit_rate | tostring) else "missing_or_invalid" end' "${TMP_DIR}/cov.json" 2>/dev/null || echo "invalid")"
		if [[ "$faults" == "missing_or_invalid" || "$faults" == "invalid" || "$ghits" == "missing_or_invalid" || "$ghits" == "invalid" || "$gmisses" == "missing_or_invalid" || "$gmisses" == "invalid" || "$ghr" == "missing_or_invalid" || "$ghr" == "invalid" ]]; then
			fail "Gate 6b: /debug/kernel-coverage missing or non-numeric required fields (faulted_jobs=${faults}, graph_hits=${ghits}, graph_misses=${gmisses}, graph_hit_rate=${ghr})"
		else
			ghr_ok="$(awk -v r="$ghr" -v h="$ghits" -v m="$gmisses" 'BEGIN{print (((h+m) > 0) && ((r+0 >= 0.95) || (m+0 <= 2))) ? 1 : 0}')"
			if [[ "$faults" == "0" && "$ghr_ok" == "1" ]]; then
				pass "Gate 6b: /debug/kernel-coverage clean (faulted_jobs=0, graph_hits=${ghits}, graph_misses=${gmisses}, graph_hit_rate=${ghr})"
			else
				fail "Gate 6b: /debug/kernel-coverage unhealthy (faulted_jobs=${faults}, graph_hits=${ghits}, graph_misses=${gmisses}, graph_hit_rate=${ghr})"
			fi
		fi
	else
		fail "Gate 6b: /debug/kernel-coverage returned HTTP ${ccov}"
	fi
}

gate_7_batch_saturation() {
	local max_batch=8
	local ck cs detected="" dyn_enabled="false"
	ck="$(get_json "/admin/knobs" "${TMP_DIR}/g7_knobs.json")"
	if [[ "$ck" == "200" ]]; then
		detected="$(jq -r '.max_batch_size // empty' "${TMP_DIR}/g7_knobs.json" 2>/dev/null || true)"
		dyn_enabled="$(jq -r '.swarm_dynamic_batch_enabled // false' "${TMP_DIR}/g7_knobs.json" 2>/dev/null || true)"
	fi
	if [[ -z "$detected" ]]; then
		cs="$(get_json "/v1/status" "${TMP_DIR}/g7_status.json")"
		if [[ "$cs" == "200" ]]; then
			detected="$(jq -r '.max_batch_size // .max_batch // empty' "${TMP_DIR}/g7_status.json" 2>/dev/null || true)"
		fi
	fi
	if [[ "$detected" =~ ^[0-9]+$ ]] && (( detected >= 1 )); then
		max_batch="$detected"
		if (( max_batch > 32 )); then
			max_batch=16
		fi
	fi
	if [[ "$dyn_enabled" == "true" ]] && (( max_batch < 16 )); then
		max_batch=16
	fi

	mkdir -p "${TMP_DIR}/g7"
	local pids=()
	local i
	for i in $(seq 1 "$max_batch"); do
		jq -n --arg model "$MODEL_NAME" --arg idx "$i" \
			'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:("Batch saturation lane " + $idx + ": list 5 cities in Europe.")}]}' \
			> "${TMP_DIR}/g7/req_${i}.json"
		post_json "/v1/chat/completions" "${TMP_DIR}/g7/req_${i}.json" "${TMP_DIR}/g7/sat_${i}.json" > "${TMP_DIR}/g7/sat_${i}.code" &
		pids+=($!)
	done
	for i in "${pids[@]}"; do
		wait "$i" || true
	done

	local ch cm
	ch="$(get_json "/health" "${TMP_DIR}/g7/health.json")"
	cm="$(get_json "/metrics" "${TMP_DIR}/g7/metrics.prom")"
	if [[ "$ch" != "200" || "$cm" != "200" ]]; then
		fail "Gate 7 (batch_sat): /health=${ch} /metrics=${cm}"
		return
	fi
	if check_batch_saturation_results "${TMP_DIR}/g7" "$max_batch" "${TMP_DIR}/g7/health.json" "${TMP_DIR}/g7/metrics.prom"; then
		pass "Gate 7 (batch_sat): c=${max_batch} saturation 100% HTTP 200, 0 faults, 0 alarms"
	else
		fail "Gate 7 (batch_sat): c=${max_batch} saturation failed health/fault/output oracle"
	fi
}

gate_8_plain_vs_dflash_parity() {
	local ck
	ck="$(get_json "/admin/knobs" "${TMP_DIR}/g8_knobs.json")"
	if [[ "$ck" != "200" ]]; then
		fail "Gate 8 (plain_vs_spec): GET /admin/knobs returned HTTP ${ck}"
		return
	fi
	local orig_mode spec_mode
	orig_mode="$(jq -r '.draft_mode // "off"' "${TMP_DIR}/g8_knobs.json" 2>/dev/null || echo "off")"
	SAVED_DRAFT_MODE="$orig_mode"
	case "$orig_mode" in
		hybrid|mtp|dflash)
			spec_mode="$orig_mode"
			;;
		*)
			local model_hint=""
			if [[ "$(get_json "/health" "${TMP_DIR}/g8_health.json")" == "200" ]]; then
				model_hint="$(jq -r '.served_name // ""' "${TMP_DIR}/g8_health.json" 2>/dev/null || true)"
			fi
			model_hint="${MODEL_NAME} ${model_hint}"
			if printf '%s' "$model_hint" | grep -qiE 'nemochonk|nemo'; then
				spec_mode="hybrid"
			else
				spec_mode="dflash"
			fi
			;;
	esac

	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:96,stream:false,enable_thinking:false,messages:[{role:"user",content:"List the first 25 positive integers and their squares in the exact format n: n^2, one per line."}]}' \
		> "${TMP_DIR}/g8_req.json"

	jq -n '{draft_mode:"off"}' > "${TMP_DIR}/g8_set_off.json"
	local c_off c_plain c_sp_set c_sp
	c_off="$(post_json "/admin/knobs" "${TMP_DIR}/g8_set_off.json" "${TMP_DIR}/g8_off_resp.json")"
	if [[ "$c_off" != "200" ]]; then
		fail "Gate 8 (plain_vs_${spec_mode}): POST /admin/knobs draft_mode=off returned HTTP ${c_off}"
		return
	fi
	c_plain="$(post_json "/v1/chat/completions" "${TMP_DIR}/g8_req.json" "${TMP_DIR}/g8_plain.json")"

	jq -n --arg dm "$spec_mode" '{draft_mode:$dm}' > "${TMP_DIR}/g8_set_sp.json"
	c_sp_set="$(post_json "/admin/knobs" "${TMP_DIR}/g8_set_sp.json" "${TMP_DIR}/g8_sp_resp.json")"
	if [[ "$c_sp_set" != "200" ]]; then
		jq -n --arg dm "$orig_mode" '{draft_mode:$dm}' > "${TMP_DIR}/g8_restore.json"
		post_json "/admin/knobs" "${TMP_DIR}/g8_restore.json" "${TMP_DIR}/g8_restore_resp.json" >/dev/null || true
		SAVED_DRAFT_MODE=""
		fail "Gate 8 (plain_vs_${spec_mode}): POST /admin/knobs draft_mode=${spec_mode} returned HTTP ${c_sp_set}"
		return
	fi
	c_sp="$(post_json "/v1/chat/completions" "${TMP_DIR}/g8_req.json" "${TMP_DIR}/g8_spec.json")"

	# Restore original draft_mode immediately
	jq -n --arg dm "$orig_mode" '{draft_mode:$dm}' > "${TMP_DIR}/g8_restore.json"
	post_json "/admin/knobs" "${TMP_DIR}/g8_restore.json" "${TMP_DIR}/g8_restore_resp.json" >/dev/null || true
	SAVED_DRAFT_MODE=""

	if [[ "$c_plain" != "200" || "$c_sp" != "200" ]]; then
		fail "Gate 8 (plain_vs_${spec_mode}): HTTP plain=${c_plain} ${spec_mode}=${c_sp}"
		return
	fi
	local p_toks s_toks
	p_toks="$(jq -r '.usage.completion_tokens // 0' "${TMP_DIR}/g8_plain.json" 2>/dev/null || echo 0)"
	s_toks="$(jq -r '.usage.completion_tokens // 0' "${TMP_DIR}/g8_spec.json" 2>/dev/null || echo 0)"
	if [[ "$p_toks" =~ ^[0-9]+$ ]] && (( p_toks > 0 && p_toks < 64 )); then
		fail "Gate 8 (plain_vs_${spec_mode}): plain generated only ${p_toks} tokens (< 64)"
		return
	fi
	if check_parity_responses "${TMP_DIR}/g8_plain.json" "${TMP_DIR}/g8_spec.json"; then
		pass "Gate 8 (plain_vs_${spec_mode}): exact greedy parity between draft_mode=off and draft_mode=${spec_mode} (toks=${p_toks}/${s_toks})"
	else
		fail "Gate 8 (plain_vs_${spec_mode}): plain vs ${spec_mode} greedy output diverged (toks=${p_toks}/${s_toks})"
	fi
}

gate_9_scaling_and_mixed_samplers() {
	mkdir -p "${TMP_DIR}/g9"
	local g9_orig_mode="off"
	if [[ "$(get_json "/admin/knobs" "${TMP_DIR}/g9/knobs.json")" == "200" ]]; then
		g9_orig_mode="$(jq -r '.draft_mode // "off"' "${TMP_DIR}/g9/knobs.json" 2>/dev/null || echo "off")"
		SAVED_DRAFT_MODE="$g9_orig_mode"
		jq -n '{draft_mode:"off"}' > "${TMP_DIR}/g9/set_off.json"
		post_json "/admin/knobs" "${TMP_DIR}/g9/set_off.json" "${TMP_DIR}/g9/set_off_resp.json" >/dev/null || true
	fi
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:"Count from 1 to 50 separated by spaces."}]}' \
		> "${TMP_DIR}/g9/req_hom.json"

	local t0 t1 c1 tok1 single_tps
	t0="$(date +%s%N)"
	c1="$(post_json "/v1/chat/completions" "${TMP_DIR}/g9/req_hom.json" "${TMP_DIR}/g9/solo.json")"
	t1="$(date +%s%N)"
	if [[ "$c1" != "200" ]]; then
		fail "Gate 9a (batch_scaling): c=1 baseline HTTP ${c1}"
	else
		tok1="$(jq -r '.usage.completion_tokens // empty' "${TMP_DIR}/g9/solo.json" 2>/dev/null || true)"
		if [[ ! "$tok1" =~ ^[0-9]+$ ]] || (( tok1 <= 0 )); then
			fail "Gate 9a (batch_scaling): c=1 baseline missing/invalid completion_tokens"
		else
			single_tps="$(awk -v tok="$tok1" -v dt="$((t1 - t0))" 'BEGIN { if (dt <= 0) print 0; else printf "%.4f", tok / (dt / 1e9) }')"

			local i curl_args=() curl_rc=0
			for i in 1 2 3 4; do
				printf '000\n' > "${TMP_DIR}/g9/hom_${i}.code"
				if (( i > 1 )); then
					curl_args+=(--next)
				fi
				curl_args+=(
					-sS --max-time "$CURL_TIMEOUT"
					-H 'Content-Type: application/json'
					-H 'Connection: close'
					"${AUTH_ARGS[@]}"
					-X POST --data-binary "@${TMP_DIR}/g9/req_hom.json"
					-o "${TMP_DIR}/g9/hom_${i}.json"
					-w "${i}"$'\t''%{http_code}'$'\n'
					"${BASE_URL}/v1/chat/completions"
				)
			done
			t0="$(date +%s%N)"
			curl -Z --parallel-immediate --parallel-max 4 "${curl_args[@]}" > "${TMP_DIR}/g9/hom_codes.txt" || curl_rc=$?
			t1="$(date +%s%N)"
			local _hi="" _hcode=""
			while IFS=$'\t' read -r _hi _hcode; do
				case "$_hi" in
					1|2|3|4)
						if [[ "$_hcode" =~ ^[0-9]{3}$ ]]; then
							printf '%s\n' "$_hcode" > "${TMP_DIR}/g9/hom_${_hi}.code"
						fi
						;;
				esac
			done < "${TMP_DIR}/g9/hom_codes.txt"

			local hom_ok=1 total_tok=0 code tok fr txt lane_codes="" bad_detail=""
			if (( curl_rc != 0 )); then
				hom_ok=0
			fi
			for i in 1 2 3 4; do
				code="$(cat "${TMP_DIR}/g9/hom_${i}.code" 2>/dev/null || printf '000')"
				lane_codes="${lane_codes} ${i}:${code}"
				if [[ "$code" != "200" ]]; then
					hom_ok=0
				else
					fr="$(jq -r '.choices[0].finish_reason // ""' "${TMP_DIR}/g9/hom_${i}.json" 2>/dev/null || true)"
					txt="$(jq -r '(.choices[0].message.content // "") + (.choices[0].message.reasoning_content // "")' "${TMP_DIR}/g9/hom_${i}.json" 2>/dev/null || true)"
					tok="$(jq -r '.usage.completion_tokens // empty' "${TMP_DIR}/g9/hom_${i}.json" 2>/dev/null || true)"
					if is_bad_finish_reason "$fr" || [[ -z "$txt" ]] || [[ ! "$tok" =~ ^[0-9]+$ ]] || (( tok <= 0 )); then
						hom_ok=0
						bad_detail="${bad_detail}, lane${i}_invalid"
					else
						total_tok=$((total_tok + tok))
					fi
				fi
			done
			if (( hom_ok == 0 )); then
				fail "Gate 9a (batch_scaling): c=4 homogeneous batch failed (curl_rc=${curl_rc}, codes=${lane_codes# }${bad_detail})"
			else
				local batch_tps ratio
				batch_tps="$(awk -v tok="$total_tok" -v dt="$((t1 - t0))" 'BEGIN { if (dt <= 0) print 0; else printf "%.4f", tok / (dt / 1e9) }')"
				ratio="$(awk -v s="$single_tps" -v b="$batch_tps" 'BEGIN { if (s <= 0) print 0; else printf "%.2f", b / s }')"
				if check_scaling_ratio "$single_tps" "$batch_tps" "1.5"; then
					pass "Gate 9a (batch_scaling): c=4 aggregate ${batch_tps} tok/s vs c=1 ${single_tps} tok/s (${ratio}x >= 1.5x)"
				else
					fail "Gate 9a (batch_scaling): c=4 aggregate ${batch_tps} tok/s vs c=1 ${single_tps} tok/s (${ratio}x < 1.5x)"
				fi
			fi
		fi
	fi
	if [[ -n "${SAVED_DRAFT_MODE:-}" ]]; then
		jq -n --arg dm "$g9_orig_mode" '{draft_mode:$dm}' > "${TMP_DIR}/g9/restore.json"
		post_json "/admin/knobs" "${TMP_DIR}/g9/restore.json" "${TMP_DIR}/g9/restore_resp.json" >/dev/null || true
		SAVED_DRAFT_MODE=""
	fi

	# Gate 9b: c=4 heterogeneous mixed-sampler integrity
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:"Name 4 planets in the solar system."}]}' \
		> "${TMP_DIR}/g9/het_1.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.7,seed:42,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:"Write a short haiku about autumn."}]}' \
		> "${TMP_DIR}/g9/het_2.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.5,presence_penalty:0.5,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:"List 4 musical instruments."}]}' \
		> "${TMP_DIR}/g9/het_3.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.5,repetition_penalty:1.1,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:"Describe the color blue in one sentence."}]}' \
		> "${TMP_DIR}/g9/het_4.json"

	local hpids=()
	for i in 1 2 3 4; do
		post_json "/v1/chat/completions" "${TMP_DIR}/g9/het_${i}.json" "${TMP_DIR}/g9/het_res_${i}.json" > "${TMP_DIR}/g9/het_${i}.code" &
		hpids+=($!)
	done
	for i in "${hpids[@]}"; do
		wait "$i" || true
	done

	local het_ok=1 code fr txt
	for i in 1 2 3 4; do
		code="$(cat "${TMP_DIR}/g9/het_${i}.code" 2>/dev/null || printf '000')"
		fr="$(jq -r '.choices[0].finish_reason // ""' "${TMP_DIR}/g9/het_res_${i}.json" 2>/dev/null || true)"
		txt="$(jq -r '(.choices[0].message.content // "") + (.choices[0].message.reasoning_content // "")' "${TMP_DIR}/g9/het_res_${i}.json" 2>/dev/null || true)"
		if [[ "$code" != "200" ]] || is_bad_finish_reason "$fr" || [[ -z "$txt" ]]; then
			het_ok=0
		fi
	done
	if (( het_ok == 1 )); then
		pass "Gate 9b (mixed_samplers): c=4 heterogeneous samplers (temp=0, temp=0.7+seed, presence_penalty, repetition_penalty) all 200 non-empty, 0 faults"
	else
		fail "Gate 9b (mixed_samplers): one or more heterogeneous sampler lanes failed or faulted"
	fi
}

gate_10_functional_integrations() {
	mkdir -p "${TMP_DIR}/g10"

	# 10a: Real OpenAI tools request
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:128,stream:false,enable_thinking:false,tools:[{type:"function",function:{name:"get_weather",description:"Get current weather for a city",parameters:{type:"object",properties:{city:{type:"string"}},required:["city"]}}}],messages:[{role:"user",content:"What is the weather in Tokyo? Call get_weather."}]}' \
		> "${TMP_DIR}/g10/req_tools.json"
	local ct
	ct="$(post_json "/v1/chat/completions" "${TMP_DIR}/g10/req_tools.json" "${TMP_DIR}/g10/res_tools.json")"
	if [[ "$ct" == "200" ]] && check_tool_call_response "${TMP_DIR}/g10/res_tools.json" "get_weather" "Tokyo"; then
		pass "Gate 10a (tools): get_weather tool_call valid JSON containing Tokyo"
	else
		fail "Gate 10a (tools): HTTP=${ct} or invalid tool_calls"
	fi

	# 10b: Real response_format json_object
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,response_format:{type:"json_object"},messages:[{role:"user",content:"Return ONLY a JSON object with keys status and count set to {\"status\":\"ok\",\"count\":3}."}]}' \
		> "${TMP_DIR}/g10/req_json.json"
	local cj
	cj="$(post_json "/v1/chat/completions" "${TMP_DIR}/g10/req_json.json" "${TMP_DIR}/g10/res_json.json")"
	if [[ "$cj" == "200" ]] && check_json_schema_response "${TMP_DIR}/g10/res_json.json"; then
		pass "Gate 10b (json_schema): response_format returned valid JSON"
	else
		fail "Gate 10b (json_schema): HTTP=${cj} or assistant content not valid JSON"
	fi

	# 10c: Real 2-turn conversation with unique nonce (KV + GDN recall)
	local nonce="ZEBRA-9472-QUARTZ"
	jq -n --arg model "$MODEL_NAME" --arg nonce "$nonce" \
		'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:("Remember this exact reference identifier: " + $nonce + ". Reply with OK.")}]}' \
		> "${TMP_DIR}/g10/req_t1.json"
	local cm1 cm2 t1_reply
	cm1="$(post_json "/v1/chat/completions" "${TMP_DIR}/g10/req_t1.json" "${TMP_DIR}/g10/res_t1.json")"
	if [[ "$cm1" != "200" ]]; then
		fail "Gate 10c (multi_turn): turn 1 HTTP ${cm1}"
	else
		t1_reply="$(extract_text "${TMP_DIR}/g10/res_t1.json")"
		jq -n --arg model "$MODEL_NAME" --arg nonce "$nonce" --arg reply "$t1_reply" \
			'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:("Remember this exact reference identifier: " + $nonce + ". Reply with OK.")},{role:"assistant",content:$reply},{role:"user",content:"What was the exact reference identifier I asked you to remember?"}]}' \
			> "${TMP_DIR}/g10/req_t2.json"
		cm2="$(post_json "/v1/chat/completions" "${TMP_DIR}/g10/req_t2.json" "${TMP_DIR}/g10/res_t2.json")"
		if [[ "$cm2" == "200" ]] && check_nonce_recall_response "${TMP_DIR}/g10/res_t2.json" "$nonce"; then
			pass "Gate 10c (multi_turn): 2-turn KV/GDN recalled ${nonce}"
		else
			fail "Gate 10c (multi_turn): HTTP=${cm2} or failed to recall ${nonce}"
		fi
	fi

	# 10d: Real SSE stream
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:48,stream:true,enable_thinking:false,messages:[{role:"user",content:"Say hello in one short sentence."}]}' \
		> "${TMP_DIR}/g10/req_sse.json"
	local csse
	csse="$(post_json "/v1/chat/completions" "${TMP_DIR}/g10/req_sse.json" "${TMP_DIR}/g10/res_sse.txt")"
	if [[ "$csse" == "200" ]] && check_sse_stream_file "${TMP_DIR}/g10/res_sse.txt"; then
		pass "Gate 10d (sse_stream): valid JSON chunks, non-empty delta, finish_reason, and [DONE]"
	else
		fail "Gate 10d (sse_stream): HTTP=${csse} or invalid/incomplete SSE stream"
	fi
}

gate_11_dflash_health_and_accept() {
	mkdir -p "${TMP_DIR}/g11"
	local ck
	ck="$(get_json "/admin/knobs" "${TMP_DIR}/g11/knobs.json")"
	if [[ "$ck" != "200" ]]; then
		fail "Gate 11 (spec_health): GET /admin/knobs returned HTTP ${ck}"
		return
	fi
	local orig_mode has_dflash target_mode
	orig_mode="$(jq -r '.draft_mode // "off"' "${TMP_DIR}/g11/knobs.json" 2>/dev/null || echo "off")"
	has_dflash="$(detect_dflash_available "${TMP_DIR}/g11/knobs.json")"
	if [[ "$has_dflash" == "1" ]]; then
		target_mode="dflash"
	else
		target_mode="hybrid"
	fi
	SAVED_DRAFT_MODE="$orig_mode"

	jq -n --arg dm "$target_mode" '{draft_mode:$dm}' > "${TMP_DIR}/g11/set_mode.json"
	local c_set c_mb="200" c_gen c_met
	c_set="$(post_json "/admin/knobs" "${TMP_DIR}/g11/set_mode.json" "${TMP_DIR}/g11/set_mode_resp.json")"
	if [[ "$c_set" != "200" ]]; then
		fail "Gate 11 (spec_health): POST /admin/knobs draft_mode=${target_mode} returned HTTP ${c_set}"
		return
	fi

	c_mb="$(get_json "/metrics" "${TMP_DIR}/g11/metrics_before.prom")"

	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:128,stream:false,enable_thinking:false,messages:[{role:"user",content:"Write a clean Python function merge_sort(arr) that sorts a list of integers in ascending order and returns a new sorted list. Include type hints and a brief docstring."}]}' \
		> "${TMP_DIR}/g11/req_code.json"
	c_gen="$(post_json "/v1/chat/completions" "${TMP_DIR}/g11/req_code.json" "${TMP_DIR}/g11/res_code.json")"
	c_met="$(get_json "/metrics" "${TMP_DIR}/g11/metrics.prom")"

	jq -n --arg dm "$orig_mode" '{draft_mode:$dm}' > "${TMP_DIR}/g11/restore.json"
	post_json "/admin/knobs" "${TMP_DIR}/g11/restore.json" "${TMP_DIR}/g11/restore_resp.json" >/dev/null || true
	SAVED_DRAFT_MODE=""

	if [[ "$c_mb" != "200" || "$c_gen" != "200" || "$c_met" != "200" ]]; then
		fail "Gate 11 (spec_health/${target_mode}): HTTP mb=${c_mb} gen=${c_gen} metrics=${c_met}"
		return
	fi
	local res=""
	if [[ "$has_dflash" == "1" ]]; then
		if res="$(check_dflash_health_delta_metrics "${TMP_DIR}/g11/metrics_before.prom" "${TMP_DIR}/g11/metrics.prom" "0.40")"; then
			pass "Gate 11 (dflash_health): 128-tok DFlash2 code gen healthy (${res})"
		else
			fail "Gate 11 (dflash_health): /metrics delta contract failed (${res})"
		fi
	else
		if res="$(check_hybrid_health_delta_metrics "${TMP_DIR}/g11/metrics_before.prom" "${TMP_DIR}/g11/metrics.prom" 1)"; then
			pass "Gate 11 (hybrid_health): 128-tok MTP-hybrid code gen healthy (${res})"
		else
			fail "Gate 11 (hybrid_health): /metrics delta contract failed (${res})"
		fi
	fi
}

gate_12_dflash_temp_leviathan_longctx() {
	mkdir -p "${TMP_DIR}/g12"
	local ck orig_mode orig_lev has_dflash target_mode
	ck="$(get_json "/admin/knobs" "${TMP_DIR}/g12/knobs.json")"
	if [[ "$ck" != "200" ]]; then
		fail "Gate 12 (spec_temp_leviathan): GET /admin/knobs returned HTTP ${ck}"
		return
	fi
	orig_mode="$(jq -r '.draft_mode // "off"' "${TMP_DIR}/g12/knobs.json" 2>/dev/null || echo off)"
	orig_lev="$(jq -r '.spec_leviathan_enabled // true' "${TMP_DIR}/g12/knobs.json" 2>/dev/null || echo true)"
	has_dflash="$(detect_dflash_available "${TMP_DIR}/g12/knobs.json")"
	if [[ "$has_dflash" == "1" ]]; then
		target_mode="dflash"
	else
		target_mode="hybrid"
	fi
	SAVED_DRAFT_MODE="$orig_mode"

	jq -n --arg dm "$target_mode" '{draft_mode:$dm,spec_leviathan_enabled:true}' > "${TMP_DIR}/g12/set.json"
	local c_set c_mb="200" c_gen c_ma="200" c_cov c_health
	c_set="$(post_json "/admin/knobs" "${TMP_DIR}/g12/set.json" "${TMP_DIR}/g12/set_resp.json")"
	if [[ "$c_set" != "200" ]]; then
		fail "Gate 12 (spec_temp_leviathan/${target_mode}): POST /admin/knobs returned HTTP ${c_set}"
		return
	fi

	if [[ "$has_dflash" == "0" ]]; then
		c_mb="$(get_json "/metrics" "${TMP_DIR}/g12/metrics_before.prom")"
	fi

	# Build a long repetitive prompt (~2600 tokens) with repeated phrases to exercise
	# >16-token SAM/prompt-lookup staged GDN verify + temperature>0 Leviathan + penalties.
	awk 'BEGIN {
		block = "Section ALPHA-99: The distributed consensus state machine replicates deterministic write-ahead log entries across quorum nodes with monotonic term numbers and commit indices. "
		for (i = 0; i < 110; i++) printf "%s", block
		printf "\nRepeat Section ALPHA-99 verbatim three times and then summarize it in 3 bullet points."
	}' > "${TMP_DIR}/g12/prompt.txt"
	jq -n --arg model "$MODEL_NAME" --rawfile prompt "${TMP_DIR}/g12/prompt.txt" \
		'{model:$model,temperature:0.7,top_p:0.95,top_k:20,presence_penalty:0.5,max_tokens:128,stream:false,enable_thinking:false,messages:[{role:"user",content:$prompt}]}' \
		> "${TMP_DIR}/g12/req.json"

	c_gen="$(post_json "/v1/chat/completions" "${TMP_DIR}/g12/req.json" "${TMP_DIR}/g12/res.json")"
	if [[ "$has_dflash" == "0" ]]; then
		c_ma="$(get_json "/metrics" "${TMP_DIR}/g12/metrics_after.prom")"
	fi
	c_cov="$(get_json "/debug/kernel-coverage" "${TMP_DIR}/g12/cov.json")"
	c_health="$(get_json "/health" "${TMP_DIR}/g12/health.json")"

	jq -n --arg dm "$orig_mode" --argjson lev "$orig_lev" '{draft_mode:$dm,spec_leviathan_enabled:$lev}' > "${TMP_DIR}/g12/restore.json"
	post_json "/admin/knobs" "${TMP_DIR}/g12/restore.json" "${TMP_DIR}/g12/restore_resp.json" >/dev/null || true
	SAVED_DRAFT_MODE=""

	if [[ "$c_mb" != "200" || "$c_gen" != "200" || "$c_ma" != "200" || "$c_cov" != "200" || "$c_health" != "200" ]]; then
		fail "Gate 12 (spec_temp_leviathan/${target_mode}): HTTP mb=${c_mb} gen=${c_gen} ma=${c_ma} cov=${c_cov} health=${c_health}"
		return
	fi
	local content faults alarms delta_res="dflash_mode"
	content="$(jq -r '.choices[0].message.content // .choices[0].message.reasoning_content // ""' "${TMP_DIR}/g12/res.json" 2>/dev/null || true)"
	faults="$(jq -r '.faulted_jobs // -1' "${TMP_DIR}/g12/cov.json" 2>/dev/null || echo -1)"
	alarms="$(jq -r '.wiring_alarms_total // -1' "${TMP_DIR}/g12/health.json" 2>/dev/null || echo -1)"
	if [[ "$has_dflash" == "0" ]]; then
		if ! delta_res="$(check_hybrid_health_delta_metrics "${TMP_DIR}/g12/metrics_before.prom" "${TMP_DIR}/g12/metrics_after.prom" 1)"; then
			fail "Gate 12 (spec_temp_leviathan/${target_mode}): /metrics delta contract failed (${delta_res})"
			return
		fi
	fi
	if [[ -n "$content" && "$faults" == "0" && "$alarms" == "0" ]]; then
		pass "Gate 12 (spec_temp_leviathan/${target_mode}): temp=0.7+penalties+longctx staged verify clean (faults=0, alarms=0, ${delta_res})"
	else
		fail "Gate 12 (spec_temp_leviathan/${target_mode}): unhealthy (content_len=${#content}, faults=${faults}, alarms=${alarms})"
	fi
}

gate_13_multi_chunk_prefill_exact_recall() {
	mkdir -p "${TMP_DIR}/g13"
	local target_path="/workspace/project-7741"
	local chunk2_marker="CHECKPOINT-9918"

	# Build a >10,000-token multi-chunk prefill (> chunk_size=8192, forcing 2+ prefill chunks)
	# with target_path in Chunk 1 and chunk2_marker in Chunk 2.
	awk -v tp="$target_path" -v cm="$chunk2_marker" 'BEGIN {
		filler = "Audit record: distributed telemetry pipeline verified block checksums, replicated shard metadata across storage nodes, and flushed WAL segments cleanly.\n"
		printf "Primary workspace path: %s\n", tp
		for (i = 0; i < 430; i++) printf "%s", filler
		printf "Secondary checkpoint marker: %s\n", cm
		for (i = 0; i < 50; i++) printf "%s", filler
		printf "\nRepeat the exact primary workspace path from the beginning of this document verbatim. Output ONLY the path."
	}' > "${TMP_DIR}/g13/prompt.txt"
	jq -n --arg model "$MODEL_NAME" --rawfile prompt "${TMP_DIR}/g13/prompt.txt" \
		'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:$prompt}]}' \
		> "${TMP_DIR}/g13/req.json"

	local c_gen c_cov c_health
	c_gen="$(post_json "/v1/chat/completions" "${TMP_DIR}/g13/req.json" "${TMP_DIR}/g13/res.json")"
	c_cov="$(get_json "/debug/kernel-coverage" "${TMP_DIR}/g13/cov.json")"
	c_health="$(get_json "/health" "${TMP_DIR}/g13/health.json")"

	if [[ "$c_gen" != "200" || "$c_cov" != "200" || "$c_health" != "200" ]]; then
		fail "Gate 13 (multi_chunk_prefill_recall): HTTP gen=${c_gen} cov=${c_cov} health=${c_health}"
		return
	fi
	local content faults alarms
	content="$(jq -r '.choices[0].message.content // .choices[0].message.reasoning_content // ""' "${TMP_DIR}/g13/res.json" 2>/dev/null || true)"
	faults="$(jq -r '.faulted_jobs // -1' "${TMP_DIR}/g13/cov.json" 2>/dev/null || echo -1)"
	alarms="$(jq -r '.wiring_alarms_total // -1' "${TMP_DIR}/g13/health.json" 2>/dev/null || echo -1)"
	if [[ "$content" == *"$target_path"* && "$faults" == "0" && "$alarms" == "0" ]]; then
		pass "Gate 13 (multi_chunk_prefill_recall): >10K-tok multi-chunk prefill recalled ${target_path} verbatim (faults=0, alarms=0)"
	else
		fail "Gate 13 (multi_chunk_prefill_recall): failed (recalled=$( [[ "$content" == *"$target_path"* ]] && echo yes || echo no ), faults=${faults}, alarms=${alarms})"
	fi
}

gate_14_pf8k_hex_word_and_mtp_telemetry() {
	mkdir -p "${TMP_DIR}/g14"
	local hex_needle="0x04a7780b"
	local word_needle="VERBATIM-CEDAR-8391"

	# 14a: >= 8K-token prompt (pf_8k) embedding both a hex checksum and a word needle.
	awk -v hx="$hex_needle" -v wd="$word_needle" 'BEGIN {
		filler = "Ledger entry: archived shard block digest verified cleanly across replica nodes, with monotonic sequence counters and zero checksum mismatches recorded.\n"
		printf "Checksum hex digest: %s\n", hx
		for (i = 0; i < 220; i++) printf "%s", filler
		printf "Keyword needle: %s\n", wd
		for (i = 0; i < 200; i++) printf "%s", filler
		printf "\nOutput ONLY the exact checksum hex digest and exact keyword needle from this document separated by a single space."
	}' > "${TMP_DIR}/g14/prompt_pf8k.txt"
	jq -n --arg model "$MODEL_NAME" --rawfile prompt "${TMP_DIR}/g14/prompt_pf8k.txt" \
		'{model:$model,temperature:0.0,max_tokens:64,stream:false,enable_thinking:false,messages:[{role:"user",content:$prompt}]}' \
		> "${TMP_DIR}/g14/req_pf8k.json"

	local c_pf c_cov c_health
	c_pf="$(post_json "/v1/chat/completions" "${TMP_DIR}/g14/req_pf8k.json" "${TMP_DIR}/g14/res_pf8k.json")"
	c_cov="$(get_json "/debug/kernel-coverage" "${TMP_DIR}/g14/cov.json")"
	c_health="$(get_json "/health" "${TMP_DIR}/g14/health.json")"
	if [[ "$c_pf" != "200" || "$c_cov" != "200" || "$c_health" != "200" ]]; then
		fail "Gate 14a (pf8k_hex_word): HTTP pf8k=${c_pf} cov=${c_cov} health=${c_health}"
	else
		local faults alarms
		faults="$(jq -r '.faulted_jobs // -1' "${TMP_DIR}/g14/cov.json" 2>/dev/null || echo -1)"
		alarms="$(jq -r '.wiring_alarms_total // -1' "${TMP_DIR}/g14/health.json" 2>/dev/null || echo -1)"
		if check_pf8k_hex_and_word_response "${TMP_DIR}/g14/res_pf8k.json" "$hex_needle" "$word_needle" \
			&& [[ "$faults" == "0" && "$alarms" == "0" ]]; then
			pass "Gate 14a (pf8k_hex_word): >=8K-tok prefill recalled ${hex_needle} and ${word_needle} verbatim (faults=0, alarms=0)"
		else
			fail "Gate 14a (pf8k_hex_word): recall/health failed (faults=${faults}, alarms=${alarms})"
		fi
	fi

	# 14b: Per-source MTP draft acceptance/delta telemetry (prose + code/replay; non-zero denominator).
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:96,stream:false,enable_thinking:false,messages:[{role:"user",content:"Write a clear two-paragraph explanation of how write-ahead logging preserves durability across crashes."}]}' \
		> "${TMP_DIR}/g14/req_prose.json"
	local c_mb c_prose c_mp c_code c_ma
	c_mb="$(get_json "/metrics" "${TMP_DIR}/g14/m_before_prose.prom")"
	c_prose="$(post_json "/v1/chat/completions" "${TMP_DIR}/g14/req_prose.json" "${TMP_DIR}/g14/res_prose.json")"
	c_mp="$(get_json "/metrics" "${TMP_DIR}/g14/m_after_prose.prom")"
	if [[ "$c_mb" != "200" || "$c_prose" != "200" || "$c_mp" != "200" ]]; then
		fail "Gate 14b (mtp_delta_prose): HTTP mb=${c_mb} gen=${c_prose} mp=${c_mp}"
	else
		local prose_res=""
		if prose_res="$(check_mtp_source_delta_metrics "${TMP_DIR}/g14/m_before_prose.prom" "${TMP_DIR}/g14/m_after_prose.prom" 1 "prose")"; then
			pass "Gate 14b (mtp_delta_prose): non-zero MTP draft delta (${prose_res})"
		else
			fail "Gate 14b (mtp_delta_prose): telemetry contract failed (${prose_res})"
		fi
	fi

	cat > "${TMP_DIR}/g14/prompt_code_replay.txt" <<'EOF'
Repeat the exact function below verbatim:
```
def normalize_scores(values: list[float]) -> list[float]:
    total = sum(values)
    if total <= 0.0:
        return [0.0 for _ in values]
    return [v / total for v in values]
```
EOF
	jq -n --arg model "$MODEL_NAME" --rawfile prompt "${TMP_DIR}/g14/prompt_code_replay.txt" \
		'{model:$model,temperature:0.0,seed:42,max_tokens:96,stream:false,enable_thinking:false,messages:[{role:"user",content:$prompt}]}' \
		> "${TMP_DIR}/g14/req_code_replay.json"
	c_code="$(post_json "/v1/chat/completions" "${TMP_DIR}/g14/req_code_replay.json" "${TMP_DIR}/g14/res_code_replay.json")"
	c_ma="$(get_json "/metrics" "${TMP_DIR}/g14/m_after_code.prom")"
	if [[ "$c_mp" != "200" || "$c_code" != "200" || "$c_ma" != "200" ]]; then
		fail "Gate 14b (mtp_delta_code_replay): HTTP mp=${c_mp} gen=${c_code} ma=${c_ma}"
	else
		local code_res=""
		if code_res="$(check_mtp_source_delta_metrics "${TMP_DIR}/g14/m_after_prose.prom" "${TMP_DIR}/g14/m_after_code.prom" 1 "code_replay")"; then
			pass "Gate 14b (mtp_delta_code_replay): non-zero MTP draft delta (${code_res})"
		else
			fail "Gate 14b (mtp_delta_code_replay): telemetry contract failed (${code_res})"
		fi
	fi
}

gate_15_prod_matrix_coherence_and_alarms() {
	mkdir -p "${TMP_DIR}/g15"
	local xid_before xid_after xid_note
	xid_before="$(snapshot_dmesg_xids)"

	# 15a: 2-turn shared-prefix chat (>= 600 tok shared system prompt, Turn A + Turn B)
	awk 'BEGIN {
		para = "Architecture invariant: replicated state machines maintain deterministic log replay, bounded memory allocation, explicit version checks across handoffs, and strict context isolation for concurrent slots. "
		for (i = 0; i < 32; i++) printf "%s", para
	}' > "${TMP_DIR}/g15/sys_prompt.txt"
	jq -n --arg model "$MODEL_NAME" --rawfile sys "${TMP_DIR}/g15/sys_prompt.txt" \
		'{model:$model,temperature:0.0,max_tokens:256,stream:false,enable_thinking:false,messages:[{role:"system",content:$sys},{role:"user",content:"Summarize the core reliability invariants in two concise bullet points."}]}' \
		> "${TMP_DIR}/g15/req_t1.json"
	local ct1 ct2 t1_txt t1_res t2_res
	ct1="$(post_json "/v1/chat/completions" "${TMP_DIR}/g15/req_t1.json" "${TMP_DIR}/g15/res_t1.json")"
	if [[ "$ct1" != "200" ]]; then
		fail "Gate 15a (prod_matrix_prefix): Turn A HTTP ${ct1}"
	else
		jq -r '(.choices[0].message.reasoning_content // "") + "\n" + (.choices[0].message.content // "")' \
			"${TMP_DIR}/g15/res_t1.json" > "${TMP_DIR}/g15/t1.txt" 2>/dev/null || : > "${TMP_DIR}/g15/t1.txt"
		t1_txt="$(extract_text "${TMP_DIR}/g15/res_t1.json")"
		jq -n --arg model "$MODEL_NAME" --rawfile sys "${TMP_DIR}/g15/sys_prompt.txt" --arg a1 "$t1_txt" \
			'{model:$model,temperature:0.0,max_tokens:256,stream:false,enable_thinking:false,messages:[{role:"system",content:$sys},{role:"user",content:"Summarize the core reliability invariants in two concise bullet points."},{role:"assistant",content:$a1},{role:"user",content:"Which invariant prevents cross-request contamination under concurrency?"}]}' \
			> "${TMP_DIR}/g15/req_t2.json"
		ct2="$(post_json "/v1/chat/completions" "${TMP_DIR}/g15/req_t2.json" "${TMP_DIR}/g15/res_t2.json")"
		if [[ "$ct2" != "200" ]]; then
			fail "Gate 15a (prod_matrix_prefix): Turn B HTTP ${ct2}"
		else
			jq -r '(.choices[0].message.reasoning_content // "") + "\n" + (.choices[0].message.content // "")' \
				"${TMP_DIR}/g15/res_t2.json" > "${TMP_DIR}/g15/t2.txt" 2>/dev/null || : > "${TMP_DIR}/g15/t2.txt"
			if t1_res="$(check_prod_matrix_text_file "${TMP_DIR}/g15/t1.txt" "turnA")" \
				&& t2_res="$(check_prod_matrix_text_file "${TMP_DIR}/g15/t2.txt" "turnB")"; then
				pass "Gate 15a (prod_matrix_prefix): >=600-tok 2-turn shared prefix coherent (${t1_res}, ${t2_res})"
			else
				fail "Gate 15a (prod_matrix_prefix): coherence failure (${t1_res:-fail} ${t2_res:-})"
			fi
		fi
	fi

	# 15b: Streaming /v1/responses (enable_thinking=true, temperature=0.6, max_output_tokens=512)
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,input:"Explain how two-phase commit ensures atomicity across distributed shards, then list one limitation.",stream:true,enable_thinking:true,temperature:0.6,max_output_tokens:512}' \
		> "${TMP_DIR}/g15/req_resp.json"
	local cr resp_res=""
	cr="$(post_json "/v1/responses" "${TMP_DIR}/g15/req_resp.json" "${TMP_DIR}/g15/res_resp.sse")"
	if [[ "$cr" != "200" ]]; then
		fail "Gate 15b (prod_matrix_responses_stream): /v1/responses HTTP ${cr}"
	else
		if extract_responses_sse_text "${TMP_DIR}/g15/res_resp.sse" "${TMP_DIR}/g15/resp_stream.txt" \
			&& resp_res="$(check_prod_matrix_text_file "${TMP_DIR}/g15/resp_stream.txt" "responses_sse")"; then
			pass "Gate 15b (prod_matrix_responses_stream): thinking stream clean (0 dup openers, 0 loops, ${resp_res})"
		else
			fail "Gate 15b (prod_matrix_responses_stream): stream check failed (${resp_res:-empty_or_unparseable_sse})"
		fi
	fi

	# 15c: Concurrent bsz=2 coherence
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:160,stream:false,enable_thinking:false,messages:[{role:"user",content:"Explain in 2 sentences why checksums matter in storage systems."}]}' \
		> "${TMP_DIR}/g15/req_c1.json"
	jq -n --arg model "$MODEL_NAME" \
		'{model:$model,temperature:0.0,max_tokens:160,stream:false,enable_thinking:false,messages:[{role:"user",content:"Explain in 2 sentences why write-ahead logs matter in databases."}]}' \
		> "${TMP_DIR}/g15/req_c2.json"
	post_json "/v1/chat/completions" "${TMP_DIR}/g15/req_c1.json" "${TMP_DIR}/g15/res_c1.json" > "${TMP_DIR}/g15/c1.code" &
	local cp1=$!
	post_json "/v1/chat/completions" "${TMP_DIR}/g15/req_c2.json" "${TMP_DIR}/g15/res_c2.json" > "${TMP_DIR}/g15/c2.code" &
	local cp2=$!
	wait "$cp1" "$cp2" || true
	local cc1 cc2 fr1 fr2 c1_res="" c2_res=""
	cc1="$(cat "${TMP_DIR}/g15/c1.code" 2>/dev/null || printf '000')"
	cc2="$(cat "${TMP_DIR}/g15/c2.code" 2>/dev/null || printf '000')"
	if [[ "$cc1" != "200" || "$cc2" != "200" ]]; then
		fail "Gate 15c (prod_matrix_bsz2): HTTP c1=${cc1} c2=${cc2}"
	else
		fr1="$(jq -r '.choices[0].finish_reason // ""' "${TMP_DIR}/g15/res_c1.json" 2>/dev/null || true)"
		fr2="$(jq -r '.choices[0].finish_reason // ""' "${TMP_DIR}/g15/res_c2.json" 2>/dev/null || true)"
		jq -r '(.choices[0].message.reasoning_content // "") + "\n" + (.choices[0].message.content // "")' \
			"${TMP_DIR}/g15/res_c1.json" > "${TMP_DIR}/g15/c1.txt" 2>/dev/null || : > "${TMP_DIR}/g15/c1.txt"
		jq -r '(.choices[0].message.reasoning_content // "") + "\n" + (.choices[0].message.content // "")' \
			"${TMP_DIR}/g15/res_c2.json" > "${TMP_DIR}/g15/c2.txt" 2>/dev/null || : > "${TMP_DIR}/g15/c2.txt"
		if ! is_bad_finish_reason "$fr1" && ! is_bad_finish_reason "$fr2" \
			&& c1_res="$(check_prod_matrix_text_file "${TMP_DIR}/g15/c1.txt" "bsz2_lane1")" \
			&& c2_res="$(check_prod_matrix_text_file "${TMP_DIR}/g15/c2.txt" "bsz2_lane2")"; then
			pass "Gate 15c (prod_matrix_bsz2): concurrent bsz=2 both 200 coherent (${c1_res}, ${c2_res})"
		else
			fail "Gate 15c (prod_matrix_bsz2): failed (fr1=${fr1} fr2=${fr2} ${c1_res} ${c2_res})"
		fi
	fi

	# 15d: Hard assertions on /health, /metrics, and dmesg Xid delta
	local ch cm alarm_res="" xid_ok=1
	ch="$(get_json "/health" "${TMP_DIR}/g15/health.json")"
	cm="$(get_json "/metrics" "${TMP_DIR}/g15/metrics.prom")"
	xid_after="$(snapshot_dmesg_xids)"
	if [[ "$xid_before" == "unavailable" || "$xid_after" == "unavailable" ]]; then
		xid_note="xid_check=unavailable"
	else
		local new_xids=$((xid_after - xid_before))
		xid_note="new_xids=${new_xids}"
		if (( new_xids > 0 )); then
			xid_ok=0
		fi
	fi
	if [[ "$ch" != "200" || "$cm" != "200" ]]; then
		fail "Gate 15d (prod_matrix_alarms): HTTP health=${ch} metrics=${cm} (${xid_note})"
	elif (( xid_ok == 0 )); then
		fail "Gate 15d (prod_matrix_alarms): detected new NVIDIA Xid in dmesg (${xid_note})"
	elif alarm_res="$(check_prod_matrix_health_and_metrics "${TMP_DIR}/g15/health.json" "${TMP_DIR}/g15/metrics.prom")"; then
		pass "Gate 15d (prod_matrix_alarms): zero alarms/faults/desync (${alarm_res}, ${xid_note})"
	else
		fail "Gate 15d (prod_matrix_alarms): contract failed (${alarm_res}, ${xid_note})"
	fi

	# 15e: Vision coherence check when /health advertises "vision" capability
	local has_vision="invalid"
	if [[ "$ch" == "200" ]]; then
		has_vision="$(parse_health_has_vision "${TMP_DIR}/g15/health.json")"
	fi
	if [[ "$ch" != "200" ]]; then
		fail "Gate 15e (prod_matrix_vision): cannot probe vision capability (health HTTP ${ch})"
	elif [[ "$has_vision" == "invalid" ]]; then
		fail "Gate 15e (prod_matrix_vision): invalid /health JSON or capabilities field"
	elif [[ "$has_vision" == "true" ]]; then
		# Embedded valid 64x64 8-bit RGB high-contrast 8x8 B/W checkerboard + RGB stripes PNG (195 bytes)
		# Exercises high-frequency contrast paths (catches FP16 overflow that flat solid colors hide).
		local vision_png_b64="iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAiklEQVRo3u3XQQqAMBAEwR3//+f1A/HkoTPQddQgNAuJye7OSZLj89vWP1POAJoBNANo+Xpx237/tb5+AgbQDKAZQEvLfu994FYG0Ayg1Qd4H6AZQDOAZgAt+/8bqPoJGEAzgGYAzQBapvworp+AATQDaAbQDKDVB2TK/yXqJ2AAzQCaATQDaPUBL6RrM3Fa1mxRAAAAAElFTkSuQmCC"
		jq -n --arg model "$MODEL_NAME" --arg b64 "$vision_png_b64" \
			'{model:$model,temperature:0.0,max_tokens:48,stream:false,enable_thinking:false,messages:[{role:"user",content:[{type:"text",text:"Describe the colors and pattern in this image briefly."},{type:"image_url",image_url:{url:("data:image/png;base64," + $b64)}}]}]}' \
			> "${TMP_DIR}/g15/req_vision.json"
		local cv v_fr v_res=""
		cv="$(post_json "/v1/chat/completions" "${TMP_DIR}/g15/req_vision.json" "${TMP_DIR}/g15/res_vision.json")"
		if [[ "$cv" != "200" ]]; then
			fail "Gate 15e (prod_matrix_vision): HTTP ${cv}"
		else
			v_fr="$(jq -r '.choices[0].finish_reason // ""' "${TMP_DIR}/g15/res_vision.json" 2>/dev/null || true)"
			jq -r '(.choices[0].message.reasoning_content // "") + "\n" + (.choices[0].message.content // "")' \
				"${TMP_DIR}/g15/res_vision.json" > "${TMP_DIR}/g15/vision.txt" 2>/dev/null || : > "${TMP_DIR}/g15/vision.txt"
			if ! is_bad_finish_reason "$v_fr" && v_res="$(check_prod_matrix_text_file "${TMP_DIR}/g15/vision.txt" "vision")"; then
				pass "Gate 15e (prod_matrix_vision): vision 200 coherent, 0 <unk> collapse, 0 loops (${v_res})"
			else
				fail "Gate 15e (prod_matrix_vision): failed (fr=${v_fr} ${v_res:-fail})"
			fi
		fi
	else
		pass "Gate 15e (prod_matrix_vision): N/A (/health capabilities does not advertise vision)"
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
