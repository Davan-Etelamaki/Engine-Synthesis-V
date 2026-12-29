#!/usr/bin/env bash
# Zero-Python multimodal image HTTP E2E gate for Engine-Synthesis-V.
# Pure bash + curl + jq + POSIX utilities (base64, od, cmp, awk, grep).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COHERENCE_BIN="${SCRIPT_DIR}/../../tools/image_coherence_check"
BASE_URL="${BASE_URL:-http://127.0.0.1:8888}"
API_KEY="${API_KEY:-}"
EXPECT_MODEL=""
LIVE_GEN_MODEL=""
CURL_TIMEOUT="${CURL_TIMEOUT:-30}"
SELF_TEST=0

usage() {
	cat <<'EOF'
Usage: e2e_image_multimodal.sh [OPTIONS]

Pure bash multimodal image HTTP contract verifier.

Options:
  --url URL                Server base URL (default: http://127.0.0.1:8888)
  --api-key KEY            Optional Bearer API key
  --expect-model NAME      Assert NAME appears in GET /v1/image/models
  --live-gen-model NAME    Run live load/generate/edit/sdapi/unload probes against NAME
  --timeout SEC            Per-request curl timeout in seconds (default: 30)
  --self-test              Run coherence/diff/alpha positive + sabotage checks
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--url) BASE_URL="$2"; shift 2 ;;
		--api-key) API_KEY="$2"; shift 2 ;;
		--expect-model) EXPECT_MODEL="$2"; shift 2 ;;
		--live-gen-model) LIVE_GEN_MODEL="$2"; shift 2 ;;
		--timeout) CURL_TIMEOUT="$2"; shift 2 ;;
		--self-test) SELF_TEST=1; shift ;;
		-h|--help) usage; exit 0 ;;
		*) echo "Unknown option: $1" >&2; exit 2 ;;
	esac
done

BASE_URL="${BASE_URL%/}"

# Require pure CLI tooling only.
for bin in curl jq base64 od cmp awk grep; do
	command -v "$bin" >/dev/null 2>&1 || {
		echo "FATAL: required utility not found: ${bin}" >&2
		exit 2
	}
done

AUTH_ARGS=()
if [[ -n "$API_KEY" ]]; then
	AUTH_ARGS=(-H "Authorization: Bearer ${API_KEY}")
fi

# Valid 16x16 8-bit RGB PNG (bright 8x8 centered square on dark ground) verified with exact CRC32/Adler-32.
FIXTURE_PNG_B64='iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAADG0lEQVR4AQEQA+/8ABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEAAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEAAQEBAQEBAQEBAQEBDw8PDw8PDw8PDw8PDw8PDw8PDw8PDw8PAQEBAQEBAQEBAQEBAAEBAQEBAQEBAQEBAQ8PDw8PDw8PDw8PDw8PDw8PDw8PDw8PDwEBAQEBAQEBAQEBAQABAQEBAQEBAQEBAQEPDw8PDw8PDw8PDw8PDw8PDw8PDw8PDw8BAQEBAQEBAQEBAQEAAQEBAQEBAQEBAQEBDw8PDw8PDw8PDw8PDw8PDw8PDw8PDw8PAQEBAQEBAQEBAQEBAAEBAQEBAQEBAQEBAQ8PDw8PDw8PDw8PDw8PDw8PDw8PDw8PDwEBAQEBAQEBAQEBAQABAQEBAQEBAQEBAQEPDw8PDw8PDw8PDw8PDw8PDw8PDw8PDw8BAQEBAQEBAQEBAQEAAQEBAQEBAQEBAQEBDw8PDw8PDw8PDw8PDw8PDw8PDw8PDw8PAQEBAQEBAQEBAQEBAAEBAQEBAQEBAQEBAQ8PDw8PDw8PDw8PDw8PDw8PDw8PDw8PDwEBAQEBAQEBAQEBAQABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEAAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQENZm2AEJE4yhAAAAAElFTkSuQmCC'

PNG_MAGIC_HEX='89504e470d0a1a0a'

PASS=0
FAIL=0
LOADED_LIVE_MODEL=""

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/esv_img_e2e_XXXXXX")"
cleanup() {
	local exit_rc=$?
	local cleanup_rc=0
	if [[ -n "$LOADED_LIVE_MODEL" ]]; then
		local unload_body="${TMP_DIR}/cleanup_unload.json"
		local unload_resp="${TMP_DIR}/cleanup_unload_resp.json"
		local unload_code="000"
		if jq -n --arg m "$LOADED_LIVE_MODEL" '{model:$m}' > "$unload_body" 2>/dev/null; then
			set +e
			unload_code="$(curl -sS --max-time "$CURL_TIMEOUT" -o "$unload_resp" -w '%{http_code}' \
				-H 'Content-Type: application/json' "${AUTH_ARGS[@]}" \
				-X POST --data-binary "@${unload_body}" \
				"${BASE_URL}/v1/image/models/unload")"
			local curl_rc=$?
			set -e
			if [[ "$curl_rc" -ne 0 || "$unload_code" != "200" ]]; then
				printf '[FAIL] cleanup POST /v1/image/models/unload (%s) failed: curl_rc=%d http=%s\n' \
					"$LOADED_LIVE_MODEL" "$curl_rc" "$unload_code" >&2
				cleanup_rc=1
			fi
		else
			printf '[FAIL] cleanup failed to build unload JSON for %s\n' "$LOADED_LIVE_MODEL" >&2
			cleanup_rc=1
		fi
		LOADED_LIVE_MODEL=""
	fi
	rm -rf "$TMP_DIR"
	if [[ "$exit_rc" -eq 0 && "$cleanup_rc" -ne 0 ]]; then
		exit "$cleanup_rc"
	fi
}
trap cleanup EXIT

pass() {
	PASS=$((PASS + 1))
	printf '[PASS] %s\n' "$1"
}

fail() {
	FAIL=$((FAIL + 1))
	printf '[FAIL] %s\n' "$1" >&2
}

is_valid_png_file() {
	local path="$1"
	if [[ ! -s "$path" ]]; then
		return 1
	fi
	local head_hex
	head_hex="$(od -An -N8 -tx1 "$path" | tr -d ' \n\r\t')"
	[[ "$head_hex" == "$PNG_MAGIC_HEX" ]]
}

require_coherence_bin() {
	if [[ ! -x "$COHERENCE_BIN" ]]; then
		echo "FATAL: missing executable coherence gate: ${COHERENCE_BIN}" >&2
		exit 2
	fi
}

verify_png_coherent() {
	local path="$1"
	local min_dim="${2:-256}"
	require_coherence_bin
	if ! is_valid_png_file "$path"; then
		return 1
	fi
	local out rc=0
	set +e
	out="$("$COHERENCE_BIN" < "$path" 2>&1)"
	rc=$?
	set -e
	if [[ "$rc" -ne 0 ]]; then
		printf '  coherence RED (%s): %s\n' "$path" "$out" >&2
		return 1
	fi
	jq -e --argjson md "$min_dim" '.ok == true and (.width >= $md) and (.height >= $md)' <<< "$out" >/dev/null 2>&1
}

verify_rgba_mixed_alpha() {
	local path="$1"
	local min_dim="${2:-256}"
	require_coherence_bin
	if ! is_valid_png_file "$path"; then
		return 1
	fi
	local out rc=0
	set +e
	out="$("$COHERENCE_BIN" < "$path" 2>&1)"
	rc=$?
	set -e
	if [[ "$rc" -ne 0 ]]; then
		return 1
	fi
	jq -e --argjson md "$min_dim" \
		'.ok == true and .channels == 4 and (.width >= $md) and (.height >= $md) and (.alpha_nonzero_frac >= 0.05) and (.alpha_nonzero_frac < 0.999)' \
		<<< "$out" >/dev/null 2>&1
}

verify_png_diff() {
	local path_a="$1"
	local path_b="$2"
	local min_l1="${3:-0.01}"
	require_coherence_bin
	local sa sb out rc=0
	sa="$(stat -c%s "$path_a")"
	sb="$(stat -c%s "$path_b")"
	set +e
	out="$({
		printf '%08x' "$sa" | sed 's/../\\x&/g' | xargs -0 printf
		cat "$path_a"
		printf '%08x' "$sb" | sed 's/../\\x&/g' | xargs -0 printf
		cat "$path_b"
	} | "$COHERENCE_BIN" --diff-stdin --min-l1 "$min_l1" 2>&1)"
	rc=$?
	set -e
	if [[ "$rc" -ne 0 ]]; then
		printf '  diff RED: %s\n' "$out" >&2
		return 1
	fi
	jq -e --argjson ml "$min_l1" '.ok == true and (.l1_norm >= $ml)' <<< "$out" >/dev/null 2>&1
}

run_self_test() {
	require_coherence_bin
	local st_dir
	st_dir="$(mktemp -d)"
	trap 'rm -rf "${st_dir}"' RETURN
	"$COHERENCE_BIN" --emit-fixture portrait_bokeh > "${st_dir}/pb.png"
	"$COHERENCE_BIN" --emit-fixture scene > "${st_dir}/sc_a.png"
	"$COHERENCE_BIN" --emit-fixture scene_alt > "${st_dir}/sc_b.png"
	"$COHERENCE_BIN" --emit-fixture flat > "${st_dir}/flat.png"
	"$COHERENCE_BIN" --emit-fixture noise > "${st_dir}/noise.png"
	"$COHERENCE_BIN" --emit-fixture braided_stripes > "${st_dir}/braid.png"
	"$COHERENCE_BIN" --emit-fixture transparent_rgba > "${st_dir}/trans.png"
	printf '\x89PNG\r\n\x1a\n' > "${st_dir}/magic_only.png"

	verify_png_coherent "${st_dir}/pb.png" 256 || { echo "SELF-TEST FAIL: portrait_bokeh rejected" >&2; return 1; }
	for bad in flat noise braid trans magic_only; do
		if verify_png_coherent "${st_dir}/${bad}.png" 64 >/dev/null 2>&1; then
			echo "SELF-TEST FAIL: sabotage fixture ${bad} was NOT rejected RED" >&2
			return 1
		fi
	done
	verify_png_diff "${st_dir}/sc_a.png" "${st_dir}/sc_b.png" 0.01 || { echo "SELF-TEST FAIL: distinct diff rejected" >&2; return 1; }
	if verify_png_diff "${st_dir}/sc_a.png" "${st_dir}/sc_a.png" 0.01 >/dev/null 2>&1; then
		echo "SELF-TEST FAIL: identical diff was NOT rejected RED" >&2
		return 1
	fi
	if verify_rgba_mixed_alpha "${st_dir}/pb.png" 256 >/dev/null 2>&1; then
		echo "SELF-TEST FAIL: opaque RGB passed RGBA mixed-alpha check" >&2
		return 1
	fi
	if verify_rgba_mixed_alpha "${st_dir}/trans.png" 64 >/dev/null 2>&1; then
		echo "SELF-TEST FAIL: fully transparent RGBA passed mixed-alpha check" >&2
		return 1
	fi
	echo "VERDICT: SELF-TEST GREEN (portrait_bokeh + diff_alt = GREEN, flat/noise/braid/trans/magic_only/diff_same/bad_rgba = RED)"
	return 0
}

# HTTP helper: writes body to $out_file and echoes HTTP status code (or "000" on curl error).
http_req() {
	local method="$1"
	local url="$2"
	local out_file="$3"
	shift 3
	local code
	code="$(curl -sS --max-time "$CURL_TIMEOUT" -o "$out_file" -w '%{http_code}' \
		-X "$method" "${AUTH_ARGS[@]}" "$@" "$url" 2>/dev/null || echo '000')"
	printf '%s' "$code"
}

# Ensure fixture PNG decodes cleanly before hitting server.
FIXTURE_PNG="${TMP_DIR}/fixture.png"
printf '%s' "$FIXTURE_PNG_B64" | base64 -d > "$FIXTURE_PNG"
if ! is_valid_png_file "$FIXTURE_PNG"; then
	echo "FATAL: embedded FIXTURE_PNG_B64 failed PNG magic check" >&2
	exit 2
fi

if (( SELF_TEST == 1 )); then
	run_self_test
	exit $?
fi

# 1. GET /health
check_health() {
	local out="${TMP_DIR}/health.json"
	local code
	code="$(http_req GET "${BASE_URL}/health" "$out")"
	if [[ "$code" != "200" ]]; then
		fail "GET /health expected HTTP 200, got ${code}"
		return
	fi
	if ! jq -e '
		.status == "ok" and
		((.capabilities // []) | index("image_gen") != null) and
		(.wiring_alarms_total == 0) and
		(.image_engine.enabled == true) and
		(.image_engine.stateless == true)
	' "$out" >/dev/null 2>&1; then
		fail "GET /health contract mismatch: $(cat "$out")"
		return
	fi
	pass "GET /health (status=ok, image_gen, wiring_alarms_total=0, image_engine.stateless=true)"
}

# 2. GET /metrics
check_metrics() {
	local out="${TMP_DIR}/metrics.prom"
	local code
	code="$(http_req GET "${BASE_URL}/metrics" "$out")"
	if [[ "$code" != "200" ]]; then
		fail "GET /metrics expected HTTP 200, got ${code}"
		return
	fi
	local res
	res="$(awk '
		/^[[:space:]]*#/ { next }
		/^es_wiring_alarms_total[[:space:]]+0([[:space:]]|$)/ { seen_alarms = 1 }
		/^es_faulted_jobs_total[[:space:]]+0([[:space:]]|$)/ { seen_faults = 1 }
		END {
			if (seen_alarms && seen_faults) print "OK"
			else if (!seen_alarms && !seen_faults) print "MISSING_BOTH"
			else if (!seen_alarms) print "BAD_OR_MISSING_ALARMS"
			else print "BAD_OR_MISSING_FAULTS"
		}
	' "$out")"
	if [[ "$res" != "OK" ]]; then
		fail "GET /metrics check failed: ${res}"
		return
	fi
	pass "GET /metrics (es_wiring_alarms_total=0, es_faulted_jobs_total=0)"
}

# 3. GET /admin, GET /admin/app.js, and modular JS asset
check_admin_ui() {
	local html="${TMP_DIR}/admin.html"
	local js="${TMP_DIR}/admin.js"
	local mod_js="${TMP_DIR}/payload-history.js"
	local code_html code_js code_mod
	code_html="$(http_req GET "${BASE_URL}/admin" "$html")"
	if [[ "$code_html" != "200" ]]; then
		fail "GET /admin expected HTTP 200, got ${code_html}"
	elif grep -q 'Image Studio' "$html" && grep -q 'id="tab-image"' "$html" && grep -q 'id="img_canvas"' "$html"; then
		pass "GET /admin (Image Studio tab and sketch canvas markers present)"
	else
		fail "GET /admin missing Image Studio / tab-image / img_canvas markers"
	fi

	code_js="$(http_req GET "${BASE_URL}/admin/app.js" "$js")"
	if [[ "$code_js" != "200" ]]; then
		fail "GET /admin/app.js expected HTTP 200, got ${code_js}"
	elif grep -q "import '/admin/assets/js/core/boot.js';" "$js"; then
		pass "GET /admin/app.js (ES-module compatibility shim present)"
	else
		fail "GET /admin/app.js missing boot.js module shim import"
	fi

	code_mod="$(http_req GET "${BASE_URL}/admin/assets/js/studio/core/payload-history.js" "$mod_js")"
	if [[ "$code_mod" != "200" ]]; then
		fail "GET /admin/assets/js/studio/core/payload-history.js expected HTTP 200, got ${code_mod}"
	elif grep -q 'imgStudioLoadCatalogs' "$mod_js"; then
		pass "GET /admin/assets/js/studio/core/payload-history.js (imgStudioLoadCatalogs present)"
	else
		fail "GET /admin/assets/js/studio/core/payload-history.js missing imgStudioLoadCatalogs"
	fi
}

# 4. GET /v1/image/{models,loras,embeddings,controlnets,preprocessors,samplers,presets}
PROBE_MODEL=""
check_catalogs() {
	local ep out code key
	for ep in models loras embeddings controlnets preprocessors samplers presets; do
		out="${TMP_DIR}/cat_${ep}.json"
		code="$(http_req GET "${BASE_URL}/v1/image/${ep}" "$out")"
		if [[ "$code" != "200" ]]; then
			fail "GET /v1/image/${ep} expected HTTP 200, got ${code}"
			continue
		fi
		key="$ep"
		if ! jq -e --arg k "$key" '(.[$k] | type) == "array"' "$out" >/dev/null 2>&1; then
			fail "GET /v1/image/${ep} invalid JSON or missing .${key} array"
			continue
		fi
		case "$ep" in
			preprocessors)
				if jq -e '(.preprocessors | length) == 9' "$out" >/dev/null 2>&1; then
					pass "GET /v1/image/preprocessors (9 items)"
				else
					fail "GET /v1/image/preprocessors expected 9 items, got $(jq '.preprocessors | length' "$out")"
				fi
				;;
			samplers)
				if jq -e '(.samplers | length) > 0' "$out" >/dev/null 2>&1; then
					pass "GET /v1/image/samplers (non-empty)"
				else
					fail "GET /v1/image/samplers returned empty array"
				fi
				;;
			presets)
				if jq -e '(.presets | length) > 0' "$out" >/dev/null 2>&1; then
					pass "GET /v1/image/presets (non-empty)"
				else
					fail "GET /v1/image/presets returned empty array"
				fi
				;;
			models)
				pass "GET /v1/image/models (HTTP 200, valid JSON)"
				PROBE_MODEL="$(jq -r 'if (.active_model // "") != "" then .active_model else (.models[0].name // "") end' "$out")"
				if [[ -n "$EXPECT_MODEL" ]]; then
					if jq -e --arg m "$EXPECT_MODEL" 'any(.models[]?; .name == $m)' "$out" >/dev/null 2>&1; then
						pass "GET /v1/image/models contains expected model '${EXPECT_MODEL}'"
					else
						fail "GET /v1/image/models missing expected model '${EXPECT_MODEL}'"
					fi
				fi
				;;
			*)
				pass "GET /v1/image/${ep} (HTTP 200, valid JSON)"
				;;
		esac
	done
}

# 5. POST /v1/image/preprocess for canny, scribble, softedge, lineart, tile
check_preprocessors() {
	local kind body out png_out code
	for kind in canny scribble softedge lineart tile; do
		body="${TMP_DIR}/pre_${kind}_req.json"
		out="${TMP_DIR}/pre_${kind}_resp.json"
		png_out="${TMP_DIR}/pre_${kind}.png"
		jq -n --arg img "$FIXTURE_PNG_B64" --arg pre "$kind" \
			'{image_b64:$img, preprocessor:$pre}' > "$body"
		code="$(http_req POST "${BASE_URL}/v1/image/preprocess" "$out" \
			-H 'Content-Type: application/json' --data-binary "@${body}")"
		if [[ "$code" != "200" ]]; then
			fail "POST /v1/image/preprocess (${kind}) expected HTTP 200, got ${code}: $(cat "$out")"
			continue
		fi
		if ! jq -e '.mime_type == "image/png" and .stateless == true and ((.image_b64 // "") | length) > 0' "$out" >/dev/null 2>&1; then
			fail "POST /v1/image/preprocess (${kind}) invalid response JSON"
			continue
		fi
		if ! jq -r '.image_b64' "$out" | base64 -d > "$png_out" 2>/dev/null; then
			fail "POST /v1/image/preprocess (${kind}) base64 decode failed"
			continue
		fi
		if is_valid_png_file "$png_out"; then
			pass "POST /v1/image/preprocess (${kind}) valid PNG magic"
		else
			fail "POST /v1/image/preprocess (${kind}) decoded bytes lack PNG magic"
		fi
	done
}

# 6. POST /v1/image/refresh
check_refresh() {
	local out="${TMP_DIR}/refresh.json"
	local code
	code="$(http_req POST "${BASE_URL}/v1/image/refresh" "$out" \
		-H 'Content-Type: application/json' -d '{}')"
	if [[ "$code" != "200" ]]; then
		fail "POST /v1/image/refresh expected HTTP 200, got ${code}: $(cat "$out")"
		return
	fi
	if ! jq -e '(.models_count | type) == "number" and (.models_count >= 1) and (.errors | type) == "array" and (.errors | length) == 0' "$out" >/dev/null 2>&1; then
		fail "POST /v1/image/refresh invalid JSON, errors non-empty, or models_count < 1: $(cat "$out")"
		return
	fi
	pass "POST /v1/image/refresh (HTTP 200, models_count>=1, errors=0)"
}

# 7. Default-DENY negative tests (must return HTTP 400, never 500)
expect_400() {
	local label="$1"
	local path="$2"
	local payload="$3"
	local req_file="${TMP_DIR}/neg_req.json"
	local out_file="${TMP_DIR}/neg_resp.json"
	printf '%s' "$payload" > "$req_file"
	local code
	code="$(http_req POST "${BASE_URL}${path}" "$out_file" \
		-H 'Content-Type: application/json' --data-binary "@${req_file}")"
	if [[ "$code" == "400" ]]; then
		pass "Default-DENY 400: ${label}"
	else
		fail "Default-DENY ${label} expected HTTP 400, got ${code}: $(cat "$out_file")"
	fi
}

check_negative_validation() {
	local target_model="${LIVE_GEN_MODEL:-${EXPECT_MODEL:-$PROBE_MODEL}}"
	local bad_model="nonexistent_model_default_deny_sentinel"
	local p

	# /v1/images/generations
	p="$(jq -cn --arg m "$target_model" '{model:$m, prompt:"neg", width:15, height:15, steps:2}')"
	expect_400 "POST /v1/images/generations invalid dims" "/v1/images/generations" "$p"
	# Inject raw JSON exponent 1e308 which overflows f32 to +Inf and triggers is_finite_f32 rejection.
	p="$(jq -cn --arg m "$target_model" '{model:$m, prompt:"neg", width:64, height:64, steps:2, cfg_scale:1}' | sed 's/"cfg_scale":1/"cfg_scale":1e308/')"
	expect_400 "POST /v1/images/generations non-finite cfg_scale" "/v1/images/generations" "$p"
	p="$(jq -cn --arg m "$bad_model" '{model:$m, prompt:"neg", width:64, height:64, steps:2}')"
	expect_400 "POST /v1/images/generations unknown model" "/v1/images/generations" "$p"

	# /v1/images/edits
	p="$(jq -cn --arg m "$target_model" --arg img "$FIXTURE_PNG_B64" '{model:$m, prompt:"neg", image_b64:$img, width:15, height:15, steps:2}')"
	expect_400 "POST /v1/images/edits invalid dims" "/v1/images/edits" "$p"
	p="$(jq -cn --arg m "$target_model" --arg img "$FIXTURE_PNG_B64" '{model:$m, prompt:"neg", image_b64:$img, width:64, height:64, steps:2, cfg_scale:1}' | sed 's/"cfg_scale":1/"cfg_scale":1e308/')"
	expect_400 "POST /v1/images/edits non-finite cfg_scale" "/v1/images/edits" "$p"
	p="$(jq -cn --arg m "$bad_model" --arg img "$FIXTURE_PNG_B64" '{model:$m, prompt:"neg", image_b64:$img, width:64, height:64, steps:2}')"
	expect_400 "POST /v1/images/edits unknown model" "/v1/images/edits" "$p"

	# /sdapi/v1/txt2img
	p="$(jq -cn --arg m "$target_model" '{prompt:"neg", width:15, height:15, steps:2, override_settings:{sd_model_checkpoint:$m}}')"
	expect_400 "POST /sdapi/v1/txt2img invalid dims" "/sdapi/v1/txt2img" "$p"
	p="$(jq -cn --arg m "$target_model" '{prompt:"neg", width:64, height:64, steps:2, cfg_scale:1, override_settings:{sd_model_checkpoint:$m}}' | sed 's/"cfg_scale":1/"cfg_scale":1e308/')"
	expect_400 "POST /sdapi/v1/txt2img non-finite cfg_scale" "/sdapi/v1/txt2img" "$p"
	p="$(jq -cn --arg m "$bad_model" '{prompt:"neg", width:64, height:64, steps:2, override_settings:{sd_model_checkpoint:$m}}')"
	expect_400 "POST /sdapi/v1/txt2img unknown model" "/sdapi/v1/txt2img" "$p"
}

# 8. Optional live generation probes (--live-gen-model NAME)
check_live_generation() {
	local model="$LIVE_GEN_MODEL"
	local req out code supports_rgba

	# Determine RGBA support from /v1/image/models
	supports_rgba="$(jq -r --arg m "$model" '([.models[]? | select(.name == $m) | .supports_rgba] | first) // false' "${TMP_DIR}/cat_models.json" 2>/dev/null || echo 'false')"

	# 8a. Load model
	req="${TMP_DIR}/live_load.json"
	out="${TMP_DIR}/live_load_resp.json"
	jq -n --arg m "$model" '{model:$m}' > "$req"
	code="$(http_req POST "${BASE_URL}/v1/image/models/load" "$out" \
		-H 'Content-Type: application/json' --data-binary "@${req}")"
	if [[ "$code" != "200" ]] || ! jq -e '.loaded == true' "$out" >/dev/null 2>&1; then
		fail "POST /v1/image/models/load (${model}) expected HTTP 200 loaded=true, got ${code}: $(cat "$out")"
		return
	fi
	LOADED_LIVE_MODEL="$model"
	pass "POST /v1/image/models/load (${model})"

	# 8b. OpenAI generations: seed=42 determinism + coherence + 2-prompt sensitivity at 256x256
	local i resp_j png_f
	local live_edit_in="${TMP_DIR}/live_edit_in.png"
	require_coherence_bin
	"$COHERENCE_BIN" --emit-fixture portrait_bokeh > "$live_edit_in"
	local live_edit_in_b64
	live_edit_in_b64="$(base64 -w0 "$live_edit_in")"
	req="${TMP_DIR}/live_gen_det.json"
	jq -n --arg m "$model" '{model:$m, prompt:"portrait of a ceramic teapot on a sunlit wooden table", size:"256x256", steps:4, seed:42, output_format:"png", response_format:"b64_json"}' > "$req"
	local det_ok=1
	for i in 1 2; do
		resp_j="${TMP_DIR}/live_gen_${i}.json"
		png_f="${TMP_DIR}/live_gen_${i}.png"
		code="$(http_req POST "${BASE_URL}/v1/images/generations" "$resp_j" \
			-H 'Content-Type: application/json' --data-binary "@${req}")"
		if [[ "$code" != "200" ]] || ! jq -e '.stateless == true and ((.data[0].b64_json // "") | length) > 0' "$resp_j" >/dev/null 2>&1; then
			fail "POST /v1/images/generations run ${i} expected HTTP 200 b64_json, got ${code}: $(cat "$resp_j")"
			det_ok=0
			break
		fi
		jq -r '.data[0].b64_json' "$resp_j" | base64 -d > "$png_f"
		if ! verify_png_coherent "$png_f" 256; then
			fail "POST /v1/images/generations run ${i} failed coherence check at >=256x256"
			det_ok=0
			break
		fi
	done
	if (( det_ok == 1 )); then
		if cmp -s "${TMP_DIR}/live_gen_1.png" "${TMP_DIR}/live_gen_2.png"; then
			pass "POST /v1/images/generations (coherent 256x256 RGB PNG, seed=42 deterministic)"
		else
			fail "POST /v1/images/generations seed=42 determinism mismatch"
		fi
		# 2-prompt sensitivity check via --diff-stdin
		local alt_req="${TMP_DIR}/live_gen_alt.json"
		local alt_resp="${TMP_DIR}/live_gen_alt_resp.json"
		local alt_png="${TMP_DIR}/live_gen_alt.png"
		jq -n --arg m "$model" '{model:$m, prompt:"stormy ocean lighthouse with dark cliffs at twilight", size:"256x256", steps:4, seed:42, output_format:"png", response_format:"b64_json"}' > "$alt_req"
		code="$(http_req POST "${BASE_URL}/v1/images/generations" "$alt_resp" \
			-H 'Content-Type: application/json' --data-binary "@${alt_req}")"
		if [[ "$code" == "200" ]] && jq -e '.stateless == true and ((.data[0].b64_json // "") | length) > 0' "$alt_resp" >/dev/null 2>&1; then
			jq -r '.data[0].b64_json' "$alt_resp" | base64 -d > "$alt_png"
			if verify_png_coherent "$alt_png" 256 && verify_png_diff "${TMP_DIR}/live_gen_1.png" "$alt_png" 0.01; then
				pass "POST /v1/images/generations (2-prompt sensitivity diff >= 0.01)"
			else
				fail "POST /v1/images/generations 2-prompt output failed coherence or diff sensitivity"
			fi
		else
			fail "POST /v1/images/generations prompt-alt expected HTTP 200, got ${code}"
		fi
	fi

	# 8c. Accept: image/png binary PNG coherence check
	local bin_png="${TMP_DIR}/live_gen_bin.png"
	code="$(http_req POST "${BASE_URL}/v1/images/generations" "$bin_png" \
		-H 'Content-Type: application/json' -H 'Accept: image/png' --data-binary "@${req}")"
	if [[ "$code" == "200" ]] && verify_png_coherent "$bin_png" 256; then
		pass "POST /v1/images/generations (Accept: image/png coherent 256x256 PNG)"
	else
		fail "POST /v1/images/generations Accept: image/png expected coherent 256x256 PNG, got HTTP ${code}"
	fi

	# 8d. Optional RGBA background:"transparent" check (requires BOTH alpha==0/low and alpha>=16)
	if [[ "$supports_rgba" == "true" ]]; then
		local rgba_req="${TMP_DIR}/live_gen_rgba.json"
		local rgba_out="${TMP_DIR}/live_gen_rgba_resp.json"
		local rgba_png="${TMP_DIR}/live_gen_rgba.png"
		jq -n --arg m "$model" '{model:$m, prompt:"transparent badge icon", size:"256x256", steps:4, seed:42, background:"transparent", output_format:"png"}' > "$rgba_req"
		code="$(http_req POST "${BASE_URL}/v1/images/generations" "$rgba_out" \
			-H 'Content-Type: application/json' --data-binary "@${rgba_req}")"
		if [[ "$code" == "200" ]] && jq -e '.data[0].channels == 4 and ((.data[0].b64_json // "") | length) > 0' "$rgba_out" >/dev/null 2>&1; then
			jq -r '.data[0].b64_json' "$rgba_out" | base64 -d > "$rgba_png"
			if verify_rgba_mixed_alpha "$rgba_png" 256; then
				pass "POST /v1/images/generations (RGBA coherent transparent PNG, mixed alpha)"
			else
				fail "POST /v1/images/generations RGBA failed coherence or mixed-alpha check"
			fi
		else
			fail "POST /v1/images/generations RGBA expected HTTP 200 channels=4, got ${code}: $(cat "$rgba_out")"
		fi
	fi

	# 8e. A1111 POST /sdapi/v1/txt2img
	local sd_req="${TMP_DIR}/live_sd_txt2img.json"
	local sd_out="${TMP_DIR}/live_sd_txt2img_resp.json"
	local sd_png="${TMP_DIR}/live_sd_txt2img.png"
	jq -n --arg m "$model" '{prompt:"crisp botanical illustration", width:256, height:256, steps:4, seed:42, override_settings:{sd_model_checkpoint:$m}}' > "$sd_req"
	code="$(http_req POST "${BASE_URL}/sdapi/v1/txt2img" "$sd_out" \
		-H 'Content-Type: application/json' --data-binary "@${sd_req}")"
	if [[ "$code" == "200" ]] && jq -e '((.images[0] // "") | length) > 0' "$sd_out" >/dev/null 2>&1; then
		jq -r '.images[0]' "$sd_out" | base64 -d > "$sd_png"
		if verify_png_coherent "$sd_png" 256; then
			pass "POST /sdapi/v1/txt2img (coherent 256x256 PNG in .images[0])"
		else
			fail "POST /sdapi/v1/txt2img decoded .images[0] failed coherence check"
		fi
	else
		fail "POST /sdapi/v1/txt2img expected HTTP 200 with .images[0], got ${code}: $(cat "$sd_out")"
	fi

	# 8f. POST /v1/images/edits (JSON base64; output must be coherent and differ from input)
	local ej_req="${TMP_DIR}/live_edit_json.json"
	local ej_out="${TMP_DIR}/live_edit_json_resp.json"
	local ej_png="${TMP_DIR}/live_edit_json.png"
	jq -n --arg m "$model" --arg img "$live_edit_in_b64" \
		'{model:$m, prompt:"dramatic golden sunset lighting", image_b64:$img, width:256, height:256, steps:4, strength:0.65}' > "$ej_req"
	code="$(http_req POST "${BASE_URL}/v1/images/edits" "$ej_out" \
		-H 'Content-Type: application/json' --data-binary "@${ej_req}")"
	if [[ "$code" == "200" ]] && jq -e '.stateless == true and ((.data[0].b64_json // "") | length) > 0' "$ej_out" >/dev/null 2>&1; then
		jq -r '.data[0].b64_json' "$ej_out" | base64 -d > "$ej_png"
		if verify_png_coherent "$ej_png" 256 && verify_png_diff "$live_edit_in" "$ej_png" 0.01; then
			pass "POST /v1/images/edits (JSON base64 coherent & distinct from input)"
		else
			fail "POST /v1/images/edits (JSON base64) failed coherence or matched input unchanged"
		fi
	else
		fail "POST /v1/images/edits (JSON base64) expected HTTP 200, got ${code}: $(cat "$ej_out")"
	fi

	# 8g. POST /v1/images/edits (multipart/form-data; output must be coherent and differ from input)
	local em_out="${TMP_DIR}/live_edit_mp_resp.json"
	local em_png="${TMP_DIR}/live_edit_mp.png"
	code="$(http_req POST "${BASE_URL}/v1/images/edits" "$em_out" \
		-F "model=${model}" \
		-F "prompt=blue winter snow atmosphere" \
		-F "size=256x256" \
		-F "steps=4" \
		-F "strength=0.65" \
		-F "image=@${live_edit_in};filename=in.png;type=image/png")"
	if [[ "$code" == "200" ]] && jq -e '.stateless == true and ((.data[0].b64_json // "") | length) > 0' "$em_out" >/dev/null 2>&1; then
		jq -r '.data[0].b64_json' "$em_out" | base64 -d > "$em_png"
		if verify_png_coherent "$em_png" 256 && verify_png_diff "$live_edit_in" "$em_png" 0.01; then
			pass "POST /v1/images/edits (multipart/form-data coherent & distinct from input)"
		else
			fail "POST /v1/images/edits (multipart/form-data) failed coherence or matched input unchanged"
		fi
	else
		fail "POST /v1/images/edits (multipart/form-data) expected HTTP 200, got ${code}: $(cat "$em_out")"
	fi

	# 8h. Unload model
	local ul_req="${TMP_DIR}/live_unload.json"
	local ul_out="${TMP_DIR}/live_unload_resp.json"
	jq -n --arg m "$model" '{model:$m}' > "$ul_req"
	code="$(http_req POST "${BASE_URL}/v1/image/models/unload" "$ul_out" \
		-H 'Content-Type: application/json' --data-binary "@${ul_req}")"
	if [[ "$code" == "200" ]] && jq -e '.ok == true' "$ul_out" >/dev/null 2>&1; then
		LOADED_LIVE_MODEL=""
		pass "POST /v1/image/models/unload (${model})"
		local ul_health="${TMP_DIR}/live_unload_health.json"
		local hcode
		hcode="$(http_req GET "${BASE_URL}/health" "$ul_health")"
		if [[ "$hcode" == "200" ]] && jq -e '.image_engine.active_model == "" and .image_engine.resident_bytes == 0' "$ul_health" >/dev/null 2>&1; then
			pass "GET /health after unload (active_model=\"\", resident_bytes=0)"
		else
			fail "GET /health after unload expected active_model=\"\" and resident_bytes=0, got HTTP ${hcode}: $(cat "$ul_health")"
		fi
	else
		fail "POST /v1/image/models/unload (${model}) expected HTTP 200 ok=true, got ${code}: $(cat "$ul_out")"
	fi
}

check_health
check_metrics
check_admin_ui
check_catalogs
check_preprocessors
check_refresh
check_negative_validation
if [[ -n "$LIVE_GEN_MODEL" ]]; then
	check_live_generation
fi

printf 'PASS=%d FAIL=%d\n' "$PASS" "$FAIL"
if (( FAIL > 0 )); then
	exit 1
fi
