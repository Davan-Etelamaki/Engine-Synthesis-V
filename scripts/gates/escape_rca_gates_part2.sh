#!/usr/bin/env bash
# escape_rca_gates_part2.sh — Part 2 of escape_rca_gates.sh (Checks J, K, L + self-test fixtures).
# Sourced by scripts/gates/escape_rca_gates.sh; not intended to be executed directly.

# Check J: ai_edit_compositional_refs_contract
check_ai_edit_compositional_refs_contract() {
    local compose_v="$1/src/server/image_prompt_assist_compose.v"
    local plan_v="$1/src/server/image_prompt_assist_plan.v"
    local srv_v="$1/src/server/image_prompt_assist.v"
    local html="$1/web/admin.html"
    local js="$1/web/admin.js"
    local failed=0 tok="" compose_clean="" plan_clean="" srv_clean="" html_clean="" js_clean=""
    if [[ ! -f "${compose_v}" ]]; then
        echo "FAIL [ai_edit_compositional_refs_contract] missing ${compose_v}" >&2
        failed=1
    else
        compose_clean="$(strip_c_comments "${compose_v}")"
        for tok in parse_prompt_assist_named_refs_ex parse_raw_save_references parse_raw_composite_ops prompt_assist_regions_all_background_labels parse_prompt_assist_workflow_plan_input; do
            if ! _es_contains_ere "${compose_clean}" "fn[[:space:]]+${tok}[[:space:]]*\("; then
                echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_compose.v missing fn ${tok}()" >&2
                failed=1
            fi
        done
        if ! _es_contains_word "${compose_clean}" 'PromptAssistWorkflowStep'; then
            echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_compose.v missing PromptAssistWorkflowStep" >&2
            failed=1
        fi
    fi
    if [[ ! -f "${srv_v}" ]]; then
        echo "FAIL [ai_edit_compositional_refs_contract] missing ${srv_v}" >&2
        failed=1
    else
        srv_clean="$(strip_c_comments "${srv_v}")"
        for tok in named_references save_references composite_ops base_image workflow_plan; do
            if ! _es_contains_word "${srv_clean}" "${tok}"; then
                echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist.v missing '${tok}'" >&2
                failed=1
            fi
        done
    fi
    if [[ ! -f "${plan_v}" ]]; then
        echo "FAIL [ai_edit_compositional_refs_contract] missing ${plan_v}" >&2
        failed=1
    else
        plan_clean="$(strip_c_comments "${plan_v}")"
        if ! _es_contains_ere "${plan_clean}" 'prompt_assist_regions_all_background_labels[[:space:]]*\('; then
            echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_plan.v missing call to prompt_assist_regions_all_background_labels()" >&2
            failed=1
        fi
        if ! _es_contains_ere "${plan_clean}" 'fn[[:space:]]+parse_prompt_assist_region_tuple[[:space:]]*\('; then
            echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_plan.v missing fn parse_prompt_assist_region_tuple()" >&2
            failed=1
        fi
    fi
    if [[ ! -f "${html}" ]]; then
        echo "FAIL [ai_edit_compositional_refs_contract] missing ${html}" >&2
        failed=1
    else
        html_clean="$(strip_html_comments "${html}")"
        for tok in img_ai_edit_workflow_plan img_ai_edit_plan_only_btn; do
            if ! _es_contains_fixed "${html_clean}" "id=\"${tok}\""; then
                echo "FAIL [ai_edit_compositional_refs_contract] web/admin.html missing id=\"${tok}\"" >&2
                failed=1
            fi
        done
    fi
    if [[ ! -f "${js}" ]]; then
        echo "FAIL [ai_edit_compositional_refs_contract] missing ${js}" >&2
        failed=1
    else
        js_clean="$(strip_c_comments "${js}")"
        if ! _es_contains_ere "${js_clean}" '(function[[:space:]]+imgStudioComposeReferenceCanvas[[:space:]]*\(|const[[:space:]]+imgStudioComposeReferenceCanvas[[:space:]]*=)'; then
            echo "FAIL [ai_edit_compositional_refs_contract] web/admin.js missing imgStudioComposeReferenceCanvas" >&2
            failed=1
        fi
        for tok in save_references composite_ops base_image named_references mask_b64 active_controlnets workflow_plan imgStudioPlanAiEditWorkflowOnly; do
            if ! _es_contains_word "${js_clean}" "${tok}"; then
                echo "FAIL [ai_edit_compositional_refs_contract] web/admin.js missing '${tok}'" >&2
                failed=1
            fi
        done
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [ai_edit_compositional_refs_contract]"
}

# Check K: prompt_assist_robust_json_extract_and_retry
check_prompt_assist_robust_json_extract_and_retry() {
    local compose_v="$1/src/server/image_prompt_assist_compose.v"
    local srv_v="$1/src/server/image_prompt_assist.v"
    local failed=0 tok="" compose_clean="" srv_clean="" fmt_fn="" hdl_fn=""
    if [[ ! -f "${compose_v}" ]]; then
        echo "FAIL [prompt_assist_robust_json_extract_and_retry] missing ${compose_v}" >&2
        failed=1
    else
        compose_clean="$(strip_c_comments "${compose_v}")"
        for tok in extract_balanced_json_object sanitize_llm_json_object decode_prompt_assist_json_object; do
            if ! _es_contains_ere "${compose_clean}" "fn[[:space:]]+${tok}[[:space:]]*\("; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] image_prompt_assist_compose.v missing fn ${tok}()" >&2
                failed=1
            fi
        done
    fi
    if [[ ! -f "${srv_v}" ]]; then
        echo "FAIL [prompt_assist_robust_json_extract_and_retry] missing ${srv_v}" >&2
        failed=1
    else
        srv_clean="$(strip_c_comments "${srv_v}")"
        if ! fmt_fn="$(extract_fn_body "format_prompt_assist_response_typed" <<< "${srv_clean}")"; then
            if fmt_fn="$(extract_fn_body "format_prompt_assist_response_ex" <<< "${srv_clean}")"; then :; fi
        fi
        if [[ -z "${fmt_fn}" ]]; then
            echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex not found in ${srv_v}" >&2
            failed=1
        else
            if ! _es_contains_ere "${fmt_fn}" 'decode_prompt_assist_json_object[[:space:]]*\('; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must call decode_prompt_assist_json_object()" >&2
                failed=1
            fi
            if _es_contains_fixed "${fmt_fn}" "!json_candidate.starts_with('{')"; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must not use !json_candidate.starts_with('{')" >&2
                failed=1
            fi
            if ! _es_contains_word "${fmt_fn}" 'parse_error'; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must emit parse_error" >&2
                failed=1
            fi
        fi
        if ! hdl_fn="$(extract_fn_body "handle_image_prompt_assist" <<< "${srv_clean}")"; then
            echo "FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist not found in ${srv_v}" >&2
            failed=1
        else
            if ! _es_contains_word "${hdl_fn}" 'extract_chat_completion_content_with_reason'; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist must call extract_chat_completion_content_with_reason" >&2
                failed=1
            fi
            if ! _es_contains_word "${hdl_fn}" 'finish_reason'; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist must log finish_reason on parse failure" >&2
                failed=1
            fi
        fi
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [prompt_assist_robust_json_extract_and_retry]"
}

# Check L: ref_schema_ui_exl3_and_qwen_forwarding
check_ref_schema_ui_exl3_and_qwen_forwarding() {
    local r="$1" failed=0 tok="" pc="" cc="" jc="" ec="" qc="" vis_fn="" norm_fn="" bp_fn=""
    local plan_v="$1/src/server/image_prompt_assist_plan.v" comp_v="$1/src/server/image_prompt_assist_compose.v"
    local js="$1/web/admin.js" exl3_v="$1/src/diffusion/exl3_linear.v" qwen_v="$1/src/diffusion/pipeline_qwen.v" eng_v="$1/src/diffusion/engine.v"
    local types_v="$1/src/diffusion/types.v" prt_v="$1/src/diffusion/preproc_runtime.v"
    for tok in "${plan_v}" "${comp_v}" "${js}" "${exl3_v}" "${qwen_v}" "${eng_v}" "${types_v}" "${prt_v}"; do
        [[ -f "${tok}" ]] || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] missing ${tok}" >&2; return 1; }
    done
    pc="$(strip_c_comments "${plan_v}")"
    for tok in '"base_image":"original"' '"save_references":[]' '"composite_ops":[]' '"workflow_plan":[]' '"current_step_index":0'; do
        _es_contains_fixed "${pc}" "${tok}" || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] plan.v missing ${tok}" >&2; failed=1; }
    done
    if vis_fn="$(extract_fn_body "build_prompt_assist_vision_content" <<< "${pc}")"; then :; fi
    _es_has_vision_label_before_url "${vis_fn}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] build_prompt_assist_vision_content missing inline Image label before image_url" >&2; failed=1; }
    if norm_fn="$(extract_fn_body "normalize_plan_edit" <<< "${pc}")"; then :; fi
    _es_contains_fixed "${norm_fn}" 'input.has_composite_ops' && _es_contains_fixed "${norm_fn}" "'composite'" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] normalize_plan_edit must preserve 'composite' on input.has_composite_ops" >&2; failed=1; }
    cc="$(strip_c_comments "${comp_v}")"
    for tok in parse_prompt_assist_ref_images_dedup build_prompt_assist_image_manifest pixel_coords_gt_1 composite_op_dropped; do
        _es_contains_fixed "${cc}" "${tok}" || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] compose.v missing ${tok}" >&2; failed=1; }
    done
    jc="$(strip_c_comments "${js}")"
    for tok in imgStudioUnionHarmonizeMaskRegions harmonizeRegions skippedOps 'genDrawer.open = true' imgStudioUserEditedCfg img_edit_resize_mode imgStudioReadyPreprocModes; do
        _es_contains_fixed "${jc}" "${tok}" || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] web/admin.js missing ${tok}" >&2; failed=1; }
    done
    if bp_fn="$(extract_fn_body "imgStudioBuildPayload" <<< "${jc}")"; then :; fi
    _es_contains_fixed "${bp_fn}" 'payload.strength =' \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] imgStudioBuildPayload missing payload.strength =" >&2; failed=1; }
    ec="$(strip_c_comments "${exl3_v}")"
    _es_contains_fixed "${ec}" '0x00DCD12D' && _es_contains_fixed "${ec}" 'exl3_validate_suh_svh_meta' \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] exl3_linear.v missing 0x00DCD12D or exl3_validate_suh_svh_meta" >&2; failed=1; }
    qc="$(strip_c_comments "${qwen_v}")"
    _es_contains_fixed "${qc}" '...req.base' \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] pipeline_qwen.v missing ...req.base" >&2; failed=1; }
    _es_contains_fixed_file "${eng_v}" 'mask_feather=0' \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] engine.v missing single-feather mask_feather=0 contract" >&2; failed=1; }
    local tc="" ptc=""
    tc="$(strip_c_comments "${types_v}")"
    ptc="$(strip_c_comments "${prt_v}")"
    _es_contains_word "${tc}" 'EditResizeMode' && _es_contains_word "${tc}" 'parse_edit_resize_mode' \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] types.v missing EditResizeMode or parse_edit_resize_mode" >&2; failed=1; }
    _es_contains_word "${ptc}" 'ready_neural_preprocessors' \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] preproc_runtime.v missing ready_neural_preprocessors" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [ref_schema_ui_exl3_and_qwen_forwarding]"
}

write_clean_fixture() {
    local dir="$1" i
    mkdir -p "${dir}/src/diffusion" "${dir}/src/server" "${dir}/web" "${dir}/scripts"
    cat > "${dir}/src/diffusion/gpu_pipeline_multi_helpers.v" <<'EOF'
struct GpuArenaBlock { mut: ptr voidptr cap u64 }
struct GpuBufScope { mut: blocks []GpuArenaBlock cur_idx int offset u64 }
fn gpu_buf_scope_next_chunk_cap(cur_cap u64, aligned u64) !u64 {
	return if aligned > gpu_buf_arena_max_chunk { aligned } else { gpu_buf_arena_max_chunk }
}
pub fn (mut s GpuBufScope) reset() { s.cur_idx = 0; s.offset = 0 }
EOF
    cat > "${dir}/src/diffusion/gpu_qwen_dit.v" <<'EOF'
fn (mut c GpuQwenPrefixKvCache) ensure_kv_all(cfg &QwenDitConfig, b u64) ! { _ = b }
fn (mut c GpuQwenPrefixKvCache) ensure_kv_all_b2(cfg &QwenDitConfig, b u64) ! { _ = b }
EOF
    cat > "${dir}/src/diffusion/gpu_pipeline_qwen_test.v" <<'EOF'
fn test_arena_sim() {
	_, _, _, _ := gpu_buf_scope_sim_multistep(25, 40, u64(10) << 20)!
}
EOF
    cat > "${dir}/src/diffusion/gpu_pipeline_sd_fast_gpu_test.v" <<'EOF'
fn test_gpu_buf_scope_multistep_real_cuda() {}
fn test_sd15_real_head_dim_parity() {
	_ = sd15_unet_config()
}
EOF
    cat > "${dir}/src/diffusion/engine.v" <<'EOF'
// Single-feather contract: engine.edit() pre-feathers once and passes mask_feather=0.
fn (mut e DiffusionEngine) edit(req ImageEditRequest) !ImageResponse {
	init_px := normalize_init_image_rgb(&raw_init_px, plan.stages[0].width, plan.stages[0].height)!
	crop_box = compute_inpaint_crop_box_aligned(&processed_mask, 32, init_px.width, init_px.height, 8)!
	composited := paste_feathered_crop(&init_px, &patch_px, &processed_mask, crop_box)!
	return encode_image(composited)
}
EOF
    printf 'fn exl3_validate_suh_svh_meta() {}\nconst mul24 = u32(0x00DCD12D)\n' > "${dir}/src/diffusion/exl3_linear.v"
    printf 'fn qwen_edit(req ImageEditRequest) { _ = ImageGenRequest{ ...req.base } }\n' > "${dir}/src/diffusion/pipeline_qwen.v"
    printf 'pub enum EditResizeMode { pad }\npub fn parse_edit_resize_mode(s string) !EditResizeMode { return .pad }\n' > "${dir}/src/diffusion/types.v"
    printf 'pub fn (e &DiffusionEngine) ready_neural_preprocessors() []string { return []string{} }\n' > "${dir}/src/diffusion/preproc_runtime.v"
    cat > "${dir}/src/server/image_prompt_assist_compose.v" <<'EOF'
struct PromptAssistWorkflowStep { goal string }
fn parse_prompt_assist_named_refs_ex(raw string) []string { return []string{} }
fn parse_raw_save_references(raw string) []string { return []string{} }
fn parse_raw_composite_ops(raw string) []string { return []string{} }
fn parse_prompt_assist_workflow_plan_input(raw string) []PromptAssistWorkflowStep { return []PromptAssistWorkflowStep{} }
fn prompt_assist_regions_all_background_labels(labels []string) bool { return false }
fn extract_balanced_json_object(raw string) string { return raw }
fn sanitize_llm_json_object(raw string) string { return raw }
fn decode_prompt_assist_json_object(raw string) string { return raw }
fn parse_prompt_assist_ref_images_dedup(raw string) {}
fn build_prompt_assist_image_manifest() string { return 'pixel_coords_gt_1 composite_op_dropped' }
EOF
    cat > "${dir}/src/server/image_prompt_assist.v" <<'EOF'
fn build_prompt_assist_upstream_body_ex(model string) string {
	_ = rev.chat_history
	_ = rev.user_feedback
	_ = rev.named_references
	_ = rev.base_image
	return '{"reasoning_effort":"none","stream":false,"messages":[]}'
}
fn (mut h Handler) handle_image_prompt_assist(req http.Request) http.Response {
	chat_hist := normalize_prompt_assist_chat_history(m['chat_history'])
	user_fb := m['user_feedback']
	_, finish_reason := extract_chat_completion_content_with_reason('')
	_ = finish_reason
	_ = save_references
	_ = composite_ops
	_ = named_references
	_ = base_image
	_ = workflow_plan
	_ = chat_hist
	_ = user_fb
}
fn format_prompt_assist_response_ex(raw string) string {
	_ = decode_prompt_assist_json_object(raw)
	return '{"parse_error":""}'
}
fn extract_chat_completion_content(upstream_json string) !string {
	finish_reason := ''
	reasoning_str := c0['reasoning_content'] or { '' }
	content_str := ''
	if content_str.trim_space().len == 0 {
		if finish_reason == 'length' { return error('upstream hit max_tokens') }
		if reasoning_str.trim_space().len > 0 { return error('reasoning exhausted') }
		return error('empty content')
	}
	return content_str
}
fn parse_review_edit(raw string) {
	max_passes = clamp_int(v.int(), 1, 20)
	if action == 'review_edit' {
		satisfied := if rev.pass_index >= rev.max_passes || (!got_prompt && regions.len == 0) {
			true
		} else if has_satisfied {
			raw_satisfied
		} else {
			false
		}
		review_fields = ',"satisfied":${satisfied}'
	}
}
EOF
    cat > "${dir}/src/server/image_prompt_assist_plan.v" <<'EOF'
// reject 'latent_nothing' and 'cfg_rescale' from legacy prompts
fn is_dquote(ch u8) bool { return ch == `"` || ch == `\\` }
fn resolve_prompt_assist_ready_preprocessors() []string {
	mut out := []string{}
	for info in diffusion.all_preprocessors() {
		if !info.needs_neural_weights { out << info.name }
	}
	return out
}
fn controlnet_required_neural_preproc(name string) string {
	ln := name.to_lower()
	if ln.contains('union') || ln.contains('fun') || ln.contains('promax') { return '' }
	return 'depth'
}
fn normalize_fill(raw string) string {
	feather := clamp_int(20, 0, 32)
	_ = feather
	return match raw { 'original', 'fill_blur', 'latent_noise' { raw } else { 'original' } }
}
fn normalize_guidance(raw string) string {
	return match raw {
		'cfg', 'cfg_zero_star', 'apg', 'pag', 'nag' { raw }
		'standard', 'cfg_rescale' { 'cfg' }
		else { 'cfg' }
	}
}
fn parse_prompt_assist_region_tuple(raw string) string { return raw }
fn build_prompt_assist_vision_content() string {
	return '{"type":"text","text":"Image ${img_num} (ref):"},{"type":"image_url"}'
}
fn normalize_plan_edit(input PlanEditRawInput) string {
	if input.has_composite_ops { return 'composite' }
	return 'img2img'
}
fn build_plan_stub() string {
	_ = prompt_assist_regions_all_background_labels([])
	ready_preprocessors := resolve_prompt_assist_ready_preprocessors()
	return ready_preprocessors.join(',') + '"guidance_mode":"cfg","base_image":"original","save_references":[],"composite_ops":[],"workflow_plan":[],"current_step_index":0'
}
EOF
    {
        for (( i = 0; i < 2400; i++ )); do
            printf 'const _pad_%04d = "padding_bytes_to_exceed_128kib_pipe_buffer_size_check"\n' "${i}"
        done
    } > "${dir}/web/admin.js"
    cat >> "${dir}/web/admin.js" <<'EOF'
function imgStudioPreprocIsReady(pre) {
	const meta = imgStudioPreprocessorsMeta[pre];
	if (meta && meta.needs_neural_weights && meta.ready !== true) return false;
	return true;
}
function imgStudioCnImpliedPreproc(cnName) {
	const universalRe = /(?:^|[^a-z0-9])(?:union|fun|promax)(?:$|[^a-z0-9])/i;
	if (!cnName || universalRe.test(String(cnName))) return '';
	return 'depth';
}
const normGuidanceMode = (raw) => {
	const k = String(raw || '').toLowerCase();
	if (k === 'standard' || k === 'cfg_rescale') return 'cfg';
	if (k === 'cfg_zero') return 'cfg_zero_star';
	return k;
};
const maxPasses = Math.max(1, Math.min(20, rawPasses));
function imgStudioComposeReferenceCanvas() { return { harmonizeRegions: [], skippedOps: [] }; }
function imgStudioUnionHarmonizeMaskRegions() { return null; }
function imgStudioReadyPreprocModes() { return []; }
function imgStudioBuildPayload() {
	let payload = {};
	let imgStudioUserEditedCfg = false;
	if (imgStudioUserEditedCfg) { genDrawer.open = true; }
	payload.strength = 0.75;
	payload.resize_mode = 'img_edit_resize_mode';
	return payload;
}
function imgStudioPlanAiEditWorkflowOnly() { return ''; }
async function runAiEditReq() {
	return await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify({
		action: 'plan_edit',
		chat_history: [],
		user_feedback: '',
		named_references: [],
		save_references: [],
		composite_ops: [],
		base_image: '',
		mask_b64: '',
		active_controlnets: [],
		workflow_plan: [],
	}));
}
EOF
    {
        for (( i = 0; i < 2400; i++ )); do
            printf '<div data-pad="%04d">padding_bytes_to_exceed_128kib_pipe_buffer_size_check</div>\n' "${i}"
        done
    } > "${dir}/web/admin.html"
    cat >> "${dir}/web/admin.html" <<'EOF'
<textarea id="img_ai_edit_input" rows="4"></textarea>
<div id="img_ai_edit_chat_log"></div>
<button id="img_ai_edit_chat_reset_btn" type="button">Reset</button>
<button id="img_ai_edit_plan_only_btn" type="button">Plan Workflow</button>
<div id="img_ai_edit_workflow_plan"></div>
<input id="img_ai_edit_refine_prev" type="checkbox">
<input id="img_ai_edit_passes" type="number" min="1" max="50" step="1" value="8">
<select id="img_inpaint_fill">
	<option value="original">Original</option>
	<option value="fill_blur">Fill Blur</option>
	<option value="latent_noise">Latent Noise</option>
</select>
<select id="img_guidance_mode">
	<option value="cfg">CFG</option>
	<option value="nag">NAG</option>
</select>
EOF
    cat > "${dir}/scripts/fast_verify.sh" <<'EOF'
#!/usr/bin/env bash
required_tests=(
    "src/diffusion/gpu_pipeline_sd_fast_gpu_test.v"
)
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
echo "FAIL [tests] local NVIDIA GPU detected but missing build/lib/sm_120/libes_kernels.so; refusing silent CPU fallback" >&2
LD_PRELOAD=/tmp/libes_kernels.so v -d cuda test foo_gpu_test.v
EOF
    chmod +x "${dir}/scripts/fast_verify.sh"
}

assert_sabotage_fails() {
    local label="$1" dir="$2" token="$3" out="" rc=0
    set +e
    out="$(bash "${GATE_MAIN_SCRIPT}" --repo "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || ! _es_contains_fixed "${out}" "${token}"; then
        echo "SELF-TEST FAIL: ${label} did not fail ${token} (rc=${rc})" >&2
        echo "${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: triggered RED"
}

run_self_test() {
    local base_tmp="" self_bin="${GATE_MAIN_SCRIPT}" out=""
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/escape_rca_selftest.XXXXXX")"
    GATE_TMP_DIRS+=("${base_tmp}")
    local pos="${base_tmp}/pos"
    write_clean_fixture "${pos}"
    if ! out="$(bash "${self_bin}" --repo "${pos}" 2>&1)"; then
        echo "SELF-TEST FAIL: positive fixture failed:" >&2
        echo "${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive]: all 12 checks GREEN (>128 KiB admin assets, comments & input aliases ignored)"

    local sab_a1="${base_tmp}/sab_a1"
    write_clean_fixture "${sab_a1}"
    printf 'struct GpuBufScope { mut: retired []voidptr }\npub fn (mut s GpuBufScope) reset() {}\n' \
        > "${sab_a1}/src/diffusion/gpu_pipeline_multi_helpers.v"
    assert_sabotage_fails "sabotage-A1" "${sab_a1}" "FAIL [arena_bounded_reusable_chunks]"

    local sab_a2="${base_tmp}/sab_a2"
    write_clean_fixture "${sab_a2}"
    printf 'fn (mut c GpuQwenPrefixKvCache) ensure_kv_all(cfg &QwenDitConfig, b u64) ! { _ = b * u64(cfg.num_layers) }\nfn (mut c GpuQwenPrefixKvCache) ensure_kv_all_b2(cfg &QwenDitConfig, b u64) ! { _ = b }\n' \
        > "${sab_a2}/src/diffusion/gpu_qwen_dit.v"
    assert_sabotage_fails "sabotage-A2" "${sab_a2}" "FAIL [arena_bounded_reusable_chunks]"

    local sab_b="${base_tmp}/sab_b"
    write_clean_fixture "${sab_b}"
    _es_replace_first_fixed "${sab_b}/src/server/image_prompt_assist_plan.v" " || ln.contains('promax')" ""
    assert_sabotage_fails "sabotage-B" "${sab_b}" "FAIL [preproc_readiness_contract]"

    local sab_c="${base_tmp}/sab_c"
    write_clean_fixture "${sab_c}"
    _es_replace_first_fixed "${sab_c}/src/server/image_prompt_assist_plan.v" "'fill_blur'" "'latent_nothing'"
    assert_sabotage_fails "sabotage-C" "${sab_c}" "FAIL [cross_surface_enum_parity]"

    local sab_c2="${base_tmp}/sab_c2"
    write_clean_fixture "${sab_c2}"
    _es_replace_first_fixed "${sab_c2}/src/server/image_prompt_assist_plan.v" "'standard', 'cfg_rescale' { 'cfg' }" "'standard', 'cfg_rescale' { 'cfg_rescale' }"
    assert_sabotage_fails "sabotage-C2" "${sab_c2}" "FAIL [cross_surface_enum_parity]"

    local sab_d="${base_tmp}/sab_d"
    write_clean_fixture "${sab_d}"
    _es_delete_lines_fixed "${sab_d}/scripts/fast_verify.sh" 'refusing silent CPU fallback'
    assert_sabotage_fails "sabotage-D" "${sab_d}" "FAIL [local_cuda_test_enforced]"

    local sab_e1="${base_tmp}/sab_e1"
    write_clean_fixture "${sab_e1}"
    printf 'fn test_gpu_buf_scope_multistep_real_cuda() {}\nfn test_toy() { _ = num_attention_heads: 2 }\n' \
        > "${sab_e1}/src/diffusion/gpu_pipeline_sd_fast_gpu_test.v"
    assert_sabotage_fails "sabotage-E1" "${sab_e1}" "FAIL [sd15_real_head_dim_gpu_parity]"

    local sab_e2="${base_tmp}/sab_e2"
    write_clean_fixture "${sab_e2}"
    _es_delete_lines_fixed "${sab_e2}/scripts/fast_verify.sh" 'gpu_pipeline_sd_fast_gpu_test.v'
    assert_sabotage_fails "sabotage-E2" "${sab_e2}" "FAIL [sd15_real_head_dim_gpu_parity]"

    local sab_f="${base_tmp}/sab_f"
    write_clean_fixture "${sab_f}"
    _es_replace_first_fixed "${sab_f}/src/diffusion/engine.v" 'plan.stages[0].width, plan.stages[0].height' 'raw_init_px.width, raw_init_px.height'
    assert_sabotage_fails "sabotage-F" "${sab_f}" "FAIL [inpaint_full_res_target_dims]"

    local sab_g1="${base_tmp}/sab_g1"
    write_clean_fixture "${sab_g1}"
    _es_replace_first_fixed "${sab_g1}/web/admin.html" 'max="50"' 'max="4"'
    assert_sabotage_fails "sabotage-G1" "${sab_g1}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g2="${base_tmp}/sab_g2"
    write_clean_fixture "${sab_g2}"
    _es_replace_first_fixed "${sab_g2}/web/admin.js" 'Math.min(20, rawPasses)' 'Math.min(4, rawPasses)'
    assert_sabotage_fails "sabotage-G2" "${sab_g2}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g3="${base_tmp}/sab_g3"
    write_clean_fixture "${sab_g3}"
    _es_replace_first_fixed "${sab_g3}/src/server/image_prompt_assist.v" 'clamp_int(v.int(), 1, 20)' 'clamp_int(v.int(), 1, 4)'
    assert_sabotage_fails "sabotage-G3" "${sab_g3}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g4="${base_tmp}/sab_g4"
    write_clean_fixture "${sab_g4}"
    _es_replace_first_fixed "${sab_g4}/src/server/image_prompt_assist.v" $'\t\t\tfalse' $'\t\t\ttrue'
    assert_sabotage_fails "sabotage-G4" "${sab_g4}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g5="${base_tmp}/sab_g5"
    write_clean_fixture "${sab_g5}"
    printf 'const shouldPromoteLastOutput = !!imgStudioLastOutputUri && (!hasCanvas || imgStudioCanvasRev === imgStudioLastAiEditCanvasRev);\n' \
        >> "${sab_g5}/web/admin.js"
    assert_sabotage_fails "sabotage-G5" "${sab_g5}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_h1="${base_tmp}/sab_h1"
    write_clean_fixture "${sab_h1}"
    _es_replace_first_fixed "${sab_h1}/src/server/image_prompt_assist.v" '"reasoning_effort":"none",' ''
    assert_sabotage_fails "sabotage-H1-missing-reasoning-effort" "${sab_h1}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_h2="${base_tmp}/sab_h2"
    write_clean_fixture "${sab_h2}"
    _es_replace_first_fixed "${sab_h2}/src/server/image_prompt_assist.v" '"stream":false' '"response_format":{"type":"json_object"},"stream":false'
    assert_sabotage_fails "sabotage-H2-forbidden-response-format" "${sab_h2}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_h3="${base_tmp}/sab_h3"
    write_clean_fixture "${sab_h3}"
    _es_delete_lines_fixed "${sab_h3}/src/server/image_prompt_assist.v" 'trim_space().len == 0'
    assert_sabotage_fails "sabotage-H3-silent-empty-content" "${sab_h3}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_i1="${base_tmp}/sab_i1"
    write_clean_fixture "${sab_i1}"
    _es_replace_first_fixed "${sab_i1}/web/admin.html" '<textarea id="img_ai_edit_input" rows="4"></textarea>' '<input id="img_ai_edit_input" type="text">'
    assert_sabotage_fails "sabotage-I1-input-not-textarea" "${sab_i1}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_i2="${base_tmp}/sab_i2"
    write_clean_fixture "${sab_i2}"
    _es_delete_lines_fixed "${sab_i2}/web/admin.js" 'user_feedback:'
    assert_sabotage_fails "sabotage-I2-missing-chat-ui-wire" "${sab_i2}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_i3="${base_tmp}/sab_i3"
    write_clean_fixture "${sab_i3}"
    _es_delete_lines_fixed "${sab_i3}/src/server/image_prompt_assist.v" 'user_feedback'
    assert_sabotage_fails "sabotage-I3-missing-server-feedback" "${sab_i3}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_j1="${base_tmp}/sab_j1"
    write_clean_fixture "${sab_j1}"
    _es_delete_lines_fixed "${sab_j1}/src/server/image_prompt_assist.v" 'composite_ops'
    assert_sabotage_fails "sabotage-J1-missing-compose-server" "${sab_j1}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j2="${base_tmp}/sab_j2"
    write_clean_fixture "${sab_j2}"
    _es_delete_lines_fixed "${sab_j2}/web/admin.js" 'imgStudioComposeReferenceCanvas'
    assert_sabotage_fails "sabotage-J2-missing-compose-ui" "${sab_j2}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j3="${base_tmp}/sab_j3"
    write_clean_fixture "${sab_j3}"
    _es_delete_lines_fixed "${sab_j3}/src/server/image_prompt_assist_plan.v" 'prompt_assist_regions_all_background_labels'
    assert_sabotage_fails "sabotage-J3-missing-bg-invert-guard" "${sab_j3}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j4="${base_tmp}/sab_j4"
    write_clean_fixture "${sab_j4}"
    _es_delete_lines_fixed "${sab_j4}/src/server/image_prompt_assist.v" 'workflow_plan'
    assert_sabotage_fails "sabotage-J4-missing-workflow-plan-server" "${sab_j4}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j5="${base_tmp}/sab_j5"
    write_clean_fixture "${sab_j5}"
    _es_delete_lines_fixed "${sab_j5}/web/admin.html" 'img_ai_edit_plan_only_btn'
    assert_sabotage_fails "sabotage-J5-missing-workflow-plan-ui" "${sab_j5}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_k1="${base_tmp}/sab_k1"
    write_clean_fixture "${sab_k1}"
    _es_delete_lines_fixed "${sab_k1}/src/server/image_prompt_assist_compose.v" 'fn extract_balanced_json_object('
    assert_sabotage_fails "sabotage-K1-missing-balanced-extract" "${sab_k1}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_k2="${base_tmp}/sab_k2"
    write_clean_fixture "${sab_k2}"
    _es_replace_first_fixed "${sab_k2}/src/server/image_prompt_assist.v" '_ = decode_prompt_assist_json_object(raw)' "if !json_candidate.starts_with('{') { return '' }"
    assert_sabotage_fails "sabotage-K2-broken-starts-with-brace" "${sab_k2}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_k3="${base_tmp}/sab_k3"
    write_clean_fixture "${sab_k3}"
    _es_delete_lines_fixed "${sab_k3}/src/server/image_prompt_assist_compose.v" 'fn sanitize_llm_json_object('
    assert_sabotage_fails "sabotage-K3-missing-sanitizer" "${sab_k3}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_l1="${base_tmp}/sab_l1"
    write_clean_fixture "${sab_l1}"
    _es_replace_first_fixed "${sab_l1}/src/server/image_prompt_assist_plan.v" '"workflow_plan":[],' ''
    assert_sabotage_fails "sabotage-L1-missing-plan-schema" "${sab_l1}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    local sab_l2="${base_tmp}/sab_l2"
    write_clean_fixture "${sab_l2}"
    _es_delete_lines_fixed "${sab_l2}/web/admin.js" 'payload.strength ='
    assert_sabotage_fails "sabotage-L2-missing-payload-strength" "${sab_l2}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    local sab_l3="${base_tmp}/sab_l3"
    write_clean_fixture "${sab_l3}"
    _es_delete_lines_fixed "${sab_l3}/src/diffusion/exl3_linear.v" '0x00DCD12D'
    assert_sabotage_fails "sabotage-L3-missing-exl3-mul24" "${sab_l3}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    echo "SELF-TEST VERDICT: GREEN (1 positive + 31 sabotage RED proofs passed)"
}
