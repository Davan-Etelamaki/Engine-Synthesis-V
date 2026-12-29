#!/usr/bin/env bash
# escape_rca_gates_part2.sh — Self-test fixtures (1 positive + 31 sabotage RED proofs) for escape_rca_gates.sh.
# Sourced by scripts/gates/release_integrity/escape_rca_gates.sh when --self-test is passed; not intended to be executed directly.

_es_delete_lines_fixed() {
    local file="$1" needle="$2" line
    local -a kept=()
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *"${needle}"* ]]; then
            continue
        fi
        kept+=("${line}")
    done < "${file}" || return 1
    if (( ${#kept[@]} == 0 )); then
        : > "${file}" || return 1
        return 0
    fi
    printf '%s\n' "${kept[@]}" > "${file}"
}

_es_replace_first_fixed() {
    local file="$1" old="$2" new="$3" line out pre rest
    local -a updated=()
    [[ -n "${old}" ]] || return 1
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *"${old}"* ]]; then
            pre="${line%%"${old}"*}"
            rest="${line#*"${old}"}"
            out="${pre}${new}${rest}"
        else
            out="${line}"
        fi
        updated+=("${out}")
    done < "${file}" || return 1
    if (( ${#updated[@]} == 0 )); then
        : > "${file}" || return 1
        return 0
    fi
    printf '%s\n' "${updated[@]}" > "${file}"
}

write_clean_fixture() {
    local dir="$1"
    mkdir -p "${dir}/src/diffusion/core" "${dir}/src/diffusion/engine" \
        "${dir}/src/diffusion/gpu_pipeline" "${dir}/src/diffusion/gpu_qwen" \
        "${dir}/src/diffusion/gpu_weights" "${dir}/src/diffusion/preproc" "${dir}/src/server/prompt_assist" \
        "${dir}/web/admin/partials" "${dir}/web/admin/js/core" "${dir}/scripts"
    cat > "${dir}/src/diffusion/gpu_weights/gpu_runner.v" <<'EOF'
struct GpuArenaBlock { mut: ptr voidptr cap u64 }
struct GpuBufScope { mut: blocks []GpuArenaBlock cur_idx int offset u64 }
fn gpu_buf_scope_next_chunk_cap(cur_cap u64, aligned u64) !u64 {
	return if aligned > gpu_buf_arena_max_chunk { aligned } else { gpu_buf_arena_max_chunk }
}
pub fn (mut s GpuBufScope) reset() { s.cur_idx = 0; s.offset = 0 }
EOF
    cat > "${dir}/src/diffusion/gpu_qwen/gpu_qwen_dit.v" <<'EOF'
fn (mut c GpuQwenPrefixKvCache) ensure_kv_all(cfg &QwenDitConfig, b u64) ! { _ = b }
fn (mut c GpuQwenPrefixKvCache) ensure_kv_all_b2(cfg &QwenDitConfig, b u64) ! { _ = b }
EOF
    cat > "${dir}/src/diffusion/engine/gpu_pipeline_qwen_test.v" <<'EOF'
fn test_arena_sim() {
	_, _, _, _ := gpu_buf_scope_sim_multistep(25, 40, u64(10) << 20)!
}
EOF
    cat > "${dir}/src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v" <<'EOF'
fn test_gpu_buf_scope_multistep_real_cuda() {}
fn test_sd15_real_head_dim_parity() {
	_ = sd15_unet_config()
}
EOF
    cat > "${dir}/src/diffusion/engine/engine.v" <<'EOF'
// Single-feather contract: engine.edit() pre-feathers once and passes mask_feather=0.
fn (mut e DiffusionEngine) edit(req ImageEditRequest) !ImageResponse {
	init_px := normalize_init_image_rgb(&raw_init_px, plan.stages[0].width, plan.stages[0].height)!
	crop_box = compute_inpaint_crop_box_aligned(&processed_mask, 32, init_px.width, init_px.height, 8)!
	composited := paste_feathered_crop(&init_px, &patch_px, &processed_mask, crop_box)!
	return encode_image(composited)
}
EOF
    printf 'fn exl3_validate_suh_svh_meta() {}\nconst mul24 = u32(0x00DCD12D)\n' > "${dir}/src/diffusion/core/exl3_linear.v"
    printf 'fn qwen_edit(req ImageEditRequest) { _ = ImageGenRequest{ ...req.base } }\n' > "${dir}/src/diffusion/engine/pipeline_qwen.v"
    printf 'pub enum EditResizeMode { pad }\npub fn parse_edit_resize_mode(s string) !EditResizeMode { return .pad }\n' > "${dir}/src/diffusion/core/types.v"
    printf 'pub fn (e &DiffusionEngine) ready_neural_preprocessors() []string { return []string{} }\n' > "${dir}/src/diffusion/preproc/preproc_runtime.v"
    cat > "${dir}/src/server/prompt_assist/image_prompt_assist_compose.v" <<'EOF'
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
    cat > "${dir}/src/server/prompt_assist/image_prompt_assist.v" <<'EOF'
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
    cat > "${dir}/src/server/prompt_assist/image_prompt_assist_plan.v" <<'EOF'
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
    printf "import '/admin/assets/js/core/boot.js';\n" > "${dir}/web/admin.js"
    seq -f 'const _pad_%04.0f = "padding_bytes_to_exceed_128kib_pipe_buffer_size_check"' 0 2399 > "${dir}/web/admin/js/core/bundle.js"
    cat >> "${dir}/web/admin/js/core/bundle.js" <<'EOF'
export function imgStudioPreprocIsReady(pre) {
	const meta = imgStudioPreprocessorsMeta[pre];
	if (meta && meta.needs_neural_weights && meta.ready !== true) return false;
	return true;
}
export function imgStudioCnImpliedPreproc(cnName) {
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
export function imgStudioComposeReferenceCanvas() { return { harmonizeRegions: [], skippedOps: [] }; }
export function imgStudioUnionHarmonizeMaskRegions() { return null; }
export function imgStudioReadyPreprocModes() { return []; }
export function imgStudioBuildPayload() {
	let payload = {};
	let imgStudioUserEditedCfg = false;
	if (imgStudioUserEditedCfg) { genDrawer.open = true; }
	payload.strength = 0.75;
	payload.resize_mode = 'img_edit_resize_mode';
	return payload;
}
export function imgStudioPlanAiEditWorkflowOnly() { return ''; }
export async function runAiEditReq() {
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
    printf '<!-- __PARTIAL:tab-image-main.html__ -->\n' > "${dir}/web/admin.html"
    seq -f '<div data-pad="%04.0f">padding_bytes_to_exceed_128kib_pipe_buffer_size_check</div>' 0 2399 > "${dir}/web/admin/partials/tab-image-main.html"
    cat >> "${dir}/web/admin/partials/tab-image-main.html" <<'EOF'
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
    "src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v"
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
    out="$("${ES_GATE_SCAN}" escape-rca "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"${token}"* ]]; then
        echo "SELF-TEST FAIL: ${label} did not fail ${token} (rc=${rc})" >&2
        echo "${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: triggered RED"
}

run_self_test() {
    local base_tmp="" out=""
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/escape_rca_selftest.XXXXXX")"
    GATE_TMP_DIRS+=("${base_tmp}")
    local pos="${base_tmp}/pos"
    write_clean_fixture "${pos}"
    if ! out="$(bash "${GATE_MAIN_SCRIPT}" --repo "${pos}" 2>&1)"; then
        echo "SELF-TEST FAIL: positive fixture failed:" >&2
        echo "${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive]: all 12 checks GREEN (>128 KiB admin assets, comments & input aliases ignored)"

    local sab_a1="${base_tmp}/sab_a1"
    cp -a "${pos}" "${sab_a1}"
    printf 'struct GpuBufScope { mut: retired []voidptr }\npub fn (mut s GpuBufScope) reset() {}\n' \
        > "${sab_a1}/src/diffusion/gpu_weights/gpu_runner.v"
    assert_sabotage_fails "sabotage-A1" "${sab_a1}" "FAIL [arena_bounded_reusable_chunks]"

    local sab_a2="${base_tmp}/sab_a2"
    cp -a "${pos}" "${sab_a2}"
    printf 'fn (mut c GpuQwenPrefixKvCache) ensure_kv_all(cfg &QwenDitConfig, b u64) ! { _ = b * u64(cfg.num_layers) }\nfn (mut c GpuQwenPrefixKvCache) ensure_kv_all_b2(cfg &QwenDitConfig, b u64) ! { _ = b }\n' \
        > "${sab_a2}/src/diffusion/gpu_qwen/gpu_qwen_dit.v"
    assert_sabotage_fails "sabotage-A2" "${sab_a2}" "FAIL [arena_bounded_reusable_chunks]"

    local sab_b="${base_tmp}/sab_b"
    cp -a "${pos}" "${sab_b}"
    _es_replace_first_fixed "${sab_b}/src/server/prompt_assist/image_prompt_assist_plan.v" " || ln.contains('promax')" ""
    assert_sabotage_fails "sabotage-B" "${sab_b}" "FAIL [preproc_readiness_contract]"

    local sab_c="${base_tmp}/sab_c"
    cp -a "${pos}" "${sab_c}"
    _es_replace_first_fixed "${sab_c}/src/server/prompt_assist/image_prompt_assist_plan.v" "'fill_blur'" "'latent_nothing'"
    assert_sabotage_fails "sabotage-C" "${sab_c}" "FAIL [cross_surface_enum_parity]"

    local sab_c2="${base_tmp}/sab_c2"
    cp -a "${pos}" "${sab_c2}"
    _es_replace_first_fixed "${sab_c2}/src/server/prompt_assist/image_prompt_assist_plan.v" "'standard', 'cfg_rescale' { 'cfg' }" "'standard', 'cfg_rescale' { 'cfg_rescale' }"
    assert_sabotage_fails "sabotage-C2" "${sab_c2}" "FAIL [cross_surface_enum_parity]"

    local sab_d="${base_tmp}/sab_d"
    cp -a "${pos}" "${sab_d}"
    _es_delete_lines_fixed "${sab_d}/scripts/fast_verify.sh" 'refusing silent CPU fallback'
    assert_sabotage_fails "sabotage-D" "${sab_d}" "FAIL [local_cuda_test_enforced]"

    local sab_e1="${base_tmp}/sab_e1"
    cp -a "${pos}" "${sab_e1}"
    printf 'fn test_gpu_buf_scope_multistep_real_cuda() {}\nfn test_toy() { _ = num_attention_heads: 2 }\n' \
        > "${sab_e1}/src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v"
    assert_sabotage_fails "sabotage-E1" "${sab_e1}" "FAIL [sd15_real_head_dim_gpu_parity]"

    local sab_e2="${base_tmp}/sab_e2"
    cp -a "${pos}" "${sab_e2}"
    _es_delete_lines_fixed "${sab_e2}/scripts/fast_verify.sh" 'gpu_pipeline_sd_fast_gpu_test.v'
    assert_sabotage_fails "sabotage-E2" "${sab_e2}" "FAIL [sd15_real_head_dim_gpu_parity]"

    local sab_f="${base_tmp}/sab_f"
    cp -a "${pos}" "${sab_f}"
    _es_replace_first_fixed "${sab_f}/src/diffusion/engine/engine.v" 'plan.stages[0].width, plan.stages[0].height' 'raw_init_px.width, raw_init_px.height'
    assert_sabotage_fails "sabotage-F" "${sab_f}" "FAIL [inpaint_full_res_target_dims]"

    local sab_g1="${base_tmp}/sab_g1"
    cp -a "${pos}" "${sab_g1}"
    _es_replace_first_fixed "${sab_g1}/web/admin/partials/tab-image-main.html" 'max="50"' 'max="4"'
    assert_sabotage_fails "sabotage-G1" "${sab_g1}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g2="${base_tmp}/sab_g2"
    cp -a "${pos}" "${sab_g2}"
    _es_replace_first_fixed "${sab_g2}/web/admin/js/core/bundle.js" 'Math.min(20, rawPasses)' 'Math.min(4, rawPasses)'
    assert_sabotage_fails "sabotage-G2" "${sab_g2}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g3="${base_tmp}/sab_g3"
    cp -a "${pos}" "${sab_g3}"
    _es_replace_first_fixed "${sab_g3}/src/server/prompt_assist/image_prompt_assist.v" 'clamp_int(v.int(), 1, 20)' 'clamp_int(v.int(), 1, 4)'
    assert_sabotage_fails "sabotage-G3" "${sab_g3}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g4="${base_tmp}/sab_g4"
    cp -a "${pos}" "${sab_g4}"
    _es_replace_first_fixed "${sab_g4}/src/server/prompt_assist/image_prompt_assist.v" $'\t\t\tfalse' $'\t\t\ttrue'
    assert_sabotage_fails "sabotage-G4" "${sab_g4}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g5="${base_tmp}/sab_g5"
    cp -a "${pos}" "${sab_g5}"
    printf 'const shouldPromoteLastOutput = !!imgStudioLastOutputUri && (!hasCanvas || imgStudioCanvasRev === imgStudioLastAiEditCanvasRev);\n' \
        >> "${sab_g5}/web/admin/js/core/bundle.js"
    assert_sabotage_fails "sabotage-G5" "${sab_g5}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_h1="${base_tmp}/sab_h1"
    cp -a "${pos}" "${sab_h1}"
    _es_replace_first_fixed "${sab_h1}/src/server/prompt_assist/image_prompt_assist.v" '"reasoning_effort":"none",' ''
    assert_sabotage_fails "sabotage-H1-missing-reasoning-effort" "${sab_h1}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_h2="${base_tmp}/sab_h2"
    cp -a "${pos}" "${sab_h2}"
    _es_replace_first_fixed "${sab_h2}/src/server/prompt_assist/image_prompt_assist.v" '"stream":false' '"response_format":{"type":"json_object"},"stream":false'
    assert_sabotage_fails "sabotage-H2-forbidden-response-format" "${sab_h2}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_h3="${base_tmp}/sab_h3"
    cp -a "${pos}" "${sab_h3}"
    _es_delete_lines_fixed "${sab_h3}/src/server/prompt_assist/image_prompt_assist.v" 'trim_space().len == 0'
    assert_sabotage_fails "sabotage-H3-silent-empty-content" "${sab_h3}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_i1="${base_tmp}/sab_i1"
    cp -a "${pos}" "${sab_i1}"
    _es_replace_first_fixed "${sab_i1}/web/admin/partials/tab-image-main.html" '<textarea id="img_ai_edit_input" rows="4"></textarea>' '<input id="img_ai_edit_input" type="text">'
    assert_sabotage_fails "sabotage-I1-input-not-textarea" "${sab_i1}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_i2="${base_tmp}/sab_i2"
    cp -a "${pos}" "${sab_i2}"
    _es_delete_lines_fixed "${sab_i2}/web/admin/js/core/bundle.js" 'user_feedback:'
    assert_sabotage_fails "sabotage-I2-missing-chat-ui-wire" "${sab_i2}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_i3="${base_tmp}/sab_i3"
    cp -a "${pos}" "${sab_i3}"
    _es_delete_lines_fixed "${sab_i3}/src/server/prompt_assist/image_prompt_assist.v" 'user_feedback'
    assert_sabotage_fails "sabotage-I3-missing-server-feedback" "${sab_i3}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_j1="${base_tmp}/sab_j1"
    cp -a "${pos}" "${sab_j1}"
    _es_delete_lines_fixed "${sab_j1}/src/server/prompt_assist/image_prompt_assist.v" 'composite_ops'
    assert_sabotage_fails "sabotage-J1-missing-compose-server" "${sab_j1}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j2="${base_tmp}/sab_j2"
    cp -a "${pos}" "${sab_j2}"
    _es_delete_lines_fixed "${sab_j2}/web/admin/js/core/bundle.js" 'imgStudioComposeReferenceCanvas'
    assert_sabotage_fails "sabotage-J2-missing-compose-ui" "${sab_j2}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j3="${base_tmp}/sab_j3"
    cp -a "${pos}" "${sab_j3}"
    _es_delete_lines_fixed "${sab_j3}/src/server/prompt_assist/image_prompt_assist_plan.v" 'prompt_assist_regions_all_background_labels'
    assert_sabotage_fails "sabotage-J3-missing-bg-invert-guard" "${sab_j3}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j4="${base_tmp}/sab_j4"
    cp -a "${pos}" "${sab_j4}"
    _es_delete_lines_fixed "${sab_j4}/src/server/prompt_assist/image_prompt_assist.v" 'workflow_plan'
    assert_sabotage_fails "sabotage-J4-missing-workflow-plan-server" "${sab_j4}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j5="${base_tmp}/sab_j5"
    cp -a "${pos}" "${sab_j5}"
    _es_delete_lines_fixed "${sab_j5}/web/admin/partials/tab-image-main.html" 'img_ai_edit_plan_only_btn'
    assert_sabotage_fails "sabotage-J5-missing-workflow-plan-ui" "${sab_j5}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_k1="${base_tmp}/sab_k1"
    cp -a "${pos}" "${sab_k1}"
    _es_delete_lines_fixed "${sab_k1}/src/server/prompt_assist/image_prompt_assist_compose.v" 'fn extract_balanced_json_object('
    assert_sabotage_fails "sabotage-K1-missing-balanced-extract" "${sab_k1}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_k2="${base_tmp}/sab_k2"
    cp -a "${pos}" "${sab_k2}"
    _es_replace_first_fixed "${sab_k2}/src/server/prompt_assist/image_prompt_assist.v" '_ = decode_prompt_assist_json_object(raw)' "if !json_candidate.starts_with('{') { return '' }"
    assert_sabotage_fails "sabotage-K2-broken-starts-with-brace" "${sab_k2}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_k3="${base_tmp}/sab_k3"
    cp -a "${pos}" "${sab_k3}"
    _es_delete_lines_fixed "${sab_k3}/src/server/prompt_assist/image_prompt_assist_compose.v" 'fn sanitize_llm_json_object('
    assert_sabotage_fails "sabotage-K3-missing-sanitizer" "${sab_k3}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_l1="${base_tmp}/sab_l1"
    cp -a "${pos}" "${sab_l1}"
    _es_replace_first_fixed "${sab_l1}/src/server/prompt_assist/image_prompt_assist_plan.v" '"workflow_plan":[],' ''
    assert_sabotage_fails "sabotage-L1-missing-plan-schema" "${sab_l1}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    local sab_l2="${base_tmp}/sab_l2"
    cp -a "${pos}" "${sab_l2}"
    _es_delete_lines_fixed "${sab_l2}/web/admin/js/core/bundle.js" 'payload.strength ='
    assert_sabotage_fails "sabotage-L2-missing-payload-strength" "${sab_l2}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    local sab_l3="${base_tmp}/sab_l3"
    cp -a "${pos}" "${sab_l3}"
    _es_delete_lines_fixed "${sab_l3}/src/diffusion/core/exl3_linear.v" '0x00DCD12D'
    assert_sabotage_fails "sabotage-L3-missing-exl3-mul24" "${sab_l3}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    echo "SELF-TEST VERDICT: GREEN (1 positive + 31 sabotage RED proofs passed)"
}
