#!/usr/bin/env bash
# escape_rca_gates_ext.sh — Extended escape-RCA regression gates (Gates L, M, N, O, P, Q, R, S, T, U, V, W, X, Y):
#   L. stride64_upsample_align: SD1.5/SDXL stride_px=64 + edit snap + maybe_crop_upsample_*
#   M. ui_hydration_clear_mask_and_svg_sanitizer: refresh hydration, Clear AI Edits, mask_b64, SVG XSS/SSRF/XXE sanitizer
#   N. sd15_clip_skip_openpose_seg_and_ref_helpers: SD1.5 clip_skip FLN, OpenPose/SegFormer, multi-ref helpers
#   O. truncated_json_repair_and_compact_retry: minified JSON, strict_retry, stack repair, Rules 39 & 40
#   P. full_coverage_and_cross_surface_wire_gate: all 9 AI-Edit/layer/preproc/UNet/wire tests wired in fast_verify.sh + Rule 41
#   Q. no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring: GPU preproc CUDA dispatch, lock-free catalog, cancel/interrupt wiring
#   R. vlm_editor_ops_schema_and_admin_nocache: Required minimal schema editor_ops/skip_diffusion, LIVE LAYER STACK rules + example, /admin no-cache
#   S. l0_ref_flatten_svg_and_sel_ops: L0/layer_base ref aliases, case-insensitive layer lookup, op.target/points normalization, SVG op allowlist+sanitize, has_sel_editor_ops guards
#   T. no_agent_owned_service_tasks: Rule 45 policy in AGENTS.md + orchestrator-review.md, detached setsid+nohup+</dev/null launch enforcement, promote_prod.sh disown
#   U. verify_target_and_no_remote_deploy_in_repo: Rule 46 policy in AGENTS.md + orchestrator-review.md, zero committed remote deploy scripts combining ssh/scp/rsync with systemctl restart/stop
#   V. agent_surface_dom_and_wire_contract: Rule 47 policy in AGENTS.md + orchestrator-review.md, imgStudioAgentHandleUiAction DOM IDs exist in web/admin.html, staged_layer SSE + commit response include "kind":
#   W. exl3_dequant_cache_vram_guard: EXL3 BF16 dequant cache reserves >= 8 GiB free VRAM, caps total cached bytes <= 4 GiB, and enforces both bounds in exl3_dequant_cache_can_fit and gpu_runner.v
#   X. prod_bug_escape_regressions: no hardcoded max_turns cap, detach_runtime_stream before free, if exec_out.ok dedup guard, reasoning_content preserved, no diffusion budget, guarded [TOOL_CALLS] leak
#   Y. zero_leak_regression_guards: (a) dynamic_slot_controller grow-only aux cap + cooldown/rollback tracking, (b) main_bootstrap locked draft_win.slot_capacity(), (c) http_telemetry_snap emergency RSS watchdog under load, (d) e2e_verify Gate 17 zero_leak_burst presence in all) and prod_matrix)
set -euo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
GATE_Y_ONLY=0
EXT_TMP_DIRS=()

cleanup_exit() {
    local rc=$? d
    for d in "${EXT_TMP_DIRS[@]}"; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
    return "${rc}"
}
trap cleanup_exit EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --gate-y-only)
            GATE_Y_ONLY=1
            shift
            ;;
        -h|--help)
            printf '%s\n' "Usage: escape_rca_gates_ext.sh [--repo <path>] [--self-test] [--gate-y-only]"
            exit 0
            ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

ensure_ext_scanner() {
    if [[ -n "${ES_GATE_SCAN:-}" && -x "${ES_GATE_SCAN}" ]]; then
        return 0
    fi
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/ensure_gate_scan.sh"
}

# shellcheck source=scripts/lib/zero_leak_gates_lib.sh
source "${SCRIPT_DIR}/../../lib/zero_leak_gates_lib.sh"

run_all() {
    local repo="$1" rc=0 sub_rc=0
    [[ -d "${repo}" ]] || { echo "FATAL: repo not found: ${repo}" >&2; return 2; }
    ensure_ext_scanner || return $?
    sub_rc=0
    "${ES_GATE_SCAN}" escape-rca-ext "${repo}" || sub_rc=$?
    rc="$(_merge_rc "${rc}" "${sub_rc}")"
    sub_rc=0
    check_y_zero_leak_guards "${repo}" || sub_rc=$?
    rc="$(_merge_rc "${rc}" "${sub_rc}")"
    if [[ "${SELF_TEST}" -eq 0 && ( -f "${repo}/web/admin.js" || -d "${repo}/web/admin/js" ) && -f "${SCRIPT_DIR}/../parity_runtime/admin_ui_runtime_gate.sh" ]]; then
        sub_rc=0
        bash "${SCRIPT_DIR}/../parity_runtime/admin_ui_runtime_gate.sh" --repo "${repo}" || sub_rc=$?
        rc="$(_merge_rc "${rc}" "${sub_rc}")"
    fi
    return "${rc}"
}


write_clean_ext_fixture() {
    local d="$1"
    mkdir -p "${d}/src/server/http" "${d}/src/server/image_routes" \
        "${d}/src/server/prompt_assist" "${d}/src/server/image_agent" "${d}/src/integration" \
        "${d}/src/diffusion/core" "${d}/src/diffusion/cpu_arch" "${d}/src/diffusion/engine" \
        "${d}/src/diffusion/gpu_pipeline" "${d}/src/diffusion/gpu_sd_flux" \
        "${d}/src/diffusion/gpu_weights" "${d}/src/diffusion/ops" "${d}/src/diffusion/preproc" \
        "${d}/src/cognition/parser" \
        "${d}/web/admin/partials" "${d}/web/admin/js/core" \
        "${d}/web/admin/js/studio/edit" "${d}/web/admin/js/studio/agent" "${d}/web/admin/js/studio/pro" \
        "${d}/.agents/rules" "${d}/scripts"
    cat > "${d}/src/server/image_routes/image_api_ext.v" <<'EOF'
fn defaults(a string) {
	match a {
		'sd15' {
			stride_px: 64
			stride_px: 64
		}
		'sdxl' {
			stride_px: 64
			stride_px: 64
		}
		else { stride_px: 16 }
	}
}
fn lookup_image_model_arch(model_name string) string {
	return catalog_lookup_model_arch(model_name)
}
pub fn request_image_gen_interrupt() {
	stdatomic.add_i64(&ex.interrupt_epoch, 1)
}
EOF
    cat > "${d}/src/server/image_routes/image_catalog_snapshot.v" <<'EOF'
fn catalog_lookup_model_arch(model_name string) string { return model_name }
EOF
    cat > "${d}/src/diffusion/preproc/preproc_neural.v" <<'EOF'
fn pn_conv2d_nchw() {
	$if cuda ? {
		return
	}
}
fn pn_conv_transpose2d_nchw() {
	$if cuda ? {
		return
	}
}
fn pn_linear_rows() {
	$if cuda ? {
		return
	}
}
EOF
    cat > "${d}/src/diffusion/engine/engine_wiring.v" <<'EOF'
fn run() {
	active_rt.set_run_callbacks(eng.preview_cb, eng.cancel_check, bridge_step_progress_cb(eng.progress_cb))
	active_rt.cancel_check = eng.cancel_check
}
fn free_active_gpu_runtimes(mut eng DiffusionEngine) {
	if eng.active_qwen_rt != unsafe { nil } {
		detach_runtime_stream(mut eng, eng.active_qwen_rt.stream)
		eng.active_qwen_rt.free()
	}
	if eng.active_multi_rt != unsafe { nil } {
		detach_runtime_stream(mut eng, eng.active_multi_rt.stream)
		eng.active_multi_rt.free()
	}
}
EOF
    cat > "${d}/src/diffusion/engine/engine_assets.v" <<'EOF'
pub fn arch_pixel_stride() int { return 64 }
pub fn snap_dim_to_stride(d int) int { return d }
pub fn resolve_edit_target_dims_for_arch() {}
EOF
    printf 'fn edit() { resolve_edit_plan_and_dims() }\n' > "${d}/src/diffusion/engine/engine.v"
    printf 'pub fn maybe_crop_upsample_bf16_gpu() {}\n' > "${d}/src/diffusion/gpu_sd_flux/unet_upsample_align.v"
    printf 'fn f() { maybe_crop_upsample_bf16_gpu() }\n' > "${d}/src/diffusion/gpu_sd_flux/gpu_unet_fast.v"
    printf 'fn f() { maybe_crop_upsample_bf16_gpu() }\n' > "${d}/src/diffusion/gpu_sd_flux/gpu_unet_sd.v"
    printf 'fn f() { maybe_crop_upsample_f32_cpu() }\n' > "${d}/src/diffusion/cpu_arch/unet_sd.v"
    cat > "${d}/web/admin.html" <<'EOF'
<!-- __PARTIAL:tab-image-main.html__ -->
<!-- __PARTIAL:tab-image-modals.html__ -->
EOF
    cat > "${d}/web/admin/partials/tab-image-main.html" <<'EOF'
<button id="img_ai_edit_clear_btn"></button>
<button id="img_ai_edit_restore_orig_btn"></button>
<div id="img_agent_chat_log"></div>
<input id="img_width" type="number" />
<button id="img_scan_to_art_btn"></button>
EOF
    cat > "${d}/web/admin/partials/tab-image-modals.html" <<'EOF'
<div id="img_layer_modal"></div>
<div id="img_ref_preview_modal"></div>
EOF
    cat > "${d}/web/admin.js" <<'EOF'
import '/admin/assets/js/core/boot.js';
EOF
    cat > "${d}/web/admin/js/core/api-sse.js" <<'EOF'
export async function reqJson(path, method, body, signal) {
	return reqRaw(path, method, body, signal);
}
const s = (isSd15 || isSdxl) ? 64 : 16;
export const IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS = [
	'<script', '<foreignobject', '<animate', '<set', '<image', '&#', 'data:', '<?', 'javascript:', 'http://'
];
export async function imgStudioLoadCatalogs() {
	const x = active_model;
	const y = m.loaded;
	return [x, y];
}
export function imgStudioSanitizeSvg(raw) { return raw.includes('url('); }
const adj = op.adjust;
const opts = { invert: false };
const tx = sh.x1;
p.mask_b64 = '';
EOF
    cat > "${d}/web/admin/js/studio/pro/studio-modals.js" <<'EOF'
const pollImgProgress = async () => {
	if (imgProgressInFlight) return;
	imgProgressInFlight = true;
	imgProgressInFlight = false;
};
const intBtn = document.getElementById('img_interrupt_btn');
if (intBtn) {
	intBtn.addEventListener('click', () => { imgStudioAbortActiveOps(); });
}
EOF
    cat > "${d}/web/admin/js/studio/edit/layers-render.js" <<'EOF'
export function imgStudioAutoCutoutBgCanvas() {}
export function imgStudioFindLayerById(idOrShort) {
	const resLow = String(idOrShort || '').toLowerCase();
	if (resLow === 'l0' || resLow === 'base' || resLow === 'original' || resLow === 'layer_base') return null;
	return null;
}
EOF
    cat > "${d}/web/admin/js/studio/edit/layers-exec.js" <<'EOF'
export async function imgStudioExecuteEditorOps(ops) {
	const op = ops[0];
	if (!op.layer && op.target)
		op.layer = op.target;
	if (Array.isArray(op.points))
		op.points = imgStudioFlattenPoints(op.points);
}
EOF
    cat > "${d}/web/admin/js/studio/edit/layers-compose.js" <<'EOF'
export function imgStudioDrawRefMaskOverlay() {}
export async function imgStudioComposeReferenceCanvas(rawRef) {
	const refLow = String(rawRef || '').toLowerCase();
	const isBaseAlias = refLow === 'original' || refLow === 'base' || refLow === 'l0' || refLow === 'layer_base';
	if (isBaseAlias) return;
	if (/^l\d+$/.test(refLow)) return;
}
EOF
    cat > "${d}/web/admin/js/studio/agent/agent-sse-chat.js" <<'EOF'
export async function imgStudioClearAiEdits() { const mask = null; return ['aiGenerated', 'auto_planned', mask]; }
const agentDefaults = { max_turns: 0, maxTurns: 0 };
EOF
    cat > "${d}/web/admin/js/studio/agent/agent-ui-actions.js" <<'EOF'
export function imgStudioAgentHandleUiAction(ev) {
	const logEl = document.getElementById('img_agent_chat_log');
	setVal('img_width', ev.width, false);
	clickBtn('img_scan_to_art_btn');
	return logEl;
}
EOF
    cat > "${d}/src/server/prompt_assist/image_prompt_assist_layers.v" <<'EOF'
fn svg_has_external_url(s string) bool { return s.contains('url(') }
fn sanitize_prompt_assist_svg(raw string) !string {
	forbidden := ['<script', '<foreignobject', '<animate', '<set', '<image', '&#', 'data:', '<?', 'javascript:', 'http://']
	_ = forbidden
	_ = svg_has_external_url(raw)
	return raw
}
fn repair_truncated_llm_json_object(raw string) !string { return raw }
EOF
    cat > "${d}/src/server/prompt_assist/image_prompt_assist.v" <<'EOF'
fn handle() {
	strict_retry := 'Return minified single-line JSON only'
	_ = strict_retry
	_ = repair_truncated_llm_json_object('')
}
EOF
    cat > "${d}/src/server/prompt_assist/image_prompt_assist_plan.v" <<'EOF'
fn prompt_assist_edit_rules() string { return 'Respond with minified single-line JSON. Required minimal schema: {"editor_ops":[],"skip_diffusion":false}.' }
fn normalize_plan_edit(r PromptAssistRegion) bool {
	mut regions := if ctx.has_mask && !input.has_sel_editor_ops { [] } else { input.regions }
	raw_invert := if edit_mode != 'inpaint' || (ctx.has_mask && !input.has_sel_editor_ops) { false } else { true }
	_ = regions
	_ = raw_invert
	return r.x1 <= 0.01 && r.y1 <= 0.01 && r.x2 >= 0.99 && r.y2 >= 0.99
}
EOF
    cat > "${d}/src/server/prompt_assist/image_prompt_assist_ops.v" <<'EOF'
const prompt_assist_editor_op_allowlist = [
	'stack.create',
	'svg',
]
fn sanitize_op_arg(val string) !string {
	return sanitize_prompt_assist_svg(val)!
}
fn prompt_assist_editor_ops_rules() string {
	return 'Inspect LIVE LAYER STACK: and target L0 directly. EXAMPLES: {"editor_ops":[{"op":"fx.vignette","target":"L0","amount":0.35}],"skip_diffusion":true}.'
}
EOF
    cat > "${d}/src/server/http/router_dispatch.v" <<'EOF'
fn route(p string) {
	match p {
		'/admin' {
			r.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
		}
		'/admin/app.js' {
			r.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
		}
		else {}
	}
	if p.starts_with('/admin/assets/') {
		mut r := text_resp(.ok, 'application/javascript; charset=utf-8', '')
		r.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
		return r
	}
}
EOF
    cat > "${d}/AGENTS.md" <<'EOF'
- TRUNCATED-JSON-REPAIR-AND-LAYER-PARITY (Rule 39)
- ZERO-SERIAL-ORCHESTRATOR-BLOCKING (Rule 40)
- FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED (Rule 41)
- NO-AGENT-OWNED-SERVICE-TASKS (Rule 45)
- VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK (Rule 46)
- NEW-SURFACE-CONTRACT-AND-STRESS-TEST (Rule 47)
EOF
    printf -- '- NO-AGENT-OWNED-SERVICE-TASKS\n- VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK\n- NEW-SURFACE-CONTRACT-AND-STRESS-TEST\n' > "${d}/.agents/rules/orchestrator-review.md"
    cat > "${d}/src/server/image_agent/image_agent_session.v" <<'EOF'
fn stream_turn() {
	_ = write_agent_sse_event(mut conn, 'staged_layer', '{"layer_id":"L1","kind":"image"}')
}
fn (mut h Handler) handle_image_agent_commit(req http.Request) http.Response {
	return image_json_resp(.ok, '{"ok":true,"layer_id":"L1","kind":"image"}')
}
fn build_agent_upstream_request_json_ex() string {
	return ',"reasoning_content":""'
}
fn exec_tc() {
	if exec_out.ok {
		record_agent_mutating_call_fingerprint(mut sess, tc.name, tc.arguments)
	}
}
EOF
    cat > "${d}/src/cognition/parser/stream_parser.v" <<'EOF'
fn (mut p StreamParser) drain_mistral_v15_tool(is_eof bool, mut out []StreamDelta) bool {
	if is_valid_mistral_v15_tool_name(name) && p.stream_tool_deltas && was_started {
		p.tool_call_index++
	} else {
		p.tool_call_index += 0
	}
	return false
}
EOF
    cat > "${d}/scripts/promote_prod.sh" <<'EOF'
#!/usr/bin/env bash
launch_engine() {
	(
		setsid nohup "${repo}/bin/engine-synthesis" --serve </dev/null >>"$LOG_FILE" 2>&1 &
		local child_pid=$!
		disown "$child_pid" 2>/dev/null || true
		echo "$child_pid" > "${PID_FILE}.tmp"
	)
}
EOF
    cat > "${d}/scripts/fast_verify.sh" <<'EOF'
#!/usr/bin/env bash
required_tests=(
    "src/integration/image_prompt_assist_layers_test.v"
    "src/integration/image_prompt_assist_compose_test.v"
    "src/integration/image_prompt_assist_test.v"
    "src/integration/image_prompt_assist_wire_contract_test.v"
    "src/integration/image_edit_smart_test.v"
    "src/integration/image_routes_test.v"
    "src/diffusion/engine/preproc_openpose_seg_test.v"
    "src/diffusion/gpu_sd_flux/unet_upsample_align_test.v"
    "src/diffusion/engine/engine_assets_test.v"
)
EOF
    local t=""
    for t in \
        src/integration/image_prompt_assist_layers_test.v \
        src/integration/image_prompt_assist_compose_test.v \
        src/integration/image_prompt_assist_test.v \
        src/integration/image_prompt_assist_wire_contract_test.v \
        src/integration/image_edit_smart_test.v \
        src/integration/image_routes_test.v \
        src/diffusion/engine/preproc_openpose_seg_test.v \
        src/diffusion/gpu_sd_flux/unet_upsample_align_test.v \
        src/diffusion/engine/engine_assets_test.v; do
        printf 'fn test_ok() { assert true }\n' > "${d}/${t}"
    done
    printf 'fn f() { use_penult := rt.arch == .sdxl || rt.arch == .sd35; if rt.cancel_check() { return } }\n' > "${d}/src/diffusion/gpu_pipeline/gpu_pipeline_multi.v"
    printf 'fn f() { use_penult := rt.arch == .sdxl || rt.arch == .sd35 }\n' > "${d}/src/diffusion/gpu_pipeline/gpu_pipeline_multi_ext.v"
    printf 'if capture_layer && !use_penultimate {\n\t_ = diff_layernorm_bf16()\n}\n' > "${d}/src/diffusion/gpu_sd_flux/gpu_te_clip_t5.v"
    printf 'fused := [up[3], up[2], up[1], up[0]]\n' > "${d}/src/diffusion/preproc/preproc_openpose_seg.v"
    printf "pub fn (e &DiffusionEngine) ready_neural_preprocessors() []string { return ['openpose', 'seg'] }\n" > "${d}/src/diffusion/preproc/preproc_runtime.v"
    cat > "${d}/src/diffusion/gpu_pipeline/gpu_pipeline_ref_images.v" <<'EOF'
pub fn blend_reference_latents_f32() {}
fn decode_resize_ref_rgb() {}
fn validate_reference_images_b64() {}
EOF
    seq -f '// helper line %.0f' 0 1004 > "${d}/src/diffusion/gpu_pipeline/gpu_pipeline_multi_helpers.v"
    cat > "${d}/src/diffusion/core/exl3_linear.v" <<'EOF'
const exl3_dequant_cache_min_free_vram_bytes = u64(8) * 1024 * 1024 * 1024
const exl3_dequant_cache_max_bytes = u64(4) * 1024 * 1024 * 1024
fn exl3_dequant_cache_can_fit(free_vram_bytes u64, current_cached_bytes u64, k_dim int, n_dim int) bool {
	if current_cached_bytes > exl3_dequant_cache_max_bytes {
		return false
	}
	return free_vram_bytes >= exl3_dequant_cache_min_free_vram_bytes
}
EOF
    cat > "${d}/src/diffusion/gpu_weights/gpu_runner.v" <<'EOF'
fn exl3_get_or_cache_had_bf16() {
	mut current_cached_bytes := u64(0)
	for k, buf in ws.bf16_cache {
		if k.starts_with('__exl3_had_bf16__:') {
			current_cached_bytes += buf.bytes
		}
	}
	if !exl3_dequant_cache_can_fit(free_b, current_cached_bytes, k_dim, n_dim) {
		return
	}
}
EOF
    write_clean_y_fixture "${d}"
}

fixture_replace() {
    local file="$1" old="$2" new="$3" line pre rest out=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *"${old}"* ]]; then
            pre="${line%%"${old}"*}"
            rest="${line#*"${old}"}"
            line="${pre}${new}${rest}"
        fi
        out+="${line}"$'\n'
    done < "${file}"
    printf '%s' "${out}" > "${file}"
}

fixture_delete_line() {
    local file="$1" needle="$2" line out=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *"${needle}"* ]]; then
            continue
        fi
        out+="${line}"$'\n'
    done < "${file}"
    printf '%s' "${out}" > "${file}"
}

fixture_replace_next_line() {
    local file="$1" anchor="$2" old="$3" new="$4" line pre rest out="" armed=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${armed}" -eq 1 && "${line}" == *"${old}"* ]]; then
            pre="${line%%"${old}"*}"
            rest="${line#*"${old}"}"
            line="${pre}${new}${rest}"
            armed=0
        fi
        if [[ "${line}" == *"${anchor}"* ]]; then
            armed=1
        fi
        out+="${line}"$'\n'
    done < "${file}"
    printf '%s' "${out}" > "${file}"
}

assert_ext_sabotage_fails() {
    local label="$1" dir="$2" token="$3" out="" rc=0
    set +e
    out="$("${ES_GATE_SCAN}" escape-rca-ext "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || [[ "${out}" != *"${token}"* ]]; then
        echo "SELF-TEST FAIL: ${label} did not fail ${token} (rc=${rc})" >&2
        echo "${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: triggered RED"
}

assert_y_sabotage_fails() {
    local label="$1" dir="$2" token="$3" out="" rc=0
    set +e
    out="$(check_y_zero_leak_guards "${dir}" 2>&1)"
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
    local bt="" out=""
    ensure_ext_scanner || { echo "SELF-TEST FAIL: could not build es_gate_scan" >&2; return 2; }
    bt="$(mktemp -d "${TMPDIR:-/tmp}/escape_rca_ext_st.XXXXXX")"
    EXT_TMP_DIRS+=("${bt}")
    local pos="${bt}/pos"
    write_clean_ext_fixture "${pos}"
    out="$("${ES_GATE_SCAN}" escape-rca-ext "${pos}" 2>&1)" || { echo "SELF-TEST FAIL: pos failed: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-ext]: Gates L, M, N, O, P, Q, R, S, T, U, V, W, X GREEN"

    cp -a "${pos}" "${bt}/sab_l"
    fixture_replace "${bt}/sab_l/src/server/image_routes/image_api_ext.v" 'stride_px: 64' 'stride_px: 8'
    assert_ext_sabotage_fails "sabotage-L-stride8" "${bt}/sab_l" "FAIL [stride64_upsample_align]"

    cp -a "${pos}" "${bt}/sab_m1"
    fixture_delete_line "${bt}/sab_m1/web/admin/partials/tab-image-main.html" 'img_ai_edit_clear_btn'
    assert_ext_sabotage_fails "sabotage-M1-missing-clear-btn" "${bt}/sab_m1" "FAIL [ui_hydration_clear_mask_and_svg_sanitizer]"

    cp -a "${pos}" "${bt}/sab_m2"
    fixture_replace "${bt}/sab_m2/src/server/prompt_assist/image_prompt_assist_layers.v" "'<script', " ''
    assert_ext_sabotage_fails "sabotage-M2-missing-svg-script" "${bt}/sab_m2" "FAIL [ui_hydration_clear_mask_and_svg_sanitizer]"

    cp -a "${pos}" "${bt}/sab_n"
    fixture_replace "${bt}/sab_n/src/diffusion/gpu_pipeline/gpu_pipeline_multi.v" 'use_penult := rt.arch == .sdxl || rt.arch == .sd35' 'use_penult := rt.arch == .sdxl || rt.arch == .sd35 || plan.clip_skip >= 2'
    assert_ext_sabotage_fails "sabotage-N-penult-clip-skip" "${bt}/sab_n" "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers]"

    cp -a "${pos}" "${bt}/sab_o1"
    fixture_delete_line "${bt}/sab_o1/src/server/prompt_assist/image_prompt_assist_layers.v" 'fn repair_truncated_llm_json_object('
    assert_ext_sabotage_fails "sabotage-O1-missing-repair" "${bt}/sab_o1" "FAIL [truncated_json_repair_and_compact_retry]"

    cp -a "${pos}" "${bt}/sab_o2"
    fixture_delete_line "${bt}/sab_o2/AGENTS.md" 'ZERO-SERIAL-ORCHESTRATOR-BLOCKING'
    assert_ext_sabotage_fails "sabotage-O2-missing-rule40" "${bt}/sab_o2" "FAIL [truncated_json_repair_and_compact_retry]"

    cp -a "${pos}" "${bt}/sab_p1"
    fixture_delete_line "${bt}/sab_p1/scripts/fast_verify.sh" 'image_prompt_assist_layers_test.v'
    assert_ext_sabotage_fails "sabotage-P1-missing-fast-verify-test" "${bt}/sab_p1" "FAIL [full_coverage_and_cross_surface_wire_gate]"

    cp -a "${pos}" "${bt}/sab_p2"
    fixture_delete_line "${bt}/sab_p2/AGENTS.md" 'FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED'
    assert_ext_sabotage_fails "sabotage-P2-missing-rule41" "${bt}/sab_p2" "FAIL [full_coverage_and_cross_surface_wire_gate]"

    cp -a "${pos}" "${bt}/sab_q1"
    fixture_replace "${bt}/sab_q1/src/diffusion/preproc/preproc_neural.v" '$if cuda ?' '$if false ?'
    assert_ext_sabotage_fails "sabotage-Q1-cpu-only-preproc-neural" "${bt}/sab_q1" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    cp -a "${pos}" "${bt}/sab_q1b"
    fixture_replace "${bt}/sab_q1b/src/diffusion/preproc/preproc_neural.v" 'pn_linear_rows() {' $'pn_linear_rows() {\n\treturn\n}\nfn pn_linear_unused() {'
    assert_ext_sabotage_fails "sabotage-Q1b-cpu-only-linear-rows" "${bt}/sab_q1b" "pn_linear_rows missing"

    cp -a "${pos}" "${bt}/sab_q2"
    fixture_delete_line "${bt}/sab_q2/src/diffusion/gpu_pipeline/gpu_pipeline_multi.v" 'rt.cancel_check()'
    assert_ext_sabotage_fails "sabotage-Q2-missing-cancel-check" "${bt}/sab_q2" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    cp -a "${pos}" "${bt}/sab_q3"
    fixture_replace "${bt}/sab_q3/src/server/image_routes/image_api_ext.v" 'catalog_lookup_model_arch(model_name)' 'st.mu.@lock()'
    assert_ext_sabotage_fails "sabotage-Q3-catalog-locks-mu" "${bt}/sab_q3" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    cp -a "${pos}" "${bt}/sab_q4"
    fixture_replace "${bt}/sab_q4/web/admin/js/studio/pro/studio-modals.js" 'imgStudioAbortActiveOps()' 'noop()'
    assert_ext_sabotage_fails "sabotage-Q4-missing-ui-abort" "${bt}/sab_q4" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    cp -a "${pos}" "${bt}/sab_q5"
    fixture_replace "${bt}/sab_q5/web/admin/js/studio/pro/studio-modals.js" 'if (imgProgressInFlight) return;' ''
    assert_ext_sabotage_fails "sabotage-Q5-missing-poll-reentrancy-guard" "${bt}/sab_q5" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    cp -a "${pos}" "${bt}/sab_r1"
    fixture_replace "${bt}/sab_r1/src/server/prompt_assist/image_prompt_assist_plan.v" '"editor_ops":[],' ''
    assert_ext_sabotage_fails "sabotage-R1-missing-schema-editor-ops" "${bt}/sab_r1" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    cp -a "${pos}" "${bt}/sab_r2"
    fixture_replace "${bt}/sab_r2/src/server/prompt_assist/image_prompt_assist_ops.v" '{"op":"' ''
    assert_ext_sabotage_fails "sabotage-R2-missing-ops-example" "${bt}/sab_r2" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    cp -a "${pos}" "${bt}/sab_r3"
    fixture_replace "${bt}/sab_r3/src/server/prompt_assist/image_prompt_assist_ops.v" 'LIVE LAYER STACK:' ''
    assert_ext_sabotage_fails "sabotage-R3-missing-live-layer-stack-rule" "${bt}/sab_r3" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    cp -a "${pos}" "${bt}/sab_r4"
    fixture_replace_next_line "${bt}/sab_r4/src/server/http/router_dispatch.v" '/admin/app.js' 'no-cache' 'public, max-age=3600'
    assert_ext_sabotage_fails "sabotage-R4-missing-admin-nocache" "${bt}/sab_r4" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    cp -a "${pos}" "${bt}/sab_r4b"
    fixture_replace_next_line "${bt}/sab_r4b/src/server/http/router_dispatch.v" '/admin/assets/' 'no-cache' 'public, max-age=3600'
    assert_ext_sabotage_fails "sabotage-R4b-missing-admin-assets-nocache" "${bt}/sab_r4b" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    cp -a "${pos}" "${bt}/sab_s1"
    fixture_replace "${bt}/sab_s1/web/admin/js/studio/edit/layers-compose.js" " || refLow === 'l0' || refLow === 'layer_base'" ''
    assert_ext_sabotage_fails "sabotage-S1-missing-l0-base-alias" "${bt}/sab_s1" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    cp -a "${pos}" "${bt}/sab_s2"
    fixture_replace "${bt}/sab_s2/web/admin/js/studio/edit/layers-render.js" "String(idOrShort || '').toLowerCase()" "String(idOrShort || '')"
    assert_ext_sabotage_fails "sabotage-S2-case-sensitive-find-layer" "${bt}/sab_s2" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    cp -a "${pos}" "${bt}/sab_s3"
    fixture_replace "${bt}/sab_s3/web/admin/js/studio/edit/layers-exec.js" 'imgStudioFlattenPoints(op.points)' 'op.points'
    assert_ext_sabotage_fails "sabotage-S3-missing-flatten-points" "${bt}/sab_s3" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    cp -a "${pos}" "${bt}/sab_s4"
    fixture_delete_line "${bt}/sab_s4/src/server/prompt_assist/image_prompt_assist_ops.v" "'svg',"
    assert_ext_sabotage_fails "sabotage-S4-missing-svg-allowlist" "${bt}/sab_s4" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    cp -a "${pos}" "${bt}/sab_s5"
    fixture_replace "${bt}/sab_s5/src/server/prompt_assist/image_prompt_assist_plan.v" ' && !input.has_sel_editor_ops' ''
    assert_ext_sabotage_fails "sabotage-S5-missing-has-sel-editor-ops-guard" "${bt}/sab_s5" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    cp -a "${pos}" "${bt}/sab_t1"
    fixture_delete_line "${bt}/sab_t1/AGENTS.md" 'NO-AGENT-OWNED-SERVICE-TASKS'
    assert_ext_sabotage_fails "sabotage-T1-missing-rule45" "${bt}/sab_t1" "FAIL [no_agent_owned_service_tasks]"

    cp -a "${pos}" "${bt}/sab_t2"
    printf '#!/usr/bin/env bash\n./bin/engine-synthesis --serve\n' > "${bt}/sab_t2/scripts/start_bad.sh"
    assert_ext_sabotage_fails "sabotage-T2-foreground-service-launch" "${bt}/sab_t2" "FAIL [no_agent_owned_service_tasks]"

    cp -a "${pos}" "${bt}/sab_t3"
    printf '#!/usr/bin/env bash\nnohup ./bin/engine-synthesis --serve &\n' > "${bt}/sab_t3/scripts/start_bad.sh"
    assert_ext_sabotage_fails "sabotage-T3-nohup-without-setsid" "${bt}/sab_t3" "FAIL [no_agent_owned_service_tasks]"

    cp -a "${pos}" "${bt}/sab_t4"
    printf '#!/usr/bin/env bash\nsetsid nohup ./bin/engine-synthesis --serve >>/tmp/es.log 2>&1 &\n' > "${bt}/sab_t4/scripts/start_bad.sh"
    assert_ext_sabotage_fails "sabotage-T4-missing-stdin-devnull" "${bt}/sab_t4" "FAIL [no_agent_owned_service_tasks]"

    cp -a "${pos}" "${bt}/sab_t5"
    fixture_delete_line "${bt}/sab_t5/scripts/promote_prod.sh" 'disown'
    assert_ext_sabotage_fails "sabotage-T5-promote-missing-disown" "${bt}/sab_t5" "FAIL [no_agent_owned_service_tasks]"

    cp -a "${pos}" "${bt}/sab_u1"
    fixture_delete_line "${bt}/sab_u1/AGENTS.md" 'VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK'
    assert_ext_sabotage_fails "sabotage-U1-missing-rule46" "${bt}/sab_u1" "FAIL [verify_target_and_no_remote_deploy_in_repo]"

    cp -a "${pos}" "${bt}/sab_u2"
    printf '#!/usr/bin/env bash\nssh target-host "systemctl restart engine-synthesis"\n' > "${bt}/sab_u2/scripts/remote_deploy_bad.sh"
    assert_ext_sabotage_fails "sabotage-U2-remote-deploy-script" "${bt}/sab_u2" "FAIL [verify_target_and_no_remote_deploy_in_repo]"

    cp -a "${pos}" "${bt}/sab_v1"
    fixture_delete_line "${bt}/sab_v1/AGENTS.md" 'NEW-SURFACE-CONTRACT-AND-STRESS-TEST'
    assert_ext_sabotage_fails "sabotage-V1-missing-rule47" "${bt}/sab_v1" "FAIL [agent_surface_dom_and_wire_contract]"

    cp -a "${pos}" "${bt}/sab_v2"
    fixture_delete_line "${bt}/sab_v2/web/admin/partials/tab-image-main.html" 'img_scan_to_art_btn'
    assert_ext_sabotage_fails "sabotage-V2-dead-ui-action-dom-id" "${bt}/sab_v2" "FAIL [agent_surface_dom_and_wire_contract]"

    cp -a "${pos}" "${bt}/sab_v3"
    fixture_replace "${bt}/sab_v3/src/server/image_agent/image_agent_session.v" ',"kind":"image"' ''
    assert_ext_sabotage_fails "sabotage-V3-missing-staged-kind" "${bt}/sab_v3" "FAIL [agent_surface_dom_and_wire_contract]"

    cp -a "${pos}" "${bt}/sab_w1"
    fixture_replace "${bt}/sab_w1/src/diffusion/core/exl3_linear.v" 'u64(8)' 'u64(2)'
    assert_ext_sabotage_fails "sabotage-W1-low-vram-floor" "${bt}/sab_w1" "FAIL [exl3_dequant_cache_vram_guard]"

    cp -a "${pos}" "${bt}/sab_w2"
    fixture_delete_line "${bt}/sab_w2/src/diffusion/core/exl3_linear.v" 'exl3_dequant_cache_max_bytes'
    assert_ext_sabotage_fails "sabotage-W2-missing-max-bytes" "${bt}/sab_w2" "FAIL [exl3_dequant_cache_vram_guard]"

    cp -a "${pos}" "${bt}/sab_w3"
    fixture_replace "${bt}/sab_w3/src/diffusion/core/exl3_linear.v" 'u64(4)' 'u64(8)'
    assert_ext_sabotage_fails "sabotage-W3-over-cap" "${bt}/sab_w3" "FAIL [exl3_dequant_cache_vram_guard]"

    cp -a "${pos}" "${bt}/sab_w4"
    fixture_replace "${bt}/sab_w4/src/diffusion/gpu_weights/gpu_runner.v" 'exl3_dequant_cache_can_fit(free_b, current_cached_bytes,' 'exl3_dequant_cache_can_fit(free_b, u64(0),'
    assert_ext_sabotage_fails "sabotage-W4-runner-missing-cached-arg" "${bt}/sab_w4" "FAIL [exl3_dequant_cache_vram_guard]"

    cp -a "${pos}" "${bt}/sab_x1"
    fixture_replace "${bt}/sab_x1/web/admin/js/studio/agent/agent-sse-chat.js" 'max_turns: 0' 'max_turns: 8'
    assert_ext_sabotage_fails "sabotage-X1-hardcoded-max-turns" "${bt}/sab_x1" "FAIL [prod_bug_escape_regressions]"

    cp -a "${pos}" "${bt}/sab_x2"
    fixture_delete_line "${bt}/sab_x2/src/diffusion/engine/engine_wiring.v" 'active_qwen_rt.stream'
    assert_ext_sabotage_fails "sabotage-X2-free-without-detach" "${bt}/sab_x2" "FAIL [prod_bug_escape_regressions]"

    cp -a "${pos}" "${bt}/sab_x3"
    fixture_replace "${bt}/sab_x3/src/server/image_agent/image_agent_session.v" 'if exec_out.ok {' 'if true {'
    assert_ext_sabotage_fails "sabotage-X3-unguarded-dedup-fingerprint" "${bt}/sab_x3" "FAIL [prod_bug_escape_regressions]"

    cp -a "${pos}" "${bt}/sab_x4"
    fixture_replace "${bt}/sab_x4/src/server/image_agent/image_agent_session.v" '"reasoning_content"' '""'
    assert_ext_sabotage_fails "sabotage-X4-missing-reasoning-content" "${bt}/sab_x4" "FAIL [prod_bug_escape_regressions]"

    cp -a "${pos}" "${bt}/sab_x5"
    printf 'const image_agent_max_diffusion_calls = 4\n' > "${bt}/sab_x5/src/server/image_agent/image_agent_bad.v"
    assert_ext_sabotage_fails "sabotage-X5-diffusion-budget-reintroduced" "${bt}/sab_x5" "FAIL [prod_bug_escape_regressions]"

    cp -a "${pos}" "${bt}/sab_x6"
    fixture_replace "${bt}/sab_x6/src/cognition/parser/stream_parser.v" 'p.tool_call_index += 0' "out << StreamDelta{content: '[TOOL_CALLS]' + name + '[ARGS]' + raw_args}"
    assert_ext_sabotage_fails "sabotage-X6-unconditional-tool-calls-leak" "${bt}/sab_x6" "FAIL [prod_bug_escape_regressions]"

    run_gate_y_self_test
    echo "SELF-TEST VERDICT: GREEN (1 positive + 44 sabotage RED proofs + Gate Y suite passed)"
}

if [[ "${GATE_Y_ONLY}" -eq 1 ]]; then
    if [[ "${SELF_TEST}" -eq 1 ]]; then
        run_gate_y_self_test
        exit $?
    fi
    check_y_zero_leak_guards "${REPO_ROOT}"
    exit $?
fi
if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
run_all "${REPO_ROOT}" || exit $?
