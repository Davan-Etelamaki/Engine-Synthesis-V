#!/usr/bin/env bash
# escape_rca_gates_ext.sh — Extended escape-RCA regression gates (Gates L, M, N, O, P, Q, R, S, T, U, V, W, X):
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
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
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
        -h|--help)
            printf '%s\n' "Usage: escape_rca_gates_ext.sh [--repo <path>] [--self-test]"
            exit 0
            ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

strip_c_comments() {
    awk '{
        line = $0
        sub(/\r$/, "", line)
        n = length(line)
        out = ""
        for (i = 1; i <= n; i++) {
            c = substr(line, i, 1)
            nc = (i < n) ? substr(line, i + 1, 1) : ""
            if (in_block) {
                if (c == "*" && nc == "/") { in_block = 0; i++ }
                continue
            }
            if (in_sq) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "\047") { in_sq = 0 }
                continue
            }
            if (in_dq) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "\"") { in_dq = 0 }
                continue
            }
            if (in_bt) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "`") { in_bt = 0 }
                continue
            }
            if (c == "/" && nc == "/") break
            if (c == "/" && nc == "*") { in_block = 1; i++; continue }
            if (c == "\047") in_sq = 1
            if (c == "\"") in_dq = 1
            if (c == "`") in_bt = 1
            out = out c
        }
        print out
    }' "$1"
}

strip_html_comments() {
    awk '{
        line = $0
        sub(/\r$/, "", line)
        out = ""
        while (length(line) > 0) {
            if (in_cmt) {
                idx = index(line, "-->")
                if (idx == 0) { line = "" } else { line = substr(line, idx + 3); in_cmt = 0 }
            } else {
                idx = index(line, "<!--")
                if (idx == 0) { out = out line; line = "" } else {
                    out = out substr(line, 1, idx - 1)
                    line = substr(line, idx + 4)
                    in_cmt = 1
                }
            }
        }
        print out
    }' "$1"
}

extract_fn_body() {
    awk -v target="$1" '{
        if (!started) {
            pat = "(^|[^A-Za-z0-9_])(fn|function)[ \t]+(\\([^)]*\\)[ \t]+)?" target "[ \t]*\\("
            if ($0 !~ pat) next
            started = 1
        }
        n = length($0)
        for (i = 1; i <= n; i++) {
            c = substr($0, i, 1)
            if (in_sq) { if (c == "\\" && i < n) { i++; continue } if (c == "\047") in_sq = 0; continue }
            if (in_dq) { if (c == "\\" && i < n) { i++; continue } if (c == "\"") in_dq = 0; continue }
            if (in_bt) { if (c == "\\" && i < n) { i++; continue } if (c == "`") in_bt = 0; continue }
            if (c == "\047") { in_sq = 1; continue }
            if (c == "\"") { in_dq = 1; continue }
            if (c == "`") { in_bt = 1; continue }
            if (c == "{") { depth++; opened = 1 } else if (c == "}" && opened) { depth-- }
        }
        print $0
        if (opened && depth == 0) { found = 1; exit 0 }
    } END { exit !found }'
}

extract_match_arm() {
    awk -v key="$1" '{
        if (!started) {
            pat = "\047" key "\047[ \t]*\\{"
            if ($0 !~ pat) next
            started = 1
        }
        n = length($0)
        for (i = 1; i <= n; i++) {
            c = substr($0, i, 1)
            if (c == "{") { depth++; opened = 1 } else if (c == "}" && opened) { depth-- }
        }
        print $0
        if (opened && depth == 0) { found = 1; exit 0 }
    } END { exit !found }'
}

# Gate L: stride64_upsample_align
check_stride64_upsample_align() {
    local r="$1" failed=0 f="" c="" arm="" cnt=0
    local api="$1/src/server/image_api_ext.v" js="$1/web/admin.js"
    local ea="$1/src/diffusion/engine_assets.v" eng="$1/src/diffusion/engine.v"
    local align="$1/src/diffusion/unet_upsample_align.v"
    for f in "${api}" "${js}" "${ea}" "${eng}" "${align}" \
        "$1/src/diffusion/gpu_unet_fast.v" "$1/src/diffusion/gpu_unet_sd.v" "$1/src/diffusion/unet_sd.v"; do
        [[ -f "${f}" ]] || { echo "FAIL [stride64_upsample_align] missing ${f}" >&2; return 1; }
    done
    c="$(strip_c_comments "${api}")"
    if grep -qE 'stride_px:[[:space:]]*8([^0-9]|$)' <<< "${c}"; then
        echo "FAIL [stride64_upsample_align] image_api_ext.v contains forbidden stride_px: 8" >&2
        failed=1
    fi
    for f in sd15 sdxl; do
        arm="$(extract_match_arm "${f}" <<< "${c}" || true)"
        cnt="$(grep -cE 'stride_px:[[:space:]]*64([^0-9]|$)' <<< "${arm}" || true)"
        if [[ "${cnt}" -lt 2 ]]; then
            echo "FAIL [stride64_upsample_align] image_api_ext.v '${f}' arm must set stride_px: 64 (>=2 presets, got ${cnt})" >&2
            failed=1
        fi
    done
    c="$(strip_c_comments "${js}")"
    grep -qE '\(isSd15[[:space:]]*\|\|[[:space:]]*isSdxl\)[[:space:]]*\?[[:space:]]*64[[:space:]]*:[[:space:]]*16' <<< "${c}" \
        || { echo "FAIL [stride64_upsample_align] web/admin.js fallback stride_px must be 64 for sd15/sdxl" >&2; failed=1; }
    c="$(strip_c_comments "${ea}")"
    for f in arch_pixel_stride snap_dim_to_stride resolve_edit_target_dims_for_arch; do
        grep -qw "${f}" <<< "${c}" || { echo "FAIL [stride64_upsample_align] engine_assets.v missing ${f}" >&2; failed=1; }
    done
    c="$(strip_c_comments "${eng}")"
    grep -qw 'resolve_edit_plan_and_dims' <<< "${c}" \
        || { echo "FAIL [stride64_upsample_align] engine.v missing resolve_edit_plan_and_dims" >&2; failed=1; }
    for f in gpu_unet_fast.v gpu_unet_sd.v unet_sd.v; do
        c="$(strip_c_comments "${r}/src/diffusion/${f}")"
        grep -qF 'maybe_crop_upsample_' <<< "${c}" \
            || { echo "FAIL [stride64_upsample_align] ${f} missing maybe_crop_upsample_ call" >&2; failed=1; }
    done
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [stride64_upsample_align]"
}

# Gate M: ui_hydration_clear_mask_and_svg_sanitizer
check_ui_hydration_clear_mask_and_svg_sanitizer() {
    local r="$1" failed=0 tok="" hc="" jc="" lc="" fn="" svg_list=""
    local html="$1/web/admin.html" js="$1/web/admin.js" layers="$1/src/server/image_prompt_assist_layers.v"
    for tok in "${html}" "${js}" "${layers}"; do
        [[ -f "${tok}" ]] || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] missing ${tok}" >&2; return 1; }
    done
    hc="$(strip_html_comments "${html}")"
    for tok in img_ai_edit_clear_btn img_ai_edit_restore_orig_btn img_layer_modal img_ref_preview_modal; do
        grep -qF "id=\"${tok}\"" <<< "${hc}" \
            || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.html missing id=\"${tok}\"" >&2; failed=1; }
    done
    jc="$(strip_c_comments "${js}")"
    fn="$(extract_fn_body "imgStudioLoadCatalogs" <<< "${jc}" || true)"
    grep -qF 'active_model' <<< "${fn}" && grep -qF 'm.loaded' <<< "${fn}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] imgStudioLoadCatalogs must hydrate active_model and m.loaded" >&2; failed=1; }
    fn="$(extract_fn_body "imgStudioClearAiEdits" <<< "${jc}" || true)"
    grep -qF 'aiGenerated' <<< "${fn}" && grep -qF 'auto_planned' <<< "${fn}" && grep -qi 'mask' <<< "${fn}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] imgStudioClearAiEdits must clear mask, aiGenerated layers, and auto_planned CNs" >&2; failed=1; }
    grep -qF 'mask_b64 =' <<< "${jc}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing mask_b64 export" >&2; failed=1; }
    grep -qE 'function[[:space:]]+imgStudioDrawRefMaskOverlay[[:space:]]*\(' <<< "${jc}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing imgStudioDrawRefMaskOverlay" >&2; failed=1; }
    grep -qF 'op.adjust' <<< "${jc}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing op.adjust signed delta handling" >&2; failed=1; }
    grep -qE 'function[[:space:]]+imgStudioAutoCutoutBgCanvas[[:space:]]*\(' <<< "${jc}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing imgStudioAutoCutoutBgCanvas" >&2; failed=1; }
    grep -qE 'invert:[[:space:]]*false' <<< "${jc}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing invert: false on planMaskShapes" >&2; failed=1; }
    grep -qF 'sh.x1' <<< "${jc}" \
        || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing sh.x1 for vector text shapes" >&2; failed=1; }
    lc="$(strip_c_comments "${layers}")"
    fn="$(extract_fn_body "sanitize_prompt_assist_svg" <<< "${lc}" || true)"
    for tok in '<script' '<foreignobject' '<animate' '<set' '<image' '&#' 'data:' '<?' 'javascript:' 'http://'; do
        grep -qF "'${tok}'" <<< "${fn}" \
            || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] sanitize_prompt_assist_svg missing token ${tok}" >&2; failed=1; }
    done
    if ! grep -qF "'url('" <<< "${fn}"; then
        if ! grep -qw 'svg_has_external_url' <<< "${fn}" || ! grep -qE 'fn[[:space:]]+svg_has_external_url[[:space:]]*\(' <<< "${lc}"; then
            echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] sanitize_prompt_assist_svg missing 'url(' check or svg_has_external_url helper" >&2
            failed=1
        fi
    fi
    svg_list="$(awk '/const[ \t]+IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS[ \t]*=/{f=1} f{print; if(/\];/) exit 0}' <<< "${jc}")"
    fn="$(extract_fn_body "imgStudioSanitizeSvg" <<< "${jc}" || true)"
    svg_list="${svg_list}"$'\n'"${fn}"
    for tok in '<script' '<foreignobject' '<animate' '<set' '<image' '&#' 'data:' '<?' 'javascript:' 'http://' 'url('; do
        grep -qF "${tok}" <<< "${svg_list}" \
            || { echo "FAIL [ui_hydration_clear_mask_and_svg_sanitizer] imgStudioSanitizeSvg missing token ${tok}" >&2; failed=1; }
    done
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [ui_hydration_clear_mask_and_svg_sanitizer]"
}

# Gate N: sd15_clip_skip_openpose_seg_and_ref_helpers
check_sd15_clip_skip_openpose_seg_and_ref_helpers() {
    local r="$1" failed=0 c="" fn="" f="" lines=0
    local multi="$1/src/diffusion/gpu_pipeline_multi.v" multi_ext="$1/src/diffusion/gpu_pipeline_multi_ext.v"
    local clip="$1/src/diffusion/gpu_te_clip_t5.v" opseg="$1/src/diffusion/preproc_openpose_seg.v"
    local prt="$1/src/diffusion/preproc_runtime.v" refs="$1/src/diffusion/gpu_pipeline_ref_images.v"
    local helpers="$1/src/diffusion/gpu_pipeline_multi_helpers.v"
    for f in "${multi}" "${multi_ext}" "${clip}" "${opseg}" "${prt}" "${refs}" "${helpers}"; do
        [[ -f "${f}" ]] || { echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] missing ${f}" >&2; return 1; }
    done
    for f in "${multi}" "${multi_ext}"; do
        c="$(strip_c_comments "${f}")"
        if grep -qE 'use_penult.*\|\|[[:space:]]*(plan\.)?clip_skip[[:space:]]*>=[[:space:]]*2' <<< "${c}"; then
            echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] $(basename "${f}") must not OR clip_skip >= 2 into use_penult" >&2
            failed=1
        fi
    done
    c="$(strip_c_comments "${clip}")"
    awk '/if[ \t]+capture_layer[ \t]*&&[ \t]*!use_penultimate/{f=1} f{s=s" "$0; if(s~/diff_layernorm_bf16/){ok=1; exit 0} if(++n>5){exit 1}} END{exit !ok}' <<< "${c}" \
        || { echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] gpu_te_clip_t5.v must apply diff_layernorm_bf16 when capture_layer && !use_penultimate" >&2; failed=1; }
    c="$(strip_c_comments "${opseg}")"
    grep -qF '[up[3], up[2], up[1], up[0]]' <<< "${c}" \
        || { echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] preproc_openpose_seg.v missing reversed [up[3], up[2], up[1], up[0]] concat" >&2; failed=1; }
    c="$(strip_c_comments "${prt}")"
    fn="$(extract_fn_body "ready_neural_preprocessors" <<< "${c}" || true)"
    grep -qF "'openpose'" <<< "${fn}" && grep -qF "'seg'" <<< "${fn}" \
        || { echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] ready_neural_preprocessors() must check openpose and seg" >&2; failed=1; }
    c="$(strip_c_comments "${refs}")"
    for f in blend_reference_latents_f32 decode_resize_ref_rgb validate_reference_images_b64; do
        grep -qE "fn[[:space:]]+${f}[[:space:]]*\(" <<< "${c}" \
            || { echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] gpu_pipeline_ref_images.v missing fn ${f}()" >&2; failed=1; }
    done
    lines="$(wc -l < "${helpers}" | tr -d ' ')"
    if [[ "${lines}" -lt 1000 ]]; then
        echo "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] gpu_pipeline_multi_helpers.v truncated (${lines} < 1000 LOC)" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [sd15_clip_skip_openpose_seg_and_ref_helpers]"
}

# Gate O: truncated_json_repair_and_compact_retry
check_truncated_json_repair_and_compact_retry() {
    local failed=0 lc="" sc="" pc="" retry_blk="" norm_fn="" rules_fn=""
    local layers="$1/src/server/image_prompt_assist_layers.v"
    local srv="$1/src/server/image_prompt_assist.v"
    local plan="$1/src/server/image_prompt_assist_plan.v"
    local agents="$1/AGENTS.md"
    for f in "${layers}" "${srv}" "${plan}" "${agents}"; do
        [[ -f "${f}" ]] || { echo "FAIL [truncated_json_repair_and_compact_retry] missing ${f}" >&2; return 1; }
    done
    lc="$(strip_c_comments "${layers}")"
    grep -qE 'fn[[:space:]]+repair_truncated_llm_json_object[[:space:]]*\(' <<< "${lc}" \
        || { echo "FAIL [truncated_json_repair_and_compact_retry] image_prompt_assist_layers.v missing fn repair_truncated_llm_json_object()" >&2; failed=1; }
    sc="$(strip_c_comments "${srv}")"
    if grep -qE 'repair_truncated_llm_json_object[[:space:]]*\(' <<< "${sc}"; then
        :
    elif grep -qE 'try_repair_prompt_assist_responses[[:space:]]*\(' <<< "${sc}"; then
        local wrap_fn=""
        wrap_fn="$(extract_fn_body "try_repair_prompt_assist_responses" <<< "${lc}" || true)"
        if [[ -z "${wrap_fn}" ]] || ! grep -qE 'repair_truncated_llm_json_object[[:space:]]*\(' <<< "${wrap_fn}"; then
            echo "FAIL [truncated_json_repair_and_compact_retry] try_repair_prompt_assist_responses() must exist in layers.v and call repair_truncated_llm_json_object()" >&2
            failed=1
        fi
    else
        echo "FAIL [truncated_json_repair_and_compact_retry] image_prompt_assist.v must invoke repair_truncated_llm_json_object() or try_repair_prompt_assist_responses()" >&2
        failed=1
    fi
    pc="$(strip_c_comments "${plan}")"
    retry_blk="$(awk '/strict_retry/{f=1} f{print; if(++n>20) exit 0}' <<< "${sc}")"
    if [[ -z "${retry_blk}" ]] || ! grep -qiE 'minified|single-line|single line' <<< "${retry_blk}"; then
        retry_blk="$(awk '/if[[:space:]]+rev\.strict_retry/{f=1} f{print; if(++n>10) exit 0}' <<< "${pc}")"
    fi
    if [[ -z "${retry_blk}" ]] || ! grep -qiE 'minified|single-line|single line' <<< "${retry_blk}"; then
        echo "FAIL [truncated_json_repair_and_compact_retry] strict_retry (in image_prompt_assist.v or image_prompt_assist_plan.v) must instruct minified single-line JSON" >&2
        failed=1
    fi
    rules_fn="$(extract_fn_body "prompt_assist_edit_rules" <<< "${pc}" || true)"
    if [[ -z "${rules_fn}" ]]; then
        echo "FAIL [truncated_json_repair_and_compact_retry] prompt_assist_edit_rules() missing in image_prompt_assist_plan.v" >&2
        failed=1
    else
        grep -qiE 'minified|single-line|single line' <<< "${rules_fn}" \
            || { echo "FAIL [truncated_json_repair_and_compact_retry] image_prompt_assist_plan.v must require minified single-line JSON" >&2; failed=1; }
    fi
    norm_fn="$(extract_fn_body "normalize_plan_edit" <<< "${pc}" || true)"
    if [[ -z "${norm_fn}" ]] \
        || ! grep -qE 'x1' <<< "${norm_fn}" || ! grep -qE 'x2' <<< "${norm_fn}" \
        || ! grep -qE 'y1' <<< "${norm_fn}" || ! grep -qE 'y2' <<< "${norm_fn}"; then
        echo "FAIL [truncated_json_repair_and_compact_retry] normalize_plan_edit must prune full-canvas [0,0,1,1] regions" >&2
        failed=1
    fi
    grep -qF 'TRUNCATED-JSON-REPAIR-AND-LAYER-PARITY' "${agents}" \
        || { echo "FAIL [truncated_json_repair_and_compact_retry] AGENTS.md missing TRUNCATED-JSON-REPAIR-AND-LAYER-PARITY" >&2; failed=1; }
    grep -qF 'ZERO-SERIAL-ORCHESTRATOR-BLOCKING' "${agents}" \
        || { echo "FAIL [truncated_json_repair_and_compact_retry] AGENTS.md missing ZERO-SERIAL-ORCHESTRATOR-BLOCKING" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [truncated_json_repair_and_compact_retry]"
}

# Gate P: full_coverage_and_cross_surface_wire_gate
check_full_coverage_and_cross_surface_wire_gate() {
    local r="$1" fv="$1/scripts/fast_verify.sh" agents="$1/AGENTS.md" failed=0 fv_c="" t=""
    local -a req_tests=(
        "src/server/image_prompt_assist_layers_test.v"
        "src/server/image_prompt_assist_compose_test.v"
        "src/server/image_prompt_assist_test.v"
        "src/server/image_prompt_assist_wire_contract_test.v"
        "src/server/image_edit_smart_test.v"
        "src/server/image_routes_test.v"
        "src/diffusion/preproc_openpose_seg_test.v"
        "src/diffusion/unet_upsample_align_test.v"
        "src/diffusion/engine_assets_test.v"
    )
    [[ -f "${fv}" ]] || { echo "FAIL [full_coverage_and_cross_surface_wire_gate] missing ${fv}" >&2; return 1; }
    [[ -f "${agents}" ]] || { echo "FAIL [full_coverage_and_cross_surface_wire_gate] missing ${agents}" >&2; return 1; }
    fv_c="$(awk '{ sub(/\r$/, ""); if ($0 ~ /^[ \t]*#/) next; print }' "${fv}")"
    for t in "${req_tests[@]}"; do
        if [[ ! -f "${r}/${t}" ]]; then
            echo "FAIL [full_coverage_and_cross_surface_wire_gate] missing test file ${t}" >&2
            failed=1
        fi
        if ! grep -qF "${t}" <<< "${fv_c}"; then
            echo "FAIL [full_coverage_and_cross_surface_wire_gate] ${t} not wired in scripts/fast_verify.sh" >&2
            failed=1
        fi
    done
    grep -qF 'FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED' "${agents}" \
        || { echo "FAIL [full_coverage_and_cross_surface_wire_gate] AGENTS.md missing FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [full_coverage_and_cross_surface_wire_gate]"
}

# Gate Q: no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring
check_no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring() {
    local r="$1" failed=0 c="" fn="" blk="" f=""
    local pn="$1/src/diffusion/preproc_neural.v"
    local ew="$1/src/diffusion/engine_wiring.v"
    local multi="$1/src/diffusion/gpu_pipeline_multi.v"
    local snap="$1/src/server/image_catalog_snapshot.v"
    local api="$1/src/server/image_api_ext.v"
    local js="$1/web/admin.js"
    for f in "${pn}" "${ew}" "${multi}" "${snap}" "${api}" "${js}"; do
        [[ -f "${f}" ]] || { echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] missing ${f}" >&2; return 1; }
    done
    # (a) preproc_neural.v heavy ops MUST dispatch via $if cuda ?
    c="$(strip_c_comments "${pn}")"
    for f in pn_conv2d_nchw pn_conv_transpose2d_nchw pn_linear_rows; do
        fn="$(extract_fn_body "${f}" <<< "${c}" || true)"
        if [[ -z "${fn}" ]] || ! grep -qF '$if cuda ?' <<< "${fn}"; then
            echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] preproc_neural.v ${f} missing \$if cuda ? GPU dispatch" >&2
            failed=1
        fi
    done
    # (b) engine_wiring.v + gpu_pipeline_multi.v cancel_check and progress_cb wiring
    c="$(strip_c_comments "${ew}")"
    if ! grep -qE 'set_run_callbacks\([^)]*cancel_check[^)]*progress_cb' <<< "${c}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] engine_wiring.v missing set_run_callbacks cancel_check/progress_cb wiring" >&2
        failed=1
    fi
    if ! grep -qE 'active_rt\.cancel_check[[:space:]]*=[[:space:]]*eng\.cancel_check' <<< "${c}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] engine_wiring.v missing active_rt.cancel_check = eng.cancel_check" >&2
        failed=1
    fi
    c="$(strip_c_comments "${multi}")"
    if ! grep -qF 'rt.cancel_check()' <<< "${c}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] gpu_pipeline_multi.v missing rt.cancel_check() in denoising loop" >&2
        failed=1
    fi
    # (c) Lock-free catalog snapshot + interrupt_epoch bump
    c="$(strip_c_comments "${snap}")"
    grep -qE 'fn[[:space:]]+catalog_lookup_model_arch[[:space:]]*\(' <<< "${c}" \
        || { echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] image_catalog_snapshot.v missing fn catalog_lookup_model_arch()" >&2; failed=1; }
    c="$(strip_c_comments "${api}")"
    fn="$(extract_fn_body "lookup_image_model_arch" <<< "${c}" || true)"
    if [[ -z "${fn}" ]] || ! grep -qF 'catalog_lookup_model_arch(' <<< "${fn}" || grep -qF 'st.mu.@lock()' <<< "${fn}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] lookup_image_model_arch must call catalog_lookup_model_arch() with zero st.mu.@lock()" >&2
        failed=1
    fi
    fn="$(extract_fn_body "request_image_gen_interrupt" <<< "${c}" || true)"
    if [[ -z "${fn}" ]] || ! grep -qE 'interrupt_epoch' <<< "${fn}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] request_image_gen_interrupt must bump interrupt_epoch" >&2
        failed=1
    fi
    # (d) UI AbortController signal forwarding + interrupt abort + pollImgProgress re-entrancy guard
    c="$(strip_c_comments "${js}")"
    fn="$(extract_fn_body "reqJson" <<< "${c}" || true)"
    if [[ -z "${fn}" ]] || ! grep -qE 'reqJson\([^)]*\bsignal\b' <<< "${fn}" || ! grep -qE 'reqRaw\([^)]*\bsignal\b' <<< "${fn}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] reqJson must accept and forward signal to reqRaw" >&2
        failed=1
    fi
    blk="$(awk '/img_interrupt_btn/{f=1} f{print; if(++n>20) exit 0}' <<< "${c}")"
    if [[ -z "${blk}" ]] || ! grep -qF 'imgStudioAbortActiveOps()' <<< "${blk}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] #img_interrupt_btn must invoke imgStudioAbortActiveOps()" >&2
        failed=1
    fi
    blk="$(awk '/const[ \t]+pollImgProgress[ \t]*=/{f=1} f{print; if(++n>50) exit 0}' <<< "${c}")"
    if [[ -z "${blk}" ]] || ! grep -qE 'if[[:space:]]*\([[:space:]]*imgProgressInFlight[[:space:]]*\)' <<< "${blk}"; then
        echo "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] pollImgProgress must guard re-entrancy with imgProgressInFlight" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"
}

# Gate R: vlm_editor_ops_schema_and_admin_nocache
check_vlm_editor_ops_schema_and_admin_nocache() {
    local failed=0 c="" schema_line="" fn="" arm=""
    local plan="$1/src/server/image_prompt_assist_plan.v"
    local ops="$1/src/server/image_prompt_assist_ops.v"
    local rtr="$1/src/server/router_dispatch.v"
    for f in "${plan}" "${ops}" "${rtr}"; do
        [[ -f "${f}" ]] || { echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] missing ${f}" >&2; return 1; }
    done
    c="$(strip_c_comments "${plan}")"
    schema_line="$(grep 'Required minimal schema' <<< "${c}" || true)"
    if [[ -z "${schema_line}" ]]; then
        echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] image_prompt_assist_plan.v missing 'Required minimal schema' line" >&2
        failed=1
    else
        grep -qF '"editor_ops":[]' <<< "${schema_line}" \
            || { echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] Required minimal schema missing \"editor_ops\":[]" >&2; failed=1; }
        grep -qF '"skip_diffusion":false' <<< "${schema_line}" \
            || { echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] Required minimal schema missing \"skip_diffusion\":false" >&2; failed=1; }
    fi
    c="$(strip_c_comments "${ops}")"
    fn="$(extract_fn_body "prompt_assist_editor_ops_rules" <<< "${c}" || true)"
    if [[ -z "${fn}" ]]; then
        echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] image_prompt_assist_ops.v missing fn prompt_assist_editor_ops_rules()" >&2
        failed=1
    else
        grep -qF '{"op":"' <<< "${fn}" \
            || { echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] prompt_assist_editor_ops_rules missing concrete {\"op\":\" JSON example" >&2; failed=1; }
        grep -qF 'LIVE LAYER STACK:' <<< "${fn}" \
            || { echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] prompt_assist_editor_ops_rules missing LIVE LAYER STACK: targeting rule" >&2; failed=1; }
    fi
    c="$(strip_c_comments "${rtr}")"
    arm="$(extract_match_arm "/admin" <<< "${c}" || true)"
    if [[ -z "${arm}" ]] || ! grep -qF '.cache_control' <<< "${arm}" || ! grep -qF 'no-cache' <<< "${arm}"; then
        echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] router_dispatch.v '/admin' missing Cache-Control no-cache header" >&2
        failed=1
    fi
    arm="$(extract_match_arm "/admin/app[.]js" <<< "${c}" || true)"
    if [[ -z "${arm}" ]] || ! grep -qF '.cache_control' <<< "${arm}" || ! grep -qF 'no-cache' <<< "${arm}"; then
        echo "FAIL [vlm_editor_ops_schema_and_admin_nocache] router_dispatch.v '/admin/app.js' missing Cache-Control no-cache header" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [vlm_editor_ops_schema_and_admin_nocache]"
}

# Gate S: l0_ref_flatten_svg_and_sel_ops
check_l0_ref_flatten_svg_and_sel_ops() {
    local failed=0 c="" fn="" alias_line="" allow_list="" tok="" f=""
    local js="$1/web/admin.js"
    local ops="$1/src/server/image_prompt_assist_ops.v"
    local plan="$1/src/server/image_prompt_assist_plan.v"
    for f in "${js}" "${ops}" "${plan}"; do
        [[ -f "${f}" ]] || { echo "FAIL [l0_ref_flatten_svg_and_sel_ops] missing ${f}" >&2; return 1; }
    done
    c="$(strip_c_comments "${js}")"
    # S1: imgStudioComposeReferenceCanvas includes l0/layer_base in isBaseAlias and /^l\d+$/ lookup
    fn="$(extract_fn_body "imgStudioComposeReferenceCanvas" <<< "${c}" || true)"
    alias_line="$(grep 'const[[:space:]]*isBaseAlias[[:space:]]*=' <<< "${fn}" | head -n 1 || true)"
    if [[ -z "${alias_line}" ]] || ! grep -qF "refLow === 'l0'" <<< "${alias_line}" || ! grep -qF "refLow === 'layer_base'" <<< "${alias_line}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S1: imgStudioComposeReferenceCanvas isBaseAlias missing refLow === 'l0' or refLow === 'layer_base'" >&2
        failed=1
    fi
    if ! grep -qF '/^l\d+$/' <<< "${fn}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S1: imgStudioComposeReferenceCanvas missing /^l\\d+\$/ layer lookup" >&2
        failed=1
    fi
    # S2: imgStudioFindLayerById resolves l0/base/original/layer_base case-insensitively
    fn="$(extract_fn_body "imgStudioFindLayerById" <<< "${c}" || true)"
    if [[ -z "${fn}" ]] || ! grep -qF '.toLowerCase()' <<< "${fn}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S2: imgStudioFindLayerById missing toLowerCase()" >&2
        failed=1
    fi
    for tok in "'l0'" "'base'" "'original'" "'layer_base'"; do
        if ! grep -qF "${tok}" <<< "${fn}"; then
            echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S2: imgStudioFindLayerById missing alias ${tok}" >&2
            failed=1
        fi
    done
    # S3: imgStudioExecuteEditorOps normalizes op.target -> op.layer and flattens op.points
    fn="$(extract_fn_body "imgStudioExecuteEditorOps" <<< "${c}" || true)"
    if [[ -z "${fn}" ]] || ! grep -qE 'if[[:space:]]*\([[:space:]]*!op\.layer[[:space:]]*&&[[:space:]]*op\.target[[:space:]]*\)' <<< "${fn}" || ! grep -qE 'op\.layer[[:space:]]*=[[:space:]]*op\.target' <<< "${fn}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S3: imgStudioExecuteEditorOps missing op.target -> op.layer normalization" >&2
        failed=1
    fi
    if [[ -z "${fn}" ]] || ! grep -qE 'op\.points[[:space:]]*=[[:space:]]*imgStudioFlattenPoints\(' <<< "${fn}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S3: imgStudioExecuteEditorOps missing imgStudioFlattenPoints normalization" >&2
        failed=1
    fi
    # S4: image_prompt_assist_ops.v allowlists 'svg' (via canonical schema or legacy const) and calls sanitize_prompt_assist_svg
    c="$(strip_c_comments "${ops}")"
    local schema_file="$1/src/diffusion/image_ops_schema.v"
    if grep -qE 'diffusion\.is_canonical_editor_op[[:space:]]*\(' <<< "${c}"; then
        if [[ ! -f "${schema_file}" ]] || ! grep -qE "op:[[:space:]]*'svg'" "${schema_file}"; then
            echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S4: canonical image_ops_schema.v missing 'svg'" >&2
            failed=1
        fi
    else
        allow_list="$(awk '/const[ \t]+prompt_assist_editor_op_allowlist[ \t]*=/{f=1} f{print; if(/\]/) exit 0}' <<< "${c}")"
        if [[ -z "${allow_list}" ]] || ! grep -qF "'svg'" <<< "${allow_list}"; then
            echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S4: prompt_assist_editor_op_allowlist missing 'svg'" >&2
            failed=1
        fi
    fi
    if ! grep -qE 'sanitize_prompt_assist_svg[[:space:]]*\(' <<< "${c}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S4: image_prompt_assist_ops.v missing sanitize_prompt_assist_svg() call" >&2
        failed=1
    fi
    # S5: image_prompt_assist_plan.v guards regions stripping and invert_mask reset with && !input.has_sel_editor_ops
    c="$(strip_c_comments "${plan}")"
    fn="$(extract_fn_body "normalize_plan_edit" <<< "${c}" || true)"
    if [[ -z "${fn}" ]] || ! grep -qE 'regions[[:space:]]*:=[[:space:]]*if[[:space:]]+ctx\.has_mask[[:space:]]*&&[[:space:]]*!input\.has_sel_editor_ops' <<< "${fn}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S5: normalize_plan_edit regions stripping missing && !input.has_sel_editor_ops" >&2
        failed=1
    fi
    if [[ -z "${fn}" ]] || ! grep -qE 'raw_invert[[:space:]]*:=[[:space:]]*.*ctx\.has_mask[[:space:]]*&&[[:space:]]*!input\.has_sel_editor_ops' <<< "${fn}"; then
        echo "FAIL [l0_ref_flatten_svg_and_sel_ops] S5: normalize_plan_edit invert_mask reset missing && !input.has_sel_editor_ops" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [l0_ref_flatten_svg_and_sel_ops]"
}

check_no_agent_owned_service_tasks() {
    local repo="$1" fails=0
    local agents_f="${repo}/AGENTS.md"
    local review_f="${repo}/.agents/rules/orchestrator-review.md"
    local promote_f="${repo}/scripts/promote_prod.sh"

    if [[ ! -f "${agents_f}" ]] || ! grep -qF 'NO-AGENT-OWNED-SERVICE-TASKS' "${agents_f}"; then
        echo "  [T] AGENTS.md missing NO-AGENT-OWNED-SERVICE-TASKS (Rule 45)" >&2
        fails=$((fails + 1))
    fi
    if [[ ! -f "${review_f}" ]] || ! grep -qF 'NO-AGENT-OWNED-SERVICE-TASKS' "${review_f}"; then
        echo "  [T] .agents/rules/orchestrator-review.md missing NO-AGENT-OWNED-SERVICE-TASKS" >&2
        fails=$((fails + 1))
    fi
    if [[ -f "${promote_f}" ]]; then
        local le_body=""
        le_body="$(awk '
            /^launch_engine[ \t]*\(\)/ { in_fn = 1 }
            in_fn { print; if (/^\}/) { in_fn = 0 } }
        ' "${promote_f}")"
        if ! grep -qF 'setsid nohup' <<< "${le_body}" || ! grep -qF '</dev/null' <<< "${le_body}" || ! grep -qF 'disown' <<< "${le_body}"; then
            echo "  [T] scripts/promote_prod.sh launch_engine() must use setsid nohup, </dev/null, and disown" >&2
            fails=$((fails + 1))
        fi
    fi

    if [[ -d "${repo}/scripts" ]]; then
        local sh_file="" bad_lines=""
        while IFS= read -r sh_file; do
            [[ -n "${sh_file}" ]] || continue
            case "${sh_file}" in
                "${repo}/scripts/gates/"*|"${repo}/scripts/check_"*) continue ;;
            esac
            bad_lines="$(awk -v rel="${sh_file#"${repo}/"}" '
                {
                    raw = $0
                    sub(/\r$/, "", raw)
                    trimmed = raw
                    sub(/^[ \t]+/, "", trimmed)
                    if (trimmed == "" || trimmed ~ /^#/) next
                    if (trimmed !~ /(bin\/engine-synthesis|weight-keeper)([^A-Za-z0-9_.-]|$)/) next
                    # Skip non-launch references (assignments, case patterns, help heredocs, text/file ops, make targets)
                    if (trimmed ~ /^--[a-z0-9-]+([ \t]|$)/) next
                    if (trimmed ~ /^["\047*].*\)[ \t]*(:[ \t]*;;|;;)/) next
                    if (trimmed ~ /^(local[ \t]+|export[ \t]+|[A-Z_][A-Z0-9_]*=|echo[ \t]+|printf[ \t]+|cat[ \t]+|grep[ \t]+|awk[ \t]+|sed[ \t]+|sha256sum[ \t]+|cp[ \t]+|mv[ \t]+|chmod[ \t]+|find[ \t]+|test[ \t]+|\[|rm[ \t]+|pgrep[ \t]+|ps[ \t]+|objdump[ \t]+|readlink[ \t]+|make[ \t]+|assert_|usage|(-h\|)?--help([ \t\)]|$))/) next
                    if (trimmed ~ /^[a-z_][a-z0-9_]*="\$\((sha256sum|md5sum|objdump|readlink|basename|dirname|stat|file|ls)[ \t]+/) next
                    if (trimmed ~ /-[a-zA-Z]*[ \t]+.*(engine-synthesis|weight-keeper)\.(log|pid|sock|tmp)/) next
                    if (trimmed ~ /(engine-synthesis|weight-keeper)\.(log|pid|sock|tmp)/ && trimmed !~ /\/bin\/engine-synthesis/) next
                    if (trimmed ~ /"(engine-synthesis|weight-keeper)"/ && trimmed ~ /==|!=/) next
                    # Require full session detachment on any direct launcher line
                    has_setsid = (trimmed ~ /(^|[ \t;|&])setsid([ \t]+|$)/)
                    has_nohup = (trimmed ~ /(^|[ \t;|&])nohup([ \t]+|$)/)
                    has_stdin_null = (trimmed ~ /<\/dev\/null/)
                    has_bg = (trimmed ~ /&[ \t]*$/)
                    if (!(has_setsid && has_nohup && has_stdin_null && has_bg)) {
                        printf "  [T] non-detached service launch in %s:%d: %s\n", rel, FNR, trimmed
                    }
                }
            ' "${sh_file}")"
            if [[ -n "${bad_lines}" ]]; then
                printf '%s\n' "${bad_lines}" >&2
                fails=$((fails + 1))
            fi
        done < <(find "${repo}/scripts" -type f -name '*.sh' | sort)
    fi

    if [[ "${fails}" -gt 0 ]]; then
        echo "FAIL [no_agent_owned_service_tasks]: ${fails} violation(s)" >&2
        return 1
    fi
    echo "PASS [no_agent_owned_service_tasks]"
}

# Gate U: verify_target_and_no_remote_deploy_in_repo
check_verify_target_and_no_remote_deploy_in_repo() {
    local repo="$1" fails=0
    local agents_f="${repo}/AGENTS.md"
    local review_f="${repo}/.agents/rules/orchestrator-review.md"

    if [[ ! -f "${agents_f}" ]] || ! grep -qF 'VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK' "${agents_f}"; then
        echo "  [U] AGENTS.md missing VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK (Rule 46)" >&2
        fails=$((fails + 1))
    fi
    if [[ ! -f "${review_f}" ]] || ! grep -qF 'VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK' "${review_f}"; then
        echo "  [U] .agents/rules/orchestrator-review.md missing VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK" >&2
        fails=$((fails + 1))
    fi

    if [[ -d "${repo}/scripts" ]]; then
        local sh_file="" code=""
        while IFS= read -r sh_file; do
            [[ -n "${sh_file}" ]] || continue
            case "${sh_file}" in
                "${repo}/scripts/gates/"*|"${repo}/scripts/check_"*) continue ;;
            esac
            code="$(awk '{ sub(/\r$/, ""); if ($0 ~ /^[ \t]*#/) next; print }' "${sh_file}")"
            if grep -qE '(^|[^A-Za-z0-9_])(ssh|scp|rsync)([^A-Za-z0-9_]|$)' <<< "${code}" \
                && grep -qE 'systemctl[[:space:]]+(restart|stop)([^A-Za-z0-9_]|$)' <<< "${code}"; then
                echo "  [U] committed remote deploy script forbidden in ${sh_file#"${repo}/"}" >&2
                fails=$((fails + 1))
            fi
        done < <(find "${repo}/scripts" -type f -name '*.sh' | sort)
    fi

    if [[ "${fails}" -gt 0 ]]; then
        echo "FAIL [verify_target_and_no_remote_deploy_in_repo]: ${fails} violation(s)" >&2
        return 1
    fi
    echo "PASS [verify_target_and_no_remote_deploy_in_repo]"
}

# Gate V: agent_surface_dom_and_wire_contract
check_agent_surface_dom_and_wire_contract() {
    local r="$1" failed=0
    local agents_f="${r}/AGENTS.md"
    local review_f="${r}/.agents/rules/orchestrator-review.md"
    local js_f="${r}/web/admin.js"
    local html_f="${r}/web/admin.html"
    local sess_f="${r}/src/server/image_agent_session.v"

    if [[ ! -f "${agents_f}" ]] || ! grep -qF 'NEW-SURFACE-CONTRACT-AND-STRESS-TEST' "${agents_f}"; then
        echo "  [V] AGENTS.md missing NEW-SURFACE-CONTRACT-AND-STRESS-TEST (Rule 47)" >&2
        failed=1
    fi
    if [[ ! -f "${review_f}" ]] || ! grep -qF 'NEW-SURFACE-CONTRACT-AND-STRESS-TEST' "${review_f}"; then
        echo "  [V] .agents/rules/orchestrator-review.md missing NEW-SURFACE-CONTRACT-AND-STRESS-TEST" >&2
        failed=1
    fi

    if [[ ! -f "${js_f}" ]] || [[ ! -f "${html_f}" ]]; then
        echo "  [V] missing web/admin.js or web/admin.html" >&2
        failed=1
    else
        local jc="" hc="" fn="" dom_ids="" id=""
        jc="$(strip_c_comments "${js_f}")"
        hc="$(strip_html_comments "${html_f}")"
        fn="$(extract_fn_body "imgStudioAgentHandleUiAction" <<< "${jc}" || true)"
        if [[ -z "${fn}" ]]; then
            echo "  [V] web/admin.js missing function imgStudioAgentHandleUiAction" >&2
            failed=1
        else
            dom_ids="$(grep -oE "(getElementById|setVal|clickBtn)\([[:space:]]*['\"][A-Za-z0-9_-]+['\"]" <<< "${fn}" \
                | sed -E "s/.*['\"]([A-Za-z0-9_-]+)['\"]$/\1/" | sort -u || true)"
            if [[ -z "${dom_ids}" ]]; then
                echo "  [V] imgStudioAgentHandleUiAction yielded zero DOM IDs to check" >&2
                failed=1
            else
                while IFS= read -r id; do
                    [[ -n "${id}" ]] || continue
                    if ! grep -qF "id=\"${id}\"" <<< "${hc}"; then
                        echo "  [V] imgStudioAgentHandleUiAction references missing DOM id=\"${id}\" in web/admin.html" >&2
                        failed=1
                    fi
                done <<< "${dom_ids}"
            fi
        fi
    fi

    if [[ ! -f "${sess_f}" ]]; then
        echo "  [V] missing src/server/image_agent_session.v" >&2
        failed=1
    else
        local sc="" sse_lines="" commit_fn=""
        sc="$(strip_c_comments "${sess_f}")"
        sse_lines="$(grep -F "write_agent_sse_event(" <<< "${sc}" | grep -F "'staged_layer'" || true)"
        if [[ -z "${sse_lines}" ]] || ! grep -qF '"kind":' <<< "${sse_lines}"; then
            echo "  [V] image_agent_session.v staged_layer SSE event missing \"kind\":" >&2
            failed=1
        fi
        commit_fn="$(extract_fn_body "handle_image_agent_commit" <<< "${sc}" || true)"
        if [[ -z "${commit_fn}" ]] || ! grep -F 'image_json_resp(.ok' <<< "${commit_fn}" | grep -qF '"kind":'; then
            echo "  [V] image_agent_session.v handle_image_agent_commit ok response missing \"kind\":" >&2
            failed=1
        fi
    fi

    if [[ "${failed}" -gt 0 ]]; then
        echo "FAIL [agent_surface_dom_and_wire_contract]: ${failed} violation(s)" >&2
        return 1
    fi
    echo "PASS [agent_surface_dom_and_wire_contract]"
}

# Gate W: exl3_dequant_cache_vram_guard
check_exl3_dequant_cache_vram_guard() {
    local r="$1" failed=0
    local exl3_f="${r}/src/diffusion/exl3_linear.v"
    local runner_f="${r}/src/diffusion/gpu_runner.v"
    if [[ ! -f "${exl3_f}" ]] || [[ ! -f "${runner_f}" ]]; then
        echo "FAIL [exl3_dequant_cache_vram_guard] missing ${exl3_f} or ${runner_f}" >&2
        return 1
    fi
    local ec="" rc="" min_free_val="" max_bytes_val="" can_fit_fn="" cache_fn=""
    ec="$(strip_c_comments "${exl3_f}")"
    min_free_val="$(awk '
        function parse_expr(s,    n, parts, i, prod, tok) {
            gsub(/[[:space:]_]/, "", s)
            if (s == "") return -1
            n = split(s, parts, /\*/)
            prod = 1
            for (i = 1; i <= n; i++) {
                tok = parts[i]
                sub(/^u64\(/, "", tok)
                sub(/\)$/, "", tok)
                if (tok !~ /^[0-9]+$/) return -1
                prod = prod * (tok + 0)
            }
            return prod
        }
        /^[ \t]*(pub[ \t]+)?const[ \t]+exl3_dequant_cache_min_free_vram_bytes[ \t]*=/ {
            rhs = $0
            sub(/^[^=]*=/, "", rhs)
            printf "%.0f\n", parse_expr(rhs)
            found = 1
            exit 0
        }
        END { if (!found) print "-1" }
    ' <<< "${ec}")"
    if [[ -z "${min_free_val}" || "${min_free_val}" -lt 8589934592 ]]; then
        echo "  [W] exl3_linear.v exl3_dequant_cache_min_free_vram_bytes must be >= 8589934592 (8 GiB), got ${min_free_val:-missing}" >&2
        failed=1
    fi
    max_bytes_val="$(awk '
        function parse_expr(s,    n, parts, i, prod, tok) {
            gsub(/[[:space:]_]/, "", s)
            if (s == "") return -1
            n = split(s, parts, /\*/)
            prod = 1
            for (i = 1; i <= n; i++) {
                tok = parts[i]
                sub(/^u64\(/, "", tok)
                sub(/\)$/, "", tok)
                if (tok !~ /^[0-9]+$/) return -1
                prod = prod * (tok + 0)
            }
            return prod
        }
        /^[ \t]*(pub[ \t]+)?const[ \t]+exl3_dequant_cache_max_bytes[ \t]*=/ {
            rhs = $0
            sub(/^[^=]*=/, "", rhs)
            printf "%.0f\n", parse_expr(rhs)
            found = 1
            exit 0
        }
        END { if (!found) print "-1" }
    ' <<< "${ec}")"
    if [[ -z "${max_bytes_val}" || "${max_bytes_val}" -le 0 || "${max_bytes_val}" -gt 4294967296 ]]; then
        echo "  [W] exl3_linear.v exl3_dequant_cache_max_bytes must be in (0, 4294967296] (<= 4 GiB), got ${max_bytes_val:-missing}" >&2
        failed=1
    fi
    can_fit_fn="$(extract_fn_body "exl3_dequant_cache_can_fit" <<< "${ec}" || true)"
    if [[ -z "${can_fit_fn}" ]]; then
        echo "  [W] exl3_linear.v missing fn exl3_dequant_cache_can_fit()" >&2
        failed=1
    else
        grep -qF 'current_cached_bytes' <<< "${can_fit_fn}" && grep -qF 'exl3_dequant_cache_max_bytes' <<< "${can_fit_fn}" \
            || { echo "  [W] exl3_dequant_cache_can_fit must check current_cached_bytes against exl3_dequant_cache_max_bytes" >&2; failed=1; }
        grep -qF 'free_vram_bytes' <<< "${can_fit_fn}" && grep -qF 'exl3_dequant_cache_min_free_vram_bytes' <<< "${can_fit_fn}" \
            || { echo "  [W] exl3_dequant_cache_can_fit must check free_vram_bytes against exl3_dequant_cache_min_free_vram_bytes" >&2; failed=1; }
    fi
    rc="$(strip_c_comments "${runner_f}")"
    cache_fn="$(extract_fn_body "exl3_get_or_cache_had_bf16" <<< "${rc}" || true)"
    if [[ -z "${cache_fn}" ]]; then
        echo "  [W] gpu_runner.v missing fn exl3_get_or_cache_had_bf16()" >&2
        failed=1
    else
        grep -qF 'current_cached_bytes' <<< "${cache_fn}" && grep -qF "'__exl3_had_bf16__:'" <<< "${cache_fn}" \
            || { echo "  [W] gpu_runner.v must accumulate current_cached_bytes for '__exl3_had_bf16__:'" >&2; failed=1; }
        grep -qF 'exl3_dequant_cache_can_fit(free_b, current_cached_bytes,' <<< "${cache_fn}" \
            || { echo "  [W] gpu_runner.v must call exl3_dequant_cache_can_fit(free_b, current_cached_bytes," >&2; failed=1; }
    fi
    if [[ "${failed}" -gt 0 ]]; then
        echo "FAIL [exl3_dequant_cache_vram_guard]: ${failed} violation(s)" >&2
        return 1
    fi
    echo "PASS [exl3_dequant_cache_vram_guard]"
}

# Gate X: prod_bug_escape_regressions
check_prod_bug_escape_regressions() {
    local r="$1" failed=0 grc=0 f="" c="" fn=""
    local js="$1/web/admin.js" ew="$1/src/diffusion/engine_wiring.v"
    local sess="$1/src/server/image_agent_session.v" sp="$1/src/cognition/stream_parser.v"
    for f in "${js}" "${ew}" "${sess}" "${sp}"; do
        [[ -f "${f}" ]] || { echo "FAIL [prod_bug_escape_regressions] missing ${f}" >&2; return 1; }
    done
    # X1: web/admin.js must not hardcode a non-zero max_turns/maxTurns cap
    c="$(strip_c_comments "${js}")"
    if grep -qE '(max_turns|maxTurns)[[:space:]]*:[[:space:]]*[1-9]' <<< "${c}"; then
        echo "  [X1] web/admin.js contains hardcoded non-zero max_turns/maxTurns cap" >&2; failed=1
    else
        grc=$?; [[ "${grc}" -eq 1 ]] || { echo "  [X1] grep error (rc=${grc})" >&2; failed=1; }
    fi
    # X2: engine_wiring.v free_active_gpu_runtimes must call detach_runtime_stream before .free()
    c="$(strip_c_comments "${ew}")"
    if fn="$(extract_fn_body "free_active_gpu_runtimes" <<< "${c}")"; then
        if ! awk '
            {
                if ($0 ~ /detach_runtime_stream\(/ && $0 ~ /active_qwen_rt/) det_q = 1
                if ($0 ~ /detach_runtime_stream\(/ && $0 ~ /active_multi_rt/) det_m = 1
                if ($0 ~ /active_qwen_rt\.free\(\)/) { fq++; if (!det_q) bad = 1 }
                if ($0 ~ /active_multi_rt\.free\(\)/) { fm++; if (!det_m) bad = 1 }
            }
            END { exit (bad || (fq + fm == 0)) }
        ' <<< "${fn}"; then
            echo "  [X2] free_active_gpu_runtimes calls active_{qwen,multi}_rt.free() without detach_runtime_stream(" >&2; failed=1
        fi
    else
        echo "  [X2] engine_wiring.v missing fn free_active_gpu_runtimes" >&2; failed=1
    fi
    # X3: image_agent_session.v record_agent_mutating_call_fingerprint must be guarded by if exec_out.ok
    c="$(strip_c_comments "${sess}")"
    if ! awk '
        {
            line = $0; sub(/^[ \t]+/, "", line)
            if (line == "") next
            if (line ~ /record_agent_mutating_call_fingerprint\(/) {
                n++
                if (prev !~ /if[ \t]+exec_out\.ok[ \t]*\{/ && line !~ /if[ \t]+exec_out\.ok[ \t]*\{/) bad = 1
            }
            prev = line
        }
        END { exit (bad || n == 0) }
    ' <<< "${c}"; then
        echo "  [X3] image_agent_session.v record_agent_mutating_call_fingerprint not guarded by if exec_out.ok" >&2; failed=1
    fi
    # X4: image_agent_session.v build_agent_upstream_request_json_ex must preserve reasoning_content
    if fn="$(extract_fn_body "build_agent_upstream_request_json_ex" <<< "${c}")"; then
        if ! grep -qF '"reasoning_content"' <<< "${fn}"; then
            grc=$?; [[ "${grc}" -eq 1 ]] && echo "  [X4] build_agent_upstream_request_json_ex missing reasoning_content" >&2 || echo "  [X4] grep error (rc=${grc})" >&2
            failed=1
        fi
    else
        echo "  [X4] image_agent_session.v missing fn build_agent_upstream_request_json_ex" >&2; failed=1
    fi
    # X5: src/server/image_agent_*.v must not contain unrequested diffusion budget symbols
    local found_agent=0
    for f in "${r}"/src/server/image_agent_*.v; do
        [[ -f "${f}" ]] || continue
        found_agent=1
        c="$(strip_c_comments "${f}")"
        if grep -qE 'diffusion_budget_exhausted|image_agent_max_diffusion_calls' <<< "${c}"; then
            echo "  [X5] $(basename "${f}") contains forbidden diffusion budget symbol" >&2; failed=1
        else
            grc=$?; [[ "${grc}" -eq 1 ]] || { echo "  [X5] grep error (rc=${grc}) in $(basename "${f}")" >&2; failed=1; }
        fi
    done
    [[ "${found_agent}" -eq 1 ]] || { echo "  [X5] no src/server/image_agent_*.v files found" >&2; failed=1; }
    # X6: stream_parser.v drain_mistral_v15_tool raw [TOOL_CALLS] emit must be in else of p.stream_tool_deltas && was_started
    c="$(strip_c_comments "${sp}")"
    if fn="$(extract_fn_body "drain_mistral_v15_tool" <<< "${c}")"; then
        if ! awk '
            {
                if ($0 ~ /if[ \t]+p\.stream_tool_deltas[ \t]*&&[ \t]*was_started[ \t]*\{/) {
                    if_depth = d + 1; in_guard = 1
                }
                if (in_guard && d == if_depth && $0 ~ /\}[ \t]*else[ \t]*\{/) {
                    in_else = 1; else_depth = d
                }
                if (index($0, "'\''[TOOL_CALLS]'\'' + name + '\''[ARGS]'\'' + raw_args") > 0) {
                    n++; if (!in_else) bad = 1
                }
                tmp = $0; open_c = gsub(/\{/, "{", tmp); close_c = gsub(/\}/, "}", tmp)
                d += open_c - close_c
                if (in_else && d < else_depth) { in_else = 0; in_guard = 0 }
                else if (in_guard && !in_else && d < if_depth) { in_guard = 0 }
            }
            END { exit (bad || n == 0) }
        ' <<< "${fn}"; then
            echo "  [X6] drain_mistral_v15_tool emits raw [TOOL_CALLS]+raw_args without else paired to p.stream_tool_deltas && was_started" >&2; failed=1
        fi
    else
        echo "  [X6] stream_parser.v missing fn drain_mistral_v15_tool" >&2; failed=1
    fi
    if [[ "${failed}" -gt 0 ]]; then
        echo "FAIL [prod_bug_escape_regressions]: ${failed} violation(s)" >&2; return 1
    fi
    echo "PASS [prod_bug_escape_regressions]"
}

run_all() {
    local repo="$1" rc=0
    [[ -d "${repo}" ]] || { echo "FATAL: repo not found: ${repo}" >&2; return 2; }
    check_stride64_upsample_align "${repo}" || rc=1
    check_ui_hydration_clear_mask_and_svg_sanitizer "${repo}" || rc=1
    check_sd15_clip_skip_openpose_seg_and_ref_helpers "${repo}" || rc=1
    check_truncated_json_repair_and_compact_retry "${repo}" || rc=1
    check_full_coverage_and_cross_surface_wire_gate "${repo}" || rc=1
    check_no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring "${repo}" || rc=1
    check_vlm_editor_ops_schema_and_admin_nocache "${repo}" || rc=1
    check_l0_ref_flatten_svg_and_sel_ops "${repo}" || rc=1
    check_no_agent_owned_service_tasks "${repo}" || rc=1
    check_verify_target_and_no_remote_deploy_in_repo "${repo}" || rc=1
    check_agent_surface_dom_and_wire_contract "${repo}" || rc=1
    check_exl3_dequant_cache_vram_guard "${repo}" || rc=1
    check_prod_bug_escape_regressions "${repo}" || rc=1
    return "${rc}"
}

write_clean_ext_fixture() {
    local d="$1"
    mkdir -p "${d}/src/server" "${d}/src/diffusion" "${d}/src/cognition" "${d}/web"
    cat > "${d}/src/server/image_api_ext.v" <<'EOF'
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
    cat > "${d}/src/server/image_catalog_snapshot.v" <<'EOF'
fn catalog_lookup_model_arch(model_name string) string { return model_name }
EOF
    cat > "${d}/src/diffusion/preproc_neural.v" <<'EOF'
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
    cat > "${d}/src/diffusion/engine_wiring.v" <<'EOF'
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
    cat > "${d}/src/diffusion/engine_assets.v" <<'EOF'
pub fn arch_pixel_stride() int { return 64 }
pub fn snap_dim_to_stride(d int) int { return d }
pub fn resolve_edit_target_dims_for_arch() {}
EOF
    printf 'fn edit() { resolve_edit_plan_and_dims() }\n' > "${d}/src/diffusion/engine.v"
    printf 'pub fn maybe_crop_upsample_bf16_gpu() {}\n' > "${d}/src/diffusion/unet_upsample_align.v"
    printf 'fn f() { maybe_crop_upsample_bf16_gpu() }\n' > "${d}/src/diffusion/gpu_unet_fast.v"
    printf 'fn f() { maybe_crop_upsample_bf16_gpu() }\n' > "${d}/src/diffusion/gpu_unet_sd.v"
    printf 'fn f() { maybe_crop_upsample_f32_cpu() }\n' > "${d}/src/diffusion/unet_sd.v"
    cat > "${d}/web/admin.html" <<'EOF'
<button id="img_ai_edit_clear_btn"></button>
<button id="img_ai_edit_restore_orig_btn"></button>
<div id="img_layer_modal"></div>
<div id="img_ref_preview_modal"></div>
<div id="img_agent_chat_log"></div>
<input id="img_width" type="number" />
<button id="img_scan_to_art_btn"></button>
EOF
    cat > "${d}/web/admin.js" <<'EOF'
async function reqJson(path, method, body, signal) {
	return reqRaw(path, method, body, signal);
}
const s = (isSd15 || isSdxl) ? 64 : 16;
const IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS = [
	'<script', '<foreignobject', '<animate', '<set', '<image', '&#', 'data:', '<?', 'javascript:', 'http://'
];
async function imgStudioLoadCatalogs() {
	const x = active_model;
	const y = m.loaded;
	return [x, y];
}
async function imgStudioClearAiEdits() { const mask = null; return ['aiGenerated', 'auto_planned', mask]; }
function imgStudioDrawRefMaskOverlay() {}
function imgStudioAutoCutoutBgCanvas() {}
function imgStudioSanitizeSvg(raw) { return raw.includes('url('); }
const pollImgProgress = async () => {
	if (imgProgressInFlight) return;
	imgProgressInFlight = true;
	imgProgressInFlight = false;
};
const intBtn = document.getElementById('img_interrupt_btn');
if (intBtn) {
	intBtn.addEventListener('click', () => { imgStudioAbortActiveOps(); });
}
const adj = op.adjust;
const opts = { invert: false };
const tx = sh.x1;
p.mask_b64 = '';
function imgStudioFindLayerById(idOrShort) {
	const resLow = String(idOrShort || '').toLowerCase();
	if (resLow === 'l0' || resLow === 'base' || resLow === 'original' || resLow === 'layer_base') return null;
	return null;
}
async function imgStudioExecuteEditorOps(ops) {
	const op = ops[0];
	if (!op.layer && op.target)
		op.layer = op.target;
	if (Array.isArray(op.points))
		op.points = imgStudioFlattenPoints(op.points);
}
async function imgStudioComposeReferenceCanvas(rawRef) {
	const refLow = String(rawRef || '').toLowerCase();
	const isBaseAlias = refLow === 'original' || refLow === 'base' || refLow === 'l0' || refLow === 'layer_base';
	if (isBaseAlias) return;
	if (/^l\d+$/.test(refLow)) return;
}
function imgStudioAgentHandleUiAction(ev) {
	const logEl = document.getElementById('img_agent_chat_log');
	setVal('img_width', ev.width, false);
	clickBtn('img_scan_to_art_btn');
	return logEl;
}
const agentDefaults = { max_turns: 0, maxTurns: 0 };
EOF
    cat > "${d}/src/server/image_prompt_assist_layers.v" <<'EOF'
fn svg_has_external_url(s string) bool { return s.contains('url(') }
fn sanitize_prompt_assist_svg(raw string) !string {
	forbidden := ['<script', '<foreignobject', '<animate', '<set', '<image', '&#', 'data:', '<?', 'javascript:', 'http://']
	_ = forbidden
	_ = svg_has_external_url(raw)
	return raw
}
fn repair_truncated_llm_json_object(raw string) !string { return raw }
EOF
    cat > "${d}/src/server/image_prompt_assist.v" <<'EOF'
fn handle() {
	strict_retry := 'Return minified single-line JSON only'
	_ = strict_retry
	_ = repair_truncated_llm_json_object('')
}
EOF
    cat > "${d}/src/server/image_prompt_assist_plan.v" <<'EOF'
fn prompt_assist_edit_rules() string { return 'Respond with minified single-line JSON. Required minimal schema: {"editor_ops":[],"skip_diffusion":false}.' }
fn normalize_plan_edit(r PromptAssistRegion) bool {
	mut regions := if ctx.has_mask && !input.has_sel_editor_ops { [] } else { input.regions }
	raw_invert := if edit_mode != 'inpaint' || (ctx.has_mask && !input.has_sel_editor_ops) { false } else { true }
	_ = regions
	_ = raw_invert
	return r.x1 <= 0.01 && r.y1 <= 0.01 && r.x2 >= 0.99 && r.y2 >= 0.99
}
EOF
    cat > "${d}/src/server/image_prompt_assist_ops.v" <<'EOF'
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
    cat > "${d}/src/server/router_dispatch.v" <<'EOF'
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
    mkdir -p "${d}/.agents/rules"
    printf -- '- NO-AGENT-OWNED-SERVICE-TASKS\n- VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK\n- NEW-SURFACE-CONTRACT-AND-STRESS-TEST\n' > "${d}/.agents/rules/orchestrator-review.md"
    cat > "${d}/src/server/image_agent_session.v" <<'EOF'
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
    cat > "${d}/src/cognition/stream_parser.v" <<'EOF'
fn (mut p StreamParser) drain_mistral_v15_tool(is_eof bool, mut out []StreamDelta) bool {
	if p.stream_tool_deltas && was_started {
		p.tool_call_index++
	} else {
		out << StreamDelta{
			content: '[TOOL_CALLS]' + name + '[ARGS]' + raw_args
		}
	}
	return false
}
EOF
    mkdir -p "${d}/scripts"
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
    "src/server/image_prompt_assist_layers_test.v"
    "src/server/image_prompt_assist_compose_test.v"
    "src/server/image_prompt_assist_test.v"
    "src/server/image_prompt_assist_wire_contract_test.v"
    "src/server/image_edit_smart_test.v"
    "src/server/image_routes_test.v"
    "src/diffusion/preproc_openpose_seg_test.v"
    "src/diffusion/unet_upsample_align_test.v"
    "src/diffusion/engine_assets_test.v"
)
EOF
    local t=""
    for t in \
        src/server/image_prompt_assist_layers_test.v \
        src/server/image_prompt_assist_compose_test.v \
        src/server/image_prompt_assist_test.v \
        src/server/image_prompt_assist_wire_contract_test.v \
        src/server/image_edit_smart_test.v \
        src/server/image_routes_test.v \
        src/diffusion/preproc_openpose_seg_test.v \
        src/diffusion/unet_upsample_align_test.v \
        src/diffusion/engine_assets_test.v; do
        printf 'fn test_ok() { assert true }\n' > "${d}/${t}"
    done
    printf 'fn f() { use_penult := rt.arch == .sdxl || rt.arch == .sd35; if rt.cancel_check() { return } }\n' > "${d}/src/diffusion/gpu_pipeline_multi.v"
    printf 'fn f() { use_penult := rt.arch == .sdxl || rt.arch == .sd35 }\n' > "${d}/src/diffusion/gpu_pipeline_multi_ext.v"
    printf 'if capture_layer && !use_penultimate {\n\t_ = diff_layernorm_bf16()\n}\n' > "${d}/src/diffusion/gpu_te_clip_t5.v"
    printf 'fused := [up[3], up[2], up[1], up[0]]\n' > "${d}/src/diffusion/preproc_openpose_seg.v"
    printf "pub fn (e &DiffusionEngine) ready_neural_preprocessors() []string { return ['openpose', 'seg'] }\n" > "${d}/src/diffusion/preproc_runtime.v"
    cat > "${d}/src/diffusion/gpu_pipeline_ref_images.v" <<'EOF'
pub fn blend_reference_latents_f32() {}
fn decode_resize_ref_rgb() {}
fn validate_reference_images_b64() {}
EOF
    awk 'BEGIN { for (i = 0; i < 1005; i++) print "// helper line " i }' > "${d}/src/diffusion/gpu_pipeline_multi_helpers.v"
    cat > "${d}/src/diffusion/exl3_linear.v" <<'EOF'
const exl3_dequant_cache_min_free_vram_bytes = u64(8) * 1024 * 1024 * 1024
const exl3_dequant_cache_max_bytes = u64(4) * 1024 * 1024 * 1024
fn exl3_dequant_cache_can_fit(free_vram_bytes u64, current_cached_bytes u64, k_dim int, n_dim int) bool {
	if current_cached_bytes > exl3_dequant_cache_max_bytes {
		return false
	}
	return free_vram_bytes >= exl3_dequant_cache_min_free_vram_bytes
}
EOF
    cat > "${d}/src/diffusion/gpu_runner.v" <<'EOF'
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
}

assert_ext_sabotage_fails() {
    local label="$1" dir="$2" token="$3" out="" rc=0
    set +e
    out="$(bash "${BASH_SOURCE[0]}" --repo "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]] || ! grep -qF "${token}" <<< "${out}"; then
        echo "SELF-TEST FAIL: ${label} did not fail ${token} (rc=${rc})" >&2
        echo "${out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [${label}]: triggered RED"
}

run_self_test() {
    local bt="" sb="${BASH_SOURCE[0]}" out=""
    bt="$(mktemp -d "${TMPDIR:-/tmp}/escape_rca_ext_st.XXXXXX")"
    EXT_TMP_DIRS+=("${bt}")
    write_clean_ext_fixture "${bt}/pos"
    out="$(bash "${sb}" --repo "${bt}/pos" 2>&1)" || { echo "SELF-TEST FAIL: pos failed: ${out}" >&2; return 1; }
    echo "SELF-TEST PASS [positive-ext]: Gates L, M, N, O, P, Q, R, S, T, U, V, W, X GREEN"

    write_clean_ext_fixture "${bt}/sab_l"
    sed -i 's/stride_px: 64/stride_px: 8/' "${bt}/sab_l/src/server/image_api_ext.v"
    assert_ext_sabotage_fails "sabotage-L-stride8" "${bt}/sab_l" "FAIL [stride64_upsample_align]"

    write_clean_ext_fixture "${bt}/sab_m1"
    sed -i '/img_ai_edit_clear_btn/d' "${bt}/sab_m1/web/admin.html"
    assert_ext_sabotage_fails "sabotage-M1-missing-clear-btn" "${bt}/sab_m1" "FAIL [ui_hydration_clear_mask_and_svg_sanitizer]"

    write_clean_ext_fixture "${bt}/sab_m2"
    sed -i "s/'<script', //" "${bt}/sab_m2/src/server/image_prompt_assist_layers.v"
    assert_ext_sabotage_fails "sabotage-M2-missing-svg-script" "${bt}/sab_m2" "FAIL [ui_hydration_clear_mask_and_svg_sanitizer]"

    write_clean_ext_fixture "${bt}/sab_n"
    sed -i 's/use_penult := rt.arch == .sdxl || rt.arch == .sd35/use_penult := rt.arch == .sdxl || rt.arch == .sd35 || plan.clip_skip >= 2/' "${bt}/sab_n/src/diffusion/gpu_pipeline_multi.v"
    assert_ext_sabotage_fails "sabotage-N-penult-clip-skip" "${bt}/sab_n" "FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers]"

    write_clean_ext_fixture "${bt}/sab_o1"
    sed -i '/fn repair_truncated_llm_json_object(/d' "${bt}/sab_o1/src/server/image_prompt_assist_layers.v"
    assert_ext_sabotage_fails "sabotage-O1-missing-repair" "${bt}/sab_o1" "FAIL [truncated_json_repair_and_compact_retry]"

    write_clean_ext_fixture "${bt}/sab_o2"
    sed -i '/ZERO-SERIAL-ORCHESTRATOR-BLOCKING/d' "${bt}/sab_o2/AGENTS.md"
    assert_ext_sabotage_fails "sabotage-O2-missing-rule40" "${bt}/sab_o2" "FAIL [truncated_json_repair_and_compact_retry]"

    write_clean_ext_fixture "${bt}/sab_p1"
    sed -i '/image_prompt_assist_layers_test\.v/d' "${bt}/sab_p1/scripts/fast_verify.sh"
    assert_ext_sabotage_fails "sabotage-P1-missing-fast-verify-test" "${bt}/sab_p1" "FAIL [full_coverage_and_cross_surface_wire_gate]"

    write_clean_ext_fixture "${bt}/sab_p2"
    sed -i '/FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED/d' "${bt}/sab_p2/AGENTS.md"
    assert_ext_sabotage_fails "sabotage-P2-missing-rule41" "${bt}/sab_p2" "FAIL [full_coverage_and_cross_surface_wire_gate]"

    write_clean_ext_fixture "${bt}/sab_q1"
    sed -i 's/\$if cuda ?/\$if false ?/' "${bt}/sab_q1/src/diffusion/preproc_neural.v"
    assert_ext_sabotage_fails "sabotage-Q1-cpu-only-preproc-neural" "${bt}/sab_q1" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    write_clean_ext_fixture "${bt}/sab_q1b"
    sed -i 's/pn_linear_rows() {/pn_linear_rows() {\n\treturn\n}\nfn pn_linear_unused() {/' "${bt}/sab_q1b/src/diffusion/preproc_neural.v"
    assert_ext_sabotage_fails "sabotage-Q1b-cpu-only-linear-rows" "${bt}/sab_q1b" "pn_linear_rows missing"

    write_clean_ext_fixture "${bt}/sab_q2"
    sed -i '/rt\.cancel_check()/d' "${bt}/sab_q2/src/diffusion/gpu_pipeline_multi.v"
    assert_ext_sabotage_fails "sabotage-Q2-missing-cancel-check" "${bt}/sab_q2" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    write_clean_ext_fixture "${bt}/sab_q3"
    sed -i 's/catalog_lookup_model_arch(model_name)/st.mu.@lock()/' "${bt}/sab_q3/src/server/image_api_ext.v"
    assert_ext_sabotage_fails "sabotage-Q3-catalog-locks-mu" "${bt}/sab_q3" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    write_clean_ext_fixture "${bt}/sab_q4"
    sed -i 's/imgStudioAbortActiveOps()/noop()/' "${bt}/sab_q4/web/admin.js"
    assert_ext_sabotage_fails "sabotage-Q4-missing-ui-abort" "${bt}/sab_q4" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    write_clean_ext_fixture "${bt}/sab_q5"
    sed -i 's/if (imgProgressInFlight) return;//' "${bt}/sab_q5/web/admin.js"
    assert_ext_sabotage_fails "sabotage-Q5-missing-poll-reentrancy-guard" "${bt}/sab_q5" "FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]"

    write_clean_ext_fixture "${bt}/sab_r1"
    sed -i 's/"editor_ops":\[\],//' "${bt}/sab_r1/src/server/image_prompt_assist_plan.v"
    assert_ext_sabotage_fails "sabotage-R1-missing-schema-editor-ops" "${bt}/sab_r1" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    write_clean_ext_fixture "${bt}/sab_r2"
    sed -i 's/{"op":"//' "${bt}/sab_r2/src/server/image_prompt_assist_ops.v"
    assert_ext_sabotage_fails "sabotage-R2-missing-ops-example" "${bt}/sab_r2" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    write_clean_ext_fixture "${bt}/sab_r3"
    sed -i 's/LIVE LAYER STACK://' "${bt}/sab_r3/src/server/image_prompt_assist_ops.v"
    assert_ext_sabotage_fails "sabotage-R3-missing-live-layer-stack-rule" "${bt}/sab_r3" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    write_clean_ext_fixture "${bt}/sab_r4"
    sed -i "/\/admin\/app\.js/{n;s/no-cache/public, max-age=3600/;}" "${bt}/sab_r4/src/server/router_dispatch.v"
    assert_ext_sabotage_fails "sabotage-R4-missing-admin-nocache" "${bt}/sab_r4" "FAIL [vlm_editor_ops_schema_and_admin_nocache]"

    write_clean_ext_fixture "${bt}/sab_s1"
    sed -i "s/ || refLow === 'l0' || refLow === 'layer_base'//" "${bt}/sab_s1/web/admin.js"
    assert_ext_sabotage_fails "sabotage-S1-missing-l0-base-alias" "${bt}/sab_s1" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    write_clean_ext_fixture "${bt}/sab_s2"
    sed -i "s/String(idOrShort || '').toLowerCase()/String(idOrShort || '')/" "${bt}/sab_s2/web/admin.js"
    assert_ext_sabotage_fails "sabotage-S2-case-sensitive-find-layer" "${bt}/sab_s2" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    write_clean_ext_fixture "${bt}/sab_s3"
    sed -i "s/imgStudioFlattenPoints(op.points)/op.points/" "${bt}/sab_s3/web/admin.js"
    assert_ext_sabotage_fails "sabotage-S3-missing-flatten-points" "${bt}/sab_s3" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    write_clean_ext_fixture "${bt}/sab_s4"
    sed -i "/'svg',/d" "${bt}/sab_s4/src/server/image_prompt_assist_ops.v"
    assert_ext_sabotage_fails "sabotage-S4-missing-svg-allowlist" "${bt}/sab_s4" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    write_clean_ext_fixture "${bt}/sab_s5"
    sed -i "s/ && !input.has_sel_editor_ops//" "${bt}/sab_s5/src/server/image_prompt_assist_plan.v"
    assert_ext_sabotage_fails "sabotage-S5-missing-has-sel-editor-ops-guard" "${bt}/sab_s5" "FAIL [l0_ref_flatten_svg_and_sel_ops]"

    write_clean_ext_fixture "${bt}/sab_t1"
    sed -i '/NO-AGENT-OWNED-SERVICE-TASKS/d' "${bt}/sab_t1/AGENTS.md"
    assert_ext_sabotage_fails "sabotage-T1-missing-rule45" "${bt}/sab_t1" "FAIL [no_agent_owned_service_tasks]"

    write_clean_ext_fixture "${bt}/sab_t2"
    printf '#!/usr/bin/env bash\n./bin/engine-synthesis --serve\n' > "${bt}/sab_t2/scripts/start_bad.sh"
    assert_ext_sabotage_fails "sabotage-T2-foreground-service-launch" "${bt}/sab_t2" "FAIL [no_agent_owned_service_tasks]"

    write_clean_ext_fixture "${bt}/sab_t3"
    printf '#!/usr/bin/env bash\nnohup ./bin/engine-synthesis --serve &\n' > "${bt}/sab_t3/scripts/start_bad.sh"
    assert_ext_sabotage_fails "sabotage-T3-nohup-without-setsid" "${bt}/sab_t3" "FAIL [no_agent_owned_service_tasks]"

    write_clean_ext_fixture "${bt}/sab_t4"
    printf '#!/usr/bin/env bash\nsetsid nohup ./bin/engine-synthesis --serve >>/tmp/es.log 2>&1 &\n' > "${bt}/sab_t4/scripts/start_bad.sh"
    assert_ext_sabotage_fails "sabotage-T4-missing-stdin-devnull" "${bt}/sab_t4" "FAIL [no_agent_owned_service_tasks]"

    write_clean_ext_fixture "${bt}/sab_t5"
    sed -i '/disown/d' "${bt}/sab_t5/scripts/promote_prod.sh"
    assert_ext_sabotage_fails "sabotage-T5-promote-missing-disown" "${bt}/sab_t5" "FAIL [no_agent_owned_service_tasks]"

    write_clean_ext_fixture "${bt}/sab_u1"
    sed -i '/VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK/d' "${bt}/sab_u1/AGENTS.md"
    assert_ext_sabotage_fails "sabotage-U1-missing-rule46" "${bt}/sab_u1" "FAIL [verify_target_and_no_remote_deploy_in_repo]"

    write_clean_ext_fixture "${bt}/sab_u2"
    printf '#!/usr/bin/env bash\nssh target-host "systemctl restart engine-synthesis"\n' > "${bt}/sab_u2/scripts/remote_deploy_bad.sh"
    assert_ext_sabotage_fails "sabotage-U2-remote-deploy-script" "${bt}/sab_u2" "FAIL [verify_target_and_no_remote_deploy_in_repo]"

    write_clean_ext_fixture "${bt}/sab_v1"
    sed -i '/NEW-SURFACE-CONTRACT-AND-STRESS-TEST/d' "${bt}/sab_v1/AGENTS.md"
    assert_ext_sabotage_fails "sabotage-V1-missing-rule47" "${bt}/sab_v1" "FAIL [agent_surface_dom_and_wire_contract]"

    write_clean_ext_fixture "${bt}/sab_v2"
    sed -i '/img_scan_to_art_btn/d' "${bt}/sab_v2/web/admin.html"
    assert_ext_sabotage_fails "sabotage-V2-dead-ui-action-dom-id" "${bt}/sab_v2" "FAIL [agent_surface_dom_and_wire_contract]"

    write_clean_ext_fixture "${bt}/sab_v3"
    sed -i 's/,"kind":"image"//g' "${bt}/sab_v3/src/server/image_agent_session.v"
    assert_ext_sabotage_fails "sabotage-V3-missing-staged-kind" "${bt}/sab_v3" "FAIL [agent_surface_dom_and_wire_contract]"

    write_clean_ext_fixture "${bt}/sab_w1"
    sed -i 's/u64(8)/u64(2)/' "${bt}/sab_w1/src/diffusion/exl3_linear.v"
    assert_ext_sabotage_fails "sabotage-W1-low-vram-floor" "${bt}/sab_w1" "FAIL [exl3_dequant_cache_vram_guard]"

    write_clean_ext_fixture "${bt}/sab_w2"
    sed -i '/exl3_dequant_cache_max_bytes/d' "${bt}/sab_w2/src/diffusion/exl3_linear.v"
    assert_ext_sabotage_fails "sabotage-W2-missing-max-bytes" "${bt}/sab_w2" "FAIL [exl3_dequant_cache_vram_guard]"

    write_clean_ext_fixture "${bt}/sab_w3"
    sed -i 's/u64(4)/u64(8)/' "${bt}/sab_w3/src/diffusion/exl3_linear.v"
    assert_ext_sabotage_fails "sabotage-W3-over-cap" "${bt}/sab_w3" "FAIL [exl3_dequant_cache_vram_guard]"

    write_clean_ext_fixture "${bt}/sab_w4"
    sed -i 's/exl3_dequant_cache_can_fit(free_b, current_cached_bytes,/exl3_dequant_cache_can_fit(free_b, u64(0),/' "${bt}/sab_w4/src/diffusion/gpu_runner.v"
    assert_ext_sabotage_fails "sabotage-W4-runner-missing-cached-arg" "${bt}/sab_w4" "FAIL [exl3_dequant_cache_vram_guard]"

    write_clean_ext_fixture "${bt}/sab_x1"
    sed -i 's/max_turns: 0/max_turns: 8/' "${bt}/sab_x1/web/admin.js"
    assert_ext_sabotage_fails "sabotage-X1-hardcoded-max-turns" "${bt}/sab_x1" "FAIL [prod_bug_escape_regressions]"

    write_clean_ext_fixture "${bt}/sab_x2"
    sed -i '/active_qwen_rt\.stream/d' "${bt}/sab_x2/src/diffusion/engine_wiring.v"
    assert_ext_sabotage_fails "sabotage-X2-free-without-detach" "${bt}/sab_x2" "FAIL [prod_bug_escape_regressions]"

    write_clean_ext_fixture "${bt}/sab_x3"
    sed -i 's/if exec_out.ok {/if true {/' "${bt}/sab_x3/src/server/image_agent_session.v"
    assert_ext_sabotage_fails "sabotage-X3-unguarded-dedup-fingerprint" "${bt}/sab_x3" "FAIL [prod_bug_escape_regressions]"

    write_clean_ext_fixture "${bt}/sab_x4"
    sed -i 's/"reasoning_content"/""/' "${bt}/sab_x4/src/server/image_agent_session.v"
    assert_ext_sabotage_fails "sabotage-X4-missing-reasoning-content" "${bt}/sab_x4" "FAIL [prod_bug_escape_regressions]"

    write_clean_ext_fixture "${bt}/sab_x5"
    printf 'const image_agent_max_diffusion_calls = 4\n' > "${bt}/sab_x5/src/server/image_agent_bad.v"
    assert_ext_sabotage_fails "sabotage-X5-diffusion-budget-reintroduced" "${bt}/sab_x5" "FAIL [prod_bug_escape_regressions]"

    write_clean_ext_fixture "${bt}/sab_x6"
    sed -i 's/if p.stream_tool_deltas && was_started {/if false {/' "${bt}/sab_x6/src/cognition/stream_parser.v"
    assert_ext_sabotage_fails "sabotage-X6-unconditional-tool-calls-leak" "${bt}/sab_x6" "FAIL [prod_bug_escape_regressions]"

    echo "SELF-TEST VERDICT: GREEN (1 positive + 43 sabotage RED proofs passed)"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
run_all "${REPO_ROOT}" || exit $?
