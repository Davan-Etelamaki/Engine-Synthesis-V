#!/usr/bin/env bash
# escape_rca_gates.sh — Regression gates codified from escaped production RCAs:
#   A. arena_bounded_reusable_chunks: GpuArenaBlock reusable chunks + Qwen KV not * cfg.num_layers + tests
#   B. preproc_readiness_contract: server/UI share readiness fields and universal CN exemptions (union/fun/promax)
#   C. cross_surface_enum_parity: prompt-assist plan enums match web/admin.html (no dead/unwired enums)
#   D. local_cuda_test_enforced: fast_verify.sh links local CUDA lib with -d cuda + LD_PRELOAD or fails closed
#   E. sd15_real_head_dim_gpu_parity: SD1.5 real-head-dim GPU test exists and is wired in fast_verify.sh
#   F. inpaint_full_res_target_dims: engine.v edit() resizes init_px to target stage dims before crop_box
#   G. recursive_ai_edit_pass_cap_parity: HTML/JS/server allow >=20 passes, review_edit defaults satisfied=false, no canvas auto-overwrite
#   H. prompt_assist_no_thinking_truncation: reasoning_effort="none", no response_format, fail-closed empty/length/reasoning checks
#   I. ai_edit_chat_and_textarea_contract: multi-row textarea + chat UI/JS/server feedback wiring
#   J. ai_edit_compositional_refs_contract: named refs, save/composite ops, base_image, mask/CN wiring
#   K. prompt_assist_robust_json_extract_and_retry: balanced JSON extract, sanitizer, parse_error, retry on parse failure
#   L. ref_schema_ui_exl3_and_qwen_forwarding: plan/ref schema, UI payload.strength, EXL3 mul24, Qwen ...req.base, mask_feather=0
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
GATE_TMP_DIRS=()

cleanup_exit() {
    local rc=$? d
    for d in "${GATE_TMP_DIRS[@]}"; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
    return "${rc}"
}
trap cleanup_exit EXIT

usage() {
    printf '%s\n' \
        "Usage: escape_rca_gates.sh [--repo <path>] [--self-test]" \
        "  --repo <path>  Repository root to scan (default: parent of scripts/gates/)" \
        "  --self-test    Run 1 clean positive fixture + 4 sabotage RED fixtures" \
        "  -h, --help     Show this help"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            usage
            exit 0 ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

# Strip // and /* */ comments while preserving quoted string literals.
strip_c_comments() {
    awk '
    {
        line = $0
        sub(/\r$/, "", line)
        n = length(line)
        out = ""
        for (i = 1; i <= n; i++) {
            c = substr(line, i, 1)
            nc = (i < n) ? substr(line, i + 1, 1) : ""
            if (in_block) {
                if (c == "*" && nc == "/") {
                    in_block = 0
                    i++
                }
                continue
            }
            if (in_sq) {
                out = out c
                if (c == "\\" && i < n) {
                    i++
                    out = out nc
                } else if (c == "\047") {
                    in_sq = 0
                }
                continue
            }
            if (in_dq) {
                out = out c
                if (c == "\\" && i < n) {
                    i++
                    out = out nc
                } else if (c == "\"") {
                    in_dq = 0
                }
                continue
            }
            if (in_bt) {
                out = out c
                if (c == "\\" && i < n) { i++; out = out nc } else if (c == "`") { in_bt = 0 }
                continue
            }
            if (c == "/" && nc == "/") break
            if (c == "/" && nc == "*") {
                in_block = 1
                i++
                continue
            }
            if (c == "\047") in_sq = 1
            if (c == "\"") in_dq = 1
            if (c == "`") in_bt = 1
            out = out c
        }
        print out
    }
    ' "$1"
}

# Strip HTML <!-- ... --> comments.
strip_html_comments() {
    awk '
    {
        line = $0
        sub(/\r$/, "", line)
        out = ""
        while (length(line) > 0) {
            if (in_cmt) {
                idx = index(line, "-->")
                if (idx == 0) { line = "" } else {
                    line = substr(line, idx + 3)
                    in_cmt = 0
                }
            } else {
                idx = index(line, "<!--")
                if (idx == 0) {
                    out = out line
                    line = ""
                } else {
                    out = out substr(line, 1, idx - 1)
                    line = substr(line, idx + 4)
                    in_cmt = 1
                }
            }
        }
        print out
    }
    ' "$1"
}

# Strip shell # comments (ignoring # inside quotes or words).
strip_sh_comments() {
    awk '
    {
        line = $0
        sub(/\r$/, "", line)
        n = length(line)
        out = ""
        in_sq = 0
        in_dq = 0
        for (i = 1; i <= n; i++) {
            c = substr(line, i, 1)
            prev = (i > 1) ? substr(line, i - 1, 1) : ""
            if (in_sq) {
                out = out c
                if (c == "\047") in_sq = 0
                continue
            }
            if (in_dq) {
                out = out c
                if (c == "\\" && i < n) {
                    i++
                    out = out substr(line, i, 1)
                } else if (c == "\"") {
                    in_dq = 0
                }
                continue
            }
            if (c == "\047") in_sq = 1
            if (c == "\"") in_dq = 1
            if (c == "#" && (i == 1 || prev == " " || prev == "\t" || prev == ";")) break
            out = out c
        }
        print out
    }
    ' "$1"
}

# Extract the brace-delimited body of a named function from comment-stripped source text.
extract_fn_body() {
    awk -v target="$1" '
    {
        if (!started) {
            pat = "(^|[^A-Za-z0-9_])(fn|function)[ \t]+(\\([^)]*\\)[ \t]+)?" target "[ \t]*\\("
            if ($0 !~ pat) next
            started = 1
        }
        n = length($0)
        for (i = 1; i <= n; i++) {
            c = substr($0, i, 1)
            if (in_sq) {
                if (c == "\\" && i < n) { i++; continue }
                if (c == "\047") in_sq = 0
                continue
            }
            if (in_dq) {
                if (c == "\\" && i < n) { i++; continue }
                if (c == "\"") in_dq = 0
                continue
            }
            if (in_bt) {
                if (c == "\\" && i < n) { i++; continue }
                if (c == "`") in_bt = 0
                continue
            }
            if (c == "\047") { in_sq = 1; continue }
            if (c == "\"") { in_dq = 1; continue }
            if (c == "`") { in_bt = 1; continue }
            if (c == "{") { depth++; opened = 1 } else if (c == "}" && opened) { depth-- }
        }
        print $0
        if (opened && depth == 0) { found = 1; exit 0 }
    }
    END { exit !found }
    '
}

# Check A: arena_bounded_reusable_chunks
check_arena_bounded_reusable_chunks() {
    local repo="$1" helper="$1/src/diffusion/gpu_pipeline_multi_helpers.v" qwen="$1/src/diffusion/gpu_qwen_dit.v" failed=0
    local helper_clean="" reset_body="" cap_body="" qwen_clean="" kv_fn="" kv_body=""
    [[ -f "${helper}" ]] || { echo "FAIL [arena_bounded_reusable_chunks] missing ${helper}" >&2; return 1; }
    helper_clean="$(strip_c_comments "${helper}")"
    if ! grep -qE 'struct[[:space:]]+GpuArenaBlock' <<< "${helper_clean}" \
        || ! grep -qE 'blocks[[:space:]]+\[\]GpuArenaBlock' <<< "${helper_clean}"; then
        echo "FAIL [arena_bounded_reusable_chunks] missing struct GpuArenaBlock / blocks []GpuArenaBlock" >&2
        failed=1
    fi
    if ! reset_body="$(extract_fn_body "reset" <<< "${helper_clean}")" || ! grep -qE 'cur_idx[[:space:]]*=[[:space:]]*0' <<< "${reset_body}"; then
        echo "FAIL [arena_bounded_reusable_chunks] reset() must rewind cur_idx = 0" >&2
        failed=1
    fi
    if ! cap_body="$(extract_fn_body "gpu_buf_scope_next_chunk_cap" <<< "${helper_clean}")" \
        || ! grep -qw 'gpu_buf_arena_max_chunk' <<< "${cap_body}"; then
        echo "FAIL [arena_bounded_reusable_chunks] gpu_buf_scope_next_chunk_cap must bound by gpu_buf_arena_max_chunk" >&2
        failed=1
    fi
    if [[ ! -f "${qwen}" ]]; then
        echo "FAIL [arena_bounded_reusable_chunks] missing ${qwen}" >&2
        failed=1
    else
        qwen_clean="$(strip_c_comments "${qwen}")"
        for kv_fn in ensure_kv_all ensure_kv_all_b2; do
            if ! kv_body="$(extract_fn_body "${kv_fn}" <<< "${qwen_clean}")"; then
                echo "FAIL [arena_bounded_reusable_chunks] ${kv_fn} not found in ${qwen}" >&2
                failed=1
            elif grep -qE '(\*|checked_mul_u64\([^)]*,)[[:space:]]*(u64\()?cfg\.num_layers\)|cfg\.num_layers\)?[[:space:]]*\*' <<< "${kv_body}"; then
                echo "FAIL [arena_bounded_reusable_chunks] ${kv_fn} must not multiply slab size by cfg.num_layers" >&2
                failed=1
            fi
        done
    fi
    [[ -d "${repo}/src/diffusion" ]] || { echo "FAIL [arena_bounded_reusable_chunks] missing ${repo}/src/diffusion" >&2; return 1; }
    local test_files=() has_sim20=0 tf="" tf_clean="" gpu_tests=() has_real_cuda_test=0 gt=""
    mapfile -t test_files < <(find "${repo}/src/diffusion" -maxdepth 1 -type f -name '*_test.v' | sort)
    for tf in "${test_files[@]}"; do
        tf_clean="$(strip_c_comments "${tf}")"
        if awk '{
            s = $0
            while (match(s, /gpu_buf_scope_sim_multistep[ \t]*\([ \t]*[0-9]+/)) {
                m = substr(s, RSTART, RLENGTH); sub(/^.*[(][ \t]*/, "", m)
                if ((m + 0) >= 20) { ok = 1; exit 0 }
                s = substr(s, RSTART + RLENGTH)
            }
        } END { exit !ok }' <<< "${tf_clean}"; then
            has_sim20=1
            break
        fi
    done
    [[ "${has_sim20}" -eq 1 ]] || { echo "FAIL [arena_bounded_reusable_chunks] lacks >=20-step gpu_buf_scope_sim_multistep test" >&2; failed=1; }
    mapfile -t gpu_tests < <(find "${repo}/src/diffusion" -maxdepth 1 -type f -name '*_gpu_test.v' | sort)
    for gt in "${gpu_tests[@]}"; do
        tf_clean="$(strip_c_comments "${gt}")"
        if grep -qw 'test_gpu_buf_scope_multistep_real_cuda' <<< "${tf_clean}"; then
            has_real_cuda_test=1
            break
        fi
    done
    [[ "${has_real_cuda_test}" -eq 1 ]] || { echo "FAIL [arena_bounded_reusable_chunks] src/diffusion/*_gpu_test.v lacks test_gpu_buf_scope_multistep_real_cuda" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [arena_bounded_reusable_chunks]"
}

# Check B: preproc_readiness_contract
check_preproc_readiness_contract() {
    local repo="$1" admin_js="$1/web/admin.js" failed=0
    local srv_files=()
    if [[ -d "${repo}/src/server" ]]; then
        mapfile -t srv_files < <(find "${repo}/src/server" -maxdepth 1 -type f -name 'image_prompt_assist*.v' ! -name '*_test.v' | sort)
    fi
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        echo "FAIL [preproc_readiness_contract] no non-test src/server/image_prompt_assist*.v files found" >&2
        return 1
    fi
    local srv_clean="" sf="" tok="" srv_exempt="" js_clean="" js_exempt=""
    for sf in "${srv_files[@]}"; do
        srv_clean+="$(strip_c_comments "${sf}")"$'\n'
    done
    for tok in all_preprocessors needs_neural_weights ready_preprocessors; do
        if ! grep -qw "${tok}" <<< "${srv_clean}"; then
            echo "FAIL [preproc_readiness_contract] server image_prompt_assist*.v missing '${tok}'" >&2
            failed=1
        fi
    done
    if srv_exempt="$(extract_fn_body "controlnet_required_neural_preproc" <<< "${srv_clean}")"; then
        for tok in union fun promax; do
            if ! grep -qw "${tok}" <<< "${srv_exempt}"; then
                echo "FAIL [preproc_readiness_contract] server controlnet_required_neural_preproc missing universal CN exemption '${tok}'" >&2
                failed=1
            fi
        done
    else
        echo "FAIL [preproc_readiness_contract] server missing controlnet_required_neural_preproc function" >&2
        failed=1
    fi
    if [[ ! -f "${admin_js}" ]]; then
        echo "FAIL [preproc_readiness_contract] missing ${admin_js}" >&2
        return 1
    fi
    js_clean="$(strip_c_comments "${admin_js}")"
    for tok in imgStudioPreprocIsReady needs_neural_weights; do
        if ! grep -qw "${tok}" <<< "${js_clean}"; then
            echo "FAIL [preproc_readiness_contract] web/admin.js missing '${tok}'" >&2
            failed=1
        fi
    done
    if js_exempt="$(extract_fn_body "imgStudioCnImpliedPreproc" <<< "${js_clean}")"; then
        if grep -qE 'imgStudioIsUniversalCn[[:space:]]*\(' <<< "${js_exempt}"; then
            js_exempt="$(extract_fn_body "imgStudioIsUniversalCn" <<< "${js_clean}" || true)"
        fi
        for tok in union fun promax; do
            if ! grep -qw "${tok}" <<< "${js_exempt}"; then
                echo "FAIL [preproc_readiness_contract] web/admin.js imgStudioCnImpliedPreproc missing universal CN exemption '${tok}'" >&2
                failed=1
            fi
        done
    else
        echo "FAIL [preproc_readiness_contract] web/admin.js missing imgStudioCnImpliedPreproc function" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [preproc_readiness_contract]"
}

# Check C: cross_surface_enum_parity
check_cross_surface_enum_parity() {
    local plan_v="$1/src/server/image_prompt_assist_plan.v" admin_html="$1/web/admin.html" admin_js="$1/web/admin.js" failed=0
    [[ -f "${plan_v}" ]] || { echo "FAIL [cross_surface_enum_parity] missing ${plan_v}" >&2; return 1; }
    [[ -f "${admin_html}" ]] || { echo "FAIL [cross_surface_enum_parity] missing ${admin_html}" >&2; return 1; }
    [[ -f "${admin_js}" ]] || { echo "FAIL [cross_surface_enum_parity] missing ${admin_js}" >&2; return 1; }
    local plan_clean="" html_clean="" js_clean="" norm_gm=""
    plan_clean="$(strip_c_comments "${plan_v}")"
    html_clean="$(strip_html_comments "${admin_html}")"
    js_clean="$(strip_c_comments "${admin_js}")"
    if grep -qE "\{[[:space:]]*['\"](latent_nothing|cfg_rescale)['\"]" <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead enum in match output arm" >&2
        failed=1
    fi
    if grep -qE "(return|:=|=|<<)[[:space:]]*['\"](latent_nothing|cfg_rescale)['\"]" <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v returns or assigns dead enum 'latent_nothing'/'cfg_rescale'" >&2
        failed=1
    fi
    if grep -qE "['\"](latent_nothing|cfg_rescale)['\"][^\{\}]*\{[[:space:]]*(raw|raw_fill|g|gm)[[:space:]]*\}" <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v passes through dead enum 'latent_nothing'/'cfg_rescale'" >&2
        failed=1
    fi
    if grep -qE '"inpaint_fill"[[:space:]]*:[[:space:]]*"latent_nothing"' <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead \"inpaint_fill\":\"latent_nothing\"" >&2
        failed=1
    fi
    if grep -qE '"guidance_mode"[[:space:]]*:[[:space:]]*"(standard|cfg_rescale)"' <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead \"guidance_mode\":\"standard\"/\"cfg_rescale\"" >&2
        failed=1
    fi
    if ! grep -qE "['\"]fill_blur['\"]" <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing 'fill_blur'" >&2
        failed=1
    fi
    if ! grep -qE "['\"]nag['\"]" <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing 'nag'" >&2
        failed=1
    fi
    if ! grep -qF '<option value="fill_blur">' <<< "${html_clean}"; then
        echo "FAIL [cross_surface_enum_parity] web/admin.html missing <option value=\"fill_blur\">" >&2
        failed=1
    fi
    if ! grep -qF '<option value="nag">' <<< "${html_clean}"; then
        echo "FAIL [cross_surface_enum_parity] web/admin.html missing <option value=\"nag\">" >&2
        failed=1
    fi
    if ! awk '/feather[ \t]*:=[ \t]*clamp_int\(/{f=1} f{
        s = s " " $0
        if (/\)/ && s ~ /,[ \t]*0,[ \t]*32[ \t]*\)/) ok = 1
        if (ok || ++n > 12) exit !ok
    } END { exit !ok }' <<< "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing feather clamp to 32 (, 0, 32)" >&2
        failed=1
    fi
    norm_gm="$(awk '/const[ \t]+normGuidanceMode[ \t]*=/{f=1} f{print; if(/^[ \t]*\};/) exit}' <<< "${js_clean}")"
    if [[ -z "${norm_gm}" ]] || ! grep -qw 'cfg_rescale' <<< "${norm_gm}" || ! grep -qw 'cfg_zero' <<< "${norm_gm}"; then
        echo "FAIL [cross_surface_enum_parity] web/admin.js normGuidanceMode must map cfg_rescale and cfg_zero" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [cross_surface_enum_parity]"
}

# Check D: local_cuda_test_enforced
check_local_cuda_test_enforced() {
    local fv="$1/scripts/fast_verify.sh" failed=0 fv_clean=""
    [[ -f "${fv}" ]] || { echo "FAIL [local_cuda_test_enforced] missing ${fv}" >&2; return 1; }
    fv_clean="$(strip_sh_comments "${fv}")"
    grep -qE 'LD_PRELOAD=.*-d[[:space:]]+cuda|-d[[:space:]]+cuda.*LD_PRELOAD=' <<< "${fv_clean}" \
        || { echo "FAIL [local_cuda_test_enforced] fast_verify.sh missing active line with LD_PRELOAD and '-d cuda'" >&2; failed=1; }
    grep -qF 'refusing silent CPU fallback' <<< "${fv_clean}" \
        || { echo "FAIL [local_cuda_test_enforced] fast_verify.sh missing fail-closed missing-local-CUDA-lib guard" >&2; failed=1; }
    grep -qF 'nvidia-smi' <<< "${fv_clean}" \
        || { echo "FAIL [local_cuda_test_enforced] fast_verify.sh missing nvidia-smi local GPU detection" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [local_cuda_test_enforced]"
}

# Check E: sd15_real_head_dim_gpu_parity
check_sd15_real_head_dim_gpu_parity() {
    local repo="$1" fv="$1/scripts/fast_verify.sh" fv_clean="" req_block=""
    [[ -f "${fv}" ]] || { echo "FAIL [sd15_real_head_dim_gpu_parity] missing ${fv}" >&2; return 1; }
    fv_clean="$(strip_sh_comments "${fv}")"
    req_block="$(awk '
        /required_tests=\(/ { f = 1 }
        f {
            print
            if (/\)/) exit 0
        }
    ' <<< "${fv_clean}")"
    [[ -n "${req_block}" ]] || { echo "FAIL [sd15_real_head_dim_gpu_parity] required_tests array missing in ${fv}" >&2; return 1; }
    [[ -d "${repo}/src/diffusion" ]] || { echo "FAIL [sd15_real_head_dim_gpu_parity] missing ${repo}/src/diffusion" >&2; return 1; }
    local gpu_tests=() gt="" rel="" gt_clean="" matched=0
    mapfile -t gpu_tests < <(find "${repo}/src/diffusion" -maxdepth 1 -type f -name '*_gpu_test.v' | sort)
    for gt in "${gpu_tests[@]}"; do
        rel="src/diffusion/$(basename "${gt}")"
        grep -qF "\"${rel}\"" <<< "${req_block}" || continue
        gt_clean="$(strip_c_comments "${gt}")"
        grep -qE '^fn[[:space:]]+test_[A-Za-z0-9_]+[[:space:]]*\(' <<< "${gt_clean}" || continue
        if grep -qE '\bsd15_unet_config\(' <<< "${gt_clean}"; then
            matched=1
            break
        fi
        if grep -qE 'num_attention_heads[[:space:]]*:[[:space:]]*8([^0-9]|$)' <<< "${gt_clean}" \
            && grep -qE '\b(40|80|160)\b' <<< "${gt_clean}"; then
            matched=1
            break
        fi
    done
    if [[ "${matched}" -eq 0 ]]; then
        echo "FAIL [sd15_real_head_dim_gpu_parity] no src/diffusion/*_gpu_test.v in fast_verify.sh required_tests tests SD1.5 real head dims" >&2
        return 1
    fi
    echo "PASS [sd15_real_head_dim_gpu_parity]"
}

# Check F: inpaint_full_res_target_dims
check_inpaint_full_res_target_dims() {
    local eng="$1/src/diffusion/engine.v" eng_clean="" edit_body="" pre_crop="" failed=0
    [[ -f "${eng}" ]] || { echo "FAIL [inpaint_full_res_target_dims] missing ${eng}" >&2; return 1; }
    eng_clean="$(strip_c_comments "${eng}")"
    if ! edit_body="$(extract_fn_body "edit" <<< "${eng_clean}")"; then
        echo "FAIL [inpaint_full_res_target_dims] edit() not found in ${eng}" >&2
        return 1
    fi
    if ! grep -qF 'compute_inpaint_crop_box_aligned' <<< "${edit_body}"; then
        echo "FAIL [inpaint_full_res_target_dims] edit() missing compute_inpaint_crop_box_aligned" >&2
        return 1
    fi
    if ! grep -qF 'paste_feathered_crop' <<< "${edit_body}"; then
        echo "FAIL [inpaint_full_res_target_dims] edit() missing paste_feathered_crop" >&2
        failed=1
    fi
    pre_crop="$(awk '/compute_inpaint_crop_box_aligned/ { exit } { print }' <<< "${edit_body}")"
    if ! awk '
        /(normalize_init_image_rgb|resize_[A-Za-z0-9_]+)\(/ {
            buf = $0
            if (match(buf, /(normalize_init_image_rgb|resize_[A-Za-z0-9_]+)\(/)) {
                in_call = 1
                depth = 0
                rest = substr(buf, RSTART)
                n = length(rest)
                for (i = 1; i <= n; i++) {
                    c = substr(rest, i, 1)
                    if (c == "(") depth++
                    if (c == ")") {
                        depth--
                        if (depth == 0) {
                            call = substr(rest, 1, i)
                            in_call = 0
                            if (call ~ /(stages\[0\]\.width|target_w|dst_w|out_w|req_w|plan_w|req\.base\.width)/) {
                                ok = 1
                                exit 0
                            }
                            break
                        }
                    }
                }
                if (in_call) call = rest
            }
            next
        }
        in_call {
            n = length($0)
            for (i = 1; i <= n; i++) {
                c = substr($0, i, 1)
                call = call c
                if (c == "(") depth++
                if (c == ")") {
                    depth--
                    if (depth == 0) {
                        in_call = 0
                        if (call ~ /(stages\[0\]\.width|target_w|dst_w|out_w|req_w|plan_w|req\.base\.width)/) {
                            ok = 1
                            exit 0
                        }
                        break
                    }
                }
            }
        }
        END { exit !ok }
    ' <<< "${pre_crop}"; then
        echo "FAIL [inpaint_full_res_target_dims] edit() does not resize/normalize init_px to target stage dims before crop_box" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [inpaint_full_res_target_dims]"
}

# Check G: recursive_ai_edit_pass_cap_parity
check_recursive_ai_edit_pass_cap_parity() {
    local html="$1/web/admin.html" js="$1/web/admin.js" srv="$1/src/server/image_prompt_assist.v" failed=0
    local html_clean="" js_clean="" srv_clean="" sel_block="" html_max=0 js_max=0 srv_max=0 rev_block=""
    [[ -f "${html}" ]] || { echo "FAIL [recursive_ai_edit_pass_cap_parity] missing ${html}" >&2; return 1; }
    [[ -f "${js}" ]] || { echo "FAIL [recursive_ai_edit_pass_cap_parity] missing ${js}" >&2; return 1; }
    [[ -f "${srv}" ]] || { echo "FAIL [recursive_ai_edit_pass_cap_parity] missing ${srv}" >&2; return 1; }
    html_clean="$(strip_html_comments "${html}")"
    js_clean="$(strip_c_comments "${js}")"
    srv_clean="$(strip_c_comments "${srv}")"
    html_max="$(awk '
        /<input[^>]*id="img_ai_edit_passes"/ {
            in_inp = 1
            buf = $0
            if (match(buf, /max="[0-9]+"/)) {
                m = substr(buf, RSTART, RLENGTH)
                sub(/^max="/, "", m); sub(/"$/, "", m)
                v = m + 0
                if (v > mx) mx = v
                in_inp = 0
            } else if (/>/) {
                in_inp = 0
            }
            next
        }
        in_inp {
            buf = buf " " $0
            if (match(buf, /max="[0-9]+"/)) {
                m = substr(buf, RSTART, RLENGTH)
                sub(/^max="/, "", m); sub(/"$/, "", m)
                v = m + 0
                if (v > mx) mx = v
                in_inp = 0
            } else if (/>/) {
                in_inp = 0
            }
            next
        }
        /id="img_ai_edit_passes"/ { in_sel = 1 }
        in_sel {
            s = $0
            while (match(s, /<option[^>]*value="[0-9]+"/)) {
                m = substr(s, RSTART, RLENGTH)
                sub(/^.*value="/, "", m); sub(/".*$/, "", m)
                v = m + 0
                if (v > mx) mx = v
                s = substr(s, RSTART + RLENGTH)
            }
            if (/<\/select>/) in_sel = 0
        }
        END { print mx + 0 }
    ' <<< "${html_clean}")"
    if [[ "${html_max}" -lt 20 ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] web/admin.html img_ai_edit_passes max=${html_max} (< 20)" >&2
        failed=1
    fi
    js_max="$(awk '
        /maxPasses[ \t]*=/ {
            s = $0
            if (match(s, /Math\.min\([ \t]*[0-9]+/)) {
                m = substr(s, RSTART, RLENGTH)
                sub(/^.*Math\.min\([ \t]*/, "", m)
                v = m + 0
                if (v > mx) mx = v
            }
        }
        END { print mx + 0 }
    ' <<< "${js_clean}")"
    if [[ "${js_max}" -lt 20 ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] web/admin.js maxPasses clamp=${js_max} (< 20)" >&2
        failed=1
    fi
    srv_max="$(awk '
        /max_passes[ \t]*=[ \t]*clamp_int\(/ {
            s = $0
            if (match(s, /,[ \t]*1,[ \t]*[0-9]+[ \t]*\)/)) {
                m = substr(s, RSTART, RLENGTH)
                sub(/^.*,[ \t]*1,[ \t]*/, "", m)
                sub(/[ \t]*\).*$/, "", m)
                v = m + 0
                if (v > mx) mx = v
            }
        }
        END { print mx + 0 }
    ' <<< "${srv_clean}")"
    if [[ "${srv_max}" -lt 20 ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v max_passes clamp=${srv_max} (< 20)" >&2
        failed=1
    fi
    rev_block="$(awk '
        /satisfied[ \t]*:=[ \t]*if[ \t]+rev\.pass_index/ { f = 1 }
        f {
            buf = buf " " $0
            if (/review_fields/) {
                print buf
                exit 0
            }
            if (++ln > 20) {
                print buf
                exit 0
            }
        }
    ' <<< "${srv_clean}")"
    if [[ -z "${rev_block}" ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v missing review_edit satisfied block" >&2
        failed=1
    elif grep -qE 'else[[:space:]]*\{[[:space:]]*true[[:space:]]*\}' <<< "${rev_block}" \
        || ! grep -qw 'false' <<< "${rev_block}"; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v review_edit must not default satisfied to true when passes remain" >&2
        failed=1
    fi
    if grep -qE 'imgStudioCanvasRev[[:space:]]*===?[[:space:]]*imgStudioLastAiEditCanvasRev' <<< "${js_clean}"; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] web/admin.js must not auto-overwrite existing canvas via imgStudioCanvasRev === imgStudioLastAiEditCanvasRev" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [recursive_ai_edit_pass_cap_parity]"
}

# Check H: prompt_assist_no_thinking_truncation
check_prompt_assist_no_thinking_truncation() {
    local srv="$1/src/server/image_prompt_assist.v" plan="$1/src/server/image_prompt_assist_plan.v" srv_clean="" plan_clean="" body_fn="" ext_fn="" failed=0
    [[ -f "${srv}" ]] || { echo "FAIL [prompt_assist_no_thinking_truncation] missing ${srv}" >&2; return 1; }
    srv_clean="$(strip_c_comments "${srv}")"
    if ! body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${srv_clean}")"; then
        if [[ -f "${plan}" ]]; then
            plan_clean="$(strip_c_comments "${plan}")"
            body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${plan_clean}" || true)"
        fi
    fi
    if [[ -z "${body_fn}" ]]; then
        echo "FAIL [prompt_assist_no_thinking_truncation] build_prompt_assist_upstream_body_ex not found in ${srv} or ${plan}" >&2
        failed=1
    else
        if ! grep -qE '"reasoning_effort"[[:space:]]*:[[:space:]]*"none"' <<< "${body_fn}"; then
            echo "FAIL [prompt_assist_no_thinking_truncation] missing \"reasoning_effort\":\"none\" in build_prompt_assist_upstream_body_ex" >&2
            failed=1
        fi
        if grep -qF '"response_format"' <<< "${body_fn}"; then
            echo "FAIL [prompt_assist_no_thinking_truncation] forbidden \"response_format\" in build_prompt_assist_upstream_body_ex" >&2
            failed=1
        fi
    fi
    local check_fn="" check_name="extract_chat_completion_content_with_reason"
    if check_fn="$(extract_fn_body "extract_chat_completion_content_with_reason" <<< "${srv_clean}")"; then
        check_name="extract_chat_completion_content_with_reason"
    elif check_fn="$(extract_fn_body "extract_chat_completion_content" <<< "${srv_clean}")"; then
        check_name="extract_chat_completion_content"
    else
        echo "FAIL [prompt_assist_no_thinking_truncation] extract_chat_completion_content_with_reason not found in ${srv}" >&2
        failed=1
        check_fn=""
    fi
    if [[ -n "${check_fn}" ]]; then
        if ! grep -qE 'trim_space\(\)\.len[[:space:]]*==[[:space:]]*0' <<< "${check_fn}" \
            || ! grep -qF 'return error(' <<< "${check_fn}"; then
            echo "FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks fail-closed empty content check" >&2
            failed=1
        fi
        if ! grep -qE "finish_reason[[:space:]]*==[[:space:]]*'length'" <<< "${check_fn}"; then
            echo "FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks finish_reason == 'length' check" >&2
            failed=1
        fi
        if ! grep -qw 'reasoning_content' <<< "${check_fn}"; then
            echo "FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks reasoning_content diagnostic check" >&2
            failed=1
        fi
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [prompt_assist_no_thinking_truncation]"
}

# Check I: ai_edit_chat_and_textarea_contract
check_ai_edit_chat_and_textarea_contract() {
    local html="$1/web/admin.html" js="$1/web/admin.js" srv="$1/src/server/image_prompt_assist.v" plan="$1/src/server/image_prompt_assist_plan.v" failed=0
    local html_clean="" js_clean="" srv_clean="" plan_clean="" pa_windows="" hdl_fn="" body_fn="" req_id=""
    [[ -f "${html}" ]] || { echo "FAIL [ai_edit_chat_and_textarea_contract] missing ${html}" >&2; return 1; }
    [[ -f "${js}" ]] || { echo "FAIL [ai_edit_chat_and_textarea_contract] missing ${js}" >&2; return 1; }
    [[ -f "${srv}" ]] || { echo "FAIL [ai_edit_chat_and_textarea_contract] missing ${srv}" >&2; return 1; }
    html_clean="$(strip_html_comments "${html}")"
    js_clean="$(strip_c_comments "${js}")"
    srv_clean="$(strip_c_comments "${srv}")"
    if ! awk '
        /<textarea([ \t>]|$)/ {
            in_ta = 1
            buf = $0
            if (/>/) {
                in_ta = 0
                if (buf ~ /id="img_ai_edit_input"/ && match(buf, /rows="[0-9]+"/)) {
                    m = substr(buf, RSTART, RLENGTH)
                    sub(/^rows="/, "", m)
                    sub(/"$/, "", m)
                    if ((m + 0) >= 4) { ok = 1; exit 0 }
                }
            }
            next
        }
        in_ta {
            buf = buf " " $0
            if (/>/) {
                in_ta = 0
                if (buf ~ /id="img_ai_edit_input"/ && match(buf, /rows="[0-9]+"/)) {
                    m = substr(buf, RSTART, RLENGTH)
                    sub(/^rows="/, "", m)
                    sub(/"$/, "", m)
                    if ((m + 0) >= 4) { ok = 1; exit 0 }
                }
            }
        }
        END { exit !ok }
    ' <<< "${html_clean}"; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] web/admin.html must define <textarea id=\"img_ai_edit_input\" rows>=4> (not <input>)" >&2
        failed=1
    fi
    for req_id in img_ai_edit_chat_log img_ai_edit_chat_reset_btn img_ai_edit_refine_prev; do
        if ! grep -qF "id=\"${req_id}\"" <<< "${html_clean}"; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] web/admin.html missing id=\"${req_id}\"" >&2
            failed=1
        fi
    done
    pa_windows="$(awk '
        {
            ring[NR % 46] = $0
        }
        /\/v1\/image\/prompt-assist[^\/]/ {
            start = (NR > 45) ? NR - 45 : 1
            for (k = start; k < NR; k++) {
                print ring[k % 46]
            }
            cnt = 46
        }
        cnt > 0 {
            print
            cnt--
        }
    ' <<< "${js_clean}")"
    if ! grep -qw 'chat_history' <<< "${pa_windows}" || ! grep -qw 'user_feedback' <<< "${pa_windows}"; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] web/admin.js /v1/image/prompt-assist payload must include chat_history and user_feedback" >&2
        failed=1
    fi
    if ! hdl_fn="$(extract_fn_body "handle_image_prompt_assist" <<< "${srv_clean}")"; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist not found in ${srv}" >&2
        failed=1
    else
        if ! grep -qE "normalize_prompt_assist_chat_history|m\[['\"]chat_history['\"]\]" <<< "${hdl_fn}"; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist must parse chat_history" >&2
            failed=1
        fi
        if ! grep -qE "m\[['\"]user_feedback['\"]\]" <<< "${hdl_fn}"; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist must parse user_feedback" >&2
            failed=1
        fi
    fi
    if ! body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${srv_clean}")"; then
        if [[ -f "${plan}" ]]; then
            plan_clean="$(strip_c_comments "${plan}")"
            body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${plan_clean}" || true)"
        fi
    fi
    if [[ -z "${body_fn}" ]]; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] build_prompt_assist_upstream_body_ex not found in ${srv} or ${plan}" >&2
        failed=1
    else
        if ! grep -qF 'rev.chat_history' <<< "${body_fn}" || ! grep -qF 'rev.user_feedback' <<< "${body_fn}"; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] build_prompt_assist_upstream_body_ex must thread rev.chat_history and rev.user_feedback" >&2
            failed=1
        fi
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [ai_edit_chat_and_textarea_contract]"
}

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
            if ! grep -qE "fn[[:space:]]+${tok}[[:space:]]*\(" <<< "${compose_clean}"; then
                echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_compose.v missing fn ${tok}()" >&2
                failed=1
            fi
        done
        if ! grep -qw 'PromptAssistWorkflowStep' <<< "${compose_clean}"; then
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
            if ! grep -qw "${tok}" <<< "${srv_clean}"; then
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
        if ! grep -qE 'prompt_assist_regions_all_background_labels[[:space:]]*\(' <<< "${plan_clean}"; then
            echo "FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_plan.v missing call to prompt_assist_regions_all_background_labels()" >&2
            failed=1
        fi
        if ! grep -qE 'fn[[:space:]]+parse_prompt_assist_region_tuple[[:space:]]*\(' <<< "${plan_clean}"; then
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
            if ! grep -qF "id=\"${tok}\"" <<< "${html_clean}"; then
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
        if ! grep -qE '(function[[:space:]]+imgStudioComposeReferenceCanvas[[:space:]]*\(|const[[:space:]]+imgStudioComposeReferenceCanvas[[:space:]]*=)' <<< "${js_clean}"; then
            echo "FAIL [ai_edit_compositional_refs_contract] web/admin.js missing imgStudioComposeReferenceCanvas" >&2
            failed=1
        fi
        for tok in save_references composite_ops base_image named_references mask_b64 active_controlnets workflow_plan imgStudioPlanAiEditWorkflowOnly; do
            if ! grep -qw "${tok}" <<< "${js_clean}"; then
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
            if ! grep -qE "fn[[:space:]]+${tok}[[:space:]]*\(" <<< "${compose_clean}"; then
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
            fmt_fn="$(extract_fn_body "format_prompt_assist_response_ex" <<< "${srv_clean}" || true)"
        fi
        if [[ -z "${fmt_fn}" ]]; then
            echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex not found in ${srv_v}" >&2
            failed=1
        else
            if ! grep -qE 'decode_prompt_assist_json_object[[:space:]]*\(' <<< "${fmt_fn}"; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must call decode_prompt_assist_json_object()" >&2
                failed=1
            fi
            if grep -qF "!json_candidate.starts_with('{')" <<< "${fmt_fn}"; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must not use !json_candidate.starts_with('{')" >&2
                failed=1
            fi
            if ! grep -qw 'parse_error' <<< "${fmt_fn}"; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must emit parse_error" >&2
                failed=1
            fi
        fi
        if ! hdl_fn="$(extract_fn_body "handle_image_prompt_assist" <<< "${srv_clean}")"; then
            echo "FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist not found in ${srv_v}" >&2
            failed=1
        else
            if ! grep -qw 'extract_chat_completion_content_with_reason' <<< "${hdl_fn}"; then
                echo "FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist must call extract_chat_completion_content_with_reason" >&2
                failed=1
            fi
            if ! grep -qw 'finish_reason' <<< "${hdl_fn}"; then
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
        grep -qF "${tok}" <<< "${pc}" || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] plan.v missing ${tok}" >&2; failed=1; }
    done
    vis_fn="$(extract_fn_body "build_prompt_assist_vision_content" <<< "${pc}" || true)"
    awk '/Image \$\{img_num\} \(/{lbl=1} /image_url/ && lbl{ok=1; exit 0} END{exit !ok}' <<< "${vis_fn}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] build_prompt_assist_vision_content missing inline Image label before image_url" >&2; failed=1; }
    norm_fn="$(extract_fn_body "normalize_plan_edit" <<< "${pc}" || true)"
    grep -qF 'input.has_composite_ops' <<< "${norm_fn}" && grep -qF "'composite'" <<< "${norm_fn}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] normalize_plan_edit must preserve 'composite' on input.has_composite_ops" >&2; failed=1; }
    cc="$(strip_c_comments "${comp_v}")"
    for tok in parse_prompt_assist_ref_images_dedup build_prompt_assist_image_manifest pixel_coords_gt_1 composite_op_dropped; do
        grep -qF "${tok}" <<< "${cc}" || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] compose.v missing ${tok}" >&2; failed=1; }
    done
    jc="$(strip_c_comments "${js}")"
    for tok in imgStudioUnionHarmonizeMaskRegions harmonizeRegions skippedOps 'genDrawer.open = true' imgStudioUserEditedCfg img_edit_resize_mode imgStudioReadyPreprocModes; do
        grep -qF "${tok}" <<< "${jc}" || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] web/admin.js missing ${tok}" >&2; failed=1; }
    done
    bp_fn="$(extract_fn_body "imgStudioBuildPayload" <<< "${jc}" || true)"
    grep -qF 'payload.strength =' <<< "${bp_fn}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] imgStudioBuildPayload missing payload.strength =" >&2; failed=1; }
    ec="$(strip_c_comments "${exl3_v}")"
    grep -qF '0x00DCD12D' <<< "${ec}" && grep -qF 'exl3_validate_suh_svh_meta' <<< "${ec}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] exl3_linear.v missing 0x00DCD12D or exl3_validate_suh_svh_meta" >&2; failed=1; }
    qc="$(strip_c_comments "${qwen_v}")"
    grep -qF '...req.base' <<< "${qc}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] pipeline_qwen.v missing ...req.base" >&2; failed=1; }
    grep -qF 'mask_feather=0' "${eng_v}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] engine.v missing single-feather mask_feather=0 contract" >&2; failed=1; }
    local tc="" ptc=""
    tc="$(strip_c_comments "${types_v}")"
    ptc="$(strip_c_comments "${prt_v}")"
    grep -qw 'EditResizeMode' <<< "${tc}" && grep -qw 'parse_edit_resize_mode' <<< "${tc}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] types.v missing EditResizeMode or parse_edit_resize_mode" >&2; failed=1; }
    grep -qw 'ready_neural_preprocessors' <<< "${ptc}" \
        || { echo "FAIL [ref_schema_ui_exl3_and_qwen_forwarding] preproc_runtime.v missing ready_neural_preprocessors" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [ref_schema_ui_exl3_and_qwen_forwarding]"
}

run_all_checks() {
    local repo="$1" rc=0
    [[ -d "${repo}" ]] || { echo "FATAL: repo directory not found: ${repo}" >&2; return 2; }
    check_arena_bounded_reusable_chunks "${repo}" || rc=1
    check_preproc_readiness_contract "${repo}" || rc=1
    check_cross_surface_enum_parity "${repo}" || rc=1
    check_local_cuda_test_enforced "${repo}" || rc=1
    check_sd15_real_head_dim_gpu_parity "${repo}" || rc=1
    check_inpaint_full_res_target_dims "${repo}" || rc=1
    check_recursive_ai_edit_pass_cap_parity "${repo}" || rc=1
    check_prompt_assist_no_thinking_truncation "${repo}" || rc=1
    check_ai_edit_chat_and_textarea_contract "${repo}" || rc=1
    check_ai_edit_compositional_refs_contract "${repo}" || rc=1
    check_prompt_assist_robust_json_extract_and_retry "${repo}" || rc=1
    check_ref_schema_ui_exl3_and_qwen_forwarding "${repo}" || rc=1
    if [[ "${repo}" == "${DEFAULT_REPO_ROOT}" || -f "${repo}/src/server/image_api_ext.v" ]]; then
        bash "${SCRIPT_DIR}/escape_rca_gates_ext.sh" --repo "${repo}" || rc=1
    fi
    [[ "${rc}" -eq 0 ]] && echo "VERDICT: GREEN (all 12 escape RCA gates + ext L/M/N passed)" || echo "VERDICT: RED (escape RCA gate failure)" >&2
    return "${rc}"
}

write_clean_fixture() {
    local dir="$1"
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
    awk 'BEGIN { for (i = 0; i < 2400; i++) printf "const _pad_%04d = \"padding_bytes_to_exceed_128kib_pipe_buffer_size_check\"\n", i }' > "${dir}/web/admin.js"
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
    awk 'BEGIN { for (i = 0; i < 2400; i++) printf "<div data-pad=\"%04d\">padding_bytes_to_exceed_128kib_pipe_buffer_size_check</div>\n", i }' > "${dir}/web/admin.html"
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
    local base_tmp="" self_bin="${BASH_SOURCE[0]}" out=""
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
    sed -i "s/ || ln.contains('promax')//" "${sab_b}/src/server/image_prompt_assist_plan.v"
    assert_sabotage_fails "sabotage-B" "${sab_b}" "FAIL [preproc_readiness_contract]"

    local sab_c="${base_tmp}/sab_c"
    write_clean_fixture "${sab_c}"
    sed -i "s/'fill_blur'/'latent_nothing'/" "${sab_c}/src/server/image_prompt_assist_plan.v"
    assert_sabotage_fails "sabotage-C" "${sab_c}" "FAIL [cross_surface_enum_parity]"

    local sab_c2="${base_tmp}/sab_c2"
    write_clean_fixture "${sab_c2}"
    sed -i "s/'standard', 'cfg_rescale' { 'cfg' }/'standard', 'cfg_rescale' { 'cfg_rescale' }/" "${sab_c2}/src/server/image_prompt_assist_plan.v"
    assert_sabotage_fails "sabotage-C2" "${sab_c2}" "FAIL [cross_surface_enum_parity]"

    local sab_d="${base_tmp}/sab_d"
    write_clean_fixture "${sab_d}"
    sed -i "/refusing silent CPU fallback/d" "${sab_d}/scripts/fast_verify.sh"
    assert_sabotage_fails "sabotage-D" "${sab_d}" "FAIL [local_cuda_test_enforced]"

    local sab_e1="${base_tmp}/sab_e1"
    write_clean_fixture "${sab_e1}"
    printf 'fn test_gpu_buf_scope_multistep_real_cuda() {}\nfn test_toy() { _ = num_attention_heads: 2 }\n' \
        > "${sab_e1}/src/diffusion/gpu_pipeline_sd_fast_gpu_test.v"
    assert_sabotage_fails "sabotage-E1" "${sab_e1}" "FAIL [sd15_real_head_dim_gpu_parity]"

    local sab_e2="${base_tmp}/sab_e2"
    write_clean_fixture "${sab_e2}"
    sed -i '/gpu_pipeline_sd_fast_gpu_test.v/d' "${sab_e2}/scripts/fast_verify.sh"
    assert_sabotage_fails "sabotage-E2" "${sab_e2}" "FAIL [sd15_real_head_dim_gpu_parity]"

    local sab_f="${base_tmp}/sab_f"
    write_clean_fixture "${sab_f}"
    sed -i 's/plan\.stages\[0\]\.width, plan\.stages\[0\]\.height/raw_init_px.width, raw_init_px.height/' "${sab_f}/src/diffusion/engine.v"
    assert_sabotage_fails "sabotage-F" "${sab_f}" "FAIL [inpaint_full_res_target_dims]"

    local sab_g1="${base_tmp}/sab_g1"
    write_clean_fixture "${sab_g1}"
    sed -i 's/max="50"/max="4"/' "${sab_g1}/web/admin.html"
    assert_sabotage_fails "sabotage-G1" "${sab_g1}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g2="${base_tmp}/sab_g2"
    write_clean_fixture "${sab_g2}"
    sed -i 's/Math\.min(20, rawPasses)/Math.min(4, rawPasses)/' "${sab_g2}/web/admin.js"
    assert_sabotage_fails "sabotage-G2" "${sab_g2}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g3="${base_tmp}/sab_g3"
    write_clean_fixture "${sab_g3}"
    sed -i 's/clamp_int(v\.int(), 1, 20)/clamp_int(v.int(), 1, 4)/' "${sab_g3}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-G3" "${sab_g3}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g4="${base_tmp}/sab_g4"
    write_clean_fixture "${sab_g4}"
    sed -i 's/\t\t\tfalse/\t\t\ttrue/' "${sab_g4}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-G4" "${sab_g4}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_g5="${base_tmp}/sab_g5"
    write_clean_fixture "${sab_g5}"
    printf 'const shouldPromoteLastOutput = !!imgStudioLastOutputUri && (!hasCanvas || imgStudioCanvasRev === imgStudioLastAiEditCanvasRev);\n' \
        >> "${sab_g5}/web/admin.js"
    assert_sabotage_fails "sabotage-G5" "${sab_g5}" "FAIL [recursive_ai_edit_pass_cap_parity]"

    local sab_h1="${base_tmp}/sab_h1"
    write_clean_fixture "${sab_h1}"
    sed -i 's/"reasoning_effort":"none",//' "${sab_h1}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-H1-missing-reasoning-effort" "${sab_h1}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_h2="${base_tmp}/sab_h2"
    write_clean_fixture "${sab_h2}"
    sed -i 's/"stream":false/"response_format":{"type":"json_object"},"stream":false/' "${sab_h2}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-H2-forbidden-response-format" "${sab_h2}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_h3="${base_tmp}/sab_h3"
    write_clean_fixture "${sab_h3}"
    sed -i '/trim_space()\.len == 0/d' "${sab_h3}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-H3-silent-empty-content" "${sab_h3}" "FAIL [prompt_assist_no_thinking_truncation]"

    local sab_i1="${base_tmp}/sab_i1"
    write_clean_fixture "${sab_i1}"
    sed -i 's/<textarea id="img_ai_edit_input" rows="4"><\/textarea>/<input id="img_ai_edit_input" type="text">/' "${sab_i1}/web/admin.html"
    assert_sabotage_fails "sabotage-I1-input-not-textarea" "${sab_i1}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_i2="${base_tmp}/sab_i2"
    write_clean_fixture "${sab_i2}"
    sed -i '/user_feedback:/d' "${sab_i2}/web/admin.js"
    assert_sabotage_fails "sabotage-I2-missing-chat-ui-wire" "${sab_i2}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_i3="${base_tmp}/sab_i3"
    write_clean_fixture "${sab_i3}"
    sed -i '/user_feedback/d' "${sab_i3}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-I3-missing-server-feedback" "${sab_i3}" "FAIL [ai_edit_chat_and_textarea_contract]"

    local sab_j1="${base_tmp}/sab_j1"
    write_clean_fixture "${sab_j1}"
    sed -i '/composite_ops/d' "${sab_j1}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-J1-missing-compose-server" "${sab_j1}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j2="${base_tmp}/sab_j2"
    write_clean_fixture "${sab_j2}"
    sed -i '/imgStudioComposeReferenceCanvas/d' "${sab_j2}/web/admin.js"
    assert_sabotage_fails "sabotage-J2-missing-compose-ui" "${sab_j2}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j3="${base_tmp}/sab_j3"
    write_clean_fixture "${sab_j3}"
    sed -i '/prompt_assist_regions_all_background_labels/d' "${sab_j3}/src/server/image_prompt_assist_plan.v"
    assert_sabotage_fails "sabotage-J3-missing-bg-invert-guard" "${sab_j3}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j4="${base_tmp}/sab_j4"
    write_clean_fixture "${sab_j4}"
    sed -i '/workflow_plan/d' "${sab_j4}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-J4-missing-workflow-plan-server" "${sab_j4}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_j5="${base_tmp}/sab_j5"
    write_clean_fixture "${sab_j5}"
    sed -i '/img_ai_edit_plan_only_btn/d' "${sab_j5}/web/admin.html"
    assert_sabotage_fails "sabotage-J5-missing-workflow-plan-ui" "${sab_j5}" "FAIL [ai_edit_compositional_refs_contract]"

    local sab_k1="${base_tmp}/sab_k1"
    write_clean_fixture "${sab_k1}"
    sed -i '/fn extract_balanced_json_object(/d' "${sab_k1}/src/server/image_prompt_assist_compose.v"
    assert_sabotage_fails "sabotage-K1-missing-balanced-extract" "${sab_k1}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_k2="${base_tmp}/sab_k2"
    write_clean_fixture "${sab_k2}"
    sed -i "s/_ = decode_prompt_assist_json_object(raw)/if !json_candidate.starts_with('{') { return '' }/" "${sab_k2}/src/server/image_prompt_assist.v"
    assert_sabotage_fails "sabotage-K2-broken-starts-with-brace" "${sab_k2}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_k3="${base_tmp}/sab_k3"
    write_clean_fixture "${sab_k3}"
    sed -i '/fn sanitize_llm_json_object(/d' "${sab_k3}/src/server/image_prompt_assist_compose.v"
    assert_sabotage_fails "sabotage-K3-missing-sanitizer" "${sab_k3}" "FAIL [prompt_assist_robust_json_extract_and_retry]"

    local sab_l1="${base_tmp}/sab_l1"
    write_clean_fixture "${sab_l1}"
    sed -i 's/"workflow_plan":\[\],//' "${sab_l1}/src/server/image_prompt_assist_plan.v"
    assert_sabotage_fails "sabotage-L1-missing-plan-schema" "${sab_l1}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    local sab_l2="${base_tmp}/sab_l2"
    write_clean_fixture "${sab_l2}"
    sed -i '/payload\.strength =/d' "${sab_l2}/web/admin.js"
    assert_sabotage_fails "sabotage-L2-missing-payload-strength" "${sab_l2}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    local sab_l3="${base_tmp}/sab_l3"
    write_clean_fixture "${sab_l3}"
    sed -i '/0x00DCD12D/d' "${sab_l3}/src/diffusion/exl3_linear.v"
    assert_sabotage_fails "sabotage-L3-missing-exl3-mul24" "${sab_l3}" "FAIL [ref_schema_ui_exl3_and_qwen_forwarding]"

    echo "SELF-TEST VERDICT: GREEN (1 positive + 31 sabotage RED proofs passed)"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
run_all_checks "${REPO_ROOT}" || exit $?
