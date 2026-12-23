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
GATE_MAIN_SCRIPT="${BASH_SOURCE[0]}"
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

_ES_FOUND_INDEX=0

_es_locate_first() {
    local s="$1"
    shift
    local idx=${#s} c pre
    for c in "$@"; do
        if [[ "${s}" == *"${c}"* ]]; then
            pre="${s%%"${c}"*}"
            if (( ${#pre} < idx )); then
                idx=${#pre}
            fi
        fi
    done
    _ES_FOUND_INDEX=${idx}
}

_es_contains_ere() {
    local text="$1" re="$2" line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re} ]]; then
            return 0
        fi
    done <<< "${text}"
    return 1
}

_es_contains_fixed() {
    local text="$1" needle="$2"
    [[ "${text}" == *"${needle}"* ]]
}

_es_contains_word() {
    local text="$1" word="$2" re
    re="(^|[^[:alnum:]_])${word}($|[^[:alnum:]_])"
    [[ "${text}" =~ ${re} ]]
}

_es_contains_fixed_file() {
    local file="$1" needle="$2" line
    [[ -r "${file}" ]] || return 2
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *"${needle}"* ]]; then
            return 0
        fi
    done < "${file}"
    return 1
}

_es_list_files_ordered() {
    local dir="$1" include="$2" exclude="${3:-}"
    local f key j i
    local -a files=()
    local nullglob_off=0 dotglob_off=0
    shopt -q nullglob || nullglob_off=1
    shopt -q dotglob || dotglob_off=1
    shopt -s nullglob dotglob
    for f in "${dir}"/${include}; do
        [[ -f "${f}" ]] || continue
        if [[ -n "${exclude}" && "${f}" == ${exclude} ]]; then
            continue
        fi
        files+=("${f}")
    done
    if (( nullglob_off )); then shopt -u nullglob; fi
    if (( dotglob_off )); then shopt -u dotglob; fi
    if (( ${#files[@]} == 0 )); then
        return 0
    fi
    for (( j = 1; j < ${#files[@]}; j++ )); do
        key="${files[j]}"
        i=$(( j - 1 ))
        while (( i >= 0 )) && [[ "${files[i]}" > "${key}" ]]; do
            files[i + 1]="${files[i]}"
            i=$(( i - 1 ))
        done
        files[i + 1]="${key}"
    done
    printf '%s\n' "${files[@]}"
}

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

_es_has_sim_multistep_ge20() {
    local text="$1" line rest m num
    local re='gpu_buf_scope_sim_multistep[[:blank:]]*\([[:blank:]]*[0-9]+'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        rest="${line}"
        while [[ "${rest}" =~ ${re} ]]; do
            m="${BASH_REMATCH[0]}"
            num="${m##*\(}"
            num="${num#"${num%%[![:blank:]]*}"}"
            if (( 10#${num} >= 20 )); then
                return 0
            fi
            rest="${rest#*"${m}"}"
        done
    done <<< "${text}"
    return 1
}

_es_feather_clamp_ok() {
    local text="$1" line s="" f=0 n=0
    local re_start='feather[[:blank:]]*:=[[:blank:]]*clamp_int\('
    local re_clamp=',[[:blank:]]*0,[[:blank:]]*32[[:blank:]]*\)'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! f )); then
            if [[ "${line}" =~ ${re_start} ]]; then
                f=1
            fi
        fi
        if (( f )); then
            s+=" ${line}"
            if [[ "${line}" == *")"* ]] && [[ "${s}" =~ ${re_clamp} ]]; then
                return 0
            fi
            n=$(( n + 1 ))
            if (( n > 12 )); then
                return 1
            fi
        fi
    done <<< "${text}"
    return 1
}

_es_extract_norm_guidance() {
    local text="$1" line f=0
    local re_start='const[[:blank:]]+normGuidanceMode[[:blank:]]*='
    local re_end='^[[:blank:]]*};'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! f )) && [[ "${line}" =~ ${re_start} ]]; then
            f=1
        fi
        if (( f )); then
            printf '%s\n' "${line}"
            if [[ "${line}" =~ ${re_end} ]]; then
                return 0
            fi
        fi
    done <<< "${text}"
    return 0
}

_es_extract_required_tests() {
    local text="$1" line f=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! f )) && [[ "${line}" == *"required_tests=("* ]]; then
            f=1
        fi
        if (( f )); then
            printf '%s\n' "${line}"
            if [[ "${line}" == *")"* ]]; then
                return 0
            fi
        fi
    done <<< "${text}"
    return 0
}

_es_extract_pre_crop() {
    local text="$1" line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *'compute_inpaint_crop_box_aligned'* ]]; then
            break
        fi
        printf '%s\n' "${line}"
    done <<< "${text}"
}

_es_has_target_dim_call() {
    local text="$1" line rest m i c depth=0 in_call=0 call=""
    local re_start='(normalize_init_image_rgb|resize_[A-Za-z0-9_]+)\('
    local re_dims='stages\[0\]\.width|target_w|dst_w|out_w|req_w|plan_w|req\.base\.width'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re_start} ]]; then
            m="${BASH_REMATCH[0]}"
            rest="${m}${line#*"${m}"}"
            in_call=1
            depth=0
            call=""
            for (( i = 0; i < ${#rest}; i++ )); do
                c="${rest:i:1}"
                if [[ "${c}" == "(" ]]; then
                    depth=$(( depth + 1 ))
                fi
                if [[ "${c}" == ")" ]]; then
                    depth=$(( depth - 1 ))
                    if (( depth == 0 )); then
                        call="${rest:0:i+1}"
                        in_call=0
                        if [[ "${call}" =~ ${re_dims} ]]; then
                            return 0
                        fi
                        break
                    fi
                fi
            done
            if (( in_call )); then
                call="${rest}"
            fi
            continue
        fi
        if (( in_call )); then
            for (( i = 0; i < ${#line}; i++ )); do
                c="${line:i:1}"
                call+="${c}"
                if [[ "${c}" == "(" ]]; then
                    depth=$(( depth + 1 ))
                fi
                if [[ "${c}" == ")" ]]; then
                    depth=$(( depth - 1 ))
                    if (( depth == 0 )); then
                        in_call=0
                        if [[ "${call}" =~ ${re_dims} ]]; then
                            return 0
                        fi
                        break
                    fi
                fi
            done
        fi
    done <<< "${text}"
    return 1
}

_es_html_pass_max() {
    local text="$1" line buf s m v in_inp=0 in_sel=0 mx=0
    local re_input='<input[^>]*id="img_ai_edit_passes"'
    local re_max='max="([0-9]+)"'
    local re_option='<option[^>]*value="([0-9]+)"'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re_input} ]]; then
            in_inp=1
            buf="${line}"
            if [[ "${buf}" =~ ${re_max} ]]; then
                v=$(( 10#${BASH_REMATCH[1]} ))
                if (( v > mx )); then mx=${v}; fi
                in_inp=0
            elif [[ "${line}" == *">"* ]]; then
                in_inp=0
            fi
            continue
        fi
        if (( in_inp )); then
            buf+=" ${line}"
            if [[ "${buf}" =~ ${re_max} ]]; then
                v=$(( 10#${BASH_REMATCH[1]} ))
                if (( v > mx )); then mx=${v}; fi
                in_inp=0
            elif [[ "${line}" == *">"* ]]; then
                in_inp=0
            fi
            continue
        fi
        if [[ "${line}" == *'id="img_ai_edit_passes"'* ]]; then
            in_sel=1
        fi
        if (( in_sel )); then
            s="${line}"
            while [[ "${s}" =~ ${re_option} ]]; do
                m="${BASH_REMATCH[0]}"
                v=$(( 10#${BASH_REMATCH[1]} ))
                if (( v > mx )); then mx=${v}; fi
                s="${s#*"${m}"}"
            done
            if [[ "${line}" == *"</select>"* ]]; then
                in_sel=0
            fi
        fi
    done <<< "${text}"
    printf '%s\n' "${mx}"
}

_es_js_pass_max() {
    local text="$1" line v mx=0
    local re_line='maxPasses[[:blank:]]*='
    local re_min='Math\.min\([[:blank:]]*([0-9]+)'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re_line} ]]; then
            if [[ "${line}" =~ ${re_min} ]]; then
                v=$(( 10#${BASH_REMATCH[1]} ))
                if (( v > mx )); then mx=${v}; fi
            fi
        fi
    done <<< "${text}"
    printf '%s\n' "${mx}"
}

_es_srv_pass_max() {
    local text="$1" line v mx=0
    local re_line='max_passes[[:blank:]]*=[[:blank:]]*clamp_int\('
    local re_clamp=',[[:blank:]]*1,[[:blank:]]*([0-9]+)[[:blank:]]*\)'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re_line} ]]; then
            if [[ "${line}" =~ ${re_clamp} ]]; then
                v=$(( 10#${BASH_REMATCH[1]} ))
                if (( v > mx )); then mx=${v}; fi
            fi
        fi
    done <<< "${text}"
    printf '%s\n' "${mx}"
}

_es_review_edit_block() {
    local text="$1" line buf="" f=0 ln=0
    local re_start='satisfied[[:blank:]]*:=[[:blank:]]*if[[:blank:]]+rev\.pass_index'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! f )) && [[ "${line}" =~ ${re_start} ]]; then
            f=1
        fi
        if (( f )); then
            buf+=" ${line}"
            if [[ "${line}" == *'review_fields'* ]]; then
                printf '%s\n' "${buf}"
                return 0
            fi
            ln=$(( ln + 1 ))
            if (( ln > 20 )); then
                printf '%s\n' "${buf}"
                return 0
            fi
        fi
    done <<< "${text}"
    return 0
}

_es_has_textarea_rows4() {
    local text="$1" line buf in_ta=0 v
    local re_open='<textarea([[:blank:]]|>|$)'
    local re_rows='rows="([0-9]+)"'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re_open} ]]; then
            in_ta=1
            buf="${line}"
            if [[ "${line}" == *">"* ]]; then
                in_ta=0
                if [[ "${buf}" == *'id="img_ai_edit_input"'* ]]; then
                    if [[ "${buf}" =~ ${re_rows} ]]; then
                        v=$(( 10#${BASH_REMATCH[1]} ))
                        if (( v >= 4 )); then
                            return 0
                        fi
                    fi
                fi
            fi
            continue
        fi
        if (( in_ta )); then
            buf+=" ${line}"
            if [[ "${line}" == *">"* ]]; then
                in_ta=0
                if [[ "${buf}" == *'id="img_ai_edit_input"'* ]]; then
                    if [[ "${buf}" =~ ${re_rows} ]]; then
                        v=$(( 10#${BASH_REMATCH[1]} ))
                        if (( v >= 4 )); then
                            return 0
                        fi
                    fi
                fi
            fi
        fi
    done <<< "${text}"
    return 1
}

_es_prompt_assist_windows() {
    local text="$1" line nr=0 cnt=0 k start
    local -a ring=()
    while IFS= read -r line || [[ -n "${line}" ]]; do
        nr=$(( nr + 1 ))
        ring[$(( nr % 46 ))]="${line}"
        if [[ "${line}" =~ /v1/image/prompt-assist[^/] ]]; then
            if (( nr > 45 )); then
                start=$(( nr - 45 ))
            else
                start=1
            fi
            for (( k = start; k < nr; k++ )); do
                printf '%s\n' "${ring[$(( k % 46 ))]}"
            done
            cnt=46
        fi
        if (( cnt > 0 )); then
            printf '%s\n' "${line}"
            cnt=$(( cnt - 1 ))
        fi
    done <<< "${text}"
}

_es_has_vision_label_before_url() {
    local text="$1" line lbl=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *'Image ${img_num} ('* ]]; then
            lbl=1
        fi
        if (( lbl )) && [[ "${line}" == *'image_url'* ]]; then
            return 0
        fi
    done <<< "${text}"
    return 1
}

# Strip // and /* */ comments while preserving quoted string literals.
strip_c_comments() {
    local file="$1" line out ch n i pre rest idx
    local in_block=0 in_sq=0 in_dq=0 in_bt=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        n=${#line}
        out=""
        i=0
        while (( i < n )); do
            if (( in_block )); then
                rest="${line:i}"
                if [[ "${rest}" == *"*/"* ]]; then
                    pre="${rest%%"*/"*}"
                    i=$(( i + ${#pre} + 2 ))
                    in_block=0
                else
                    i=${n}
                fi
                continue
            fi
            if (( in_sq )); then
                _es_locate_first "${line:i}" '\' "'"
                idx=${_ES_FOUND_INDEX}
                if (( idx >= n - i )); then
                    out+="${line:i}"
                    i=${n}
                    continue
                fi
                out+="${line:i:idx}"
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        out+="${ch}${line:i+1:1}"
                        i=$(( i + 2 ))
                    else
                        out+="${ch}"
                        i=$(( i + 1 ))
                    fi
                else
                    out+="${ch}"
                    in_sq=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            if (( in_dq )); then
                _es_locate_first "${line:i}" '\' '"'
                idx=${_ES_FOUND_INDEX}
                if (( idx >= n - i )); then
                    out+="${line:i}"
                    i=${n}
                    continue
                fi
                out+="${line:i:idx}"
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        out+="${ch}${line:i+1:1}"
                        i=$(( i + 2 ))
                    else
                        out+="${ch}"
                        i=$(( i + 1 ))
                    fi
                else
                    out+="${ch}"
                    in_dq=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            if (( in_bt )); then
                _es_locate_first "${line:i}" '\' '`'
                idx=${_ES_FOUND_INDEX}
                if (( idx >= n - i )); then
                    out+="${line:i}"
                    i=${n}
                    continue
                fi
                out+="${line:i:idx}"
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        out+="${ch}${line:i+1:1}"
                        i=$(( i + 2 ))
                    else
                        out+="${ch}"
                        i=$(( i + 1 ))
                    fi
                else
                    out+="${ch}"
                    in_bt=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            _es_locate_first "${line:i}" '/' "'" '"' '`'
            idx=${_ES_FOUND_INDEX}
            if (( idx >= n - i )); then
                out+="${line:i}"
                i=${n}
                continue
            fi
            out+="${line:i:idx}"
            i=$(( i + idx ))
            ch="${line:i:1}"
            case "${ch}" in
                "'") out+="${ch}"; in_sq=1; i=$(( i + 1 )) ;;
                '"') out+="${ch}"; in_dq=1; i=$(( i + 1 )) ;;
                '`') out+="${ch}"; in_bt=1; i=$(( i + 1 )) ;;
                '/')
                    if (( i + 1 < n )) && [[ "${line:i+1:1}" == '/' ]]; then
                        i=${n}
                        break
                    elif (( i + 1 < n )) && [[ "${line:i+1:1}" == '*' ]]; then
                        in_block=1
                        i=$(( i + 2 ))
                    else
                        out+="${ch}"
                        i=$(( i + 1 ))
                    fi
                    ;;
            esac
        done
        printf '%s\n' "${out}"
    done < "${file}"
}

# Strip HTML <!-- ... --> comments.
strip_html_comments() {
    local file="$1" line out in_cmt=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        out=""
        while [[ -n "${line}" ]]; do
            if (( in_cmt )); then
                if [[ "${line}" == *"-->"* ]]; then
                    line="${line#*"-->"}"
                    in_cmt=0
                else
                    line=""
                fi
            else
                if [[ "${line}" == *"<!--"* ]]; then
                    out+="${line%%"<!--"*}"
                    line="${line#*"<!--"}"
                    in_cmt=1
                else
                    out+="${line}"
                    line=""
                fi
            fi
        done
        printf '%s\n' "${out}"
    done < "${file}"
}

# Strip shell # comments (ignoring # inside quotes or words).
strip_sh_comments() {
    local file="$1" line out ch n i idx len prev pre rest
    local in_sq in_dq
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        n=${#line}
        out=""
        i=0
        in_sq=0
        in_dq=0
        while (( i < n )); do
            if (( in_sq )); then
                rest="${line:i}"
                if [[ "${rest}" == *"'"* ]]; then
                    pre="${rest%%"'"*}"
                    out+="${pre}'"
                    i=$(( i + ${#pre} + 1 ))
                    in_sq=0
                else
                    out+="${rest}"
                    i=${n}
                fi
                continue
            fi
            if (( in_dq )); then
                _es_locate_first "${line:i}" '\' '"'
                idx=${_ES_FOUND_INDEX}
                len=$(( n - i ))
                if (( idx >= len )); then
                    out+="${line:i}"
                    i=${n}
                    continue
                fi
                out+="${line:i:idx}"
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        out+="${ch}${line:i+1:1}"
                        i=$(( i + 2 ))
                    else
                        out+="${ch}"
                        i=$(( i + 1 ))
                    fi
                else
                    out+="${ch}"
                    in_dq=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            _es_locate_first "${line:i}" "'" '"' '#'
            idx=${_ES_FOUND_INDEX}
            len=$(( n - i ))
            if (( idx >= len )); then
                out+="${line:i}"
                i=${n}
                continue
            fi
            out+="${line:i:idx}"
            i=$(( i + idx ))
            ch="${line:i:1}"
            case "${ch}" in
                "'")
                    in_sq=1
                    out+="${ch}"
                    i=$(( i + 1 ))
                    ;;
                '"')
                    in_dq=1
                    out+="${ch}"
                    i=$(( i + 1 ))
                    ;;
                '#')
                    prev=""
                    if (( i > 0 )); then
                        prev="${line:i-1:1}"
                    fi
                    if (( i == 0 )) || [[ "${prev}" == " " || "${prev}" == $'\t' || "${prev}" == ";" ]]; then
                        i=${n}
                        break
                    fi
                    out+="${ch}"
                    i=$(( i + 1 ))
                    ;;
            esac
        done
        printf '%s\n' "${out}"
    done < "${file}"
}

# Extract the brace-delimited body of a named function from comment-stripped source text.
extract_fn_body() {
    local target="$1" line ch n i idx len depth=0 opened=0 started=0 found=0
    local in_sq=0 in_dq=0 in_bt=0
    local pat1='(^|[^A-Za-z0-9_])(fn|function)[[:blank:]]+(\([^)]*\)[[:blank:]]+)?'
    local pat="${pat1}${target}[[:blank:]]*\("
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! started )); then
            if [[ ! "${line}" =~ ${pat} ]]; then
                continue
            fi
            started=1
        fi
        n=${#line}
        i=0
        while (( i < n )); do
            if (( in_sq )); then
                _es_locate_first "${line:i}" '\' "'"
                idx=${_ES_FOUND_INDEX}
                len=$(( n - i ))
                if (( idx >= len )); then
                    i=${n}
                    continue
                fi
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        i=$(( i + 2 ))
                    else
                        i=$(( i + 1 ))
                    fi
                else
                    in_sq=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            if (( in_dq )); then
                _es_locate_first "${line:i}" '\' '"'
                idx=${_ES_FOUND_INDEX}
                len=$(( n - i ))
                if (( idx >= len )); then
                    i=${n}
                    continue
                fi
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        i=$(( i + 2 ))
                    else
                        i=$(( i + 1 ))
                    fi
                else
                    in_dq=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            if (( in_bt )); then
                _es_locate_first "${line:i}" '\' '`'
                idx=${_ES_FOUND_INDEX}
                len=$(( n - i ))
                if (( idx >= len )); then
                    i=${n}
                    continue
                fi
                i=$(( i + idx ))
                ch="${line:i:1}"
                if [[ "${ch}" == '\' ]]; then
                    if (( i + 1 < n )); then
                        i=$(( i + 2 ))
                    else
                        i=$(( i + 1 ))
                    fi
                else
                    in_bt=0
                    i=$(( i + 1 ))
                fi
                continue
            fi
            _es_locate_first "${line:i}" "'" '"' '`' '{' '}'
            idx=${_ES_FOUND_INDEX}
            len=$(( n - i ))
            if (( idx >= len )); then
                i=${n}
                continue
            fi
            i=$(( i + idx ))
            ch="${line:i:1}"
            case "${ch}" in
                "'") in_sq=1 ;;
                '"') in_dq=1 ;;
                '`') in_bt=1 ;;
                '{') depth=$(( depth + 1 )); opened=1 ;;
                '}') if (( opened )); then depth=$(( depth - 1 )); fi ;;
            esac
            i=$(( i + 1 ))
        done
        printf '%s\n' "${line}"
        if (( opened && depth == 0 )); then
            found=1
            break
        fi
    done
    if (( found )); then
        return 0
    fi
    return 1
}

# Check A: arena_bounded_reusable_chunks
check_arena_bounded_reusable_chunks() {
    local repo="$1" helper="$1/src/diffusion/gpu_pipeline_multi_helpers.v" qwen="$1/src/diffusion/gpu_qwen_dit.v" failed=0
    local helper_clean="" reset_body="" cap_body="" qwen_clean="" kv_fn="" kv_body=""
    [[ -f "${helper}" ]] || { echo "FAIL [arena_bounded_reusable_chunks] missing ${helper}" >&2; return 1; }
    helper_clean="$(strip_c_comments "${helper}")"
    if ! _es_contains_ere "${helper_clean}" 'struct[[:space:]]+GpuArenaBlock' \
        || ! _es_contains_ere "${helper_clean}" 'blocks[[:space:]]+\[\]GpuArenaBlock'; then
        echo "FAIL [arena_bounded_reusable_chunks] missing struct GpuArenaBlock / blocks []GpuArenaBlock" >&2
        failed=1
    fi
    if ! reset_body="$(extract_fn_body "reset" <<< "${helper_clean}")" || ! _es_contains_ere "${reset_body}" 'cur_idx[[:space:]]*=[[:space:]]*0'; then
        echo "FAIL [arena_bounded_reusable_chunks] reset() must rewind cur_idx = 0" >&2
        failed=1
    fi
    if ! cap_body="$(extract_fn_body "gpu_buf_scope_next_chunk_cap" <<< "${helper_clean}")" \
        || ! _es_contains_word "${cap_body}" 'gpu_buf_arena_max_chunk'; then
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
            elif _es_contains_ere "${kv_body}" '(\*|checked_mul_u64\([^)]*,)[[:space:]]*(u64\()?cfg\.num_layers\)|cfg\.num_layers\)?[[:space:]]*\*'; then
                echo "FAIL [arena_bounded_reusable_chunks] ${kv_fn} must not multiply slab size by cfg.num_layers" >&2
                failed=1
            fi
        done
    fi
    [[ -d "${repo}/src/diffusion" ]] || { echo "FAIL [arena_bounded_reusable_chunks] missing ${repo}/src/diffusion" >&2; return 1; }
    local test_files=() has_sim20=0 tf="" tf_clean="" gpu_tests=() has_real_cuda_test=0 gt=""
    mapfile -t test_files < <(_es_list_files_ordered "${repo}/src/diffusion" '*_test.v')
    for tf in "${test_files[@]}"; do
        tf_clean="$(strip_c_comments "${tf}")"
        if _es_has_sim_multistep_ge20 "${tf_clean}"; then
            has_sim20=1
            break
        fi
    done
    [[ "${has_sim20}" -eq 1 ]] || { echo "FAIL [arena_bounded_reusable_chunks] lacks >=20-step gpu_buf_scope_sim_multistep test" >&2; failed=1; }
    mapfile -t gpu_tests < <(_es_list_files_ordered "${repo}/src/diffusion" '*_gpu_test.v')
    for gt in "${gpu_tests[@]}"; do
        tf_clean="$(strip_c_comments "${gt}")"
        if _es_contains_word "${tf_clean}" 'test_gpu_buf_scope_multistep_real_cuda'; then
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
        mapfile -t srv_files < <(_es_list_files_ordered "${repo}/src/server" 'image_prompt_assist*.v' '*_test.v')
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
        if ! _es_contains_word "${srv_clean}" "${tok}"; then
            echo "FAIL [preproc_readiness_contract] server image_prompt_assist*.v missing '${tok}'" >&2
            failed=1
        fi
    done
    if srv_exempt="$(extract_fn_body "controlnet_required_neural_preproc" <<< "${srv_clean}")"; then
        for tok in union fun promax; do
            if ! _es_contains_word "${srv_exempt}" "${tok}"; then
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
        if ! _es_contains_word "${js_clean}" "${tok}"; then
            echo "FAIL [preproc_readiness_contract] web/admin.js missing '${tok}'" >&2
            failed=1
        fi
    done
    if js_exempt="$(extract_fn_body "imgStudioCnImpliedPreproc" <<< "${js_clean}")"; then
        if _es_contains_ere "${js_exempt}" 'imgStudioIsUniversalCn[[:space:]]*\('; then
            if js_exempt="$(extract_fn_body "imgStudioIsUniversalCn" <<< "${js_clean}")"; then :; fi
        fi
        for tok in union fun promax; do
            if ! _es_contains_word "${js_exempt}" "${tok}"; then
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
    if _es_contains_ere "${plan_clean}" "\{[[:space:]]*['\"](latent_nothing|cfg_rescale)['\"]"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead enum in match output arm" >&2
        failed=1
    fi
    if _es_contains_ere "${plan_clean}" "(return|:=|=|<<)[[:space:]]*['\"](latent_nothing|cfg_rescale)['\"]"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v returns or assigns dead enum 'latent_nothing'/'cfg_rescale'" >&2
        failed=1
    fi
    if _es_contains_ere "${plan_clean}" "['\"](latent_nothing|cfg_rescale)['\"][^\{\}]*\{[[:space:]]*(raw|raw_fill|g|gm)[[:space:]]*\}" ; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v passes through dead enum 'latent_nothing'/'cfg_rescale'" >&2
        failed=1
    fi
    if _es_contains_ere "${plan_clean}" '"inpaint_fill"[[:space:]]*:[[:space:]]*"latent_nothing"'; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead \"inpaint_fill\":\"latent_nothing\"" >&2
        failed=1
    fi
    if _es_contains_ere "${plan_clean}" '"guidance_mode"[[:space:]]*:[[:space:]]*"(standard|cfg_rescale)"'; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead \"guidance_mode\":\"standard\"/\"cfg_rescale\"" >&2
        failed=1
    fi
    if ! _es_contains_ere "${plan_clean}" "['\"]fill_blur['\"]"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing 'fill_blur'" >&2
        failed=1
    fi
    if ! _es_contains_ere "${plan_clean}" "['\"]nag['\"]"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing 'nag'" >&2
        failed=1
    fi
    if ! _es_contains_fixed "${html_clean}" '<option value="fill_blur">'; then
        echo "FAIL [cross_surface_enum_parity] web/admin.html missing <option value=\"fill_blur\">" >&2
        failed=1
    fi
    if ! _es_contains_fixed "${html_clean}" '<option value="nag">'; then
        echo "FAIL [cross_surface_enum_parity] web/admin.html missing <option value=\"nag\">" >&2
        failed=1
    fi
    if ! _es_feather_clamp_ok "${plan_clean}"; then
        echo "FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing feather clamp to 32 (, 0, 32)" >&2
        failed=1
    fi
    norm_gm="$(_es_extract_norm_guidance "${js_clean}")"
    if [[ -z "${norm_gm}" ]] || ! _es_contains_word "${norm_gm}" 'cfg_rescale' || ! _es_contains_word "${norm_gm}" 'cfg_zero'; then
        echo "FAIL [cross_surface_enum_parity] web/admin.js normGuidanceMode must map cfg_rescale and cfg_zero" >&2
        failed=1
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [cross_surface_enum_parity]"
}

_es_join_sh_continuations() {
    local line="" buf=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *'\' ]]; then
            buf+="${line%\\} "
        else
            printf '%s%s\n' "${buf}" "${line}"
            buf=""
        fi
    done
    if [[ -n "${buf}" ]]; then
        printf '%s\n' "${buf}"
    fi
}

# Check D: local_cuda_test_enforced
check_local_cuda_test_enforced() {
    local fv="$1/scripts/fast_verify.sh" fv_helpers="$1/scripts/lib/fast_verify_helpers.sh" failed=0 fv_clean=""
    [[ -f "${fv}" ]] || { echo "FAIL [local_cuda_test_enforced] missing ${fv}" >&2; return 1; }
    fv_clean="$(strip_sh_comments "${fv}")"
    if [[ -f "${fv_helpers}" ]]; then
        fv_clean+=$'\n'"$(strip_sh_comments "${fv_helpers}")"
    fi
    fv_clean="$(_es_join_sh_continuations <<< "${fv_clean}")"
    _es_contains_ere "${fv_clean}" 'LD_PRELOAD=.*-d[[:space:]]+cuda|-d[[:space:]]+cuda.*LD_PRELOAD=' \
        || { echo "FAIL [local_cuda_test_enforced] fast_verify.sh missing active line with LD_PRELOAD and '-d cuda'" >&2; failed=1; }
    _es_contains_fixed "${fv_clean}" 'refusing silent CPU fallback' \
        || { echo "FAIL [local_cuda_test_enforced] fast_verify.sh missing fail-closed missing-local-CUDA-lib guard" >&2; failed=1; }
    _es_contains_fixed "${fv_clean}" 'nvidia-smi' \
        || { echo "FAIL [local_cuda_test_enforced] fast_verify.sh missing nvidia-smi local GPU detection" >&2; failed=1; }
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [local_cuda_test_enforced]"
}

# Check E: sd15_real_head_dim_gpu_parity
check_sd15_real_head_dim_gpu_parity() {
    local repo="$1" fv="$1/scripts/fast_verify.sh" fv_clean="" req_block=""
    [[ -f "${fv}" ]] || { echo "FAIL [sd15_real_head_dim_gpu_parity] missing ${fv}" >&2; return 1; }
    fv_clean="$(strip_sh_comments "${fv}")"
    req_block="$(_es_extract_required_tests "${fv_clean}")"
    [[ -n "${req_block}" ]] || { echo "FAIL [sd15_real_head_dim_gpu_parity] required_tests array missing in ${fv}" >&2; return 1; }
    [[ -d "${repo}/src/diffusion" ]] || { echo "FAIL [sd15_real_head_dim_gpu_parity] missing ${repo}/src/diffusion" >&2; return 1; }
    local gpu_tests=() gt="" rel="" gt_clean="" matched=0
    mapfile -t gpu_tests < <(_es_list_files_ordered "${repo}/src/diffusion" '*_gpu_test.v')
    for gt in "${gpu_tests[@]}"; do
        rel="src/diffusion/$(basename "${gt}")"
        _es_contains_fixed "${req_block}" "\"${rel}\"" || continue
        gt_clean="$(strip_c_comments "${gt}")"
        _es_contains_ere "${gt_clean}" '^fn[[:space:]]+test_[A-Za-z0-9_]+[[:space:]]*\(' || continue
        if _es_contains_ere "${gt_clean}" '(^|[^[:alnum:]_])sd15_unet_config\('; then
            matched=1
            break
        fi
        if _es_contains_ere "${gt_clean}" 'num_attention_heads[[:space:]]*:[[:space:]]*8([^0-9]|$)' \
            && _es_contains_ere "${gt_clean}" '(^|[^[:alnum:]_])(40|80|160)($|[^[:alnum:]_])'; then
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
    if ! _es_contains_fixed "${edit_body}" 'compute_inpaint_crop_box_aligned'; then
        echo "FAIL [inpaint_full_res_target_dims] edit() missing compute_inpaint_crop_box_aligned" >&2
        return 1
    fi
    if ! _es_contains_fixed "${edit_body}" 'paste_feathered_crop'; then
        echo "FAIL [inpaint_full_res_target_dims] edit() missing paste_feathered_crop" >&2
        failed=1
    fi
    pre_crop="$(_es_extract_pre_crop "${edit_body}")"
    if ! _es_has_target_dim_call "${pre_crop}"; then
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
    html_max="$(_es_html_pass_max "${html_clean}")"
    if [[ "${html_max}" -lt 20 ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] web/admin.html img_ai_edit_passes max=${html_max} (< 20)" >&2
        failed=1
    fi
    js_max="$(_es_js_pass_max "${js_clean}")"
    if [[ "${js_max}" -lt 20 ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] web/admin.js maxPasses clamp=${js_max} (< 20)" >&2
        failed=1
    fi
    srv_max="$(_es_srv_pass_max "${srv_clean}")"
    if [[ "${srv_max}" -lt 20 ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v max_passes clamp=${srv_max} (< 20)" >&2
        failed=1
    fi
    rev_block="$(_es_review_edit_block "${srv_clean}")"
    if [[ -z "${rev_block}" ]]; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v missing review_edit satisfied block" >&2
        failed=1
    elif _es_contains_ere "${rev_block}" 'else[[:space:]]*\{[[:space:]]*true[[:space:]]*\}' \
        || ! _es_contains_word "${rev_block}" 'false'; then
        echo "FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v review_edit must not default satisfied to true when passes remain" >&2
        failed=1
    fi
    if _es_contains_ere "${js_clean}" 'imgStudioCanvasRev[[:space:]]*===?[[:space:]]*imgStudioLastAiEditCanvasRev'; then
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
            if body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${plan_clean}")"; then :; fi
        fi
    fi
    if [[ -z "${body_fn}" ]]; then
        echo "FAIL [prompt_assist_no_thinking_truncation] build_prompt_assist_upstream_body_ex not found in ${srv} or ${plan}" >&2
        failed=1
    else
        if ! _es_contains_ere "${body_fn}" '"reasoning_effort"[[:space:]]*:[[:space:]]*"none"'; then
            echo "FAIL [prompt_assist_no_thinking_truncation] missing \"reasoning_effort\":\"none\" in build_prompt_assist_upstream_body_ex" >&2
            failed=1
        fi
        if _es_contains_fixed "${body_fn}" '"response_format"'; then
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
        if ! _es_contains_ere "${check_fn}" 'trim_space\(\)\.len[[:space:]]*==[[:space:]]*0' \
            || ! _es_contains_fixed "${check_fn}" 'return error('; then
            echo "FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks fail-closed empty content check" >&2
            failed=1
        fi
        if ! _es_contains_ere "${check_fn}" "finish_reason[[:space:]]*==[[:space:]]*'length'"; then
            echo "FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks finish_reason == 'length' check" >&2
            failed=1
        fi
        if ! _es_contains_word "${check_fn}" 'reasoning_content'; then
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
    if ! _es_has_textarea_rows4 "${html_clean}"; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] web/admin.html must define <textarea id=\"img_ai_edit_input\" rows>=4> (not <input>)" >&2
        failed=1
    fi
    for req_id in img_ai_edit_chat_log img_ai_edit_chat_reset_btn img_ai_edit_refine_prev; do
        if ! _es_contains_fixed "${html_clean}" "id=\"${req_id}\""; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] web/admin.html missing id=\"${req_id}\"" >&2
            failed=1
        fi
    done
    pa_windows="$(_es_prompt_assist_windows "${js_clean}")"
    if ! _es_contains_word "${pa_windows}" 'chat_history' || ! _es_contains_word "${pa_windows}" 'user_feedback'; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] web/admin.js /v1/image/prompt-assist payload must include chat_history and user_feedback" >&2
        failed=1
    fi
    if ! hdl_fn="$(extract_fn_body "handle_image_prompt_assist" <<< "${srv_clean}")"; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist not found in ${srv}" >&2
        failed=1
    else
        if ! _es_contains_ere "${hdl_fn}" "normalize_prompt_assist_chat_history|m\[['\"]chat_history['\"]\]"; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist must parse chat_history" >&2
            failed=1
        fi
        if ! _es_contains_ere "${hdl_fn}" "m\[['\"]user_feedback['\"]\]"; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist must parse user_feedback" >&2
            failed=1
        fi
    fi
    if ! body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${srv_clean}")"; then
        if [[ -f "${plan}" ]]; then
            plan_clean="$(strip_c_comments "${plan}")"
            if body_fn="$(extract_fn_body "build_prompt_assist_upstream_body_ex" <<< "${plan_clean}")"; then :; fi
        fi
    fi
    if [[ -z "${body_fn}" ]]; then
        echo "FAIL [ai_edit_chat_and_textarea_contract] build_prompt_assist_upstream_body_ex not found in ${srv} or ${plan}" >&2
        failed=1
    else
        if ! _es_contains_fixed "${body_fn}" 'rev.chat_history' || ! _es_contains_fixed "${body_fn}" 'rev.user_feedback'; then
            echo "FAIL [ai_edit_chat_and_textarea_contract] build_prompt_assist_upstream_body_ex must thread rev.chat_history and rev.user_feedback" >&2
            failed=1
        fi
    fi
    [[ "${failed}" -eq 0 ]] || return 1
    echo "PASS [ai_edit_chat_and_textarea_contract]"
}

source "${SCRIPT_DIR}/escape_rca_gates_part2.sh"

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

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
run_all_checks "${REPO_ROOT}" || exit $?
