#!/usr/bin/env bash
# Scope: Gate 26 — Solution hardening gates covering CUDA ISA & occupancy safety (26a),
# security/auth/SSRF/injection/path-traversal guards (26b), zero synthetic fallback /
# swallowed step errors / prod media stubs (26c), and REV-PERF-1..3 perf/concurrency
# guards (26d: loop stream sync, <<<...,1>>> launches, barrier disk I/O, unbounded spawn).
# Works both sourced by scripts/check_gpu_contracts.sh and executed standalone
# with --repo <dir> or --self-test. Pure bash builtins (zero dynamic interpreters).

_G26_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_G26_REPO_ROOT="$(cd "${_G26_DIR}/../../.." && pwd)"
# shellcheck source=../../lib/gate_helpers/solution_hardening_gates_lib.sh
source "${_G26_REPO_ROOT}/scripts/lib/gate_helpers/solution_hardening_gates_lib.sh"


_g26_scan_26c_step() {
    local root="$1" fpath="$2"
    local fails=0 rel="" raw_line raw trimmed code ln n_dry=0 i ctx
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local in_batch_if=0 batch_if_depth=0 in_batch_else=0 batch_else_depth=0 batch_else_ln=0 batch_else_body=""
    local in_bf_guard=0 bf_guard_depth=0 bf_guard_body="" bf_guard_ok=0
    local prev_code="" prev2_code=""
    local first_record=0
    local -a dry_ln=() dry_txt=() dry_prev=() dry_prev2=() dry_bf_ok=()
    local depth=0 o_b c_b
    local re_blank='^[[:blank:]]*$'
    local re_batch_if='if[[:blank:]]+batch_outs[[:blank:]]*:=[[:blank:]]*batch_fn[[:blank:]]*\('
    local re_batch_else='\}[[:blank:]]*else[[:blank:]]*\{'
    local re_dry='dry_run_verify[[:blank:]]*\('
    local re_bf_guard='else[[:blank:]]+if[[:blank:]]+s\.forward_batch_fn[[:blank:]]*!=[[:blank:]]*none[[:blank:]]*\{'
    local re_bf_body='(fault_job|continue|return)'
    local re_batch_faulted='batch_faulted[[:blank:]]*=[[:blank:]]*true'
    local re_ctx_none='forward_batch_fn[[:blank:]]*==[[:blank:]]*none'
    local re_ctx_else='else[[:blank:]]*\{'
    if [[ ! -r "${fpath}" ]]; then
        printf '    %s:0: [unreadable input]\n' "${fpath}"
        return 1
    fi
    first_record=1
    while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
        if (( first_record == 1 )); then
            _G26_IN_BLOCK=0
            _G26_IN_SQ=0
            _G26_IN_DQ=0
            depth=0
            in_batch_if=0
            batch_if_depth=0
            in_batch_else=0
            batch_else_depth=0
            batch_else_ln=0
            batch_else_body=""
            in_bf_guard=0
            bf_guard_depth=0
            bf_guard_body=""
            bf_guard_ok=0
            _g26_rel_path "${root}" "${fpath}"
            rel="${_G26_REL_OUT}"
            ln=0
            first_record=0
        fi
        ln=$((ln + 1))
        raw="${raw_line%$'\r'}"
        _g26_trim "${raw}"
        trimmed="${_G26_TRIM_OUT}"
        _g26_strip_code "${raw}" 1
        code="${_G26_STRIP_OUT}"
        if [[ "${code}" =~ $re_blank ]]; then
            continue
        fi
        if [[ "${code}" =~ $re_batch_if ]]; then
            in_batch_if=1
            batch_if_depth=${depth}
        fi
        if [[ "${in_batch_if}" -eq 1 && "${depth}" -eq $((batch_if_depth + 1)) && "${code}" =~ $re_batch_else ]]; then
            in_batch_if=0
            in_batch_else=1
            batch_else_depth=${batch_if_depth}
            batch_else_ln=${ln}
            batch_else_body=""
        fi
        if (( in_batch_else == 1 )); then
            batch_else_body+=$'\n'"${code}"
            if [[ "${code}" =~ $re_dry ]]; then
                printf '    %s:%d: [dry_run_verify( inside forward_batch_fn error-fallback path] %s\n' "${rel}" "${ln}" "${trimmed}"
                fails=$((fails + 1))
            fi
        fi
        if [[ "${code}" =~ $re_bf_guard ]]; then
            in_bf_guard=1
            bf_guard_depth=${depth}
            bf_guard_body=""
            bf_guard_ok=0
        elif (( in_bf_guard == 1 )); then
            bf_guard_body+=$'\n'"${code}"
        fi
        if [[ "${code}" =~ $re_dry ]]; then
            n_dry=$((n_dry + 1))
            dry_ln[$n_dry]=${ln}
            dry_txt[$n_dry]="${trimmed}"
            dry_prev[$n_dry]="${prev_code}"
            dry_prev2[$n_dry]="${prev2_code}"
            dry_bf_ok[$n_dry]=${bf_guard_ok}
            bf_guard_ok=0
        fi
        _g26_count_char "${code}" '{'
        o_b="${_G26_COUNT_OUT}"
        _g26_count_char "${code}" '}'
        c_b="${_G26_COUNT_OUT}"
        depth=$((depth + o_b - c_b))
        if (( in_batch_else == 1 && depth <= batch_else_depth )); then
            if [[ ! "${batch_else_body}" =~ $re_batch_faulted ]]; then
                printf '    %s:%d: [forward_batch_fn error branch does not set batch_faulted = true; live requests can fall through to dry_run_verify()]\n' "${rel}" "${batch_else_ln}"
                fails=$((fails + 1))
            fi
            in_batch_else=0
        fi
        if (( in_bf_guard == 1 )) && [[ "${code}" =~ $re_batch_else ]]; then
            if [[ "${bf_guard_body}" =~ $re_bf_body ]]; then
                bf_guard_ok=1
            fi
            in_bf_guard=0
        elif (( in_bf_guard == 1 && depth < bf_guard_depth )); then
            in_bf_guard=0
        fi
        prev2_code="${prev_code}"
        prev_code="${code}"
        if (( depth <= 0 )); then
            depth=0
        fi
    done < "${fpath}"
    for ((i = 1; i <= n_dry; i++)); do
        ctx="${dry_prev2[$i]}"$'\n'"${dry_prev[$i]}"
        if [[ "${dry_bf_ok[$i]:-0}" -eq 0 ]]; then
            if [[ ! "${ctx}" =~ $re_ctx_none ]] && [[ "${ctx}" =~ $re_ctx_else ]]; then
                printf '    %s:%d: [dry_run_verify( reached without forward_batch_fn == none guard] %s\n' "${rel}" "${dry_ln[$i]}" "${dry_txt[$i]}"
                fails=$((fails + 1))
            fi
        fi
    done
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_scan_26c_loop() {
    local root="$1" fpath="$2"
    local fails=0 rel="" raw_line raw trimmed code ln
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local first_record=0
    local re_blank='^[[:blank:]]*$'
    local re_swallow='step_batch_with_cfg[[:blank:]]*\(.*or[[:blank:]]*\{[[:blank:]]*(\[\][[:blank:]]*StepOutput[[:blank:]]*\{[[:blank:]]*\})?[[:blank:]]*\}'
    if [[ ! -r "${fpath}" ]]; then
        printf '    %s:0: [unreadable input]\n' "${fpath}"
        return 1
    fi
    first_record=1
    while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
        if (( first_record == 1 )); then
            _G26_IN_BLOCK=0
            _g26_rel_path "${root}" "${fpath}"
            rel="${_G26_REL_OUT}"
            ln=0
            first_record=0
        fi
        ln=$((ln + 1))
        raw="${raw_line%$'\r'}"
        _g26_trim "${raw}"
        trimmed="${_G26_TRIM_OUT}"
        _g26_strip_code "${raw}" 0
        code="${_G26_STRIP_OUT}"
        if [[ "${code}" =~ $re_blank ]]; then
            continue
        fi
        if [[ "${code}" =~ $re_swallow ]]; then
            printf '    %s:%d: [swallowed step_batch_with_cfg error] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
    done < "${fpath}"
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_scan_26c_media() {
    local root="$1" fpath="$2"
    local fails=0 rel="" raw_line raw trimmed code ln fn_name="" sig depth=0 o_b c_b
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local first_record=0
    local re_blank='^[[:blank:]]*$'
    local re_fn='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+'
    local re_fn_sig='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+(.*)$'
    local re_receiver='^\([^)]*\)[[:blank:]]*(.*)$'
    local re_tts='math\.sin[[:blank:]]*\([[:blank:]]*2\.0[[:blank:]]*\*[[:blank:]]*math\.pi'
    local re_sha='sha256\.sum256[[:blank:]]*\('
    local re_toy='(dit_text_encode|dit_splitmix64|math\.tanh)[[:blank:]]*\('
    if [[ ! -r "${fpath}" ]]; then
        printf '    %s:0: [unreadable input]\n' "${fpath}"
        return 1
    fi
    first_record=1
    while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
        if (( first_record == 1 )); then
            _G26_IN_BLOCK=0
            depth=0
            fn_name=""
            _g26_rel_path "${root}" "${fpath}"
            rel="${_G26_REL_OUT}"
            ln=0
            first_record=0
        fi
        ln=$((ln + 1))
        raw="${raw_line%$'\r'}"
        _g26_trim "${raw}"
        trimmed="${_G26_TRIM_OUT}"
        _g26_strip_code "${raw}" 0
        code="${_G26_STRIP_OUT}"
        if [[ "${code}" =~ $re_blank ]]; then
            continue
        fi
        if (( depth == 0 )) && [[ "${code}" =~ $re_fn ]]; then
            sig="${code}"
            if [[ "${sig}" =~ $re_fn_sig ]]; then
                sig="${BASH_REMATCH[2]}"
            fi
            if [[ "${sig}" =~ $re_receiver ]]; then
                sig="${BASH_REMATCH[1]}"
            fi
            sig="${sig%%(*}"
            _g26_trim "${sig}"
            fn_name="${_G26_TRIM_OUT}"
        fi
        if [[ "${code}" == *"'[audio:"* ]]; then
            printf '    %s:%d: [placeholder audio ASR transcript stub] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
        if [[ "${fn_name}" == "synthesize_tts_lfm3_wav" && "${code}" =~ $re_tts ]]; then
            printf '    %s:%d: [sine-wave beep TTS stub in synthesize_tts_lfm3_wav] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
        if [[ "${fn_name}" == "dit_text_encode" && "${code}" =~ $re_sha ]]; then
            printf '    %s:%d: [toy SHA-256 text-encoder diffusion stub] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
        if [[ "${fn_name}" == "run_qwen_image_diffusion" && "${code}" =~ $re_toy ]]; then
            printf '    %s:%d: [toy SHA-256/splitmix64/tanh diffusion stub] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
        _g26_count_char "${code}" '{'
        o_b="${_G26_COUNT_OUT}"
        _g26_count_char "${code}" '}'
        c_b="${_G26_COUNT_OUT}"
        depth=$((depth + o_b - c_b))
        if (( depth <= 0 )); then
            depth=0
            fn_name=""
        fi
    done < "${fpath}"
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_load_base() {
    local spec="$1"
    local -n _g26_lb_arr="$2"
    local -a _g26_lb_parts=()
    local _g26_lb_entry _g26_lb_key _g26_lb_val
    IFS=',' read -r -a _g26_lb_parts <<< "${spec}"
    for _g26_lb_entry in "${_g26_lb_parts[@]}"; do
        if [[ -z "${_g26_lb_entry}" ]]; then
            continue
        fi
        if [[ "${_g26_lb_entry}" == *=* ]]; then
            _g26_lb_key="${_g26_lb_entry%%=*}"
            _g26_lb_val="${_g26_lb_entry#*=}"
        else
            _g26_lb_key="${_g26_lb_entry}"
            _g26_lb_val=""
        fi
        if [[ -z "${_g26_lb_key}" ]]; then
            continue
        fi
        if [[ "${_g26_lb_val}" =~ ^[0-9]+$ ]]; then
            _g26_lb_arr["${_g26_lb_key}"]=$((_g26_lb_val))
        else
            _g26_lb_arr["${_g26_lb_key}"]=0
        fi
    done
}

_g26_26d_is_one_dim() {
    local s="$1"
    _g26_trim "${s}"
    s="${_G26_TRIM_OUT}"
    local re='^(1u?|dim3[[:blank:]]*\([[:blank:]]*1u?([[:blank:]]*,[[:blank:]]*1u?){0,2}[[:blank:]]*\))$'
    [[ "${s}" =~ ${re} ]]
}

_g26_26d_launch_bad() {
    local cfg="$1" pd=0 cur="" ch i=0 n=${#1} na=0
    local -a args=()
    for ((i = 0; i < n; i++)); do
        ch="${cfg:i:1}"
        if [[ "${ch}" == "(" ]]; then
            pd=$((pd + 1))
            cur+="${ch}"
        elif [[ "${ch}" == ")" ]]; then
            pd=$((pd - 1))
            cur+="${ch}"
        elif [[ "${ch}" == "," && ${pd} -eq 0 ]]; then
            na=$((na + 1))
            args[$na]="${cur}"
            cur=""
        else
            cur+="${ch}"
        fi
    done
    na=$((na + 1))
    args[$na]="${cur}"
    if (( na >= 2 )); then
        if _g26_26d_is_one_dim "${args[2]}"; then
            return 0
        fi
    fi
    return 1
}

_g26_26d_locate_rb_sub() {
    local code="$1" idx=0 sub="" len=${#1}
    local re='^(run_barrier|run_serialized)[[:blank:]]*(\(.*)$'
    for ((idx = 0; idx < len; idx++)); do
        sub="${code:idx}"
        if [[ "${sub}" =~ ${re} ]]; then
            if (( idx == 0 )); then
                _G26_RB_SUB="${BASH_REMATCH[2]}"
                return 0
            fi
            case "${code:idx-1:1}" in
                [A-Za-z0-9_]*) ;;
                *)
                    _G26_RB_SUB="${BASH_REMATCH[2]}"
                    return 0
                    ;;
            esac
        fi
    done
    return 1
}

_g26_scan_26d_cuda() {
    local root="$1" sync_spec="$2" launch_spec="$3"
    shift 3
    local -a files=("$@")
    local fails=0 rel="" fpath raw_line raw trimmed code ln
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local depth=0 loop_sp=0 in_l=0 lbuf="" lln=0 lraw=""
    local first_record=0 scan rest cfg pre ep
    local -a loop_depth=() loop_line=()
    local -A scnt=() ssamp=() lcnt=() lsamp=() s_allow=() l_allow=()
    local _g26_chunk="" r lim o_b c_b
    _g26_load_base "${sync_spec}" s_allow
    _g26_load_base "${launch_spec}" l_allow
    local re_blank='^[[:blank:]]*$'
    local re_loop='(^|[^A-Za-z0-9_])(for|while)[[:blank:]]*\('
    local re_sync='(^|[^A-Za-z0-9_])cudaStreamSynchronize[[:blank:]]*\('
    for fpath in "${files[@]}"; do
        if [[ ! -r "${fpath}" ]]; then
            printf '    %s:0: [unreadable input]\n' "${fpath}"
            return 1
        fi
        first_record=1
        while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
            if (( first_record == 1 )); then
                _G26_IN_BLOCK=0
                depth=0
                loop_sp=0
                in_l=0
                lbuf=""
                lln=0
                lraw=""
                loop_depth=()
                loop_line=()
                _g26_rel_path "${root}" "${fpath}"
                rel="${_G26_REL_OUT}"
                ln=0
                first_record=0
            fi
            ln=$((ln + 1))
            raw="${raw_line%$'\r'}"
            _g26_trim "${raw}"
            trimmed="${_G26_TRIM_OUT}"
            _g26_strip_code "${raw}" 0
            code="${_G26_STRIP_OUT}"
            if [[ "${code}" =~ $re_blank ]]; then
                continue
            fi
            if [[ "${code}" =~ $re_loop ]]; then
                loop_sp=$((loop_sp + 1))
                loop_depth[$loop_sp]=${depth}
                loop_line[$loop_sp]=${ln}
            fi
            if (( loop_sp > 0 )) && [[ "${code}" =~ $re_sync ]]; then
                scnt[$rel]=$(( ${scnt[$rel]:-0} + 1 ))
                printf -v _g26_chunk '    %s:%d (loop at line %d): %s\n' "${rel}" "${ln}" "${loop_line[$loop_sp]}" "${trimmed}"
                ssamp[$rel]="${ssamp[$rel]:-}${_g26_chunk}"
            fi
            scan="${code}"
            while (( ${#scan} > 0 )); do
                if (( in_l == 1 )); then
                    if [[ "${scan}" == *">>>"* ]]; then
                        pre="${scan%%>>>*}"
                        lbuf+=" ${pre}"
                        if _g26_26d_launch_bad "${lbuf}"; then
                            lcnt[$rel]=$(( ${lcnt[$rel]:-0} + 1 ))
                            printf -v _g26_chunk '    %s:%d: %s\n' "${rel}" "${lln}" "${lraw}"
                            lsamp[$rel]="${lsamp[$rel]:-}${_g26_chunk}"
                        fi
                        in_l=0
                        lbuf=""
                        scan="${scan#*>>>}"
                    else
                        lbuf+=" ${scan}"
                        break
                    fi
                else
                    if [[ "${scan}" == *"<<<"* ]]; then
                        rest="${scan#*<<<}"
                        if [[ "${rest}" == *">>>"* ]]; then
                            cfg="${rest%%>>>*}"
                            if _g26_26d_launch_bad "${cfg}"; then
                                lcnt[$rel]=$(( ${lcnt[$rel]:-0} + 1 ))
                                printf -v _g26_chunk '    %s:%d: %s\n' "${rel}" "${ln}" "${trimmed}"
                                lsamp[$rel]="${lsamp[$rel]:-}${_g26_chunk}"
                            fi
                            scan="${rest#*>>>}"
                        else
                            in_l=1
                            lbuf="${rest}"
                            lln=${ln}
                            lraw="${trimmed}"
                            break
                        fi
                    else
                        break
                    fi
                fi
            done
            _g26_count_char "${code}" '{'
            o_b="${_G26_COUNT_OUT}"
            _g26_count_char "${code}" '}'
            c_b="${_G26_COUNT_OUT}"
            depth=$((depth + o_b - c_b))
            while (( loop_sp > 0 && depth <= loop_depth[$loop_sp] )); do
                loop_sp=$((loop_sp - 1))
            done
            if (( depth <= 0 )); then
                depth=0
            fi
        done < "${fpath}"
    done
    for r in "${!scnt[@]}"; do
        lim="${s_allow[$r]:-0}"
        if (( ${scnt[$r]} > lim )); then
            printf '    [26d-1 ratchet breach] %s: %d > baseline %d\n%s' "${r}" "${scnt[$r]}" "${lim}" "${ssamp[$r]:-}"
            fails=$((fails + 1))
        fi
    done
    for r in "${!lcnt[@]}"; do
        lim="${l_allow[$r]:-0}"
        if (( ${lcnt[$r]} > lim )); then
            printf '    [26d-2 ratchet breach] %s: %d > baseline %d\n%s' "${r}" "${lcnt[$r]}" "${lim}" "${lsamp[$r]:-}"
            fails=$((fails + 1))
        fi
    done
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_scan_26d_server() {
    local root="$1"
    shift
    local -a files=("$@")
    local fails=0 rel="" fpath raw_line raw trimmed code ln
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local in_rb=0 rb_pd=0 rb_st=0 depth=0 for_sp=0 fn_ctx=""
    local first_record=0 sub_c ci ch idx bounded=0 k o_b c_b
    local -a for_depth=() for_line=() for_hdr=() for_ctx=()
    local re_blank='^[[:blank:]]*$'
    local re_rb_io='(C\.fsync([^A-Za-z0-9_]|$)|put_page[[:blank:]]*\()'
    local re_fn='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+'
    local re_for1='(^|[^A-Za-z0-9_])for[[:blank:]]+'
    local re_for2='(^|[^A-Za-z0-9_])for[[:blank:]]*\{'
    local re_spawn='(^|[^A-Za-z0-9_])spawn[[:blank:]]+'
    local re_bounded='(batch_cap|max_parallel|max_concurrency|max_workers|conn_sem|worker_sem|sem[[:blank:]]*<-[[:blank:]]*true)'
    local re_fn_tight='(batch_cap|max_parallel|max_concurrency|max_workers|chunk_size)'
    for fpath in "${files[@]}"; do
        if [[ ! -r "${fpath}" ]]; then
            printf '    %s:0: [unreadable input]\n' "${fpath}"
            return 1
        fi
        first_record=1
        while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
            if (( first_record == 1 )); then
                _G26_IN_BLOCK=0
                _G26_IN_SQ=0
                _G26_IN_DQ=0
                in_rb=0
                rb_pd=0
                rb_st=0
                depth=0
                for_sp=0
                fn_ctx=""
                for_depth=()
                for_line=()
                for_hdr=()
                for_ctx=()
                _g26_rel_path "${root}" "${fpath}"
                rel="${_G26_REL_OUT}"
                ln=0
                first_record=0
            fi
            ln=$((ln + 1))
            raw="${raw_line%$'\r'}"
            _g26_trim "${raw}"
            trimmed="${_G26_TRIM_OUT}"
            _g26_strip_code "${raw}" 2
            code="${_G26_STRIP_OUT}"
            if [[ "${code}" =~ $re_blank ]]; then
                continue
            fi
            if (( in_rb == 0 )); then
                if _g26_26d_locate_rb_sub "${code}"; then
                    sub_c="${_G26_RB_SUB}"
                    in_rb=1
                    rb_pd=0
                    rb_st=0
                    for ((ci = 0; ci < ${#sub_c}; ci++)); do
                        ch="${sub_c:ci:1}"
                        if [[ "${ch}" == "(" ]]; then
                            rb_pd=$((rb_pd + 1))
                            rb_st=1
                        elif [[ "${ch}" == ")" && ${rb_st} -eq 1 ]]; then
                            rb_pd=$((rb_pd - 1))
                            if (( rb_pd == 0 )); then
                                if [[ "${sub_c}" =~ $re_rb_io ]]; then
                                    printf '    %s:%d: [26d-3 blocking disk I/O in run_barrier/run_serialized] %s\n' "${rel}" "${ln}" "${trimmed}"
                                    fails=$((fails + 1))
                                fi
                                in_rb=0
                                break
                            fi
                        fi
                    done
                fi
            elif (( in_rb == 1 )); then
                if [[ "${code}" =~ $re_rb_io ]]; then
                    printf '    %s:%d: [26d-3 blocking disk I/O in run_barrier/run_serialized] %s\n' "${rel}" "${ln}" "${trimmed}"
                    fails=$((fails + 1))
                fi
                for ((ci = 0; ci < ${#code}; ci++)); do
                    ch="${code:ci:1}"
                    if [[ "${ch}" == "(" ]]; then
                        rb_pd=$((rb_pd + 1))
                    elif [[ "${ch}" == ")" ]]; then
                        rb_pd=$((rb_pd - 1))
                        if (( rb_pd <= 0 )); then
                            in_rb=0
                            break
                        fi
                    fi
                done
            fi
            if (( depth == 0 )) && [[ "${code}" =~ $re_fn ]]; then
                fn_ctx=""
            fi
            if (( for_sp > 0 )); then
                for_ctx[$for_sp]="${for_ctx[$for_sp]:-} ${code}"
            fi
            if [[ "${code}" =~ $re_for1 ]] || [[ "${code}" =~ $re_for2 ]]; then
                for_sp=$((for_sp + 1))
                for_depth[$for_sp]=${depth}
                for_line[$for_sp]=${ln}
                for_hdr[$for_sp]="${code}"
                for_ctx[$for_sp]="${code}"
            fi
            if (( for_sp > 0 )) && [[ "${code}" =~ $re_spawn ]]; then
                bounded=0
                if [[ "${fn_ctx}" =~ $re_bounded ]]; then
                    bounded=1
                fi
                k=1
                while (( k <= for_sp && bounded == 0 )); do
                    if [[ "${for_ctx[$k]:-}" =~ $re_bounded ]]; then
                        bounded=1
                    elif [[ "${for_hdr[$k]:-}" == *"end_idx"* ]] && [[ "${fn_ctx}" =~ $re_fn_tight ]]; then
                        bounded=1
                    fi
                    k=$((k + 1))
                done
                if (( bounded == 0 )); then
                    printf '    %s:%d (for loop at line %d): [26d-4 unbounded spawn] %s\n' "${rel}" "${ln}" "${for_line[$for_sp]}" "${trimmed}"
                    fails=$((fails + 1))
                fi
            fi
            fn_ctx="${fn_ctx} ${code}"
            _g26_count_char "${code}" '{'
            o_b="${_G26_COUNT_OUT}"
            _g26_count_char "${code}" '}'
            c_b="${_G26_COUNT_OUT}"
            depth=$((depth + o_b - c_b))
            while (( for_sp > 0 && depth <= for_depth[$for_sp] )); do
                idx=${for_sp}
                unset "for_depth[$idx]" "for_line[$idx]" "for_hdr[$idx]" "for_ctx[$idx]"
                for_sp=$((for_sp - 1))
            done
            if (( depth <= 0 )); then
                depth=0
                fn_ctx=""
            fi
        done < "${fpath}"
    done
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

check_gate_26a_cuda_isa_and_safety() {
    local root="$1"
    local cuda_dir="${root}/kernels/cuda"
    if [[ ! -d "${cuda_dir}" ]]; then
        echo "  [FAIL] Gate 26a: missing ${cuda_dir}" >&2
        return 1
    fi
    local files=()
    _g26_collect_files "${cuda_dir}" files -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.hpp' \)
    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26a: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi

    local hits=""
    if ! hits="$(_g26_scan_26a "${root}" "${files[@]}" 2>&1)"; then
        echo "  [FAIL] Gate 26a: CUDA ISA / arch-fallback / occupancy safety violation:" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    fi

    return 0
}

check_gate_26b_security_and_parsers() {
    local root="$1"
    local rc=0

    # 26b-1/2: Forbid reset_for_test( calls and is_localhost_name SSRF bypass in live src/server/*.v.
    local srv_dir="${root}/src/server"
    if [[ ! -d "${srv_dir}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${srv_dir}" >&2
        rc=1
    else
        local srv_files=()
        _g26_collect_files "${srv_dir}" srv_files -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v'
        if [[ "${#srv_files[@]}" -eq 0 ]]; then
            echo "  [FAIL] Gate 26b: scanned 0 non-test src/server/*.v files" >&2
            rc=1
        else
            local srv_hits=""
            if ! srv_hits="$(_g26_scan_26b_server "${root}" "${srv_files[@]}" 2>&1)"; then
                echo "  [FAIL] Gate 26b (server auth/SSRF):" >&2
                printf '%s\n' "${srv_hits}" >&2
                rc=1
            fi
        fi
    fi

    # 26b-3: Forbid allow_special: true or push_segment(..., true) with ${ interpolation.
    local bpe_chat="${root}/src/tokenizer/bpe_chat.v"
    if [[ ! -f "${bpe_chat}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${bpe_chat}" >&2
        rc=1
    else
        local tok_hits=""
        if ! tok_hits="$(_g26_scan_26b_tokenizer "${root}" "${bpe_chat}" 2>&1)"; then
            echo "  [FAIL] Gate 26b (special-token injection):" >&2
            printf '%s\n' "${tok_hits}" >&2
            rc=1
        fi
    fi

    # 26b-4: Require canonical path-inside-root validation around os.join_path(base_dir, shard_rel).
    local st_file="${root}/src/weight_reader/safetensors.v"
    if [[ ! -f "${st_file}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${st_file}" >&2
        rc=1
    else
        local st_hits=""
        if ! st_hits="$(_g26_scan_26b_safetensors "${root}" "${st_file}" 2>&1)"; then
            echo "  [FAIL] Gate 26b (shard path traversal):" >&2
            printf '%s\n' "${st_hits}" >&2
            rc=1
        fi
    fi

    return "${rc}"
}

check_gate_26c_no_synthetic_fallback_or_stubs() {
    local root="$1"
    local rc=0

    # 26c-1: Forbid dry_run_verify( inside live forward_batch_fn error-fallback path.
    local step_file="${root}/src/scheduler/core/scheduler_step.v"
    if [[ ! -f "${step_file}" ]]; then
        echo "  [FAIL] Gate 26c: missing ${step_file}" >&2
        rc=1
    else
        local step_hits=""
        if ! step_hits="$(_g26_scan_26c_step "${root}" "${step_file}" 2>&1)"; then
            echo "  [FAIL] Gate 26c (scheduler dry_run_verify fallback):" >&2
            printf '%s\n' "${step_hits}" >&2
            rc=1
        fi
    fi

    # 26c-2: Forbid swallowed step_batch_with_cfg errors in src/scheduler/core/owner_loop.v.
    local loop_file="${root}/src/scheduler/core/owner_loop.v"
    if [[ ! -f "${loop_file}" ]]; then
        echo "  [FAIL] Gate 26c: missing ${loop_file}" >&2
        rc=1
    else
        local loop_hits=""
        if ! loop_hits="$(_g26_scan_26c_loop "${root}" "${loop_file}" 2>&1)"; then
            echo "  [FAIL] Gate 26c (owner_loop swallowed step error):" >&2
            printf '%s\n' "${loop_hits}" >&2
            rc=1
        fi
    fi

    # 26c-3: Forbid placeholder audio/TTS/SHA-256 diffusion stubs in vision_media_ext.v.
    local media_file="${root}/src/multimodal/vision_media_ext.v"
    if [[ ! -f "${media_file}" ]]; then
        echo "  [FAIL] Gate 26c: missing ${media_file}" >&2
        rc=1
    else
        local media_hits=""
        if ! media_hits="$(_g26_scan_26c_media "${root}" "${media_file}" 2>&1)"; then
            echo "  [FAIL] Gate 26c (multimodal media stubs):" >&2
            printf '%s\n' "${media_hits}" >&2
            rc=1
        fi
    fi

    return "${rc}"
}

check_gate_26d_perf_and_concurrency() {
    local root="$1"
    local strict_zero="${2:-0}"
    local rc=0

    local cuda_dir="${root}/kernels/cuda"
    local srv_dir="${root}/src/server"
    [[ -d "${cuda_dir}" ]] || { echo "  [FAIL] Gate 26d: missing ${cuda_dir}" >&2; return 1; }
    [[ -d "${srv_dir}" ]] || { echo "  [FAIL] Gate 26d: missing ${srv_dir}" >&2; return 1; }

    local cu_files=()
    _g26_collect_files "${cuda_dir}" cu_files -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.hpp' \)
    if [[ "${#cu_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi

    # 26d-1/2: Shrink-only legacy baselines for loop sync & <<<...,1>>> launches.
    local sync_base=""
    local launch_base=""
    if [[ "${strict_zero}" -eq 0 ]]; then
        local sync_entries=(
            "kernels/cuda/diffusion/conv_vae.cu=2"
            "kernels/cuda/diffusion/graph_ops.cu=1"
            "kernels/cuda/kv/qsa_fused_prepare.cu=1"
        )
        local launch_entries=(
            "kernels/cuda/common/es_graph_switch_dma.cu=1"
            "kernels/cuda/ops/ops_fused_norm_lora_gumbel.cu=1"
            "kernels/cuda/gr_mix/gr_mix_fp16_prefill.cu=4"
            "kernels/cuda/gemv/gemv_had128_exl3_unembed.cu=2"
            "kernels/cuda/moe/moe_routing_fused.cu=1"
            "kernels/cuda/gdn/gdn_reap_quant_audit.cu=1"
        )
        sync_base="$(IFS=,; echo "${sync_entries[*]}")"
        launch_base="$(IFS=,; echo "${launch_entries[*]}")"
    fi
    local cuda_hits=""
    if ! cuda_hits="$(_g26_scan_26d_cuda "${root}" "${sync_base}" "${launch_base}" "${cu_files[@]}" 2>&1)"; then
        echo "  [FAIL] Gate 26d-1/2 (loop cudaStreamSynchronize / <<<...,1>>> launch):" >&2
        printf '%s\n' "${cuda_hits}" >&2
        rc=1
    fi

    # 26d-3 (C.fsync / put_page in run_barrier) & 26d-4 (unbounded spawn in for).
    local srv_files=()
    _g26_collect_files "${srv_dir}" srv_files -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v'
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 non-test src/server/*.v files" >&2
        return 1
    fi

    local srv_perf_hits=""
    if ! srv_perf_hits="$(_g26_scan_26d_server "${root}" "${srv_files[@]}" 2>&1)"; then
        echo "  [FAIL] Gate 26d-3/4 (run_barrier disk I/O / unbounded spawn in loop):" >&2
        printf '%s\n' "${srv_perf_hits}" >&2
        rc=1
    fi

    return "${rc}"
}

check_gate_26_solution_hardening() {
    local root="$1"
    local rc=0
    check_gate_26a_cuda_isa_and_safety "${root}" || rc=1
    check_gate_26b_security_and_parsers "${root}" || rc=1
    check_gate_26c_no_synthetic_fallback_or_stubs "${root}" || rc=1
    check_gate_26d_perf_and_concurrency "${root}" || rc=1
    if [[ "${rc}" -eq 0 ]]; then
        echo "  [PASS] Gate 26: Solution hardening (CUDA ISA/occupancy, security/SSRF/injection/traversal, no synthetic fallback/swallowed errors/media stubs, REV-PERF-1..3 perf/concurrency)"
        return 0
    fi
    return 1
}

# shellcheck source=solution_hardening_selftest.sh
source "${_G26_DIR}/solution_hardening_selftest.sh"

# Dual-mode entrypoint: run standalone only when executed directly.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
    trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

    _g26_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    _g26_repo_root="$(cd "${_g26_script_dir}/../../.." && pwd)"
    _g26_self_test=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --self-test)
                _g26_self_test=1
                shift
                ;;
            --repo)
                _g26_repo_root="${2:-}"
                if [[ -z "${_g26_repo_root}" ]]; then
                    echo "FATAL: --repo requires a path" >&2
                    exit 2
                fi
                shift 2
                ;;
            -h|--help)
                echo "Usage: solution_hardening_gates.sh [--repo <path> | --self-test]"
                exit 0
                ;;
            *)
                echo "Unknown argument: $1" >&2
                exit 2
                ;;
        esac
    done

    if [[ "${_g26_self_test}" -eq 1 ]]; then
        run_solution_hardening_self_tests
        exit $?
    fi
    check_gate_26_solution_hardening "${_g26_repo_root}"
fi
