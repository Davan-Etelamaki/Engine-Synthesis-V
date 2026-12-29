#!/usr/bin/env bash
# Scope: Shared pure-bash file-walking, code-stripping, and Gate 26a/26b
# scanners for scripts/gates/safety/solution_hardening_gates.sh (sourced library).
_g26_order_array() {
    local -n _g26_sa_arr="$1"
    local _g26_sa_i _g26_sa_j _g26_sa_key
    local _g26_sa_n=${#_g26_sa_arr[@]}
    for ((_g26_sa_i = 1; _g26_sa_i < _g26_sa_n; _g26_sa_i++)); do
        _g26_sa_key="${_g26_sa_arr[_g26_sa_i]}"
        _g26_sa_j=$((_g26_sa_i - 1))
        while (( _g26_sa_j >= 0 )) && [[ "${_g26_sa_arr[_g26_sa_j]}" > "${_g26_sa_key}" ]]; do
            _g26_sa_arr[_g26_sa_j + 1]="${_g26_sa_arr[_g26_sa_j]}"
            _g26_sa_j=$((_g26_sa_j - 1))
        done
        _g26_sa_arr[_g26_sa_j + 1]="${_g26_sa_key}"
    done
}

_g26_walk_collect() {
    local _g26_wk_dir="$1" _g26_wk_recursive="$2" _g26_wk_inc_name="$3" _g26_wk_exc_name="$4" _g26_wk_out_name="$5"
    local -n _g26_wk_inc="${_g26_wk_inc_name}"
    local -n _g26_wk_exc="${_g26_wk_exc_name}"
    local -n _g26_wk_out="${_g26_wk_out_name}"
    local _g26_wk_entry _g26_wk_name _g26_wk_pat _g26_wk_matched
    for _g26_wk_entry in "${_g26_wk_dir}"/* "${_g26_wk_dir}"/.[!.]* "${_g26_wk_dir}"/..?*; do
        [[ -e "${_g26_wk_entry}" || -L "${_g26_wk_entry}" ]] || continue
        _g26_wk_name="${_g26_wk_entry##*/}"
        if [[ "${_g26_wk_name}" == "." || "${_g26_wk_name}" == ".." ]]; then
            continue
        fi
        if [[ -d "${_g26_wk_entry}" && ! -L "${_g26_wk_entry}" ]]; then
            if (( _g26_wk_recursive == 1 )); then
                _g26_walk_collect "${_g26_wk_entry}" "${_g26_wk_recursive}" "${_g26_wk_inc_name}" "${_g26_wk_exc_name}" "${_g26_wk_out_name}"
            fi
        elif [[ -f "${_g26_wk_entry}" && ! -L "${_g26_wk_entry}" ]]; then
            _g26_wk_matched=0
            for _g26_wk_pat in "${_g26_wk_inc[@]}"; do
                case "${_g26_wk_name}" in
                    ${_g26_wk_pat}) _g26_wk_matched=1; break ;;
                esac
            done
            if (( _g26_wk_matched == 0 )); then
                continue
            fi
            for _g26_wk_pat in "${_g26_wk_exc[@]}"; do
                case "${_g26_wk_name}" in
                    ${_g26_wk_pat}) _g26_wk_matched=0; break ;;
                esac
            done
            if (( _g26_wk_matched == 1 )); then
                _g26_wk_out+=("${_g26_wk_entry}")
            fi
        fi
    done
}

_g26_collect_files() {
    local dir="$1"
    shift
    local out_name="$1"
    shift
    local -n _g26_cf_out="${out_name}"
    _g26_cf_out=()
    local recursive=1 next_exclude=0 arg
    local -a _g26_cf_includes=()
    local -a _g26_cf_excludes=()
    while (( $# > 0 )); do
        arg="$1"
        shift
        case "${arg}" in
            -maxdepth)
                if (( $# > 0 )); then
                    if [[ "$1" == "1" ]]; then
                        recursive=0
                    fi
                    shift
                fi
                ;;
            -type)
                if (( $# > 0 )); then
                    shift
                fi
                ;;
            -name)
                if (( $# > 0 )); then
                    if (( next_exclude == 1 )); then
                        _g26_cf_excludes+=("$1")
                    else
                        _g26_cf_includes+=("$1")
                    fi
                    shift
                fi
                next_exclude=0
                ;;
            '!')
                next_exclude=1
                ;;
            *)
                ;;
        esac
    done
    local -a found=()
    _g26_walk_collect "${dir}" "${recursive}" _g26_cf_includes _g26_cf_excludes found
    _g26_order_array found
    _g26_cf_out=("${found[@]}")
}

_g26_trim() {
    local s="$1"
    s="${s#"${s%%[![:blank:]]*}"}"
    s="${s%"${s##*[![:blank:]]}"}"
    _G26_TRIM_OUT="${s}"
}

_g26_count_char() {
    local s="$1" ch="$2" count=0
    while [[ "${s}" == *"${ch}"* ]]; do
        s="${s#*"${ch}"}"
        count=$((count + 1))
    done
    _G26_COUNT_OUT="${count}"
}

_g26_rel_path() {
    local root="$1" path="$2"
    if [[ "${path}" == "${root}/"* ]]; then
        _G26_REL_OUT="${path#"${root}/"}"
    else
        _G26_REL_OUT="${path}"
    fi
}

_g26_strip_code() {
    local line="$1" mode="$2" out="" i=0 n=${#1} ch="" nxt=""
    if (( mode == 0 )); then
        if [[ "${_G26_IN_BLOCK}" -eq 0 && "${line}" != *"/*"* ]]; then
            _G26_STRIP_OUT="${line%%//*}"
            return 0
        fi
    elif (( mode == 1 )); then
        if [[ "${_G26_IN_BLOCK}" -eq 0 && "${line}" != *"/"* && "${line}" != *"'"* && "${line}" != *'"'* ]]; then
            _G26_STRIP_OUT="${line}"
            return 0
        fi
    else
        if [[ "${_G26_IN_BLOCK}" -eq 0 && "${_G26_IN_SQ}" -eq 0 && "${_G26_IN_DQ}" -eq 0 && "${line}" != *"/"* && "${line}" != *"'"* && "${line}" != *'"'* ]]; then
            _G26_STRIP_OUT="${line}"
            return 0
        fi
    fi
    while (( i < n )); do
        ch="${line:i:1}"
        nxt=""
        if (( i + 1 < n )); then
            nxt="${line:i+1:1}"
        fi
        if [[ "${_G26_IN_BLOCK}" -eq 1 ]]; then
            if [[ "${ch}" == "*" && "${nxt}" == "/" ]]; then
                _G26_IN_BLOCK=0
                i=$((i + 2))
            else
                i=$((i + 1))
            fi
            continue
        fi
        if (( mode > 0 )) && [[ "${_G26_IN_SQ}" -eq 1 ]]; then
            if (( mode == 1 )); then
                out+="${ch}"
            fi
            if [[ "${ch}" == "\\" ]] && (( i + 1 < n )); then
                if (( mode == 1 )); then
                    out+="${nxt}"
                fi
                i=$((i + 2))
                continue
            fi
            if [[ "${ch}" == "'" ]]; then
                _G26_IN_SQ=0
            fi
            i=$((i + 1))
            continue
        fi
        if (( mode > 0 )) && [[ "${_G26_IN_DQ}" -eq 1 ]]; then
            if (( mode == 1 )); then
                out+="${ch}"
            fi
            if [[ "${ch}" == "\\" ]] && (( i + 1 < n )); then
                if (( mode == 1 )); then
                    out+="${nxt}"
                fi
                i=$((i + 2))
                continue
            fi
            if [[ "${ch}" == '"' ]]; then
                _G26_IN_DQ=0
            fi
            i=$((i + 1))
            continue
        fi
        if [[ "${ch}" == "/" && "${nxt}" == "/" ]]; then
            break
        fi
        if [[ "${ch}" == "/" && "${nxt}" == "*" ]]; then
            _G26_IN_BLOCK=1
            i=$((i + 2))
            continue
        fi
        if (( mode > 0 )) && [[ "${ch}" == "'" ]]; then
            _G26_IN_SQ=1
            if (( mode == 1 )); then
                out+="${ch}"
            fi
            i=$((i + 1))
            continue
        fi
        if (( mode > 0 )) && [[ "${ch}" == '"' ]]; then
            _G26_IN_DQ=1
            if (( mode == 1 )); then
                out+="${ch}"
            fi
            i=$((i + 1))
            continue
        fi
        out+="${ch}"
        i=$((i + 1))
    done
    _G26_STRIP_OUT="${out}"
}

_g26_scan_26a() {
    local root="$1"
    shift
    local -a files=("$@")
    local fails=0
    local -A need_occ=() has_occ=() need_occ_ln=() need_occ_sym=()
    local -A pp_cond=() in_pos=() pp_is_890=() pp_has_else=() pp_else_exec=() pp_has_global=() pp_in_global=() pp_if_ln=()
    local cur_rel="" sp=0 brace_depth=0 paren_depth=0 in_global=0 g_pending=0 g_paren=0 launch_bf_pending=0
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local fpath raw_line raw trimmed code ln cond k bad_reason pc o_p c_p o_b c_b tmp_g
    local first_record=0 has_guard=0 has_arch=0 has_fam=0
    local re_pp_if='^[[:blank:]]*#[[:blank:]]*if([^A-Za-z0-9_]|$)'
    local re_pp_if_cond='^[[:blank:]]*#[[:blank:]]*if[[:blank:]]*(.*)$'
    local re_pp_ifdef='^[[:blank:]]*#[[:blank:]]*(ifdef|ifndef)([^A-Za-z0-9_]|$)'
    local re_pp_elif='^[[:blank:]]*#[[:blank:]]*elif([^A-Za-z0-9_]|$)'
    local re_pp_elif_cond='^[[:blank:]]*#[[:blank:]]*elif[[:blank:]]*(.*)$'
    local re_pp_else='^[[:blank:]]*#[[:blank:]]*else([^A-Za-z0-9_]|$)'
    local re_pp_endif='^[[:blank:]]*#[[:blank:]]*endif([^A-Za-z0-9_]|$)'
    local re_pp_hash='^[[:blank:]]*#'
    local re_is890='__CUDA_ARCH__[[:blank:]]*>=[[:blank:]]*890([^0-9]|$)'
    local re_bang_arch='[!][[:blank:]]*\(.*__CUDA_ARCH__'
    local re_bw_ptx='(kind::mxf4|kind::mxf8f6f4|cvt\.rn\.f16x2\.e2m1x2)'
    local re_arch1000='__CUDA_ARCH__[[:blank:]]*>=[[:blank:]]*1[0-9][0-9][0-9]'
    local re_fam='defined[[:blank:]]*\([[:blank:]]*__CUDA_ARCH_FAMILY_SPECIFIC__[[:blank:]]*\)'
    local re_bad_arch='__CUDA_ARCH__[[:blank:]]*>=[[:blank:]]*(1000|1200)([^0-9]|$)'
    local re_occ='(^|[^A-Za-z0-9_])cudaOccupancyMaxActiveBlocksPerMultiprocessor([^A-Za-z0-9_]|$)'
    local re_barrier='(^|[^A-Za-z0-9_])self_rearming_grid_barrier[[:blank:]]*\('
    local re_launchbf='(^|[^A-Za-z0-9_])cudaError_t[[:blank:]]+launch_bf_int4_batch_fast[[:blank:]]*\('
    local re_global='(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)'
    local re_blank='^[[:blank:]]*$'
    local re_has_lparen='\('
    local re_has_rparen='\)'
    local re_has_lbrace='\{'
    local re_has_rbrace='\}'
    for fpath in "${files[@]}"; do
        if [[ ! -r "${fpath}" ]]; then
            printf '    %s:0: [unreadable input]\n' "${fpath}"
            return 1
        fi
        first_record=1
        while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
            if (( first_record == 1 )); then
                if [[ -n "${cur_rel}" ]]; then
                    if [[ "${need_occ[$cur_rel]:-0}" -eq 1 && "${has_occ[$cur_rel]:-0}" -eq 0 ]]; then
                        printf '    %s:%d: [missing cudaOccupancyMaxActiveBlocksPerMultiprocessor before grid barrier/launcher] %s\n' "${cur_rel}" "${need_occ_ln[$cur_rel]}" "${need_occ_sym[$cur_rel]}"
                        fails=$((fails + 1))
                    fi
                fi
                _G26_IN_BLOCK=0
                _G26_IN_SQ=0
                _G26_IN_DQ=0
                sp=0
                brace_depth=0
                paren_depth=0
                in_global=0
                g_pending=0
                g_paren=0
                launch_bf_pending=0
                _g26_rel_path "${root}" "${fpath}"
                cur_rel="${_G26_REL_OUT}"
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
            if [[ "${code}" =~ $re_pp_if ]]; then
                sp=$((sp + 1))
                cond="${code}"
                if [[ "${cond}" =~ $re_pp_if_cond ]]; then
                    cond="${BASH_REMATCH[1]}"
                fi
                pp_cond[$sp]="${cond}"
                in_pos[$sp]=1
                if [[ "${cond}" =~ $re_is890 && ! "${cond}" =~ $re_bang_arch ]]; then
                    pp_is_890[$sp]=1
                else
                    pp_is_890[$sp]=0
                fi
                pp_has_else[$sp]=0
                pp_else_exec[$sp]=0
                pp_has_global[$sp]=0
                pp_in_global[$sp]=${in_global}
                pp_if_ln[$sp]=${ln}
                continue
            fi
            if [[ "${code}" =~ $re_pp_ifdef ]]; then
                sp=$((sp + 1))
                pp_cond[$sp]="${code}"
                in_pos[$sp]=1
                pp_is_890[$sp]=0
                pp_has_else[$sp]=0
                pp_else_exec[$sp]=0
                pp_has_global[$sp]=0
                pp_in_global[$sp]=${in_global}
                pp_if_ln[$sp]=${ln}
                continue
            fi
            if [[ "${code}" =~ $re_pp_elif ]]; then
                if (( sp > 0 )); then
                    cond="${code}"
                    if [[ "${cond}" =~ $re_pp_elif_cond ]]; then
                        cond="${BASH_REMATCH[1]}"
                    fi
                    pp_cond[$sp]="${cond}"
                    in_pos[$sp]=1
                    pp_has_else[$sp]=1
                    pp_else_exec[$sp]=1
                fi
                continue
            fi
            if [[ "${code}" =~ $re_pp_else ]]; then
                if (( sp > 0 )); then
                    in_pos[$sp]=0
                    pp_has_else[$sp]=1
                fi
                continue
            fi
            if [[ "${code}" =~ $re_pp_endif ]]; then
                if (( sp > 0 )); then
                    if [[ "${pp_is_890[$sp]:-0}" -eq 1 ]]; then
                        if [[ "${pp_has_global[$sp]:-0}" -eq 1 && "${pp_has_else[$sp]:-0}" -eq 0 ]]; then
                            printf '    %s:%d: [__CUDA_ARCH__ >= 890 wraps __global__ kernel with no #else fallback]\n' "${cur_rel}" "${pp_if_ln[$sp]}"
                            fails=$((fails + 1))
                        elif [[ "${pp_in_global[$sp]:-0}" -eq 1 && "${pp_has_else[$sp]:-0}" -eq 0 ]]; then
                            printf '    %s:%d: [__CUDA_ARCH__ >= 890 inside __global__ kernel body has no #else fallback]\n' "${cur_rel}" "${pp_if_ln[$sp]}"
                            fails=$((fails + 1))
                        elif (( ( ${pp_in_global[$sp]:-0} == 1 || ${pp_has_global[$sp]:-0} == 1 ) && ${pp_has_else[$sp]:-0} == 1 && ${pp_else_exec[$sp]:-0} == 0 )); then
                            printf '    %s:%d: [__CUDA_ARCH__ >= 890 #else fallback branch is empty]\n' "${cur_rel}" "${pp_if_ln[$sp]}"
                            fails=$((fails + 1))
                        fi
                    fi
                    sp=$((sp - 1))
                fi
                continue
            fi
            if [[ "${code}" =~ $re_pp_hash ]]; then
                continue
            fi
            for ((k = 1; k <= sp; k++)); do
                if [[ "${pp_has_else[$k]:-0}" -eq 1 && "${in_pos[$k]:-0}" -eq 0 ]]; then
                    pp_else_exec[$k]=1
                fi
            done
            if [[ "${code}" =~ $re_bw_ptx ]]; then
                has_guard=0
                for ((k = 1; k <= sp; k++)); do
                    if [[ "${in_pos[$k]:-0}" -eq 1 ]]; then
                        pc="${pp_cond[$k]:-}"
                        if [[ ! "${pc}" =~ $re_bang_arch ]]; then
                            has_arch=0
                            has_fam=0
                            if [[ "${pc}" =~ $re_arch1000 ]]; then
                                has_arch=1
                            fi
                            if [[ "${pc}" =~ $re_fam ]]; then
                                has_fam=1
                            fi
                            if (( has_arch == 1 && has_fam == 1 )); then
                                has_guard=1
                                break
                            fi
                        fi
                    fi
                done
                if (( has_guard == 0 )); then
                    bad_reason="missing defined(__CUDA_ARCH_FAMILY_SPECIFIC__) guard"
                    for ((k = 1; k <= sp; k++)); do
                        if [[ "${in_pos[$k]:-0}" -eq 1 ]]; then
                            pc="${pp_cond[$k]:-}"
                            if [[ ! "${pc}" =~ $re_bang_arch ]]; then
                                has_fam=0
                                if [[ "${pc}" =~ $re_fam ]]; then
                                    has_fam=1
                                fi
                                if [[ "${pc}" =~ $re_bad_arch ]] && (( has_fam == 0 )); then
                                    bad_reason="guarded by __CUDA_ARCH__ >= 1000|1200 without defined(__CUDA_ARCH_FAMILY_SPECIFIC__)"
                                    break
                                fi
                            fi
                        fi
                    done
                    printf '    %s:%d: [Blackwell PTX %s] %s\n' "${cur_rel}" "${ln}" "${bad_reason}" "${trimmed}"
                    fails=$((fails + 1))
                fi
            fi
            if [[ "${code}" =~ $re_occ ]]; then
                has_occ[$cur_rel]=1
            fi
            if [[ "${code}" =~ $re_barrier ]] && [[ "${need_occ[$cur_rel]:-0}" -eq 0 ]]; then
                need_occ[$cur_rel]=1
                need_occ_ln[$cur_rel]=${ln}
                need_occ_sym[$cur_rel]="self_rearming_grid_barrier"
            fi
            if [[ "${code}" =~ $re_launchbf ]]; then
                launch_bf_pending=1
                launch_bf_ln=${ln}
            fi
            if (( launch_bf_pending == 1 )); then
                if [[ "${code}" =~ $re_has_lbrace ]]; then
                    if [[ "${need_occ[$cur_rel]:-0}" -eq 0 ]]; then
                        need_occ[$cur_rel]=1
                        need_occ_ln[$cur_rel]=${launch_bf_ln}
                        need_occ_sym[$cur_rel]="launch_bf_int4_batch_fast"
                    fi
                    launch_bf_pending=0
                elif [[ "${code}" =~ ";" ]]; then
                    launch_bf_pending=0
                fi
            fi
            if (( brace_depth == 0 )) && [[ "${code}" =~ $re_global ]]; then
                g_pending=1
                g_paren=0
                for ((k = 1; k <= sp; k++)); do
                    if [[ "${in_pos[$k]:-0}" -eq 1 && "${pp_is_890[$k]:-0}" -eq 1 ]]; then
                        pp_has_global[$k]=1
                    fi
                done
            fi
            tmp_g="${code}"
            if (( g_pending == 1 )); then
                _g26_count_char "${tmp_g}" '('
                o_p="${_G26_COUNT_OUT}"
                _g26_count_char "${tmp_g}" ')'
                c_p="${_G26_COUNT_OUT}"
                g_paren=$((g_paren + o_p - c_p))
                if (( g_paren <= 0 )); then
                    if [[ "${tmp_g}" == *"{"* ]]; then
                        in_global=1
                        g_pending=0
                    elif [[ "${tmp_g}" == *";"* ]]; then
                        g_pending=0
                    fi
                fi
            fi
            _g26_count_char "${code}" '{'
            o_b="${_G26_COUNT_OUT}"
            _g26_count_char "${code}" '}'
            c_b="${_G26_COUNT_OUT}"
            brace_depth=$((brace_depth + o_b - c_b))
            if (( brace_depth <= 0 )); then
                brace_depth=0
                in_global=0
            fi
        done < "${fpath}"
    done
    if [[ -n "${cur_rel}" ]]; then
        if [[ "${need_occ[$cur_rel]:-0}" -eq 1 && "${has_occ[$cur_rel]:-0}" -eq 0 ]]; then
            printf '    %s:%d: [missing cudaOccupancyMaxActiveBlocksPerMultiprocessor before grid barrier/launcher] %s\n' "${cur_rel}" "${need_occ_ln[$cur_rel]}" "${need_occ_sym[$cur_rel]}"
            fails=$((fails + 1))
        fi
    fi
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_scan_26b_server() {
    local root="$1"
    shift
    local -a files=("$@")
    local fails=0 rel="" fpath raw_line raw trimmed code ln
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local first_record=0
    local re_blank='^[[:blank:]]*$'
    local re_reset='(^|[^A-Za-z0-9_])reset_for_test[[:blank:]]*\('
    local re_reset_fn='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+(\([^)]*\)[[:blank:]]+)?reset_for_test[[:blank:]]*\('
    local re_ssrf='(^|[^A-Za-z0-9_])is_localhost_name([^A-Za-z0-9_]|$)'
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
            if [[ "${code}" =~ $re_reset ]]; then
                if [[ ! "${code}" =~ $re_reset_fn ]]; then
                    printf '    %s:%d: [forbidden reset_for_test( call in live server route] %s\n' "${rel}" "${ln}" "${trimmed}"
                    fails=$((fails + 1))
                fi
            fi
            if [[ "${code}" =~ $re_ssrf ]]; then
                printf '    %s:%d: [forbidden is_localhost_name loopback SSRF bypass] %s\n' "${rel}" "${ln}" "${trimmed}"
                fails=$((fails + 1))
            fi
        done < "${fpath}"
    done
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_scan_26b_tokenizer() {
    local root="$1" fpath="$2"
    local fails=0 rel="" raw_line raw trimmed code ln
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local first_record=0
    local re_blank='^[[:blank:]]*$'
    local re_allow='allow_special[[:blank:]]*:[[:blank:]]*true'
    local re_push='push_segment[[:blank:]]*\([^)]*,[[:blank:]]*true[[:blank:]]*\)'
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
        if [[ "${code}" =~ $re_allow ]] && [[ "${code}" == *'${'* ]]; then
            printf '    %s:%d: [special-token injection: allow_special: true with interpolation] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
        if [[ "${code}" =~ $re_push ]] && [[ "${code}" == *'${'* ]]; then
            printf '    %s:%d: [special-token injection: push_segment(..., true) with interpolation] %s\n' "${rel}" "${ln}" "${trimmed}"
            fails=$((fails + 1))
        fi
    done < "${fpath}"
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}

_g26_scan_26b_safetensors() {
    local root="$1" fpath="$2"
    local fails=0 rel="" join_ln=0 fn_body="" depth=0 raw_line raw code ln bad=0
    local _G26_IN_BLOCK=0 _G26_IN_SQ=0 _G26_IN_DQ=0
    local first_record=0
    local re_blank='^[[:blank:]]*$'
    local re_fn='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+'
    local re_real='os\.real_path[[:blank:]]*\('
    local re_starts='\.starts_with[[:blank:]]*\('
    local re_join='os\.join_path[[:blank:]]*\([[:blank:]]*base_dir[[:blank:]]*,[[:blank:]]*shard_rel[[:blank:]]*\)'
    local re_lparen='\('
    local re_rparen='\)'
    local re_lbrace='\{'
    local re_rbrace='\}'
    local o_b c_b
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
            join_ln=0
            fn_body=""
            _g26_rel_path "${root}" "${fpath}"
            rel="${_G26_REL_OUT}"
            ln=0
            first_record=0
        fi
        ln=$((ln + 1))
        raw="${raw_line%$'\r'}"
        _g26_strip_code "${raw}" 1
        code="${_G26_STRIP_OUT}"
        if [[ "${code}" =~ $re_blank ]]; then
            continue
        fi
        if (( depth == 0 )) && [[ "${code}" =~ $re_fn ]]; then
            if (( join_ln > 0 )); then
                bad=0
                if [[ ! "${fn_body}" =~ $re_real ]]; then
                    bad=1
                fi
                if [[ ! "${fn_body}" =~ $re_starts ]]; then
                    bad=1
                fi
                if [[ "${fn_body}" != *".."* ]]; then
                    bad=1
                fi
                if (( bad == 1 )); then
                    printf '    %s:%d: [unvalidated os.join_path(base_dir, shard_rel) missing canonical real_path/starts_with/.. check]\n' "${rel}" "${join_ln}"
                    fails=$((fails + 1))
                fi
                join_ln=0
                fn_body=""
            fi
        fi
        fn_body+=$'\n'"${code}"
        if [[ "${code}" =~ $re_join ]]; then
            join_ln=${ln}
        fi
        _g26_count_char "${code}" '{'
        o_b="${_G26_COUNT_OUT}"
        _g26_count_char "${code}" '}'
        c_b="${_G26_COUNT_OUT}"
        depth=$((depth + o_b - c_b))
        if (( depth <= 0 )); then
            depth=0
            if (( join_ln > 0 )); then
                bad=0
                if [[ ! "${fn_body}" =~ $re_real ]]; then
                    bad=1
                fi
                if [[ ! "${fn_body}" =~ $re_starts ]]; then
                    bad=1
                fi
                if [[ "${fn_body}" != *".."* ]]; then
                    bad=1
                fi
                if (( bad == 1 )); then
                    printf '    %s:%d: [unvalidated os.join_path(base_dir, shard_rel) missing canonical real_path/starts_with/.. check]\n' "${rel}" "${join_ln}"
                    fails=$((fails + 1))
                fi
                join_ln=0
                fn_body=""
            fi
        fi
    done < "${fpath}"
    if (( join_ln > 0 )); then
        bad=0
        if [[ ! "${fn_body}" =~ $re_real ]]; then
            bad=1
        fi
        if [[ ! "${fn_body}" =~ $re_starts ]]; then
            bad=1
        fi
        if [[ "${fn_body}" != *".."* ]]; then
            bad=1
        fi
        if (( bad == 1 )); then
            printf '    %s:%d: [unvalidated os.join_path(base_dir, shard_rel) missing canonical real_path/starts_with/.. check]\n' "${rel}" "${join_ln}"
            fails=$((fails + 1))
        fi
    fi
    if (( fails > 0 )); then
        return 1
    fi
    return 0
}
