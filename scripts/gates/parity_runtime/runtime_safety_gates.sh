# Scope: Whole-repo runtime safety, lifetime, oracle, and swallow gates (Gates 17-24).
# Uses shrink-only scripts/legacy_gpu_debt.baseline for non-nemochonk/non-gemv legacy debt.
# Sourced by scripts/check_gpu_contracts.sh.
# shellcheck source=../../lib/gate_helpers/runtime_safety_helpers.sh
set -o pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../lib/gate_helpers/runtime_safety_helpers.sh"
_g20_reset_fn() {
    _g20_in_fn=0
    _g20_fn_has_malloc=0
    _g20_fn_has_pinned=0
    _g20_fn_has_retired=0
    _g20_fn_name=""
    _g20_n_frees=0
    _g20_free_line=()
    _g20_free_arg=()
    _g20_free_persistent=()
    _g20_local_ptrs=()
    _g20_static_ptrs=()
    _g20_err_sp=0
    _g20_in_err_if=0
    _g20_in_err_single=0
    _g20_err_stack=()
}

_g20_is_persistent() {
    local a="$1"
    _es_trim "$a"; a="${_es_trimmed}"
    while [[ "$a" =~ $_ES_RE_PARENS ]]; do a="${a:${#BASH_REMATCH[0]}}"; done
    if [[ "$a" =~ $_ES_RE_PIN ]]; then return 0; fi
    if [[ -n "$a" && -n "${_g20_static_ptrs[$a]+x}" ]]; then return 0; fi
    if [[ -n "$a" && -n "${_g20_local_ptrs[$a]+x}" ]]; then return 1; fi
    return 0
}

_g20_finish_fn() {
    local nm i arg
    if (( _g20_fn_has_malloc && _g20_n_frees > 0 )); then
        nm="${_g20_fn_name:-<fn>}"
        for ((i = 1; i <= _g20_n_frees; i++)); do
            arg="${_g20_free_arg[i]}"
            if [[ "${_g20_free_persistent[i]}" == "1" ]] || _g20_is_persistent "$arg"; then
                if ! (( _g20_fn_has_pinned && _g20_fn_has_retired )); then
                    printf 'gate20:%s:%s\t%s:%d: cudaFree(%s) in resizable scratch function %s without pinned_by_graph/retired protection\n' \
                        "${_g20_rel}" "$nm" "${_g20_rel}" "${_g20_free_line[i]}" "$arg" "$nm"
                fi
            fi
        done
    fi
    _g20_reset_fn
}

_g20_record_ptr_decls() {
    local stmt="$1" is_stat=0 rest tok m
    local re_skip='^[[:blank:]]*(if|for|while|switch|return|else|case|sizeof|alignof)([^A-Za-z0-9_]|$)'
    local re_static='(^|[^A-Za-z0-9_])static([^A-Za-z0-9_]|$)'
    local re_ptr='\*[[:blank:]]*[A-Za-z_][A-Za-z0-9_]*'
    local re_decl1='^[[:blank:]]*(static[[:blank:]]+|const[[:blank:]]+|volatile[[:blank:]]+|unsigned[[:blank:]]+|signed[[:blank:]]+|struct[[:blank:]]+)*[A-Za-z_][A-Za-z0-9_:<>]*[[:blank:]]*[*]+[[:blank:]]*[A-Za-z_]'
    local re_decl2='^[[:blank:]]*(static[[:blank:]]+|const[[:blank:]]+|volatile[[:blank:]]+|unsigned[[:blank:]]+|signed[[:blank:]]+|struct[[:blank:]]+)*[A-Za-z_][A-Za-z0-9_:<>]*[[:blank:]]+[*][[:blank:]]*[A-Za-z_]'
    [[ "$stmt" =~ $re_skip ]] && return 0
    [[ "$stmt" =~ $re_static ]] && is_stat=1
    [[ "$stmt" =~ $re_ptr ]] || return 0
    if [[ "$stmt" =~ cudaFree[[:blank:]]*\( ]] || [[ "$stmt" =~ cudaMalloc[[:blank:]]*\( ]]; then return 0; fi
    if ! [[ "$stmt" =~ $re_decl1 ]] && ! [[ "$stmt" =~ $re_decl2 ]]; then return 0; fi
    rest="$stmt"
    while [[ "$rest" =~ $re_ptr ]]; do
        m="${BASH_REMATCH[0]}"
        tok="${m:1}"
        while [[ "$tok" == " "* || "$tok" == $'\t'* ]]; do tok="${tok:1}"; done
        if [[ -n "$tok" && "$tok" != "const" && "$tok" != "volatile" && "$tok" != "restrict" ]]; then
            if (( is_stat )); then
                _g20_static_ptrs["$tok"]=1
            else
                _g20_local_ptrs["$tok"]=1
            fi
        fi
        rest="${rest#*"$m"}"
    done
}

# Gate 20 scanner: prints gate20 hit lines.
_es_gate20_scan() {
    local root="$1"; shift
    local f rel raw clean code tmp_sig
    local FNR depth=0 prev_sig="" opens closes new_depth
    local re_ns='^[[:blank:]]*namespace([^A-Za-z0-9_]|$)'
    local re_hash='^[[:blank:]]*#'
    local re_struct='^[[:blank:]]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)'
    local re_dq='"([^"\\]|\\.)*"'
    local re_pinned1='pinned_by_graph'
    local re_pinned2='(^|[^A-Za-z0-9_])pinned([^A-Za-z0-9_]|$)'
    local re_if1='if[[:blank:]]*\([^;]*(cudaMalloc|cudaDeviceSynchronize|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[^;]*!=[[:blank:]]*cudaSuccess'
    local re_if2='if[[:blank:]]*\([^;]*(^|[^A-Za-z0-9_])err[[:blank:]]*!=[[:blank:]]*cudaSuccess'
    local re_if3='if[[:blank:]]*\([^;]*(cudaMalloc|cudaMemsetAsync|cudaMemcpyAsync|cudaMemcpy)[[:blank:]]*\('
    local re_if3b='\)[[:blank:]]*\{'
    local re_cudafree='cudaFree[[:blank:]]*\([^)]*\)'
    local lbrace='{' rbrace='}'
    _g20_reset_fn
    for f in "$@"; do
        if (( _g20_in_fn )); then _g20_finish_fn; fi
        _es_cb=0
        depth=0
        prev_sig=""
        _g20_reset_fn
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _g20_rel="$rel"; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            _es_blank_matches "$clean" "$re_dq" '""'; code="$_es_blank_out"
            if (( depth == 0 )); then
                if [[ "$code" =~ $re_hash || "$code" =~ $re_ns ]]; then
                    :
                elif [[ "$code" == *"("* && ! "$code" =~ $_ES_RE_SEMI ]]; then
                    tmp_sig="$code"
                    if [[ "$tmp_sig" == *"{"* ]]; then tmp_sig="${tmp_sig%%"{"*}"; fi
                    if [[ "$tmp_sig" =~ [A-Za-z_][A-Za-z0-9_]*[[:blank:]]*\( ]]; then
                        prev_sig="${BASH_REMATCH[0]}"
                        prev_sig="${prev_sig%(*}"
                        while [[ "$prev_sig" == *" " || "$prev_sig" == *$'\t' ]]; do prev_sig="${prev_sig%?}"; done
                    fi
                fi
            fi
            _es_count "$code" "$lbrace"; opens=$_es_count
            _es_count "$code" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            if (( depth == 0 && opens > 0 )) && [[ -n "$prev_sig" ]] && [[ ! "$code" =~ $re_struct ]]; then
                _g20_reset_fn
                _g20_in_fn=1
                _g20_fn_name="$prev_sig"
                prev_sig=""
            fi
            if (( _g20_in_fn )); then
                if [[ "$code" =~ cudaMalloc[[:blank:]]*\( ]]; then _g20_fn_has_malloc=1; fi
                if [[ "$code" =~ $re_pinned1 || "$code" =~ $re_pinned2 ]]; then _g20_fn_has_pinned=1; fi
                if [[ "$code" =~ retired || "$code" =~ Retired ]]; then _g20_fn_has_retired=1; fi
                if [[ "$code" =~ $re_if1 || "$code" =~ $re_if2 ]]; then
                    if (( opens > 0 )); then
                        _g20_err_sp=$((_g20_err_sp + 1)); _g20_err_stack[_g20_err_sp]=$((depth + 1))
                    else
                        _g20_in_err_single=1
                    fi
                elif [[ "$code" =~ $re_if3 ]] && [[ ! "$code" =~ $re_if3b ]]; then
                    _g20_in_err_if=1
                elif (( _g20_in_err_if )); then
                    if [[ "$code" =~ $_ES_RE_NCUDA ]]; then _g20_in_err_if=2; fi
                    if (( opens > 0 )); then
                        if (( _g20_in_err_if == 2 )); then
                            _g20_err_sp=$((_g20_err_sp + 1)); _g20_err_stack[_g20_err_sp]=$((depth + 1))
                        fi
                        _g20_in_err_if=0
                    elif [[ "$code" =~ $_ES_RE_SEMI ]]; then
                        _g20_in_err_if=0
                    fi
                fi
                _g20_record_ptr_decls "$code"
                if [[ "$code" =~ cudaFree[[:blank:]]*\( ]]; then
                    local in_err=0 rest arg call
                    if (( _g20_err_sp > 0 || _g20_in_err_single )); then in_err=1; fi
                    rest="$code"
                    while [[ "$rest" =~ $re_cudafree ]]; do
                        call="${BASH_REMATCH[0]}"
                        arg="$call"
                        if [[ "$arg" =~ ^cudaFree[[:blank:]]*\( ]]; then arg="${arg:${#BASH_REMATCH[0]}}"; fi
                        if [[ "$arg" == *")" ]]; then arg="${arg%?}"; fi
                        _es_trim "$arg"; arg="${_es_trimmed}"
                        if (( ! in_err )); then
                            _g20_n_frees=$((_g20_n_frees + 1))
                            _g20_free_line[_g20_n_frees]="$FNR"
                            _g20_free_arg[_g20_n_frees]="$arg"
                            if _g20_is_persistent "$arg"; then
                                _g20_free_persistent[_g20_n_frees]=1
                            else
                                _g20_free_persistent[_g20_n_frees]=0
                            fi
                        fi
                        rest="${rest#*"$call"}"
                    done
                fi
                if (( _g20_in_err_single )) && [[ "$code" =~ $_ES_RE_SEMI ]] && (( opens == 0 )); then _g20_in_err_single=0; fi
                while (( _g20_err_sp > 0 && new_depth < _g20_err_stack[_g20_err_sp] )); do _g20_err_sp=$((_g20_err_sp - 1)); done
            fi
            depth=$new_depth
            if (( depth <= 0 )); then
                depth=0
                if (( _g20_in_fn )); then _g20_finish_fn; fi
            fi
        done < "$f"
    done
    if (( _g20_in_fn )); then _g20_finish_fn; fi
}

# Gate 20: Whole-repo resizable CUDA scratch graph-lifetime retire
check_gate_20_cuda_scratch_graph_retire() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 20: missing ${kernels_dir}" >&2
        return 1
    fi

    local -a files=()
    _es_collect_sorted_files files "${kernels_dir}" -1 '*.cu'

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 20: scanned 0 .cu files under kernels/cuda/" >&2
        return 1
    fi

    local -a cand1=() cand_files=()
    _es_rg_prefilter 'cudaFree[[:space:]]*\(' cand1 "${files[@]}" || return 1
    _es_rg_prefilter 'cudaMalloc[[:space:]]*\(' cand_files "${cand1[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate20_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate20" \
        "Gate 20: un-pinned cudaFree() in resizable CUDA scratch function"
}

# Gate 21 scanner.
_es_gate21_is_excluded_fn() {
    local name="$1"
    [[ "$name" == free_nemochonk* ]] && return 0
    [[ "$name" == free_nc_* ]] && return 0
    case "$name" in nc_free_dev|nc_free_ptr_table_ref|nc_grow_dsa_buffer) return 0 ;; esac
    return 1
}

_es_gate21_scan() {
    local root="$1"; shift
    local f rel raw clean code sig
    local FNR depth=0 fn_name="" fn_has_invalidate=0 fn_has_stream_create=0 err_sp=0 defer_sp=0 nm
    local opens closes new_depth has_defer_open d_eff has_sync has_free private_ok
    local re_fn='^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+'
    local re_dq='"([^"\\]|\\.)*"'
    local re_sq="'([^'\\\\]|\\\\.)*'"
    local re_or='(^|[^A-Za-z0-9_])or[[:blank:]]*\{'
    local re_rc_if='if[[:blank:]]+rc[[:blank:]]*!=[[:blank:]]*0[[:blank:]]*\{'
    local re_defer='(^|[^A-Za-z0-9_])defer[[:blank:]]*\{'
    local re_stream_create='cuda\.stream_create(_non_blocking)?[[:blank:]]*\('
    local re_stream_sync='cuda\.stream_synchronize[[:blank:]]*\('
    local re_free='cuda\.free_device[[:blank:]]*\('
    local re_sync_before_free='cuda\.stream_synchronize[[:blank:]]*\(.*cuda\.free_device[[:blank:]]*\('
    local lbrace='{' rbrace='}'
    local -a err_stack=() defer_stack=() defer_has_sync=()
    for f in "$@"; do
        _es_cb=0
        FNR=0
        depth=0
        fn_name=""
        fn_has_invalidate=0
        fn_has_stream_create=0
        err_sp=0
        defer_sp=0
        err_stack=()
        defer_stack=()
        defer_has_sync=()
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            code="$clean"
            _es_blank_matches "$code" "$re_sq" "''"; code="$_es_blank_out"
            _es_blank_matches "$code" "$re_dq" '""'; code="$_es_blank_out"
            if (( depth == 0 )) && [[ "$code" =~ $re_fn ]]; then
                if [[ "$code" =~ ^[[:blank:]]*(pub[[:blank:]]+)?fn[[:blank:]]+ ]]; then
                    sig="${code:${#BASH_REMATCH[0]}}"
                else
                    sig="$code"
                fi
                if [[ "$sig" =~ $_ES_RE_RECV ]]; then sig="${sig:${#BASH_REMATCH[0]}}"; fi
                if [[ "$sig" == *"("* ]]; then sig="${sig%%"("*}"; fi
                _es_trim "$sig"; fn_name="${_es_trimmed}"
                fn_has_invalidate=0
                fn_has_stream_create=0
                err_sp=0
                defer_sp=0
                err_stack=()
                defer_stack=()
                defer_has_sync=()
            fi
            _es_count "$code" "$lbrace"; opens=$_es_count
            _es_count "$code" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            if [[ "$code" =~ $re_or || "$code" =~ $re_rc_if ]]; then
                err_sp=$((err_sp + 1)); err_stack[err_sp]=$((depth + 1))
            fi
            has_defer_open=0
            if [[ "$code" =~ $re_defer ]]; then
                has_defer_open=1
                defer_sp=$((defer_sp + 1))
                defer_stack[defer_sp]=$((depth + 1))
                defer_has_sync[defer_sp]=0
            fi
            if (( err_sp == 0 && defer_sp == 0 )) && [[ "$code" =~ $re_stream_create ]]; then
                fn_has_stream_create=1
            fi
            if [[ "$code" =~ invalidate_captured || "$code" =~ invalidate_nc_graphs_before_free ]]; then fn_has_invalidate=1; fi
            d_eff=$depth
            if (( has_defer_open )); then d_eff=$((depth + 1)); fi
            has_sync=0; has_free=0
            [[ "$code" =~ $re_stream_sync ]] && has_sync=1
            [[ "$code" =~ $re_free ]] && has_free=1
            if (( has_sync && defer_sp > 0 && err_sp == 0 && d_eff == defer_stack[defer_sp] && (! has_defer_open || opens == 1) )); then
                if (( ! has_free )) || [[ "$code" =~ $re_sync_before_free ]]; then
                    defer_has_sync[defer_sp]=1
                fi
            fi
            if (( has_free )); then
                nm="${fn_name:-<fn>}"
                private_ok=0
                if [[ "$rel" == "src/model/qwen4/infra/kernel_selftest_cli.v" && "$fn_name" == kst_* ]] &&
                   (( fn_has_stream_create && defer_sp > 0 && defer_has_sync[defer_sp] )); then
                    private_ok=1
                fi
                if ! _es_gate21_is_excluded_fn "$fn_name" && (( err_sp == 0 && ! fn_has_invalidate && ! private_ok )); then
                    printf 'gate21:%s:%s\t%s:%d: cuda.free_device() in %s without preceding invalidate_captured/invalidate_nc_graphs_before_free\n' "$rel" "$nm" "$rel" "$FNR" "$nm"
                fi
            fi
            if (( has_sync && has_free && defer_sp > 0 && err_sp == 0 && d_eff == defer_stack[defer_sp] && (! has_defer_open || opens == 1) )); then
                defer_has_sync[defer_sp]=1
            fi
            while (( err_sp > 0 && new_depth < err_stack[err_sp] )); do err_sp=$((err_sp - 1)); done
            while (( defer_sp > 0 && new_depth < defer_stack[defer_sp] )); do defer_sp=$((defer_sp - 1)); done
            depth=$new_depth
            if (( depth <= 0 )); then
                depth=0
                fn_name=""
                fn_has_invalidate=0
                fn_has_stream_create=0
                err_sp=0
                defer_sp=0
                err_stack=()
                defer_stack=()
                defer_has_sync=()
            fi
        done < "$f"
    done
}

# Gate 21: Whole-repo V cuda.free_device() graph invalidation
check_gate_21_v_free_device_graph_invalidate() {
    local root="$1"
    local model_dir="${root}/src/model"
    if [[ ! -d "${model_dir}" ]]; then
        echo "  [FAIL] Gate 21: missing ${model_dir}" >&2
        return 1
    fi

    local -a all_files=() files=()
    _es_collect_sorted_files all_files "${model_dir}" -1 '*.v'
    local f
    for f in "${all_files[@]}"; do
        [[ "${f##*/}" == *_test.v ]] && continue
        files+=("$f")
    done

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 21: scanned 0 prod src/model/**/*.v files" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter 'cuda\.free_device[[:space:]]*\(' cand_files "${files[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate21_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate21" \
        "Gate 21: un-invalidated cuda.free_device() in src/model/**/*.v"
}

# Gate 22 scanner.
_es_gate22_scan() {
    local root="$1"; shift
    local f rel raw c trimmed
    local n_lines=0 n_circ=0 fails=0
    local -a lines=() circ_ln=() circ_txt=()
    local i j lo hi has_ref
    local re_circ='(^|[^A-Za-z0-9_])assert[[:blank:]]+.*after[A-Za-z0-9_]*[[:blank:]]*==[[:blank:]]*.*before[A-Za-z0-9_]*'
    local re_assert='(assert|EXPECT|CHECK)'
    local re_ref='(ref|oracle|seq|v_last|vssm|verify_|rel_l2|max_err|!=)'
    local cur_rel=""
    _es_gate22_flush() {
        local i j lo hi has_ref
        for ((i = 1; i <= n_circ; i++)); do
            lo=$((circ_ln[i] - 20)); (( lo < 1 )) && lo=1
            hi=$((circ_ln[i] + 20)); (( hi > n_lines )) && hi=$n_lines
            has_ref=0
            for ((j = lo; j <= hi; j++)); do
                (( j == circ_ln[i] )) && continue
                if [[ "${lines[j]}" =~ $re_assert && "${lines[j]}" =~ $re_ref ]]; then
                    has_ref=1
                    break
                fi
            done
            if (( ! has_ref )); then
                printf '    %s:%d: circular assert without independent reference oracle nearby: %s\n' "$cur_rel" "${circ_ln[i]}" "${circ_txt[i]}"
                fails=$((fails + 1))
            fi
        done
        n_lines=0
        n_circ=0
        lines=()
        circ_ln=()
        circ_txt=()
    }
    for f in "$@"; do
        if [[ -n "$cur_rel" ]]; then _es_gate22_flush; fi
        cur_rel="$f"
        if [[ "$cur_rel" == "$root/"* ]]; then cur_rel="${cur_rel#"$root"/}"; fi
        _es_cb=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; c="$_es_clean"
            n_lines=$((n_lines + 1))
            lines[n_lines]="$c"
            if [[ "$c" =~ $re_circ ]]; then
                _es_trim "$raw"; trimmed="${_es_trimmed}"
                n_circ=$((n_circ + 1))
                circ_ln[n_circ]=$n_lines
                circ_txt[n_circ]="$trimmed"
            fi
        done < "$f"
    done
    if [[ -n "$cur_rel" ]]; then _es_gate22_flush; fi
    (( fails > 0 )) && return 1
    return 0
}

_es_file_has_re() {
    local file="$1" re="$2" line
    [[ -r "$file" ]] || return 2
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ $re ]]; then return 0; fi
    done < "$file"
    return 1
}

_es_file_has_re_ci() {
    local file="$1" re="$2" line
    [[ -r "$file" ]] || return 2
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line,,}"
        if [[ "$line" =~ $re ]]; then return 0; fi
    done < "$file"
    return 1
}

# Gate 22: Independent oracle / anti-circular-test guard
check_gate_22_independent_oracle() {
    local root="$1"
    local errs=""
    local -a test_files=() src_files=() cu_files=()
    local f
    if [[ -d "${root}/src" ]]; then
        _es_collect_sorted_files src_files "${root}/src" -1 '*_gpu_test.v'
        test_files+=("${src_files[@]}")
    fi
    if [[ -d "${root}/tests/cuda" ]]; then
        _es_collect_sorted_files cu_files "${root}/tests/cuda" -1 '*.cu'
        test_files+=("${cu_files[@]}")
    fi

    if [[ "${#test_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 22: scanned 0 GPU test files under src/ and tests/cuda/" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter 'assert[[:space:]]+.*after[A-Za-z0-9_]*[[:space:]]*==[[:space:]]*.*before' cand_files "${test_files[@]}" || return 1

    local circ=""
    if ! circ="$(_es_parallel_scan _es_gate22_scan "${root}" "${cand_files[@]}")"; then
        errs+="${circ}"$'\n'
    fi

    local mtp_t="${root}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v"
    if [[ ! -f "${mtp_t}" ]]; then
        errs+="    missing ${mtp_t}"$'\n'
    else
        if ! _es_file_has_re_ci "${mtp_t}" 'sequential.*(reference|oracle)|independent.*oracle' ||
           ! _es_file_has_re "${mtp_t}" 'assert[[:space:]]+.*(v_last_h|vssm_last|!=|seq_|ref_)'; then
            errs+="    src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v: missing live-state vs sequential-reference oracle assertions"$'\n'
        fi
    fi

    local gdp_t="${root}/src/cuda/ffi_nemochonk_gdp_dsa_batched_gpu_test.v"
    if [[ ! -f "${gdp_t}" ]]; then
        errs+="    missing ${gdp_t}"$'\n'
    else
        if ! _es_file_has_re "${gdp_t}" 'cpu_ref|nc_gd_rel_l2_f32|rel_l2' ||
           ! _es_file_has_re "${gdp_t}" 'assert[[:space:]]+.*(ref|rel_l2)'; then
            errs+="    src/cuda/ffi_nemochonk_gdp_dsa_batched_gpu_test.v: missing live-state vs CPU/reference oracle assertions"$'\n'
        fi
    fi

    if [[ -n "${errs}" ]]; then
        echo "  [FAIL] Gate 22: independent oracle / anti-circular-test violation:" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    return 0
}

# Gate 23 state and helpers.
_g23_reset_fn() {
    _g23_in_fn=0
    _g23_fn_name=""
    _g23_n_stat=0
    _g23_n_matmul=0
    _g23_n_locks=0
    _g23_stat_line=(); _g23_stat_sym=(); _g23_matmul_locked=()
    _g23_lock_depth=(); _g23_lock_unlocked=()
}

_g23_is_any_locked() {
    local k
    for ((k = 1; k <= _g23_n_locks; k++)); do
        if (( _g23_lock_depth[k] > 0 && ! _g23_lock_unlocked[k] )); then return 0; fi
    done
    return 1
}

_g23_finish_fn() {
    local i j any_unlk nm
    if (( _g23_n_stat > 0 && _g23_n_matmul > 0 )); then
        any_unlk=0
        for ((j = 1; j <= _g23_n_matmul; j++)); do
            if (( ! _g23_matmul_locked[j] )); then
                any_unlk=1
                break
            fi
        done
        if (( any_unlk )); then
            for ((i = 1; i <= _g23_n_stat; i++)); do
                nm="${_g23_fn_name:-<fn>}"
                printf 'gate23:%s:%s\t%s:%d: mutable static %s used in %s with matmul/cublas call outside stream-keyed slot or mutex lock\n' \
                    "${_g23_rel}" "${_g23_stat_sym[i]}" "${_g23_rel}" "${_g23_stat_line[i]}" "${_g23_stat_sym[i]}" "$nm"
            done
        fi
    fi
    _g23_reset_fn
}

# Gate 23 scanner.
_es_gate23_scan() {
    local root="$1"; shift
    local f rel raw clean code tmp_sig
    local FNR depth=0 prev_sig="" opens closes new_depth sym k
    local re_ns='^[[:blank:]]*(struct|class|enum|namespace|union)([^A-Za-z0-9_]|$)'
    local re_dq='"([^"\\]|\\.)*"'
    local re_lockguard='std::(lock_guard|unique_lock)[[:blank:]]*<[^>]*>[[:blank:]]*[A-Za-z_][A-Za-z0-9_]*'
    local re_unlock='\.unlock[[:blank:]]*\([[:blank:]]*\)'
    local re_lock='\.lock[[:blank:]]*\([[:blank:]]*\)'
    local re_static='(^|[^A-Za-z0-9_])static[[:blank:]]+'
    local re_const='(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)'
    local re_constexpr='(^|[^A-Za-z0-9_])constexpr([^A-Za-z0-9_]|$)'
    local re_2d='\[[^]]+\][[:blank:]]*\[[^]]+\]'
    local re_handles='(cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t)'
    local re_cache='[A-Za-z0-9_]*(PlanCache|LtCache|AlgoCache|DescCache)[A-Za-z0-9_]*[[:blank:]]+[A-Za-z_][A-Za-z0-9_]*[[:blank:]]*\['
    local re_matmul='(api\.matmul|cublasLtMatmul|cublasGemmEx|cublasSgemm|cublasHgemm|cublasGemmStridedBatchedEx)[[:blank:]]*\('
    local lbrace='{' rbrace='}'
    _g23_reset_fn
    for f in "$@"; do
        if (( _g23_in_fn )); then _g23_finish_fn; fi
        _es_cb=0
        depth=0
        prev_sig=""
        _g23_reset_fn
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _g23_rel="$rel"; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; clean="$_es_clean"
            [[ "$clean" =~ ^[[:blank:]]*$ ]] && continue
            _es_blank_matches "$clean" "$re_dq" '""'; code="$_es_blank_out"
            if (( depth == 0 )) && [[ "$code" == *"("* && ! "$code" =~ $_ES_RE_SEMI ]]; then
                tmp_sig="$code"
                if [[ "$tmp_sig" == *"{"* ]]; then tmp_sig="${tmp_sig%%"{"*}"; fi
                if [[ "$tmp_sig" =~ [A-Za-z_][A-Za-z0-9_]*[[:blank:]]*\( ]]; then
                    prev_sig="${BASH_REMATCH[0]}"
                    prev_sig="${prev_sig%(*}"
                    while [[ "$prev_sig" == *" " || "$prev_sig" == *$'\t' ]]; do prev_sig="${prev_sig%?}"; done
                fi
            fi
            _es_count "$code" "$lbrace"; opens=$_es_count
            _es_count "$code" "$rbrace"; closes=$_es_count
            new_depth=$((depth + opens - closes))
            if (( depth == 0 && opens > 0 )) && [[ -n "$prev_sig" ]] && [[ ! "$code" =~ $re_ns ]]; then
                _g23_reset_fn
                _g23_in_fn=1
                _g23_fn_name="$prev_sig"
                prev_sig=""
            fi
            if (( _g23_in_fn )); then
                if [[ "$code" =~ $re_lockguard ]]; then
                    _g23_n_locks=$((_g23_n_locks + 1))
                    _g23_lock_depth[_g23_n_locks]=$depth
                    _g23_lock_unlocked[_g23_n_locks]=0
                fi
                if [[ "$code" =~ $re_unlock ]]; then
                    for ((k = _g23_n_locks; k >= 1; k--)); do
                        if (( _g23_lock_depth[k] > 0 )); then
                            _g23_lock_unlocked[k]=1
                            break
                        fi
                    done
                fi
                if [[ "$code" =~ $re_lock ]]; then
                    for ((k = _g23_n_locks; k >= 1; k--)); do
                        if (( _g23_lock_depth[k] > 0 )); then
                            _g23_lock_unlocked[k]=0
                            break
                        fi
                    done
                fi
                if [[ "$code" =~ $re_static && ! "$code" =~ $re_const && ! "$code" =~ $re_constexpr && ! "$code" =~ $re_2d ]] &&
                   { [[ "$code" =~ $re_handles ]] || [[ "$code" =~ $re_cache ]]; }; then
                    tmp_sig="$code"
                    sym=""
                    # strip from first '=' or ';' (removing preceding blanks), then from first '['
                    local cut ch i
                    cut=-1
                    for ((i = 0; i < ${#tmp_sig}; i++)); do
                        ch="${tmp_sig:i:1}"
                        if [[ "$ch" == "=" || "$ch" == ";" ]]; then
                            cut=$i
                            break
                        fi
                    done
                    if (( cut >= 0 )); then
                        while (( cut > 0 )); do
                            ch="${tmp_sig:cut-1:1}"
                            if [[ "$ch" == " " || "$ch" == $'\t' ]]; then
                                cut=$((cut - 1))
                            else
                                break
                            fi
                        done
                        tmp_sig="${tmp_sig:0:cut}"
                    fi
                    for ((i = 0; i < ${#tmp_sig}; i++)); do
                        if [[ "${tmp_sig:i:1}" == "[" ]]; then
                            tmp_sig="${tmp_sig:0:i}"
                            break
                        fi
                    done
                    if [[ -z "$tmp_sig" ]]; then
                        sym=""
                    else
                        local last="${tmp_sig: -1}"
                        if [[ "$last" == " " || "$last" == $'\t' || "$last" == "*" || "$last" == "&" ]]; then
                            sym=""
                        else
                            local idx=-1
                            for ((i = 0; i < ${#tmp_sig}; i++)); do
                                ch="${tmp_sig:i:1}"
                                if [[ "$ch" == " " || "$ch" == $'\t' || "$ch" == "*" || "$ch" == "&" ]]; then idx=$i; fi
                            done
                            sym="${tmp_sig:idx+1}"
                        fi
                    fi
                    if [[ -n "$sym" ]]; then
                        _g23_n_stat=$((_g23_n_stat + 1))
                        _g23_stat_line[_g23_n_stat]=$FNR
                        _g23_stat_sym[_g23_n_stat]="$sym"
                    fi
                fi
                if [[ "$code" =~ $re_matmul ]]; then
                    _g23_n_matmul=$((_g23_n_matmul + 1))
                    if _g23_is_any_locked; then
                        _g23_matmul_locked[_g23_n_matmul]=1
                    else
                        _g23_matmul_locked[_g23_n_matmul]=0
                    fi
                fi
                for ((k = 1; k <= _g23_n_locks; k++)); do
                    if (( _g23_lock_depth[k] > 0 && new_depth < _g23_lock_depth[k] )); then _g23_lock_depth[k]=0; fi
                done
            fi
            depth=$new_depth
            if (( depth <= 0 )); then
                depth=0
                if (( _g23_in_fn )); then _g23_finish_fn; fi
            fi
        done < "$f"
    done
    if (( _g23_in_fn )); then _g23_finish_fn; fi
}

# Gate 23: Host-side per-device-only mutable static CUDA/cuBLAS/cuBLASLt handle/desc/plan cache guard
check_gate_23_host_static_handle_desc_guard() {
    local root="$1"
    local kernels_dir="${root}/kernels/cuda"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 23: missing ${kernels_dir}" >&2
        return 1
    fi

    local -a files=()
    _es_collect_sorted_files files "${kernels_dir}" -1 '*.cu'

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 23: scanned 0 .cu files under kernels/cuda/" >&2
        return 1
    fi

    local -a cand_files=()
    _es_rg_prefilter 'cublasHandle_t|cublasLtHandle_t|cublasLtMatmulDesc_t|cublasLtMatrixLayout_t|cublasLtMatmulPreference_t|cublasLtMatmulAlgo_t|cublasLtMatmulHeuristicResult_t|cudnnHandle_t|PlanCache|LtCache|AlgoCache|DescCache' cand_files "${files[@]}" || return 1

    local hits=""
    hits="$(_es_parallel_scan _es_gate23_scan "${root}" "${cand_files[@]}")"

    printf '%s' "${hits}" | es_check_legacy_debt_baseline "${root}" "gate23" \
        "Gate 23: host static per-device-only CUDA/cuBLAS handle/descriptor/plan cache unguarded during matmul"
}

# Gate 24a scanner.
_es_gate24a_scan() {
    local root="$1"; shift
    local f rel raw c trimmed fails=0 FNR=0
    local re_swallow='(propose_|commit_|forward_|verify_)[A-Za-z0-9_]*\(.*(^|[^A-Za-z0-9_])or[[:blank:]]*\{[[:blank:]]*(\[\][A-Za-z0-9_]+\{\}|nil|false|0)?[[:blank:]]*\}'
    local re_loop='(^[[:blank:]]*|\{[[:blank:]]*|;[[:blank:]]*)(_[[:blank:]]*=[[:blank:]]*)?[A-Za-z0-9_.]*loop_guard\.push_text_and_check[[:blank:]]*\('
    for f in "$@"; do
        rel="$f"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        _es_cb=0; FNR=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            FNR=$((FNR + 1))
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; c="$_es_clean"
            [[ "$c" =~ ^[[:blank:]]*$ ]] && continue
            if [[ "$c" =~ $re_swallow ]]; then
                _es_trim "$raw"; trimmed="${_es_trimmed}"
                printf '    %s:%d: silent error swallow on critical call: %s\n' "$rel" "$FNR" "$trimmed"
                fails=$((fails + 1))
            fi
            if [[ "$c" =~ $re_loop ]]; then
                _es_trim "$raw"; trimmed="${_es_trimmed}"
                printf '    %s:%d: discarded loop_guard.push_text_and_check() result: %s\n' "$rel" "$FNR" "$trimmed"
                fails=$((fails + 1))
            fi
        done < "$f"
    done
    (( fails > 0 )) && return 1
    return 0
}

# Gate 24b scanner.
_es_gate24b_scan() {
    local root="$1"; shift
    local f rel raw c prev="" has_xml=0 has_br_open=0 has_br_close=0 fails=0
    for f in "$@"; do
        if [[ -n "$prev" ]] && (( has_xml && ! (has_br_open && has_br_close) )); then
            rel="$prev"
            if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
            printf '    %s: references <think>/</think> without handling both [THINK] and [/THINK]\n' "$rel"
            fails=$((fails + 1))
        fi
        prev="$f"
        _es_cb=0
        has_xml=0
        has_br_open=0
        has_br_close=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            _es_nocr "$raw"; raw="${_es_nocr_val}"
            _es_strip_c_comments "$raw"; c="$_es_clean"
            if [[ "$c" == *"<think>"* || "$c" == *"</think>"* ]]; then has_xml=1; fi
            if [[ "$c" == *"[THINK]"* ]]; then has_br_open=1; fi
            if [[ "$c" == *"[/THINK]"* ]]; then has_br_close=1; fi
        done < "$f"
    done
    if [[ -n "$prev" ]] && (( has_xml && ! (has_br_open && has_br_close) )); then
        rel="$prev"
        if [[ "$rel" == "$root/"* ]]; then rel="${rel#"$root"/}"; fi
        printf '    %s: references <think>/</think> without handling both [THINK] and [/THINK]\n' "$rel"
        fails=$((fails + 1))
    fi
    (( fails > 0 )) && return 1
    return 0
}

# Gate 24: Zero silent model/server swallows & canonical thinking-tag dialect guard
check_gate_24_no_swallows_and_think_dialect() {
    local root="$1"
    local errs=""

    local -a sw_files=() th_files=() d_files=()
    local d f
    for d in "${root}/src/model" "${root}/src/server"; do
        [[ -d "$d" ]] || continue
        _es_collect_sorted_files d_files "$d" -1 '*.v'
        for f in "${d_files[@]}"; do
            [[ "${f##*/}" == *_test.v ]] && continue
            sw_files+=("$f")
        done
    done
    if [[ "${#sw_files[@]}" -gt 0 ]]; then
        local -a sw_cands=()
        _es_rg_prefilter 'propose_|commit_|forward_|verify_|loop_guard\.push_text_and_check' sw_cands "${sw_files[@]}" || return 1
        local sw_hits=""
        if ! sw_hits="$(_es_parallel_scan _es_gate24a_scan "${root}" "${sw_cands[@]}")"; then
            errs+="${sw_hits}"$'\n'
        fi
    fi

    for d in "${root}/src/server" "${root}/src/cognition"; do
        [[ -d "$d" ]] || continue
        th_files=()
        _es_collect_sorted_files d_files "$d" -1 '*.v'
        for f in "${d_files[@]}"; do
            [[ "${f##*/}" == *_test.v ]] && continue
            th_files+=("$f")
        done
        if [[ "${#th_files[@]}" -gt 0 ]]; then
            local -a th_cands=()
            _es_rg_prefilter '<think>|</think>' th_cands "${th_files[@]}" || return 1
            local th_hits=""
            if ! th_hits="$(_es_parallel_scan _es_gate24b_scan "${root}" "${th_cands[@]}")"; then
                errs+="${th_hits}"$'\n'
            fi
        fi
    done

    if [[ -n "${errs}" ]]; then
        echo "  [FAIL] Gate 24: silent swallow or single-dialect thinking-tag violation:" >&2
        printf '%s' "${errs}" >&2
        return 1
    fi
    return 0
}

run_runtime_safety_gates() {
    local root="$1"
    local fails=0
    local rt_tmp
    rt_tmp="$(mktemp -d)"
    es_gates_register_tmp "${rt_tmp}"

    local -a g_fns=(
        check_gate_17_stream_isolated_device_globals
        check_gate_18_gpu_fence_before_gpu_atomic
        check_gate_19_makefile_parallel_atomic
        check_gate_20_cuda_scratch_graph_retire
        check_gate_21_v_free_device_graph_invalidate
        check_gate_22_independent_oracle
        check_gate_23_host_static_handle_desc_guard
        check_gate_24_no_swallows_and_think_dialect
    )
    local -a g_msgs=(
        "  [PASS] Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation"
        "  [PASS] Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics"
        "  [PASS] Gate 19: Parallel/atomic/zero-bypass Makefile (MAKEFLAGS -j, xargs -P, .tmp+mv)"
        "  [PASS] Gate 20: Whole-repo resizable CUDA scratch pins & retires graph-captured pointers"
        "  [PASS] Gate 21: Whole-repo V cuda.free_device() guarded by graph invalidation"
        "  [PASS] Gate 22: Independent oracle & anti-circular-test guard"
        "  [PASS] Gate 23: Host static per-device CUDA/cuBLAS handle/desc/plan cache guard"
        "  [PASS] Gate 24: Zero silent swallows & canonical [THINK]/<think> dialect guard"
    )
    local -a pids=()
    local i
    for ((i = 0; i < ${#g_fns[@]}; i++)); do
        (
            set +e
            "${g_fns[i]}" "${root}" >"${rt_tmp}/${i}.out" 2>"${rt_tmp}/${i}.err"
            printf '%d\n' "$?" >"${rt_tmp}/${i}.rc"
            exit 0
        ) &
        pids+=($!)
    done
    local pid
    for pid in "${pids[@]}"; do wait "${pid}"; done

    local grc
    for ((i = 0; i < ${#g_fns[@]}; i++)); do
        [[ -s "${rt_tmp}/${i}.out" ]] && cat "${rt_tmp}/${i}.out"
        [[ -s "${rt_tmp}/${i}.err" ]] && cat "${rt_tmp}/${i}.err" >&2
        grc="$(cat "${rt_tmp}/${i}.rc" 2>/dev/null || echo 1)"
        if [[ "${grc}" -eq 0 ]]; then
            echo "${g_msgs[i]}"
        else
            fails=$((fails + 1))
        fi
    done

    rm -rf "${rt_tmp}"
    return "${fails}"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" && "${1:-}" == "--self-test" ]]; then
    _rt_gate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck source=/dev/null
    source "${_rt_gate_dir}/../release_integrity/common.sh"
    # shellcheck source=/dev/null
    source "${_rt_gate_dir}/runtime_safety_self_test.sh"
    _rt_rc=0
    run_runtime_safety_self_tests || _rt_rc=$?
    es_gates_cleanup_tmp
    exit "${_rt_rc}"
fi
