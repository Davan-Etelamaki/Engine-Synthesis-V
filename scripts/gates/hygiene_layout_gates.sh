# Scope: Source hygiene, layout, docblock, and monolith ratchet gates (Gates 14-16).
# Covers zero stub markers, repo layout/domain naming/docblocks, full-stack proofs, and <= 1500 LOC ratchet.
# Pure bash implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.

_ES_WS=$' \t'

_es_trim() {
    local s="$1"
    if [[ "$s" =~ ^[[:blank:]]* ]]; then
        s="${s#"${BASH_REMATCH[0]}"}"
    fi
    if [[ "$s" =~ [[:blank:]]*$ ]]; then
        s="${s%"${BASH_REMATCH[0]}"}"
    fi
    _ES_TRIMMED="$s"
}

_es_rtrim() {
    local s="$1"
    if [[ "$s" =~ [[:blank:]]*$ ]]; then
        s="${s%"${BASH_REMATCH[0]}"}"
    fi
    _ES_RTRIMMED="$s"
}

_es_order_paths() {
    local LC_ALL=C LC_COLLATE=C
    local -a src=("$@")
    local n=${#src[@]}
    if (( n <= 1 )); then
        _ES_ORDERED=("${src[@]}")
        return 0
    fi
    local width=1
    local -a dst=()
    local left mid hi i j
    while (( width < n )); do
        dst=()
        left=0
        while (( left < n )); do
            mid=$((left + width))
            (( mid > n )) && mid=$n
            hi=$((left + 2 * width))
            (( hi > n )) && hi=$n
            i=$left
            j=$mid
            while (( i < mid && j < hi )); do
                if [[ "${src[i]}" < "${src[j]}" || "${src[i]}" == "${src[j]}" ]]; then
                    dst+=("${src[i]}")
                    i=$((i + 1))
                else
                    dst+=("${src[j]}")
                    j=$((j + 1))
                fi
            done
            while (( i < mid )); do
                dst+=("${src[i]}")
                i=$((i + 1))
            done
            while (( j < hi )); do
                dst+=("${src[j]}")
                j=$((j + 1))
            done
            left=$((left + 2 * width))
        done
        src=("${dst[@]}")
        width=$((width * 2))
    done
    _ES_ORDERED=("${src[@]}")
}

# mode: gate14 | all | cu | vtest
_es_collect_files() {
    local dir="$1"
    local mode="$2"
    local outvar="$3"
    local -n _es_out="$outvar"
    local -a entries=()
    local had_null=0 had_dot=0
    shopt -q nullglob && had_null=1
    shopt -q dotglob && had_dot=1
    shopt -s nullglob dotglob
    entries=("${dir}"/*)
    (( had_null == 0 )) && shopt -u nullglob
    (( had_dot == 0 )) && shopt -u dotglob
    local entry bn
    for entry in "${entries[@]}"; do
        if [[ -L "${entry}" ]]; then
            continue
        fi
        if [[ -d "${entry}" ]]; then
            bn="${entry##*/}"
            if [[ "${mode}" == "gate14" ]]; then
                case "${bn}" in
                    tests|third_party|vendor|.git) continue ;;
                esac
            fi
            _es_collect_files "${entry}" "${mode}" "${outvar}"
        elif [[ -f "${entry}" ]]; then
            bn="${entry##*/}"
            case "${mode}" in
                gate14)
                    case "${bn}" in
                        *_test.v|*_test.cu|*_test.cuh|test_*) continue ;;
                    esac
                    case "${bn}" in
                        *.cu|*.cuh|*.v|*.c|*.h|*.cpp|*.hpp) _es_out+=("${entry}") ;;
                    esac
                    ;;
                all)
                    _es_out+=("${entry}")
                    ;;
                cu)
                    [[ "${bn}" == *.cu ]] && _es_out+=("${entry}")
                    ;;
                vtest)
                    [[ "${bn}" == *_test.v ]] && _es_out+=("${entry}")
                    ;;
            esac
        fi
    done
}

_es_match_word_cs() {
    local s="$1"
    local pat="$2"
    local re="(^|[^A-Za-z0-9_])(${pat})([^A-Za-z0-9_]|\$)"
    if [[ "${s}" =~ ${re} ]]; then
        _ES_WORD="${BASH_REMATCH[2]}"
        return 0
    fi
    _ES_WORD=""
    return 1
}

_es_match_word_ci() {
    local s="$1"
    local pat="$2"
    local had_ci=0
    local re="(^|[^A-Za-z0-9_])(${pat})([^A-Za-z0-9_]|\$)"
    shopt -q nocasematch && had_ci=1
    shopt -s nocasematch
    if [[ "${s}" =~ ${re} ]]; then
        _ES_WORD="${BASH_REMATCH[2]}"
        (( had_ci == 0 )) && shopt -u nocasematch
        return 0
    fi
    (( had_ci == 0 )) && shopt -u nocasematch
    _ES_WORD=""
    return 1
}

_es_strip_line() {
    local line="$1"
    local out="" i=0 n=${#line} ch nxt
    while (( i < n )); do
        ch="${line:i:1}"
        nxt=""
        if (( i + 1 < n )); then nxt="${line:i+1:1}"; fi
        if (( _ES_IN_BLOCK )); then
            if [[ "${ch}" == "*" && "${nxt}" == "/" ]]; then
                _ES_IN_BLOCK=0
                i=$((i + 2))
            else
                i=$((i + 1))
            fi
            continue
        fi
        if [[ -n "${_ES_IN_STR}" ]]; then
            out+="${ch}"
            if [[ "${ch}" == "\\" && $((i + 1)) -lt $n ]]; then
                out+="${nxt}"
                i=$((i + 2))
                continue
            fi
            if [[ "${ch}" == "${_ES_IN_STR}" ]]; then _ES_IN_STR=""; fi
            i=$((i + 1))
            continue
        fi
        if [[ "${ch}" == "/" && "${nxt}" == "/" ]]; then break; fi
        if [[ "${ch}" == "/" && "${nxt}" == "*" ]]; then
            _ES_IN_BLOCK=1
            i=$((i + 2))
            continue
        fi
        if [[ "${ch}" == "'" || "${ch}" == '"' ]]; then
            _ES_IN_STR="${ch}"
            out+="${ch}"
            i=$((i + 1))
            continue
        fi
        out+="${ch}"
        i=$((i + 1))
    done
    _ES_STRIPPED="${out}"
}

_es_scan_gate14() {
    local root="$1"
    shift
    local -a files=("$@")
    local total=${#files[@]}
    local LC_ALL=C
    local -a msgs=()
    local hits=0 f rel raw trimmed code m mc nr fh re
    local fh_re='^[[:blank:]]*(//|/\*)'
    for f in "${files[@]}"; do
        rel="$f"
        if [[ "${rel}" == "${root}/"* ]]; then rel="${rel#"${root}/"}"; fi
        _ES_IN_BLOCK=0
        _ES_IN_STR=""
        nr=0
        while IFS= read -r raw || [[ -n "${raw}" ]]; do
            nr=$((nr + 1))
            raw="${raw%$'\r'}"
            _es_strip_line "${raw}"
            code="${_ES_STRIPPED}"
            m=""
            if _es_match_word_cs "${raw}" "TODO|FIXME|HACK|STUB|NotImplementedException"; then
                m="${_ES_WORD}"
            elif _es_match_word_ci "${raw}" "todo|fixme|hack|not[ _-]+implemented"; then
                m="${_ES_WORD}"
            fi
            if [[ -n "${m}" ]]; then
                hits=$((hits + 1))
                if (( hits <= 40 )); then
                    _es_trim "${raw}"
                    trimmed="${_ES_TRIMMED}"
                    msgs+=("    - ${rel}:${nr}: banned stub marker '${m}': ${trimmed}")
                fi
                continue
            fi
            if _es_match_word_ci "${code}" "unimplemented"; then
                mc="${_ES_WORD}"
                hits=$((hits + 1))
                if (( hits <= 40 )); then
                    _es_trim "${raw}"
                    trimmed="${_ES_TRIMMED}"
                    msgs+=("    - ${rel}:${nr}: banned code marker '${mc}': ${trimmed}")
                fi
            fi
        done < "${f}"
    done
    if (( hits > 0 )); then
        printf '  [FAIL] Gate 14 (Zero stubs/placeholders: %d hit(s) in %d files):\n' "${hits}" "${total}"
        local lim="${hits}"
        (( lim > 40 )) && lim=40
        local i
        for ((i = 0; i < lim; i++)); do
            printf '%s\n' "${msgs[i]}"
        done
        if (( hits > 40 )); then
            printf '    ... (%d more)\n' "$((hits - 40))"
        fi
        return 1
    fi
    return 0
}

# Gate 14: Zero Stub / Placeholder Markers in Production Source
check_gate_14_zero_stubs() {
    local root="$1"
    local files=()
    local d f
    for d in "${root}/kernels/cuda" "${root}/src"; do
        [[ -d "${d}" ]] || continue
        local group=()
        _es_collect_files "${d}" "gate14" group
        if (( ${#group[@]} > 0 )); then
            _es_order_paths "${group[@]}"
            files+=("${_ES_ORDERED[@]}")
        fi
    done

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): 0 production files scanned under ${root}" >&2
        return 1
    fi

    local out=""
    out="$(_es_scan_gate14 "${root}" "${files[@]}" 2>&1)" || {
        printf '%s\n' "${out}" >&2
        return 1
    }
    return 0
}

# Gate 15: Repository Layout, Domain Naming & Header Docblocks
check_gate_15_repo_layout_naming_docblocks() {
    local root="$1"
    local total_scanned=0
    local cu_scanned=0
    local v_test_scanned=0
    local ffi_scanned=0
    local violations=()

    local d p bn rel
    local -a layout_files=()
    for d in "${root}/src" "${root}/tests"; do
        [[ -d "${d}" ]] || continue
        local group=()
        _es_collect_files "${d}" "all" group
        if (( ${#group[@]} > 0 )); then
            _es_order_paths "${group[@]}"
            layout_files+=("${_ES_ORDERED[@]}")
        fi
    done
    for p in "${layout_files[@]}"; do
        [[ -n "${p}" ]] || continue
        total_scanned=$((total_scanned + 1))
        bn="${p##*/}"
        rel="${p#"${root}/"}"
        case "${bn}" in
            *wave[0-9]*) violations+=("banned filename pattern '*wave[0-9]*': ${rel}") ;;
            *wave_nc*) violations+=("banned filename pattern '*wave_nc*': ${rel}") ;;
            *wave_e[0-9]*) violations+=("banned filename pattern '*wave_e[0-9]*': ${rel}") ;;
            *proof_audit*) violations+=("banned filename pattern '*proof_audit*': ${rel}") ;;
            *_audit_proofs*) violations+=("banned filename pattern '*_audit_proofs*': ${rel}") ;;
            *_full_coverage*) violations+=("banned filename pattern '*_full_coverage*': ${rel}") ;;
            test_hotpath_*_coverage*) violations+=("banned filename pattern 'test_hotpath_*_coverage*': ${rel}") ;;
        esac
    done

    if [[ "${total_scanned}" -eq 0 ]]; then
        echo "  [FAIL] Gate 15 (Layout/naming/docblocks): 0 files scanned under src/ and tests/ in ${root}" >&2
        return 1
    fi

    local tests_cuda="${root}/tests/cuda"
    local doc_check_files=()
    if [[ ! -d "${tests_cuda}" ]]; then
        violations+=("missing tests/cuda directory")
    else
        for p in "${tests_cuda}"/*; do
            [[ -f "${p}" ]] || continue
            bn="${p##*/}"
            if [[ ( "${bn}" == test_*.cu ) || ( "${bn}" == *.cuh ) ]]; then
                violations+=("loose file at tests/cuda/ root (move into domain subfolder): tests/cuda/${bn}")
            fi
        done

        local cu_files=()
        _es_collect_files "${tests_cuda}" "cu" cu_files
        if (( ${#cu_files[@]} > 0 )); then
            _es_order_paths "${cu_files[@]}"
            cu_files=("${_ES_ORDERED[@]}")
        fi
        for p in "${cu_files[@]}"; do
            [[ -n "${p}" ]] || continue
            rel="${p#"${tests_cuda}/"}"
            cu_scanned=$((cu_scanned + 1))
            local top_dir="${rel%%/*}"
            if [[ "${rel}" != */* ]]; then
                violations+=("tests/cuda file outside allowed domain subfolder: tests/cuda/${rel}")
            else
                case "${top_dir}" in
                    common|nemochonk|vision|gdn|kv|moe|gemv|draft|ops|diffusion) ;;
                    *) violations+=("tests/cuda file outside allowed domain subfolder: tests/cuda/${rel}") ;;
                esac
            fi
            doc_check_files+=("${p}")
        done
    fi

    if [[ "${cu_scanned}" -eq 0 ]]; then
        echo "  [FAIL] Gate 15 (Layout/naming/docblocks): 0 .cu files scanned under ${tests_cuda}" >&2
        return 1
    fi

    if [[ -d "${root}/src" ]]; then
        local vt_files=()
        _es_collect_files "${root}/src" "vtest" vt_files
        if (( ${#vt_files[@]} > 0 )); then
            _es_order_paths "${vt_files[@]}"
            vt_files=("${_ES_ORDERED[@]}")
        fi
        for p in "${vt_files[@]}"; do
            [[ -n "${p}" ]] || continue
            rel="${p#"${root}/"}"
            bn="${p##*/}"
            v_test_scanned=$((v_test_scanned + 1))
            if [[ "${rel}" == src/cuda/ffi_*_gpu_test.v ]]; then
                ffi_scanned=$((ffi_scanned + 1))
            fi
            doc_check_files+=("${p}")
        done
    fi

    if [[ "${#doc_check_files[@]}" -gt 0 ]]; then
        local doc_missing=""
        local doc_re='^[[:blank:]]*(//|/\*)'
        local line ln ok got eof
        for p in "${doc_check_files[@]}"; do
            ln=0
            ok=0
            got=0
            eof=0
            while (( ln < 5 && eof == 0 )); do
                if IFS= read -r line; then
                    :
                else
                    if [[ -z "${line}" ]]; then
                        break
                    fi
                    eof=1
                fi
                got=1
                ln=$((ln + 1))
                if [[ "${line}" =~ ${doc_re} ]]; then
                    ok=1
                fi
            done < "${p}"
            if (( got == 1 && ok == 0 )); then
                rel="${p#"${root}/"}"
                doc_missing+="${rel}"$'\n'
            fi
        done
        if [[ -n "${doc_missing}" ]]; then
            local mrel
            while IFS= read -r mrel; do
                [[ -n "${mrel}" ]] && violations+=("missing header docblock (// or /* in top 5 lines): ${mrel}")
            done <<< "${doc_missing}"
        fi
    fi

    if [[ "${#violations[@]}" -gt 0 ]]; then
        echo "  [FAIL] Gate 15 (Repo layout, naming & docblocks: ${#violations[@]} violation(s); scanned total=${total_scanned}, cu=${cu_scanned}, v_test=${v_test_scanned}, ffi=${ffi_scanned}):" >&2
        local i lim="${#violations[@]}"
        [[ "${lim}" -gt 40 ]] && lim=40
        for ((i = 0; i < lim; i++)); do
            echo "    - ${violations[${i}]}" >&2
        done
        if [[ "${#violations[@]}" -gt 40 ]]; then
            echo "    ... ($(( ${#violations[@]} - 40 )) more)" >&2
        fi
        return 1
    fi
    return 0
}

# Helper: extract a Makefile variable (with backslash continuations, stripping comments)
_es_parse_make_var() {
    local mk="$1"
    local var="$2"
    local LC_ALL=C
    local in_var=0 line trimmed cont out=""
    local start_re="^[${_ES_WS}]*${var}[${_ES_WS}]*[:+]?="
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        line="${line%%#*}"
        if (( in_var == 0 )); then
            if [[ "${line}" =~ ${start_re} ]]; then
                line="${line#*=}"
                _es_rtrim "${line}"
                trimmed="${_ES_RTRIMMED}"
                if [[ "${trimmed}" == *\\ ]]; then cont=1; else cont=0; fi
                trimmed="${trimmed%\\}"
                _es_trim "${trimmed}"
                trimmed="${_ES_TRIMMED}"
                if [[ -n "${trimmed}" ]]; then out+="${trimmed} "; fi
                in_var="${cont}"
            fi
        else
            _es_rtrim "${line}"
            trimmed="${_ES_RTRIMMED}"
            if [[ "${trimmed}" == *\\ ]]; then cont=1; else cont=0; fi
            trimmed="${trimmed%\\}"
            _es_trim "${trimmed}"
            trimmed="${_ES_TRIMMED}"
            if [[ -n "${trimmed}" ]]; then out+="${trimmed} "; fi
            if (( cont == 0 )); then in_var=0; fi
        fi
    done < "${mk}"
    printf '%s\n' "${out}"
}

_es_expand_make_var() {
    local root="$1"
    local var="$2"
    local LC_ALL=C
    local tmp line last="" had=0 re
    tmp="$(mktemp)" || return 1
    local rc=0
    timeout --foreground 15 make -r -R -p -q -C "${root}" .es_print_db_only_nonexistent </dev/null >"${tmp}" 2>/dev/null || rc=$?
    : "${rc}"
    re="^${var}[${_ES_WS}]*:?=[${_ES_WS}]*"
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re} ]]; then
            line="${line#"${BASH_REMATCH[0]}"}"
            last="${line}"
            had=1
        fi
    done < "${tmp}"
    rm -f "${tmp}"
    if (( had == 1 )); then
        printf '%s\n' "${last}"
    fi
    return 0
}

_es_strip_v_comments() {
    local file="$1"
    local LC_ALL=C
    local line rest out ps pl before_ps before_pl in_block=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        rest="${line}"
        out=""
        while [[ -n "${rest}" ]]; do
            if (( in_block )); then
                if [[ "${rest}" == *"*/"* ]]; then
                    rest="${rest#*"*/"}"
                    in_block=0
                else
                    rest=""
                    break
                fi
            else
                if [[ "${rest}" == *"/*"* ]]; then
                    before_ps="${rest%%"/*"*}"
                    ps=$(( ${#before_ps} + 1 ))
                else
                    ps=0
                fi
                if [[ "${rest}" == *"//"* ]]; then
                    before_pl="${rest%%"//"*}"
                    pl=$(( ${#before_pl} + 1 ))
                else
                    pl=0
                fi
                if (( pl > 0 && (ps == 0 || pl < ps) )); then
                    out+="${rest:0:pl-1}"
                    rest=""
                elif (( ps > 0 )); then
                    out+="${rest:0:ps-1}"
                    rest="${rest:ps+1}"
                    in_block=1
                else
                    out+="${rest}"
                    rest=""
                fi
            fi
        done
        printf '%s\n' "${out}"
    done < "${file}"
}

_es_has_token() {
    local haystack="$1"
    local needle="$2"
    local LC_ALL=C
    local rest="${haystack}" tok
    while [[ -n "${rest}" ]]; do
        if [[ "${rest}" =~ ^[[:blank:]]* ]]; then
            rest="${rest#"${BASH_REMATCH[0]}"}"
        fi
        [[ -z "${rest}" ]] && break
        if [[ "${rest}" =~ ^[^[:blank:]]* ]]; then
            tok="${BASH_REMATCH[0]}"
        else
            tok=""
        fi
        [[ "${tok}" == "${needle}" ]] && return 0
        rest="${rest#"${tok}"}"
    done
    return 1
}

_es_has_regex_lines() {
    local s="$1"
    local re="$2"
    local line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re} ]]; then return 0; fi
    done <<< "${s}"
    return 1
}

_es_has_literal_line() {
    local file="$1"
    local needle="$2"
    local line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ "${line}" == *"${needle}"* ]] && return 0
    done < "${file}"
    return 1
}

_es_has_literal_ci_line() {
    local file="$1"
    local needle="$2"
    local LC_ALL=C
    local line low_needle="${needle,,}"
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ "${line,,}" == *"${low_needle}"* ]] && return 0
    done < "${file}"
    return 1
}

_es_extract_tmg() {
    local mk="$1"
    local LC_ALL=C
    local line in_tmg=0 out=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ^test-model-gpu[${_ES_WS}]*: ]]; then
            in_tmg=1
            line="${line%%#*}"
            out+="${line} "
            continue
        fi
        if (( in_tmg == 0 )); then
            continue
        fi
        if [[ "${line:0:1}" == $'\t' || "${line}" =~ ^[${_ES_WS}]*$ ]]; then
            line="${line%%#*}"
            out+="${line} "
        else
            break
        fi
    done < "${mk}"
    printf '%s\n' "${out}"
}

_es_count_lines() {
    local f="$1"
    local n=0 line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        n=$((n + 1))
    done < "${f}"
    _ES_LOC="${n}"
}

# Gate 16: Full-Stack Proofs & Zero-New-Monolith Ratchet (> 1500 LOC)
check_gate_16_fullstack_proofs_and_monolith_ratchet() {
    local root="$1"
    local errors=()
    local mk="${root}/Makefile"
    local v_test_raw="" v_gpu_raw="" tmg_raw=""
    local ord_tok=$'\x73\x6f\x72\x74'
    local pat_shell='$(shell'
    local pat_wildcard='$(wildcard'
    local pat_ord='$('"${ord_tok}"

    if [[ ! -f "${mk}" ]]; then
        errors+=("missing Makefile")
    else
        v_test_raw="$(_es_parse_make_var "${mk}" "V_TEST_SRCS")"
        v_gpu_raw="$(_es_parse_make_var "${mk}" "V_GPU_TEST_SRCS")"
        tmg_raw="$(_es_extract_tmg "${mk}")"
    fi

    # 16a. Tokenizer differential test wiring & assertions
    local tk_rel="src/tokenizer/tekken_encode_test.v"
    local tk_path="${root}/${tk_rel}"
    if [[ ! -f "${tk_path}" ]]; then
        errors+=("missing required full-stack test: ${tk_rel}")
    else
        local tk_code
        tk_code="$(_es_strip_v_comments "${tk_path}")"
        if ! _es_has_regex_lines "${tk_code}" '0x[0-9a-fA-F]{4,}'; then
            errors+=("${tk_rel} missing hex test literal assertion (0x...)")
        fi
        if ! ( [[ "${tk_code}" == *"hello"* && "${tk_code}" == *"verbatim"* && "${tk_code}" == *"string"* ]] ); then
            errors+=("${tk_rel} missing ordinary-word assertions (hello, verbatim, string)")
        fi
        if ! [[ "${tk_code}" == *"allow_special"* ]]; then
            errors+=("${tk_rel} missing allow_special assertion")
        fi
        if ! _es_has_regex_lines "${tk_code}" 'assert[[:space:]].*(pretokenize_tekken(_spans)?|\.encode(_segments)?)[[:space:]]*\('; then
            errors+=("${tk_rel} missing production tokenizer call inside an assertion")
        fi
        if ! _es_has_regex_lines "${tk_code}" '(==[[:space:]]*\[|==[[:space:]]*\[u32|==[[:space:]]*u32\()'; then
            errors+=("${tk_rel} missing exact expected token/array comparison")
        fi
        if _es_has_regex_lines "${tk_code}" "!= ''|assert[[:space:]]+true([^A-Za-z0-9_]|\$)"; then
            errors+=("${tk_rel} contains tautological empty-string/true assertion")
        fi
        if ! _es_has_regex_lines "${tk_code}" 'assert[[:space:]].*(attack_ids|_ids|ids|got)[^=]*(==|>=|<=)[[:space:]]*u32\('; then
            errors+=("${tk_rel} missing allow_special encode behavior assertion against real token IDs")
        fi
    fi

    if [[ -f "${mk}" ]]; then
        local tk_wired=0
        if _es_has_token "${v_test_raw}" "${tk_rel}"; then
            tk_wired=1
        elif [[ "${v_test_raw}" == *"${pat_shell}"* || "${v_test_raw}" == *"${pat_wildcard}"* || "${v_test_raw}" == *"${pat_ord}"* ]]; then
            local expanded_vt
            expanded_vt="$(_es_expand_make_var "${root}" "V_TEST_SRCS")"
            if _es_has_token "${expanded_vt}" "${tk_rel}"; then
                tk_wired=1
            fi
        fi
        if [[ "${tk_wired}" -eq 0 ]]; then
            errors+=("${tk_rel} not listed or auto-discovered in Makefile V_TEST_SRCS")
        fi
    fi

    # 16b. MTP lifecycle GPU test wiring & transition assertions
    local mtp_rel="src/model/nemochonk_mtp_lifecycle_gpu_test.v"
    local mtp_path="${root}/${mtp_rel}"
    if [[ ! -f "${mtp_path}" ]]; then
        errors+=("missing required full-stack test: ${mtp_rel}")
    else
        local mtp_code
        mtp_code="$(_es_strip_v_comments "${mtp_path}")"
        if ! [[ "${mtp_code}" == *"pending_mtp"* ]]; then
            errors+=("${mtp_rel} missing pending_mtp lifecycle assertion")
        fi
        if ! ( _es_has_literal_ci_line "${mtp_path}" 'hole' && [[ "${mtp_code}" == *"mtp_dsa_kv_lens"* ]] ); then
            errors+=("${mtp_rel} missing hole-jump guard assertion (hole + mtp_dsa_kv_lens)")
        fi
        if ! ( _es_has_literal_ci_line "${mtp_path}" 'replay' && _es_has_literal_line "${mtp_path}" 'keep_end' ); then
            errors+=("${mtp_rel} missing fallback/partial replay assertion (replay + keep_end)")
        fi
        if ! _es_has_regex_lines "${mtp_code}" 'commit_nemochonk_verify_slot[[:space:]]*\('; then
            errors+=("${mtp_rel} missing production commit_nemochonk_verify_slot call")
        fi
        if ! _es_has_regex_lines "${mtp_code}" 'restore_nemochonk_slot[[:space:]]*\('; then
            errors+=("${mtp_rel} missing production restore_nemochonk_slot call")
        fi
        if ! _es_has_regex_lines "${mtp_code}" 'propose_nemochonk_mtp_draft[[:space:]]*\('; then
            errors+=("${mtp_rel} missing production propose_nemochonk_mtp_draft call")
        fi
        if ! _es_has_regex_lines "${mtp_code}" 'assert[[:space:]].*\.nc\.(mtp_dsa_kv_lens|pending_mtp_valid|pending_mtp_pos|dsa_kv_lens)'; then
            errors+=("${mtp_rel} missing assertion against production model state (.nc.*)")
        fi
        if _es_has_regex_lines "${mtp_code}" 'assert[[:space:]]+pending_mtp_valid|assert[[:space:]]+mtp_dsa_kv_lens|assert[[:space:]]+!allow_special'; then
            errors+=("${mtp_rel} contains tautological local-boolean assertion instead of production state")
        fi
    fi

    if [[ -f "${mk}" ]]; then
        local mtp_wired=0
        if _es_has_token "${tmg_raw}" "${mtp_rel}"; then
            mtp_wired=1
        elif _es_has_token "${tmg_raw}" '$(V_GPU_TEST_SRCS)' || _es_has_token "${tmg_raw}" '${V_GPU_TEST_SRCS}'; then
            if _es_has_token "${v_gpu_raw}" "${mtp_rel}"; then
                mtp_wired=1
            elif [[ "${v_gpu_raw}" == *"${pat_shell}"* || "${v_gpu_raw}" == *"${pat_wildcard}"* || "${v_gpu_raw}" == *"${pat_ord}"* ]]; then
                local expanded_vg
                expanded_vg="$(_es_expand_make_var "${root}" "V_GPU_TEST_SRCS")"
                if _es_has_token "${expanded_vg}" "${mtp_rel}"; then
                    mtp_wired=1
                fi
            fi
        fi
        if [[ "${mtp_wired}" -eq 0 ]]; then
            errors+=("${mtp_rel} not wired or auto-discovered into Makefile test-model-gpu target")
        fi
    fi

    # 16c. Zero-new-monolith ratchet (> 1500 LOC) scoped strictly to the 4 globs
    local scanned=()
    local seen="|"
    local p rp
    shopt -s nullglob
    for p in \
        "${root}"/kernels/cuda/nemochonk/* \
        "${root}"/src/model/nemochonk* \
        "${root}"/src/tokenizer/tekken* \
        "${root}"/tests/cuda/nemochonk/*; do
        [[ -f "${p}" ]] || continue
        rp="$(readlink -f "${p}" 2>/dev/null || echo "${p}")"
        [[ "${seen}" == *"|${rp}|"* ]] && continue
        seen+="${rp}|"
        scanned+=("${p}")
    done
    shopt -u nullglob

    if [[ "${#scanned[@]}" -eq 0 ]]; then
        errors+=("monolith ratchet scanned 0 files across guarded nemochonk/tekken globs")
    else
        local loc rel
        for p in "${scanned[@]}"; do
            _es_count_lines "${p}"
            loc="${_ES_LOC}"
            if [[ "${loc}" -gt 1500 ]]; then
                rel="${p#"${root}/"}"
                errors+=("monolith > 1500 LOC: ${rel} (${loc} lines)")
            fi
        done
    fi

    if [[ "${#errors[@]}" -gt 0 ]]; then
        echo "  [FAIL] Gate 16 (Full-stack proofs & monolith ratchet: ${#errors[@]} violation(s); scanned=${#scanned[@]}):" >&2
        local i lim="${#errors[@]}"
        [[ "${lim}" -gt 40 ]] && lim=40
        for ((i = 0; i < lim; i++)); do
            echo "    - ${errors[${i}]}" >&2
        done
        return 1
    fi
    return 0
}

_hl_make_gate15_fixture() {
    local dir="$1"
    mkdir -p "${dir}/tests/cuda/ops" "${dir}/src/cuda" "${dir}/src/ops"
    cat > "${dir}/tests/cuda/ops/test_clean_ops.cu" <<'EOF'
// Scope: Clean ops fixture for Gate 15 positive control.
int main() { return 0; }
EOF
    cat > "${dir}/src/cuda/ffi_clean_ops_gpu_test.v" <<'EOF'
// Scope: Clean FFI fixture for Gate 15 positive control.
module cuda
EOF
    cat > "${dir}/src/ops/clean_ops_test.v" <<'EOF'
// Scope: Clean non-FFI V test fixture for Gate 15 positive control.
module ops
fn test_clean_ops() { assert true }
EOF
}

_hl_make_gate16_fixture() {
    local dir="$1"
    mkdir -p "${dir}/src/tokenizer" "${dir}/src/model"
    printf 'V_TEST_SRCS := src/tokenizer/tekken_encode_test.v\n' > "${dir}/Makefile"
    printf 'V_GPU_TEST_SRCS := src/model/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${dir}/Makefile"
    printf 'test-model-gpu: bin/libes_kernels.so\n\t$(V) test src/model/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${dir}/Makefile"
    cat > "${dir}/src/tokenizer/tekken_encode_test.v" <<'EOF'
// Scope: Tokenizer differential fixture with hex literals and real token IDs.
module tokenizer
fn test_fixture() {
	assert pretokenize_tekken('hello verbatim string') == [u32(0x04a7780b)]
	attack_ids := pretokenize_tekken('x', allow_special)
	assert attack_ids == u32(7)
}
EOF
    cat > "${dir}/src/model/nemochonk_mtp_lifecycle_gpu_test.v" <<'EOF'
// Scope: MTP lifecycle fixture with pending_mtp, hole jump and replay keep_end.
module model
fn test_mtp_fixture() {
	a := commit_nemochonk_verify_slot(0)
	_ = a
	b := restore_nemochonk_slot(0)
	_ = b
	c := propose_nemochonk_mtp_draft(0)
	_ = c
	assert model_state.nc.mtp_dsa_kv_lens >= 0
	assert model_state.nc.pending_mtp_valid
}
EOF
}

_hl_run_self_test() {
    set -euo pipefail
    local base="${_HL_SELFTEST_DIR}"
    local rc=0

    local pos14="${base}/pos14"
    mkdir -p "${pos14}/src/config"
    cat > "${pos14}/src/config/guard.v" <<'EOF'
module config
// rejects unimplemented codecs at startup
fn check_codec(raw string) bool { return raw == 'fp16' }
EOF
    if ! check_gate_14_zero_stubs "${pos14}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 14 positive control tripped RED" >&2
        return 1
    fi

    local sab14a="${base}/sab14a"
    mkdir -p "${sab14a}/kernels/cuda/ops"
    cat > "${sab14a}/kernels/cuda/ops/stub_todo.cu" <<'EOF'
// TODO: implement real kernel
__global__ void k(float* x) { x[0] = 1.0f; }
EOF
    if check_gate_14_zero_stubs "${sab14a}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 14 sabotage marker arm did not trip RED" >&2
        return 1
    fi

    local sab14b="${base}/sab14b"
    mkdir -p "${sab14b}/src/model"
    cat > "${sab14b}/src/model/stub_fn.v" <<'EOF'
module model
fn f() ! { return error('not implemented') }
EOF
    if check_gate_14_zero_stubs "${sab14b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 14 sabotage code arm did not trip RED" >&2
        return 1
    fi

    local sab14c="${base}/sab14c"
    mkdir -p "${sab14c}"
    if check_gate_14_zero_stubs "${sab14c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 14 empty-root arm did not trip RED" >&2
        return 1
    fi

    local pos15="${base}/pos15"
    _hl_make_gate15_fixture "${pos15}"
    if ! check_gate_15_repo_layout_naming_docblocks "${pos15}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 15 positive control tripped RED" >&2
        return 1
    fi

    local sab15a="${base}/sab15a"
    _hl_make_gate15_fixture "${sab15a}"
    printf '// Scope: wave fixture\nint main() { return 0; }\n' > "${sab15a}/tests/cuda/ops/test_wave99_foo.cu"
    if check_gate_15_repo_layout_naming_docblocks "${sab15a}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 15 banned filename arm did not trip RED" >&2
        return 1
    fi

    local sab15b="${base}/sab15b"
    _hl_make_gate15_fixture "${sab15b}"
    printf '// Scope: loose fixture\nint main() { return 0; }\n' > "${sab15b}/tests/cuda/test_loose.cu"
    if check_gate_15_repo_layout_naming_docblocks "${sab15b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 15 loose root arm did not trip RED" >&2
        return 1
    fi

    local sab15c="${base}/sab15c"
    _hl_make_gate15_fixture "${sab15c}"
    printf '#include <cstdio>\nint main() { return 0; }\n' > "${sab15c}/tests/cuda/ops/test_nodoc.cu"
    if check_gate_15_repo_layout_naming_docblocks "${sab15c}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 15 missing docblock arm did not trip RED" >&2
        return 1
    fi

    local pos16="${base}/pos16"
    _hl_make_gate16_fixture "${pos16}"
    if ! check_gate_16_fullstack_proofs_and_monolith_ratchet "${pos16}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 16 positive control tripped RED" >&2
        return 1
    fi

    local sab16a="${base}/sab16a"
    _hl_make_gate16_fixture "${sab16a}"
    printf 'V_TEST_SRCS := src/tokenizer/other_test.v\n' > "${sab16a}/Makefile"
    printf 'V_GPU_TEST_SRCS := src/model/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${sab16a}/Makefile"
    printf 'test-model-gpu: bin/libes_kernels.so\n\t$(V) test src/model/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${sab16a}/Makefile"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${sab16a}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 16 unwired tokenizer arm did not trip RED" >&2
        return 1
    fi

    local sab16b="${base}/sab16b"
    _hl_make_gate16_fixture "${sab16b}"
    local i
    : > "${sab16b}/src/model/nemochonk_bloat.v"
    for ((i = 0; i < 1501; i++)); do
        printf '// nemochonk bloat line\n' >> "${sab16b}/src/model/nemochonk_bloat.v"
    done
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${sab16b}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Gate 16 monolith arm did not trip RED" >&2
        return 1
    fi

    echo "[PASS] hygiene_layout_gates.sh --self-test (Gate 14/15/16 positive + sabotage arms GREEN)"
    return "${rc}"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" && "${1:-}" == "--self-test" ]]; then
    _HL_SELFTEST_DIR="$(mktemp -d)"
    trap 'rm -rf "${_HL_SELFTEST_DIR:-}"' EXIT
    _hl_run_self_test || exit $?
    exit 0
fi
