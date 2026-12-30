# full_coverage_helpers.sh — Pure-Bash collection, scanning, matching, and route-extraction helpers.
# Sourced by scripts/check_full_coverage_gate.sh (do not execute directly).

set -o pipefail
order_strings() {
    local arr_name="$1"
    local -n arr="$arr_name"
    (( ${#arr[@]} > 1 )) || return 0
    local -a _sorted=()
    mapfile -t _sorted < <(printf '%s\n' "${arr[@]}" | LC_ALL=C sort)
    arr=("${_sorted[@]}")
}
list_entries_ordered() {
    local dir="$1"
    local out_name="$2"
    local mode="${3:-f}"
    local -n out_arr="$out_name"
    out_arr=()
    [[ -d "${dir}" ]] || return 0
    if [[ "${mode}" == "f" ]]; then
        mapfile -t out_arr < <(find -P "${dir}" -mindepth 1 -type f -print | LC_ALL=C sort)
    else
        mapfile -t out_arr < <(find -P "${dir}" -mindepth 1 -print | LC_ALL=C sort)
    fi
}
output_has_line_regex() {
    local text="$1"
    local pattern="$2"
    local line
    while IFS= read -r line; do
        if [[ "${line}" =~ ${pattern} ]]; then
            return 0
        fi
    done <<< "${text}"
    return 1
}
output_has_line_exact() {
    local text="$1"
    local needle="$2"
    local line
    while IFS= read -r line; do
        if [[ "${line}" == "${needle}" ]]; then
            return 0
        fi
    done <<< "${text}"
    return 1
}
output_contains_fixed() {
    local text="$1"
    local needle="$2"
    [[ "${text}" == *"${needle}"* ]]
}
format_pct2_ratio() {
    local e="$1"
    local t="$2"
    local e_num=0
    local t_num=0
    if [[ "${e}" =~ ^[0-9]+$ ]]; then
        e_num=$((10#${e}))
    fi
    if [[ "${t}" =~ ^[0-9]+$ ]]; then
        t_num=$((10#${t}))
    fi
    if (( t_num <= 0 )); then
        printf '0.00'
        return
    fi
    local scaled=$(( e_num * 10000 ))
    local q=$(( scaled / t_num ))
    local r=$(( scaled % t_num ))
    local twice=$(( r * 2 ))
    if (( twice > t_num )); then
        q=$((q + 1))
    elif (( twice == t_num && (q % 2) == 1 )); then
        q=$((q + 1))
    fi
    printf '%d.%02d' "$(( q / 100 ))" "$(( q % 100 ))"
}
decimal_lt() {
    local a="$1"
    local b="$2"
    local ai="${a%%.*}"
    local af=""
    local bi="${b%%.*}"
    local bf=""
    [[ "${a}" == *.* ]] && af="${a#*.}"
    [[ "${b}" == *.* ]] && bf="${b#*.}"
    [[ -n "${ai}" ]] || ai="0"
    [[ -n "${bi}" ]] || bi="0"
    while [[ ${#ai} -gt 1 && "${ai:0:1}" == "0" ]]; do ai="${ai:1}"; done
    while [[ ${#bi} -gt 1 && "${bi:0:1}" == "0" ]]; do bi="${bi:1}"; done
    if [[ ${#ai} -lt ${#bi} ]]; then
        return 0
    fi
    if [[ ${#ai} -gt ${#bi} ]]; then
        return 1
    fi
    if [[ "${ai}" != "${bi}" ]]; then
        [[ "${ai}" < "${bi}" ]]
        return
    fi
    local maxlen="${#af}"
    (( ${#bf} > maxlen )) && maxlen="${#bf}"
    while [[ ${#af} -lt ${maxlen} ]]; do af+="0"; done
    while [[ ${#bf} -lt ${maxlen} ]]; do bf+="0"; done
    [[ "${af}" < "${bf}" ]]
}
MATCH_LINES=()
SEARCH_RC=1
scan_paths_regex() {
    local arr_name="$1"
    local pattern="$2"
    local -n paths="$arr_name"
    MATCH_LINES=()
    SEARCH_RC=1
    local -a grep_targets=()
    local p
    for p in "${paths[@]}"; do
        if [[ -L "${p}" ]]; then
            continue
        elif [[ -d "${p}" ]]; then
            if [[ ! -r "${p}" ]]; then
                SEARCH_RC=2
                continue
            fi
            grep_targets+=("${p}")
        elif [[ -f "${p}" ]]; then
            if [[ ! -r "${p}" ]]; then
                SEARCH_RC=2
                continue
            fi
            grep_targets+=("${p}")
        elif [[ -e "${p}" ]]; then
            continue
        else
            SEARCH_RC=2
        fi
    done
    if (( ${#grep_targets[@]} == 0 )); then
        return "${SEARCH_RC}"
    fi
    local grc=0 gout=""
    gout="$(LC_ALL=C grep -rnEH -I -- "${pattern}" "${grep_targets[@]}" 2>/dev/null)" || grc=$?
    if (( grc >= 2 )); then
        SEARCH_RC=2
        return 2
    fi
    if (( grc == 0 )) && [[ -n "${gout}" ]]; then
        mapfile -t MATCH_LINES <<< "${gout}"
        if (( SEARCH_RC != 2 )); then
            SEARCH_RC=0
        fi
    fi
    return "${SEARCH_RC}"
}
remove_word_token() {
    local s="$1"
    local tok="$2"
    local out=""
    local bclass='[^A-Za-z0-9_]'
    local re="(^|${bclass})${tok}(${bclass}|$)"
    local m0 b1 b2 pre
    while [[ "${s}" =~ ${re} ]]; do
        m0="${BASH_REMATCH[0]}"
        b1="${BASH_REMATCH[1]}"
        b2="${BASH_REMATCH[2]}"
        pre="${s%%"${m0}"*}"
        out+="${pre}${b1}${b2}"
        s="${s:$(( ${#pre} + ${#m0} ))}"
    done
    out+="${s}"
    printf '%s' "${out}"
}
file_has_exact_line() {
    local file="$1"
    local needle="$2"
    [[ -f "${file}" && -r "${file}" ]] || return 1
    local grc=0
    LC_ALL=C grep -Fxq -- "${needle}" "${file}" 2>/dev/null || grc=$?
    if (( grc == 0 )); then
        return 0
    elif (( grc == 1 )); then
        return 1
    fi
    return "${grc}"
}
REQUIRED_TESTS_BLOCK=""
extract_required_tests_block() {
    local file="$1"
    local line
    REQUIRED_TESTS_BLOCK=""
    [[ -f "${file}" && -r "${file}" ]] || return 0
    local in_blk=0
    local -a lines=()
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! in_blk )); then
            if [[ "${line}" == *"required_tests=("* ]]; then
                in_blk=1
            fi
            continue
        fi
        if [[ "${line}" =~ ^[[:space:]]*\) ]]; then
            break
        fi
        lines+=("${line}")
    done < "${file}"
    if (( ${#lines[@]} > 0 )); then
        REQUIRED_TESTS_BLOCK="$(printf '%s\n' "${lines[@]}")"
    fi
}
extract_canonical_ops() {
    local file="$1"
    local out_name="$2"
    local -n out_arr="$out_name"
    out_arr=()
    local line in_fn=0 seg
    local sq="'"
    local op_re="op:[[:space:]]*'[^']+'"
    [[ -f "${file}" && -r "${file}" ]] || return 0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! in_fn )); then
            if [[ "${line}" == *"pub fn canonical_image_op_schemas("* ]]; then
                in_fn=1
            fi
            continue
        fi
        if [[ "${line}" == "}"* ]]; then
            break
        fi
        if [[ "${line}" =~ ${op_re} ]]; then
            seg="${BASH_REMATCH[0]}"
            seg="${seg#op:}"
            while [[ "${seg}" == [[:space:]]* ]]; do
                seg="${seg#?}"
            done
            seg="${seg#"${sq}"}"
            seg="${seg%"${sq}"}"
            out_arr+=("${seg}")
        fi
    done < "${file}"
}
extract_agent_tools() {
    local file="$1"
    local out_name="$2"
    local -n out_arr="$out_name"
    out_arr=()
    local line in_arr=0 seg
    local start_re='const image_agent_known_tool_names[[:space:]]*=[[:space:]]*\['
    local item_re="'[^']+'"
    [[ -f "${file}" && -r "${file}" ]] || return 0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if (( ! in_arr )); then
            if [[ "${line}" =~ ${start_re} ]]; then
                in_arr=1
            fi
            continue
        fi
        if [[ "${line}" =~ ^[[:space:]]*\] ]]; then
            break
        fi
        if [[ "${line}" =~ ${item_re} ]]; then
            seg="${BASH_REMATCH[0]}"
            out_arr+=("${seg:1:${#seg}-2}")
        fi
    done < "${file}"
}
fast_verify_collect_all_ok() {
    local fv_file="$1"
    local repo_root="$2"
    local expected_arr_name="$3"
    local -n expected_arr="${expected_arr_name}"
    [[ -f "${fv_file}" && -r "${fv_file}" && -d "${repo_root}" ]] || return 1
    local raw="" rc=0
    raw="$(bash "${fv_file}" --all --cuda --list-tests --repo "${repo_root}" 2>/dev/null)" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        return 1
    fi
    local -a actual_arr=()
    local line=""
    while IFS= read -r line; do
        [[ -n "${line}" ]] || continue
        actual_arr+=("${line}")
    done <<< "${raw}"
    order_strings actual_arr
    if (( ${#actual_arr[@]} != ${#expected_arr[@]} )); then
        return 1
    fi
    local i
    for ((i = 0; i < ${#expected_arr[@]}; i++)); do
        if [[ "${actual_arr[i]}" != "${expected_arr[i]}" ]]; then
            return 1
        fi
    done
    return 0
}

declare -A ROUTE_SEEN=()
emit_route_line() {
    local raw="$1"
    local is_prefix="${2:-0}"
    local t="${raw}"
    while [[ "${t}" == [[:space:]]* ]]; do t="${t#?}"; done
    while [[ "${t}" == *[[:space:]] ]]; do t="${t%?}"; done
    if [[ -z "${t}" || "${t:0:1}" != "/" ]]; then
        return 0
    fi
    local norm="${t}"
    if (( is_prefix == 1 && ${#t} > 1 )) && [[ "${t: -1}" == "/" ]]; then
        norm="${t}sweep-test-id"
    fi
    if [[ -z "${ROUTE_SEEN["${norm}"]+x}" ]]; then
        ROUTE_SEEN["${norm}"]=1
        printf '%s\n' "${norm}"
    fi
}
extract_sq_paths_line() {
    local s="$1"
    local sq="'"
    local len="${#s}" i=0 ch start j lit
    while (( i < len )); do
        ch="${s:i:1}"
        if [[ "${ch}" == "/" ]] && (( i + 1 < len )) && [[ "${s:i+1:1}" == "/" ]]; then
            break
        fi
        if [[ "${ch}" == "${sq}" ]]; then
            start=$((i + 1))
            j="${start}"
            while (( j < len )) && [[ "${s:j:1}" != "${sq}" ]]; do
                j=$((j + 1))
            done
            if (( j < len )); then
                lit="${s:start:j-start}"
                if [[ "${lit:0:1}" == "/" ]]; then
                    emit_route_line "${lit}" 0
                fi
                i=$((j + 1))
                continue
            fi
        fi
        i=$((i + 1))
    done
}
extract_starts_with_line() {
    local rem="$1"
    local sq="'"
    local pat="starts_with('/"
    local prefix="starts_with('"
    local pre idx after lit
    while [[ "${rem}" == *"${pat}"* ]]; do
        pre="${rem%%"${pat}"*}"
        idx="${#pre}"
        after="${rem:$(( idx + ${#prefix} ))}"
        if [[ "${after}" != *"${sq}"* ]]; then
            break
        fi
        lit="${after%%"${sq}"*}"
        emit_route_line "${lit}" 1
        rem="${after#*"${sq}"}"
    done
}
extract_routes_from_file() {
    local file="$1"
    local fn_sig="$2"
    local sq="'"
    local in_block_comment=0
    local in_fn=0 in_match=0 in_else=0
    local match_depth=0 else_depth=0 collecting_arm=0
    local raw_line clean_line line len i ch nx in_sq in_dq out
    local delta s2 head
    [[ -f "${file}" && -r "${file}" ]] || return 2
    declare -A ROUTE_SEEN=()
    while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
        raw_line="${raw_line%$'\r'}"
        s2="${raw_line}"
        len="${#s2}"
        i=0
        in_sq=0
        in_dq=0
        out=""
        while (( i < len )); do
            ch="${s2:i:1}"
            nx=""
            (( i + 1 < len )) && nx="${s2:i+1:1}"
            if (( in_block_comment )); then
                if [[ "${ch}" == "*" && "${nx}" == "/" ]]; then
                    in_block_comment=0
                    i=$((i + 2))
                    out+=" "
                else
                    i=$((i + 1))
                fi
                continue
            fi
            if (( ! in_sq && ! in_dq )); then
                if [[ "${ch}" == "/" && "${nx}" == "/" ]]; then
                    break
                fi
                if [[ "${ch}" == "/" && "${nx}" == "*" ]]; then
                    in_block_comment=1
                    i=$((i + 2))
                    continue
                fi
            fi
            if [[ "${ch}" == "\\" ]] && (( in_sq || in_dq )); then
                out+="${ch}${nx}"
                i=$((i + 2))
                continue
            fi
            if [[ "${ch}" == "${sq}" ]] && (( ! in_dq )); then
                in_sq=$((1 - in_sq))
            elif [[ "${ch}" == '"' ]] && (( ! in_sq )); then
                in_dq=$((1 - in_dq))
            fi
            out+="${ch}"
            i=$((i + 1))
        done
        clean_line="${out}"
        line="${clean_line}"
        while [[ "${line}" == [[:space:]]* ]]; do line="${line#?}"; done
        while [[ "${line}" == *[[:space:]] ]]; do line="${line%?}"; done
        if [[ -z "${line}" ]]; then
            continue
        fi
        if (( ! in_fn )); then
            if [[ "${clean_line}" == *"${fn_sig}"* ]]; then
                in_fn=1
            fi
            continue
        fi
        if (( ! in_match )); then
            if [[ "${line}" == "match path"* && "${line}" == *"{"* ]]; then
                in_match=1
                match_depth=1
            fi
            continue
        fi
        s2="${line}"
        len="${#s2}"
        i=0
        in_sq=0
        in_dq=0
        delta=0
        while (( i < len )); do
            ch="${s2:i:1}"
            nx=""
            (( i + 1 < len )) && nx="${s2:i+1:1}"
            if (( ! in_sq && ! in_dq )) && [[ "${ch}" == "/" ]] && (( i + 1 < len )) && [[ "${nx}" == "/" ]]; then
                break
            fi
            if [[ "${ch}" == "\\" ]] && (( in_sq || in_dq )); then
                i=$((i + 2))
                continue
            fi
            if [[ "${ch}" == "${sq}" ]] && (( ! in_dq )); then
                in_sq=$((1 - in_sq))
            elif [[ "${ch}" == '"' ]] && (( ! in_sq )); then
                in_dq=$((1 - in_dq))
            elif (( ! in_sq && ! in_dq )); then
                if [[ "${ch}" == "{" ]]; then
                    delta=$((delta + 1))
                elif [[ "${ch}" == "}" ]]; then
                    delta=$((delta - 1))
                fi
            fi
            i=$((i + 1))
        done
        if (( ! in_else && match_depth == 1 )); then
            if [[ "${line}" == "else {"* || "${line}" == "else{" ]]; then
                in_else=1
                else_depth=$((match_depth + delta))
                match_depth=$((match_depth + delta))
                collecting_arm=0
                continue
            fi
            if [[ "${line}" == "${sq}/"* ]] || (( collecting_arm )); then
                if [[ "${line}" == *"{"* ]]; then
                    head="${line%%"{"*}"
                    collecting_arm=0
                else
                    head="${line}"
                    collecting_arm=1
                fi
                extract_sq_paths_line "${head}"
            fi
        elif (( in_else )) && [[ "${line}" == *"starts_with('/"* ]]; then
            extract_starts_with_line "${line}"
        fi
        match_depth=$((match_depth + delta))
        if (( in_else && match_depth < else_depth )); then
            in_else=0
        fi
        if (( match_depth <= 0 )); then
            break
        fi
    done < "${file}"
    if (( ! in_fn )); then
        echo "ERROR: function signature not found: ${fn_sig}" >&2
        return 2
    fi
    if (( ! in_match )); then
        echo "ERROR: match path block not found for: ${fn_sig}" >&2
        return 2
    fi
    return 0
}

_fc_split_trace_prefix() {
    local src="$1" dst="$2" pat="$3"
    : > "${dst}"
    [[ -f "${src}" ]] || return 0
    local grc=0
    LC_ALL=C grep -E -- "${pat}" "${src}" > "${dst}" 2>/dev/null || grc=$?
    if (( grc >= 2 )); then
        return "${grc}"
    fi
    return 0
}

_fc_load_provided_trace() {
    local provided="$1" ops_dst="$2" tools_dst="$3" routes_dst="$4"
    if [[ ! -f "${provided}" || ! -s "${provided}" ]]; then
        echo "FAIL [trace-file] missing or empty --trace-file: ${provided}" >&2
        return 1
    fi
    _fc_split_trace_prefix "${provided}" "${ops_dst}" '^OP_COV ' || return $?
    _fc_split_trace_prefix "${provided}" "${tools_dst}" '^TOOL_COV ' || return $?
    _fc_split_trace_prefix "${provided}" "${routes_dst}" '^ROUTE_COV ' || return $?
    return 0
}

_fc_run_trace_file_selftest() {
    local self_bin="$1" pos_dir="$2" tmp_dir="$3" test_path="$4" fake_v="$5"
    local full_tr="${tmp_dir}/provided_full.trace"
    local empty_tr="${tmp_dir}/provided_empty.trace"
    local inc_tr="${tmp_dir}/provided_incomplete.trace"
    local missing_tr="${tmp_dir}/provided_missing.trace"
    cat > "${full_tr}" <<'EOF'
OP_COV tone.levels ok
OP_COV fx.blur ok
TOOL_COV list_assets ok
TOOL_COV inspect_result ok
ROUTE_COV /health ok
ROUTE_COV /ping ok
ROUTE_COV /v1/models/sweep-test-id ok
ROUTE_COV /v1/images/generations ok
ROUTE_COV /v1/images/sweep-test-id ok
ROUTE_COV /v1/completions ok
ROUTE_COV /v1/runtime/status ok
EOF
    : > "${empty_tr}"
    grep -v '^OP_COV fx\.blur ' "${full_tr}" > "${inc_tr}"
    rm -f "${missing_tr}"

    local tr_rc=0 tr_out=""
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --trace-file "${full_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 0 ]] || ! output_has_line_exact "${tr_out}" "VERDICT: GREEN"; then
        echo "SELF-TEST FAIL [positive:trace-file]: complete --trace-file failed (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive:trace-file]: complete --trace-file exited 0 (VERDICT: GREEN)"

    tr_rc=0
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --trace-file "${missing_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 1 ]] || ! output_contains_fixed "${tr_out}" "FAIL [trace-file]"; then
        echo "SELF-TEST FAIL [sabotage:trace-file-missing]: expected exit 1 FAIL [trace-file] (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage:trace-file-missing]: missing --trace-file failed closed (exited 1)"

    tr_rc=0
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --trace-file "${empty_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 1 ]] || ! output_contains_fixed "${tr_out}" "FAIL [trace-file]"; then
        echo "SELF-TEST FAIL [sabotage:trace-file-empty]: expected exit 1 FAIL [trace-file] (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage:trace-file-empty]: empty --trace-file failed closed (exited 1)"

    tr_rc=0
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --trace-file "${inc_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 1 ]] || ! output_contains_fixed "${tr_out}" "FAIL [check3:all-canonical-ops]"; then
        echo "SELF-TEST FAIL [sabotage:trace-file-incomplete]: expected exit 1 check3 failure (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage:trace-file-incomplete]: incomplete --trace-file failed closed on missing op (exited 1)"

    tr_rc=0
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --live-trace-file "${full_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 0 ]] || ! output_has_line_exact "${tr_out}" "VERDICT: GREEN"; then
        echo "SELF-TEST FAIL [positive:live-trace-file]: complete --live-trace-file failed (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive:live-trace-file]: complete --live-trace-file exited 0 (VERDICT: GREEN)"

    tr_rc=0
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --live-trace-file "${empty_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 0 ]] || ! output_has_line_exact "${tr_out}" "VERDICT: GREEN"; then
        echo "SELF-TEST FAIL [positive:live-trace-file-empty-fallback]: empty --live-trace-file fallback failed (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive:live-trace-file-empty-fallback]: empty --live-trace-file fell back to live test execution (VERDICT: GREEN)"

    tr_rc=0
    tr_out="$(PATH="${test_path}" V="${fake_v}" bash "${self_bin}" --repo "${pos_dir}" --coverage-report "${pos_dir}/coverage_report.txt" --live-trace-file "${inc_tr}" 2>&1)" || tr_rc=$?
    if [[ "${tr_rc}" -ne 1 ]] || ! output_contains_fixed "${tr_out}" "FAIL [check3:all-canonical-ops]"; then
        echo "SELF-TEST FAIL [sabotage:live-trace-file-incomplete]: expected exit 1 check3 failure (rc=${tr_rc})" >&2
        printf '%s\n' "${tr_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage:live-trace-file-incomplete]: incomplete --live-trace-file failed closed on missing op (exited 1)"
    return 0
}
