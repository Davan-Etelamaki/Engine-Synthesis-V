# line_coverage_helpers.sh — Pure-Bash collection, ordering, matching, and C gcov report helpers.
# Sourced by scripts/check_line_coverage.sh (do not execute directly).

set -o pipefail
WALK_OUT=()
_walk_entries() {
    local dir="$1"
    local mode="$2"
    local entry
    for entry in "$dir"/*; do
        [[ -e "${entry}" || -L "${entry}" ]] || continue
        if [[ "${mode}" == "f" ]]; then
            if [[ -f "${entry}" && ! -L "${entry}" ]]; then
                WALK_OUT+=("${entry}")
            elif [[ -d "${entry}" && ! -L "${entry}" ]]; then
                _walk_entries "${entry}" "${mode}"
            fi
        else
            WALK_OUT+=("${entry}")
            if [[ -d "${entry}" && ! -L "${entry}" ]]; then
                _walk_entries "${entry}" "${mode}"
            fi
        fi
    done
}
order_strings() {
    local arr_name="$1"
    local -n arr="$arr_name"
    local n="${#arr[@]}"
    (( n <= 1 )) && return 0
    local sorted=""
    sorted="$(printf '%s\n' "${arr[@]}" | LC_ALL=C sort)"
    mapfile -t arr <<< "${sorted}"
}
order_unique_strings() {
    local arr_name="$1"
    local -n arr="$arr_name"
    local n="${#arr[@]}"
    (( n <= 1 )) && return 0
    local sorted=""
    sorted="$(printf '%s\n' "${arr[@]}" | LC_ALL=C sort -u)"
    mapfile -t arr <<< "${sorted}"
}
list_entries_ordered() {
    local dir="$1"
    local out_name="$2"
    local mode="${3:-f}"
    local -n out_arr="$out_name"
    out_arr=()
    [[ -d "${dir}" ]] || return 0
    local found=""
    if [[ "${mode}" == "f" ]]; then
        found="$(find "${dir}" -type f | LC_ALL=C sort)"
    else
        found="$(find "${dir}" -mindepth 1 | LC_ALL=C sort)"
    fi
    if [[ -n "${found}" ]]; then
        mapfile -t out_arr <<< "${found}"
    fi
}
list_direct_entries_ordered() {
    local dir="$1"
    local out_name="$2"
    local -n out_arr="$out_name"
    local -a tmp=()
    local entry old_dot=0 old_null=0
    shopt -q dotglob && old_dot=1
    shopt -q nullglob && old_null=1
    shopt -s dotglob nullglob
    if [[ -d "${dir}" ]]; then
        for entry in "${dir}"/*; do
            [[ -e "${entry}" || -L "${entry}" ]] || continue
            tmp+=("${entry}")
        done
    fi
    ((old_dot)) || shopt -u dotglob
    ((old_null)) || shopt -u nullglob
    order_strings tmp
    out_arr=("${tmp[@]}")
}
write_lines_file() {
    local file="$1"
    local arr_name="$2"
    local -n arr="$arr_name"
    if (( ${#arr[@]} == 0 )); then
        : > "${file}"
    else
        printf '%s\n' "${arr[@]}" > "${file}"
    fi
}
count_records_file() {
    local file="$1"
    if [[ -f "${file}" ]]; then
        awk 'END { printf "%d", NR }' "${file}"
    else
        printf '0'
    fi
}
count_files_maxdepth1() {
    local dir="$1"
    local pattern="$2"
    local n=0
    local entry old_dot=0 old_null=0
    if [[ -d "${dir}" ]]; then
        shopt -q dotglob && old_dot=1
        shopt -q nullglob && old_null=1
        shopt -s dotglob nullglob
        for entry in "${dir}"/$pattern; do
            if [[ -f "${entry}" && ! -L "${entry}" ]]; then
                n=$((n + 1))
            fi
        done
        ((old_dot)) || shopt -u dotglob
        ((old_null)) || shopt -u nullglob
    fi
    printf '%d' "${n}"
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
SEARCH_MATCHES=()
SEARCH_RC=1
_search_walk() {
    local dir="$1"
    local include="$2"
    local pattern="$3"
    local entry base line
    for entry in "$dir"/*; do
        [[ -e "${entry}" || -L "${entry}" ]] || continue
        if [[ -f "${entry}" && ! -L "${entry}" ]]; then
            base="${entry##*/}"
            if [[ -z "${include}" || "${base}" == $include ]]; then
                if [[ -r "${entry}" ]]; then
                    while IFS= read -r line || [[ -n "${line}" ]]; do
                        if [[ "${line}" =~ ${pattern} ]]; then
                            SEARCH_MATCHES+=("${entry}")
                            SEARCH_RC=0
                            break
                        fi
                    done < "${entry}"
                else
                    SEARCH_RC=2
                fi
            fi
        elif [[ -d "${entry}" && ! -L "${entry}" ]]; then
            _search_walk "${entry}" "${include}" "${pattern}"
        fi
    done
}
search_files_for_regex() {
    local root="$1"
    local include="$2"
    local pattern="$3"
    SEARCH_MATCHES=()
    SEARCH_RC=1
    if [[ ! -d "${root}" ]]; then
        SEARCH_RC=2
        return 2
    fi
    if command -v rg >/dev/null 2>&1; then
        local -a rg_args=(-l --no-ignore)
        if [[ -n "${include}" ]]; then
            rg_args+=(-g "${include}")
        fi
        local rg_out="" rg_rc=0
        rg_out="$(rg "${rg_args[@]}" -e "${pattern}" -- "${root}")" || rg_rc=$?
        if [[ "${rg_rc}" -ge 2 ]]; then
            SEARCH_RC=2
            return 2
        fi
        if [[ "${rg_rc}" -eq 0 && -n "${rg_out}" ]]; then
            mapfile -t SEARCH_MATCHES <<< "${rg_out}"
            SEARCH_RC=0
            return 0
        fi
        SEARCH_RC=1
        return 1
    fi
    local old_dot=0 old_null=0
    shopt -q dotglob && old_dot=1
    shopt -q nullglob && old_null=1
    shopt -s dotglob nullglob
    _search_walk "${root}" "${include}" "${pattern}"
    ((old_dot)) || shopt -u dotglob
    ((old_null)) || shopt -u nullglob
    return "${SEARCH_RC}"
}
collect_es_symbols() {
    local file="$1"
    local out_name="$2"
    local -n out_arr="$out_name"
    out_arr=()
    local found=""
    found="$(awk '
        {
            s = $0
            sub(/\/\/.*$/, "", s)
            if (s !~ /^[ \t]*(static[ \t]+)?(const[ \t]+)?(inline[ \t]+)?(int32_t|int64_t|uint32_t|uint64_t|int|void|float|double|bool|size_t)[ \t]+[*]*[ \t]*es_[A-Za-z0-9_]+[ \t]*\(/) next
            if (s ~ /^[ \t]*static[ \t]/) next
            if (match(s, /es_[A-Za-z0-9_]+[ \t]*\(/)) {
                tok = substr(s, RSTART, RLENGTH)
                sub(/[ \t]*\($/, "", tok)
                if (!(tok in seen)) {
                    seen[tok] = 1
                    print tok
                }
            }
        }
    ' "${file}" | LC_ALL=C sort)"
    if [[ -n "${found}" ]]; then
        mapfile -t out_arr <<< "${found}"
    fi
}
FOUND_PATH=""
_locate_named_rec() {
    local dir="$1"
    local name="$2"
    local entry
    for entry in "$dir"/*; do
        [[ -e "${entry}" || -L "${entry}" ]] || continue
        if [[ "${entry##*/}" == "${name}" ]]; then
            FOUND_PATH="${entry}"
            return 0
        fi
        if [[ -d "${entry}" && ! -L "${entry}" ]]; then
            if _locate_named_rec "${entry}" "${name}"; then
                return 0
            fi
        fi
    done
    return 1
}
first_entry_named() {
    local dir="$1"
    local name="$2"
    if [[ -d "${dir}" ]]; then
        find "${dir}" -name "${name}" -print -quit
    fi
    return 0
}
_remove_quoted_strings() {
    local var_name="$1"
    local quote="$2"
    local -n ref="$var_name"
    local val="${ref}"
    local len="${#val}"
    local i=0 j c out="" found
    while ((i < len)); do
        if [[ "${val:i:1}" == "${quote}" ]]; then
            j=$((i + 1))
            found=0
            while ((j < len)); do
                c="${val:j:1}"
                if [[ "${c}" == "${quote}" ]]; then
                    found=1
                    break
                fi
                if [[ "${c}" == "\\" ]] && (( j + 1 < len )); then
                    j=$((j + 2))
                else
                    j=$((j + 1))
                fi
            done
            if ((found)); then
                i=$((j + 1))
                continue
            fi
            out+="${quote}"
            i=$((i + 1))
            continue
        fi
        out+="${val:i:1}"
        i=$((i + 1))
    done
    ref="${out}"
}
FUNC_START=()
FUNC_NAME=()
build_func_map() {
    local file="$1"
    FUNC_START=()
    FUNC_NAME=()
    local brace=0 pending_fn="" pending_line=0 nr=0 line stripped head cand s ob cb c i
    local cand_re='^[[:alpha:]_][[:alnum:]_]*$'
    local lead_re='^[[:alpha:]_].*\('
    local semi_re=';[[:space:]]*$'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        nr=$((nr + 1))
        if (( brace == 0 )); then
            stripped="${line%%//*}"
            if [[ "${stripped}" =~ ${lead_re} ]] && ! [[ "${stripped}" =~ ${semi_re} ]]; then
                head="${stripped%%(*}"
                while [[ "${head}" =~ [[:space:]*]$ ]]; do
                    head="${head%?}"
                done
                if [[ "${head}" =~ ([^[:space:]*]+)$ ]]; then
                    cand="${BASH_REMATCH[1]}"
                else
                    cand="${head}"
                fi
                if [[ "${cand}" =~ ${cand_re} ]] && [[ "${cand}" != "if" && "${cand}" != "for" && "${cand}" != "while" && "${cand}" != "switch" && "${cand}" != "sizeof" && "${cand}" != "typedef" && "${cand}" != "struct" ]]; then
                    pending_fn="${cand}"
                    pending_line="${nr}"
                fi
            fi
            if [[ "${stripped}" == *"{"* && -n "${pending_fn}" ]] && (( nr - pending_line <= 12 )); then
                FUNC_START+=("${nr}")
                FUNC_NAME+=("${pending_fn}")
                pending_fn=""
            fi
        fi
        s="${line%%//*}"
        _remove_quoted_strings s '"'
        _remove_quoted_strings s "'"
        ob=0
        cb=0
        for ((i = 0; i < ${#s}; i++)); do
            c="${s:i:1}"
            if [[ "${c}" == "{" ]]; then
                ob=$((ob + 1))
            elif [[ "${c}" == "}" ]]; then
                cb=$((cb + 1))
            fi
        done
        brace=$((brace + ob - cb))
        if ((brace <= 0)); then
            brace=0
        fi
    done < "${file}"
}
lookup_fn_line() {
    local lno="$1"
    local k res="<unknown>"
    local n="${#FUNC_START[@]}"
    for ((k = 0; k < n; k++)); do
        if (( FUNC_START[k] <= lno )); then
            res="${FUNC_NAME[k]}"
        else
            break
        fi
    done
    printf '%s' "${res}"
}
build_c_coverage_report() {
    local gcov_file="$1"
    local target="$2"
    local test_rel="$3"
    local linked_rel="$4"
    local top_n="$5"
    top_n=$((10#${top_n}))
    local line cnt_str rest lno_str lno
    local branch_total=0 branch_exec=0 branch_taken=0
    local total_lines=0 exec_lines=0
    local in_range=0 r_start=0 r_end=0 n_ranges=0
    local -a rs=() re=() rl=()
    local branch_re='^branch[[:space:]]+[0-9]+[[:space:]]+'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${branch_re} ]]; then
            branch_total=$((branch_total + 1))
            if [[ "${line}" =~ taken[[:space:]]+([0-9]+) ]]; then
                branch_exec=$((branch_exec + 1))
                if (( 10#${BASH_REMATCH[1]} > 0 )); then
                    branch_taken=$((branch_taken + 1))
                fi
            fi
            continue
        fi
        [[ "${line}" == *:* ]] || continue
        cnt_str="${line%%:*}"
        rest="${line#*:}"
        [[ "${rest}" == *:* ]] || continue
        lno_str="${rest%%:*}"
        cnt_str="${cnt_str// /}"
        cnt_str="${cnt_str//$'\t'/}"
        lno_str="${lno_str// /}"
        lno_str="${lno_str//$'\t'/}"
        if [[ "${lno_str}" =~ ^([0-9]+) ]]; then
            lno=$((10#${BASH_REMATCH[1]}))
        else
            lno=0
        fi
        (( lno <= 0 )) && continue
        if [[ "${cnt_str}" == "#####" || "${cnt_str}" == "=====" ]]; then
            total_lines=$((total_lines + 1))
            if (( ! in_range )); then
                r_start="${lno}"
                r_end="${lno}"
                in_range=1
            elif (( lno == r_end + 1 )); then
                r_end="${lno}"
            else
                rs[n_ranges]="${r_start}"
                re[n_ranges]="${r_end}"
                rl[n_ranges]=$((r_end - r_start + 1))
                n_ranges=$((n_ranges + 1))
                r_start="${lno}"
                r_end="${lno}"
            fi
        elif [[ "${cnt_str}" =~ ^[0-9]+$ ]]; then
            total_lines=$((total_lines + 1))
            if (( 10#${cnt_str} > 0 )); then
                exec_lines=$((exec_lines + 1))
            fi
            if (( in_range )); then
                rs[n_ranges]="${r_start}"
                re[n_ranges]="${r_end}"
                rl[n_ranges]=$((r_end - r_start + 1))
                n_ranges=$((n_ranges + 1))
                in_range=0
            fi
        fi
    done < "${gcov_file}"
    if (( in_range )); then
        rs[n_ranges]="${r_start}"
        re[n_ranges]="${r_end}"
        rl[n_ranges]=$((r_end - r_start + 1))
        n_ranges=$((n_ranges + 1))
    fi
    local pct bpct
    pct="$(format_pct2_ratio "${exec_lines}" "${total_lines}")"
    bpct="$(format_pct2_ratio "${branch_taken}" "${branch_total}")"
    local -a out_lines=()
    out_lines+=("LINE_COVERAGE target=${target} tests=${test_rel}")
    out_lines+=("LINKED_TESTS: ${linked_rel}")
    out_lines+=("EXECUTED_LINES: ${exec_lines}")
    out_lines+=("TOTAL_EXECUTABLE_LINES: ${total_lines}")
    out_lines+=("UNCOVERED_LINES: $((total_lines - exec_lines))")
    out_lines+=("COVERAGE_PCT: ${pct}%")
    out_lines+=("BRANCH_COVERAGE: ${branch_taken}/${branch_total} (executed ${branch_exec}/${branch_total})")
    out_lines+=("BRANCH_PCT: ${bpct}%")
    if (( n_ranges == 0 )); then
        out_lines+=("TOP_UNCOVERED_RANGES: none")
    else
        local i j best t limit fn
        for ((i = 0; i < n_ranges; i++)); do
            best=$i
            for ((j = i + 1; j < n_ranges; j++)); do
                if (( rl[j] > rl[best] || (rl[j] == rl[best] && rs[j] < rs[best]) )); then
                    best=$j
                fi
            done
            if (( best != i )); then
                t="${rs[i]}"; rs[i]="${rs[best]}"; rs[best]="${t}"
                t="${re[i]}"; re[i]="${re[best]}"; re[best]="${t}"
                t="${rl[i]}"; rl[i]="${rl[best]}"; rl[best]="${t}"
            fi
        done
        limit="${top_n}"
        if (( limit > n_ranges )); then
            limit="${n_ranges}"
        fi
        out_lines+=("TOP_UNCOVERED_RANGES (top ${limit} of ${n_ranges}):")
        for ((i = 0; i < limit; i++)); do
            fn="$(lookup_fn_line "${rs[i]}")"
            if (( rs[i] == re[i] )); then
                out_lines+=("  L${rs[i]} (1 line) [${fn}]")
            else
                out_lines+=("  L${rs[i]}-L${re[i]} (${rl[i]} lines) [${fn}]")
            fi
        done
    fi
    COV_REPORT="$(printf '%s\n' "${out_lines[@]}")"
    COV_PCT_VALUE="${pct}"
    BRANCH_PCT_VALUE="${bpct}"
    BRANCH_TOTAL_VALUE="${branch_total}"
}
COV_REPORT=""
COV_PCT_VALUE=""
BRANCH_PCT_VALUE=""
BRANCH_TOTAL_VALUE=""

resolve_tests_for_target() {
    local target_base="$1"
    local -n out_arr="$2"
    local -n out_explicit="$3"
    out_arr=()
    out_explicit=0
    local target_file="${REPO_ROOT}/kernels/cpu/${target_base}.c"
    [[ -f "${target_file}" ]] || return 0

    # Derive exported C entry points from the production target source itself.
    local -a syms=()
    collect_es_symbols "${target_file}" syms
    if [[ "${#syms[@]}" -eq 0 ]]; then
        return 0
    fi
    local sym_re
    sym_re="$(IFS='|'; echo "${syms[*]}")"

    # Locate V production modules that bind/call these C symbols, then collect the
    # identifiers those modules define so wrapper-level tests are also mapped.
    local pattern="(^|[^A-Za-z0-9])(C\.)?(${sym_re})([^A-Za-z0-9_]|$)"
    local search_rc=0
    search_files_for_regex "${REPO_ROOT}/src" '*.v' "${pattern}" || search_rc=$?
    if [[ "${search_rc}" -ge 2 ]]; then
        echo "FATAL: dynamic symbol search failed for ${target_base} (rc=${search_rc})" >&2
        return 1
    fi

    local -a prod_refs=()
    local f rel
    for f in "${SEARCH_MATCHES[@]}"; do
        rel="${f#"${REPO_ROOT}/"}"
        [[ "${rel}" == *_test.v ]] && continue
        prod_refs+=("${f}")
    done

    local -a fn_names=() hop1_names=() prod_refs_2=()
    local -A seen_fn=() seen_prod=()
    local line s fn_def_match
    if [[ "${#prod_refs[@]}" -gt 0 ]]; then
        for f in "${prod_refs[@]}"; do
            seen_prod["${f}"]=1
            [[ -r "${f}" ]] || continue
            while IFS= read -r fn_def_match || [[ -n "${fn_def_match}" ]]; do
                [[ -n "${fn_def_match}" ]] || continue
                if [[ -z "${seen_fn["${fn_def_match}"]+x}" ]]; then
                    seen_fn["${fn_def_match}"]=1
                    fn_names+=("${fn_def_match}")
                    hop1_names+=("${fn_def_match}")
                fi
            done < <(LC_ALL=C awk -v pat="(^|[^A-Za-z0-9_])(C\\.)?(${sym_re})([^A-Za-z0-9_]|$)" '
                /^(pub )?fn / {
                    if (cur != "" && hit) print cur
                    line = $0
                    sub(/^(pub )?fn[ \t]+/, "", line)
                    sub(/^\([^)]*\)[ \t]+/, "", line)
                    sub(/[ \t(].*$/, "", line)
                    cur = (line ~ /^[A-Za-z_][A-Za-z0-9_]*$/ && line != "main") ? line : ""
                    hit = 0
                }
                cur != "" && $0 ~ pat { hit = 1 }
                END { if (cur != "" && hit) print cur }
            ' "${f}")
        done
    fi

    # Follow one additional production hop so wrapper-level tests (e.g.
    # diffusion/ops/image_ops_exec.v -> image_ops_exec_test.v) are discovered
    # dynamically without hardcoding test paths.
    if [[ "${#hop1_names[@]}" -gt 0 ]]; then
        local hop1_re hop1_pat
        hop1_re="$(IFS='|'; echo "${hop1_names[*]}")"
        hop1_pat="(^|[^A-Za-z0-9_])(${hop1_re})([^A-Za-z0-9_]|$)"
        search_rc=0
        search_files_for_regex "${REPO_ROOT}/src" '*.v' "${hop1_pat}" || search_rc=$?
        if [[ "${search_rc}" -ge 2 ]]; then
            echo "FATAL: dynamic 2-hop symbol search failed for ${target_base} (rc=${search_rc})" >&2
            return 1
        fi
        for f in "${SEARCH_MATCHES[@]}"; do
            rel="${f#"${REPO_ROOT}/"}"
            [[ "${rel}" == *_test.v ]] && continue
            [[ -n "${seen_prod["${f}"]+x}" ]] && continue
            seen_prod["${f}"]=1
            prod_refs_2+=("${f}")
        done
        if [[ "${#prod_refs_2[@]}" -gt 0 ]]; then
            local recv_re='^\([^)]*\)[[:space:]]+(.*)$'
            local fn_ident_re='^[A-Za-z_][A-Za-z0-9_]*$'
            for f in "${prod_refs_2[@]}"; do
                [[ -r "${f}" ]] || continue
                while IFS= read -r line || [[ -n "${line}" ]]; do
                    if [[ "${line}" == "pub fn "* ]]; then
                        s="${line#pub fn }"
                        if [[ "${s}" =~ ${recv_re} ]]; then
                            s="${BASH_REMATCH[1]}"
                        fi
                        s="${s%%(*}"
                        s="${s%%[[:space:]]*}"
                        if [[ "${s}" =~ ${fn_ident_re} && "${#s}" -ge 5 && "${s}" != C.* ]]; then
                            if [[ -z "${seen_fn["${s}"]+x}" ]]; then
                                seen_fn["${s}"]=1
                                fn_names+=("${s}")
                            fi
                        fi
                    fi
                done < "${f}"
            done
        fi
    fi
    order_strings fn_names

    local test_pattern
    if [[ "${#fn_names[@]}" -gt 0 ]]; then
        local fn_re
        fn_re="$(IFS='|'; echo "${fn_names[*]}")"
        test_pattern="(^|[^A-Za-z0-9_])(C\.)?(${sym_re})([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])(${fn_re})([^A-Za-z0-9_]|$)"
    else
        test_pattern="(^|[^A-Za-z0-9_])(C\.)?(${sym_re})([^A-Za-z0-9_]|$)"
    fi
    search_rc=0
    search_files_for_regex "${REPO_ROOT}/src" '*_test.v' "${test_pattern}" || search_rc=$?
    if [[ "${search_rc}" -ge 2 ]]; then
        echo "FATAL: dynamic test discovery failed for ${target_base} (rc=${search_rc})" >&2
        return 1
    fi
    local -a rels=()
    local base_name=""
    for f in "${SEARCH_MATCHES[@]}"; do
        base_name="${f##*/}"
        case "${base_name}" in
            _es_bundle_*_test.v|_es_vcov_bundle_*_test.v|_es_gpu_bundle_*_test.v)
                continue
                ;;
        esac
        rel="${f#"${REPO_ROOT}/"}"
        rels+=("${rel}")
    done
    order_unique_strings rels
    out_arr=("${rels[@]}")
}
