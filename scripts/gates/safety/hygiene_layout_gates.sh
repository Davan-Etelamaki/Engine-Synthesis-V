# Scope: Source hygiene, layout, docblock, and monolith ratchet gates (Gates 14-16).
# Covers zero stub markers, repo layout/domain naming/docblocks, full-stack proofs, and <= 1500 LOC ratchet.
# Pure bash + POSIX tools (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.

set -o pipefail
_HL_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_HL_GATE_CACHE_LIB="${_HL_SCRIPT_DIR}/../../lib/gate_helpers/gate_cache.sh"
if [[ -f "${_HL_GATE_CACHE_LIB}" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${_HL_GATE_CACHE_LIB}"
fi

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
    local f
    case "${mode}" in
        gate14)
            while IFS= read -r f; do
                [[ -n "${f}" ]] && _es_out+=("${f}")
            done < <(
                find "${dir}" \
                    \( -type d \( -name tests -o -name third_party -o -name vendor -o -name .git \) -prune \) -o \
                    \( -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) \
                       ! -name '*_test.v' ! -name '*_test.cu' ! -name '*_test.cuh' ! -name 'test_*' -print \) | LC_ALL=C sort
            )
            ;;
        all)
            while IFS= read -r f; do
                [[ -n "${f}" ]] && _es_out+=("${f}")
            done < <(find "${dir}" -type f -print | LC_ALL=C sort)
            ;;
        cu)
            while IFS= read -r f; do
                [[ -n "${f}" ]] && _es_out+=("${f}")
            done < <(find "${dir}" -type f -name '*.cu' -print | LC_ALL=C sort)
            ;;
        vtest)
            while IFS= read -r f; do
                [[ -n "${f}" ]] && _es_out+=("${f}")
            done < <(find "${dir}" -type f -name '*_test.v' -print | LC_ALL=C sort)
            ;;
    esac
}

_es_scan_gate14() {
    local root="$1"
    shift
    local -a files=("$@")
    local total=${#files[@]}
    local -a cand_files=()
    local cf="" greprc=0
    local grep_out=""
    grep_out="$(LC_ALL=C grep -ilE '(todo|fixme|hack|stub|notimplementedexception|not[ _-]+implemented|unimplemented)' "${files[@]}")" || greprc=$?
    if [[ "${greprc}" -ge 2 ]]; then
        echo "  [FAIL] Gate 14: grep pre-filter failed (rc=${greprc})" >&2
        return 1
    fi
    if [[ -z "${grep_out}" ]]; then
        return 0
    fi
    while IFS= read -r cf; do
        [[ -n "${cf}" ]] && cand_files+=("${cf}")
    done <<< "${grep_out}"
    if [[ "${#cand_files[@]}" -eq 0 ]]; then
        return 0
    fi
    LC_ALL=C awk -v root="${root}" -v total="${total}" '
        function strip_line(line,    out, i, n, ch, nxt) {
            out = ""
            i = 1
            n = length(line)
            while (i <= n) {
                ch = substr(line, i, 1)
                nxt = (i < n) ? substr(line, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nxt == "/") { in_block = 0; i += 2 }
                    else { i++ }
                    continue
                }
                if (in_str != "") {
                    out = out ch
                    if (ch == "\\" && i < n) { out = out nxt; i += 2; continue }
                    if (ch == in_str) { in_str = "" }
                    i++; continue
                }
                if (ch == "/" && nxt == "/") { break }
                if (ch == "/" && nxt == "*") { in_block = 1; i += 2; continue }
                if (ch == "\x27" || ch == "\"") { in_str = ch; out = out ch; i++; continue }
                out = out ch
                i++
            }
            return out
        }
        function word_match_cs(s, pat,    t) {
            if (match(s, "(^|[^A-Za-z0-9_])(" pat ")([^A-Za-z0-9_]|$)")) {
                t = substr(s, RSTART, RLENGTH)
                sub(/^[^A-Za-z0-9_]+/, "", t)
                sub(/[^A-Za-z0-9_]+$/, "", t)
                return t
            }
            return ""
        }
        function word_match_ci(s, pat,    ls, t) {
            ls = tolower(s)
            if (match(ls, "(^|[^a-z0-9_])(" pat ")([^a-z0-9_]|$)")) {
                t = substr(s, RSTART, RLENGTH)
                sub(/^[^A-Za-z0-9_]+/, "", t)
                sub(/[^A-Za-z0-9_]+$/, "", t)
                return t
            }
            return ""
        }
        FNR == 1 {
            in_block = 0
            in_str = ""
            rel = FILENAME
            if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            code = strip_line(raw)
            m = word_match_cs(raw, "TODO|FIXME|HACK|STUB|NotImplementedException")
            if (m == "") m = word_match_ci(raw, "todo|fixme|hack|not[ _-]+implemented")
            if (m != "") {
                hits++
                if (hits <= 40) {
                    trimmed = raw
                    gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    msgs[hits] = sprintf("    - %s:%d: banned stub marker \x27%s\x27: %s", rel, FNR, m, trimmed)
                }
                next
            }
            mc = word_match_ci(code, "unimplemented")
            if (mc != "") {
                hits++
                if (hits <= 40) {
                    trimmed = raw
                    gsub(/^[ \t]+|[ \t]+$/, "", trimmed)
                    msgs[hits] = sprintf("    - %s:%d: banned code marker \x27%s\x27: %s", rel, FNR, mc, trimmed)
                }
            }
        }
        END {
            if (hits > 0) {
                printf "  [FAIL] Gate 14 (Zero stubs/placeholders: %d hit(s) in %d files):\n", hits, total
                lim = (hits > 40) ? 40 : hits
                for (i = 1; i <= lim; i++) print msgs[i]
                if (hits > 40) printf "    ... (%d more)\n", (hits - 40)
                exit 1
            }
        }
    ' "${cand_files[@]}"
}

# Gate 14: Zero Stub / Placeholder Markers in Production Source
check_gate_14_zero_stubs() {
    local root="$1"
    local files=()
    local d
    for d in "${root}/kernels/cuda" "${root}/src"; do
        [[ -d "${d}" ]] || continue
        _es_collect_files "${d}" "gate14" files
    done

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): 0 production files scanned under ${root}" >&2
        return 1
    fi

    local cache_hash=""
    if [[ "${_HL_NO_CACHE:-0}" -eq 0 ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        local self_hash=""
        self_hash="$(gate_cache_hash_files "${_HL_SCRIPT_DIR}" "hygiene_layout_gates.sh" "../../lib/gate_helpers/gate_cache.sh")" || self_hash=""
        if [[ -n "${self_hash}" ]]; then
            cache_hash="$(printf '%s\0' "${files[@]}" | gate_cache_hash_nul_stdin "${root}" "gate14:${self_hash}")" || cache_hash=""
            if [[ -n "${cache_hash}" ]] && gate_cache_try_hit "${root}" "gate14_zero_stubs" "${cache_hash}" >/dev/null; then
                return 0
            fi
        fi
    fi

    local out=""
    out="$(_es_scan_gate14 "${root}" "${files[@]}" 2>&1)" || {
        printf '%s\n' "${out}" >&2
        return 1
    }
    if [[ -n "${cache_hash}" ]]; then
        gate_cache_store "${root}" "gate14_zero_stubs" "${cache_hash}" ""
    fi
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
        _es_collect_files "${d}" "all" layout_files
    done

    local cache_hash=""
    if [[ "${_HL_NO_CACHE:-0}" -eq 0 ]] && [[ "${#layout_files[@]}" -gt 0 ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        local self_hash="" paths_hash=""
        self_hash="$(gate_cache_hash_files "${_HL_SCRIPT_DIR}" "hygiene_layout_gates.sh" "../../lib/gate_helpers/gate_cache.sh")" || self_hash=""
        paths_hash="$(printf '%s\n' "${layout_files[@]}" | sha256sum)" || paths_hash=""
        paths_hash="${paths_hash%% *}"
        if [[ -n "${self_hash}" && -n "${paths_hash}" ]]; then
            local -a g15_doc_files=()
            [[ -d "${root}/tests/cuda" ]] && _es_collect_files "${root}/tests/cuda" "cu" g15_doc_files
            [[ -d "${root}/src" ]] && _es_collect_files "${root}/src" "vtest" g15_doc_files
            if [[ "${#g15_doc_files[@]}" -gt 0 ]]; then
                cache_hash="$(printf '%s\0' "${g15_doc_files[@]}" | gate_cache_hash_nul_stdin "${root}" "gate15:${self_hash}:${paths_hash}")" || cache_hash=""
                if [[ -n "${cache_hash}" ]] && gate_cache_try_hit "${root}" "gate15_layout_docblocks" "${cache_hash}" >/dev/null; then
                    return 0
                fi
            fi
        fi
    fi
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
        doc_missing="$(LC_ALL=C awk -v root="${root}" '
            function flush_prev() {
                if (prev != "" && got && !ok) {
                    rel = prev
                    if (index(rel, root "/") == 1) rel = substr(rel, length(root) + 2)
                    print rel
                }
            }
            FNR == 1 { flush_prev(); prev = FILENAME; got = 0; ok = 0 }
            FNR <= 5 {
                got = 1
                if ($0 ~ /^[ \t]*(\/\/|\/\*)/) ok = 1
            }
            END { flush_prev() }
        ' "${doc_check_files[@]}")"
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
    if [[ -n "${cache_hash}" ]]; then
        gate_cache_store "${root}" "gate15_layout_docblocks" "${cache_hash}" ""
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
    local n
    n="$(wc -l < "${f}")"
    _ES_LOC="${n// /}"
}

# Gate 16: Full-Stack Proofs & Zero-New-Monolith Ratchet (> 1500 LOC)
check_gate_16_fullstack_proofs_and_monolith_ratchet() {
    local root="$1"
    local errors=()
    local mk="${root}/Makefile"
    local g16_cache_hash=""
    if [[ "${_HL_NO_CACHE:-0}" -eq 0 && -f "${mk}" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        local g16_self_hash=""
        g16_self_hash="$(gate_cache_hash_files "${_HL_SCRIPT_DIR}" "hygiene_layout_gates.sh" "../../lib/gate_helpers/gate_cache.sh")" || g16_self_hash=""
        if [[ -n "${g16_self_hash}" ]]; then
            local -a g16_inputs=("${mk}")
            [[ -f "${root}/src/tokenizer/tekken_encode_test.v" ]] && g16_inputs+=("${root}/src/tokenizer/tekken_encode_test.v")
            [[ -f "${root}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" ]] && g16_inputs+=("${root}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v")
            local _gp
            shopt -s nullglob
            for _gp in \
                "${root}"/kernels/cuda/nemochonk/* \
                "${root}"/src/model/nemochonk* \
                "${root}"/src/model/nemochonk/* \
                "${root}"/src/tokenizer/tekken* \
                "${root}"/tests/cuda/nemochonk/*; do
                [[ -f "${_gp}" ]] && g16_inputs+=("${_gp}")
            done
            shopt -u nullglob
            local g16_v_ver="" g16_v_bin="" g16_v_rc=0
            g16_v_bin="$(command -v v 2>/dev/null)" || g16_v_rc=$?
            if [[ "${g16_v_rc}" -eq 0 && -n "${g16_v_bin}" ]]; then
                g16_v_ver="$("${g16_v_bin}" version 2>/dev/null)" || g16_v_ver="unknown"
            fi
            g16_cache_hash="$(printf '%s\0' "${g16_inputs[@]}" | gate_cache_hash_nul_stdin "${root}" "gate16:${g16_self_hash}:${g16_v_ver}")" || g16_cache_hash=""
            if [[ -n "${g16_cache_hash}" ]] && gate_cache_try_hit "${root}" "gate16_fullstack_monolith" "${g16_cache_hash}" >/dev/null; then
                return 0
            fi
        fi
    fi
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
    local mtp_rel="src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v"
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
        if ! _es_has_regex_lines "${mtp_code}" 'assert[[:space:]].*\.nc\.((dsa\.)?(mtp_dsa_kv_lens|dsa_kv_lens)|(slots\.)?(pending_mtp_valid|pending_mtp_pos)|telemetry\.mtp_desync_skips)'; then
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

    # 16c. Zero-new-monolith ratchet (> 1500 raw or v fmt-expanded LOC) across nemochonk/tekken globs
    local scanned=()
    local seen="|"
    local p rp
    shopt -s nullglob
    for p in \
        "${root}"/kernels/cuda/nemochonk/* \
        "${root}"/src/model/nemochonk* \
        "${root}"/src/model/nemochonk/* \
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
        local v_bin="" v_rc=0
        v_bin="$(command -v v 2>/dev/null)" || v_rc=$?
        if (( v_rc >= 2 )); then
            errors+=("command -v v failed (rc=${v_rc}) during v fmt monolith check")
        fi
        local loc rel fmt_out fmt_lc fmt_rc
        for p in "${scanned[@]}"; do
            _es_count_lines "${p}"
            loc="${_ES_LOC}"
            rel="${p#"${root}/"}"
            if [[ "${loc}" -gt 1500 ]]; then
                errors+=("monolith > 1500 LOC: ${rel} (${loc} lines)")
            fi
            if [[ "${p}" == *.v ]]; then
                if [[ "${v_rc}" -ne 0 || -z "${v_bin}" ]]; then
                    errors+=("v compiler not found in PATH for v fmt monolith check: ${rel}")
                    continue
                fi
                fmt_rc=0
                fmt_out="$("${v_bin}" fmt "${p}" 2>&1)" || fmt_rc=$?
                if [[ "${fmt_rc}" -ne 0 ]]; then
                    errors+=("v fmt failed (rc=${fmt_rc}) during monolith check: ${rel}")
                    continue
                fi
                fmt_lc="$(printf '%s\n' "${fmt_out}" | wc -l)"
                fmt_lc="${fmt_lc// /}"
                if [[ ! "${fmt_lc}" =~ ^[0-9]+$ ]]; then
                    errors+=("v fmt returned non-numeric line count for ${rel}")
                elif [[ "${fmt_lc}" -gt 1500 ]]; then
                    errors+=("v fmt-expanded monolith > 1500 LOC: ${rel} (${loc} raw -> ${fmt_lc} formatted lines)")
                fi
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
    if [[ -n "${g16_cache_hash}" ]]; then
        gate_cache_store "${root}" "gate16_fullstack_monolith" "${g16_cache_hash}" ""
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
    mkdir -p "${dir}/src/tokenizer" "${dir}/src/model/nemochonk"
    printf 'V_TEST_SRCS := src/tokenizer/tekken_encode_test.v\n' > "${dir}/Makefile"
    printf 'V_GPU_TEST_SRCS := src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${dir}/Makefile"
    printf 'test-model-gpu: bin/libes_kernels.so\n\t$(V) test src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${dir}/Makefile"
    cat > "${dir}/src/tokenizer/tekken_encode_test.v" <<'EOF'
// Scope: Tokenizer differential fixture with hex literals and real token IDs.
module tokenizer
fn test_fixture() {
	assert pretokenize_tekken('hello verbatim string') == [u32(0x04a7780b)]
	attack_ids := pretokenize_tekken('x', allow_special)
	assert attack_ids == u32(7)
}
EOF
    cat > "${dir}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" <<'EOF'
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
    local _HL_NO_CACHE=1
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
    printf 'V_GPU_TEST_SRCS := src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${sab16a}/Makefile"
    printf 'test-model-gpu: bin/libes_kernels.so\n\t$(V) test src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v\n' >> "${sab16a}/Makefile"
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

    local sab16c="${base}/sab16c"
    _hl_make_gate16_fixture "${sab16c}"
    {
        printf 'module model\npub struct CompactStruct {\n'
        for ((i = 0; i < 1510; i++)); do
            printf 'f%d int; ' "${i}"
        done
        printf '\n}\n'
    } > "${sab16c}/src/model/nemochonk/nemochonk_compact.v"
    local sab16c_out="" sab16c_rc=0
    sab16c_out="$(check_gate_16_fullstack_proofs_and_monolith_ratchet "${sab16c}" 2>&1)" || sab16c_rc=$?
    if [[ "${sab16c_rc}" -eq 0 ]] || ! [[ "${sab16c_out}" == *"v fmt-expanded monolith > 1500 LOC"* ]]; then
        echo "SELF-TEST FAIL: Gate 16 v fmt horizontal-compaction arm did not trip RED (rc=${sab16c_rc}): ${sab16c_out}" >&2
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
