# mutation_suite_resolve.sh — Minimal test-suite resolver for mutation_campaign.sh.
# Pure bash + POSIX tools (zero dynamic scripting interpreters).
set -o pipefail

# Resolve the minimal test suite for a single mutated file (caller supplies pre-filtered non-GPU *_test.v list).
# 1. Special override: src/main.v -> src/main_modes_test.v when present.
# 2. Prefer matching <stem>_test.v and <stem>_*_test.v files in the same dir
#    (excluding distinct sibling <tstem>.v exact tests when repo_root is given).
# 3. When zero stem matches exist, prefer caller-supplied *_test.v files in the same dir
#    ranked by distinct (symbol + route) match count DESC, byte size ASC, path ASC
#    (capped at 1 for heavy src/model & src/server pkgs, 2 otherwise).
# 4. Only when zero symbol/route matches exist, fall back to a bounded package set
#    (capped at MAX_FALLBACK_TESTS).
# Prints: "<suite_label>\t<space-separated test files>"
resolve_test_suite() {
    local fdir="$1"
    local rel_file="$2"
    local all_tests_str="$3"
    local max_fallback="${4:-${MAX_FALLBACK_TESTS:-6}}"
    local repo_root="${5:-}"

    local stem pkg_base
    stem="$(basename "${rel_file}" .v)"
    pkg_base="$(basename "${fdir}")"

    local -a all_tests=()
    local -a exact_matches=()
    local -a prefix_matches=()
    local -a fallback_prio=()
    local -a fallback_rest=()

    local t tbase
    for t in ${all_tests_str}; do
        all_tests+=("${t}")
        tbase="$(basename "${t}")"
        if [[ "${tbase}" == "${stem}_test.v" ]]; then
            exact_matches+=("${t}")
        elif [[ "${tbase}" == "${stem}_"*_test.v ]]; then
            if [[ -z "${repo_root}" || ! -f "${repo_root}/${fdir}/${tbase%_test.v}.v" ]]; then
                prefix_matches+=("${t}")
            fi
        fi
        if [[ "${tbase}" == "${pkg_base}_test.v" || "${tbase}" == *_logic_test.v || "${tbase}" == *_regression_test.v ]]; then
            fallback_prio+=("${t}")
        else
            fallback_rest+=("${t}")
        fi
    done

    local total="${#all_tests[@]}"
    if [[ "${total}" -eq 0 ]]; then
        return 1
    fi

    local -a sym_matches=()
    if [[ "${#exact_matches[@]}" -eq 0 && "${#prefix_matches[@]}" -eq 0 && -n "${repo_root}" && -f "${repo_root}/${rel_file}" ]]; then
        local -a syms=()
        local _fn="" _gout="" _grc=0
        set +e
        _gout="$(grep -oE '^(pub )?fn (\([^)]+\)[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)' "${repo_root}/${rel_file}")"
        _grc=$?
        set -e
        if (( _grc >= 2 )); then
            echo "FAIL [resolve_test_suite] grep failed (rc=${_grc}) scanning symbols in ${repo_root}/${rel_file}" >&2
            return 1
        fi
        if [[ "${_grc}" -eq 0 && -n "${_gout}" ]]; then
            while IFS= read -r _fn; do
                case "${_fn}" in
                    ""|main|init|test_*|??|?) continue ;;
                esac
                if [[ "${#_fn}" -ge 4 ]]; then
                    syms+=("${_fn}")
                fi
            done < <(printf '%s\n' "${_gout}" | awk '{print $NF}' | LC_ALL=C sort -u)
        fi
        local -a routes=()
        local _rt=""
        set +e
        _gout="$(grep -oE "'/(v1|admin|api)/[A-Za-z0-9_/-]+'" "${repo_root}/${rel_file}")"
        _grc=$?
        set -e
        if (( _grc >= 2 )); then
            echo "FAIL [resolve_test_suite] grep failed (rc=${_grc}) scanning routes in ${repo_root}/${rel_file}" >&2
            return 1
        fi
        if [[ "${_grc}" -eq 0 && -n "${_gout}" ]]; then
            while IFS= read -r _rt; do
                [[ -n "${_rt}" ]] && routes+=("${_rt}")
            done < <(printf '%s\n' "${_gout}" | tr -d "'" | LC_ALL=C sort -u)
        fi
        if [[ "${#syms[@]}" -gt 0 || "${#routes[@]}" -gt 0 ]]; then
            local sym_re="" route_re=""
            if [[ "${#syms[@]}" -gt 0 ]]; then
                sym_re="$(IFS='|'; printf '%s' "${syms[*]}")"
            fi
            if [[ "${#routes[@]}" -gt 0 ]]; then
                route_re="$(IFS='|'; printf '%s' "${routes[*]}")"
            fi
            local -a sized_matches=()
            local _sz=0 _mc=0 _rc=0 _tpath=""
            for t in "${all_tests[@]}"; do
                _tpath="${repo_root}/${t}"
                [[ -f "${_tpath}" ]] || continue
                _mc=0
                _rc=0
                if [[ -n "${sym_re}" ]]; then
                    set +e
                    _gout="$(grep -owE "(${sym_re})" "${_tpath}")"
                    _grc=$?
                    set -e
                    if (( _grc >= 2 )); then
                        echo "FAIL [resolve_test_suite] grep failed (rc=${_grc}) matching symbols in ${_tpath}" >&2
                        return 1
                    fi
                    if [[ "${_grc}" -eq 0 && -n "${_gout}" ]]; then
                        _mc="$(printf '%s\n' "${_gout}" | LC_ALL=C sort -u | wc -l | tr -d ' ')"
                    fi
                fi
                if [[ -n "${route_re}" ]]; then
                    set +e
                    _gout="$(grep -oE "['\"](${route_re})['\"]" "${_tpath}")"
                    _grc=$?
                    set -e
                    if (( _grc >= 2 )); then
                        echo "FAIL [resolve_test_suite] grep failed (rc=${_grc}) matching routes in ${_tpath}" >&2
                        return 1
                    fi
                    if [[ "${_grc}" -eq 0 && -n "${_gout}" ]]; then
                        _rc="$(printf '%s\n' "${_gout}" | tr -d "'\\\"" | LC_ALL=C sort -u | wc -l | tr -d ' ')"
                    fi
                fi
                if [[ ! "${_mc}" =~ ^[0-9]+$ || ! "${_rc}" =~ ^[0-9]+$ ]]; then
                    echo "FAIL [resolve_test_suite] non-numeric match count (sym='${_mc}', route='${_rc}') for ${_tpath}" >&2
                    return 1
                fi
                local _tot_mc=$((_mc + _rc))
                if (( _tot_mc > 0 )); then
                    _sz="$(wc -c < "${_tpath}" | tr -d ' ')"
                    sized_matches+=("${_tot_mc}:${_sz}:${t}")
                fi
            done
            if [[ "${#sized_matches[@]}" -gt 0 ]]; then
                local sym_cap=2
                case "${fdir}" in
                    src/model|src/server) sym_cap=1 ;;
                esac
                local _entry="" _sc=0
                while IFS= read -r _entry; do
                    [[ -n "${_entry}" ]] || continue
                    _entry="${_entry#*:}"
                    sym_matches+=("${_entry#*:}")
                    _sc=$((_sc + 1))
                    if (( _sc >= sym_cap )); then
                        break
                    fi
                done < <(printf '%s\n' "${sized_matches[@]}" | LC_ALL=C sort -t: -k1,1nr -k2,2n -k3,3)
            fi
        fi
    fi

    local -a chosen=()
    local label=""
    if [[ "${rel_file}" == "src/main.v" ]] && [[ " ${all_tests_str} " == *" src/main_modes_test.v "* ]]; then
        chosen=("src/main_modes_test.v")
        label="src/main_modes_test.v"
    elif [[ "${#exact_matches[@]}" -gt 0 || "${#prefix_matches[@]}" -gt 0 ]]; then
        chosen=("${exact_matches[@]}" "${prefix_matches[@]}")
        if [[ "${#chosen[@]}" -eq 1 ]]; then
            label="${chosen[0]}"
        else
            local -a base_names=()
            local c
            for c in "${chosen[@]}"; do
                base_names+=("$(basename "${c}")")
            done
            local joined
            joined="$(IFS=,; printf '%s' "${base_names[*]}")"
            label="${fdir}:[${joined}]"
        fi
    elif [[ "${#sym_matches[@]}" -gt 0 ]]; then
        chosen=("${sym_matches[@]}")
        if [[ "${#chosen[@]}" -eq 1 ]]; then
            label="${chosen[0]}"
        else
            local -a base_names=()
            local c
            for c in "${chosen[@]}"; do
                base_names+=("$(basename "${c}")")
            done
            local joined
            joined="$(IFS=,; printf '%s' "${base_names[*]}")"
            label="${fdir}:sym(${#chosen[@]}/${total}):[${joined}]"
        fi
    else
        local -a pool=("${fallback_prio[@]}" "${fallback_rest[@]}")
        local limit="${max_fallback}"
        if [[ "${limit}" -gt "${#pool[@]}" ]]; then
            limit="${#pool[@]}"
        fi
        local i
        for ((i = 0; i < limit; i++)); do
            chosen+=("${pool[${i}]}")
        done
        local -a base_names=()
        local c
        for c in "${chosen[@]}"; do
            base_names+=("$(basename "${c}")")
        done
        local joined
        joined="$(IFS=,; printf '%s' "${base_names[*]}")"
        label="${fdir}:fallback(${#chosen[@]}/${total}):[${joined}]"
    fi

    printf '%s\t%s\n' "${label}" "${chosen[*]}"
}
