# full_coverage_inventory.sh — Extracted Check 6 (kernels/cpu/*.c inventory)
# sourced by scripts/check_full_coverage_gate.sh to keep scripts/ under the monolith limit.
set -o pipefail

run_check6_cpu_c_inventory() {
    local lc_script="$1"
    if [[ ! -d "${REPO_ROOT}/kernels/cpu" ]]; then
        echo "FAIL [check6:cpu-c-inventory] missing kernels/cpu directory (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
        return 0
    fi
    local -a _cpu_abs=() cpu_c_files=()
    list_entries_ordered "${REPO_ROOT}/kernels/cpu" _cpu_abs any
    local _cf _cb
    for _cf in "${_cpu_abs[@]}"; do
        _cb="${_cf##*/}"
        if [[ "${_cb}" == *.c ]]; then
            cpu_c_files+=("${_cf#"${REPO_ROOT}/"}")
        fi
    done
    if [[ "${#cpu_c_files[@]}" -eq 0 ]]; then
        echo "FAIL [check6:cpu-c-inventory] found 0 .c files under kernels/cpu (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
        return 0
    fi
    local inv_source="" inv_ok=1 lc_rc=0
    if [[ -n "${COVERAGE_REPORT}" ]]; then
        if [[ ! -f "${COVERAGE_REPORT}" ]]; then
            echo "FAIL [check6:cpu-c-inventory] missing --coverage-report ${COVERAGE_REPORT}" >&2
            FAILURES=$((FAILURES + 1))
            inv_ok=0
        else
            inv_source="$(cat "${COVERAGE_REPORT}")"
        fi
    elif [[ -f "${lc_script}" ]]; then
        if [[ -n "${LC_PID}" ]]; then
            if wait_bg_pid "${LC_PID}"; then
                lc_rc=0
            else
                lc_rc=$?
            fi
            LC_PID=""
            inv_source="$(cat "${LC_LOG}")"
        else
            set +e
            inv_source="$(bash "${lc_script}" --target all 2>&1)"
            lc_rc=$?
            set -e
        fi
        if [[ "${lc_rc}" -ne 0 ]]; then
            echo "FAIL [check6:cpu-c-inventory] check_line_coverage.sh --target all exited ${lc_rc}" >&2
            printf '%s\n' "${inv_source}" | tail -n 20 >&2
            FAILURES=$((FAILURES + 1))
            inv_ok=0
        fi
    else
        echo "FAIL [check6:cpu-c-inventory] missing --coverage-report and ${lc_script} (fail-closed)" >&2
        FAILURES=$((FAILURES + 1))
        inv_ok=0
    fi
    [[ "${inv_ok}" -eq 1 ]] || return 0
    local -A exec_lines_by_target=() total_lines_by_target=()
    local _inv_cur="" _inv_cur_exec="" _inv_cur_tot="" _inv_line="" _inv_tmp=""
    while IFS= read -r _inv_line || [[ -n "${_inv_line}" ]]; do
        if [[ "${_inv_line}" =~ ^LINE_COVERAGE[[:space:]]+target= ]]; then
            if [[ -n "${_inv_cur}" ]]; then
                exec_lines_by_target["${_inv_cur}"]="${_inv_cur_exec}"
                total_lines_by_target["${_inv_cur}"]="${_inv_cur_tot}"
            fi
            _inv_cur=""
            _inv_cur_exec=""
            _inv_cur_tot=""
            _inv_tmp="${_inv_line##*target=}"
            _inv_tmp="${_inv_tmp%%[[:space:]]*}"
            _inv_cur="${_inv_tmp}"
            continue
        fi
        if [[ -n "${_inv_cur}" && "${_inv_line}" =~ ^EXECUTED_LINES:[[:space:]]*[0-9]+ ]]; then
            if [[ "${_inv_line}" =~ ^EXECUTED_LINES:[[:space:]]*([0-9]+) ]]; then
                _inv_cur_exec="${BASH_REMATCH[1]}"
            fi
            continue
        fi
        if [[ -n "${_inv_cur}" && "${_inv_line}" =~ ^TOTAL_EXECUTABLE_LINES:[[:space:]]*[0-9]+ ]]; then
            if [[ "${_inv_line}" =~ ^TOTAL_EXECUTABLE_LINES:[[:space:]]*([0-9]+) ]]; then
                _inv_cur_tot="${BASH_REMATCH[1]}"
            fi
            continue
        fi
    done <<< "${inv_source}"
    if [[ -n "${_inv_cur}" ]]; then
        exec_lines_by_target["${_inv_cur}"]="${_inv_cur_exec}"
        total_lines_by_target["${_inv_cur}"]="${_inv_cur_tot}"
    fi
    local min_cov_pct="80.0" measured_count=0 missing_primary=0
    local -a unmeasured_files=() zero_total_files=() below_min_files=()
    local rel_c base_c t_exec t_tot cov_pct
    for rel_c in "${cpu_c_files[@]}"; do
        base_c="$(basename "${rel_c}")"
        t_exec="${exec_lines_by_target["${rel_c}"]:-}"
        t_tot="${total_lines_by_target["${rel_c}"]:-}"
        if ! [[ "${t_tot}" =~ ^[0-9]+$ ]] || [[ "${t_tot}" -eq 0 ]]; then
            echo "  [INVENTORY] INVALID    ${rel_c} (EXECUTED_LINES=${t_exec:-missing}, TOTAL_EXECUTABLE_LINES=${t_tot:-missing})"
            zero_total_files+=("${rel_c}")
            if [[ "${base_c}" == "es_image_ops_cpu.c" ]]; then
                missing_primary=1
            fi
        elif ! [[ "${t_exec}" =~ ^[0-9]+$ ]] || [[ "${t_exec}" -le 0 ]]; then
            echo "  [INVENTORY] UNMEASURED ${rel_c} (EXECUTED_LINES=${t_exec:-missing}, TOTAL_EXECUTABLE_LINES=${t_tot})"
            unmeasured_files+=("${rel_c}")
            if [[ "${base_c}" == "es_image_ops_cpu.c" ]]; then
                missing_primary=1
            fi
        else
            cov_pct="$(format_pct2_ratio "${t_exec}" "${t_tot}")"
            if decimal_lt "${cov_pct}" "${min_cov_pct}"; then
                echo "  [INVENTORY] BELOW_MIN  ${rel_c} (EXECUTED_LINES=${t_exec}/${t_tot}, ${cov_pct}% < ${min_cov_pct}%)"
                below_min_files+=("${rel_c}:${cov_pct}%")
            else
                echo "  [INVENTORY] MEASURED   ${rel_c} (EXECUTED_LINES=${t_exec}/${t_tot}, ${cov_pct}%)"
            fi
            measured_count=$((measured_count + 1))
        fi
    done
    if [[ "${missing_primary}" -ne 0 ]]; then
        echo "FAIL [check6:cpu-c-inventory] primary target kernels/cpu/es_image_ops_cpu.c is missing, has 0 executed lines, or has TOTAL_EXECUTABLE_LINES == 0 in coverage report" >&2
        FAILURES=$((FAILURES + 1))
    elif [[ "${#zero_total_files[@]}" -gt 0 ]]; then
        echo "FAIL [check6:cpu-c-inventory] TOTAL_EXECUTABLE_LINES == 0 or missing for: ${zero_total_files[*]}" >&2
        FAILURES=$((FAILURES + 1))
    elif [[ "${STRICT_ALL_C}" -eq 1 && "${#unmeasured_files[@]}" -gt 0 ]]; then
        echo "FAIL [check6:cpu-c-inventory] --strict-all-c: ${#unmeasured_files[@]}/${#cpu_c_files[@]} unmeasured: ${unmeasured_files[*]}" >&2
        FAILURES=$((FAILURES + 1))
    elif [[ "${#below_min_files[@]}" -gt 0 ]]; then
        echo "FAIL [check6:cpu-c-inventory] below minimum line coverage ${min_cov_pct}%: ${below_min_files[*]}" >&2
        FAILURES=$((FAILURES + 1))
    else
        echo "PASS [check6:cpu-c-inventory] ${measured_count}/${#cpu_c_files[@]} measured with EXECUTED_LINES > 0, TOTAL_EXECUTABLE_LINES > 0, and >= ${min_cov_pct}% coverage"
    fi
}
