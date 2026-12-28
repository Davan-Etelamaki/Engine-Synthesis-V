# line_coverage_v_helpers.sh — Extracted V-target resolution and measurement helpers
# sourced by scripts/check_line_coverage.sh to stay well under the monolith statement limit.

set -o pipefail
resolve_direct_v_tests() {
    local target_base="$1"
    local -n out_arr="$2"
    out_arr=()
    local target_file="${REPO_ROOT}/kernels/cpu/${target_base}.c"
    [[ -f "${target_file}" ]] || return 0
    local -a syms=()
    collect_es_symbols "${target_file}" syms
    [[ "${#syms[@]}" -gt 0 ]] || return 0
    local sym_re
    sym_re="$(IFS='|'; echo "${syms[*]}")"
    local pattern='C\.('"${sym_re}"')([^A-Za-z0-9_]|$)'
    local search_rc=0
    search_files_for_regex "${REPO_ROOT}/src" '*_test.v' "${pattern}" || search_rc=$?
    if [[ "${search_rc}" -ge 2 ]]; then
        echo "FATAL: direct C symbol test search failed for ${target_base} (rc=${search_rc})" >&2
        return 1
    fi
    local f rel
    local -a rels=()
    for f in "${SEARCH_MATCHES[@]}"; do
        rel="${f#"${REPO_ROOT}/"}"
        rels+=("${rel}")
    done
    order_unique_strings rels
    out_arr=("${rels[@]}")
}

resolve_v_targets() {
    V_TARGETS=()
    V_SCOPE_LABEL=""
    local -a mapping_targets=()
    local rel req
    if [[ "${#TARGET_RELS[@]}" -gt 0 ]]; then
        mapping_targets=("${TARGET_RELS[@]}")
    fi
    for req in "${V_TARGET_REQS[@]}"; do
        case "${req}" in
            derived)
                if [[ "${#mapping_targets[@]}" -eq 0 ]]; then
                    _derived_cpu_abs=()
                    list_direct_entries_ordered "${REPO_ROOT}/kernels/cpu" _derived_cpu_abs
                    for _entry in "${_derived_cpu_abs[@]}"; do
                        _base="${_entry##*/}"
                        if [[ "${_base}" == *.c ]]; then
                            mapping_targets+=("${_entry#"${REPO_ROOT}/"}")
                        fi
                    done
                    [[ "${#mapping_targets[@]}" -gt 0 ]] || { echo "FATAL: --v-target derived found no kernels/cpu/*.c targets" >&2; return 1; }
                fi
                local base
                for base in "${mapping_targets[@]}"; do
                    base="$(basename "${base}" .c)"
                    local -a mapped=()
                    resolve_direct_v_tests "${base}" mapped || return 1
                    local m
                    for m in "${mapped[@]}"; do
                        if is_gpu_test_path "${m}"; then
                            V_GPU_MAPPED+=("${m}")
                        else
                            V_TARGETS+=("${m}")
                        fi
                    done
                done
                V_SCOPE_LABEL="${V_SCOPE_LABEL:+${V_SCOPE_LABEL},}derived-direct-cpu-c-symbol-tests"
                ;;
            all)
                _all_src_abs=()
                list_entries_ordered "${REPO_ROOT}/src" _all_src_abs f
                for _entry in "${_all_src_abs[@]}"; do
                    _base="${_entry##*/}"
                    if [[ "${_base}" == *_test.v && "${_base}" != *_gpu_test.v && "${_base}" != *_gpu_integration_test.v ]]; then
                        V_TARGETS+=("${_entry#"${REPO_ROOT}/"}")
                    fi
                done
                V_SCOPE_LABEL="${V_SCOPE_LABEL:+${V_SCOPE_LABEL},}all-host-tests"
                ;;
            *)
                if [[ "${req}" != *_test.v || ! -f "${REPO_ROOT}/${req}" ]]; then
                    echo "FATAL: --v-target must be an existing *_test.v path, 'derived', or 'all': ${req}" >&2
                    return 1
                fi
                V_TARGETS+=("${req}")
                V_SCOPE_LABEL="${V_SCOPE_LABEL:+${V_SCOPE_LABEL},}explicit"
                ;;
        esac
    done
    if [[ "${#V_TARGETS[@]}" -gt 0 ]]; then
        order_unique_strings V_TARGETS
    fi
    return 0
}

measure_v_targets() {
    local -a vtargets=("$@")
    local count="${#vtargets[@]}"
    [[ "${count}" -gt 0 ]] || { echo "FATAL: no V coverage tests resolved" >&2; return 1; }
    local v_bin=""
    v_bin="$(command -v v 2>/dev/null || echo "${HOME}/.local/bin/v")"
    [[ -x "${v_bin}" ]] || { echo "FATAL: V compiler not found for --v-target" >&2; return 1; }
    command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required for --v-target" >&2; return 1; }
    if ! command -v flock >/dev/null 2>&1; then
        echo "FATAL: flock is required to serialize V coverage cache access" >&2
        return 1
    fi
    local v_vcache="${REPO_ROOT}/.v3cache/v3_vcov_modcache"
    mkdir -p "${v_vcache}"
    local vcov_lock="${REPO_ROOT}/.v3cache/.vcov_measure.lock"
    local vcov_lock_wait="${ESV_VCOV_LOCK_WAIT_SEC:-30}"
    if [[ ! "${vcov_lock_wait}" =~ ^[1-9][0-9]*$ ]]; then vcov_lock_wait=30; fi
    exec 7>"${vcov_lock}"
    if ! flock -x -w "${vcov_lock_wait}" 7; then
        set +e
        exec 7>&-
        set -e
        echo "FATAL: timed out waiting ${vcov_lock_wait}s for V coverage lock ${vcov_lock}" >&2
        return 1
    fi
    local inner_rc=0
    if _measure_v_targets_locked "${v_bin}" "${v_vcache}" "${vtargets[@]}"; then
        inner_rc=0
    else
        inner_rc=$?
    fi
    set +e
    flock -u 7
    exec 7>&-
    set -e
    return "${inner_rc}"
}

_measure_v_targets_locked() {
    local v_bin="$1" v_vcache="$2"
    shift 2
    local -a vtargets=("$@")
    local count="${#vtargets[@]}"
    local vtmp_root="${TMP_DIR}/vcov_all_$$"
    mkdir -p "${vtmp_root}"
    local v_script_hash="" v_tree_hash="" v_merged_hash="" report=""
    local cov_jobs
    cov_jobs="$(esv_cov_jobs)"
    local i rel run_dir
    for i in "${!vtargets[@]}"; do
        rel="${vtargets[$i]}"
        if [[ ! -f "${REPO_ROOT}/${rel}" ]]; then
            echo "FATAL: V coverage test not found: ${REPO_ROOT}/${rel}" >&2
            return 1
        fi
    done
    if [[ "${SELF_TEST}" -eq 0 && -f "${REPO_ROOT}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        v_script_hash="$(gate_cache_hash_files "${REPO_ROOT}" "scripts/check_line_coverage.sh" "scripts/lib/line_coverage_helpers.sh" "scripts/lib/line_coverage_v_helpers.sh" "scripts/lib/coverage_encounters.sh" "scripts/lib/gate_cache.sh")" || v_script_hash=""
        if [[ -n "${v_script_hash}" ]]; then
            v_tree_hash="$(
                gate_cache_emit_v_pkg_closure_nul "${REPO_ROOT}" "${vtargets[@]}" \
                    | gate_cache_hash_nul_stdin "${REPO_ROOT}" "vcov_tree_v2:${v_script_hash}"
            )" || v_tree_hash=""
            if [[ -n "${v_tree_hash}" ]]; then
                local _vtargets_digest
                _vtargets_digest="$(printf '%s\n' "${vtargets[@]}" | sha256sum)" || _vtargets_digest=""
                v_merged_hash="$(printf 'vcov_m:%s:%s:%s:%s:%s:%s\n' "${v_script_hash}" "${v_tree_hash}" "${V_SCOPE_LABEL}" "${TOP_RANGES}" "${count}" "${_vtargets_digest%% *}" | sha256sum)" || v_merged_hash=""
                v_merged_hash="${v_merged_hash%% *}"
            fi
        fi
        if [[ -n "${v_merged_hash}" ]] && gate_cache_try_copy "${REPO_ROOT}" "vcov_merged" "${v_merged_hash}" "${vtmp_root}/cached_report.txt"; then
            awk -v rf="${vtmp_root}/cached_rep_only.txt" -v ef="${TMP_DIR}/encounters_tsv/v_targets.tsv" '
                $0 == "---COV_ENCOUNTERS---" { mode = 1; next }
                mode == 0 { print > rf }
                mode == 1 { print > ef }
            ' "${vtmp_root}/cached_report.txt"
            report="$(<"${vtmp_root}/cached_rep_only.txt")"
            printf '%s\n' "${report}"
            V_COVERAGE_MEASURED=1
            local _vrep_line _vchecked=0
            V_COVERAGE_PCT=""
            while IFS= read -r _vrep_line || [[ -n "${_vrep_line}" ]]; do
                if (( ! _vchecked )) && [[ "${_vrep_line}" == "V_COVERAGE_PCT:"* ]]; then
                    _vchecked=1
                    if [[ "${_vrep_line}" =~ ^V_COVERAGE_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]]; then
                        V_COVERAGE_PCT="${BASH_REMATCH[1]}"
                    fi
                fi
            done <<< "${report}"
            if [[ -z "${V_COVERAGE_PCT}" ]]; then
                echo "FATAL: V coverage report missing V_COVERAGE_PCT for scope=${V_SCOPE_LABEL},tests=${count}" >&2
                return 1
            fi
            if [[ -n "${MIN_V_PCT}" ]]; then
                if decimal_lt "${V_COVERAGE_PCT}" "${MIN_V_PCT}"; then
                    echo "[FAIL] v line coverage ${V_COVERAGE_PCT}% < min ${MIN_V_PCT}% (scope=${V_SCOPE_LABEL},tests=${count})" >&2
                    return 1
                fi
                echo "[PASS] v line coverage ${V_COVERAGE_PCT}% >= min ${MIN_V_PCT}% (scope=${V_SCOPE_LABEL},tests=${count})"
            fi
            return 0
        fi
    fi

    local hits_file="${vtmp_root}/hits.txt" points_file="${vtmp_root}/points.tsv"
    local unc_raw="${vtmp_root}/uncovered_raw.tsv"
    local runner_bin="${REPO_ROOT}/build/bin/es_test_runner"
    if [[ "${SELF_TEST}" -eq 0 && "${count}" -gt 1 && -x "${runner_bin}" ]]; then
        printf '%s\n' "${vtargets[@]}" > "${vtmp_root}/vtargets.list"
        local -a ff_args=()
        if [[ -n "${FAST_VERIFY_FAIL_FAST:-}" ]]; then
            ff_args=(--fail-fast "${FAST_VERIFY_FAIL_FAST}")
        fi
        if ! _clc_run_lowprio "${runner_bin}" --repo "${REPO_ROOT}" --mode vcov --list "${vtmp_root}/vtargets.list" \
            --v-bin "${v_bin}" --vcache "${v_vcache}" --work-tmp "${vtmp_root}" --jobs "${cov_jobs}" \
            "${ff_args[@]}" \
            --vcov-out-hits "${hits_file}" --vcov-out-points "${points_file}"; then
            echo "FATAL: es_test_runner --mode vcov failed" >&2
            return 1
        fi
    else
        local -a pids=() pid_idxs=() run_dirs=()
        local max_jobs="${cov_jobs}" active_jobs=0
        for i in "${!vtargets[@]}"; do
            rel="${vtargets[$i]}"
            run_dir="${vtmp_root}/run_${i}"
            mkdir -p "${run_dir}/cov" "${run_dir}/vtmp"
            run_dirs+=("${run_dir}")
            while (( active_jobs >= max_jobs )); do
                wait -n 2>/dev/null || :
                active_jobs=$((active_jobs - 1))
            done
            (
                cd "${REPO_ROOT}"
                if ! VTMP="${run_dir}/vtmp" V3CACHE="${v_vcache}" timeout --foreground -k 5 30 "${v_bin}" -cc tcc -coverage "${run_dir}/cov" \
                    -enable-globals -path "src:@vlib:@vmodules" -o "${run_dir}/test_bin" "${rel}"; then
                    VTMP="${run_dir}/vtmp" V3CACHE="${v_vcache}" timeout --foreground -k 5 30 "${v_bin}" -coverage "${run_dir}/cov" \
                        -enable-globals -path "src:@vlib:@vmodules" -o "${run_dir}/test_bin" "${rel}" || exit $?
                fi
                if [[ -x "${run_dir}/test_bin" ]]; then
                    timeout --foreground -k 5 30 "${run_dir}/test_bin" || exit $?
                fi
            ) > "${run_dir}/vtest.log" 2>&1 &
            pids+=("$!")
            pid_idxs+=("${i}")
            active_jobs=$((active_jobs + 1))
        done
        local fail=0 csv_n meta_n p_idx
        for p_idx in "${!pids[@]}"; do
            i="${pid_idxs[${p_idx}]}"
            if ! wait "${pids[${p_idx}]}"; then
                echo "FATAL: V coverage test failed: ${vtargets[${i}]}" >&2
                tail -n 30 "${run_dirs[${i}]}/vtest.log" >&2
                fail=1
                continue
            fi
            csv_n="$(count_files_maxdepth1 "${run_dirs[${i}]}/cov" 'vcounters_*.csv')"
            meta_n="$(count_files_maxdepth1 "${run_dirs[${i}]}/cov/meta" '*.json')"
            if [[ "${csv_n}" -eq 0 || "${meta_n}" -eq 0 ]]; then
                echo "FATAL: V coverage instrumentation produced no counters/meta for ${vtargets[${i}]}" >&2
                tail -n 20 "${run_dirs[${i}]}/vtest.log" >&2
                fail=1
            fi
        done
        if [[ "${fail}" -ne 0 ]]; then return 1; fi
        local all_hits_raw="${vtmp_root}/hits_raw.txt" all_points_raw="${vtmp_root}/points_raw.tsv"
        : > "${all_hits_raw}"
        : > "${all_points_raw}"
        local root_arg="${REPO_ROOT}" _tf
        for i in "${!vtargets[@]}"; do
            run_dir="${run_dirs[${i}]}"
            local -a t_csvs=() t_metas=()
            for _tf in "${run_dir}/cov"/vcounters_*.csv; do [[ -r "${_tf}" ]] && t_csvs+=("${_tf}"); done
            for _tf in "${run_dir}/cov/meta"/*.json; do [[ -r "${_tf}" ]] && t_metas+=("${_tf}"); done
            if [[ "${#t_csvs[@]}" -gt 0 ]]; then
                awk -F',' 'FNR<=1||$1~/^#/{next} $2~/^[0-9]+$/&&$3~/^[0-9]+$/&&($3+0)>0{k=$1":"$2;if(!(k in s)){s[k]=1;print k}}' "${t_csvs[@]}" >> "${all_hits_raw}"
            fi
            if [[ "${#t_metas[@]}" -gt 0 ]]; then
                jq -r --arg root "${root_arg}" 'select(.file!=null and (.file|startswith($root+"/src/")))|.fhash as $h|.file as $f|.points|to_entries[]|"\($h)\t\(.key)\t\(.value)\t\($f)"' "${t_metas[@]}" >> "${all_points_raw}"
            fi
        done
        LC_ALL=C sort -u "${all_hits_raw}" > "${hits_file}"
        awk -F'\t' '{ k = $1 "\t" $2; if (!(k in seen)) { seen[k] = 1; print } }' "${all_points_raw}" > "${points_file}"
    fi
    local total_points
    total_points="$(count_records_file "${points_file}")"
    if [[ "${total_points}" -le 0 ]]; then
        echo "FATAL: V coverage found zero repo src points for scope ${V_SCOPE_LABEL}" >&2
        return 1
    fi
    local scope_label="scope=${V_SCOPE_LABEL},tests=${count}"
    : > "${unc_raw}"
    local stats_line=""
    stats_line="$(awk -F'\t' -v root="${REPO_ROOT}/" -v ufile="${unc_raw}" '
        NR == FNR { hit[$0] = 1; next }
        {
            f = $4
            if (index(f, root) == 1) { f = substr(f, length(root) + 1) }
            lno = ($3 ~ /^-?[0-9]+$/) ? ($3 + 0) : 0
            lk = f "\t" lno
            if (!(lk in line_seen)) { line_seen[lk] = 1; line_hit[lk] = 0; line_file[lk] = f; line_no[lk] = lno }
            k = $1 ":" $2
            if (k in hit) { line_hit[lk] = 1 }
        }
        END {
            for (lk in line_seen) {
                f = line_file[lk]
                if (!(f in sf)) { sf[f] = 1; nf++ }
                tot++
                if (line_hit[lk] == 1) {
                    ex++
                } else {
                    print f "\t" line_no[lk] > ufile
                    nunc++
                }
            }
            printf "%d\t%d\t%d\t%d\n", nf + 0, tot + 0, ex + 0, nunc + 0
        }
    ' "${hits_file}" "${points_file}")"
    local _nfiles=0 _total=0 _exec=0 _nunc=0
    IFS=$'\t' read -r _nfiles _total _exec _nunc <<< "${stats_line}"
    local _pct
    _pct="$(format_pct2_ratio "${_exec}" "${_total}")"
    local _top_n=$((10#${TOP_RANGES}))
    local _limit="${_top_n}"
    if (( _limit > _nunc )); then
        _limit="${_nunc}"
    fi
    local -a _vlines=()
    _vlines+=("V_LINE_COVERAGE target=${scope_label} files=${_nfiles} tests=${count}")
    _vlines+=("V_EXECUTED_LINES: ${_exec}")
    _vlines+=("V_TOTAL_EXECUTABLE_LINES: ${_total}")
    _vlines+=("V_UNCOVERED_LINES: $((_total - _exec))")
    _vlines+=("V_COVERAGE_PCT: ${_pct}%")
    _vlines+=("V_TOP_UNCOVERED_RANGES (top ${_limit} of ${_nunc} lines):")
    if (( _nunc == 0 )); then
        _vlines+=("  none")
    elif (( _top_n > 0 )); then
        local _ranges_out=""
        _ranges_out="$(LC_ALL=C sort -t $'\t' -k1,1 -k2,2n "${unc_raw}" | awk -F'\t' -v top_n="${_top_n}" '
            BEGIN { printed = 0; has = 0 }
            function emit_range() {
                if (!has || printed >= top_n) return
                if (e != s) {
                    printf "  %s: L%d-L%d (%d lines)\n", cur_f, s, e, (e - s + 1)
                } else {
                    printf "  %s: L%d\n", cur_f, s
                }
                printed++
            }
            {
                if (printed >= top_n) next
                f = $1
                lno = $2 + 0
                if (!has) {
                    cur_f = f; s = lno; e = lno; has = 1
                } else if (f == cur_f && lno <= e + 1) {
                    if (lno > e) e = lno
                } else {
                    emit_range()
                    if (printed >= top_n) { has = 0; next }
                    cur_f = f; s = lno; e = lno; has = 1
                }
            }
            END { emit_range() }
        ')"
        if [[ -n "${_ranges_out}" ]]; then
            local _rl
            while IFS= read -r _rl; do
                _vlines+=("${_rl}")
            done <<< "${_ranges_out}"
        fi
    fi
    report="$(printf '%s\n' "${_vlines[@]}")"
    extract_v_encounters_tsv "${hits_file}" "${points_file}" "${REPO_ROOT}" "${vtmp_root}/encounters.tsv"
    cp -f "${vtmp_root}/encounters.tsv" "${TMP_DIR}/encounters_tsv/v_targets.tsv"
    if [[ -n "${v_merged_hash}" ]]; then
        {
            printf '%s\n' "${report}"
            printf '%s\n' "---COV_ENCOUNTERS---"
            cat "${vtmp_root}/encounters.tsv"
        } > "${vtmp_root}/merged_report.txt"
        gate_cache_store "${REPO_ROOT}" "vcov_merged" "${v_merged_hash}" "${vtmp_root}/merged_report.txt"
    fi
    printf '%s\n' "${report}"
    V_COVERAGE_MEASURED=1
    local _vrep_line _vchecked=0
    V_COVERAGE_PCT=""
    while IFS= read -r _vrep_line || [[ -n "${_vrep_line}" ]]; do
        if (( ! _vchecked )) && [[ "${_vrep_line}" == "V_COVERAGE_PCT:"* ]]; then
            _vchecked=1
            if [[ "${_vrep_line}" =~ ^V_COVERAGE_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]]; then
                V_COVERAGE_PCT="${BASH_REMATCH[1]}"
            fi
        fi
    done <<< "${report}"
    if [[ -z "${V_COVERAGE_PCT}" ]]; then
        echo "FATAL: V coverage report missing V_COVERAGE_PCT for ${scope_label}" >&2
        return 1
    fi
    if [[ -n "${MIN_V_PCT}" ]]; then
        local vpct="${V_COVERAGE_PCT}"
        if decimal_lt "${vpct}" "${MIN_V_PCT}"; then
            echo "[FAIL] v line coverage ${vpct}% < min ${MIN_V_PCT}% (${scope_label})" >&2
            return 1
        fi
        echo "[PASS] v line coverage ${vpct}% >= min ${MIN_V_PCT}% (${scope_label})"
    fi
    return 0
}
