#!/usr/bin/env bash
# Sourced helper library for overlapping the CUDA .so build with CPU tests in fast_verify.sh.
# Sourced from scripts/lib/verify_cov/fast_verify_lanes.sh; no top-level side effects.

_fv_overlap_budget_split() {
    local max_tot="$1" heavy_cuda="${2-0}" cpu_j=2 cuda_j=0
    [[ "${max_tot}" =~ ^[1-9][0-9]*$ ]] && (( max_tot >= 2 )) || return 1
    [[ "${heavy_cuda}" == "0" || "${heavy_cuda}" == "1" ]] || return 1
    if (( heavy_cuda == 1 || max_tot < 6 )); then
        cpu_j=1
    fi
    cuda_j=$(( max_tot - cpu_j ))
    (( cuda_j >= 1 && cpu_j >= 1 && cuda_j + cpu_j <= max_tot )) || return 1
    printf '%d %d\n' "${cuda_j}" "${cpu_j}"
}

_fv_cuda_header_rebuild_heavy() {
    local root="$1"
    local so_path="${root}/bin/libes_kernels.so"
    [[ -f "${so_path}" ]] || return 0
    local -a hdr_dirs=()
    [[ -d "${root}/kernels/cuda/common" ]] && hdr_dirs+=("${root}/kernels/cuda/common")
    [[ -d "${root}/kernels/include" ]] && hdr_dirs+=("${root}/kernels/include")
    (( ${#hdr_dirs[@]} > 0 )) || return 1
    local hit="" f_rc=0
    if hit="$(find -L "${hdr_dirs[@]}" -type f \( -name '*.h' -o -name '*.cuh' -o -name '*.hpp' \) -newer "${so_path}" -print -quit)"; then
        f_rc=0
    else
        f_rc=$?
    fi
    if [[ "${f_rc}" -ne 0 ]]; then
        return 0
    fi
    [[ -n "${hit}" ]] && return 0
    return 1
}

_fv_overlap_wave_comp_jobs() {
    local max_tot="$1" b_j="$2" c_j="$3" cs_j="$4" pre_s="$5" pre_d="$6" pre_j="$7" g_j="$8"
    if [[ "${pre_s}" -eq 1 && "${pre_d}" -eq 0 ]] && (( c_j > 1 )) && (( b_j + c_j + cs_j + pre_j + g_j > max_tot )); then
        local trimmed=$(( max_tot - b_j - cs_j - pre_j - g_j ))
        if (( trimmed < 1 )); then trimmed=1; fi
        if (( trimmed < c_j )); then c_j="${trimmed}"; fi
    fi
    printf '%d\n' "${c_j}"
}

_fv_drop_lane_slot() {
    local sf="$1/lane_slots" lf="$1/lane_slots.lock" drop_pid="$2"
    [[ -f "${sf}" ]] || return 0
    _fv_drop_ls_locked() {
        local lp="" ls="" kept="" tmp_sf=""
        while read -r lp ls || [[ -n "${lp}" ]]; do
            [[ "${lp}" =~ ^[1-9][0-9]*$ && "${lp}" != "${drop_pid}" ]] || continue
            kept+="${lp} ${ls}"$'\n'
        done < "${sf}"
        tmp_sf="${sf}.tmp.$$"
        printf '%s' "${kept}" > "${tmp_sf}" && mv -f "${tmp_sf}" "${sf}" || rm -f "${tmp_sf}"
    }
    if command -v flock >/dev/null 2>&1; then
        (flock -x 9 && _fv_drop_ls_locked) 9>"${lf}"
    else
        _fv_drop_ls_locked
    fi
}

_fv_ov_num() {
    local v=""
    v="$(cat "$1" 2>/dev/null || printf '%s' "$2")"
    [[ "${v}" =~ ^[0-9]+$ ]] && printf '%s\n' "${v}" || printf '%s\n' "$3"
}

_fv_ov_stop_drop() {
    _fv_kill_tree "$2"
    wait "$2" >/dev/null 2>&1 || :
    _fv_drop_lane_slot "$1" "$2"
}

_fv_run_cuda_build_with_cpu_overlap() {
    local root="$1" work_tmp="$2" cuda_j="$3" cpu_j="$4" max_tot="$5" cpu_lib="$6" helpers_lib="$7" v_bin="$8" vcache="$9" clist="${10}" ff="${11}" ctrace="${12}"
    _FV_OV_BUILD_RC=1
    _FV_OV_CUDA_MS=0
    _FV_OV_CPU_PID=""
    _FV_OV_CPU_DONE=1
    _FV_OV_CPU_RC=1
    _FV_OV_ABORT_ORIGIN=""
    rm -f "${work_tmp}/cuda_build.ms" "${work_tmp}/cuda_build.rc" "${work_tmp}/cpu_tests.ms" "${work_tmp}/cpu_tests.rc"
    local cb_pid="" cp_pid="" tb0="" done_pid="" wrc=0 brc=1 crc=0 cpu_done_now=0 now_elap=0
    local _ov_wrap='
        source "$1"
        source "$2"
        tag="$3"
        wt="$4"
        ff="$5"
        shift 5
        if [[ "${tag}" == "cpu_tests" ]]; then
            export ESV_FV_WORK_TMP="${wt}" ESV_FV_LANE_PID="${BASHPID:-$$}" ESV_FV_MAX_TOTAL="$1"
        else
            export ESV_MAX_MAKE_JOBS="$1"
            unset JOBS
        fi
        shift
        t0="$(now_ms)"
        rc=0
        "$@" || rc=$?
        printf "%d\n" "$(( $(now_ms) - t0 ))" > "${wt}/${tag}.ms"
        ff_val="$(cat "${ff}" 2>/dev/null || printf "")"
        if [[ "${rc}" -eq 0 || -z "${ff_val}" || ( "${tag}" == "cpu_tests" && "${ff_val}" != "cuda_build" && "${ff_val}" != watchdog:* ) || ( "${tag}" == "cuda_build" && "${ff_val}" == "cuda_build" ) ]]; then
            printf "%d\n" "${rc}" > "${wt}/${tag}.rc"
        fi
        [[ "${rc}" -eq 0 || -f "${ff}" ]] || printf "%s\n" "${tag}" > "${ff}"
        exit "${rc}"
    '
    tb0="$(now_ms)"
    _fv_setsid_cmd bash -euo pipefail -c "${_ov_wrap}" _ "${cpu_lib}" "${helpers_lib}" cuda_build "${work_tmp}" "${ff}" "${cuda_j}" \
        run_cuda_lib_build "${root}" "${cuda_j}" </dev/null &
    cb_pid=$!
    _fv_record_lane "${work_tmp}" "${cb_pid}" "${cuda_j}"
    _fv_setsid_cmd bash -euo pipefail -c "${_ov_wrap}" _ "${cpu_lib}" "${helpers_lib}" cpu_tests "${work_tmp}" "${ff}" "${max_tot}" \
        _fv_run_cpu_tests_fast "${root}" "${v_bin}" "${vcache}" "${work_tmp}" "${cpu_j}" "${clist}" "${ctrace}" </dev/null &
    cp_pid=$!
    _fv_record_lane "${work_tmp}" "${cp_pid}" "${cpu_j}"
    wait -p done_pid -n "${cb_pid}" "${cp_pid}" || wrc=$?
    if [[ "${done_pid}" != "${cb_pid}" && "${done_pid}" != "${cp_pid}" ]]; then
        _fv_ov_stop_drop "${work_tmp}" "${cb_pid}"
        _fv_ov_stop_drop "${work_tmp}" "${cp_pid}"
        [[ -f "${ff}" ]] || printf 'overlap_wait\n' > "${ff}"
        _FV_OV_ABORT_ORIGIN="$(cat "${ff}" 2>/dev/null || printf 'overlap_wait')"
        _FV_OV_CUDA_MS=$(( $(now_ms) - tb0 ))
        return 1
    fi
    if [[ "${done_pid}" == "${cp_pid}" ]]; then
        crc="$(_fv_ov_num "${work_tmp}/cpu_tests.rc" "${wrc}" 1)"
        _fv_drop_lane_slot "${work_tmp}" "${cp_pid}"
        if [[ "${crc}" -ne 0 || -f "${ff}" ]]; then
            if [[ "${crc}" -ne 0 ]]; then
                printf '%d\n' "${crc}" > "${work_tmp}/cpu_tests.rc"
                [[ -f "${ff}" ]] || printf 'cpu_tests\n' > "${ff}"
            fi
            _fv_ov_stop_drop "${work_tmp}" "${cb_pid}"
            _FV_OV_ABORT_ORIGIN="$(cat "${ff}" 2>/dev/null || printf 'cpu_tests')"
            _FV_OV_CPU_RC="${crc}"
            now_elap=$(( $(now_ms) - tb0 ))
            _FV_OV_CUDA_MS="$(_fv_ov_num "${work_tmp}/cuda_build.ms" "${now_elap}" "${now_elap}")"
            if [[ "${crc}" -eq 0 ]]; then
                _FV_OV_BUILD_RC="$(_fv_ov_num "${work_tmp}/cuda_build.rc" 1 1)"
                [[ "${_FV_OV_ABORT_ORIGIN}" != "cuda_build" ]] || _FV_OV_ABORT_ORIGIN=""
            fi
            return 1
        fi
        wrc=0
        wait "${cb_pid}" || wrc=$?
        cpu_done_now=1
    fi
    _fv_drop_lane_slot "${work_tmp}" "${cb_pid}"
    now_elap=$(( $(now_ms) - tb0 ))
    brc="$(_fv_ov_num "${work_tmp}/cuda_build.rc" "${wrc}" 1)"
    _FV_OV_CUDA_MS="$(_fv_ov_num "${work_tmp}/cuda_build.ms" "${now_elap}" "${now_elap}")"
    _FV_OV_BUILD_RC="${brc}"
    [[ "${brc}" -eq 0 || -f "${ff}" ]] || printf 'cuda_build\n' > "${ff}"
    if [[ "${cpu_done_now}" -eq 1 ]]; then
        _FV_OV_CPU_RC=0
        return "${brc}"
    fi
    if [[ "${brc}" -ne 0 || -f "${ff}" ]]; then
        _fv_ov_stop_drop "${work_tmp}" "${cp_pid}"
        if [[ "${brc}" -eq 0 ]]; then
            _FV_OV_ABORT_ORIGIN="$(cat "${ff}" 2>/dev/null || printf 'cpu_tests')"
            _FV_OV_CPU_RC=1
            return 1
        fi
        _FV_OV_CPU_RC=0
        return "${brc}"
    fi
    if ! kill -0 "${cp_pid}" >/dev/null 2>&1; then
        wrc=0
        wait "${cp_pid}" >/dev/null 2>&1 || wrc=$?
        _fv_drop_lane_slot "${work_tmp}" "${cp_pid}"
        crc="$(_fv_ov_num "${work_tmp}/cpu_tests.rc" "${wrc}" 1)"
        _FV_OV_CPU_RC="${crc}"
        [[ "${crc}" -ne 0 ]] || return 0
        [[ -f "${ff}" ]] || printf 'cpu_tests\n' > "${ff}"
        _FV_OV_ABORT_ORIGIN="$(cat "${ff}" 2>/dev/null || printf 'cpu_tests')"
        return 1
    fi
    _FV_OV_CPU_PID="${cp_pid}"
    _FV_OV_CPU_DONE=0
    _FV_OV_CPU_RC=0
    return 0
}

_fv_check_v_bin_after_cuda_build() {
    local root="$1"
    if needs_v_bin_rebuild "${root}"; then
        need_v_rc=0
    else
        need_v_rc=$?
    fi
    if [[ "${need_v_rc}" -eq 2 ]]; then
        if [[ -n "${cpu_pre_pid}" ]]; then
            _fv_ov_stop_drop "${WORK_TMP}" "${cpu_pre_pid}"
            cpu_pre_pid=""
        fi
        build_rc=1
        aborted_early=1
        pb_record_stage_ms "build" "${cuda_build_ms}" "fail"
    elif [[ "${need_v_rc}" -eq 0 ]]; then
        build_lane_mode="v_bin"
        build_jobs=1
    else
        echo "[build] bin/engine-synthesis already fresh -> skipping V build lane, freeing slot"
        build_lane_mode=""
        build_jobs=0
        build_rc=0
        build_ms="${cuda_build_ms}"
        pb_record_stage_ms "build" "${cuda_build_ms}" "ok"
    fi
}

_fv_run_sync_cuda_build_phase() {
    local root="$1" build_j="$2"
    local t_b0 t_b1
    t_b0="$(now_ms)"
    set +e
    _fv_run_cuda_build_pgid "${root}" "${WORK_TMP}" "${build_j}" "${_fv_cpu_budget}" "${_fv_helpers}"
    build_rc=$?
    set -e
    t_b1="$(now_ms)"
    cuda_build_ms=$((t_b1 - t_b0))
    build_ms="${cuda_build_ms}"
    if [[ "${build_rc}" -ne 0 ]]; then
        pb_record_stage_ms "build" "${build_ms}" "fail"
        aborted_early=1
    fi
}

_fv_run_deferred_cuda_build_phase() {
    local root="$1"
    if [[ "${cpu_count}" -gt 0 && -f "${comp_script}" ]]; then
        defer_full_cov=1
        cpu_cov_trace="${WORK_TMP}/cpu_cov_trace"
        local _ct_pre=""
        if _ct_pre="$(_fv_partition_cpu_src_tools "${cpu_list_file}" "${cpu_src_list}" "${cpu_tools_list}" "${cpu_count}")"; then
            read -r cpu_src_cnt cpu_tools_cnt <<< "${_ct_pre}"
            if (( cpu_src_cnt > 0 && cpu_tools_cnt > 0 )); then
                cpu_tools_chained=1
                cpu_lane_list="${cpu_src_list}"
            fi
        else
            tests_rc=1
        fi
    fi
    if [[ "${tests_rc}" -eq 0 && "${cpu_count}" -gt 0 && -f "${comp_script}" ]]; then
        _fv_ensure_test_runner >/dev/null || echo "WARN [test_runner] pre-overlap _fv_ensure_test_runner failed" >&2
        local heavy_cuda=0
        if _fv_cuda_header_rebuild_heavy "${root}"; then
            heavy_cuda=1
        fi
        read -r cuda_pre_jobs cpu_pre_jobs <<< "$(_fv_overlap_budget_split "${max_total_jobs}" "${heavy_cuda}")"
        echo "[build] Overlapping CUDA .so build (-j${cuda_pre_jobs}, heavy_cuda=${heavy_cuda}) with CPU tests (-P${cpu_pre_jobs}, max_total=${max_total_jobs})"
        t_tests0="$(now_ms)"
        cpu_pre_started=1
        set +e
        _fv_run_cuda_build_with_cpu_overlap "${root}" "${WORK_TMP}" "${cuda_pre_jobs}" "${cpu_pre_jobs}" "${max_total_jobs}" \
            "${_fv_cpu_budget}" "${_fv_helpers}" "${v_bin}" "${vcache}" "${cpu_lane_list}" "${fail_fast_file}" "${cpu_cov_trace}"
        set -e
        build_rc="${_FV_OV_BUILD_RC}"
        cuda_build_ms="${_FV_OV_CUDA_MS}"
        build_ms="${cuda_build_ms}"
        cpu_pre_pid="${_FV_OV_CPU_PID}"
        cpu_pre_done="${_FV_OV_CPU_DONE}"
        echo "[lane] cuda_build_overlap done (build_rc=${build_rc}, cpu_done=${cpu_pre_done}, cpu_rc=${_FV_OV_CPU_RC}, ms=${cuda_build_ms})"
        if [[ "${build_rc}" -ne 0 ]]; then
            if [[ -n "${_FV_OV_ABORT_ORIGIN}" && "${_FV_OV_ABORT_ORIGIN}" != "cuda_build" ]]; then
                build_aborted_by_sibling=1
                build_abort_origin="${_FV_OV_ABORT_ORIGIN}"
                pb_mark_blocked "build" "${build_abort_origin}"
            else
                pb_record_stage_ms "build" "${build_ms}" "fail"
            fi
            if [[ "${_FV_OV_CPU_RC}" -ne 0 ]]; then
                tests_rc=1
                cpu_tests_ms="$(cat "${WORK_TMP}/cpu_tests.ms" 2>/dev/null || echo 0)"
                t_tests1="$(now_ms)"
                tests_ms=$((t_tests1 - t_tests0))
            fi
            aborted_early=1
        elif [[ "${_FV_OV_CPU_RC}" -ne 0 ]]; then
            pb_record_stage_ms "build" "${build_ms}" "ok"
            tests_rc=1
            cpu_tests_ms="$(cat "${WORK_TMP}/cpu_tests.ms" 2>/dev/null || echo 0)"
            t_tests1="$(now_ms)"
            tests_ms=$((t_tests1 - t_tests0))
            aborted_early=1
        fi
    elif [[ "${tests_rc}" -eq 0 ]]; then
        _fv_run_sync_cuda_build_phase "${root}" "${jobs}"
    fi
    if [[ "${aborted_early}" -eq 0 && "${build_rc}" -eq 0 && "${tests_rc}" -eq 0 ]]; then
        _fv_check_v_bin_after_cuda_build "${root}"
    fi
    defer_cuda_build=0
}

_fv_prepare_cpu_pre_for_wave() {
    local -n _w_pids="$1"
    if [[ "${cpu_pre_started}" -eq 1 && "${cpu_pre_done}" -eq 0 && -n "${cpu_pre_pid}" ]]; then
        if kill -0 "${cpu_pre_pid}" >/dev/null 2>&1; then
            _w_pids+=("${cpu_pre_pid}")
        else
            local _cpr=0
            wait "${cpu_pre_pid}" >/dev/null 2>&1 || _cpr=$?
            _fv_drop_lane_slot "${WORK_TMP}" "${cpu_pre_pid}"
            cpu_pre_pid=""
            cpu_pre_done=1
            _cpr="$(cat "${WORK_TMP}/cpu_tests.rc" 2>/dev/null || printf '%s' "${_cpr}")"
            if [[ ! "${_cpr}" =~ ^[0-9]+$ || "${_cpr}" -ne 0 ]]; then
                [[ -f "${fail_fast_file}" ]] || printf 'cpu_tests\n' > "${fail_fast_file}"
                pre_failed=1
                tests_rc=1
            fi
        fi
    fi
}
