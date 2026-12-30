#!/usr/bin/env bash
# Deterministic FIFO-synchronized self-tests for scripts/lib/fast_verify_overlap/fast_verify_overlap.sh.
# Sourced by scripts/lib/verify_cov/fast_verify_selftest.sh; zero shell sleep.

_fv_run_overlap_selftests() {
    local base_tmp="$1" bld_dir="$2" mock_fastv="$3" script_dir="$4"
    local ov_split="" ov_split4="" ov_bad_rc=0
    ov_split="$(_fv_overlap_budget_split 6)"
    ov_split4="$(_fv_overlap_budget_split 4)"
    _fv_overlap_budget_split 1 >/dev/null 2>&1 || ov_bad_rc=$?
    if [[ "${ov_split}" != "4 2" || "${ov_split4}" != "3 1" || "${ov_bad_rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL [overlap-budget-split]: expected '4 2', '3 1', and rc!=0 for 1 (got '${ov_split}', '${ov_split4}', bad_rc=${ov_bad_rc})" >&2
        return 1
    fi
    local ov_tmp="${base_tmp}/overlap_cpu_fail" ov_lib="${base_tmp}/mock_overlap_helper.sh" ov_fifo="${base_tmp}/ov_cb.fifo" ov_ready="${base_tmp}/ov_ready.fifo" ov_rc=0 ov_cb_pid="" ov_gc_pid=""
    mkdir -p "${ov_tmp}"
    mkfifo "${ov_fifo}" "${ov_ready}"
    : > "${ov_tmp}/lane_pids"
    : > "${ov_tmp}/lane_slots"
    printf 'src/a_test.v\n' > "${ov_tmp}/cpu.list"
    cat > "${ov_lib}" <<EOF
now_ms() { date +%s%3N; }
run_cuda_lib_build() {
    printf '%s\n' "\${BASHPID:-\$\$}" > "${ov_tmp}/cb_inner.pid"
    printf '%s:%s\n' "\${ESV_MAX_MAKE_JOBS:-}" "\${JOBS:-}" > "${ov_tmp}/cb_env"
    cat "${ov_fifo}" >/dev/null &
    printf '%s\n' "\$!" > "${ov_tmp}/cb_gc.pid"
    printf 'ready\n' > "${ov_ready}"
    wait
    return 0
}
_fv_run_cpu_tests_fast() {
    read -r _ < "${ov_ready}"
    printf 'cpu_compile:mock\n' > "${ov_tmp}/fail_fast"
    return 1
}
EOF
    _fv_run_cuda_build_with_cpu_overlap "${bld_dir}" "${ov_tmp}" 4 2 6 "${script_dir}/lib/verify_cov/cpu_budget.sh" "${ov_lib}" "${mock_fastv}/v" "${ov_tmp}/vc" "${ov_tmp}/cpu.list" "${ov_tmp}/fail_fast" "${ov_tmp}/trace" || ov_rc=$?
    ov_cb_pid="$(cat "${ov_tmp}/cb_inner.pid" 2>/dev/null || printf '')"
    ov_gc_pid="$(cat "${ov_tmp}/cb_gc.pid" 2>/dev/null || printf '')"
    if [[ "${ov_rc}" -eq 0 || "${_FV_OV_BUILD_RC}" -eq 0 || "${_FV_OV_CPU_RC}" -eq 0 || "$(cat "${ov_tmp}/cpu_tests.rc" 2>/dev/null || printf '')" != "1" || ! -s "${ov_tmp}/cpu_tests.ms" || "$(cat "${ov_tmp}/cb_env" 2>/dev/null || printf '')" != "4:" || -s "${ov_tmp}/lane_slots" ]]; then
        echo "SELF-TEST FAIL [overlap-cpu-fail-kills-cuda]: unexpected state (rc=${ov_rc}, brc=${_FV_OV_BUILD_RC}, crc=${_FV_OV_CPU_RC}, ff='$(cat "${ov_tmp}/fail_fast" 2>/dev/null || printf '')', env='$(cat "${ov_tmp}/cb_env" 2>/dev/null || printf '')', slots='$(cat "${ov_tmp}/lane_slots" 2>/dev/null || printf '')')" >&2
        _fv_kill_lane_pids "${ov_tmp}"
        timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "${ov_fifo}" 2>/dev/null || :
        return 1
    fi
    if [[ -z "${ov_cb_pid}" || -z "${ov_gc_pid}" ]] || kill -0 "${ov_cb_pid}" >/dev/null 2>&1 || kill -0 "${ov_gc_pid}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [overlap-cpu-fail-kills-cuda]: CUDA pid '${ov_cb_pid}' or grandchild '${ov_gc_pid}' missing or survived" >&2
        _fv_kill_lane_pids "${ov_tmp}"
        timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "${ov_fifo}" 2>/dev/null || :
        return 1
    fi
    # Simultaneous completion race: CPU exits 0 while fail_fast=cuda_build exists -> cpu_tests.rc stays 0.
    local ovr_tmp="${base_tmp}/overlap_race" ovr_lib="${base_tmp}/mock_ov_race.sh" ovr_ready="${base_tmp}/ovr_ready.fifo" ovr_hold="${base_tmp}/ovr_hold.fifo" ovr_rc=0
    mkdir -p "${ovr_tmp}"
    mkfifo "${ovr_ready}" "${ovr_hold}"
    : > "${ovr_tmp}/lane_pids"
    : > "${ovr_tmp}/lane_slots"
    printf 'src/a_test.v\n' > "${ovr_tmp}/cpu.list"
    cat > "${ovr_lib}" <<EOF
now_ms() { date +%s%3N; }
run_cuda_lib_build() {
    printf 'cuda_build\n' > "${ovr_tmp}/fail_fast"
    printf 'ready\n' > "${ovr_ready}"
    read -r _ < "${ovr_hold}"
    return 2
}
_fv_run_cpu_tests_fast() {
    read -r _ < "${ovr_ready}"
    return 0
}
EOF
    _fv_run_cuda_build_with_cpu_overlap "${bld_dir}" "${ovr_tmp}" 4 2 6 "${script_dir}/lib/verify_cov/cpu_budget.sh" "${ovr_lib}" "${mock_fastv}/v" "${ovr_tmp}/vc" "${ovr_tmp}/cpu.list" "${ovr_tmp}/fail_fast" "${ovr_tmp}/trace" || ovr_rc=$?
    if [[ "${ovr_rc}" -eq 0 || "${_FV_OV_CPU_RC}" -ne 0 || "$(cat "${ovr_tmp}/cpu_tests.rc" 2>/dev/null || printf '')" != "0" || "${_FV_OV_BUILD_RC}" -eq 0 ]]; then
        echo "SELF-TEST FAIL [overlap-race-preserves-cpu-rc0]: rc=${ovr_rc} brc=${_FV_OV_BUILD_RC} crc=${_FV_OV_CPU_RC} file_crc='$(cat "${ovr_tmp}/cpu_tests.rc" 2>/dev/null || printf '')'" >&2
        _fv_kill_lane_pids "${ovr_tmp}"
        timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "${ovr_hold}" 2>/dev/null || :
        return 1
    fi
    # Trailing-line without newline in _fv_drop_lane_slot under flock.
    printf '111 2\n222 4' > "${ovr_tmp}/lane_slots"
    _fv_drop_lane_slot "${ovr_tmp}" 111
    if [[ "$(cat "${ovr_tmp}/lane_slots" 2>/dev/null || printf '')" != "222 4" ]]; then
        echo "SELF-TEST FAIL [drop-lane-slot-trailing-line]: got '$(cat "${ovr_tmp}/lane_slots" 2>/dev/null || printf '')'" >&2
        return 1
    fi
    # Positive overlap handoff: CUDA build exits 0 while CPU is still live -> CPU stays in lane_slots (2), CUDA slot dropped.
    local ov2_tmp="${base_tmp}/overlap_handoff" ov2_lib="${base_tmp}/mock_ov_handoff.sh" ov2_fifo="${base_tmp}/ov2_cpu.fifo" ov2_ready="${base_tmp}/ov2_ready.fifo" ov2_rc=0 ov2_slots=""
    mkdir -p "${ov2_tmp}"
    mkfifo "${ov2_fifo}" "${ov2_ready}"
    : > "${ov2_tmp}/lane_pids"
    : > "${ov2_tmp}/lane_slots"
    printf 'src/a_test.v\n' > "${ov2_tmp}/cpu.list"
    cat > "${ov2_lib}" <<EOF
now_ms() { date +%s%3N; }
run_cuda_lib_build() {
    read -r _ < "${ov2_ready}"
    return 0
}
_fv_run_cpu_tests_fast() {
    printf 'ready\n' > "${ov2_ready}"
    read -r _ < "${ov2_fifo}"
    return 0
}
EOF
    _fv_run_cuda_build_with_cpu_overlap "${bld_dir}" "${ov2_tmp}" 4 2 6 "${script_dir}/lib/verify_cov/cpu_budget.sh" "${ov2_lib}" "${mock_fastv}/v" "${ov2_tmp}/vc" "${ov2_tmp}/cpu.list" "${ov2_tmp}/fail_fast" "${ov2_tmp}/trace" || ov2_rc=$?
    ov2_slots="$(cat "${ov2_tmp}/lane_slots" 2>/dev/null || printf '')"
    if [[ "${ov2_rc}" -ne 0 || "${_FV_OV_BUILD_RC}" -ne 0 || "${_FV_OV_CPU_DONE}" -ne 0 || -z "${_FV_OV_CPU_PID}" || "${ov2_slots}" != "${_FV_OV_CPU_PID} 2" ]]; then
        echo "SELF-TEST FAIL [overlap-handoff]: expected live CPU pid with slot 2 only (rc=${ov2_rc}, done=${_FV_OV_CPU_DONE}, pid='${_FV_OV_CPU_PID}', slots='${ov2_slots}')" >&2
        _fv_kill_lane_pids "${ov2_tmp}"
        timeout -k 1 1 sh -c 'printf "go\n" > "$1"' _ "${ov2_fifo}" 2>/dev/null || :
        [[ -n "${_FV_OV_CPU_PID}" ]] && wait "${_FV_OV_CPU_PID}" >/dev/null 2>&1 || :
        return 1
    fi
    timeout -k 1 1 sh -c 'printf "go\n" > "$1"' _ "${ov2_fifo}" 2>/dev/null || :
    wait "${_FV_OV_CPU_PID}" >/dev/null 2>&1 || :
    if [[ "$(cat "${ov2_tmp}/cpu_tests.rc" 2>/dev/null || echo missing)" != "0" ]]; then
        echo "SELF-TEST FAIL [overlap-handoff]: CPU lane did not finish cleanly with rc=0" >&2
        _fv_kill_lane_pids "${ov2_tmp}"
        return 1
    fi
    echo "SELF-TEST PASS [overlap-cuda-cpu]: split 6->(4,2), ESV_MAX_MAKE_JOBS=4 (JOBS unset), early CPU fail killed PGID+grandchild & cleared lane_slots, race kept cpu_tests.rc=0, live CPU handoff kept slot 2"
}
