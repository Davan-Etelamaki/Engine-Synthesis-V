#!/usr/bin/env bash
# Deterministic FIFO-synchronized self-tests for scripts/lib/fast_verify_overlap/fast_verify_overlap.sh.
# Sourced by scripts/lib/verify_cov/fast_verify_selftest.sh; zero shell sleep.

_fv_run_overlap_selftests() {
    local base_tmp="$1" bld_dir="$2" mock_fastv="$3" script_dir="$4"
    local ov_split="" ov_split4="" ov_split60="" ov_split61="" ov_bad_rc=0 ov_bad_heavy_rc=0 ov_empty_heavy_rc=0 ov_octal_rc=0
    ov_split="$(_fv_overlap_budget_split 6)"
    ov_split4="$(_fv_overlap_budget_split 4)"
    ov_split60="$(_fv_overlap_budget_split 6 0)"
    ov_split61="$(_fv_overlap_budget_split 6 1)"
    _fv_overlap_budget_split 1 >/dev/null 2>&1 || ov_bad_rc=$?
    _fv_overlap_budget_split 6 2 >/dev/null 2>&1 || ov_bad_heavy_rc=$?
    _fv_overlap_budget_split 6 "" >/dev/null 2>&1 || ov_empty_heavy_rc=$?
    _fv_overlap_budget_split 010 >/dev/null 2>&1 || ov_octal_rc=$?
    if [[ "${ov_split}" != "4 2" || "${ov_split4}" != "3 1" || "${ov_split60}" != "4 2" || "${ov_split61}" != "5 1" || "${ov_bad_rc}" -eq 0 || "${ov_bad_heavy_rc}" -eq 0 || "${ov_empty_heavy_rc}" -eq 0 || "${ov_octal_rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL [overlap-budget-split]: expected '4 2', '3 1', '4 2', '5 1', and rc!=0 for 1/'6 2'/'6 \"\"'/010 (got '${ov_split}', '${ov_split4}', '${ov_split60}', '${ov_split61}', bad_rc=${ov_bad_rc}, bad_heavy_rc=${ov_bad_heavy_rc}, empty_heavy_rc=${ov_empty_heavy_rc}, octal_rc=${ov_octal_rc})" >&2
        return 1
    fi
    local hh_root="${base_tmp}/heavy_cuda_root" hh_miss_rc=0 hh_old_rc=0 hh_cuh_rc=0 hh_h_rc=0 hh_hpp_rc=0 hh_unr_rc=0
    mkdir -p "${hh_root}/bin" "${hh_root}/kernels/cuda/common" "${hh_root}/kernels/include"
    _fv_cuda_header_rebuild_heavy "${hh_root}" || hh_miss_rc=$?
    touch -d '2026-01-01 00:00:00 UTC' "${hh_root}/kernels/cuda/common/a.cuh" "${hh_root}/kernels/include/b.h" "${hh_root}/kernels/include/c.hpp"
    touch -d '2026-01-02 00:00:00 UTC' "${hh_root}/bin/libes_kernels.so"
    _fv_cuda_header_rebuild_heavy "${hh_root}" || hh_old_rc=$?
    touch -d '2026-01-03 00:00:00 UTC' "${hh_root}/kernels/cuda/common/a.cuh"
    _fv_cuda_header_rebuild_heavy "${hh_root}" || hh_cuh_rc=$?
    touch -d '2026-01-01 00:00:00 UTC' "${hh_root}/kernels/cuda/common/a.cuh"
    touch -d '2026-01-03 00:00:00 UTC' "${hh_root}/kernels/include/b.h"
    _fv_cuda_header_rebuild_heavy "${hh_root}" || hh_h_rc=$?
    touch -d '2026-01-01 00:00:00 UTC' "${hh_root}/kernels/include/b.h"
    touch -d '2026-01-03 00:00:00 UTC' "${hh_root}/kernels/include/c.hpp"
    _fv_cuda_header_rebuild_heavy "${hh_root}" || hh_hpp_rc=$?
    touch -d '2026-01-01 00:00:00 UTC' "${hh_root}/kernels/include/c.hpp"
    if [[ "$(id -u)" -ne 0 ]]; then
        chmod 000 "${hh_root}/kernels/include"
        _fv_cuda_header_rebuild_heavy "${hh_root}" 2>/dev/null || hh_unr_rc=$?
        chmod 755 "${hh_root}/kernels/include"
    fi
    if [[ "${hh_miss_rc}" -ne 0 || "${hh_old_rc}" -ne 1 || "${hh_cuh_rc}" -ne 0 || "${hh_h_rc}" -ne 0 || "${hh_hpp_rc}" -ne 0 || "${hh_unr_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL [cuda-header-rebuild-heavy]: expected miss=0 old=1 cuh=0 h=0 hpp=0 unr=0 (got miss=${hh_miss_rc} old=${hh_old_rc} cuh=${hh_cuh_rc} h=${hh_h_rc} hpp=${hh_hpp_rc} unr=${hh_unr_rc})" >&2
        return 1
    fi
    local hh_phase_body="" hh_split_wire_rc=0 hh_log_wire_rc=0
    hh_phase_body="$(sed -n '/^_fv_run_deferred_cuda_build_phase()/,/^}/p' "${script_dir}/lib/fast_verify_overlap/fast_verify_overlap.sh")"
    printf '%s\n' "${hh_phase_body}" | grep -Eq '^[[:space:]]*[^#]*_fv_overlap_budget_split[[:space:]]+"\$\{max_total_jobs\}"[[:space:]]+"\$\{heavy_cuda\}"' || hh_split_wire_rc=$?
    printf '%s\n' "${hh_phase_body}" | grep -Eq '^[[:space:]]*echo[[:space:]]+"\[build\] Overlapping CUDA \.so build .*heavy_cuda=\$\{heavy_cuda\}' || hh_log_wire_rc=$?
    if [[ "${hh_split_wire_rc}" -ne 0 || "${hh_log_wire_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL [cuda-header-rebuild-heavy-wiring]: split_rc=${hh_split_wire_rc} log_rc=${hh_log_wire_rc}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [cuda-header-rebuild-heavy]: split 6/0='4 2', 6/1='5 1', 6/2+'6 \"\"'+010 rc!=0, missing=.so/newer .cuh/.h/.hpp/unreadable=0, older=1, deferred phase wiring ok"
    local wcj_trim="" wcj_nobld="" wcj_nopre="" wcj_done="" wcj_big="" wcj_floor="" wcj_part="" wcj_one=""
    wcj_trim="$(_fv_overlap_wave_comp_jobs 6 1 2 1 1 0 2 1)"
    wcj_nobld="$(_fv_overlap_wave_comp_jobs 6 0 2 1 1 0 2 1)"
    wcj_nopre="$(_fv_overlap_wave_comp_jobs 6 1 2 1 0 0 2 1)"
    wcj_done="$(_fv_overlap_wave_comp_jobs 6 1 2 1 1 1 2 1)"
    wcj_big="$(_fv_overlap_wave_comp_jobs 7 1 2 1 1 0 2 1)"
    wcj_floor="$(_fv_overlap_wave_comp_jobs 6 1 2 1 1 0 3 1)"
    wcj_part="$(_fv_overlap_wave_comp_jobs 7 1 3 1 1 0 2 1)"
    wcj_one="$(_fv_overlap_wave_comp_jobs 6 1 1 1 1 0 2 1)"
    if [[ "${wcj_trim}" != "1" || "${wcj_nobld}" != "2" || "${wcj_nopre}" != "2" || "${wcj_done}" != "2" || "${wcj_big}" != "2" || "${wcj_floor}" != "1" || "${wcj_part}" != "2" || "${wcj_one}" != "1" ]]; then
        echo "SELF-TEST FAIL [overlap-wave-comp-jobs]: got trim=${wcj_trim} nobld=${wcj_nobld} nopre=${wcj_nopre} done=${wcj_done} big=${wcj_big} floor=${wcj_floor} part=${wcj_part} one=${wcj_one}" >&2
        return 1
    fi
    local wcj_re='^[[:space:]]*[^#]*_fv_overlap_wave_comp_jobs[[:space:]]' wcj_rc=0
    grep -Eq "${wcj_re}" "${script_dir}/fast_verify.sh" || wcj_rc=$?
    if [[ "${wcj_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL [overlap-wave-comp-jobs-wiring]: fast_verify.sh missing non-comment _fv_overlap_wave_comp_jobs call (rc=${wcj_rc})" >&2
        return 1
    fi
    local wcj_sab="${base_tmp}/fast_verify_no_wcj.sh" wcj_inline="${base_tmp}/fast_verify_inline_wcj.sh"
    grep -v '_fv_overlap_wave_comp_jobs' "${script_dir}/fast_verify.sh" > "${wcj_sab}"
    wcj_rc=0
    grep -Eq "${wcj_re}" "${wcj_sab}" || wcj_rc=$?
    if [[ "${wcj_rc}" -ne 1 ]]; then
        echo "SELF-TEST FAIL [overlap-wave-comp-jobs-sabotage]: stripped fixture expected rc=1 (got rc=${wcj_rc})" >&2
        return 1
    fi
    printf 'comp_jobs=2 # _fv_overlap_wave_comp_jobs 6 1 2 1 1 0 2 1\n' > "${wcj_inline}"
    wcj_rc=0
    grep -Eq "${wcj_re}" "${wcj_inline}" || wcj_rc=$?
    if [[ "${wcj_rc}" -ne 1 ]]; then
        echo "SELF-TEST FAIL [overlap-wave-comp-jobs-inline-sabotage]: inline comment fixture expected rc=1 (got rc=${wcj_rc})" >&2
        return 1
    fi
    echo "SELF-TEST PASS [overlap-wave-comp-jobs]: trim/floor/one=1, nobld/nopre/done/big/part=2, wiring+strip+inline sabotage ok"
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

    # Verify _fv_run_gpu_chain_lane captures lane PID before $(...) (single lane_slots row,
    # fair_cap==max_tot when solo), passes base --jobs to runner, and wraps runner via esv_run_lowprio.
    local gc_tmp="${base_tmp}/gpu_chain_pid_test" gc_repo="${base_tmp}/gpu_chain_repo" gc_pid="" gc_rows=0 gc_got="" gc_lp="" gc_rlog="" gc_go=""
    mkdir -p "${gc_tmp}" "${gc_repo}/scripts" "${gc_repo}/tests/cuda" "${gc_repo}/build/lib/sm_120"
    gc_go="${gc_tmp}/go.fifo"
    mkfifo "${gc_go}"
    printf 'all: tests/cuda/test_a.cu\n' > "${gc_repo}/Makefile"
    printf 'tests/cuda/test_a.cu\n' > "${gc_repo}/scripts/cuda_proof_manifest.txt"
    printf 'int main(void){return 0;}\n' > "${gc_repo}/tests/cuda/test_a.cu"
    printf 'so\n' > "${gc_repo}/build/lib/sm_120/libes_kernels.so"
    cat > "${gc_tmp}/mock_runner" <<'EOF'
#!/usr/bin/env bash
printf 'ENV:%s|%s|%s|ARGS:%s\n' "${ESV_FV_WORK_TMP:-}" "${ESV_FV_LANE_PID:-}" "${ESV_FV_MAX_TOTAL:-}" "$*" > "${GC_RUNNER_LOG}"
printf '[test_runner] mode=cuda_proofs total=1 pass_cache_hits=0\n'
EOF
    chmod +x "${gc_tmp}/mock_runner"
    : > "${gc_tmp}/lane_pids"
    : > "${gc_tmp}/lane_slots"
    _fv_setsid_cmd bash -euo pipefail -c '
        source "$1"
        source "$2"
        wt="$3"; repo="$4"; mock_r="$5"; go_f="$6"
        read -r _ < "${go_f}"
        export GC_RUNNER_LOG="${wt}/runner.log"
        resolve_local_cuda_arch() { printf "sm_120\n"; }
        _fv_ensure_test_runner() { printf "%s\n" "${mock_r}"; }
        esv_run_lowprio() { printf "LOWPRIO:%s\n" "$*" > "${wt}/lowprio.log"; "$@"; }
        _fv_run_gpu_chain_lane "${repo}" "v" "${wt}" "${wt}" 2 "${repo}/build/lib/sm_120" "${wt}/empty" 0 1 "required" 0 "0000000000000000000000000000000000000000000000000000000000000000" 6
    ' _ "${script_dir}/lib/verify_cov/cpu_budget.sh" "${script_dir}/lib/verify_cov/fast_verify_helpers.sh" "${gc_tmp}" "${gc_repo}" "${gc_tmp}/mock_runner" "${gc_go}" </dev/null &
    gc_pid=$!
    _fv_record_lane "${gc_tmp}" "${gc_pid}" 2
    : > "${gc_tmp}/lanes_recorded"
    if ! timeout -k 1 2 sh -c 'printf "go\n" > "$1"' _ "${gc_go}" 2>/dev/null; then
        echo "SELF-TEST FAIL [gpu-chain-slot-reclaim]: timed out writing go.fifo" >&2
        kill -TERM "${gc_pid}" 2>/dev/null || :
        wait "${gc_pid}" >/dev/null 2>&1 || :
        return 1
    fi
    wait "${gc_pid}" || { echo "SELF-TEST FAIL [gpu-chain-slot-reclaim]: lane exited non-zero" >&2; return 1; }
    gc_rows="$(wc -l < "${gc_tmp}/lane_slots" 2>/dev/null || printf '0')"
    gc_got="$(cat "${gc_tmp}/lane_slots" 2>/dev/null || printf '')"
    gc_lp="$(cat "${gc_tmp}/lowprio.log" 2>/dev/null || printf '')"
    gc_rlog="$(cat "${gc_tmp}/runner.log" 2>/dev/null || printf '')"
    if [[ "${gc_rows}" -ne 1 || "${gc_got}" != "${gc_pid} 6" ]]; then
        echo "SELF-TEST FAIL [gpu-chain-slot-reclaim]: expected single row '${gc_pid} 6', got rows=${gc_rows} '${gc_got}'" >&2
        return 1
    fi
    if [[ "${gc_rlog}" != "ENV:${gc_tmp}|${gc_pid}|6|ARGS:"*"--jobs 2 "* ]] || [[ "${gc_lp}" != "LOWPRIO:${gc_tmp}/mock_runner "* ]]; then
        echo "SELF-TEST FAIL [gpu-chain-slot-reclaim]: bad runner invocation (rlog='${gc_rlog}', lp='${gc_lp}')" >&2
        return 1
    fi
    echo "SELF-TEST PASS [gpu-chain-slot-reclaim]: single row '${gc_got}', base --jobs 2, wrapped in esv_run_lowprio"
}
