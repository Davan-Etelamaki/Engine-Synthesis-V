#!/usr/bin/env bash
# Sourced helper library for fast_verify.sh (process cleanup, test runner, and parallel lane execution).
# Sourced from scripts/lib/fast_verify_helpers.sh; no top-level side effects.

set -o pipefail
_fv_read_pgid() {
    local target_pid="$1" stat_line="" rest=""
    [[ -r "/proc/${target_pid}/stat" ]] || return 1
    IFS= read -r stat_line < "/proc/${target_pid}/stat" || return 1
    rest="${stat_line##*) }"
    local -a fields=()
    read -r -a fields <<< "${rest}"
    if (( ${#fields[@]} >= 3 )) && [[ "${fields[2]}" =~ ^[0-9]+$ ]]; then
        printf '%s\n' "${fields[2]}"
        return 0
    fi
    return 1
}

_fv_list_children() {
    local target_pid="$1" c="" cfile=""
    if command -v pgrep >/dev/null 2>&1; then
        pgrep -P "${target_pid}" 2>/dev/null || return 0
        return 0
    fi
    local -a task_children=()
    shopt -s nullglob
    task_children=(/proc/"${target_pid}"/task/*/children)
    shopt -u nullglob
    for cfile in "${task_children[@]}"; do
        [[ -r "${cfile}" ]] || continue
        for c in $(<"${cfile}"); do
            [[ "${c}" =~ ^[0-9]+$ ]] && printf '%s\n' "${c}"
        done
    done
    return 0
}

_fv_kill_tree_sig() {
    local target_pid="$1" sig="$2"
    [[ -n "${target_pid}" && "${target_pid}" =~ ^[0-9]+$ ]] || return 0
    local my_pgid="" t_pgid="" child="" children=""
    set +e
    my_pgid="$(_fv_read_pgid "$$")"
    t_pgid="$(_fv_read_pgid "${target_pid}")"
    children="$(_fv_list_children "${target_pid}")"
    set -e
    for child in ${children}; do
        _fv_kill_tree_sig "${child}" "${sig}"
    done
    set +e
    if [[ -n "${t_pgid}" && "${t_pgid}" == "${target_pid}" && "${t_pgid}" != "${my_pgid}" && "${target_pid}" != "$$" ]]; then
        kill -"${sig}" -- "-${t_pgid}" >/dev/null 2>&1
    fi
    kill -"${sig}" "${target_pid}" >/dev/null 2>&1
    set -e
    return 0
}

_fv_kill_tree() {
    local target_pid="$1"
    [[ -n "${target_pid}" && "${target_pid}" =~ ^[0-9]+$ ]] || return 0
    _fv_kill_tree_sig "${target_pid}" TERM
    _fv_kill_tree_sig "${target_pid}" KILL
    return 0
}

_fv_kill_lane_pids() {
    local work_tmp="$1"
    local pid_file="${work_tmp}/lane_pids"
    [[ -f "${pid_file}" ]] || return 0
    local -a lpids=()
    local lpid=""
    while IFS= read -r lpid; do
        if [[ -n "${lpid}" && "${lpid}" =~ ^[0-9]+$ ]]; then
            lpids+=("${lpid}")
        fi
    done < "${pid_file}"
    for lpid in "${lpids[@]}"; do
        _fv_kill_tree_sig "${lpid}" TERM
    done
    for lpid in "${lpids[@]}"; do
        _fv_kill_tree_sig "${lpid}" KILL
    done
    return 0
}

_fv_dynamic_spills_jobs() {
    local work_tmp="$1" my_pid="$2" base_jobs="$3" max_total="$4" max_spills="${5:-4}"
    local slots_file="${work_tmp}/lane_slots"
    if [[ ! -f "${work_tmp}/lanes_recorded" ]]; then
        printf '%s\n' "${base_jobs}"
        return 0
    fi
    local active_other=0 lpid="" lslots=""
    if [[ -f "${slots_file}" ]]; then
        while read -r lpid lslots; do
            [[ -n "${lpid}" && "${lpid}" =~ ^[0-9]+$ && "${lslots}" =~ ^[0-9]+$ ]] || continue
            if [[ "${lpid}" == "${my_pid}" ]]; then
                continue
            fi
            if kill -0 "${lpid}" >/dev/null 2>&1; then
                active_other=$((active_other + lslots))
            fi
        done < "${slots_file}"
    fi
    local avail=$((max_total - active_other))
    if (( avail < base_jobs )); then avail="${base_jobs}"; fi
    if (( avail > max_spills )); then avail="${max_spills}"; fi
    if (( avail < 1 )); then avail=1; fi
    printf '%s\n' "${avail}"
}

_fv_record_lane() {
    local work_tmp="$1" pid="$2" slots="$3"
    printf '%s\n' "${pid}" >> "${work_tmp}/lane_pids"
    printf '%s %s\n' "${pid}" "${slots}" >> "${work_tmp}/lane_slots"
}

# MUST only be invoked inside a background (&) subshell: exec replaces the
# forked bash subshell so the recorded $! PID equals the setsid PGID/SID.
_fv_setsid_cmd() {
    if command -v setsid >/dev/null 2>&1; then
        exec setsid "$@"
    else
        exec "$@"
    fi
}

_fv_start_watchdog() {
    local parent_pid="$1" max_sec="$2" work_tmp="$3"
    local wd_fifo="${work_tmp}/watchdog.fifo"
    mkfifo "${wd_fifo}"
    (
        set +e
        local wd_line=""
        IFS= read -t "${max_sec}" -r wd_line <> "${wd_fifo}"
        local rd_rc=$?
        if [[ "${rd_rc}" -gt 128 && ! -f "${work_tmp}/watchdog_disarmed" ]]; then
            printf '1\n' > "${work_tmp}/watchdog_timed_out"
            printf 'watchdog:%ss\n' "${max_sec}" > "${work_tmp}/fail_fast"
            echo "FAIL [watchdog] hard wall-clock budget exceeded (${max_sec}s); aborting remaining stages (budget_exceeded)" >&2
            _fv_kill_lane_pids "${work_tmp}"
            kill -TERM "${parent_pid}" >/dev/null 2>&1
        fi
        exit 0
    ) </dev/null >/dev/null &
    printf '%s\n' "$!"
}

_fv_stop_watchdog() {
    local wd_pid="${1:-}" work_tmp="${2:-}"
    if [[ -n "${work_tmp}" && -d "${work_tmp}" ]]; then
        printf '1\n' > "${work_tmp}/watchdog_disarmed"
        if [[ -p "${work_tmp}/watchdog.fifo" ]]; then
            set +e
            printf 'done\n' > "${work_tmp}/watchdog.fifo" &
            local w_pid=$!
            kill -TERM "${wd_pid}" >/dev/null 2>&1
            wait "${wd_pid}" >/dev/null 2>&1
            kill -KILL "${w_pid}" >/dev/null 2>&1
            wait "${w_pid}" >/dev/null 2>&1
            set -e
            return 0
        fi
    fi
    if [[ -n "${wd_pid}" && "${wd_pid}" =~ ^[0-9]+$ ]]; then
        set +e
        kill -TERM "${wd_pid}" >/dev/null 2>&1
        wait "${wd_pid}" >/dev/null 2>&1
        set -e
    fi
    return 0
}

_fv_resolve_gpu_cc_mode() {
    local v_bin="$1" v_real="" v_dir=""
    if command -v tcc >/dev/null 2>&1; then
        echo "tcc"
        return 0
    fi
    set +e
    v_real="$(readlink -f "${v_bin}" 2>/dev/null)"
    set -e
    if [[ -n "${v_real}" ]]; then
        v_dir="$(dirname "${v_real}")"
        if [[ -x "${v_dir}/thirdparty/tcc/tcc.exe" ]]; then
            echo "tcc"
            return 0
        fi
    fi
    echo "gcc_o0"
    return 0
}

_fv_order_lpt_list() {
    local in_file="$1" out_file="$2"
    local -a heavy=() med=() rest=()
    local f=""
    while IFS= read -r f; do
        [[ -n "${f}" ]] || continue
        case "${f}" in
            src/server/*|src/server_*) heavy+=("${f}") ;;
            src/diffusion/*|src/model/*|src/scheduler/*) med+=("${f}") ;;
            *) rest+=("${f}") ;;
        esac
    done < "${in_file}"
    : > "${out_file}"
    for f in "${heavy[@]}" "${med[@]}" "${rest[@]}"; do
        printf '%s\n' "${f}" >> "${out_file}"
    done
}

_fv_ensure_test_runner() {
    if [[ -n "${FAST_VERIFY_SELFTEST_CONTEXT:-}" ]]; then
        return 1
    fi
    local repo_root="${DEFAULT_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
    local src_dir="${repo_root}/tools/test_runner"
    local bin_dir="${repo_root}/build/bin"
    local bin_path="${bin_dir}/es_test_runner"
    local lock_file="${repo_root}/build/.es_test_runner.lock"
    [[ -d "${src_dir}" ]] || return 1
    local need=0 vf="" runner_stamp="${bin_dir}/.es_test_runner.stamp" runner_sig="" v_build_bin="" v_ver=""
    if declare -F resolve_v_bin >/dev/null 2>&1; then
        v_build_bin="$(resolve_v_bin 2>/dev/null || true)"
    elif [[ -n "${ESV_V_BIN:-}" && -x "${ESV_V_BIN}" ]]; then
        v_build_bin="${ESV_V_BIN}"
    else
        v_build_bin="$(command -v v 2>/dev/null || true)"
    fi
    local v_build_real="" v_build_sha="ABSENT" runner_cc="" runner_cc_real="" runner_cc_sha="ABSENT"
    if [[ -n "${v_build_bin}" ]]; then
        v_ver="$("${v_build_bin}" version 2>/dev/null | head -n 1 || printf 'unknown')"
        v_build_real="$(readlink -f "${v_build_bin}" 2>/dev/null || printf '%s' "${v_build_bin}")"
        [[ -f "${v_build_real}" ]] && v_build_sha="$(sha256sum "${v_build_real}" 2>/dev/null | awk '{print $1}')"
    else
        v_ver="unknown"
    fi
    if command -v clang-23 >/dev/null 2>&1; then
        runner_cc="clang-23"
    elif command -v clang >/dev/null 2>&1; then
        runner_cc="clang"
    elif command -v gcc >/dev/null 2>&1; then
        runner_cc="gcc"
    fi
    if [[ -n "${runner_cc}" ]]; then
        runner_cc_real="$(readlink -f "$(command -v "${runner_cc}")" 2>/dev/null || command -v "${runner_cc}")"
        [[ -f "${runner_cc_real}" ]] && runner_cc_sha="$(sha256sum "${runner_cc_real}" 2>/dev/null | awk '{print $1}')"
    fi
    local -a runner_srcs=()
    for vf in "${src_dir}"/*.v; do
        [[ -f "${vf}" ]] || continue
        runner_srcs+=("${vf}")
    done
    (( ${#runner_srcs[@]} > 0 )) || return 1
    runner_sig="$(
        {
            printf 'v=%s|v_sha=%s|cc=%s|cc_sha=%s\n' "${v_ver}" "${v_build_sha:-ABSENT}" "${runner_cc}" "${runner_cc_sha:-ABSENT}"
            printf '%s\n' "${runner_srcs[@]}" | LC_ALL=C sort | while IFS= read -r vf; do
                sha256sum "${vf}"
            done
        } | sha256sum | awk '{print $1}'
    )"
    if [[ ! -x "${bin_path}" || ! -f "${runner_stamp}" ]]; then
        need=1
    elif [[ "$(<"${runner_stamp}")" != "${runner_sig}" ]]; then
        need=1
    fi
    if [[ "${need}" -eq 1 ]]; then
        mkdir -p "${bin_dir}"
        [[ -n "${v_build_bin}" ]] || return 1
        (
            flock -x 9
            local recheck=0
            if [[ ! -x "${bin_path}" || ! -f "${runner_stamp}" ]]; then
                recheck=1
            elif [[ "$(<"${runner_stamp}")" != "${runner_sig}" ]]; then
                recheck=1
            fi
            if [[ "${recheck}" -eq 1 ]]; then
                local tmp_bin="${bin_path}.tmp.$$"
                local -a v_flags=()
                if [[ -n "${runner_cc}" ]]; then
                    v_flags=(-cc "${runner_cc}" -cflags -O2)
                fi
                if ! "${v_build_bin}" "${v_flags[@]}" -o "${tmp_bin}" "${src_dir}" >/dev/null 2>&1; then
                    rm -f "${tmp_bin}"
                    "${v_build_bin}" "${v_flags[@]}" -o "${tmp_bin}" "${src_dir}" >&2
                    rm -f "${tmp_bin}"
                    exit 1
                fi
                chmod +x "${tmp_bin}"
                sync "${tmp_bin}" 2>/dev/null || :
                mv -Tf "${tmp_bin}" "${bin_path}"
                printf '%s\n' "${runner_sig}" > "${runner_stamp}.tmp.$$"
                mv -Tf "${runner_stamp}.tmp.$$" "${runner_stamp}"
            fi
        ) 9>"${lock_file}" || return 1
    fi
    printf '%s\n' "${bin_path}"
    return 0
}

_fv_extract_compliance_v_cov_pct() {
    local comp_out="$1" line=""
    local re='v_line=measured\(scope=derived-from-cpu-c-symbols,pct=([0-9]+(\.[0-9]+)?)%,threshold=1\.0%\)'
    [[ -r "${comp_out}" ]] || return 0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == "coverage_scope:"* && "${line}" =~ ${re} ]]; then
            printf '%s' "${BASH_REMATCH[1]}"
            return 0
        fi
    done < "${comp_out}"
    return 0
}

_fv_publish_behavioral_receipts() {
    local root="$1" v_bin="$2" runner_bin="$3" cc_mode="$4" cpu_list_file="$5" beh_dir="$6"
    [[ -d "${beh_dir}" && -f "${cpu_list_file}" ]] || return 0
    if [[ ! -f "${root}/scripts/lib/gate_cache.sh" ]]; then
        return 0
    fi
    if ! declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        # shellcheck source=gate_cache.sh
        source "${root}/scripts/lib/gate_cache.sh"
    fi
    if ! declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        return 0
    fi
    local suite_cache_root="${root}/.v3cache/gate_receipts"
    local v_real="" v_dig="ABSENT" r_dig="ABSENT" _d=""
    v_real="$(readlink -f "${v_bin}" 2>/dev/null || printf '%s' "${v_bin}")"
    if [[ -f "${v_real}" ]]; then
        _d="$(sha256sum "${v_real}" 2>/dev/null)" || _d=""
        [[ -n "${_d}" ]] && v_dig="${_d%% *}"
    fi
    if [[ -n "${runner_bin}" && -f "${runner_bin}" ]]; then
        _d="$(sha256sum "${runner_bin}" 2>/dev/null)" || _d=""
        [[ -n "${_d}" ]] && r_dig="${_d%% *}"
    fi

    local -A have_suite=()
    local line=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ -n "${line}" ]] && have_suite["${line}"]=1
    done < "${cpu_list_file}"

    local gate_base="" gate_meta="" knob_base="" knob_meta=""
    gate_base="$(gate_cache_hash_files "${root}" \
        "scripts/gates/runtime_behavioral_gate.sh" \
        "scripts/lib/gate_cache.sh" \
        "scripts/lib/cpu_budget.sh" \
        "scripts/gates/param_propagation_manifest.txt" \
        "scripts/gates/knob_runtime_manifest.txt")" || return 0
    _d="$(printf '%s:v=%s:runner=%s\n' "${gate_base}" "${v_dig}" "${r_dig}" | sha256sum)" || return 0
    gate_meta="${_d%% *}"

    local -a srv_suites=(
        "src/server/image_agent_all_tools_behavioral_test.v"
        "src/server/llm_param_wiring_test.v"
        "src/server/runtime_knob_wiring_test.v"
    )
    local -a srv_rcpts=(
        "image_agent_tools.receipt"
        "llm_param_wiring.receipt"
        "runtime_knob_wiring.receipt"
    )
    local -a diff_suites=(
        "src/diffusion/image_ops_tone_comp_oracle_test.v"
        "src/diffusion/image_ops_comp_oracle_test.v"
        "src/diffusion/image_ops_sel_xform_draw_oracle_test.v"
        "src/diffusion/image_ops_exec_test.v"
        "src/diffusion/diffusion_param_wiring_test.v"
        "src/diffusion/gpu_pipeline_param_wiring_test.v"
    )
    # 5 of the 6 diffusion suites emit .receipt files (image_ops_exec_test.v emits none).
    local -a diff_rcpts=(
        "image_ops_tone_comp.receipt"
        "image_ops_comp.receipt"
        "image_ops_sel_xform_draw.receipt"
        "diffusion_param_wiring.receipt"
        "gpu_pipeline_param_wiring.receipt"
    )
    # src/cognition/gbnf_regex_test.v emits no .receipt file; verified strictly by exit code.
    local -a cog_suites=("src/cognition/gbnf_regex_test.v")
    local -a cog_rcpts=()

    local have_knob=0
    [[ -n "${have_suite[src/server/runtime_knob_wiring_test.v]+x}" && -s "${beh_dir}/runtime_knob_wiring.receipt" ]] && have_knob=1

    local knob_shared_h="" knob_shared_dir=""
    if [[ "${have_knob}" -eq 1 && -f "${root}/src/server/runtime_knob_wiring_test.v" ]]; then
        knob_base="$(gate_cache_hash_files "${root}" "scripts/gates/knob_runtime_manifest.txt")" || knob_base=""
        if [[ -n "${knob_base}" ]]; then
            _d="$(printf '%s:v=%s:runner=%s\n' "${knob_base}" "${v_dig}" "${r_dig}" | sha256sum)" || _d=""
            knob_meta="${_d%% *}"
            if [[ -n "${knob_meta}" ]]; then
                knob_shared_h="$(gate_cache_emit_v_pkg_closure_nul "${root}" "src/server/runtime_knob_wiring_test.v" \
                    | gate_cache_hash_nul_stdin "${root}" "rbg_knob_shared_v1:${knob_meta}:${cc_mode}" 2>/dev/null || printf '')"
                [[ -n "${knob_shared_h}" ]] && knob_shared_dir="${suite_cache_root}/rbg_knob_shared_${knob_shared_h}"
            fi
        fi
    fi

    _fv_pub_one_pkg() {
        local pkg_dir="$1" p_slug="${1//\//_}"
        shift
        local -n _ps="$1" _pr="$2"
        local sf="" rf=""
        for sf in "${_ps[@]}"; do
            [[ -n "${have_suite[${sf}]+x}" ]] || return 0
        done
        for rf in "${_pr[@]}"; do
            [[ -s "${beh_dir}/${rf}" ]] || return 0
        done
        local p_hash="" p_cdir="" st_dir="" old_dir=""
        p_hash="$(gate_cache_emit_v_pkg_closure_nul "${root}" "${_ps[@]}" \
            | gate_cache_hash_nul_stdin "${root}" "rbg_pkg_v1:${gate_meta}:${cc_mode}:${pkg_dir}:${_ps[*]}" 2>/dev/null || printf '')"
        [[ -n "${p_hash}" ]] || return 0
        p_cdir="${suite_cache_root}/rbg_pkg_${p_slug}_${p_hash}"
        if [[ ! -f "${p_cdir}/.verified" ]]; then
            mkdir -p "${suite_cache_root}"
            st_dir="$(mktemp -d "${p_cdir}.tmp.XXXXXX")" || return 0
            for rf in "${_pr[@]}"; do
                cp -f "${beh_dir}/${rf}" "${st_dir}/${rf}" || { rm -rf "${st_dir}"; return 0; }
            done
            printf 'ok\n' > "${st_dir}/.verified" || { rm -rf "${st_dir}"; return 0; }
            for rf in "${_pr[@]}"; do
                sync "${st_dir}/${rf}" 2>/dev/null || :
            done
            sync "${st_dir}/.verified" "${st_dir}" 2>/dev/null || :
            rm -rf "${p_cdir}"
            mv -Tf "${st_dir}" "${p_cdir}" || { rm -rf "${st_dir}"; return 0; }
            for old_dir in "${suite_cache_root}/rbg_pkg_${p_slug}_"*; do
                [[ -d "${old_dir}" ]] || continue
                if [[ "${old_dir}" != "${p_cdir}" && "${old_dir}" != *.tmp.* ]]; then
                    rm -rf "${old_dir}"
                fi
            done
        fi
    }

    local lock_held=0
    if command -v flock >/dev/null 2>&1; then
        mkdir -p "${root}/.v3cache"
        exec 8>"${root}/.v3cache/.rbg_knob_exec.lock"
        if flock -w 30 8; then
            lock_held=1
        else
            exec 8>&- 2>/dev/null || :
            echo "WARN [cpu_tests] timed out waiting 30s for .rbg_knob_exec.lock; skipping behavioral receipt publish" >&2
            return 0
        fi
    fi
    _fv_pub_one_pkg "src/server" srv_suites srv_rcpts
    _fv_pub_one_pkg "src/diffusion" diff_suites diff_rcpts
    _fv_pub_one_pkg "src/cognition" cog_suites cog_rcpts
    if [[ -n "${knob_shared_dir}" && ! -f "${knob_shared_dir}/.verified" ]]; then
        mkdir -p "${suite_cache_root}"
        local ks_tmp="" old_ks=""
        ks_tmp="$(mktemp -d "${knob_shared_dir}.tmp.XXXXXX")" || ks_tmp=""
        if [[ -n "${ks_tmp}" ]]; then
            local krf=""
            for krf in "${srv_rcpts[@]}"; do
                [[ -s "${beh_dir}/${krf}" ]] && cp -f "${beh_dir}/${krf}" "${ks_tmp}/${krf}"
            done
            if [[ -s "${ks_tmp}/runtime_knob_wiring.receipt" ]]; then
                printf 'ok\n' > "${ks_tmp}/.verified"
                for krf in "${srv_rcpts[@]}"; do
                    [[ -s "${ks_tmp}/${krf}" ]] && sync "${ks_tmp}/${krf}" 2>/dev/null || :
                done
                sync "${ks_tmp}/.verified" "${ks_tmp}" 2>/dev/null || :
                rm -rf "${knob_shared_dir}"
                mv -Tf "${ks_tmp}" "${knob_shared_dir}"
                for old_ks in "${suite_cache_root}/rbg_knob_shared_"*; do
                    [[ -d "${old_ks}" ]] || continue
                    if [[ "${old_ks}" != "${knob_shared_dir}" && "${old_ks}" != *.tmp.* ]]; then
                        rm -rf "${old_ks}"
                    fi
                done
            else
                rm -rf "${ks_tmp}"
            fi
        fi
    fi
    if [[ "${lock_held}" -eq 1 ]]; then
        flock -u 8 2>/dev/null || :
        exec 8>&- 2>/dev/null || :
    fi
    return 0
}

_fv_run_cpu_tests_fast() {
    local root="$1" v_bin="$2" vcache="$3" work_tmp="$4" jobs="$5" cpu_list_file="$6" cov_trace_file="${7:-}"
    local log_dir="${work_tmp}/test_logs"
    local fail_fast="${work_tmp}/fail_fast"
    local beh_dir="${work_tmp}/cpu_beh_receipts"
    local use_beh_dir=""
    if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 || ! -d "${root}/.v3cache/behavioral_receipts" ]]; then
        use_beh_dir="${beh_dir}"
        mkdir -p "${use_beh_dir}"
    fi
    local runner_bin="" runner_rc=0
    if runner_bin="$(_fv_ensure_test_runner)"; then
        runner_rc=0
    else
        runner_rc=$?
    fi
    if [[ "${runner_rc}" -eq 0 && -x "${runner_bin}" ]]; then
        local cc_mode="" expected_cnt=0 runner_out="${work_tmp}/cpu_runner.out" rrc=0 summary_line="" got_total="" got_pass_hits=""
        local -a extra_flags=()
        cc_mode="$(_fv_resolve_gpu_cc_mode "${v_bin}")"
        expected_cnt="$(_fv_count_lines_file "${cpu_list_file}")"
        if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 ]]; then
            extra_flags+=(--no-pass-cache)
        fi
        if [[ -n "${cov_trace_file}" ]]; then
            : > "${cov_trace_file}"
        fi
        set +e
        ES_COV_TRACE_FILE="${cov_trace_file}" ESV_BEHAVIORAL_RECEIPT_DIR="${use_beh_dir}" esv_run_lowprio "${runner_bin}" \
            --repo "${root}" \
            --mode cpu \
            --list "${cpu_list_file}" \
            --v-bin "${v_bin}" \
            --vcache "${vcache}" \
            --cache-dir "${root}/.v3cache/test_bins" \
            --work-tmp "${log_dir}" \
            --fail-fast "${fail_fast}" \
            --jobs "${jobs}" \
            --run-jobs "${jobs}" \
            --cc-mode "${cc_mode}" \
            --timeout 30 \
            --slow-ms 500 \
            "${extra_flags[@]}" | tee "${runner_out}"
        rrc="${PIPESTATUS[0]}"
        set -e
        if [[ "${rrc}" -ne 0 ]]; then
            return "${rrc}"
        fi
        summary_line="$(grep -E '^\[test_runner\] mode=' "${runner_out}" | tail -n 1 || printf '')"
        if [[ -z "${summary_line}" ]]; then
            echo "FAIL [pass_cache] missing [test_runner] summary line on CPU run" >&2
            return 1
        fi
        [[ "${summary_line}" =~ total=([0-9]+) ]] && got_total="${BASH_REMATCH[1]}"
        [[ "${summary_line}" =~ pass_cache_hits=([0-9]+) ]] && got_pass_hits="${BASH_REMATCH[1]}"
        if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 ]]; then
            if [[ -z "${got_pass_hits}" || "${got_pass_hits}" -ne 0 ]]; then
                echo "FAIL [pass_cache] CPU run with ESV_NO_PASS_CACHE=1 reported pass_cache_hits=${got_pass_hits:-missing} (expected 0)" >&2
                return 1
            fi
        fi
        if [[ -z "${got_total}" || "${got_total}" -ne "${expected_cnt}" ]]; then
            echo "FAIL [pass_cache] CPU run executed total=${got_total:-missing} != discovered=${expected_cnt}" >&2
            return 1
        fi
        if [[ -n "${use_beh_dir}" ]]; then
            _fv_publish_behavioral_receipts "${root}" "${v_bin}" "${runner_bin}" "${cc_mode}" "${cpu_list_file}" "${use_beh_dir}"
        fi
        return 0
    fi
    if [[ -z "${FAST_VERIFY_SELFTEST_CONTEXT:-}" ]]; then
        echo "WARN [cpu_tests] _fv_ensure_test_runner unavailable (rc=${runner_rc}, bin='${runner_bin}'); falling back to unbundled v test" >&2
    fi
    local ordered_file="${work_tmp}/cpu_tests_lpt.list"
    _fv_order_lpt_list "${cpu_list_file}" "${ordered_file}"
    local cpu_count=0
    cpu_count="$(_fv_count_lines_file "${ordered_file}")"
    if [[ "${cpu_count}" -le 0 ]]; then
        return 0
    fi
    if [[ "${cpu_count}" -le "${jobs}" ]]; then
        if [[ -f "${fail_fast}" ]]; then
            return 1
        fi
        local -a files=()
        mapfile -t files < "${ordered_file}"
        local vtmp="" out="${log_dir}/cpu_batch_all.out" rc=0 f=""
        vtmp="$(mktemp -d "${log_dir}/vt_cpu.XXXXXX")"
        set +e
        (cd "${root}" && ESV_BEHAVIORAL_RECEIPT_DIR="${use_beh_dir}" VTMP="${vtmp}" V3CACHE="${vcache}" VJOBS="${jobs}" VTEST_BATCH_SIZE=4 VTEST_MODULE_BATCH_SIZE=4 \
            "${v_bin}" -enable-globals -path "src:@vlib:@vmodules" test -timeout 30 "${files[@]}") >"${out}" 2>&1
        rc=$?
        set -e
        rm -rf "${vtmp}"
        if [[ "${rc}" -ne 0 ]]; then
            printf 'cpu_tests\n' > "${fail_fast}"
            echo "FAIL [test] cpu batch failed (rc=${rc})" >&2
            tail -n 40 "${out}" >&2
            return 1
        fi
        for f in "${files[@]}"; do
            echo "PASS [test] ${f}"
        done
        if [[ -n "${use_beh_dir}" ]]; then
            local fb_cc=""
            fb_cc="$(_fv_resolve_gpu_cc_mode "${v_bin}")"
            _fv_publish_behavioral_receipts "${root}" "${v_bin}" "" "${fb_cc}" "${cpu_list_file}" "${use_beh_dir}"
        fi
        return 0
    fi
    local batch_size=8 vjobs_per_batch=4
    local batch_jobs=$(( (jobs + vjobs_per_batch - 1) / vjobs_per_batch ))
    if [[ "${batch_jobs}" -lt 1 ]]; then batch_jobs=1; fi
    local batch_worker='
        set +e
        root="$1"
        v_bin="$2"
        vcache="$3"
        log_dir="$4"
        fail_fast="$5"
        vjobs="$6"
        beh_dir="$7"
        shift 7
        if [[ -f "${fail_fast}" ]]; then
            exit 255
        fi
        vtmp="$(mktemp -d "${log_dir}/vt_cb.XXXXXX")"
        out="${vtmp}.out"
        (cd "${root}" && ESV_BEHAVIORAL_RECEIPT_DIR="${beh_dir}" VTMP="${vtmp}" V3CACHE="${vcache}" VJOBS="${vjobs}" VTEST_BATCH_SIZE=4 VTEST_MODULE_BATCH_SIZE=4 \
            "${v_bin}" -enable-globals -path "src:@vlib:@vmodules" test -timeout 30 "$@") >"${out}" 2>&1
        rc=$?
        rm -rf "${vtmp}"
        if [[ "${rc}" -ne 0 ]]; then
            if [[ ! -f "${fail_fast}" ]]; then
                printf "cpu_batch:%s\n" "$1" > "${fail_fast}"
                echo "FAIL [test] cpu batch failed (rc=${rc}, first=$1)" >&2
                tail -n 40 "${out}" >&2
            fi
            rm -f "${out}"
            exit 255
        fi
        rm -f "${out}"
        for tf in "$@"; do
            echo "PASS [test] ${tf}"
        done
        exit 0
    '
    local xrc=0
    set +e
    _fv_emit_nul_delimited "${ordered_file}" | xargs -0 -r -P "${batch_jobs}" -n "${batch_size}" \
        bash -c "${batch_worker}" _ "${root}" "${v_bin}" "${vcache}" "${log_dir}" "${fail_fast}" "${vjobs_per_batch}" "${use_beh_dir}"
    xrc=$?
    set -e
    if [[ "${xrc}" -ne 0 ]]; then
        return 1
    fi
    if [[ -n "${use_beh_dir}" ]]; then
        local fbb_cc=""
        fbb_cc="$(_fv_resolve_gpu_cc_mode "${v_bin}")"
        _fv_publish_behavioral_receipts "${root}" "${v_bin}" "" "${fbb_cc}" "${cpu_list_file}" "${use_beh_dir}"
    fi
    return 0
}

_fv_run_gpu_tests_fast() {
    local root="$1" v_bin="$2" vcache="$3" work_tmp="$4" jobs="$5" local_cuda_dir="$6" gpu_list_file="$7" local_cuda_sha="${8:-}"
    local log_dir="${work_tmp}/test_logs"
    local gpu_bins_dir="${work_tmp}/gpu_bins"
    local fail_fast="${work_tmp}/fail_fast"
    local gpu_lock="${work_tmp}/gpu_exec.lock"
    local cc_mode=""
    cc_mode="$(_fv_resolve_gpu_cc_mode "${v_bin}")"
    local runner_bin="" runner_rc=0
    if runner_bin="$(_fv_ensure_test_runner)"; then
        runner_rc=0
    else
        runner_rc=$?
    fi
    if [[ "${runner_rc}" -eq 0 && -x "${runner_bin}" ]]; then
        local gpu_run_jobs="${ESV_MAX_GPU_RUN_JOBS:-2}" expected_cnt=0 runner_out="${work_tmp}/gpu_runner.out" rrc=0 summary_line="" got_total="" got_pass_hits=""
        local -a extra_flags=()
        if [[ ! "${gpu_run_jobs}" =~ ^[0-9]+$ || "${gpu_run_jobs}" -lt 1 ]]; then gpu_run_jobs=2; fi
        if (( gpu_run_jobs > 3 )); then gpu_run_jobs=3; fi
        if [[ -z "${local_cuda_dir}" ]]; then
            gpu_run_jobs="${jobs}"
        fi
        expected_cnt="$(_fv_count_lines_file "${gpu_list_file}")"
        if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 ]]; then
            extra_flags+=(--no-pass-cache)
        fi
        set +e
        esv_run_lowprio "${runner_bin}" \
            --repo "${root}" \
            --mode gpu \
            --list "${gpu_list_file}" \
            --v-bin "${v_bin}" \
            --vcache "${vcache}" \
            --cache-dir "${root}/.v3cache/test_bins" \
            --work-tmp "${log_dir}" \
            --fail-fast "${fail_fast}" \
            --jobs "${jobs}" \
            --run-jobs "${gpu_run_jobs}" \
            --cc-mode "${cc_mode}" \
            --local-cuda-dir "${local_cuda_dir}" \
            --local-cuda-sha "${local_cuda_sha}" \
            --timeout 30 \
            --slow-ms 500 \
            "${extra_flags[@]}" | tee "${runner_out}"
        rrc="${PIPESTATUS[0]}"
        set -e
        if [[ "${rrc}" -ne 0 ]]; then
            return "${rrc}"
        fi
        summary_line="$(grep -E '^\[test_runner\] mode=' "${runner_out}" | tail -n 1 || printf '')"
        if [[ -z "${summary_line}" ]]; then
            echo "FAIL [pass_cache] missing [test_runner] summary line on GPU run" >&2
            return 1
        fi
        [[ "${summary_line}" =~ total=([0-9]+) ]] && got_total="${BASH_REMATCH[1]}"
        [[ "${summary_line}" =~ pass_cache_hits=([0-9]+) ]] && got_pass_hits="${BASH_REMATCH[1]}"
        if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 ]]; then
            if [[ -z "${got_pass_hits}" || "${got_pass_hits}" -ne 0 ]]; then
                echo "FAIL [pass_cache] GPU run with ESV_NO_PASS_CACHE=1 reported pass_cache_hits=${got_pass_hits:-missing} (expected 0)" >&2
                return 1
            fi
        fi
        if [[ -z "${got_total}" || "${got_total}" -ne "${expected_cnt}" ]]; then
            echo "FAIL [pass_cache] GPU run executed total=${got_total:-missing} != discovered=${expected_cnt}" >&2
            return 1
        fi
        return 0
    fi
    if [[ -z "${FAST_VERIFY_SELFTEST_CONTEXT:-}" ]]; then
        echo "WARN [gpu_tests] _fv_ensure_test_runner unavailable (rc=${runner_rc}, bin='${runner_bin}'); falling back to unbundled v test" >&2
    fi
    local ordered_file="${work_tmp}/gpu_tests_lpt.list"
    mkdir -p "${gpu_bins_dir}"
    _fv_order_lpt_list "${gpu_list_file}" "${ordered_file}"
    local gpu_worker='
        set +e
        root="$1"
        v_bin="$2"
        vcache="$3"
        log_dir="$4"
        local_cuda_dir="$5"
        gpu_bins_dir="$6"
        fail_fast="$7"
        gpu_lock="$8"
        cc_mode="$9"
        tfile="${10}"
        if [[ -f "${fail_fast}" ]]; then
            exit 255
        fi
        slug="${tfile//\//__}"
        vtmp="$(mktemp -d "${log_dir}/vt_gpu.XXXXXX")"
        out="${log_dir}/${slug}.out"
        bin_path="${gpu_bins_dir}/${slug}"
        if [[ "${cc_mode}" == "tcc" ]]; then
            cc_args=(-cc tcc)
        else
            cc_args=(-cc gcc -cflags -O0)
        fi
        if [[ -n "${local_cuda_dir}" ]]; then
            local_ld_path="${local_cuda_dir}"
            if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then local_ld_path="${local_cuda_dir}:${LD_LIBRARY_PATH}"; fi
            local_lib_path="${local_cuda_dir}"
            if [[ -n "${LIBRARY_PATH:-}" ]]; then local_lib_path="${local_cuda_dir}:${LIBRARY_PATH}"; fi
            local_preload="${local_cuda_dir}/libes_kernels.so"
            if [[ -n "${LD_PRELOAD:-}" ]]; then local_preload="${local_cuda_dir}/libes_kernels.so:${LD_PRELOAD}"; fi
            (cd "${root}" && LD_PRELOAD="${local_preload}" LD_LIBRARY_PATH="${local_ld_path}" LIBRARY_PATH="${local_lib_path}" \
                VTMP="${vtmp}" V3CACHE="${vcache}" "${v_bin}" "${cc_args[@]}" -enable-globals -d cuda \
                -ldflags "-L${local_cuda_dir} -Wl,-rpath,${local_cuda_dir}" -path "src:@vlib:@vmodules" \
                -o "${bin_path}" "${tfile}") >"${out}" 2>&1
        else
            (cd "${root}" && VTMP="${vtmp}" V3CACHE="${vcache}" "${v_bin}" "${cc_args[@]}" -enable-globals \
                -path "src:@vlib:@vmodules" -o "${bin_path}" "${tfile}") >"${out}" 2>&1
        fi
        crc=$?
        rm -rf "${vtmp}"
        if [[ "${crc}" -ne 0 ]]; then
            if [[ ! -f "${fail_fast}" ]]; then
                printf "gpu_compile:%s\n" "${tfile}" > "${fail_fast}"
                echo "FAIL [test] ${tfile} (compile rc=${crc})" >&2
                tail -n 30 "${out}" >&2
            fi
            exit 255
        fi
        if [[ -f "${fail_fast}" ]]; then
            exit 255
        fi
        if [[ ! -x "${bin_path}" ]]; then
            printf "gpu_missing:%s\n" "${tfile}" > "${fail_fast}"
            echo "FAIL [test] ${tfile} (missing compiled binary ${bin_path})" >&2
            exit 255
        fi
        run_one() {
            if [[ -f "${fail_fast}" ]]; then
                return 255
            fi
            if [[ -n "${local_cuda_dir}" ]]; then
                local_ld_path="${local_cuda_dir}"
                if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then local_ld_path="${local_cuda_dir}:${LD_LIBRARY_PATH}"; fi
                local_preload="${local_cuda_dir}/libes_kernels.so"
                if [[ -n "${LD_PRELOAD:-}" ]]; then local_preload="${local_cuda_dir}/libes_kernels.so:${LD_PRELOAD}"; fi
                (cd "${root}" && LD_PRELOAD="${local_preload}" LD_LIBRARY_PATH="${local_ld_path}" timeout 30 "${bin_path}") >>"${out}" 2>&1
            else
                (cd "${root}" && timeout 30 "${bin_path}") >>"${out}" 2>&1
            fi
        }
        exec 9>"${gpu_lock}"
        flock 9
        run_one
        rrc=$?
        flock -u 9
        exec 9>&-
        if [[ "${rrc}" -ne 0 ]]; then
            if [[ "${rrc}" -ne 255 && ! -f "${fail_fast}" ]]; then
                printf "gpu_run:%s\n" "${tfile}" > "${fail_fast}"
                echo "FAIL [test] ${tfile} (rc=${rrc})" >&2
                tail -n 30 "${out}" >&2
            fi
            exit 255
        fi
        echo "PASS [test] ${tfile}"
        exit 0
    '
    local xrc=0
    set +e
    _fv_emit_nul_delimited "${ordered_file}" | xargs -0 -r -P "${jobs}" -n 1 \
        bash -c "${gpu_worker}" _ "${root}" "${v_bin}" "${vcache}" "${log_dir}" "${local_cuda_dir}" "${gpu_bins_dir}" "${fail_fast}" "${gpu_lock}" "${cc_mode}"
    xrc=$?
    set -e
    if [[ "${xrc}" -ne 0 ]]; then
        return 1
    fi
    return 0
}

_fv_run_gpu_chain_lane() {
    local root="$1" v_bin="$2" vcache="$3" work_tmp="$4" jobs="$5" local_cuda_dir="$6" gpu_list_file="$7" gpu_count="$8" do_cuda_proofs="$9" mode="${10}" selftest_fixture="${11}" local_cuda_sha="${12:-}"
    local fail_fast_file="${work_tmp}/fail_fast"
    local grc=0 cprc=0
    if [[ "${gpu_count}" -gt 0 ]]; then
        local tg0 tg1
        tg0="$(now_ms)"
        set +e
        _fv_run_gpu_tests_fast "${root}" "${v_bin}" "${vcache}" "${work_tmp}" "${jobs}" "${local_cuda_dir}" "${gpu_list_file}" "${local_cuda_sha}"
        grc=$?
        set -e
        tg1="$(now_ms)"
        printf '%d\n' "$((tg1 - tg0))" > "${work_tmp}/gpu_tests.ms"
        printf '%d\n' "${grc}" > "${work_tmp}/gpu_tests.rc"
        if [[ "${grc}" -ne 0 && ! -f "${fail_fast_file}" ]]; then
            printf 'gpu_tests\n' > "${fail_fast_file}"
        fi
    fi
    if [[ "${grc}" -eq 0 && ! -f "${fail_fast_file}" ]]; then
        if [[ "${do_cuda_proofs}" -eq 1 ]]; then
            local tcp0 tcp1
            tcp0="$(now_ms)"
            set +e
            run_cuda_proofs "${root}" "${jobs}" "${work_tmp}" "${local_cuda_dir}" "${local_cuda_sha}"
            cprc=$?
            set -e
            tcp1="$(now_ms)"
            printf '%d\n' "$((tcp1 - tcp0))" > "${work_tmp}/cuda_proofs.ms"
            printf '%d\n' "${cprc}" > "${work_tmp}/cuda_proofs.rc"
            if [[ "${cprc}" -ne 0 && ! -f "${fail_fast_file}" ]]; then
                printf 'cuda_proofs\n' > "${fail_fast_file}"
            fi
        elif [[ "${mode}" == "required" && "${selftest_fixture}" -eq 0 ]]; then
            cprc=1
            echo "FAIL [cuda_proofs] required mode requires executed CUDA proofs (no local CUDA GPU detected and --cuda-proofs not enabled)" >&2
            printf '0\n' > "${work_tmp}/cuda_proofs.ms"
            printf '1\n' > "${work_tmp}/cuda_proofs.rc"
            if [[ ! -f "${fail_fast_file}" ]]; then
                printf 'cuda_proofs\n' > "${fail_fast_file}"
            fi
        fi
    fi
    if [[ "${grc}" -ne 0 || "${cprc}" -ne 0 ]]; then return 1; fi
    return 0
}

_fv_run_cuda_proofs_lane() {
    local root="$1" work_tmp="$2" jobs="$3" local_cuda_dir="$4" local_cuda_sha="${5:-}"
    local fail_fast_file="${work_tmp}/fail_fast"
    local cprc=0 tcp0 tcp1
    tcp0="$(now_ms)"
    set +e
    run_cuda_proofs "${root}" "${jobs}" "${work_tmp}" "${local_cuda_dir}" "${local_cuda_sha}"
    cprc=$?
    set -e
    tcp1="$(now_ms)"
    printf '%d\n' "$((tcp1 - tcp0))" > "${work_tmp}/cuda_proofs.ms"
    printf '%d\n' "${cprc}" > "${work_tmp}/cuda_proofs.rc"
    if [[ "${cprc}" -ne 0 && ! -f "${fail_fast_file}" ]]; then
        printf 'cuda_proofs\n' > "${fail_fast_file}"
    fi
    return "${cprc}"
}

_fv_run_coverage_lane() {
    local root="$1" work_tmp="$2" mode="$3" reused_v_cov_pct="${4:-}" defer_full_cov="${5:-0}"
    local fail_fast_file="${work_tmp}/fail_fast"
    local line_cov_script="${root}/scripts/check_line_coverage.sh"
    local line_cov_report="${work_tmp}/cpu_line_coverage_report.txt"
    local full_cov_script="${root}/scripts/check_full_coverage_gate.sh"
    local full_cov_report="${work_tmp}/full_coverage_gate_report.txt"
    local lrc=0 frc=0
    if [[ "${mode}" == "required" && ! -f "${full_cov_script}" ]]; then
        echo "FAIL [full_coverage_gate] required stage unexecuted; missing prerequisites (check_full_coverage_gate.sh and executed CPU line coverage report)" >&2
        printf '1\n' > "${work_tmp}/full_cov.rc"
        printf '0\n' > "${work_tmp}/full_cov.ms"
        printf '0\n' > "${work_tmp}/full_cov.ran"
        if [[ ! -f "${fail_fast_file}" ]]; then
            printf 'full_coverage_gate\n' > "${fail_fast_file}"
        fi
        return 1
    fi
    if [[ -f "${line_cov_script}" ]] && command -v gcc >/dev/null 2>&1 && command -v gcov >/dev/null 2>&1; then
        local t_lc0 t_lc1
        printf '1\n' > "${work_tmp}/line_cov.ran"
        t_lc0="$(now_ms)"
        set +e
        if [[ "${mode}" == "required" ]]; then
            esv_run_lowprio bash "${line_cov_script}" --target all --min-pct 98.0 --min-branch-pct 70.0 --v-target derived --min-v-pct 1.0 > "${line_cov_report}" 2>&1
            lrc=$?
        elif [[ -n "${reused_v_cov_pct}" ]]; then
            esv_run_lowprio bash "${line_cov_script}" --target all --min-pct 98.0 --min-branch-pct 70.0 > "${line_cov_report}" 2>&1
            lrc=$?
            if [[ "${lrc}" -eq 0 ]]; then
                printf 'COVERAGE_SCOPE: v_line=measured (reused from check_compliance.sh --strict)\n' >> "${line_cov_report}"
                printf 'V_COVERAGE_PCT: %s%%\n' "${reused_v_cov_pct}" >> "${line_cov_report}"
            fi
        else
            esv_run_lowprio bash "${line_cov_script}" --target all --min-pct 98.0 --min-branch-pct 70.0 --v-target derived --min-v-pct 1.0 > "${line_cov_report}" 2>&1
            lrc=$?
        fi
        set -e
        t_lc1="$(now_ms)"
        printf '%d\n' "$((t_lc1 - t_lc0))" > "${work_tmp}/line_cov.ms"
        printf '%d\n' "${lrc}" > "${work_tmp}/line_cov.rc"
        if [[ "${lrc}" -ne 0 ]]; then
            if [[ ! -f "${fail_fast_file}" ]]; then
                printf 'line_coverage\n' > "${fail_fast_file}"
            fi
            return 1
        fi
        if [[ "${mode}" == "required" && ! -f "${fail_fast_file}" ]]; then
            local persisted_cpu=""
            if persisted_cpu="$(persist_receipt_report "${root}" "${line_cov_report}" "latest_cpu_line_coverage_report.txt")"; then
                printf '%s\n' "${persisted_cpu}" > "${work_tmp}/cpu_cov.sha"
                if [[ "${defer_full_cov}" -ne 1 ]]; then
                    local t_fc0 t_fc1
                    printf '1\n' > "${work_tmp}/full_cov.ran"
                    t_fc0="$(now_ms)"
                    set +e
                    bash "${full_cov_script}" --coverage-report "${root}/.reviews/latest_cpu_line_coverage_report.txt" > "${full_cov_report}" 2>&1
                    frc=$?
                    set -e
                    t_fc1="$(now_ms)"
                    printf '%d\n' "$((t_fc1 - t_fc0))" > "${work_tmp}/full_cov.ms"
                    printf '%d\n' "${frc}" > "${work_tmp}/full_cov.rc"
                    if [[ "${frc}" -ne 0 && ! -f "${fail_fast_file}" ]]; then
                        printf 'full_coverage_gate\n' > "${fail_fast_file}"
                    fi
                fi
            else
                lrc=1
                printf '1\n' > "${work_tmp}/line_cov.rc"
                if [[ ! -f "${fail_fast_file}" ]]; then
                    printf 'line_coverage\n' > "${fail_fast_file}"
                fi
            fi
        fi
    elif [[ "${mode}" == "required" ]]; then
        local lc_miss=""
        [[ -f "${line_cov_script}" ]] || lc_miss+=" check_line_coverage.sh"
        command -v gcc >/dev/null 2>&1 || lc_miss+=" gcc"
        command -v gcov >/dev/null 2>&1 || lc_miss+=" gcov"
        echo "FAIL [line_coverage] required stage unexecuted; missing prerequisite(s):${lc_miss}" >&2
        lrc=1
        printf '1\n' > "${work_tmp}/line_cov.rc"
        printf '0\n' > "${work_tmp}/line_cov.ms"
        if [[ ! -f "${fail_fast_file}" ]]; then
            printf 'line_coverage\n' > "${fail_fast_file}"
        fi
    fi
    if [[ "${lrc}" -ne 0 || "${frc}" -ne 0 ]]; then return 1; fi
    return 0
}

_fv_run_script_stage_lane() {
    local work_tmp="$1" key="$2" label="$3" script_path="$4" report_path="$5"
    shift 5
    local fail_fast_file="${work_tmp}/fail_fast"
    if [[ -f "${script_path}" ]]; then
        local t0 t1 rc=0
        printf '1\n' > "${work_tmp}/${key}.ran"
        t0="$(now_ms)"
        set +e
        esv_run_lowprio bash "${script_path}" "$@" > "${report_path}" 2>&1
        rc=$?
        set -e
        t1="$(now_ms)"
        printf '%d\n' "$((t1 - t0))" > "${work_tmp}/${key}.ms"
        printf '%d\n' "${rc}" > "${work_tmp}/${key}.rc"
        if [[ "${rc}" -ne 0 && ! -f "${fail_fast_file}" ]]; then
            printf '%s\n' "${label}" > "${fail_fast_file}"
        fi
        return "${rc}"
    fi
    echo "FAIL [${label}] required stage unexecuted; missing ${script_path}" >&2
    printf '1\n' > "${work_tmp}/${key}.rc"
    printf '0\n' > "${work_tmp}/${key}.ms"
    if [[ ! -f "${fail_fast_file}" ]]; then
        printf '%s\n' "${label}" > "${fail_fast_file}"
    fi
    return 1
}

_fv_partition_cpu_src_tools() {
    local cpu_list_file="$1" cpu_src_list="$2" cpu_tools_list="$3" cpu_count="$4"
    local _ct_item="" src_cnt=0 tools_cnt=0
    : > "${cpu_src_list}"
    : > "${cpu_tools_list}"
    while IFS= read -r _ct_item || [[ -n "${_ct_item}" ]]; do
        [[ -n "${_ct_item}" ]] || continue
        case "${_ct_item}" in
            src/*|tools/test_runner/mega_bundle_test.v|tools/test_runner/bundle_test.v)
                printf '%s\n' "${_ct_item}" >> "${cpu_src_list}"
                ;;
            *)
                printf '%s\n' "${_ct_item}" >> "${cpu_tools_list}"
                ;;
        esac
    done < "${cpu_list_file}"
    src_cnt="$(_fv_count_lines_file "${cpu_src_list}")"
    tools_cnt="$(_fv_count_lines_file "${cpu_tools_list}")"
    if (( src_cnt + tools_cnt != cpu_count )); then
        echo "FAIL [tests] CPU partition mismatch (src=${src_cnt} + tools=${tools_cnt} != cpu=${cpu_count})" >&2
        return 1
    fi
    printf '%d %d\n' "${src_cnt}" "${tools_cnt}"
    return 0
}

_fv_run_cov_spills_comp_lane() {
    local root="$1" work_tmp="$2" mode="$3" cs_jobs="$4" max_tot="$5"
    local ks_script="$6" ks_report="$7" comp_script="$8" comp_out="$9"
    local cjobs="${10}" ff="${11}" v_bin="${12}" vcache="${13}"
    local ct_chained="${14}" ct_list="${15}" bmode="${16:-}" bjobs="${17:-1}" defer_fc="${18:-0}"
    local cov_rc=0 sp_rc=0 crc=0 ct_rc=0 brc=0
    local tb0 tb1 lc0 sp0 spills_eff tc0 tc1 ct0 ct1 ct_ms comp_eff my_lane_pid="${BASHPID:-$$}"
    set +e
    if [[ "${bmode}" == "v_bin" ]]; then
        tb0="$(now_ms)"
        run_v_bin_build "${root}" "${bjobs}" > "${work_tmp}/build.out" 2>&1
        brc=$?
        tb1="$(now_ms)"
        echo "[lane] build done (rc=${brc}, ms=$((tb1 - tb0)))"
        printf '%d\n' "$((tb1 - tb0))" > "${work_tmp}/build.ms"
        printf '%d\n' "${brc}" > "${work_tmp}/build.rc"
        if [[ "${brc}" -ne 0 && ! -f "${ff}" ]]; then
            printf 'build\n' > "${ff}"
        fi
        if [[ "${brc}" -ne 0 ]]; then
            return "${brc}"
        fi
        if [[ -f "${ff}" ]]; then
            return 1
        fi
    fi
    lc0="$(now_ms)"
    ESV_COV_JOBS="${cs_jobs}" _fv_run_coverage_lane "${root}" "${work_tmp}" "${mode}" "" "${defer_fc}"
    cov_rc=$?
    echo "[lane] line_coverage done (rc=${cov_rc}, ms=$(( $(now_ms) - lc0 )))"
    if [[ "${cov_rc}" -ne 0 ]]; then
        if [[ ! -f "${ff}" ]]; then
            printf 'line_coverage\n' > "${ff}"
        fi
        return "${cov_rc}"
    fi
    if [[ -f "${ff}" ]]; then
        return 1
    fi
    spills_eff="$(_fv_dynamic_spills_jobs "${work_tmp}" "${my_lane_pid}" "${cs_jobs}" "${max_tot}" "${max_tot}")"
    sp0="$(now_ms)"
    ESV_SPILLS_JOBS="${spills_eff}" _fv_run_script_stage_lane "${work_tmp}" "kernel_spills" "kernel_spills" "${ks_script}" "${ks_report}"
    sp_rc=$?
    echo "[lane] kernel_spills done (rc=${sp_rc}, ms=$(( $(now_ms) - sp0 )))"
    if [[ "${sp_rc}" -ne 0 ]]; then
        return "${sp_rc}"
    fi
    if [[ -f "${ff}" ]]; then
        return 1
    fi
    if [[ "${ct_chained}" -eq 1 ]]; then
        if [[ -f "${ff}" ]]; then
            return 1
        fi
        mkdir -p "${work_tmp}/cpu_tools_tmp"
        ct0="$(now_ms)"
        _fv_run_cpu_tests_fast "${root}" "${v_bin}" "${vcache}" "${work_tmp}/cpu_tools_tmp" "${cjobs}" "${ct_list}"
        ct_rc=$?
        ct1="$(now_ms)"
        ct_ms=$((ct1 - ct0))
        printf '%d\n' "${ct_ms}" > "${work_tmp}/cpu_tools.ms"
        printf '%d\n' "${ct_rc}" > "${work_tmp}/cpu_tools.rc"
        echo "[lane] cpu_tools done (rc=${ct_rc}, ms=${ct_ms})"
        if [[ "${ct_rc}" -ne 0 && ! -f "${ff}" ]]; then
            printf 'cpu_tools\n' > "${ff}"
        fi
        if [[ "${ct_rc}" -ne 0 ]]; then
            return "${ct_rc}"
        fi
    fi
    if [[ -f "${ff}" ]]; then
        return 1
    fi
    comp_eff="$(_fv_dynamic_spills_jobs "${work_tmp}" "${my_lane_pid}" "${cjobs}" "${max_tot}" "${max_tot}")"
    tc0="$(now_ms)"
    (cd "${root}" && ESV_MAX_TOTAL_JOBS="${comp_eff}" ESV_COV_JOBS="${comp_eff}" esv_run_lowprio bash "${comp_script}" --strict) >"${comp_out}" 2>&1
    crc=$?
    tc1="$(now_ms)"
    echo "[lane] compliance done (rc=${crc}, ms=$((tc1 - tc0)))"
    printf '%d\n' "$((tc1 - tc0))" > "${work_tmp}/comp.ms"
    printf '%d\n' "${crc}" > "${work_tmp}/comp.rc"
    if [[ "${crc}" -ne 0 && ! -f "${ff}" ]]; then
        printf 'compliance\n' > "${ff}"
    fi
    return "${crc}"
}

_fv_throttle_wave_slot() {
    local max_tot="$1" need_j="$2" ff="$3" wp_name="$4"
    local -n _tw_pids="${wp_name}"
    if (( max_tot >= 4 )); then
        return 0
    fi
    local -a _tw_keep=()
    local _tw_p=""
    while (( ${#_tw_pids[@]} >= max_tot )); do
        set +e
        wait -n "${_tw_pids[@]}"
        set -e
        _tw_keep=()
        for _tw_p in "${_tw_pids[@]}"; do
            if kill -0 "${_tw_p}" >/dev/null 2>&1; then
                _tw_keep+=("${_tw_p}")
            fi
        done
        _tw_pids=("${_tw_keep[@]}")
        if [[ -f "${ff}" ]]; then
            return 1
        fi
    done
    return 0
}

_fv_run_deferred_full_cov_gate() {
    local root="$1" work_tmp="$2" full_cov_script="$3" full_cov_report="$4" trace_file="$5" ff="$6"
    printf '1\n' > "${work_tmp}/full_cov.ran"
    if [[ ! -f "${trace_file}" || ! -s "${trace_file}" ]]; then
        printf 'FAIL [full_coverage_gate] missing or empty live CPU coverage trace: %s\n' "${trace_file}" > "${full_cov_report}"
        printf '0\n' > "${work_tmp}/full_cov.ms"
        printf '1\n' > "${work_tmp}/full_cov.rc"
        if [[ ! -f "${ff}" ]]; then
            printf 'full_coverage_gate\n' > "${ff}"
        fi
        return 1
    fi
    local t_fc0 t_fc1 frc=0
    t_fc0="$(now_ms)"
    set +e
    bash "${full_cov_script}" --coverage-report "${root}/.reviews/latest_cpu_line_coverage_report.txt" --trace-file "${trace_file}" > "${full_cov_report}" 2>&1
    frc=$?
    set -e
    t_fc1="$(now_ms)"
    printf '%d\n' "$((t_fc1 - t_fc0))" > "${work_tmp}/full_cov.ms"
    printf '%d\n' "${frc}" > "${work_tmp}/full_cov.rc"
    if [[ "${frc}" -ne 0 && ! -f "${ff}" ]]; then
        printf 'full_coverage_gate\n' > "${ff}"
    fi
    echo "[lane] full_coverage_gate done (rc=${frc}, ms=$((t_fc1 - t_fc0)))"
    return "${frc}"
}

_fv_run_cov_then_spills_lane() {
    local root="$1" work_tmp="$2" mode="$3" cs_jobs="$4" max_tot="$5"
    local ks_script="$6" ks_report="$7" ff="$8" defer_fc="${9:-0}"
    local cov_rc=0 sp_rc=0 spills_eff my_lane_pid="${BASHPID:-$$}"
    set +e
    ESV_COV_JOBS="${cs_jobs}" _fv_run_coverage_lane "${root}" "${work_tmp}" "${mode}" "" "${defer_fc}"
    cov_rc=$?
    if [[ "${cov_rc}" -ne 0 ]]; then
        if [[ ! -f "${ff}" ]]; then
            printf 'line_coverage\n' > "${ff}"
        fi
        return "${cov_rc}"
    fi
    if [[ "${mode}" == "required" ]]; then
        if [[ -f "${ff}" ]]; then
            return 1
        fi
        spills_eff="$(_fv_dynamic_spills_jobs "${work_tmp}" "${my_lane_pid}" "${cs_jobs}" "${max_tot}" "${max_tot}")"
        ESV_SPILLS_JOBS="${spills_eff}" _fv_run_script_stage_lane "${work_tmp}" "kernel_spills" "kernel_spills" "${ks_script}" "${ks_report}"
        sp_rc=$?
        return "${sp_rc}"
    fi
    return 0
}

