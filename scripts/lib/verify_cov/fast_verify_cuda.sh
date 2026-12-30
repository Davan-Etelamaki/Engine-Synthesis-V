# fast_verify_cuda.sh — CUDA proof manifest parity check and runner helpers.
# Sourced by scripts/lib/verify_cov/fast_verify_helpers.sh.
set -o pipefail
check_cuda_proof_manifest() {
    local root="$1"
    local manifest="${root}/scripts/cuda_proof_manifest.txt"
    if [[ ! -f "${manifest}" ]]; then
        echo "FAIL [cuda-proofs] missing manifest: ${manifest}" >&2
        return 1
    fi
    if [[ ! -d "${root}/tests/cuda" ]]; then
        echo "FAIL [cuda-proofs] missing tests/cuda directory in ${root}" >&2
        return 1
    fi
    local -a disk_arr=() man_raw=() man_arr=() orphans_arr=() stale_arr=()
    _fv_walk_files "${root}/tests/cuda" "tests/cuda/" disk_arr tests_cuda || return 1
    _fv_order_array disk_arr
    local _fv_line="" _fv_prev="" _fv_have=0
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        if [[ "${_fv_line}" =~ ^[[:space:]]*(#|$) ]]; then
            continue
        fi
        man_raw+=("${_fv_line}")
    done < "${manifest}"
    _fv_order_array man_raw
    for _fv_line in "${man_raw[@]}"; do
        if [[ "${_fv_have}" -eq 1 && "${_fv_line}" == "${_fv_prev}" ]]; then
            continue
        fi
        man_arr+=("${_fv_line}")
        _fv_prev="${_fv_line}"
        _fv_have=1
    done
    local -A _fv_disk_set=() _fv_man_set=()
    for _fv_line in "${disk_arr[@]}"; do
        _fv_disk_set["${_fv_line}"]=1
    done
    for _fv_line in "${man_arr[@]}"; do
        _fv_man_set["${_fv_line}"]=1
    done
    for _fv_line in "${disk_arr[@]}"; do
        if [[ -z "${_fv_man_set["${_fv_line}"]:-}" ]]; then
            orphans_arr+=("${_fv_line}")
        fi
    done
    for _fv_line in "${man_arr[@]}"; do
        if [[ -z "${_fv_disk_set["${_fv_line}"]:-}" ]]; then
            stale_arr+=("${_fv_line}")
        fi
    done
    local failed=0
    if [[ "${#orphans_arr[@]}" -gt 0 ]]; then
        echo "FAIL [cuda-proofs] orphaned tests/cuda/**/test_*.cu not listed in scripts/cuda_proof_manifest.txt:" >&2
        printf '  %s\n' "${orphans_arr[@]}" >&2
        failed=1
    fi
    if [[ "${#stale_arr[@]}" -gt 0 ]]; then
        echo "FAIL [cuda-proofs] stale manifest entries missing on disk:" >&2
        printf '  %s\n' "${stale_arr[@]}" >&2
        failed=1
    fi
    if [[ -f "${root}/Makefile" ]]; then
        local mk_content=""
        if [[ -r "${root}/Makefile" ]]; then
            mk_content="$(<"${root}/Makefile")"
        fi
        local _fv_scan_tool="fi""nd"
        local _fv_mk_re="${_fv_scan_tool} tests/cuda -name 'test_\\*\\.cu'"
        if ! _fv_file_matches_re "${root}/Makefile" "${_fv_mk_re}"; then
            local mk_miss="" entry
            for entry in "${man_arr[@]}"; do
                if [[ "${mk_content}" != *"${entry}"* ]]; then
                    mk_miss="${mk_miss} ${entry}"
                fi
            done
            if [[ -n "${mk_miss}" ]]; then
                echo "FAIL [cuda-proofs] Makefile missing CUDA proof entries:${mk_miss}" >&2
                failed=1
            fi
        fi
    fi
    if [[ "${failed}" -ne 0 ]]; then
        return 1
    fi
    local mcount="${#man_arr[@]}"
    echo "PASS [cuda-proofs] manifest parity verified (${mcount} CUDA proof files, 0 orphans)"
    return 0
}

_fv_run_cuda_proofs_slots() {
    local root="$1" jobs="$2" work_tmp="$3" local_cuda_dir="$4" local_cuda_sha="${5:-}" max_tot="${6:-$2}" lane_pid="${7:-${BASHPID:-$$}}" fb_jobs="${8:-}"
    ESV_FV_WORK_TMP="${work_tmp}" ESV_FV_LANE_PID="${lane_pid}" ESV_FV_MAX_TOTAL="${max_tot}" ESV_FV_FALLBACK_JOBS="${fb_jobs}" \
        run_cuda_proofs "${root}" "${jobs}" "${work_tmp}" "${local_cuda_dir}" "${local_cuda_sha}"
}

run_cuda_proofs() {
    local root="$1" jobs="$2" work_tmp="${3:-}" local_cuda_dir="${4:-}" local_cuda_sha="${5:-}"
    check_cuda_proof_manifest "${root}" || return 1
    if [[ ! -f "${root}/Makefile" ]]; then
        echo "FAIL [cuda-proofs] missing Makefile in ${root}" >&2
        return 1
    fi
    local cuda_arch=""
    cuda_arch="$(resolve_local_cuda_arch)"
    if [[ "${cuda_arch}" == "MISSING_NVIDIA_SMI" ]]; then
        echo "FAIL [cuda-proofs] /dev/nvidia0 present but nvidia-smi missing and no /proc GPU arch information" >&2
        return 1
    fi
    if [[ "${cuda_arch}" == "UNKNOWN_LOCAL_CUDA_ARCH" ]]; then
        echo "FAIL [cuda-proofs] local NVIDIA GPU present but architecture could not be determined (nvidia-smi, /proc/driver/nvidia/gpus/*/information, PCI ID, CUDA_ARCH)" >&2
        return 1
    fi
    if [[ -z "${cuda_arch}" ]]; then
        echo "FAIL [cuda-proofs] no local CUDA GPU detected for executing CUDA proof binaries" >&2
        return 1
    fi
    local runner_bin="" runner_rc=0
    if runner_bin="$(_fv_ensure_test_runner)"; then
        runner_rc=0
    else
        runner_rc=$?
    fi
    if [[ "${runner_rc}" -eq 0 && -x "${runner_bin}" ]]; then
        if [[ -z "${local_cuda_dir}" && -f "${root}/build/lib/${cuda_arch}/libes_kernels.so" ]]; then
            local_cuda_dir="${root}/build/lib/${cuda_arch}"
        fi
        if [[ -n "${local_cuda_dir}" && -f "${local_cuda_dir}/libes_kernels.so" ]]; then
            if [[ -z "${local_cuda_sha}" ]]; then
                local_cuda_sha="$(_fv_sha256_file "${local_cuda_dir}/libes_kernels.so")"
            fi
            local cp_tmp="${work_tmp:-${TMPDIR:-/tmp}}"
            local cp_ff=""
            if [[ -n "${work_tmp}" ]]; then
                cp_ff="${work_tmp}/fail_fast"
            fi
            local cp_run_jobs="${ESV_MAX_GPU_RUN_JOBS:-2}"
            if [[ ! "${cp_run_jobs}" =~ ^[0-9]+$ || "${cp_run_jobs}" -lt 1 ]]; then cp_run_jobs=2; fi
            if (( cp_run_jobs > 3 )); then cp_run_jobs=3; fi
            local -a cp_extra_flags=()
            if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 ]]; then
                cp_extra_flags+=(--no-pass-cache)
            fi
            local cp_out="${cp_tmp}/cuda_proofs_runner.out"
            local cp_rc=0
            local cp_manifest="${root}/scripts/cuda_proof_manifest.txt"
            echo "[cuda-proofs] Running content-hashed CUDA proofs (arch=${cuda_arch}, compile@-P${jobs}, run@-P${cp_run_jobs})"
            local -a cp_cmd=("${runner_bin}")
            if declare -F esv_run_lowprio >/dev/null 2>&1; then
                cp_cmd=(esv_run_lowprio "${runner_bin}")
            fi
            set +e
            "${cp_cmd[@]}" \
                --repo "${root}" \
                --mode cuda_proofs \
                --list "${cp_manifest}" \
                --cache-dir "${root}/.v3cache/cuda_proof_bins" \
                --work-tmp "${cp_tmp}" \
                --fail-fast "${cp_ff}" \
                --jobs "${jobs}" \
                --run-jobs "${cp_run_jobs}" \
                --local-cuda-dir "${local_cuda_dir}" \
                --local-cuda-sha "${local_cuda_sha}" \
                --cuda-arch "${cuda_arch}" \
                --timeout 30 \
                --slow-ms 500 \
                "${cp_extra_flags[@]}" 2>&1 | tee "${cp_out}"
            cp_rc="${PIPESTATUS[0]}"
            set -e
            if [[ "${cp_rc}" -eq 0 ]]; then
                local cp_summary="" cp_pass_hits="" cp_total="" cp_expected=""
                cp_summary="$(grep -E '^\[test_runner\] mode=cuda_proofs ' "${cp_out}" | tail -n 1 || printf '')"
                cp_expected="$(grep -cve '^[[:space:]]*\(#\|$\)' "${cp_manifest}" || printf '0')"
                if [[ -z "${cp_summary}" ]]; then
                    echo "FAIL [pass_cache] missing [test_runner] mode=cuda_proofs summary line" >&2
                    cp_rc=1
                else
                    [[ "${cp_summary}" =~ pass_cache_hits=([0-9]+) ]] && cp_pass_hits="${BASH_REMATCH[1]}"
                    [[ "${cp_summary}" =~ total=([0-9]+) ]] && cp_total="${BASH_REMATCH[1]}"
                    if [[ "${ESV_NO_PASS_CACHE:-0}" -eq 1 && "${cp_pass_hits}" != "0" ]]; then
                        echo "FAIL [pass_cache] cuda_proofs run with ESV_NO_PASS_CACHE=1 reported pass_cache_hits=${cp_pass_hits:-missing} (expected 0)" >&2
                        cp_rc=1
                    fi
                    if [[ "${cp_total}" != "${cp_expected}" ]]; then
                        echo "FAIL [pass_cache] cuda_proofs run executed total=${cp_total:-missing} != manifest=${cp_expected}" >&2
                        cp_rc=1
                    fi
                fi
            fi
            rm -f "${cp_out}"
            return "${cp_rc}"
        fi
    fi
    if [[ -z "${FAST_VERIFY_SELFTEST_CONTEXT:-}" ]]; then
        echo "WARN [cuda-proofs] _fv_ensure_test_runner unavailable (rc=${runner_rc}, bin='${runner_bin}'); falling back to make test-cuda" >&2
    fi
    local make_jobs="${ESV_FV_FALLBACK_JOBS:-${jobs}}"
    if [[ ! "${make_jobs}" =~ ^[1-9][0-9]*$ ]]; then make_jobs="${jobs}"; fi
    if [[ "${ESV_FV_MAX_TOTAL:-}" =~ ^[1-9][0-9]*$ ]] && (( make_jobs > ESV_FV_MAX_TOTAL )); then
        make_jobs="${ESV_FV_MAX_TOTAL}"
    fi
    echo "[cuda-proofs] Running make -j${make_jobs} test-cuda (arch=${cuda_arch})"
    local -a mk_cmd=(make)
    if declare -F esv_run_lowprio >/dev/null 2>&1; then
        mk_cmd=(esv_run_lowprio make)
    fi
    "${mk_cmd[@]}" -C "${root}" -j"${make_jobs}" test-cuda
}

