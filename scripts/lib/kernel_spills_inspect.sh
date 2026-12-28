#!/usr/bin/env bash
# Per-object es-cuda-inspect runner (with content-hashed receipts) and monolithic fallback
# for scripts/check_kernel_spills.sh. Expects REPO_ROOT, CUDA_INSPECT_BIN, TMP_DIRS,
# _cks_run_lowprio, ensure_cuda_inspect_bin, and arch_dir_to_key from the caller.

set -o pipefail
_cks_run_cuda_inspect_target() {
    local bin="$1"
    local abs_bin="$2"
    local rel="$3"
    local rc=0
    CI_VERIFIED_RES_FILE=""
    if [[ ! -d "${REPO_ROOT}/tools/cuda_inspect" ]]; then
        return 0
    fi
    if ! ensure_cuda_inspect_bin; then
        return 1
    fi
    local ci_arch="" adir_name=""
    if [[ "${abs_bin}" == "${REPO_ROOT}/build/lib/"*/libes_kernels.so ]]; then
        adir_name="$(basename "$(dirname "${abs_bin}")")"
        if [[ "${adir_name}" == "sm_120" || "${adir_name}" == "sm_89" || "${adir_name}" == "sm_87" ]]; then
            ci_arch="$(arch_dir_to_key "${adir_name}")"
        fi
    fi
    local ci_out="" ci_rc=0 bc_val="" ci_obj_dir="" ci_used_per_obj=0
    if [[ -n "${ci_arch}" ]]; then
        ci_obj_dir="${REPO_ROOT}/build/obj/${adir_name}"
        if [[ -d "${ci_obj_dir}" ]]; then
            local -a _ci_cu_srcs=() _ci_objs=()
            local _ci_cu_rel="" _ci_expected_o="" _ci_objs_ok=1
            mapfile -d '' -t _ci_cu_srcs < <(find "${REPO_ROOT}/kernels/cuda" -mindepth 1 -maxdepth 2 -type f -name '*.cu' -print0 | LC_ALL=C sort -z)
            if (( ${#_ci_cu_srcs[@]} > 0 )); then
                for _ci_cu_rel in "${_ci_cu_srcs[@]}"; do
                    _ci_cu_rel="${_ci_cu_rel#"${REPO_ROOT}/kernels/cuda/"}"
                    _ci_expected_o="${ci_obj_dir}/${_ci_cu_rel%.cu}.o"
                    if [[ ! -f "${_ci_expected_o}" ]]; then
                        _ci_objs_ok=0
                        break
                    fi
                    _ci_objs+=("${_ci_expected_o}")
                done
            else
                _ci_objs_ok=0
            fi
            if (( _ci_objs_ok == 1 && ${#_ci_objs[@]} > 0 )); then
                ci_used_per_obj=1
                mkdir -p "${REPO_ROOT}/.v3cache"
                local ci_jobs=6 ci_cap=6
                if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
                    ci_cap="$(esv_max_cpu_jobs)"
                    if (( ci_cap > 6 )); then ci_cap=6; fi
                    if (( ci_cap < 1 )); then ci_cap=1; fi
                fi
                ci_jobs="${ci_cap}"
                if [[ -n "${ESV_SPILLS_JOBS:-}" && "${ESV_SPILLS_JOBS}" =~ ^[0-9]+$ ]]; then
                    ci_jobs="${ESV_SPILLS_JOBS}"
                fi
                if (( ci_jobs > ci_cap )); then ci_jobs="${ci_cap}"; fi
                if (( ci_jobs < 1 )); then ci_jobs=1; fi
                if [[ -n "${FAST_VERIFY_FAIL_FAST:-}" && -f "${FAST_VERIFY_FAIL_FAST}" ]]; then
                    return 1
                fi
                local ci_res_dir ci_res_file
                ci_res_dir="$(mktemp -d /tmp/es_spills_res_XXXXXX)"
                TMP_DIRS+=("${ci_res_dir}")
                ci_res_file="${ci_res_dir}/resource_stream.tsv"
                ci_out="$(ESV_CUDA_INSPECT_JOBS=1 _cks_run_lowprio "${CUDA_INSPECT_BIN}" --batch --arch "${ci_arch}" --cache-dir "${REPO_ROOT}/.v3cache" --jobs "${ci_jobs}" --label "${rel}" --emit-resource-stream "${ci_res_file}" "${_ci_objs[@]}" 2>&1)" || ci_rc=$?
                printf '%s\n' "${ci_out}"
                if [[ "${ci_rc}" -ne 0 ]]; then
                    echo "FAIL [es-cuda-inspect]: ${rel} [${ci_arch}] batch inspection failed (rc=${ci_rc})" >&2
                    rc=1
                elif [[ -s "${ci_res_file}" ]]; then
                    CI_VERIFIED_RES_FILE="${ci_res_file}"
                else
                    echo "FAIL [es-cuda-inspect]: ${rel} [${ci_arch}] did not emit resource stream" >&2
                    rc=1
                fi
            fi
        fi
    fi
    if [[ "${ci_used_per_obj}" -eq 0 ]]; then
        if [[ -n "${ci_arch}" ]]; then
            ci_out="$(ESV_CUDA_INSPECT_JOBS=1 _cks_run_lowprio "${CUDA_INSPECT_BIN}" --elf "${bin}" --arch "${ci_arch}" --summary 2>&1)" || ci_rc=$?
            printf '%s\n' "${ci_out}"
            if [[ "${ci_rc}" -ne 0 ]]; then
                echo "FAIL [es-cuda-inspect]: ${rel} [${ci_arch}] reported hard errors" >&2
                rc=1
            fi
        else
            ci_out="$(ESV_CUDA_INSPECT_JOBS=1 _cks_run_lowprio "${CUDA_INSPECT_BIN}" --elf "${bin}" --summary 2>&1)" || ci_rc=$?
            printf '%s\n' "${ci_out}"
            if [[ "${ci_rc}" -ne 0 ]]; then
                echo "FAIL [es-cuda-inspect]: ${rel} reported hard errors" >&2
                rc=1
            fi
        fi
        bc_val="$(awk -F= '/barrier_capped=/{sub(/[ \t].*/, "", $2); print $2; exit}' <<< "${ci_out}")"
        if [[ -n "${bc_val}" && "${bc_val}" =~ ^[0-9]+$ ]]; then
            if (( bc_val > 0 )); then
                echo "FAIL [barrier-capped]: ${rel}${ci_arch:+ [${ci_arch}]} barrier_capped=${bc_val} (must be 0)" >&2
                rc=1
            fi
        fi
    fi
    return "${rc}"
}

_cks_check_preparsed_resource_file() {
    local label="$1"
    local res_file="$2"
    local force_all_hot="${3:-0}"
    local fail_hot=0 total_spills=0 saw_arch=0
    local rec_type f1 f2 f3 f4 f5 demangled arch fn stack local_bytes fns max_reg max_stack max_local
    while IFS=$'\t' read -r rec_type f1 f2 f3 f4 f5; do
        [[ -n "${rec_type}" ]] || continue
        if [[ "${rec_type}" == "SPILL" ]]; then
            arch="${f1}"
            fn="${f2}"
            stack="${f3}"
            local_bytes="${f4}"
            if command -v c++filt >/dev/null 2>&1; then
                demangled="$(c++filt "${fn}")"
            else
                demangled="${fn}"
            fi
            if [[ "${demangled}" =~ ${PROBE_EXCLUDE_REGEX} ]]; then
                continue
            fi
            total_spills=$((total_spills + 1))
            if [[ "${force_all_hot}" -eq 1 || "${demangled}" =~ ${HOT_KERNEL_REGEX} ]]; then
                printf 'FAIL [hot-spill] %s [%s]: %s STACK:%s LOCAL:%s\n' "${label}" "${arch}" "${demangled}" "${stack}" "${local_bytes}" >&2
                fail_hot=$((fail_hot + 1))
            else
                printf 'WARN [cold-spill] %s [%s]: %s STACK:%s LOCAL:%s\n' "${label}" "${arch}" "${demangled}" "${stack}" "${local_bytes}" >&2
            fi
        elif [[ "${rec_type}" == "ARCH" ]]; then
            saw_arch=1
            arch="${f1}"
            fns="${f2}"
            max_reg="${f3}"
            max_stack="${f4%%/*}"
            max_local="${f4#*/}"
            printf '[ARCH] %s [%s]: %s kernel(s) max_reg=%s STACK:%s LOCAL:%s\n' "${label}" "${arch}" "${fns}" "${max_reg}" "${max_stack}" "${max_local}"
        fi
    done < "${res_file}"
    if [[ "${saw_arch}" -eq 0 ]]; then
        echo "FAIL [${label}]: parsed 0 CUDA kernel resource entries" >&2
        return 1
    fi
    if [[ "${fail_hot}" -gt 0 ]]; then
        echo "FAIL [${label}]: ${fail_hot} hot/diffusion kernel(s) with STACK > 0 or LOCAL > 0 (total spills: ${total_spills})" >&2
        return 1
    fi
    echo "[PASS] ${label}: 0 hot/diffusion kernel spills (STACK:0 LOCAL:0, total non-hot spills: ${total_spills})"
    return 0
}
