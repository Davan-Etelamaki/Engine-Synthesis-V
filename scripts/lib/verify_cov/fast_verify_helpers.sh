#!/usr/bin/env bash
# Sourced helper library for fast_verify.sh.
# Contains local CUDA arch/lib/proof detection, receipt writing, and test
# discovery helpers. Sourced after fast_verify.sh initializes SCRIPT_DIR and
# repo globals; no top-level side effects.

set -o pipefail
_fv_order_array() {
    local -n _fv_ord_arr="$1"
    local _fv_i _fv_j _fv_key
    local _fv_n=${#_fv_ord_arr[@]}
    for ((_fv_i = 1; _fv_i < _fv_n; _fv_i++)); do
        _fv_key="${_fv_ord_arr[_fv_i]}"
        _fv_j=$((_fv_i - 1))
        while (( _fv_j >= 0 )) && [[ "${_fv_ord_arr[_fv_j]}" > "${_fv_key}" ]]; do
            _fv_ord_arr[_fv_j + 1]="${_fv_ord_arr[_fv_j]}"
            _fv_j=$((_fv_j - 1))
        done
        _fv_ord_arr[_fv_j + 1]="${_fv_key}"
    done
}

_fv_walk_files() {
    local _fv_dir="$1" _fv_prefix="$2" _fv_out_name="$3" _fv_filter="$4"
    case "${_fv_filter}" in
        kernels_all|kernels_cu|tests_cuda|src_tests_all|src_tests_cpu|all_v|all_vch) ;;
        *)
            echo "FAIL [_fv_walk_files] unknown filter '${_fv_filter}'" >&2
            return 2
            ;;
    esac
    local -n _fv_walk_out="${_fv_out_name}"
    [[ -r "${_fv_dir}" && -x "${_fv_dir}" ]] || return 2
    local _fv_entry _fv_name
    for _fv_entry in "${_fv_dir}"/* "${_fv_dir}"/.[!.]* "${_fv_dir}"/..?*; do
        [[ -e "${_fv_entry}" || -L "${_fv_entry}" ]] || continue
        _fv_name="${_fv_entry##*/}"
        if [[ "${_fv_name}" == "." || "${_fv_name}" == ".." ]]; then
            continue
        fi
        if [[ -d "${_fv_entry}" && ! -L "${_fv_entry}" ]]; then
            _fv_walk_files "${_fv_entry}" "${_fv_prefix}${_fv_name}/" "${_fv_out_name}" "${_fv_filter}" || return 2
        elif [[ -f "${_fv_entry}" && ! -L "${_fv_entry}" ]]; then
            case "${_fv_filter}" in
                kernels_all)
                    case "${_fv_name}" in
                        *.cu|*.cuh|*.cpp|*.hpp|*.h|*.c) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                kernels_cu)
                    case "${_fv_name}" in
                        *.cu|*.cuh|*.cpp|*.hpp) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                tests_cuda)
                    case "${_fv_name}" in
                        test_*.cu) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                src_tests_all)
                    case "${_fv_name}" in
                        *_test.v) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                src_tests_cpu)
                    case "${_fv_name}" in
                        *_test.v)
                            case "${_fv_name}" in
                                *_gpu_test.v|*_gpu_integration_test.v) ;;
                                *) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                            esac
                            ;;
                    esac
                    ;;
                all_v)
                    case "${_fv_name}" in
                        *.v) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                all_vch)
                    case "${_fv_name}" in
                        *.v|*.c|*.h) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                *)
                    echo "FAIL [_fv_walk_files] unknown filter '${_fv_filter}'" >&2
                    return 2
                    ;;
            esac
        fi
    done
    return 0
}

_fv_print_ordered_unique() {
    local -a _fv_vals=("$@")
    _fv_order_array _fv_vals
    local _fv_val _fv_prev="" _fv_seen=0
    for _fv_val in "${_fv_vals[@]}"; do
        if [[ "${_fv_seen}" -eq 1 && "${_fv_val}" == "${_fv_prev}" ]]; then
            continue
        fi
        printf '%s\n' "${_fv_val}"
        _fv_prev="${_fv_val}"
        _fv_seen=1
    done
}

_fv_count_lines_file() {
    local _fv_file="$1" _fv_count=0 _fv_line=""
    [[ -r "${_fv_file}" ]] || return 1
    while IFS= read -r _fv_line; do
        _fv_count=$((_fv_count + 1))
    done < "${_fv_file}"
    printf '%s' "${_fv_count}"
}

_fv_count_lines_text() {
    local _fv_text="$1" _fv_count=0 _fv_line=""
    if [[ -z "${_fv_text}" ]]; then
        printf '0'
        return 0
    fi
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        _fv_count=$((_fv_count + 1))
    done <<< "${_fv_text}"
    printf '%s' "${_fv_count}"
}

_fv_order_unique_file() {
    local _fv_file="$1" _fv_val _fv_prev="" _fv_seen=0
    [[ -r "${_fv_file}" ]] || return 1
    local -a _fv_lines=()
    mapfile -t _fv_lines < "${_fv_file}"
    _fv_order_array _fv_lines
    : > "${_fv_file}"
    for _fv_val in "${_fv_lines[@]}"; do
        if [[ "${_fv_seen}" -eq 1 && "${_fv_val}" == "${_fv_prev}" ]]; then
            continue
        fi
        printf '%s\n' "${_fv_val}" >> "${_fv_file}"
        _fv_prev="${_fv_val}"
        _fv_seen=1
    done
    return 0
}

fmt_sec() {
    local _fv_ms="${1:-0}" _fv_sec=""
    if [[ "${_fv_ms}" == -* ]]; then
        _fv_ms="${_fv_ms#-}"
        printf -v _fv_sec '%d.%03d' $((_fv_ms / 1000)) $((_fv_ms % 1000))
        _fv_sec="-${_fv_sec}"
    else
        printf -v _fv_sec '%d.%03d' $((_fv_ms / 1000)) $((_fv_ms % 1000))
    fi
    printf '%.2f' "${_fv_sec}"
}

_fv_emit_nul_delimited() {
    local _fv_file="$1" _fv_line=""
    [[ -r "${_fv_file}" ]] || return 1
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        printf '%s\0' "${_fv_line}"
    done < "${_fv_file}"
}

_fv_file_matches_re() {
    local _fv_file="$1" _fv_re="$2" _fv_line=""
    [[ -r "${_fv_file}" ]] || return 1
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        if [[ "${_fv_line}" =~ ${_fv_re} ]]; then
            return 0
        fi
    done < "${_fv_file}"
    return 1
}

_fv_text_matches_re() {
    local _fv_text="$1" _fv_re="$2" _fv_line=""
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        if [[ "${_fv_line}" =~ ${_fv_re} ]]; then
            return 0
        fi
    done <<< "${_fv_text}"
    return 1
}

_fv_report_field2() {
    local _fv_file="$1" _fv_prefix="$2" _fv_line=""
    [[ -r "${_fv_file}" ]] || return 1
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        if [[ "${_fv_line}" == "${_fv_prefix}"* ]]; then
            local _fv_re='^[^ %]+[ %]+([^ %]*)'
            if [[ "${_fv_line}" =~ ${_fv_re} ]]; then
                printf '%s' "${BASH_REMATCH[1]}"
            fi
            return 0
        fi
    done < "${_fv_file}"
    return 0
}

_fv_sha256_file() {
    local _fv_out=""
    _fv_out="$(sha256sum "$1")" || return 1
    printf '%s' "${_fv_out%% *}"
}

_fv_read_proc_field() {
    local _fv_info="$1" _fv_want="$2" _fv_line="" _fv_rest="" _fv_field=""
    [[ -r "${_fv_info}" ]] || return 0
    while IFS= read -r _fv_line || [[ -n "${_fv_line}" ]]; do
        if [[ "${_fv_line}" == "${_fv_want}"* ]]; then
            _fv_rest="${_fv_line#*:}"
            _fv_rest="${_fv_rest#"${_fv_rest%%[![:space:]]*}"}"
            _fv_field="${_fv_rest%%:*}"
            _fv_field="${_fv_field//$'\r'/}"
            _fv_field="${_fv_field#"${_fv_field%%[![:space:]]*}"}"
            _fv_field="${_fv_field%"${_fv_field##*[![:space:]]}"}"
            printf '%s' "${_fv_field}"
            return 0
        fi
    done < "${_fv_info}"
    return 0
}

_fv_file_contains_ci() {
    local _fv_file="$1" _fv_needle="${2,,}" _fv_chunk=""
    [[ -r "${_fv_file}" ]] || return 1
    while IFS= read -r -d '' _fv_chunk || [[ -n "${_fv_chunk}" ]]; do
        if [[ "${_fv_chunk,,}" == *"${_fv_needle}"* ]]; then
            return 0
        fi
    done < "${_fv_file}"
    return 1
}

_fv_collect_all_tests() {
    local _fv_root="$1" _fv_include_cuda="$2" _fv_filter="src_tests_cpu"
    if [[ "${_fv_include_cuda}" -eq 1 ]]; then
        _fv_filter="src_tests_all"
    fi
    local -a _fv_tests=()
    [[ -d "${_fv_root}/src" ]] && { _fv_walk_files "${_fv_root}/src" "src/" _fv_tests "${_fv_filter}" || return 2; }
    [[ -d "${_fv_root}/tools" ]] && { _fv_walk_files "${_fv_root}/tools" "tools/" _fv_tests "src_tests_cpu" || return 2; }
    _fv_order_array _fv_tests
    local _fv_test
    for _fv_test in "${_fv_tests[@]}"; do
        printf '%s\n' "${_fv_test}"
    done
    return 0
}

cuda_arch_from_gpu_name() {
    local name="$1"
    case "${name}" in
        *Blackwell*|*"RTX PRO 6000"*|*"RTX 50"[0-9][0-9]*|*B100*|*B200*)
            echo "sm_120" ;;
        *"RTX 40"[0-9][0-9]*|*Ada*|*L40*|*L4*)
            echo "sm_89" ;;
        *H100*|*H200*)
            echo "sm_90" ;;
        *A100*)
            echo "sm_80" ;;
        *"RTX 30"[0-9][0-9]*|*A10*|*A40*|*A6000*)
            echo "sm_86" ;;
        *Orin*|*Tegra*)
            echo "sm_87" ;;
    esac
}

cuda_arch_from_pci_id() {
    local pci_id="$1"
    case "${pci_id}" in
        10de:2bb1)
            echo "sm_120" ;;
    esac
}

resolve_local_cuda_arch() {
    local override="" smi_bin="" cap="" major minor
    # 1) Explicit environment override (single-arch CUDA_ARCH or FAST_VERIFY_LOCAL_CUDA_ARCH).
    override="${FAST_VERIFY_LOCAL_CUDA_ARCH:-${CUDA_ARCH:-}}"
    local override_rc=0
    override="${override//$'\r'/ }"
    override="${override//$'\n'/ }"
    set +e
    override="$(printf '%s' "${override}" | xargs 2>/dev/null)"
    override_rc=$?
    set -e
    if [[ "${override_rc}" -ge 2 ]]; then
        echo "FAIL [cuda] xargs normalization of CUDA_ARCH override failed (rc=${override_rc})" >&2
        return 1
    fi
    if [[ "${override_rc}" -ne 0 ]]; then
        override=""
    fi
    if [[ "${override}" =~ ^sm_([0-9]+)a?$ ]]; then
        echo "sm_${BASH_REMATCH[1]}"
        return 0
    fi
    if [[ "${override}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
        echo "sm_${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
        return 0
    fi

    # 2) nvidia-smi (may fail on NVML/driver version mismatch; never sole source).
    if command -v nvidia-smi >/dev/null 2>&1; then
        smi_bin="$(command -v nvidia-smi)"
    elif [[ -x /usr/bin/nvidia-smi ]]; then
        smi_bin="/usr/bin/nvidia-smi"
    fi
    if [[ -n "${smi_bin}" ]]; then
        local cap_rc=0
        set +e
        cap="$("${smi_bin}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1)"
        cap_rc=$?
        set -e
        cap="${cap// /}"
        cap="${cap//$'\r'/}"
        if [[ "${cap_rc}" -ge 2 ]]; then
            cap=""
        fi
        if [[ "${cap}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
            major="${BASH_REMATCH[1]}"
            minor="${BASH_REMATCH[2]}"
            echo "sm_${major}${minor}"
            return 0
        fi
    fi

    # 3) /proc/driver/nvidia/gpus/*/information GPU name + optional sysfs PCI ID.
    # The proc root override is only for isolated self-tests; real hosts use the
    # canonical proc path and also treat /dev/nvidia0 as proof a GPU is present.
    local proc_root="${FAST_VERIFY_NVIDIA_PROC_ROOT:-/proc/driver/nvidia/gpus}"
    local proc_is_real=0
    [[ "${proc_root}" == "/proc/driver/nvidia/gpus" ]] && proc_is_real=1
    local info_files=() info="" model="" bus="" vendor="" device="" pci_id="" arch="" proc_seen=0
    shopt -s nullglob
    info_files=("${proc_root}"/*/information)
    shopt -u nullglob
    if [[ "${#info_files[@]}" -gt 0 ]]; then proc_seen=1; fi
    for info in "${info_files[@]}"; do
        [[ -r "${info}" ]] || continue
        model="$(_fv_read_proc_field "${info}" "Model:")"
        bus="$(_fv_read_proc_field "${info}" "Bus Location:")"
        if [[ -z "${bus}" ]]; then
            bus="${info%/*}"
            bus="${bus##*/}"
        fi
        arch="$(cuda_arch_from_gpu_name "${model}")"
        if [[ -z "${arch}" && -n "${bus}" && -r "/sys/bus/pci/devices/${bus}/vendor" && -r "/sys/bus/pci/devices/${bus}/device" ]]; then
            vendor="$(<"/sys/bus/pci/devices/${bus}/vendor")"
            vendor="${vendor// /}"
            vendor="${vendor//$'\r'/}"
            vendor="${vendor//$'\n'/}"
            device="$(<"/sys/bus/pci/devices/${bus}/device")"
            device="${device// /}"
            device="${device//$'\r'/}"
            device="${device//$'\n'/}"
            pci_id="${vendor#0x}:${device#0x}"
            arch="$(cuda_arch_from_pci_id "${pci_id}")"
        fi
        if [[ -n "${arch}" ]]; then
            echo "${arch}"
            return 0
        fi
    done

    # 4) Jetson/Tegra (real proc tree only).
    if [[ "${proc_is_real}" -eq 1 && -r /proc/device-tree/compatible ]] \
        && _fv_file_contains_ci /proc/device-tree/compatible 'tegra234'; then
        echo "sm_87"
        return 0
    fi

    # 5) Fail closed when a GPU is present but its arch truly cannot be determined.
    if [[ "${proc_seen}" -eq 1 ]]; then
        echo "UNKNOWN_LOCAL_CUDA_ARCH"
        return 0
    fi
    if [[ "${proc_is_real}" -eq 1 && -e /dev/nvidia0 ]]; then
        if [[ -z "${smi_bin}" ]]; then
            echo "MISSING_NVIDIA_SMI"
        else
            echo "UNKNOWN_LOCAL_CUDA_ARCH"
        fi
        return 0
    fi
    return 0
}

resolve_local_cuda_lib_dir() {
    local root="$1" local_arch="" lib_dir lib_path magic="" cuobj="" elf_list=""
    local_arch="$(resolve_local_cuda_arch)"
    if [[ -z "${local_arch}" || "${local_arch}" == "MISSING_NVIDIA_SMI" ]]; then
        return 0
    fi
    lib_dir="${root}/build/lib/${local_arch}"
    lib_path="${lib_dir}/libes_kernels.so"
    if [[ ! -f "${lib_path}" ]]; then
        return 0
    fi
    local od_out=""
    od_out="$(od -An -tx1 -N4 "${lib_path}" 2>/dev/null)" || od_out=""
    magic="${od_out// /}"
    magic="${magic//$'\n'/}"
    if [[ "${magic}" == "7f454c46" ]]; then
        if ! cuobj="$(resolve_cuobjdump_bin)"; then
            echo "FAIL [cuda] local GPU arch=${local_arch} and ELF ${lib_path} present, but cuobjdump not found; refusing to skip ELF arch verification" >&2
            return 1
        fi
        if ! elf_list="$("${cuobj}" --list-elf "${lib_path}" 2>/dev/null)"; then
            echo "FAIL [cuda] cuobjdump --list-elf failed on ${lib_path}" >&2
            return 1
        fi
        local cubin_re="\\.${local_arch}(a)?\\.cubin"
        if [[ ! "${elf_list}" =~ ${cubin_re} ]]; then
            return 0
        fi
    fi
    echo "${lib_dir}"
    return 0
}

local_cuda_kernels_digest() {
    local root="$1" digest="" hash_line=""
    [[ -d "${root}/kernels" ]] || { echo ""; return 0; }
    local -a _fv_kernel_srcs=()
    _fv_walk_files "${root}/kernels" "${root}/kernels/" _fv_kernel_srcs kernels_all || return 1
    _fv_order_array _fv_kernel_srcs
    if [[ "${#_fv_kernel_srcs[@]}" -gt 0 ]]; then
        hash_line="$(printf '%s\0' "${_fv_kernel_srcs[@]}" | xargs -0 -r sha256sum | sha256sum)"
    else
        hash_line="$(sha256sum </dev/null)"
    fi
    digest="${hash_line%% *}"
    if [[ -z "${digest}" || ! "${digest}" =~ ^[0-9a-f]{64}$ ]]; then
        echo ""
        return 0
    fi
    echo "${digest}"
}

local_cuda_lib_newer_sources() {
    local root="$1" lib_path="$2"
    [[ -d "${root}/kernels" && -f "${lib_path}" ]] || return 0
    local -a _fv_all_srcs=()
    _fv_walk_files "${root}/kernels" "${root}/kernels/" _fv_all_srcs kernels_all || return 2
    _fv_order_array _fv_all_srcs
    local _fv_src
    for _fv_src in "${_fv_all_srcs[@]}"; do
        if [[ "${_fv_src}" -nt "${lib_path}" ]]; then
            printf '%s\n' "${_fv_src}"
            return 0
        fi
    done
    return 0
}

# Resolve the build state of the local-arch CUDA kernel library used for LD_PRELOAD.
# Prints "<state>\t<path>\t<sha256>\t<kernels_digest>".
# state = not_applicable | missing | fresh | stale
local_cuda_lib_build_state() {
    local root="$1" lib_dir="${2:-}" local_arch lib_path state="" sha="" digest=""
    digest="$(local_cuda_kernels_digest "${root}")"
    if [[ -z "${lib_dir}" ]]; then
        local_arch="$(resolve_local_cuda_arch)"
        if [[ -z "${local_arch}" || "${local_arch}" == "UNKNOWN_LOCAL_CUDA_ARCH" || "${local_arch}" == "MISSING_NVIDIA_SMI" ]]; then
            printf 'not_applicable|||%s\n' "${digest}"
            return 0
        fi
        lib_dir="${root}/build/lib/${local_arch}"
    fi
    lib_path="${lib_dir}/libes_kernels.so"
    if [[ ! -f "${lib_path}" ]]; then
        printf 'missing|%s||%s\n' "${lib_path}" "${digest}"
        return 0
    fi
    sha="$(_fv_sha256_file "${lib_path}")"
    local newer=""
    newer="$(local_cuda_lib_newer_sources "${root}" "${lib_path}")"
    if [[ -n "${newer}" ]]; then
        state="stale"
    else
        state="fresh"
    fi
    printf '%s|%s|%s|%s\n' "${state}" "${lib_path}" "${sha}" "${digest}"
}

write_verify_receipt() {
    local root="$1" mode="${2:-}" include_cuda="${3:-0}" test_count="${4:-0}" cuda_proofs="${5:-0}" gpu_test_count="${6:-0}" \
        cpu_line_coverage_ok="${7:-0}" cpu_cov_sha="${8:-}" v_cuda_symbol_coverage_ok="${9:-0}" sym_cov_sha="${10:-}" \
        full_coverage_gate_ok="${11:-0}" full_cov_sha="${12:-}" full_coverage_ok="${13:-0}" kernel_spills_ok="${14:-0}" \
        kernel_spills_report_sha="${15:-}" build_ran="${16:-0}" build_rc="${17:-0}" \
        local_cuda_lib_state="${18:-not_applicable}" local_cuda_lib_path="${19:-}" \
        local_cuda_lib_sha="${20:-}" local_cuda_kernels_digest="${21:-}" v_line_coverage_state="${22:-UNMEASURED}" \
        v_line_coverage_pct="${23:-}"
    local rr_script="${root}/scripts/gates/release_integrity/review_receipt_gate.sh"
    if [[ ! -f "${rr_script}" ]]; then
        local default_root="${DEFAULT_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
        if [[ "$(cd "${root}" && pwd)" == "${default_root}" ]]; then
            echo "FAIL [receipt] missing ${rr_script}" >&2
            return 1
        fi
        return 0
    fi
    local tree_hash="" now_epoch="" now_utc="" rdir="${root}/.reviews" rpath tmp_r
    local include_cuda_json="false" cuda_proofs_json="false" full_cov_json="false" kernel_spills_json="false"
    local cpu_cov_json="false" sym_cov_json="false" full_cov_gate_json="false"
    if [[ "${include_cuda}" -eq 1 ]]; then include_cuda_json="true"; fi
    if [[ "${cuda_proofs}" -eq 1 ]]; then cuda_proofs_json="true"; fi
    if [[ "${cpu_line_coverage_ok}" -eq 1 ]]; then cpu_cov_json="true"; fi
    if [[ "${v_cuda_symbol_coverage_ok}" -eq 1 ]]; then sym_cov_json="true"; fi
    if [[ "${full_coverage_gate_ok}" -eq 1 ]]; then full_cov_gate_json="true"; fi
    if [[ "${full_coverage_ok}" -eq 1 ]]; then full_cov_json="true"; fi
    if [[ "${kernel_spills_ok}" -eq 1 ]]; then kernel_spills_json="true"; fi
    if ! [[ "${test_count}" =~ ^[0-9]+$ ]]; then
        echo "FAIL [receipt] invalid test_count='${test_count}'" >&2
        return 1
    fi
    if ! [[ "${gpu_test_count}" =~ ^[0-9]+$ ]]; then
        echo "FAIL [receipt] invalid gpu_test_count='${gpu_test_count}'" >&2
        return 1
    fi
    if [[ "${cpu_cov_json}" == "true" ]] && ! [[ "${cpu_cov_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] cpu_line_coverage_ok=true requires a bound report sha256" >&2
        return 1
    fi
    if [[ "${sym_cov_json}" == "true" ]] && ! [[ "${sym_cov_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] v_cuda_symbol_coverage_ok=true requires a bound report sha256" >&2
        return 1
    fi
    if [[ "${full_cov_gate_json}" == "true" ]] && ! [[ "${full_cov_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] full_coverage_gate_ok=true requires a bound report sha256" >&2
        return 1
    fi
    if [[ "${full_cov_json}" == "true" ]] && \
        { [[ "${cpu_cov_json}" != "true" ]] || [[ "${sym_cov_json}" != "true" ]] || [[ "${full_cov_gate_json}" != "true" ]]; }; then
        echo "FAIL [receipt] full_coverage_ok=true requires executed cpu_line + v_cuda_symbol + full_coverage_gate evidence" >&2
        return 1
    fi
    if [[ "${kernel_spills_json}" == "true" ]] && ! [[ "${kernel_spills_report_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] kernel_spills_ok=true requires a bound report sha256" >&2
        return 1
    fi
    if ! [[ "${build_ran}" =~ ^[01]$ && "${build_rc}" =~ ^[0-9]+$ ]]; then
        echo "FAIL [receipt] invalid build state (build_ran='${build_ran}' build_rc='${build_rc}')" >&2
        return 1
    fi
    case "${local_cuda_lib_state}" in
        not_applicable|missing|fresh|stale) ;;
        *) echo "FAIL [receipt] invalid local_cuda_lib_state='${local_cuda_lib_state}'" >&2; return 1 ;;
    esac
    if [[ "${local_cuda_lib_state}" == "fresh" ]]; then
        [[ -n "${local_cuda_lib_path}" && "${local_cuda_lib_sha}" =~ ^[0-9a-f]{64}$ ]] || {
            echo "FAIL [receipt] local_cuda_lib_state=fresh requires lib path and sha256" >&2
            return 1
        }
    fi
    if [[ -n "${local_cuda_lib_sha}" && ! "${local_cuda_lib_sha}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] invalid local_cuda_lib_sha256='${local_cuda_lib_sha}'" >&2
        return 1
    fi
    if [[ -n "${local_cuda_kernels_digest}" && ! "${local_cuda_kernels_digest}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] invalid local_cuda_kernels_digest='${local_cuda_kernels_digest}'" >&2
        return 1
    fi
    case "${v_line_coverage_state}" in
        measured|UNMEASURED|FAILED) ;;
        *) echo "FAIL [receipt] invalid v_line_coverage_state='${v_line_coverage_state}'" >&2; return 1 ;;
    esac
    if [[ "${v_line_coverage_state}" == "measured" ]]; then
        [[ "${v_line_coverage_pct}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || {
            echo "FAIL [receipt] v_line_coverage_state=measured requires numeric pct" >&2
            return 1
        }
    fi
    local build_ran_json="false" local_cuda_fresh_json="false"
    if [[ "${build_ran}" -eq 1 ]]; then build_ran_json="true"; fi
    if [[ "${local_cuda_lib_state}" == "fresh" ]]; then local_cuda_fresh_json="true"; fi
    if ! tree_hash="$(bash "${rr_script}" --hash --repo "${root}")"; then
        echo "FAIL [receipt] review_receipt_gate.sh --hash failed" >&2
        return 1
    fi
    if [[ ! "${tree_hash}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] invalid source_tree_sha256='${tree_hash}'" >&2
        return 1
    fi
    rpath="${rdir}/latest_verify_receipt.json"
    tmp_r="${rpath}.tmp.$$"
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${rdir}"
    if ! jq -n \
        --arg source_tree_sha256 "${tree_hash}" \
        --arg verdict "GREEN" \
        --arg mode "${mode}" \
        --argjson include_cuda "${include_cuda_json}" \
        --argjson cuda_proofs "${cuda_proofs_json}" \
        --argjson gpu_test_count "${gpu_test_count}" \
        --argjson cpu_line_coverage_ok "${cpu_cov_json}" \
        --arg cpu_line_coverage_report_sha256 "${cpu_cov_sha}" \
        --argjson v_cuda_symbol_coverage_ok "${sym_cov_json}" \
        --arg v_cuda_symbol_coverage_report_sha256 "${sym_cov_sha}" \
        --argjson full_coverage_gate_ok "${full_cov_gate_json}" \
        --arg full_coverage_gate_report_sha256 "${full_cov_sha}" \
        --argjson full_coverage_ok "${full_cov_json}" \
        --argjson kernel_spills_ok "${kernel_spills_json}" \
        --arg kernel_spills_report_sha256 "${kernel_spills_report_sha}" \
        --argjson test_count "${test_count}" \
        --argjson build_ran "${build_ran_json}" \
        --argjson build_rc "${build_rc}" \
        --arg local_cuda_lib_state "${local_cuda_lib_state}" \
        --argjson local_cuda_lib_fresh "${local_cuda_fresh_json}" \
        --arg local_cuda_lib_path "${local_cuda_lib_path}" \
        --arg local_cuda_lib_sha256 "${local_cuda_lib_sha}" \
        --arg local_cuda_kernels_digest "${local_cuda_kernels_digest}" \
        --arg v_line_coverage_state "${v_line_coverage_state}" \
        --arg v_line_coverage_pct "${v_line_coverage_pct}" \
        --argjson compliance_ok true \
        --argjson tests_ok true \
        --argjson timestamp_epoch "${now_epoch}" \
        --arg timestamp_utc "${now_utc}" \
        '{source_tree_sha256:$source_tree_sha256,verdict:$verdict,mode:$mode,include_cuda:$include_cuda,cuda_proofs:$cuda_proofs,gpu_test_count:$gpu_test_count,cpu_line_coverage_ok:$cpu_line_coverage_ok,cpu_line_coverage_report_sha256:$cpu_line_coverage_report_sha256,v_line_coverage_state:$v_line_coverage_state,v_line_coverage_pct:$v_line_coverage_pct,v_cuda_symbol_coverage_ok:$v_cuda_symbol_coverage_ok,v_cuda_symbol_coverage_report_sha256:$v_cuda_symbol_coverage_report_sha256,full_coverage_gate_ok:$full_coverage_gate_ok,full_coverage_gate_report_sha256:$full_coverage_gate_report_sha256,full_coverage_ok:$full_coverage_ok,kernel_spills_ok:$kernel_spills_ok,kernel_spills_report_sha256:$kernel_spills_report_sha256,build_ran:$build_ran,build_rc:$build_rc,local_cuda_lib_state:$local_cuda_lib_state,local_cuda_lib_fresh:$local_cuda_lib_fresh,local_cuda_lib_path:$local_cuda_lib_path,local_cuda_lib_sha256:$local_cuda_lib_sha256,local_cuda_kernels_digest:$local_cuda_kernels_digest,test_count:$test_count,compliance_ok:$compliance_ok,tests_ok:$tests_ok,timestamp_epoch:$timestamp_epoch,timestamp_utc:$timestamp_utc}' \
        > "${tmp_r}"; then
        rm -f "${tmp_r}"
        echo "FAIL [receipt] jq failed writing ${rpath}" >&2
        return 1
    fi
    chmod 644 "${tmp_r}"
    mv -f "${tmp_r}" "${rpath}"
    echo "[receipt] wrote ${rpath} (sha256=${tree_hash:0:12}, mode=${mode}, include_cuda=${include_cuda_json}, cuda_proofs=${cuda_proofs_json}, gpu_test_count=${gpu_test_count}, cpu_line_coverage_ok=${cpu_cov_json}, v_line_coverage_state=${v_line_coverage_state}, v_line_coverage_pct=${v_line_coverage_pct}, v_cuda_symbol_coverage_ok=${sym_cov_json}, full_coverage_gate_ok=${full_cov_gate_json}, full_coverage_ok=${full_cov_json}, kernel_spills_ok=${kernel_spills_json}, build_ran=${build_ran_json}, build_rc=${build_rc}, local_cuda_lib_state=${local_cuda_lib_state}, test_count=${test_count}, utc=${now_utc})"
}

persist_receipt_report() {
    local root="$1" src_file="$2" dst_name="$3" dst_file="" tmp_file="" sha=""
    [[ -s "${src_file}" ]] || { echo "FAIL [receipt] cannot persist empty report: ${src_file}" >&2; return 1; }
    mkdir -p "${root}/.reviews"
    dst_file="${root}/.reviews/${dst_name}"
    tmp_file="${dst_file}.tmp.$$"
    cp -f "${src_file}" "${tmp_file}" || { rm -f "${tmp_file}"; return 1; }
    mv -f "${tmp_file}" "${dst_file}" || { rm -f "${tmp_file}"; return 1; }
    sha="$(_fv_sha256_file "${dst_file}")"
    [[ "${sha}" =~ ^[0-9a-f]{64}$ ]] || { echo "FAIL [receipt] invalid report sha256 for ${dst_name}: '${sha}'" >&2; return 1; }
    printf '%s\n' "${sha}"
}

collect_changed_tests() {
    local root="$1" include_cuda="$2"
    local -a _st_entries=()
    local _st_item=""
    local -A seen=()
    local -a results=()
    local xy="" path="" old_path="" dir="" base="" stem="" matched_direct=0 saw_unmatched_src=0 saw_skipped_gpu=0 is_old_path=0
    local -a check_paths=() check_is_old=()
    record_test() {
        local rel="$1"
        if [[ "${include_cuda}" -eq 0 ]] && is_cuda_test "${rel}"; then
            saw_skipped_gpu=1
            echo "FAIL [tests] matched GPU test ${rel} requires --cuda; refusing silent skip" >&2
            return 0
        fi
        if [[ -z "${seen[${rel}]:-}" ]]; then
            seen["${rel}"]=1
            results+=("${rel}")
        fi
    }
    local _st_raw_f=""
    _st_raw_f="$(mktemp "${TMPDIR:-/tmp}/fv_git_status.XXXXXX")" || return 1
    if ! git -C "${root}" status --porcelain -z -uall > "${_st_raw_f}"; then
        rm -f "${_st_raw_f}"
        echo "FAIL [tests] git status failed in ${root}" >&2
        return 1
    fi
    while IFS= read -r -d '' _st_item; do
        _st_entries+=("${_st_item}")
    done < "${_st_raw_f}"
    rm -f "${_st_raw_f}"
    local si=0 ci=0
    while (( si < ${#_st_entries[@]} )); do
        xy="${_st_entries[${si}]:0:2}"
        path="${_st_entries[${si}]:3}"
        si=$((si + 1))
        check_paths=("${path}")
        check_is_old=(0)
        # Under -z porcelain, renames/copies emit a second NUL-delimited old_path entry.
        if [[ "${xy:0:1}" == "R" || "${xy:0:1}" == "C" ]]; then
            if (( si < ${#_st_entries[@]} )); then
                old_path="${_st_entries[${si}]}"
                si=$((si + 1))
                check_paths+=("${old_path}")
                check_is_old=(0 1)
            fi
        fi
        for ((ci = 0; ci < ${#check_paths[@]}; ci++)); do
            path="${check_paths[${ci}]}"
            is_old_path="${check_is_old[${ci}]}"
            [[ "${path}" == src/*.v || "${path}" == tools/*.v ]] || continue
            if [[ "${is_old_path}" -eq 0 && ! -f "${root}/${path}" ]]; then
                continue
            fi
            if [[ "${path}" == *_test.v ]]; then
                [[ -f "${root}/${path}" ]] || continue
                if [[ "${include_cuda}" -eq 0 ]] && is_cuda_test "${path}"; then
                    saw_skipped_gpu=1
                    echo "FAIL [tests] changed GPU test ${path} requires --cuda; refusing silent skip" >&2
                    continue
                fi
                record_test "${path}"
                continue
            fi
            dir="$(dirname "${path}")"
            base="$(basename "${path}" .v)"
            matched_direct=0
            for stem in "${root}/${dir}/${base}_test.v" "${root}/${dir}/${base}_"*_test.v; do
                [[ -f "${stem}" ]] || continue
                record_test "${stem#"${root}"/}"
                matched_direct=1
            done
            if [[ "${matched_direct}" -eq 0 ]]; then
                if [[ "${dir}" != "src" && "${dir}" != "tools" && -d "${root}/${dir}" ]]; then
                    local _fv_dir_test
                    for _fv_dir_test in "${root}/${dir}"/*_test.v; do
                        [[ -f "${_fv_dir_test}" && ! -L "${_fv_dir_test}" ]] || continue
                        record_test "${_fv_dir_test#"${root}"/}"
                        matched_direct=1
                    done
                fi
                if [[ "${matched_direct}" -eq 0 && "${is_old_path}" -eq 0 && "${path}" == src/*.v ]]; then
                    saw_unmatched_src=1
                    echo "FAIL [tests] changed production module ${path} has no discoverable test suite (looked for ${dir}/${base}_test.v, ${dir}/${base}_*_test.v and package *_test.v)" >&2
                fi
            fi
        done
    done
    if [[ "${saw_skipped_gpu}" -eq 1 ]]; then
        return 4
    fi
    if [[ "${saw_unmatched_src}" -eq 1 ]]; then
        # Fail closed even when other changed tests were discovered: a changed
        # production module with zero mapped tests must never pass --changed.
        if [[ "${#results[@]}" -gt 0 ]]; then
            _fv_print_ordered_unique "${results[@]}"
        fi
        return 3
    fi
    if [[ "${#results[@]}" -gt 0 ]]; then
        _fv_print_ordered_unique "${results[@]}"
    fi
}

collect_all_tests() {
    _fv_collect_all_tests "$@"
}

needs_cuda_lib_rebuild() {
    local root="$1" so_path="$1/bin/libes_kernels.so"
    if [[ ! -f "${so_path}" ]]; then
        return 0
    fi
    if [[ -d "${root}/kernels" ]]; then
        local scan_rc=0
        local -a _fv_newer_cu=()
        if _fv_walk_files "${root}/kernels" "${root}/kernels/" _fv_newer_cu kernels_cu; then
            scan_rc=0
        else
            scan_rc=$?
        fi
        if [[ "${scan_rc}" -ge 2 ]]; then
            echo "FAIL [build] kernels freshness scan failed (rc=${scan_rc})" >&2
            return 2
        fi
        _fv_order_array _fv_newer_cu
        local _fv_cu_src
        for _fv_cu_src in "${_fv_newer_cu[@]}"; do
            if [[ "${_fv_cu_src}" -nt "${so_path}" ]]; then
                return 0
            fi
        done
    fi
    return 1
}

now_ms() {
    local ts=""
    set +e
    ts="$(date +%s%N 2>/dev/null)"
    set -e
    if [[ "${ts}" =~ ^[0-9]{13,}$ ]]; then
        echo $((ts / 1000000))
    else
        echo $(($(date +%s) * 1000))
    fi
}

needs_v_bin_rebuild() {
    local root="$1" bin_path="$1/bin/engine-synthesis"
    if [[ ! -x "${bin_path}" ]]; then
        return 0
    fi
    if [[ ! -f "${root}/bin/libes_kernels.so" ]]; then
        return 0
    fi
    local dep=""
    for dep in "${root}/bin/prod-pcc" "${root}/v.mod" "${root}/build/.vflags" "${root}/web/admin.html" "${root}/web/admin.js"; do
        if [[ -e "${dep}" && "${dep}" -nt "${bin_path}" ]]; then
            return 0
        fi
    done
    local web_sub="" web_found="" web_f=""
    for web_sub in partials css js; do
        if [[ -d "${root}/web/admin/${web_sub}" ]]; then
            if ! web_found="$(find "${root}/web/admin/${web_sub}" -type f | LC_ALL=C sort)"; then
                echo "FAIL [build] web/admin/${web_sub} freshness scan failed" >&2
                return 2
            fi
            if [[ -n "${web_found}" ]]; then
                while IFS= read -r web_f; do
                    if [[ -n "${web_f}" && "${web_f}" -nt "${bin_path}" ]]; then
                        return 0
                    fi
                done <<< "${web_found}"
            fi
        fi
    done
    local pcc_f=""
    for pcc_f in "${root}/tools/prod_pcc"/*.v; do
        if [[ -e "${pcc_f}" && "${pcc_f}" -nt "${bin_path}" ]]; then
            return 0
        fi
    done
    if [[ -d "${root}/src" ]]; then
        local -a src_all=() src_v_nontest=()
        local rc=0
        if _fv_walk_files "${root}/src" "${root}/src/" src_all all_vch; then
            rc=0
        else
            rc=$?
        fi
        if [[ "${rc}" -ge 2 ]]; then
            echo "FAIL [build] src freshness scan failed (rc=${rc})" >&2
            return 2
        fi
        local f=""
        for f in "${src_all[@]}"; do
            case "${f}" in
                *_test.v) continue ;;
            esac
            if [[ "${f}" -nt "${bin_path}" ]]; then
                return 0
            fi
            case "${f}" in
                *.v) src_v_nontest+=("${f#"${root}/"}") ;;
            esac
        done
        if [[ "${#src_v_nontest[@]}" -gt 0 ]]; then
            if [[ ! -f "${root}/build/.v_srcs.sha256" ]]; then
                return 0
            fi
            local live_v_sha="" stored_v_sha=""
            live_v_sha="$(printf '%s\n' "${src_v_nontest[@]}" | LC_ALL=C sort | sha256sum | awk '{print $1}')"
            stored_v_sha="$(<"${root}/build/.v_srcs.sha256")"
            if [[ "${live_v_sha}" != "${stored_v_sha}" ]]; then
                return 0
            fi
        fi
    fi
    if [[ -d "${root}/kernels/cpu" ]]; then
        local -a cpu_f=()
        local rc=0
        if _fv_walk_files "${root}/kernels/cpu" "${root}/kernels/cpu/" cpu_f kernels_all; then
            rc=0
        else
            rc=$?
        fi
        if [[ "${rc}" -ge 2 ]]; then
            echo "FAIL [build] kernels/cpu freshness scan failed (rc=${rc})" >&2
            return 2
        fi
        local f=""
        for f in "${cpu_f[@]}"; do
            if [[ "${f}" -nt "${bin_path}" ]]; then
                return 0
            fi
        done
    fi
    if [[ -d "${root}/kernels/include" ]]; then
        local -a inc_f=()
        local rc=0
        if _fv_walk_files "${root}/kernels/include" "${root}/kernels/include/" inc_f kernels_all; then
            rc=0
        else
            rc=$?
        fi
        if [[ "${rc}" -ge 2 ]]; then
            echo "FAIL [build] kernels/include freshness scan failed (rc=${rc})" >&2
            return 2
        fi
        local f=""
        for f in "${inc_f[@]}"; do
            if [[ "${f}" -nt "${bin_path}" ]]; then
                return 0
            fi
        done
    fi
    if [[ -d "${root}/kernels/cuda" ]]; then
        local ref_h="" ref_rc=0
        local -a ref_hdrs=()
        if mapfile -t ref_hdrs < <(bash -c 'set -o pipefail; grep -rhoE "kernels/cuda/[A-Za-z0-9_./-]+\.(h|cuh)" "$1/src" "$1/kernels/cpu" 2>/dev/null | LC_ALL=C sort -u; rc=$?; [ "$rc" -le 1 ] || exit "$rc"' _ "${root}"); then
            ref_rc=0
        else
            ref_rc=$?
        fi
        if [[ "${ref_rc}" -ge 2 ]]; then
            echo "FAIL [build] referenced CUDA header scan failed (rc=${ref_rc})" >&2
            return 2
        fi
        for ref_h in "${ref_hdrs[@]}"; do
            if [[ -e "${root}/${ref_h}" && "${root}/${ref_h}" -nt "${bin_path}" ]]; then
                return 0
            fi
        done
    fi
    return 1
}

run_cuda_lib_build() {
    local root="$1" jobs="$2"
    echo "[build] CUDA sources newer or missing bin/libes_kernels.so -> make -j${jobs} bin/libes_kernels.so"
    make -C "${root}" -j"${jobs}" bin/libes_kernels.so
}

_fv_check_built_bin_isa_and_rpath() {
    local root="$1"
    local host_arch=""
    host_arch="$(uname -m 2>/dev/null || echo unknown)"
    if [[ "${host_arch}" != "x86_64" ]]; then
        return 0
    fi
    local bin_path="${root}/bin/engine-synthesis"
    local so_path="${root}/bin/libes_kernels.so"
    [[ -f "${bin_path}" ]] || { echo "FAIL [build] absent:bin/engine-synthesis" >&2; return 1; }
    command -v objdump >/dev/null 2>&1 || { echo "FAIL [build] missing:objdump" >&2; return 1; }
    command -v readelf >/dev/null 2>&1 || { echo "FAIL [build] missing:readelf" >&2; return 1; }
    local zmm_out="" zmm_cnt=0 ymm_cnt=0 zmm_sample=""
    zmm_out="$(objdump -d "${bin_path}" 2>&1 | awk '/%zmm/{cnt++; if (cnt<=3){s=$0; gsub(/[ \t]+/, " ", s); sub(/^ /, "", s); sample=(sample==""?s:sample " | " s)}} /%ymm/{ymm++} END{printf "COUNT:%d\nYMM:%d\n", cnt+0, ymm+0; if (sample!="") printf "SAMPLE:%s\n", substr(sample,1,140)}')"
    zmm_cnt="$(awk -F: '/^COUNT:/{print $2; exit}' <<< "${zmm_out}")"
    ymm_cnt="$(awk -F: '/^YMM:/{print $2; exit}' <<< "${zmm_out}")"
    zmm_cnt="${zmm_cnt:-0}"
    ymm_cnt="${ymm_cnt:-0}"
    if (( ymm_cnt <= 0 )); then
        echo "FAIL [build] portable_isa_zmm positive-control AVX2 count=0 (disassembly decoded no %ymm instructions)" >&2
        return 1
    fi
    if (( zmm_cnt > 0 )); then
        zmm_sample="$(awk '/^SAMPLE:/{print substr($0,8); exit}' <<< "${zmm_out}")"
        echo "FAIL [build] portable_isa_zmm count=${zmm_cnt} sample=${zmm_sample}" >&2
        return 1
    fi
    local elf_p="" bad_rp=""
    for elf_p in "${bin_path}" "${so_path}"; do
        [[ -f "${elf_p}" ]] || { echo "FAIL [build] absent:${elf_p} for rpath check" >&2; return 1; }
        bad_rp="$(readelf -d "${elf_p}" | awk -v cur="${root}" '/\(R(UN)?PATH\)/{if (match($0, /\[[^\]]+\]/)) { v=substr($0, RSTART+1, RLENGTH-2); n=split(v, arr, ":"); for (i=1; i<=n; i++) { e=arr[i]; if (e == cur || index(e, cur "/") == 1 || e ~ /\/(build|tmp|home)\// || e ~ /\/Repos\//) print e } }}')"
        if [[ -n "${bad_rp}" ]]; then
            echo "FAIL [build] portable_isa_zmm absolute build-tree RPATH/RUNPATH in ${elf_p}: ${bad_rp}" >&2
            return 1
        fi
    done
    echo "PASS [build] portable_isa_zmm zmm=0 avx2_ymm=${ymm_cnt} rpath=clean"
    return 0
}

run_v_bin_build() {
    local root="$1" jobs="$2"
    echo "[build] No .cu/.cuh newer than bin/libes_kernels.so -> V-only make -j${jobs} bin/engine-synthesis"
    # Run make directly (callers wrap fast_verify in nice/ionice) so Check T matches build-target make cleanly.
    make -C "${root}" -j"${jobs}" JOBS="${jobs}" bin/engine-synthesis || return $?
    _fv_check_built_bin_isa_and_rpath "${root}"
}

run_smart_build() {
    local root="$1" jobs="$2" need_rc=0
    if needs_cuda_lib_rebuild "${root}"; then
        need_rc=0
    else
        need_rc=$?
    fi
    if [[ "${need_rc}" -eq 2 ]]; then
        return 1
    elif [[ "${need_rc}" -eq 0 ]]; then
        run_cuda_lib_build "${root}" "${jobs}"
    else
        run_v_bin_build "${root}" "${jobs}"
    fi
}

_fv_collect_v_bin_build_result() {
    local work_tmp="$1" ff="$2" bpid="$3" cb_ms="$4"
    local v_build_ms=0 ff_origin=""
    if [[ -s "${work_tmp}/build.out" ]]; then
        cat "${work_tmp}/build.out"
    fi
    [[ -f "${ff}" ]] && ff_origin="$(cat "${ff}")"
    build_aborted_by_sibling=0
    build_abort_origin=""
    if [[ -n "${bpid}" ]]; then
        if [[ -f "${work_tmp}/build.rc" ]]; then
            build_rc="$(cat "${work_tmp}/build.rc")"
            [[ "${build_rc}" =~ ^[0-9]+$ ]] || build_rc=1
        elif [[ -n "${ff_origin}" && "${ff_origin}" != "build" ]]; then
            build_rc=1
            build_aborted_by_sibling=1
            build_abort_origin="${ff_origin}"
        else
            build_rc=1
        fi
        if [[ -f "${work_tmp}/build.ms" ]]; then
            v_build_ms="$(cat "${work_tmp}/build.ms")"
            [[ "${v_build_ms}" =~ ^[0-9]+$ ]] || v_build_ms=0
        fi
    elif [[ -n "${ff_origin}" && "${ff_origin}" != "build" ]]; then
        build_rc=1
        build_aborted_by_sibling=1
        build_abort_origin="${ff_origin}"
    else
        build_rc=1
    fi
    build_ms=$((cb_ms + v_build_ms))
    if [[ "${build_aborted_by_sibling}" -eq 1 ]]; then
        pb_mark_blocked "build" "${build_abort_origin}"
    else
        pb_record_stage_ms "build" "${build_ms}" "$([[ "${build_rc}" -eq 0 ]] && echo ok || echo fail)"
    fi
}

_fv_run_v_bin_build_lane() {
    local root="$1" work_tmp="$2" bjobs="$3" ff="$4" max_tot="${5:-$3}"
    local tb0 tb1 brc=0
    set +e
    tb0="$(now_ms)"
    ESV_FV_WORK_TMP="${work_tmp}" ESV_FV_LANE_PID="${BASHPID:-$$}" ESV_FV_MAX_TOTAL="${max_tot}" run_v_bin_build "${root}" "${bjobs}" > "${work_tmp}/build.out" 2>&1
    brc=$?
    tb1="$(now_ms)"
    set -e
    if [[ "${brc}" -eq 0 || ! -f "${ff}" ]]; then
        printf '%d\n' "$((tb1 - tb0))" > "${work_tmp}/build.ms"
        printf '%d\n' "${brc}" > "${work_tmp}/build.rc"
    fi
    if [[ "${brc}" -ne 0 && ! -f "${ff}" ]]; then
        printf 'build\n' > "${ff}"
    fi
    return "${brc}"
}

_fv_handle_watchdog_term() {
    local work_tmp="$1" bmode="$2" pb_done="$3"
    if [[ -n "${work_tmp}" && -f "${work_tmp}/watchdog_timed_out" ]]; then
        _fv_kill_lane_pids "${work_tmp}"
        if [[ "${pb_done}" -eq 0 ]]; then
            local _wd_bms=0 _wd_cbms=0 _wd_cms=0 _wd_tms=0 _wd_brc=1 _wd_cbrc=0 _wd_crc=1
            _wd_bms="$(cat "${work_tmp}/build.ms" 2>/dev/null || echo 0)"
            _wd_cbms="$(cat "${work_tmp}/cuda_build.ms" 2>/dev/null || echo 0)"
            _wd_brc="$(cat "${work_tmp}/build.rc" 2>/dev/null || echo 1)"
            if [[ -f "${work_tmp}/cuda_build.rc" ]]; then
                _wd_cbrc="$(cat "${work_tmp}/cuda_build.rc" 2>/dev/null || echo 1)"
            fi
            _wd_cms="$(cat "${work_tmp}/comp.ms" 2>/dev/null || echo 0)"
            _wd_crc="$(cat "${work_tmp}/comp.rc" 2>/dev/null || echo 1)"
            _wd_tms="$(cat "${work_tmp}/cpu_tests.ms" 2>/dev/null || echo 0)"
            [[ "${_wd_bms}" =~ ^[0-9]+$ ]] || _wd_bms=0
            [[ "${_wd_cbms}" =~ ^[0-9]+$ ]] || _wd_cbms=0
            [[ "${_wd_brc}" =~ ^[0-9]+$ ]] || _wd_brc=1
            [[ "${_wd_cbrc}" =~ ^[0-9]+$ ]] || _wd_cbrc=1
            [[ "${_wd_cms}" =~ ^[0-9]+$ ]] || _wd_cms=0
            [[ "${_wd_crc}" =~ ^[0-9]+$ ]] || _wd_crc=1
            [[ "${_wd_tms}" =~ ^[0-9]+$ ]] || _wd_tms=0
            if [[ -f "${work_tmp}/build.ms" ]]; then
                _wd_bms=$((_wd_cbms + _wd_bms))
                if [[ "${_wd_cbrc}" -ne 0 ]]; then _wd_brc=1; fi
            elif [[ -f "${work_tmp}/cuda_build.ms" ]]; then
                _wd_bms="${_wd_cbms}"
                if [[ "${bmode}" == "v_bin" ]]; then _wd_brc=1; else _wd_brc="${_wd_cbrc}"; fi
            fi
            if (( _wd_bms > 0 )); then pb_record_stage_ms "build" "${_wd_bms}" "$([[ "${_wd_brc}" -eq 0 ]] && echo ok || echo fail)"; fi
            pb_record_stage_ms "compliance" "${_wd_cms}" "$([[ "${_wd_crc}" -eq 0 ]] && echo ok || echo fail)"
            pb_record_stage_ms "tests" "${_wd_tms}" "fail"
            pb_set_defect_origin "budget"
            pb_finish "RED"
            pb_finished=1
        fi
        echo "VERDICT: RED (budget_exceeded watchdog_timeout)" >&2
        exit 1
    fi
    exit 143
}

fv_print_compliance_failure() {
    local comp_out="$1"
    local comp_rc="$2"
    echo "FAIL [compliance] scripts/check_compliance.sh --strict (rc=${comp_rc})" >&2
    if [[ -s "${comp_out}" ]]; then
        local diag_re='^[[:space:]]*(FAIL |\[FAIL\]|- |ERROR:|stage .* status=REGRESSION|PERF_BASELINE_SUMMARY.*"RED"|VERDICT: RED)'
        local diag_lines="" diag_rc=0 diag_n=0 diag_line=""
        diag_lines="$(LC_ALL=C grep -E "${diag_re}" "${comp_out}")" || diag_rc=$?
        if [[ "${diag_rc}" -eq 0 && -n "${diag_lines}" ]]; then
            echo "--- compliance diagnostics (first 40 matching lines) ---" >&2
            while IFS= read -r diag_line; do
                diag_n=$((diag_n + 1))
                if (( diag_n > 40 )); then
                    break
                fi
                printf '%s\n' "${diag_line}" >&2
            done <<< "${diag_lines}"
            echo "--- compliance output tail (last 40 lines) ---" >&2
        elif [[ "${diag_rc}" -ge 2 ]]; then
            echo "WARN [compliance] diagnostic grep failed (rc=${diag_rc}) on ${comp_out}" >&2
        fi
        tail -n 40 "${comp_out}" >&2
    else
        echo "(no compliance output captured; lane aborted before compliance started)" >&2
    fi
}

# shellcheck source=scripts/lib/verify_cov/fast_verify_cuda.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fast_verify_cuda.sh"
# shellcheck source=scripts/lib/verify_cov/fast_verify_lanes.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fast_verify_lanes.sh"
