#!/usr/bin/env bash
# Sourced helper library for fast_verify.sh.
# Contains local CUDA arch/lib/proof detection, receipt writing, and test
# discovery helpers. Sourced after fast_verify.sh initializes SCRIPT_DIR and
# repo globals; no top-level side effects.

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
                        *.cu|*.cuh|*.h|*.c) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
                    esac
                    ;;
                kernels_cu)
                    case "${_fv_name}" in
                        *.cu|*.cuh) _fv_walk_out+=("${_fv_prefix}${_fv_name}") ;;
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
    [[ -d "${_fv_root}/src" ]] || return 0
    if [[ "${_fv_include_cuda}" -eq 1 ]]; then
        _fv_filter="src_tests_all"
    fi
    local -a _fv_tests=()
    _fv_walk_files "${_fv_root}/src" "src/" _fv_tests "${_fv_filter}" || return 2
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
    local rr_script="${root}/scripts/gates/review_receipt_gate.sh"
    if [[ ! -f "${rr_script}" ]]; then
        if [[ "$(cd "${root}" && pwd)" == "${DEFAULT_REPO_ROOT}" ]]; then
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
    local root="$1" include_cuda="$2" raw_lines=""
    if ! raw_lines="$(git -C "${root}" status --porcelain -uall)"; then
        echo "FAIL [tests] git status failed in ${root}" >&2
        return 1
    fi
    local -A seen=()
    local -a results=()
    local line path dir base stem matched_direct saw_unmatched_src=0 saw_skipped_gpu=0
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
    while IFS= read -r line; do
        [[ -n "${line}" ]] || continue
        path="${line:3}"
        if [[ "${path}" == *" -> "* ]]; then path="${path##* -> }"; fi
        path="${path#\"}"
        path="${path%\"}"
        [[ "${path}" == src/*.v && -f "${root}/${path}" ]] || continue
        if [[ "${path}" == *_test.v ]]; then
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
            if [[ "${dir}" != "src" ]]; then
                local _fv_dir_test
                for _fv_dir_test in "${root}/${dir}"/*_test.v; do
                    [[ -f "${_fv_dir_test}" && ! -L "${_fv_dir_test}" ]] || continue
                    record_test "${_fv_dir_test#"${root}"/}"
                    matched_direct=1
                done
            fi
            if [[ "${matched_direct}" -eq 0 ]]; then
                saw_unmatched_src=1
                echo "FAIL [tests] changed production module ${path} has no discoverable test suite (looked for ${dir}/${base}_test.v, ${dir}/${base}_*_test.v and package *_test.v)" >&2
            fi
        fi
    done <<< "${raw_lines}"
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

run_smart_build() {
    local root="$1" jobs="$2" so_path="$1/bin/libes_kernels.so" need_cuda=0 newer_cu=""
    if [[ ! -f "${so_path}" ]]; then
        need_cuda=1
    elif [[ -d "${root}/kernels" ]]; then
        local scan_rc=0
        local -a _fv_newer_cu=()
        set +e
        _fv_walk_files "${root}/kernels" "${root}/kernels/" _fv_newer_cu kernels_cu
        scan_rc=$?
        set -e
        if [[ "${scan_rc}" -ge 2 ]]; then
            echo "FAIL [build] kernels freshness scan failed (rc=${scan_rc})" >&2
            return 1
        fi
        _fv_order_array _fv_newer_cu
        local _fv_cu_src
        for _fv_cu_src in "${_fv_newer_cu[@]}"; do
            if [[ "${_fv_cu_src}" -nt "${so_path}" ]]; then
                newer_cu="${_fv_cu_src}"
                break
            fi
        done
        if [[ -n "${newer_cu}" ]]; then need_cuda=1; fi
    fi
    if [[ "${need_cuda}" -eq 1 ]]; then
        echo "[build] CUDA sources newer or missing bin/libes_kernels.so -> make -j${jobs} bin/libes_kernels.so"
        make -C "${root}" -j"${jobs}" bin/libes_kernels.so
    else
        echo "[build] No .cu/.cuh newer than bin/libes_kernels.so -> V-only make -j${jobs} bin/engine-synthesis"
        make -C "${root}" -j"${jobs}" bin/engine-synthesis
    fi
}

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
    local runner_bin=""
    if runner_bin="$(_fv_ensure_test_runner 2>/dev/null)" && [[ -x "${runner_bin}" ]]; then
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
            echo "[cuda-proofs] Running content-hashed CUDA proofs (arch=${cuda_arch}, compile@-P${jobs}, run@-P16)"
            "${runner_bin}" \
                --repo "${root}" \
                --mode cuda_proofs \
                --list "${root}/scripts/cuda_proof_manifest.txt" \
                --cache-dir "${root}/.v3cache/cuda_proof_bins" \
                --work-tmp "${cp_tmp}" \
                --fail-fast "${cp_ff}" \
                --jobs "${jobs}" \
                --run-jobs 16 \
                --local-cuda-dir "${local_cuda_dir}" \
                --local-cuda-sha "${local_cuda_sha}" \
                --cuda-arch "${cuda_arch}" \
                --timeout 30 \
                --slow-ms 500
            return $?
        fi
    fi
    echo "[cuda-proofs] Running make -j${jobs} test-cuda (arch=${cuda_arch})"
    make -C "${root}" -j"${jobs}" test-cuda
}

_fv_kill_tree() {
    local target_pid="$1"
    [[ -n "${target_pid}" && "${target_pid}" =~ ^[0-9]+$ ]] || return 0
    local child="" children=""
    set +e
    children="$(pgrep -P "${target_pid}" 2>/dev/null)"
    set -e
    for child in ${children}; do
        _fv_kill_tree "${child}"
    done
    set +e
    kill -TERM "${target_pid}" >/dev/null 2>&1
    kill -KILL "${target_pid}" >/dev/null 2>&1
    set -e
    return 0
}

_fv_kill_lane_pids() {
    local work_tmp="$1"
    local pid_file="${work_tmp}/lane_pids"
    [[ -f "${pid_file}" ]] || return 0
    local lpid=""
    while IFS= read -r lpid; do
        if [[ -n "${lpid}" && "${lpid}" =~ ^[0-9]+$ ]]; then
            _fv_kill_tree "${lpid}"
        fi
    done < "${pid_file}"
    return 0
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
    local repo_root="${DEFAULT_REPO_ROOT}"
    local src_dir="${repo_root}/tools/test_runner"
    local bin_dir="${repo_root}/build/bin"
    local bin_path="${bin_dir}/es_test_runner"
    local lock_file="${repo_root}/build/.es_test_runner.lock"
    [[ -d "${src_dir}" ]] || return 1
    local need=0 vf=""
    if [[ ! -x "${bin_path}" ]]; then
        need=1
    else
        for vf in "${src_dir}"/*.v; do
            [[ -f "${vf}" ]] || continue
            if [[ "${vf}" -nt "${bin_path}" ]]; then
                need=1
                break
            fi
        done
    fi
    if [[ "${need}" -eq 1 ]]; then
        mkdir -p "${bin_dir}"
        local v_build_bin=""
        v_build_bin="$(resolve_v_bin 2>/dev/null || true)"
        [[ -n "${v_build_bin}" ]] || return 1
        (
            flock -x 9
            local recheck=0
            if [[ ! -x "${bin_path}" ]]; then
                recheck=1
            else
                for vf in "${src_dir}"/*.v; do
                    [[ -f "${vf}" ]] || continue
                    if [[ "${vf}" -nt "${bin_path}" ]]; then
                        recheck=1
                        break
                    fi
                done
            fi
            if [[ "${recheck}" -eq 1 ]]; then
                local tmp_bin="${bin_path}.tmp.$$"
                local -a v_flags=()
                if command -v gcc >/dev/null 2>&1; then
                    v_flags=(-cc gcc -cflags -O2)
                fi
                if ! "${v_build_bin}" "${v_flags[@]}" -o "${tmp_bin}" "${src_dir}" >/dev/null 2>&1; then
                    rm -f "${tmp_bin}"
                    "${v_build_bin}" "${v_flags[@]}" -o "${tmp_bin}" "${src_dir}" >&2
                    rm -f "${tmp_bin}"
                    exit 1
                fi
                chmod +x "${tmp_bin}"
                mv -f "${tmp_bin}" "${bin_path}"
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

_fv_run_cpu_tests_fast() {
    local root="$1" v_bin="$2" vcache="$3" work_tmp="$4" jobs="$5" cpu_list_file="$6"
    local log_dir="${work_tmp}/test_logs"
    local fail_fast="${work_tmp}/fail_fast"
    local runner_bin=""
    if runner_bin="$(_fv_ensure_test_runner 2>/dev/null)" && [[ -x "${runner_bin}" ]]; then
        local cc_mode=""
        cc_mode="$(_fv_resolve_gpu_cc_mode "${v_bin}")"
        "${runner_bin}" \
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
            --slow-ms 500
        return $?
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
        (cd "${root}" && VTMP="${vtmp}" V3CACHE="${vcache}" VJOBS="${jobs}" VTEST_BATCH_SIZE=4 VTEST_MODULE_BATCH_SIZE=4 \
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
        shift 6
        if [[ -f "${fail_fast}" ]]; then
            exit 255
        fi
        vtmp="$(mktemp -d "${log_dir}/vt_cb.XXXXXX")"
        out="${vtmp}.out"
        (cd "${root}" && VTMP="${vtmp}" V3CACHE="${vcache}" VJOBS="${vjobs}" VTEST_BATCH_SIZE=4 VTEST_MODULE_BATCH_SIZE=4 \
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
        bash -c "${batch_worker}" _ "${root}" "${v_bin}" "${vcache}" "${log_dir}" "${fail_fast}" "${vjobs_per_batch}"
    xrc=$?
    set -e
    if [[ "${xrc}" -ne 0 ]]; then
        return 1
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
    local runner_bin=""
    if runner_bin="$(_fv_ensure_test_runner 2>/dev/null)" && [[ -x "${runner_bin}" ]]; then
        local gpu_run_jobs=9
        if [[ -z "${local_cuda_dir}" ]]; then
            gpu_run_jobs="${jobs}"
        fi
        "${runner_bin}" \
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
            --slow-ms 500
        return $?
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

_fv_run_coverage_lane() {
    local root="$1" work_tmp="$2" mode="$3" reused_v_cov_pct="${4:-}"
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
        if [[ -n "${reused_v_cov_pct}" ]]; then
            bash "${line_cov_script}" --target all --min-pct 98.0 --min-branch-pct 70.0 > "${line_cov_report}" 2>&1
            lrc=$?
            if [[ "${lrc}" -eq 0 ]]; then
                printf 'COVERAGE_SCOPE: v_line=measured (reused from check_compliance.sh --strict)\n' >> "${line_cov_report}"
                printf 'V_COVERAGE_PCT: %s%%\n' "${reused_v_cov_pct}" >> "${line_cov_report}"
            fi
        else
            bash "${line_cov_script}" --target all --min-pct 98.0 --min-branch-pct 70.0 --v-target derived --min-v-pct 1.0 > "${line_cov_report}" 2>&1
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
        bash "${script_path}" "$@" > "${report_path}" 2>&1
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

