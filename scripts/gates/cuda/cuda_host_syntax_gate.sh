#!/usr/bin/env bash
# cuda_host_syntax_gate.sh — A2-B7 / A3-#102 host-only CUDA syntax/ABI checker
# using `nvcc --dryrun` to extract the host preprocessor/compile command while
# explicitly skipping cicc, ptxas, fatbinary, nvlink, cuobjdump, and nvdisasm.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../lib/verify_cov/cpu_budget.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh"
# shellcheck source=../../lib/gate_helpers/gate_cache.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"

REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
FILES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --files)
            shift
            while [[ $# -gt 0 && "$1" != --* && "$1" != -h ]]; do
                FILES+=("$1")
                shift
            done ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            echo "Usage: cuda_host_syntax_gate.sh [--repo <path>] [--files <f1> ...] [--self-test]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

resolve_nvcc() {
    if [[ -x /usr/local/cuda-13.5/bin/nvcc ]]; then
        printf '/usr/local/cuda-13.5/bin/nvcc\n'
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        printf '/usr/local/cuda/bin/nvcc\n'
    else
        command -v nvcc 2>/dev/null || return 1
    fi
}

# Extract only the host-side compile command lines from `nvcc --dryrun`,
# skipping device-side stages (cicc, ptxas, fatbinary, nvlink, cuobjdump, nvdisasm).
extract_host_dryrun_cmds() {
    awk '
        /^#\$/ {
            line = $0
            sub(/^#\$[[:space:]]*/, "", line)
            if (line ~ /^(cicc|ptxas|fatbinary|nvlink|cuobjdump|nvdisasm)([[:space:]]|$)/) next
            if (line ~ /[[:space:]](cicc|ptxas|fatbinary|nvlink|cuobjdump|nvdisasm)([[:space:]]|$)/) next
            if (line ~ /(^|[[:space:]])(gcc|g\+\+|cc|c\+\+|clang|clang\+\+|\/usr\/bin\/(gcc|g\+\+|cc|clang))([0-9.-]*)[[:space:]]/ && line ~ /[[:space:]]-c[[:space:]]/) {
                print line
            }
        }
    '
}

check_one_cu() {
    local root="$1" nvcc_bin="$2" cu_rel="$3" work="$4"
    local cu_abs="${root}/${cu_rel}"
    [[ -f "${cu_abs}" ]] || { echo "FAIL [cuda_host_syntax] missing ${cu_abs}" >&2; return 1; }
    local slug="${cu_rel//\//__}"
    local tmp_d="${work}/${slug}"
    mkdir -p "${tmp_d}"

    local dry_out="" dry_rc=0
    set +e
    dry_out="$("${nvcc_bin}" --dryrun -std=c++20 -gencode arch=compute_89,code=sm_89 \
        -I "${root}/kernels/include" -I "${root}/kernels/cuda" \
        -c "${cu_abs}" -o "${tmp_d}/out.o" 2>&1)"
    dry_rc=$?
    set -e
    if [[ "${dry_rc}" -ne 0 ]]; then
        echo "FAIL [cuda_host_syntax:dryrun] ${cu_rel} (rc=${dry_rc})" >&2
        printf '%s\n' "${dry_out}" | head -n 15 >&2
        return 1
    fi

    # Extract host preprocess/compile invocations and explicitly fail if any
    # device-side tool leaked into the filtered command list.
    local host_cmds=""
    host_cmds="$(printf '%s\n' "${dry_out}" | extract_host_dryrun_cmds)"
    if [[ -z "${host_cmds}" ]]; then
        echo "FAIL [cuda_host_syntax:extract] no host compile command extracted for ${cu_rel}" >&2
        return 1
    fi
    if printf '%s\n' "${host_cmds}" | grep -qE '(^|[[:space:]/])(cicc|ptxas|fatbinary|nvlink|cuobjdump|nvdisasm)([[:space:]]|$)'; then
        echo "FAIL [cuda_host_syntax:filter] device stage leaked into host commands for ${cu_rel}" >&2
        return 1
    fi

    # Derive __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, and --gnu_version dynamically
    # from the live nvcc and gcc toolchains (never hardcode versions).
    local nvcc_ver_str="" cu_maj="" cu_min="" gcc_full="" gcc_maj="" gcc_min="" gcc_pat="" gnu_ver=""
    nvcc_ver_str="$("${nvcc_bin}" --version)"
    if [[ "${nvcc_ver_str}" =~ release[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
        cu_maj="${BASH_REMATCH[1]}"
        cu_min="${BASH_REMATCH[2]}"
    else
        echo "FAIL [cuda_host_syntax:version] could not parse nvcc release version" >&2
        return 1
    fi
    gcc_full="$(gcc -dumpfullversion)"
    if [[ "${gcc_full}" =~ ^([0-9]+)\.([0-9]+)(\.([0-9]+))? ]]; then
        gcc_maj="${BASH_REMATCH[1]}"
        gcc_min="${BASH_REMATCH[2]}"
        gcc_pat="${BASH_REMATCH[4]:-0}"
        gnu_ver="$(printf '%d%02d%02d' "${gcc_maj}" "${gcc_min}" "${gcc_pat}")"
    else
        echo "FAIL [cuda_host_syntax:version] could not parse gcc -dumpfullversion '${gcc_full}'" >&2
        return 1
    fi

    # Execute the structured host preprocess (cpp4.ii) + cudafe++ --simt-only split
    # + stubbed host g++ -fsyntax-only step directly instead of eval'ing raw dryrun
    # shell-quoted strings; cicc, ptxas, fatbinary, and nvlink are never invoked.
    local cpp4="${tmp_d}/host.cpp4.ii"
    local fe_cpp="${tmp_d}/host.cudafe1.cpp"
    local fe_stub="${tmp_d}/host.cudafe1.stub.c"
    local mod_id="${tmp_d}/host.module_id"
    local fatbin_stub="${tmp_d}/host.fatbin.c"
    local inc_root=""
    inc_root="$(dirname "$(dirname "${nvcc_bin}")")/targets/x86_64-linux/include"
    if [[ ! -d "${inc_root}" ]]; then
        inc_root="$(dirname "$(dirname "${nvcc_bin}")")/include"
    fi
    local -a inc_flags=("-I${inc_root}" "-I${root}/kernels/include" "-I${root}/kernels/cuda")
    if [[ -d "${inc_root}/cccl" ]]; then
        inc_flags+=("-isystem" "${inc_root}/cccl")
    fi
    local pp_rc=0
    set +e
    esv_run_lowprio timeout --foreground -k 5 30 gcc -std=c++20 -D__CUDA_ARCH_LIST__=890 -E -x c++ \
        -D__CUDACC__ -D__NVCC__ -D__CUDACC_VER_MAJOR__="${cu_maj}" -D__CUDACC_VER_MINOR__="${cu_min}" \
        -D__NVCC_DIAG_PRAGMA_SUPPORT__=1 -D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1 \
        "${inc_flags[@]}" -include "cuda_runtime.h" -m64 "${cu_abs}" -o "${cpp4}" 2> "${tmp_d}/pp.err"
    pp_rc=$?
    set -e
    if [[ "${pp_rc}" -ne 0 ]]; then
        echo "FAIL [cuda_host_syntax:preprocess] ${cu_rel} (rc=${pp_rc})" >&2
        head -n 15 "${tmp_d}/pp.err" >&2
        return 1
    fi
    local fe_bin=""
    fe_bin="$(dirname "${nvcc_bin}")/cudafe++"
    [[ -x "${fe_bin}" ]] || { echo "FAIL [cuda_host_syntax:cudafe++] missing ${fe_bin}" >&2; return 1; }
    local fe_rc=0
    set +e
    (
        cd "${tmp_d}"
        esv_run_lowprio timeout --foreground -k 5 30 "${fe_bin}" --c++20 --static-host-stub \
            --device-hidden-visibility --gnu_version="${gnu_ver}" --display_error_number \
            --orig_src_file_name "${cu_abs}" --orig_src_path_name "${cu_abs}" --allow_managed \
            --m64 --parse_templates --gen_c_file_name "host.cudafe1.cpp" --stub_file_name "host.cudafe1.stub.c" \
            --gen_module_id_file --module_id_file_name "host.module_id" --simt-only "host.cpp4.ii"
    ) 2> "${tmp_d}/fe.err"
    fe_rc=$?
    set -e
    if [[ "${fe_rc}" -ne 0 ]]; then
        echo "FAIL [cuda_host_syntax:cudafe++] ${cu_rel} (rc=${fe_rc})" >&2
        head -n 15 "${tmp_d}/fe.err" >&2
        return 1
    fi
    : > "${fatbin_stub}"
    : > "${fe_stub}"
    local syn_rc=0
    set +e
    (
        cd "${tmp_d}"
        esv_run_lowprio timeout --foreground -k 5 30 g++ -std=c++20 -D__CUDA_ARCH_LIST__=890 \
            -fsyntax-only -x c++ -Wno-psabi "${inc_flags[@]}" -I"${tmp_d}" -m64 "host.cudafe1.cpp"
    ) 2> "${tmp_d}/syn.err"
    syn_rc=$?
    set -e
    if [[ "${syn_rc}" -ne 0 ]]; then
        echo "FAIL [cuda_host_syntax:syntax] ${cu_rel} (rc=${syn_rc})" >&2
        head -n 15 "${tmp_d}/syn.err" >&2
        return 1
    fi
    return 0
}

_TMP_CLEAN_DIR=""
trap 'if [[ -n "${_TMP_CLEAN_DIR}" && -d "${_TMP_CLEAN_DIR}" ]]; then rm -rf "${_TMP_CLEAN_DIR}"; fi' EXIT

run_gate() {
    local root="$1"
    local nvcc_bin=""
    nvcc_bin="$(resolve_nvcc)" || { echo "FAIL [cuda_host_syntax] nvcc not found" >&2; return 1; }
    command -v g++ >/dev/null 2>&1 || { echo "FAIL [cuda_host_syntax] g++ not found" >&2; return 1; }

    local -a targets=()
    if [[ "${#FILES[@]}" -gt 0 ]]; then
        targets=("${FILES[@]}")
    elif [[ -d "${root}/kernels/cuda" ]]; then
        local f=""
        while IFS= read -r -d '' f; do
            targets+=("${f#"${root}/"}")
        done < <(find "${root}/kernels/cuda" -type f -name '*.cu' -print0 | LC_ALL=C sort -z)
    fi
    if [[ "${#targets[@]}" -eq 0 ]]; then
        echo "FAIL [cuda_host_syntax] zero .cu targets found in ${root}" >&2
        return 1
    fi

    _TMP_CLEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_cu_host_syn.XXXXXX")"
    local work="${_TMP_CLEAN_DIR}"

    local max_jobs="" active=0 failed=0 checked=0 cached=0
    max_jobs="$(esv_max_cpu_jobs)"
    local -a pids=() t_names=()
    local cu="" h=""
    for cu in "${targets[@]}"; do
        h=""
        if [[ -f "${root}/${cu}" ]]; then
            local h_rc=0
            h="$(gate_cache_emit_c_include_closure_nul "${root}" "${cu}" | gate_cache_hash_nul_stdin "${root}" "cu_host_syn_v1:${cu}")" || h_rc=$?
            if [[ "${h_rc}" -ne 0 || -z "${h}" ]]; then
                echo "WARN [cuda_host_syntax]: cache hash failed for ${cu} (rc=${h_rc}); checking uncached" >&2
                h=""
            fi
        fi
        if [[ -n "${h}" ]] && gate_cache_try_hit "${root}" "cu_host_syn" "${h}"; then
            cached=$((cached + 1))
            continue
        fi
        while (( active >= max_jobs )); do
            wait -n || failed=1
            active=$((active - 1))
        done
        (
            local rc=0
            check_one_cu "${root}" "${nvcc_bin}" "${cu}" "${work}" || rc=$?
            if [[ "${rc}" -eq 0 && -n "${h}" ]]; then
                local ok_f="${work}/ok_${cu//\//__}"
                printf 'PASS %s\n' "${cu}" > "${ok_f}"
                gate_cache_store "${root}" "cu_host_syn" "${h}" "${ok_f}"
            fi
            exit "${rc}"
        ) &
        pids+=("$!")
        t_names+=("${cu}")
        active=$((active + 1))
        checked=$((checked + 1))
    done
    local i=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[${i}]}"; then
            failed=1
        fi
    done
    if [[ "${failed}" -ne 0 ]]; then
        echo "VERDICT: RED" >&2
        return 1
    fi
    echo "PASS [cuda_host_syntax] targets=${#targets[@]} checked=${checked} cached=${cached}"
    return 0
}

run_self_test() {
    local nvcc_bin=""
    nvcc_bin="$(resolve_nvcc)" || { echo "SELF-TEST FAIL: nvcc not found" >&2; exit 1; }
    _TMP_CLEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_cu_host_syn_st.XXXXXX")"
    local td="${_TMP_CLEAN_DIR}"

    # Verify dryrun extractor skips cicc/ptxas/fatbinary/nvlink/cuobjdump/nvdisasm.
    local mock_dry=""
    mock_dry="$(printf '%s\n' \
        '#$ gcc -std=c++20 -c foo.cpp -o foo.o' \
        '#$ cicc --arch=sm_89 foo.cpp' \
        '#$ ptxas -arch=sm_89 foo.ptx -o foo.cubin' \
        '#$ fatbinary --create=foo.fatbin' \
        '#$ nvlink foo.cubin -o out.cubin' \
        '#$ cuobjdump foo.o' \
        '#$ nvdisasm foo.cubin' \
        | extract_host_dryrun_cmds)"
    if [[ "${mock_dry}" != *"gcc -std=c++20 -c foo.cpp -o foo.o"* ]] || printf '%s\n' "${mock_dry}" | grep -qE 'cicc|ptxas|fatbinary|nvlink|cuobjdump|nvdisasm'; then
        echo "SELF-TEST FAIL: dryrun extractor failed to filter device stages: ${mock_dry}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [dryrun-filter]: skipped cicc/ptxas/fatbinary/nvlink/cuobjdump/nvdisasm"

    local pos="${td}/pos" sab="${td}/sab"
    mkdir -p "${pos}/kernels/cuda" "${pos}/kernels/include" "${sab}/kernels/cuda" "${sab}/kernels/include"
    printf '__global__ void k_ok(int *x) { x[0] = 1; }\nint host_ok(void) { return 42; }\n' > "${pos}/kernels/cuda/ok.cu"
    FILES=("kernels/cuda/ok.cu")
    run_gate "${pos}" >/dev/null || { echo "SELF-TEST FAIL: positive clean .cu failed" >&2; exit 1; }
    echo "SELF-TEST PASS [positive]: clean .cu GREEN"

    printf '__global__ void k_bad(int *x) { x[0] = 1; }\nint host_bad(void) { return missing_undeclared_sym; }\n' > "${sab}/kernels/cuda/bad.cu"
    FILES=("kernels/cuda/bad.cu")
    if run_gate "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: host syntax error sabotage did not fail RED" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-host-syntax]: rejected RED"
    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi
run_gate "${REPO_ROOT}"
