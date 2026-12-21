#!/usr/bin/env bash
# check_gpu_contracts.sh — Dispatcher for static GPU contract gates (1-26).
# Sources domain modules under scripts/gates/ (1-16, 17-24, 25, and 26) and preserves
# CLI flags, output format, and exit codes.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GATES_DIR="${SCRIPT_DIR}/gates"

for _gate_mod in \
    common.sh \
    dflash_gates.sh \
    pdl_gates.sh \
    cuda_coverage_gates.sh \
    nemochonk_wiring_gates.sh \
    hygiene_layout_gates.sh \
    runtime_safety_gates.sh \
    diffusion_parity_gates.sh \
    solution_hardening_gates.sh \
    self_test.sh \
    runtime_safety_self_test.sh; do
    if [[ ! -f "${GATES_DIR}/${_gate_mod}" ]]; then
        echo "ERROR: missing gate module ${GATES_DIR}/${_gate_mod}" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${GATES_DIR}/${_gate_mod}"
done
unset _gate_mod

trap 'es_gates_cleanup_tmp' EXIT

SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            es_gates_print_usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

eval "$(echo "_orig_check_gate_14_zero_stubs()"; declare -f check_gate_14_zero_stubs | tail -n +2)"
eval "$(echo "_orig_check_gate_26b_security_and_parsers()"; declare -f check_gate_26b_security_and_parsers | tail -n +2)"

check_gate_14_zero_stubs() {
    local root="$1"
    local jobs
    jobs="$(nproc 2>/dev/null || echo 8)"
    local files=()
    local d f
    for d in "${root}/kernels/cuda" "${root}/src"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] && files+=("${f}")
        done < <(find "${d}" -type d \( -name tests -o -name third_party -o -name vendor -o -name .git \) -prune -o \
            -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) \
            ! -name '*_test.v' ! -name '*_test.cu' ! -name '*_test.cuh' ! -name 'test_*' -print | sort)
    done
    local total_files="${#files[@]}"
    if [[ "${total_files}" -eq 0 ]]; then
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): 0 production files scanned under ${root}" >&2
        return 1
    fi
    local hits_list=""
    hits_list="$(printf '%s\0' "${files[@]}" | xargs -0 -P "${jobs}" -n 64 sh -c '
        pat="todo|fixme|hack|stub|notimplementedexception|not[ _-]+implemented|unimplemented"
        grep -liE -- "$pat" "$@" || {
            rc=$?
            [ "$rc" -eq 1 ] && exit 0
            exit 255
        }
    ' _ | sort -u)" || {
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): parallel pre-filter failed" >&2
        return 1
    }
    if [[ -z "${hits_list}" ]]; then
        return 0
    fi
    local tmp_root
    tmp_root="$(mktemp -d)"
    es_gates_register_tmp "${tmp_root}"
    local rel
    while IFS= read -r f; do
        [[ -n "${f}" ]] || continue
        rel="${f#"${root}/"}"
        mkdir -p "${tmp_root}/$(dirname "${rel}")"
        cp -p "${f}" "${tmp_root}/${rel}"
    done <<< "${hits_list}"
    local err_out=""
    local rc=0
    err_out="$(_orig_check_gate_14_zero_stubs "${tmp_root}" 2>&1)" || rc=$?
    rm -rf "${tmp_root}"
    if [[ "${rc}" -ne 0 ]]; then
        printf '%s\n' "${err_out}" | awk -v tot="${total_files}" '
            /Gate 14 \(Zero stubs\/placeholders: [0-9]+ hit\(s\) in [0-9]+ files\)/ {
                sub(/in [0-9]+ files/, "in " tot " files")
            }
            { print }
        ' >&2
        return "${rc}"
    fi
    return 0
}

check_gate_26b_security_and_parsers() {
    local root="$1"
    local srv_dir="${root}/src/server"
    if [[ ! -d "${srv_dir}" ]]; then
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    fi
    local jobs
    jobs="$(nproc 2>/dev/null || echo 8)"
    local srv_files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && srv_files+=("${f}")
    done < <(find "${srv_dir}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort)
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    fi
    local srv_hits=""
    srv_hits="$(printf '%s\0' "${srv_files[@]}" | xargs -0 -P "${jobs}" -n 64 sh -c '
        grep -lE -- "reset_for_test|is_localhost_name" "$@" || {
            rc=$?
            [ "$rc" -eq 1 ] && exit 0
            exit 255
        }
    ' _)" || {
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    }
    if [[ -n "${srv_hits}" ]]; then
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    fi
    local tmp_root
    tmp_root="$(mktemp -d)"
    es_gates_register_tmp "${tmp_root}"
    mkdir -p "${tmp_root}/src/server"
    : > "${tmp_root}/src/server/clean.v"
    if [[ -f "${root}/src/tokenizer/bpe_chat.v" ]]; then
        mkdir -p "${tmp_root}/src/tokenizer"
        cp -p "${root}/src/tokenizer/bpe_chat.v" "${tmp_root}/src/tokenizer/bpe_chat.v"
    fi
    if [[ -f "${root}/src/weight_reader/safetensors.v" ]]; then
        mkdir -p "${tmp_root}/src/weight_reader"
        cp -p "${root}/src/weight_reader/safetensors.v" "${tmp_root}/src/weight_reader/safetensors.v"
    fi
    local err_out=""
    local rc=0
    err_out="$(_orig_check_gate_26b_security_and_parsers "${tmp_root}" 2>&1)" || rc=$?
    rm -rf "${tmp_root}"
    if [[ "${rc}" -ne 0 ]]; then
        printf '%s\n' "${err_out//"${tmp_root}"/"${root}"}" >&2
        return "${rc}"
    fi
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    run_runtime_safety_self_tests
    run_solution_hardening_self_tests
    exit $?
fi

echo "=== check_gpu_contracts.sh ==="
echo "Repo: ${REPO_ROOT}"
_par_tmp="$(mktemp -d)"
es_gates_register_tmp "${_par_tmp}"
_run_par_gate() {
    local idx="$1"
    shift
    (
        set +e
        "$@" >"${_par_tmp}/${idx}.out" 2>"${_par_tmp}/${idx}.err"
        printf '%d\n' "$?" >"${_par_tmp}/${idx}.rc"
        exit 0
    ) &
}
_run_par_gate 0 run_all_gates "${REPO_ROOT}"
_run_par_gate 1 run_runtime_safety_gates "${REPO_ROOT}"
_run_par_gate 2 check_gate_25_diffusion_parity "${REPO_ROOT}"
_run_par_gate 3 check_gate_26a_cuda_isa_and_safety "${REPO_ROOT}"
_run_par_gate 4 check_gate_26b_security_and_parsers "${REPO_ROOT}"
_run_par_gate 5 check_gate_26c_no_synthetic_fallback_or_stubs "${REPO_ROOT}"
_run_par_gate 6 check_gate_26d_perf_and_concurrency "${REPO_ROOT}"
wait

total_rc=0
for _idx in 0 1 2; do
    if [[ -s "${_par_tmp}/${_idx}.out" ]]; then cat "${_par_tmp}/${_idx}.out"; fi
    if [[ -s "${_par_tmp}/${_idx}.err" ]]; then cat "${_par_tmp}/${_idx}.err" >&2; fi
    if [[ "$(cat "${_par_tmp}/${_idx}.rc" 2>/dev/null || echo 1)" -ne 0 ]]; then
        total_rc=1
    fi
done
_g26_rc=0
for _idx in 3 4 5 6; do
    if [[ -s "${_par_tmp}/${_idx}.out" ]]; then cat "${_par_tmp}/${_idx}.out"; fi
    if [[ -s "${_par_tmp}/${_idx}.err" ]]; then cat "${_par_tmp}/${_idx}.err" >&2; fi
    if [[ "$(cat "${_par_tmp}/${_idx}.rc" 2>/dev/null || echo 1)" -ne 0 ]]; then
        _g26_rc=1
    fi
done
if [[ "${_g26_rc}" -eq 0 ]]; then
    echo "  [PASS] Gate 26: Solution hardening (CUDA ISA/occupancy, security/SSRF/injection/traversal, no synthetic fallback/swallowed errors/media stubs, REV-PERF-1..3 perf/concurrency)"
else
    total_rc=1
fi
if [[ "${total_rc}" -eq 0 ]]; then
    echo "VERDICT: GREEN (all 26 GPU contract gates passed)"
    exit 0
else
    echo "VERDICT: RED (GPU contract violations detected)" >&2
    exit 1
fi
