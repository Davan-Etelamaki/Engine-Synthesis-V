#!/usr/bin/env bash
# ccache_cuda_canary.sh — A2-B5 CUDA nvcc host/device invalidation canary:
#   1) Verifies Makefile never wraps $(NVCC) in $(CCACHE) (ccache 4.9.1 + nvcc 13.5
#      serves stale host objects when editing strictly inside #ifndef __CUDA_ARCH__).
#   2) Verifies direct nvcc (matching Makefile) emits updated 0x63 (not stale 0xb)
#      after editing strictly inside #ifndef __CUDA_ARCH__ ... #endif.
#   3) --self-test also runs sabotage arms proving both the Makefile guard and the
#      #ifndef __CUDA_ARCH__ objdump check fail RED when ccache wraps nvcc.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../lib/verify_cov/cpu_budget.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh"

SELF_TEST=0
FORCE_CCACHE=0
MAKEFILE_PATH="${DEFAULT_REPO_ROOT}/Makefile"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test)
            SELF_TEST=1
            shift ;;
        --with-ccache)
            FORCE_CCACHE=1
            shift ;;
        --makefile)
            [[ $# -ge 2 ]] || { echo "FATAL: --makefile requires a path" >&2; exit 2; }
            MAKEFILE_PATH="$2"
            shift 2 ;;
        -h|--help)
            echo "Usage: ccache_cuda_canary.sh [--self-test] [--with-ccache] [--makefile PATH]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

_TMP_CLEAN_DIRS=()
cleanup_tmps() {
    local d=""
    for d in "${_TMP_CLEAN_DIRS[@]}"; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
}
trap cleanup_tmps EXIT

resolve_nvcc() {
    if [[ -x /usr/local/cuda-13.5/bin/nvcc ]]; then
        printf '%s\n' "/usr/local/cuda-13.5/bin/nvcc"
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        printf '%s\n' "/usr/local/cuda/bin/nvcc"
    else
        command -v nvcc 2>/dev/null || return 1
    fi
}

ccache_hits_count() {
    local cdir="$1"
    CCACHE_DIR="${cdir}" ccache --print-stats 2>/dev/null | awk -F'\t' '$1 == "direct_cache_hit" || $1 == "preprocessed_cache_hit" || $1 == "cache_hit_direct" || $1 == "cache_hit_preprocessed" { s += $2 } END { print s + 0 }'
}

check_makefile_nvcc_no_ccache() {
    local mf="$1"
    [[ -f "${mf}" ]] || { echo "FAIL [ccache_cuda_canary]: missing Makefile: ${mf}" >&2; return 1; }
    local hits="" awk_rc=0
    set +e
    hits="$(awk '
        /^[[:space:]]*#/ { next }
        /\$\(CCACHE\)[[:space:]]+\$\(NVCC\)/ || /(^|[^[:alnum:]_])ccache[[:space:]]+(\$\(NVCC\)|nvcc([^[:alnum:]_]|$))/ {
            printf "%d:%s\n", NR, $0
            found = 1
        }
        END { exit(found ? 0 : 1) }
    ' "${mf}")"
    awk_rc=$?
    set -e
    if [[ "${awk_rc}" -eq 0 ]]; then
        echo "FAIL [ccache_cuda_canary]: Makefile wraps nvcc with ccache (stale #ifndef __CUDA_ARCH__ hazard):" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    elif [[ "${awk_rc}" -ge 2 ]]; then
        echo "FAIL [ccache_cuda_canary]: awk error (rc=${awk_rc}) scanning ${mf}" >&2
        return 1
    fi
    echo "PASS [ccache_cuda_canary] makefile_nvcc_no_ccache=ok (${mf})"
    return 0
}

extract_host_insn() {
    local obj="$1"
    objdump -d "${obj}" | awk '/<_Z13canary_host_1v>:/ { f=1; next } f && /mov/ { print; exit }'
}

run_ifndef_canary() {
    local use_ccache="${1:-0}"
    local nvcc_bin=""
    nvcc_bin="$(resolve_nvcc)" || { echo "FAIL [ccache_cuda_canary]: nvcc not found" >&2; return 1; }
    [[ -x "${nvcc_bin}" ]] || { echo "FAIL [ccache_cuda_canary]: nvcc not executable: ${nvcc_bin}" >&2; return 1; }
    command -v objdump >/dev/null 2>&1 || { echo "FAIL [ccache_cuda_canary]: objdump not found" >&2; return 1; }
    if [[ "${use_ccache}" -eq 1 ]]; then
        command -v ccache >/dev/null 2>&1 || { echo "FAIL [ccache_cuda_canary]: ccache not found" >&2; return 1; }
    fi

    (
        local td=""
        td="$(mktemp -d "${TMPDIR:-/tmp}/es_ccache_canary.XXXXXX")"
        trap 'rm -rf "${td}"' EXIT
        local cdir="${td}/ccache"
        mkdir -p "${cdir}" "${td}/tmp"

        cat > "${td}/tu1.cu" <<'EOF'
__global__ void canary_k1(int *out) { out[0] = 1; }
#ifndef __CUDA_ARCH__
int canary_host_1(void) { return 11; }
#endif
EOF
        cat > "${td}/tu2.cu" <<'EOF'
__global__ void canary_k2(int *out) { out[0] = 2; }
#ifndef __CUDA_ARCH__
int canary_host_2(void) { return 22; }
#endif
EOF

        local -a cmd_prefix=()
        local -a c_env=()
        if [[ "${use_ccache}" -eq 1 ]]; then
            c_env=("CCACHE_DIR=${cdir}" "CCACHE_TEMPDIR=${td}/tmp")
            cmd_prefix=(env "${c_env[@]}" ccache "${nvcc_bin}")
        else
            cmd_prefix=("${nvcc_bin}")
        fi
        local gencode="-gencode arch=compute_89,code=sm_89"

        # Initial compile (tu1 host returns 11 == 0xb).
        esv_run_lowprio timeout --foreground -k 5 30 "${cmd_prefix[@]}" -O2 --threads 1 ${gencode} -c "${td}/tu1.cu" -o "${td}/tu1.o"
        esv_run_lowprio timeout --foreground -k 5 30 "${cmd_prefix[@]}" -O2 --threads 1 ${gencode} -c "${td}/tu2.cu" -o "${td}/tu2.o"
        local init_insn=""
        init_insn="$(extract_host_insn "${td}/tu1.o")"
        if [[ "${init_insn}" != *'0xb'* ]]; then
            echo "FAIL [ccache_cuda_canary]: baseline TU1 object missing expected 0xb (got '${init_insn}')" >&2
            exit 1
        fi

        # Edit strictly inside #ifndef __CUDA_ARCH__ ... #endif (11 -> 99 == 0x63).
        cat > "${td}/tu1.cu" <<'EOF'
__global__ void canary_k1(int *out) { out[0] = 1; }
#ifndef __CUDA_ARCH__
int canary_host_1(void) { return 99; }
#endif
EOF
        local h0=0 h1=0 host_delta=0
        if [[ "${use_ccache}" -eq 1 ]]; then
            h0="$(ccache_hits_count "${cdir}")"
        fi
        esv_run_lowprio timeout --foreground -k 5 30 "${cmd_prefix[@]}" -O2 --threads 1 ${gencode} -c "${td}/tu1.cu" -o "${td}/tu1.o"
        esv_run_lowprio timeout --foreground -k 5 30 "${cmd_prefix[@]}" -O2 --threads 1 ${gencode} -c "${td}/tu2.cu" -o "${td}/tu2.o"
        if [[ "${use_ccache}" -eq 1 ]]; then
            h1="$(ccache_hits_count "${cdir}")"
            host_delta=$((h1 - h0))
        fi

        local edited_insn=""
        edited_insn="$(extract_host_insn "${td}/tu1.o")"
        if [[ "${edited_insn}" != *'0x63'* ]]; then
            echo "FAIL [ccache_cuda_canary]: stale TU1 object after #ifndef __CUDA_ARCH__ edit (expected 0x63, got '${edited_insn}', use_ccache=${use_ccache}, host_edit_hits=${host_delta}/2)" >&2
            exit 1
        fi
        if [[ "${use_ccache}" -eq 1 && "${host_delta}" -ne 1 ]]; then
            echo "FAIL [ccache_cuda_canary]: #ifndef __CUDA_ARCH__ edit with ccache expected 1 hit (TU2), got ${host_delta}/2" >&2
            exit 1
        fi

        local mode_label="direct_nvcc"
        if [[ "${use_ccache}" -eq 1 ]]; then
            mode_label="ccache_nvcc"
        fi
        echo "PASS [ccache_cuda_canary] mode=${mode_label} ifndef_init=0xb ifndef_edit=0x63 host_edit_hits=${host_delta}/2"
    )
}

run_self_test() {
    # 1. Positive: Makefile does not wrap $(NVCC) in $(CCACHE).
    check_makefile_nvcc_no_ccache "${MAKEFILE_PATH}" >/dev/null || {
        echo "SELF-TEST FAIL: live Makefile guard failed" >&2
        exit 1
    }
    echo "SELF-TEST PASS [positive-makefile-guard]: no \$(CCACHE) \$(NVCC) in Makefile"

    # 2. Positive: direct nvcc (matching Makefile) sees 0xb -> 0x63 inside #ifndef __CUDA_ARCH__.
    local pos_out=""
    pos_out="$(run_ifndef_canary 0)" || {
        echo "SELF-TEST FAIL: direct nvcc #ifndef __CUDA_ARCH__ canary failed" >&2
        exit 1
    }
    echo "SELF-TEST PASS [positive-direct-nvcc-ifndef]: ${pos_out}"

    # 3. Sabotage: synthetic Makefile wrapping $(NVCC) in $(CCACHE) must fail RED.
    local bad_mf_dir=""
    bad_mf_dir="$(mktemp -d "${TMPDIR:-/tmp}/es_ccache_mf.XXXXXX")"
    _TMP_CLEAN_DIRS+=("${bad_mf_dir}")
    printf 'foo.o: foo.cu\n\t$(CCACHE) $(NVCC) -O3 -c $< -o $@\n' > "${bad_mf_dir}/Makefile"
    if check_makefile_nvcc_no_ccache "${bad_mf_dir}/Makefile" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Makefile guard did not reject \$(CCACHE) \$(NVCC)" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-makefile-guard]: \$(CCACHE) \$(NVCC) rejected RED"

    # 4. Sabotage: wrapping nvcc with ccache must fail RED on the #ifndef __CUDA_ARCH__ stale-object check.
    local sab_err=""
    if sab_err="$(run_ifndef_canary 1 2>&1)"; then
        echo "SELF-TEST FAIL: ccache+nvcc #ifndef __CUDA_ARCH__ sabotage unexpectedly passed (${sab_err})" >&2
        exit 1
    fi
    if [[ "${sab_err}" != *'0xb'* || "${sab_err}" != *'stale TU1 object'* ]]; then
        echo "SELF-TEST FAIL: ccache+nvcc sabotage failed for unexpected reason: ${sab_err}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-ccache-nvcc-ifndef]: rejected RED (${sab_err})"
    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi

if [[ "${FORCE_CCACHE}" -eq 0 ]]; then
    check_makefile_nvcc_no_ccache "${MAKEFILE_PATH}"
fi
run_ifndef_canary "${FORCE_CCACHE}"
