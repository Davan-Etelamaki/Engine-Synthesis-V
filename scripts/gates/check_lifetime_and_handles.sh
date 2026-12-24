#!/usr/bin/env bash
# Scope: Rule 22 lifetime & handle isolation gate (pure bash/grep, zero dynamic
# interpreters, zero SKIP_* bypasses).
# - Check A (byval_handle_option_fields): forbids by-value Option/Result/container/direct
#   struct fields holding GPU/runtime handle structs (?Gpu*, !Gpu*, ?[]Gpu*, map[...]Gpu*,
#   or direct Gpu*(Context|State|Pool|Session|Engine|Handle|Runtime|Weights)) in non-test
#   src/**/*.v; owning fields must be pointer/reference-backed (&Gpu...).
#   Legacy entries are ratcheted shrink-only in scripts/lifetime_handle_ratchet.baseline.
# - Check B (thread_local_gpu_handles): forbids thread_local/__thread/_Thread_local/
#   pthread_key_t (including multiline declarations) referencing CUDA/cuBLAS/cuDNN/
#   cuSPARSE/cuSOLVER/cuRAND/cuFFT/NCCL handles in non-test kernels/ and src/.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]]; then
    # shellcheck source=../lib/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh"
fi

CLH_TMP_PATHS=()
clh_register_tmp() {
    if [[ -n "${1:-}" ]]; then
        CLH_TMP_PATHS+=("$1")
    fi
}
clh_cleanup_tmp() {
    local rc=$?
    if [[ ${#CLH_TMP_PATHS[@]} -eq 0 ]]; then
        return "${rc}"
    fi
    local p
    for p in "${CLH_TMP_PATHS[@]}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
    return "${rc}"
}
trap 'clh_cleanup_tmp' EXIT

clh_usage() {
    cat <<'EOF'
Usage: check_lifetime_and_handles.sh [--repo <path> | --self-test]
EOF
}

scan_repo() {
    local repo_root="$1"
    if [[ ! -d "${repo_root}" ]]; then
        echo "ERROR: repo root not found: ${repo_root}" >&2
        return 1
    fi
    local src_dir="${repo_root}/src"
    local kernels_dir="${repo_root}/kernels"
    if [[ ! -d "${src_dir}" && ! -d "${kernels_dir}" ]]; then
        echo "ERROR: neither src/ nor kernels/ exists under ${repo_root}" >&2
        return 1
    fi

    local fail=0
    local hits_a=""
    local count_a=0
    local bl_file="${repo_root}/scripts/lifetime_handle_ratchet.baseline"
    if [[ -d "${src_dir}" ]]; then
        # Anchor to struct field declarations, skip comments and fn/return/pub/mut/const lines.
        local raw_a=""
        local raw_rc=0
        raw_a="$(grep -rnE \
            --include='*.v' \
            --exclude='*_test.v' \
            --exclude='test_*.v' \
            '^[[:space:]]*[a-zA-Z_][a-zA-Z0-9_]*[[:space:]]+(\?|!|\?\[\]|map\[[^]]+\])?(Gpu[A-Za-z0-9_]*(Context|State|Pool|Session|Engine|Handle|Runtime|Weights)|CudaStream|VaeEngine)\b' \
            "${src_dir}" 2>/dev/null \
            | grep -vE '^[^:]+:[0-9]+:[[:space:]]*(//|/\*|\*|fn[[:space:]]|pub[[:space:]]|return[[:space:]]|mut[[:space:]]|const[[:space:]])')" || raw_rc=$?
        if [[ "${raw_rc}" -ge 2 ]]; then
            echo "ERROR: grep failed rc=${raw_rc} scanning lifetime/handle globals" >&2
            return 1
        fi
        local filtered_a=""
        local seen_bl=""
        if [[ -n "${raw_a}" ]]; then
            local line rel field key
            while IFS= read -r line; do
                [[ -n "${line}" ]] || continue
                rel="${line#"${repo_root}/"}"
                rel="${rel%%:*}"
                field="$(printf '%s' "${line}" | sed -E 's/^[^:]+:[0-9]+:[[:space:]]*([a-zA-Z_][a-zA-Z0-9_]*)[[:space:]].*$/\1/')"
                key="${rel}:${field}"
                if [[ -f "${bl_file}" ]] && grep -qxF "${key}" "${bl_file}"; then
                    seen_bl+="${key}"$'\n'
                    continue
                fi
                filtered_a+="${line}"$'\n'
            done <<< "${raw_a}"
        fi
        # Flag stale baseline entries (shrink-only ratchet).
        if [[ -f "${bl_file}" ]]; then
            local bl_entry
            while IFS= read -r bl_entry; do
                [[ -z "${bl_entry}" || "${bl_entry}" == \#* ]] && continue
                if ! grep -qxF "${bl_entry}" <<< "${seen_bl}"; then
                    echo "byval_handle_option_fields: STALE baseline entry ${bl_entry}" >&2
                    fail=1
                fi
            done < "${bl_file}"
        fi
        hits_a="${filtered_a%$'\n'}"
        if [[ -n "${hits_a}" ]]; then
            count_a="$(printf '%s\n' "${hits_a}" | wc -l | tr -d ' ')"
            echo "byval_handle_option_fields: FAIL count=${count_a}" >&2
            printf '%s\n' "${hits_a}" | sed "s|^${repo_root}/|  |" >&2
            fail=1
        else
            echo "byval_handle_option_fields: 0"
        fi
    else
        echo "ERROR: missing required directory ${src_dir}" >&2
        fail=1
    fi

    local hits_b=""
    local count_b=0
    local scan_b_dirs=()
    [[ -d "${kernels_dir}" ]] && scan_b_dirs+=("${kernels_dir}")
    [[ -d "${src_dir}" ]] && scan_b_dirs+=("${src_dir}")
    if [[ "${#scan_b_dirs[@]}" -gt 0 ]]; then
        local b_files=()
        local bf
        while IFS= read -r bf; do
            [[ -n "${bf}" ]] && b_files+=("${bf}")
        done < <(find "${scan_b_dirs[@]}" -type f \
            \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) \
            ! -name '*_test.*' ! -name 'test_*' | sort)
        if [[ "${#b_files[@]}" -gt 0 ]]; then
            local awk_rc=0
            hits_b="$(awk '
                function strip_c(s,    out, rest, ps, pl, p) {
                    out = ""; rest = s
                    while (length(rest) > 0) {
                        if (in_blk) {
                            p = index(rest, "*/"); if (p == 0) { rest = ""; break }
                            rest = substr(rest, p + 2); in_blk = 0
                        } else {
                            ps = index(rest, "/*"); pl = index(rest, "//")
                            if (pl > 0 && (ps == 0 || pl < ps)) { out = out substr(rest, 1, pl - 1); rest = "" }
                            else if (ps > 0) { out = out substr(rest, 1, ps - 1); rest = substr(rest, ps + 2); in_blk = 1 }
                            else { out = out rest; rest = "" }
                        }
                    }
                    return out
                }
                FNR == 1 { in_blk = 0; pending_tl = 0; tl_line = 0 }
                {
                    c = strip_c($0)
                    if (c ~ /(^|[^A-Za-z0-9_])ThreadLocalCublas([^A-Za-z0-9_]|$)/) {
                        printf "%s:%d:%s\n", FILENAME, FNR, $0
                        next
                    }
                    has_tl = (c ~ /(^|[^A-Za-z0-9_])(thread_local|__thread|_Thread_local|pthread_key_t)([^A-Za-z0-9_]|$)/)
                    has_h = (c ~ /(^|[^A-Za-z0-9_])(cublasHandle_t|cublasLtHandle_t|cudnnHandle_t|cusparseHandle_t|cusolverDnHandle_t|curandGenerator_t|cufftHandle|cudaStream_t|cudaEvent_t|cudaGraph_t|cudaGraphExec_t|ncclComm_t|CUcontext|CUstream|ThreadLocalCublas)([^A-Za-z0-9_]|$)/)
                    if (has_tl && has_h) {
                        printf "%s:%d:%s\n", FILENAME, FNR, $0
                        pending_tl = 0
                    } else if (has_tl && c !~ /;/) {
                        pending_tl = 1; tl_line = FNR; tl_txt = $0
                    } else if (pending_tl) {
                        if (has_h) {
                            printf "%s:%d:%s %s\n", FILENAME, tl_line, tl_txt, $0
                            pending_tl = 0
                        } else if (c ~ /;/ || FNR - tl_line > 3) {
                            pending_tl = 0
                        }
                    }
                }
            ' "${b_files[@]}")" || awk_rc=$?
            if [[ "${awk_rc}" -ne 0 ]]; then
                echo "ERROR: awk failed rc=${awk_rc} scanning thread-local GPU handles" >&2
                return 1
            fi
        fi
        if [[ -n "${hits_b}" ]]; then
            count_b="$(printf '%s\n' "${hits_b}" | wc -l | tr -d ' ')"
            echo "thread_local_gpu_handles: FAIL count=${count_b}" >&2
            printf '%s\n' "${hits_b}" | sed "s|^${repo_root}/|  |" >&2
            fail=1
        else
            echo "thread_local_gpu_handles: 0"
        fi
    else
        echo "ERROR: missing required directory ${kernels_dir}" >&2
        fail=1
    fi

    if [[ "${fail}" -ne 0 ]]; then
        echo "VERDICT: RED (byval_handle_option_fields=${count_a}, thread_local_gpu_handles=${count_b})" >&2
        return 1
    fi
    echo "VERDICT: GREEN"
    return 0
}

make_clean_fixture() {
    local dst="$1"
    mkdir -p "${dst}/src/runtime" "${dst}/kernels/cuda/common"
    cat > "${dst}/src/runtime/ok_runtime.v" <<'EOF'
module runtime

pub struct GpuFooRuntime {
pub mut:
	active bool
}

pub struct EngineHolder {
pub mut:
	active_foo &GpuFooRuntime = unsafe { nil }
}

// Comment mentioning ?GpuFooRuntime must not trip Check A.
pub fn maybe_runtime() ?GpuFooRuntime {
	return none
}
EOF
    cat > "${dst}/src/runtime/ok_runtime_test.v" <<'EOF'
module runtime

struct TestOnlyOpt {
	active_foo ?GpuFooRuntime
}
EOF
    cat > "${dst}/kernels/cuda/common/ok_handles.cu" <<'EOF'
#include <cublas_v2.h>
#include <cuda_runtime.h>

// Stream-keyed lookup (no thread_local handle cache).
extern "C" cublasHandle_t get_es_cublas_handle(cudaStream_t stream) {
    (void)stream;
    return nullptr;
}
EOF
}

run_self_test() {
    local self_bin="${BASH_SOURCE[0]}"
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    clh_register_tmp "${tmp_dir}"

    # Positive control: clean fixture with &GpuFooRuntime and stream-keyed handle helper.
    local clean="${tmp_dir}/clean"
    make_clean_fixture "${clean}"
    local pos_out=""
    local pos_rc=0
    set +e
    pos_out="$(bash "${self_bin}" --repo "${clean}" 2>&1)"
    pos_rc=$?
    set -e
    if [[ "${pos_rc}" -ne 0 ]] \
        || ! grep -q '^byval_handle_option_fields: 0$' <<< "${pos_out}" \
        || ! grep -q '^thread_local_gpu_handles: 0$' <<< "${pos_out}" \
        || ! grep -q '^VERDICT: GREEN$' <<< "${pos_out}"; then
        echo "SELF-TEST FAIL: positive control failed (rc=${pos_rc})" >&2
        printf '%s\n' "${pos_out}" >&2
        return 1
    fi

    # Sabotage arm A: by-value ?GpuFooRuntime struct field in non-test src/.
    local sab_a="${tmp_dir}/sab_a"
    cp -r "${clean}" "${sab_a}"
    cat > "${sab_a}/src/runtime/bad_opt_field.v" <<'EOF'
module runtime

pub struct BadHolder {
pub mut:
	active_foo ?GpuFooRuntime
}
EOF
    local sab_a_out=""
    local sab_a_rc=0
    set +e
    sab_a_out="$(bash "${self_bin}" --repo "${sab_a}" 2>&1)"
    sab_a_rc=$?
    set -e
    if [[ "${sab_a_rc}" -eq 0 ]] || ! grep -q '^byval_handle_option_fields: FAIL count=1$' <<< "${sab_a_out}"; then
        echo "SELF-TEST FAIL: sabotage arm A did not fire RED on byval_handle_option_fields (rc=${sab_a_rc})" >&2
        printf '%s\n' "${sab_a_out}" >&2
        return 1
    fi

    # Sabotage arm B: thread_local cublasHandle_t in non-test kernels/.
    local sab_b="${tmp_dir}/sab_b"
    cp -r "${clean}" "${sab_b}"
    cat > "${sab_b}/kernels/cuda/common/bad_tl_handle.cu" <<'EOF'
#include <cublas_v2.h>
thread_local cublasHandle_t tl_h;
EOF
    local sab_b_out=""
    local sab_b_rc=0
    set +e
    sab_b_out="$(bash "${self_bin}" --repo "${sab_b}" 2>&1)"
    sab_b_rc=$?
    set -e
    if [[ "${sab_b_rc}" -eq 0 ]] || ! grep -q '^thread_local_gpu_handles: FAIL count=1$' <<< "${sab_b_out}"; then
        echo "SELF-TEST FAIL: sabotage arm B did not fire RED on thread_local_gpu_handles (rc=${sab_b_rc})" >&2
        printf '%s\n' "${sab_b_out}" >&2
        return 1
    fi

    # Sabotage arm C: multiline __thread cublasLtHandle_t inside a file named attest.cu (not excluded!).
    local sab_c="${tmp_dir}/sab_c"
    cp -r "${clean}" "${sab_c}"
    cat > "${sab_c}/kernels/cuda/common/attest_handles.cu" <<'EOF'
#include <cublasLt.h>
__thread
cublasLtHandle_t tl_lt;
EOF
    local sab_c_out=""
    local sab_c_rc=0
    set +e
    sab_c_out="$(bash "${self_bin}" --repo "${sab_c}" 2>&1)"
    sab_c_rc=$?
    set -e
    if [[ "${sab_c_rc}" -eq 0 ]] || ! grep -q '^thread_local_gpu_handles: FAIL count=1$' <<< "${sab_c_out}"; then
        echo "SELF-TEST FAIL: sabotage arm C (multiline __thread cublasLtHandle_t in attest_handles.cu) did not fire RED (rc=${sab_c_rc})" >&2
        printf '%s\n' "${sab_c_out}" >&2
        return 1
    fi

    # Sabotage arm D: by-value map[string]GpuFooContext field.
    local sab_d="${tmp_dir}/sab_d"
    cp -r "${clean}" "${sab_d}"
    cat > "${sab_d}/src/runtime/bad_map.v" <<'EOF'
module runtime
pub struct BadMapHolder {
    ctxs map[string]GpuFooContext
}
EOF
    if bash "${self_bin}" --repo "${sab_d}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage arm D (map[string]GpuFooContext) did not fire RED" >&2
        return 1
    fi

    echo "=== check_lifetime_and_handles.sh --self-test ==="
    echo "  [PASS] Positive control: GREEN"
    echo "  [PASS] Sabotage arm A (by-value ?GpuFooRuntime): RED"
    echo "  [PASS] Sabotage arm B (thread_local cublasHandle_t): RED"
    echo "  [PASS] Sabotage arm C (multiline __thread cublasLtHandle_t in attest_handles.cu): RED"
    echo "  [PASS] Sabotage arm D (map[string]GpuFooContext): RED"
    echo "VERDICT: SELF-TEST GREEN (1 positive + 4 sabotage arms)"
    return 0
}

REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "ERROR: --repo requires a path argument" >&2
                clh_usage >&2
                exit 2
            fi
            REPO_ROOT="$2"
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            clh_usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            clh_usage >&2
            exit 2
            ;;
    esac
done

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

clh_cache_hash=""
if [[ -d "${REPO_ROOT}" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    clh_root_abs="$(cd "${REPO_ROOT}" && pwd)"
    clh_self_hash="$(gate_cache_hash_files "${DEFAULT_REPO_ROOT}" "scripts/gates/check_lifetime_and_handles.sh" "scripts/lib/gate_cache.sh")" || clh_self_hash=""
    if [[ -n "${clh_self_hash}" ]]; then
        clh_cache_hash="$(
            (
                cd "${clh_root_abs}"
                [[ -f scripts/lifetime_handle_ratchet.baseline ]] && printf 'scripts/lifetime_handle_ratchet.baseline\0'
                [[ -d src ]] && find src -type f \( -name '*.v' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) ! -name '*_test.*' ! -name 'test_*' -print0
                [[ -d kernels ]] && find kernels -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) ! -name '*_test.*' ! -name 'test_*' -print0
            ) | gate_cache_hash_nul_stdin "${clh_root_abs}" "lifetime_handles:${clh_self_hash}"
        )" || clh_cache_hash=""
        if [[ -n "${clh_cache_hash}" ]] && gate_cache_try_hit "${clh_root_abs}" "lifetime_handles_gate" "${clh_cache_hash}"; then
            exit 0
        fi
    fi
fi

clh_out="$(mktemp "${TMPDIR:-/tmp}/es_clh_out.XXXXXX")"
clh_rc=0
scan_repo "${REPO_ROOT}" > "${clh_out}" || clh_rc=$?
cat "${clh_out}"
if [[ "${clh_rc}" -eq 0 && -n "${clh_cache_hash}" ]]; then
    gate_cache_store "${clh_root_abs}" "lifetime_handles_gate" "${clh_cache_hash}" "${clh_out}"
fi
rm -f "${clh_out}"
exit "${clh_rc}"
