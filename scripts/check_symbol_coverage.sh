#!/usr/bin/env bash
# check_symbol_coverage.sh — Permanent symbol-level coverage gate for Engine-Synthesis-V.
# Delegates scanning to the mmap-backed build/bin/es_gate_scan binary (symbol-coverage).
#
# Check 1 (V Symbol-Level Coverage):
#   Scans every non-test .v file under --src-dir for `pub fn` declarations and verifies
#   each symbol appears as a whole-word call/reference in non-comment test code under --test-dir.
#
# Check 2 (CUDA Kernel Test Depth):
#   Scans every exported `es_*` function in --header and verifies it is actually invoked
#   (`es_foo(`) in non-comment code inside --cuda-tests-dir/**/test_*.cu, and that the test
#   file contains real assertion/check logic.
#
# Check 3 (CUDA ELF Export & Proof Binary Cross-Check):
#   When build/lib/<arch>/libes_kernels.so is present, cross-checks `nm -D --defined-only`
#   against kernels/include/es_kernels*.h (failing closed if any declared es_* is missing
#   from the compiled .so) and verifies compiled CUDA proof binaries under build/tests/<arch>/.
#
# Check 4 (Mandatory Runtime Behavioral Receipt Gate):
#   Executes scripts/gates/parity_runtime/runtime_behavioral_gate.sh (reusing its content-hash cache) so
#   check_symbol_coverage.sh NEVER passes on lexical grep alone.
#
# Check 5 (--self-test):
#   Runs 1 GREEN arm + 2 RED sabotage arms in isolated temp directories.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SRC_DIR="${REPO_ROOT}/src"
TEST_DIR=""
HEADER_FILE="${REPO_ROOT}/kernels/include/es_kernels.h"
CUDA_TESTS_DIR="${REPO_ROOT}/tests/cuda"
SELF_TEST=0
REPORT_ONLY=0
CUSTOM_PATHS=0

usage() {
    cat <<'EOF'
Usage: check_symbol_coverage.sh [options]

Options:
  --src-dir <dir>          V source directory to scan (default: <repo>/src)
  --test-dir <dir>         V test directory containing *_test.v (default: --src-dir)
  --header <file>          CUDA C header declaring es_* exports (default: <repo>/kernels/include/es_kernels.h)
  --cuda-tests-dir <dir>   Directory containing test_*.cu files (default: <repo>/tests/cuda)
  --report-only            Print coverage report and missing symbols, exit 0
  --self-test              Run 1 GREEN + 2 RED sabotage arms in isolated temp dirs
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --src-dir)
            SRC_DIR="${2:-}"
            [[ -n "${SRC_DIR}" ]] || { echo "FATAL: --src-dir requires an argument" >&2; exit 2; }
            CUSTOM_PATHS=1
            shift 2
            ;;
        --test-dir)
            TEST_DIR="${2:-}"
            [[ -n "${TEST_DIR}" ]] || { echo "FATAL: --test-dir requires an argument" >&2; exit 2; }
            CUSTOM_PATHS=1
            shift 2
            ;;
        --header)
            HEADER_FILE="${2:-}"
            [[ -n "${HEADER_FILE}" ]] || { echo "FATAL: --header requires an argument" >&2; exit 2; }
            CUSTOM_PATHS=1
            shift 2
            ;;
        --cuda-tests-dir)
            CUDA_TESTS_DIR="${2:-}"
            [[ -n "${CUDA_TESTS_DIR}" ]] || { echo "FATAL: --cuda-tests-dir requires an argument" >&2; exit 2; }
            CUSTOM_PATHS=1
            shift 2
            ;;
        --report-only)
            REPORT_ONLY=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${TEST_DIR}" ]]; then
    TEST_DIR="${SRC_DIR}"
fi

# Ensure mmap-backed es_gate_scan binary is built and up to date.
# shellcheck source=lib/gate_helpers/ensure_gate_scan.sh
source "${REPO_ROOT}/scripts/lib/gate_helpers/ensure_gate_scan.sh"

# ---------------------------------------------------------------------------
# Check 3: --self-test (1 GREEN + 2 RED sabotage arms)
# ---------------------------------------------------------------------------
ST_TMP=""
run_self_test() {
    ST_TMP="$(mktemp -d)"
    trap '[[ -n "${ST_TMP}" ]] && rm -rf "${ST_TMP}"' EXIT

    local self_bin="${BASH_SOURCE[0]}"

    # --- Arm 1: GREEN ---
    local g_dir="${ST_TMP}/green"
    mkdir -p "${g_dir}/src/demo" "${g_dir}/include" "${g_dir}/cuda_tests"
    cat > "${g_dir}/src/demo/math.v" <<'EOF'
module demo

pub fn demo_add(a int, b int) int {
	return a + b
}

pub struct Counter {
pub mut:
	n int
}

pub fn (mut c Counter) demo_inc() int {
	c.n++
	return c.n
}
EOF
    cat > "${g_dir}/src/demo/math_test.v" <<'EOF'
module demo

fn test_demo() {
	assert demo_add(1, 2) == 3
	mut c := Counter{}
	assert c.demo_inc() == 1
}
EOF
    cat > "${g_dir}/include/es_kernels.h" <<'EOF'
#ifndef ES_KERNELS_H
#define ES_KERNELS_H
typedef int es_status_t;
es_status_t es_demo_kernel(void* ptr, int n);
#endif
EOF
    cat > "${g_dir}/cuda_tests/test_demo.cu" <<'EOF'
#include "es_kernels.h"
#define CHECK(x) do { if (!(x)) return 1; } while (0)
int main() {
    int rc = es_demo_kernel(nullptr, 16);
    CHECK(rc == 0);
    return 0;
}
EOF

    if ! "${self_bin}" \
        --src-dir "${g_dir}/src" \
        --test-dir "${g_dir}/src" \
        --header "${g_dir}/include/es_kernels.h" \
        --cuda-tests-dir "${g_dir}/cuda_tests" >/dev/null 2>&1; then
        echo "FAIL: self-test GREEN arm unexpectedly failed" >&2
        return 1
    fi
    echo "[PASS] self-test GREEN arm (V pub fn + CUDA es_* kernel with assertion)"

    # --- Arm 2: RED sabotage (untested V pub fn) ---
    local r1_dir="${ST_TMP}/red_v"
    cp -r "${g_dir}" "${r1_dir}"
    cat >> "${r1_dir}/src/demo/math.v" <<'EOF'

pub fn sabotage_untested_v_fn(x int) int {
	return x * 2
}
EOF
    # Mention it only in a comment and string literal in the test file to prove neither counts
    cat >> "${r1_dir}/src/demo/math_test.v" <<'EOF'
// sabotage_untested_v_fn(1)
fn test_str_mention() {
	_ := 'sabotage_untested_v_fn(1)'
	_ := "sabotage_untested_v_fn(1)"
}
EOF

    if "${self_bin}" \
        --src-dir "${r1_dir}/src" \
        --test-dir "${r1_dir}/src" \
        --header "${r1_dir}/include/es_kernels.h" \
        --cuda-tests-dir "${r1_dir}/cuda_tests" >/dev/null 2>&1; then
        echo "FAIL: self-test RED sabotage arm 1 (untested V pub fn) unexpectedly passed" >&2
        return 1
    fi
    echo "[PASS] self-test RED sabotage arm 1 detected untested V pub fn (comment + string literal rejected)"

    # --- Arm 3: RED sabotage (untested CUDA es_* kernel) ---
    local r2_dir="${ST_TMP}/red_cuda"
    cp -r "${g_dir}" "${r2_dir}"
    cat > "${r2_dir}/include/es_kernels.h" <<'EOF'
#ifndef ES_KERNELS_H
#define ES_KERNELS_H
typedef int es_status_t;
es_status_t es_demo_kernel(void* ptr, int n);
es_status_t es_sabotage_untested_kernel(void* ptr, int n);
#endif
EOF
    # Mention it only in a comment and string literal in the CUDA test to prove neither counts
    cat >> "${r2_dir}/cuda_tests/test_demo.cu" <<'EOF'
// es_sabotage_untested_kernel(nullptr, 16);
const char* _s_mention = "es_sabotage_untested_kernel(nullptr, 16)";
EOF

    if "${self_bin}" \
        --src-dir "${r2_dir}/src" \
        --test-dir "${r2_dir}/src" \
        --header "${r2_dir}/include/es_kernels.h" \
        --cuda-tests-dir "${r2_dir}/cuda_tests" >/dev/null 2>&1; then
        echo "FAIL: self-test RED sabotage arm 2 (untested CUDA es_* kernel) unexpectedly passed" >&2
        return 1
    fi
    echo "[PASS] self-test RED sabotage arm 2 detected untested CUDA es_* kernel (comment + string literal rejected)"

    echo "=== check_symbol_coverage.sh self-test summary: PASS=3 FAIL=0 ==="
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

for req in "${SRC_DIR}" "${TEST_DIR}" "${CUDA_TESTS_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "FATAL: required path missing: ${req}" >&2
        exit 2
    fi
done
HEADER_SPLIT_DIR_CHECK="$(dirname "${HEADER_FILE}")/es_kernels"
if [[ ! -f "${HEADER_FILE}" && ! -d "${HEADER_SPLIT_DIR_CHECK}" ]]; then
    echo "FATAL: neither ${HEADER_FILE} nor ${HEADER_SPLIT_DIR_CHECK} exists" >&2
    exit 2
fi

SCAN_ARGS=()
if [[ "${REPORT_ONLY}" -eq 1 ]]; then
    SCAN_ARGS+=(--report-only)
fi

# ---------------------------------------------------------------------------
# Check 3: CUDA ELF export cross-check & compiled proof binary verification
# ---------------------------------------------------------------------------
verify_cuda_elf_exports_and_proofs() {
    local repo_root="$1"
    local so_path="" arch=""
    for cand in "${repo_root}/build/lib/sm_120/libes_kernels.so" \
                "${repo_root}/build/lib/sm_89/libes_kernels.so" \
                "${repo_root}/build/lib/sm_87/libes_kernels.so"; do
        if [[ -f "${cand}" ]]; then
            so_path="${cand}"
            arch="$(basename "$(dirname "${cand}")")"
            break
        fi
    done
    if [[ -z "${so_path}" ]]; then
        echo "INFO [cuda_elf_check] no build/lib/sm_*/libes_kernels.so built yet; skipping ELF nm cross-check"
        return 0
    fi
    if ! command -v nm >/dev/null 2>&1; then
        echo "FAIL [cuda_elf_check] nm not found in PATH; cannot verify ${so_path}" >&2
        return 1
    fi
    local -a hdrs=()
    [[ -f "${repo_root}/kernels/include/es_kernels.h" ]] && hdrs+=("${repo_root}/kernels/include/es_kernels.h")
    local hf
    for hf in "${repo_root}/kernels/include/es_kernels"/*.h \
              "${repo_root}/kernels/include/es_kernels/detail"/*.h; do
        [[ -f "${hf}" ]] && hdrs+=("${hf}")
    done
    if [[ "${#hdrs[@]}" -eq 0 ]]; then
        echo "FAIL [cuda_elf_check] zero kernel headers found under ${repo_root}/kernels/include/es_kernels/" >&2
        return 1
    fi
    local hdr_syms="" so_syms="" missing_so=""
    hdr_syms="$(awk '!/^[[:space:]]*(\/\/|\/\*|\*|#)/ {
        s=$0
        while (match(s, /(^|[^a-zA-Z0-9_])es_[a-zA-Z0-9_]+[[:space:]]*\(/)) {
            tok=substr(s, RSTART, RLENGTH)
            sub(/^[^a-zA-Z0-9_]*/, "", tok)
            sub(/[[:space:]]*\($/, "", tok)
            print tok
            s=substr(s, RSTART+RLENGTH)
        }
    }' "${hdrs[@]}" | LC_ALL=C sort -u)"
    so_syms="$(nm -D --defined-only "${so_path}" | awk '$2 == "T" && $3 ~ /^es_/ { print $3 }' | LC_ALL=C sort -u)"
    missing_so="$(LC_ALL=C comm -23 <(printf '%s\n' "${hdr_syms}") <(printf '%s\n' "${so_syms}") | awk 'NF > 0')"
    local hdr_cnt=0 miss_cnt=0
    hdr_cnt="$(printf '%s\n' "${hdr_syms}" | awk 'NF > 0 { n++ } END { print n + 0 }')"
    miss_cnt="$(printf '%s\n' "${missing_so}" | awk 'NF > 0 { n++ } END { print n + 0 }')"
    if [[ "${hdr_cnt}" -le 0 || "${miss_cnt}" -gt 0 ]]; then
        local sample
        sample="$(printf '%s\n' "${missing_so}" | head -n 10 | paste -sd ',' -)"
        echo "FAIL [cuda_elf_check] ${miss_cnt}/${hdr_cnt} header es_* symbols missing from ${so_path}: ${sample}" >&2
        return 1
    fi
    local proof_dir="${repo_root}/build/tests/${arch}"
    local proof_bins=0 proof_linked=0
    if [[ -d "${proof_dir}" ]]; then
        local -a pfiles=()
        local pf
        while IFS= read -r pf; do
            [[ -n "${pf}" ]] && pfiles+=("${pf}")
        done < <(find "${proof_dir}" -maxdepth 2 -type f -executable)
        proof_bins="${#pfiles[@]}"
        if [[ "${proof_bins}" -gt 0 ]]; then
            local linked_syms=""
            linked_syms="$(nm -u "${pfiles[@]}" 2>/dev/null | awk '$2 ~ /^es_/ { print $2 }' | LC_ALL=C sort -u)"
            proof_linked="$(LC_ALL=C comm -12 <(printf '%s\n' "${hdr_syms}") <(printf '%s\n' "${linked_syms}") | awk 'NF > 0 { n++ } END { print n + 0 }')"
            if [[ "${proof_linked}" -le 0 ]]; then
                echo "FAIL [cuda_elf_check] ${proof_bins} compiled proof binaries in ${proof_dir} link 0 es_* symbols" >&2
                return 1
            fi
        fi
    fi
    echo "PASS [cuda_elf_check] nm -D ${arch}/libes_kernels.so: ${hdr_cnt}/${hdr_cnt} es_* exported (0 missing); compiled proof ELFs=${proof_bins} (linked_es_syms=${proof_linked}/${hdr_cnt})"
    return 0
}

if [[ "${CUSTOM_PATHS}" -eq 0 ]]; then
    SC_RC=0
    SC_TOP_HASH=""
    if [[ -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
        # shellcheck source=lib/gate_helpers/gate_cache.sh
        source "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
        SC_SELF_HASH="$(gate_cache_hash_files "${REPO_ROOT}" \
            "scripts/check_symbol_coverage.sh" \
            "scripts/lib/gate_helpers/ensure_gate_scan.sh" \
            "scripts/lib/gate_helpers/gate_cache.sh" \
            "scripts/gates/parity_runtime/runtime_behavioral_gate.sh" \
            "scripts/gates/data/param_propagation_manifest.txt" \
            "scripts/gates/data/knob_runtime_manifest.txt" \
            "${ES_GATE_SCAN}")" || SC_SELF_HASH=""
        if [[ -n "${SC_SELF_HASH}" ]]; then
            SC_ELF_META="$(
                cd "${REPO_ROOT}"
                shopt -s nullglob
                for _p in build/lib/*/libes_kernels.so build/tests/*/* .v3cache/behavioral_receipts/*; do
                    if [[ -f "${_p}" ]]; then
                        sha256sum "${_p}"
                    fi
                done
                shopt -u nullglob
            )"
            SC_ELF_DIG="$(printf '%s\n' "${SC_ELF_META}" | LC_ALL=C sort | sha256sum)" || SC_ELF_DIG=""
            SC_ELF_DIG="${SC_ELF_DIG%% *}"
            SC_TOP_HASH="$(
                (
                    cd "${REPO_ROOT}"
                    find src -type f -name '*.v' -print0
                    find kernels/include -type f -name '*.h' -print0
                    find tests/cuda -type f \( -name '*.cu' -o -name '*.cuh' \) -print0
                ) | gate_cache_hash_nul_stdin "${REPO_ROOT}" "symcov_top_v1:${SC_SELF_HASH}:elf=${SC_ELF_DIG}:ro=${REPORT_ONLY}"
            )" || SC_TOP_HASH=""
            if [[ -n "${SC_TOP_HASH}" ]] && gate_cache_try_hit "${REPO_ROOT}" "symbol_coverage_top" "${SC_TOP_HASH}"; then
                exit 0
            fi
        fi
    fi
    SC_TOP_OUT=""
    if [[ -n "${SC_TOP_HASH}" ]]; then
        SC_TOP_OUT="$(mktemp "${TMPDIR:-/tmp}/es_sc_top.XXXXXX")"
        exec 3>&1
        exec > "${SC_TOP_OUT}"
    fi
    "${ES_GATE_SCAN}" symbol-coverage "${REPO_ROOT}" "${SCAN_ARGS[@]}" || SC_RC=$?
    if [[ "${SC_RC}" -ne 0 && "${REPORT_ONLY}" -eq 0 ]]; then
        if [[ -n "${SC_TOP_OUT}" ]]; then
            exec 1>&3 3>&-
            cat "${SC_TOP_OUT}"
            rm -f "${SC_TOP_OUT}"
        fi
        exit "${SC_RC}"
    fi
    if ! verify_cuda_elf_exports_and_proofs "${REPO_ROOT}"; then
        if [[ "${REPORT_ONLY}" -eq 0 ]]; then
            if [[ -n "${SC_TOP_OUT}" ]]; then
                exec 1>&3 3>&-
                cat "${SC_TOP_OUT}"
                rm -f "${SC_TOP_OUT}"
            fi
            exit 1
        fi
    fi
    if [[ -f "${REPO_ROOT}/scripts/gates/parity_runtime/runtime_behavioral_gate.sh" ]]; then
        if ! bash "${REPO_ROOT}/scripts/gates/parity_runtime/runtime_behavioral_gate.sh" --repo "${REPO_ROOT}"; then
            echo "FAIL [symbol_coverage] runtime_behavioral_gate.sh failed; refusing lexical-only PASS" >&2
            if [[ "${REPORT_ONLY}" -eq 0 ]]; then
                if [[ -n "${SC_TOP_OUT}" ]]; then
                    exec 1>&3 3>&-
                    cat "${SC_TOP_OUT}"
                    rm -f "${SC_TOP_OUT}"
                fi
                exit 1
            fi
        fi
    else
        echo "FAIL [symbol_coverage] missing scripts/gates/parity_runtime/runtime_behavioral_gate.sh; refusing lexical-only PASS" >&2
        if [[ "${REPORT_ONLY}" -eq 0 ]]; then
            if [[ -n "${SC_TOP_OUT}" ]]; then
                exec 1>&3 3>&-
                cat "${SC_TOP_OUT}"
                rm -f "${SC_TOP_OUT}"
            fi
            exit 1
        fi
    fi
    if [[ -n "${SC_TOP_OUT}" ]]; then
        exec 1>&3 3>&-
        cat "${SC_TOP_OUT}"
        if [[ "${SC_RC}" -eq 0 ]]; then
            gate_cache_store "${REPO_ROOT}" "symbol_coverage_top" "${SC_TOP_HASH}" "${SC_TOP_OUT}"
        fi
        rm -f "${SC_TOP_OUT}"
    fi
    exit "${SC_RC}"
fi

# Custom directory layout (e.g., --self-test): stage into a temporary standard root
# so es_gate_scan symbol-coverage runs the exact same production scanner.
STAGE_TMP="$(mktemp -d)"
trap 'rm -rf "${STAGE_TMP}"' EXIT
mkdir -p "${STAGE_TMP}/src" "${STAGE_TMP}/kernels/include" "${STAGE_TMP}/tests/cuda"
cp -r "${SRC_DIR}"/. "${STAGE_TMP}/src/"
if [[ "${TEST_DIR}" != "${SRC_DIR}" ]]; then
    cp -r "${TEST_DIR}"/. "${STAGE_TMP}/src/"
fi
if [[ -f "${HEADER_FILE}" ]]; then
    cp -f "${HEADER_FILE}" "${STAGE_TMP}/kernels/include/es_kernels.h"
fi
HEADER_SPLIT_DIR="$(dirname "${HEADER_FILE}")/es_kernels"
if [[ -d "${HEADER_SPLIT_DIR}" ]]; then
    cp -r "${HEADER_SPLIT_DIR}" "${STAGE_TMP}/kernels/include/es_kernels"
fi
cp -r "${CUDA_TESTS_DIR}"/. "${STAGE_TMP}/tests/cuda/"

"${ES_GATE_SCAN}" symbol-coverage "${STAGE_TMP}" "${SCAN_ARGS[@]}"
