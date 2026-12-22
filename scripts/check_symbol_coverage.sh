#!/usr/bin/env bash
# check_symbol_coverage.sh — Permanent symbol-level coverage gate for Engine-Synthesis-V.
# Pure bash + awk + grep (zero Python, zero external dependencies).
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
# Check 3 (--self-test):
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
            shift 2
            ;;
        --test-dir)
            TEST_DIR="${2:-}"
            [[ -n "${TEST_DIR}" ]] || { echo "FATAL: --test-dir requires an argument" >&2; exit 2; }
            shift 2
            ;;
        --header)
            HEADER_FILE="${2:-}"
            [[ -n "${HEADER_FILE}" ]] || { echo "FATAL: --header requires an argument" >&2; exit 2; }
            shift 2
            ;;
        --cuda-tests-dir)
            CUDA_TESTS_DIR="${2:-}"
            [[ -n "${CUDA_TESTS_DIR}" ]] || { echo "FATAL: --cuda-tests-dir requires an argument" >&2; exit 2; }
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

for req in "${SRC_DIR}" "${TEST_DIR}" "${HEADER_FILE}" "${CUDA_TESTS_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "FATAL: required path missing: ${req}" >&2
        exit 2
    fi
done

WORK_TMP="$(mktemp -d)"
trap 'rm -rf "${WORK_TMP}"' EXIT

OVERALL_FAIL=0

# ---------------------------------------------------------------------------
# Check 1: V Symbol-Level Coverage
# ---------------------------------------------------------------------------
V_SRC_FILES="${WORK_TMP}/v_src_files.txt"
V_TEST_FILES="${WORK_TMP}/v_test_files.txt"
V_PUB_FNS="${WORK_TMP}/v_pub_fns.tsv"
V_TEST_WORDS="${WORK_TMP}/v_test_words.txt"

find "${SRC_DIR}" -type f -name '*.v' ! -name '*_test.v' | sort > "${V_SRC_FILES}"
find "${TEST_DIR}" -type f -name '*_test.v' | sort > "${V_TEST_FILES}"

if [[ ! -s "${V_SRC_FILES}" ]]; then
    echo "FATAL: no non-test .v files found under ${SRC_DIR}" >&2
    exit 2
fi

# Extract `pub fn` declarations: `^pub fn (\([^)]+\) )?([a-zA-Z0-9_]+)\(`
# Output TSV: <rel_dir>\t<rel_file>\t<fn_name>
xargs -r awk -v root="${SRC_DIR}" '
BEGIN {
    root_len = length(root)
    if (substr(root, root_len, 1) != "/") {
        root_prefix = root "/"
    } else {
        root_prefix = root
    }
    plen = length(root_prefix)
}
/^pub fn (\([^)]+\) )?[a-zA-Z0-9_]+\(/ {
    line = $0
    sub(/^pub fn /, "", line)
    sub(/^\([^)]+\) /, "", line)
    if (match(line, /^[a-zA-Z0-9_]+/)) {
        fn = substr(line, RSTART, RLENGTH)
        rel = FILENAME
        if (substr(rel, 1, plen) == root_prefix) {
            rel = substr(rel, plen + 1)
        }
        dir = rel
        if (index(dir, "/") > 0) {
            sub(/\/[^\/]+$/, "", dir)
        } else {
            dir = "."
        }
        print dir "\t" rel "\t" fn
    }
}
' < "${V_SRC_FILES}" | sort -u > "${V_PUB_FNS}"

V_PUB_TOTAL=$(wc -l < "${V_PUB_FNS}" | tr -d ' ')
if [[ "${V_PUB_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 pub fn symbols from ${SRC_DIR} (extractor broken)" >&2
    exit 2
fi

# Extract all whole-word identifier tokens from non-comment, non-string-literal code in *_test.v
: > "${V_TEST_WORDS}"
if [[ -s "${V_TEST_FILES}" ]]; then
    xargs -r awk '
    BEGIN { in_blk = 0; str_q = ""; str_raw = 0 }
    FNR == 1 { in_blk = 0; str_q = ""; str_raw = 0 }
    {
        line = $0
        n = length(line)
        out = ""
        i = 1
        while (i <= n) {
            c = substr(line, i, 1)
            c2 = (i < n) ? substr(line, i, 2) : ""
            if (in_blk) {
                if (c2 == "*/") { in_blk = 0; i += 2; continue }
                i++; continue
            }
            if (str_q != "") {
                if (!str_raw && c == "\\") { i += 2; continue }
                if (c == str_q) { str_q = ""; str_raw = 0; out = out " " }
                i++; continue
            }
            if (c2 == "//") {
                break
            }
            if (c2 == "/*") {
                in_blk = 1; i += 2; continue
            }
            if (c == "r" && i < n) {
                nxt = substr(line, i + 1, 1)
                if (nxt == "\x27" || nxt == "\"") {
                    prev = (i > 1) ? substr(line, i - 1, 1) : ""
                    if (prev !~ /[a-zA-Z0-9_]/) {
                        str_q = nxt
                        str_raw = 1
                        out = out " "
                        i += 2
                        continue
                    }
                }
            }
            if (c == "\x27" || c == "\"" || c == "`") {
                str_q = c
                str_raw = 0
                out = out " "
                i++
                continue
            }
            out = out c
            i++
        }
        while (match(out, /[a-zA-Z0-9_]+/)) {
            w = substr(out, RSTART, RLENGTH)
            if (!(w in seen)) {
                seen[w] = 1
                print w
            }
            out = substr(out, RSTART + RLENGTH)
        }
    }
    ' < "${V_TEST_FILES}" > "${V_TEST_WORDS}"
fi

V_MISSING="${WORK_TMP}/v_missing.txt"
V_DIR_STATS="${WORK_TMP}/v_dir_stats.txt"

awk -F '\t' -v missing_out="${V_MISSING}" '
NR == FNR {
    tested[$1] = 1
    next
}
{
    dir = $1
    rel = $2
    fn  = $3
    dir_total[dir]++
    total++
    if (fn in tested) {
        dir_cov[dir]++
        covered++
    } else {
        print rel ":" fn > missing_out
    }
}
END {
    for (d in dir_total) {
        c = (d in dir_cov) ? dir_cov[d] : 0
        printf "  %-28s %4d/%-4d\n", d, c, dir_total[d]
    }
}
' "${V_TEST_WORDS}" "${V_PUB_FNS}" | sort > "${V_DIR_STATS}"

: >> "${V_MISSING}"
V_MISSING_COUNT=$(wc -l < "${V_MISSING}" | tr -d ' ')
V_COVERED=$((V_PUB_TOTAL - V_MISSING_COUNT))

echo "=== Check 1: V Symbol-Level Coverage (pub fn) ==="
cat "${V_DIR_STATS}"
echo "  TOTAL V pub fn: ${V_COVERED}/${V_PUB_TOTAL} (missing: ${V_MISSING_COUNT})"

if [[ "${V_MISSING_COUNT}" -gt 0 ]]; then
    echo "  Uncovered V pub fn (file:fn):"
    sed 's/^/    /' "${V_MISSING}"
    OVERALL_FAIL=1
fi

# ---------------------------------------------------------------------------
# Check 2: CUDA Kernel Test Depth (es_* in es_kernels.h vs tests/cuda/**/test_*.cu)
# ---------------------------------------------------------------------------
CUDA_EXPORTS="${WORK_TMP}/cuda_exports.txt"
CUDA_TEST_FILES="${WORK_TMP}/cuda_test_files.txt"
CUDA_COVERED_SYMS="${WORK_TMP}/cuda_covered_syms.txt"
CUDA_NO_ASSERT_FILES="${WORK_TMP}/cuda_no_assert_files.txt"

# Extract exported es_* function names from HEADER_FILE and sibling es_kernels/*.h (ignoring comments, #define, typedef)
HEADER_FILES=("${HEADER_FILE}")
HEADER_SPLIT_DIR="$(dirname "${HEADER_FILE}")/es_kernels"
if [[ -d "${HEADER_SPLIT_DIR}" ]]; then
    for _hf in "${HEADER_SPLIT_DIR}"/*.h; do
        [[ -f "${_hf}" ]] && HEADER_FILES+=("${_hf}")
    done
fi
awk '
BEGIN { in_blk = 0 }
{
    line = $0
    out = ""
    while (length(line) > 0) {
        if (in_blk) {
            idx = index(line, "*/")
            if (idx == 0) { line = ""; break }
            line = substr(line, idx + 2)
            in_blk = 0
        } else {
            idx_blk = index(line, "/*")
            idx_sl  = index(line, "//")
            if (idx_sl > 0 && (idx_blk == 0 || idx_sl < idx_blk)) {
                out = out substr(line, 1, idx_sl - 1)
                line = ""
                break
            } else if (idx_blk > 0) {
                out = out substr(line, 1, idx_blk - 1)
                line = substr(line, idx_blk + 2)
                in_blk = 1
            } else {
                out = out line
                line = ""
                break
            }
        }
    }
    if (out ~ /^[[:space:]]*#/ || out ~ /typedef/) {
        next
    }
    if (match(out, /es_[a-zA-Z0-9_]+[[:space:]]*\(/)) {
        sym = substr(out, RSTART, RLENGTH)
        sub(/[[:space:]]*\($/, "", sym)
        print sym
    }
}
' "${HEADER_FILES[@]}" | sort -u > "${CUDA_EXPORTS}"

CUDA_EXPORT_TOTAL=$(wc -l < "${CUDA_EXPORTS}" | tr -d ' ')
if [[ "${CUDA_EXPORT_TOTAL}" -eq 0 ]]; then
    echo "FATAL: extracted 0 es_* exports from ${HEADER_FILE} (extractor broken)" >&2
    exit 2
fi

find "${CUDA_TESTS_DIR}" -type f -name 'test_*.cu' | sort > "${CUDA_TEST_FILES}"
: > "${CUDA_COVERED_SYMS}"
: > "${CUDA_NO_ASSERT_FILES}"

while IFS= read -r cu_file; do
    [[ -n "${cu_file}" ]] || continue
    # Strip C/C++ comments and string/char literals into a per-file clean buffer,
    # check for assertion patterns, and extract invoked es_* calls (`es_foo(`).
    cu_clean="${WORK_TMP}/cu_clean.txt"
    awk '
    BEGIN { in_blk = 0; str_q = "" }
    {
        line = $0
        n = length(line)
        out = ""
        i = 1
        while (i <= n) {
            c = substr(line, i, 1)
            c2 = (i < n) ? substr(line, i, 2) : ""
            if (in_blk) {
                if (c2 == "*/") { in_blk = 0; i += 2; continue }
                i++; continue
            }
            if (str_q != "") {
                if (c == "\\") { i += 2; continue }
                if (c == str_q) { str_q = ""; out = out " " }
                i++; continue
            }
            if (c2 == "//") {
                break
            }
            if (c2 == "/*") {
                in_blk = 1; i += 2; continue
            }
            if (c == "\"" || c == "\x27") {
                str_q = c
                out = out " "
                i++
                continue
            }
            out = out c
            i++
        }
        print out
    }
    ' "${cu_file}" > "${cu_clean}"

    if grep -qE '(\b([A-Z0-9_]*CHECK[A-Z0-9_]*|assert|[A-Z0-9_]*ASSERT[A-Z0-9_]*|[A-Z0-9_]*FAIL[A-Z0-9_]*|max_err|max_abs|rel_l2|tol|err|[A-Z0-9_]*EXPECT[A-Z0-9_]*)\b|exit[[:space:]]*\([[:space:]]*1[[:space:]]*\))' "${cu_clean}"; then
        awk '
        {
            s = $0
            while (match(s, /es_[a-zA-Z0-9_]+[[:space:]]*\(/)) {
                sym = substr(s, RSTART, RLENGTH)
                sub(/[[:space:]]*\($/, "", sym)
                print sym
                s = substr(s, RSTART + RLENGTH)
            }
        }
        ' "${cu_clean}" >> "${CUDA_COVERED_SYMS}"
    else
        echo "${cu_file}" >> "${CUDA_NO_ASSERT_FILES}"
    fi
done < "${CUDA_TEST_FILES}"

sort -u -o "${CUDA_COVERED_SYMS}" "${CUDA_COVERED_SYMS}"

CUDA_MISSING="${WORK_TMP}/cuda_missing.txt"
awk '
NR == FNR {
    cov[$1] = 1
    next
}
{
    if (!($1 in cov)) {
        print $1
    }
}
' "${CUDA_COVERED_SYMS}" "${CUDA_EXPORTS}" > "${CUDA_MISSING}"

CUDA_MISSING_COUNT=$(wc -l < "${CUDA_MISSING}" | tr -d ' ')
CUDA_COVERED_COUNT=$((CUDA_EXPORT_TOTAL - CUDA_MISSING_COUNT))

echo "=== Check 2: CUDA Kernel Test Depth (es_* in test_*.cu) ==="
echo "  TOTAL CUDA es_* kernels: ${CUDA_COVERED_COUNT}/${CUDA_EXPORT_TOTAL} (missing: ${CUDA_MISSING_COUNT})"

if [[ -s "${CUDA_NO_ASSERT_FILES}" ]]; then
    echo "  WARNING: CUDA test files without recognized assertions (excluded from coverage):"
    sed 's/^/    /' "${CUDA_NO_ASSERT_FILES}"
    OVERALL_FAIL=1
fi

if [[ "${CUDA_MISSING_COUNT}" -gt 0 ]]; then
    echo "  Uncovered CUDA es_* kernels:"
    sed 's/^/    /' "${CUDA_MISSING}"
    OVERALL_FAIL=1
fi

if [[ "${OVERALL_FAIL}" -ne 0 ]]; then
    if [[ "${REPORT_ONLY}" -eq 1 ]]; then
        echo "VERDICT: REPORT-ONLY (gaps remain: V=${V_MISSING_COUNT}, CUDA=${CUDA_MISSING_COUNT})"
        exit 0
    fi
    echo "VERDICT: RED (symbol-level coverage gaps: V=${V_MISSING_COUNT}, CUDA=${CUDA_MISSING_COUNT})" >&2
    exit 1
fi

echo "VERDICT: GREEN (V=${V_COVERED}/${V_PUB_TOTAL}, CUDA=${CUDA_COVERED_COUNT}/${CUDA_EXPORT_TOTAL})"
exit 0
