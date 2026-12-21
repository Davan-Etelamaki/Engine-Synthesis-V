#!/usr/bin/env bash
# check_line_coverage.sh — Measure real executed line coverage via gcc --coverage + gcov.
# Compiles kernels/cpu/es_image_ops_cpu.c with instrumentation into an isolated temp directory,
# links it into src/diffusion/image_ops_exec_test.v, runs the test binary, and reports exact
# executed/executable line counts, percentage, and top uncovered line ranges.
# Zero temporary .gcno/.gcda/.gcov files are left inside the repository.
set -euo pipefail

TMP_DIR=""
cleanup() {
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET_REL="kernels/cpu/es_image_ops_cpu.c"
TEST_REL="src/diffusion/image_ops_exec_test.v"
TARGET_BASE="$(basename "${TARGET_REL}" .c)"
TARGET_FILE="${REPO_ROOT}/${TARGET_REL}"
TEST_FILE="${REPO_ROOT}/${TEST_REL}"
TOP_RANGES=15
MIN_PCT=""
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --top)
            TOP_RANGES="${2:-}"
            [[ "${TOP_RANGES}" =~ ^[0-9]+$ ]] || { echo "FATAL: --top requires a non-negative integer" >&2; exit 2; }
            shift 2
            ;;
        --min-pct)
            MIN_PCT="${2:-}"
            [[ "${MIN_PCT}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FATAL: --min-pct requires a non-negative number" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            echo "Usage: check_line_coverage.sh [--top N] [--min-pct FLOAT] [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "${SELF_TEST}" -eq 1 ]]; then
    self_bin="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    pos_rc=0
    sab_rc=0
    pos_out="$(bash "${self_bin}" --min-pct 0.1 --top 5 2>&1)" || pos_rc=$?
    sab_out="$(bash "${self_bin}" --min-pct 99.9 --top 5 2>&1)" || sab_rc=$?
    if [[ "${pos_rc}" -ne 0 ]] || ! grep -q '^\[PASS\] line coverage ' <<< "${pos_out}"; then
        echo "SELF-TEST FAIL: positive control (--min-pct 0.1) failed (rc=${pos_rc})" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if [[ "${sab_rc}" -ne 1 ]] || ! grep -q '^\[FAIL\] line coverage ' <<< "${sab_out}"; then
        echo "SELF-TEST FAIL: sabotage control (--min-pct 99.9) did not exit 1 with [FAIL] (rc=${sab_rc})" >&2
        printf '%s\n' "${sab_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [positive]: --min-pct 0.1 exited 0"
    echo "SELF-TEST PASS [sabotage]: --min-pct 99.9 exited 1"
    echo "SELF-TEST VERDICT: GREEN"
    exit 0
fi

for cmd in gcc gcov v awk; do
    command -v "${cmd}" >/dev/null 2>&1 || { echo "FATAL: required tool not found: ${cmd}" >&2; exit 1; }
done

[[ -f "${TARGET_FILE}" ]] || { echo "FATAL: target source not found: ${TARGET_FILE}" >&2; exit 1; }
[[ -f "${TEST_FILE}" ]] || { echo "FATAL: test file not found: ${TEST_FILE}" >&2; exit 1; }

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov.XXXXXX")"
COV_WRAP="${TMP_DIR}/gcc_cov_wrap.sh"
OBJ_FILE="${TMP_DIR}/${TARGET_BASE}.o"
GCNO_FILE="${TMP_DIR}/${TARGET_BASE}.gcno"
GCDA_FILE="${TMP_DIR}/${TARGET_BASE}.gcda"
GCOV_OUT="${TMP_DIR}/gcov_stdout.txt"

cat > "${COV_WRAP}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cov_dir="${TMP_DIR}"
target_file="${TARGET_FILE}"
obj_file="${OBJ_FILE}"
inc_args=("-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu")
prev=""
for a in "\$@"; do
    if [[ "\${prev}" == "-I" ]]; then
        inc_args+=("-I" "\${a}")
    elif [[ "\${a}" == -I* ]]; then
        inc_args+=("\${a}")
    fi
    prev="\${a}"
done
has_target=0
args=()
for a in "\$@"; do
    if [[ "\${a}" == "\${target_file}" || "\${a}" == *"/${TARGET_BASE}.c" ]]; then
        has_target=1
        if [[ ! -f "\${obj_file}" ]]; then
            gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-dir="\${cov_dir}" \\
                "\${inc_args[@]}" -c "\${a}" -o "\${obj_file}"
        fi
        args+=("-x" "none" "\${obj_file}")
    else
        args+=("\${a}")
    fi
done
if [[ "\${has_target}" -eq 1 ]]; then
    exec gcc "\${args[@]}" -lgcov
fi
exec gcc "\${args[@]}"
EOF
chmod +x "${COV_WRAP}"

# Run v test using the wrapper so only TARGET_FILE is instrumented and artifacts stay in TMP_DIR.
VTMP="${TMP_DIR}/vtmp" v -cc "${COV_WRAP}" test "${TEST_FILE}" > "${TMP_DIR}/vtest.log" 2>&1 || {
    cat "${TMP_DIR}/vtest.log" >&2
    echo "FATAL: coverage test run failed" >&2
    exit 1
}

[[ -f "${GCNO_FILE}" ]] || { echo "FATAL: missing .gcno artifact: ${GCNO_FILE}" >&2; exit 1; }
GCDA_FOUND="$(find "${TMP_DIR}" -name "*${TARGET_BASE}.gcda" -print -quit)"
[[ -n "${GCDA_FOUND}" && -f "${GCDA_FOUND}" ]] || {
    echo "FATAL: missing .gcda artifact under ${TMP_DIR}" >&2
    exit 1
}
if [[ "${GCDA_FOUND}" != "${GCDA_FILE}" ]]; then
    mv -f "${GCDA_FOUND}" "${GCDA_FILE}"
fi

(
    cd "${TMP_DIR}"
    gcov -o "${TMP_DIR}" "${TARGET_FILE}" > "${GCOV_OUT}" 2>&1
)

GCOV_FILE="${TMP_DIR}/${TARGET_BASE}.c.gcov"
[[ -f "${GCOV_FILE}" ]] || {
    cat "${GCOV_OUT}" >&2
    echo "FATAL: gcov did not produce ${GCOV_FILE}" >&2
    exit 1
}

# Compute exact executed vs total executable lines and top uncovered line ranges from .gcov.
COV_REPORT="$(awk -v target="${TARGET_REL}" -v test_rel="${TEST_REL}" -v top_n="${TOP_RANGES}" '
    BEGIN {
        exec_lines = 0
        total_lines = 0
        in_range = 0
        r_start = 0
        r_end = 0
        n_ranges = 0
    }
    {
        # Format: <count>:<lineno>:<source>
        colon1 = index($0, ":")
        if (colon1 == 0) next
        cnt_str = substr($0, 1, colon1 - 1)
        rest = substr($0, colon1 + 1)
        colon2 = index(rest, ":")
        if (colon2 == 0) next
        lno_str = substr(rest, 1, colon2 - 1)
        gsub(/[ \t]/, "", cnt_str)
        gsub(/[ \t]/, "", lno_str)
        lno = lno_str + 0
        if (lno <= 0) next

        if (cnt_str == "#####" || cnt_str == "=====") {
            total_lines++
            if (!in_range) {
                r_start = lno
                r_end = lno
                in_range = 1
            } else if (lno == r_end + 1) {
                r_end = lno
            } else {
                n_ranges++
                rs[n_ranges] = r_start
                re[n_ranges] = r_end
                rl[n_ranges] = r_end - r_start + 1
                r_start = lno
                r_end = lno
            }
        } else if (cnt_str ~ /^[0-9]+$/) {
            total_lines++
            if ((cnt_str + 0) > 0) {
                exec_lines++
            }
            if (in_range) {
                n_ranges++
                rs[n_ranges] = r_start
                re[n_ranges] = r_end
                rl[n_ranges] = r_end - r_start + 1
                in_range = 0
            }
        }
    }
    END {
        if (in_range) {
            n_ranges++
            rs[n_ranges] = r_start
            re[n_ranges] = r_end
            rl[n_ranges] = r_end - r_start + 1
        }
        pct = (total_lines > 0) ? (100.0 * exec_lines / total_lines) : 0.0
        printf "LINE_COVERAGE target=%s test=%s\n", target, test_rel
        printf "EXECUTED_LINES: %d\n", exec_lines
        printf "TOTAL_EXECUTABLE_LINES: %d\n", total_lines
        printf "UNCOVERED_LINES: %d\n", (total_lines - exec_lines)
        printf "COVERAGE_PCT: %.2f%%\n", pct
        if (n_ranges == 0) {
            print "TOP_UNCOVERED_RANGES: none"
            exit 0
        }
        # Selection sort descending by range length, tie-break by start line ascending.
        for (i = 1; i <= n_ranges; i++) {
            best = i
            for (j = i + 1; j <= n_ranges; j++) {
                if (rl[j] > rl[best] || (rl[j] == rl[best] && rs[j] < rs[best])) {
                    best = j
                }
            }
            if (best != i) {
                t = rs[i]; rs[i] = rs[best]; rs[best] = t
                t = re[i]; re[i] = re[best]; re[best] = t
                t = rl[i]; rl[i] = rl[best]; rl[best] = t
            }
        }
        limit = (top_n < n_ranges) ? top_n : n_ranges
        printf "TOP_UNCOVERED_RANGES (top %d of %d):\n", limit, n_ranges
        for (i = 1; i <= limit; i++) {
            if (rs[i] == re[i]) {
                printf "  L%d (1 line)\n", rs[i]
            } else {
                printf "  L%d-L%d (%d lines)\n", rs[i], re[i], rl[i]
            }
        }
    }
' "${GCOV_FILE}")"
printf '%s\n' "${COV_REPORT}"

if [[ -n "${MIN_PCT}" ]]; then
    COV_PCT="$(awk -F'[ %]+' '/^COVERAGE_PCT:/ { print $2; exit }' <<< "${COV_REPORT}")"
    if [[ -z "${COV_PCT}" ]]; then
        echo "[FAIL] line coverage missing COVERAGE_PCT line" >&2
        exit 1
    fi
    if awk -v p="${COV_PCT}" -v m="${MIN_PCT}" 'BEGIN { exit !(p + 0 < m + 0) }'; then
        echo "[FAIL] line coverage ${COV_PCT}% < min ${MIN_PCT}%" >&2
        exit 1
    fi
    echo "[PASS] line coverage ${COV_PCT}% >= min ${MIN_PCT}%"
fi
