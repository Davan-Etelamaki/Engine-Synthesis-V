#!/usr/bin/env bash
# check_line_coverage.sh — Measure real executed line coverage via gcc --coverage + gcov.
# Compiles kernels/cpu/es_image_ops_cpu.c with instrumentation into an isolated temp directory,
# links it across all image-ops CPU test suites, merges per-run .gcda files, and reports exact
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
TEST_RELS=(
    "src/diffusion/image_ops_exec_test.v"
    "src/server/image_ops_test.v"
    "src/diffusion/image_compositing_test.v"
    "src/diffusion/image_mask_test.v"
    "src/diffusion/image_context_crop_test.v"
)
TARGET_BASE="$(basename "${TARGET_REL}" .c)"
TARGET_FILE="${REPO_ROOT}/${TARGET_REL}"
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

for cmd in gcc gcov gcov-tool v awk; do
    command -v "${cmd}" >/dev/null 2>&1 || { echo "FATAL: required tool not found: ${cmd}" >&2; exit 1; }
done

[[ -f "${TARGET_FILE}" ]] || { echo "FATAL: target source not found: ${TARGET_FILE}" >&2; exit 1; }
TEST_FILES=()
for rel in "${TEST_RELS[@]}"; do
    tf="${REPO_ROOT}/${rel}"
    [[ -f "${tf}" ]] || { echo "FATAL: test file not found: ${tf}" >&2; exit 1; }
    TEST_FILES+=("${tf}")
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov.XXXXXX")"
COV_WRAP="${TMP_DIR}/gcc_cov_wrap.sh"
OBJ_FILE="${TMP_DIR}/${TARGET_BASE}.o"
GCNO_FILE="${TMP_DIR}/${TARGET_BASE}.gcno"
GCDA_FILE="${TMP_DIR}/${TARGET_BASE}.gcda"
GCOV_OUT="${TMP_DIR}/gcov_stdout.txt"

# Pre-compile the instrumented object once so parallel test builds never race on OBJ_FILE/GCNO_FILE.
# Omit -fprofile-dir so the default .gcda path is OBJ_FILE's directory, redirected cleanly via GCOV_PREFIX.
gcc -O0 -fprofile-arcs -ftest-coverage \
    "-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu" \
    -c "${TARGET_FILE}" -o "${OBJ_FILE}"
[[ -f "${GCNO_FILE}" ]] || { echo "FATAL: missing .gcno artifact: ${GCNO_FILE}" >&2; exit 1; }

cat > "${COV_WRAP}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
target_file="${TARGET_FILE}"
obj_file="${OBJ_FILE}"
has_target=0
args=()
for a in "\$@"; do
    if [[ "\${a}" == "\${target_file}" || "\${a}" == *"/${TARGET_BASE}.c" ]]; then
        has_target=1
        args+=("-x" "none" "\${obj_file}")
    else
        args+=("\${a}")
    fi
done
if [[ "\${has_target}" -eq 1 ]]; then
    if [[ -n "\${ES_COV_LINK_FLAG:-}" ]]; then
        : > "\${ES_COV_LINK_FLAG}"
    fi
    exec gcc "\${args[@]}" -lgcov
fi
exec gcc "\${args[@]}"
EOF
chmod +x "${COV_WRAP}"

# Run all image-ops CPU tests in parallel, each writing its .gcda into an isolated GCOV_PREFIX dir.
declare -a PIDS=()
declare -a RUN_DIRS=()
for i in "${!TEST_FILES[@]}"; do
    run_dir="${TMP_DIR}/run_${i}"
    mkdir -p "${run_dir}" "${run_dir}/vtmp"
    RUN_DIRS+=("${run_dir}")
    (
        (
            cd "${REPO_ROOT}"
            ES_COV_LINK_FLAG="${run_dir}/.linked" \
            GCOV_PREFIX="${run_dir}" \
            GCOV_PREFIX_STRIP=0 \
            VTMP="${run_dir}/vtmp" \
            v -enable-globals -path "src:@vlib:@vmodules" -cc "${COV_WRAP}" test -timeout 30 "${TEST_RELS[${i}]}" > "${run_dir}/vtest.log" 2>&1
        )
    ) &
    PIDS+=("$!")
done

FAIL_COUNT=0
LINKED_RELS=()
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[${i}]}"; then
        echo "FATAL: coverage test run failed: ${TEST_RELS[${i}]}" >&2
        cat "${RUN_DIRS[${i}]}/vtest.log" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    elif [[ -f "${RUN_DIRS[${i}]}/.linked" ]]; then
        LINKED_RELS+=("${TEST_RELS[${i}]}")
    fi
done
if [[ "${FAIL_COUNT}" -ne 0 ]]; then
    exit 1
fi

GCDA_LIST=()
for i in "${!RUN_DIRS[@]}"; do
    found="$(find "${RUN_DIRS[${i}]}" -name "${TARGET_BASE}.gcda" -print -quit)"
    if [[ -n "${found}" && -f "${found}" ]]; then
        GCDA_LIST+=("${found}")
    fi
done
if [[ "${#GCDA_LIST[@]}" -eq 0 ]]; then
    echo "FATAL: missing .gcda artifacts across all test runs under ${TMP_DIR}" >&2
    exit 1
fi

# Merge per-test .gcda profiles into a single GCDA_FILE via gcov-tool.
if [[ "${#GCDA_LIST[@]}" -eq 1 ]]; then
    mv -f "${GCDA_LIST[0]}" "${GCDA_FILE}"
else
    acc_dir="${TMP_DIR}/merge_0"
    mkdir -p "${acc_dir}"
    cp -f "${GCDA_LIST[0]}" "${acc_dir}/${TARGET_BASE}.gcda"
    for ((i = 1; i < ${#GCDA_LIST[@]}; i++)); do
        next_in="${TMP_DIR}/merge_in_${i}"
        next_out="${TMP_DIR}/merge_${i}"
        mkdir -p "${next_in}" "${next_out}"
        cp -f "${GCDA_LIST[${i}]}" "${next_in}/${TARGET_BASE}.gcda"
        gcov-tool merge "${acc_dir}" "${next_in}" -o "${next_out}" > "${TMP_DIR}/merge_${i}.log" 2>&1 || {
            cat "${TMP_DIR}/merge_${i}.log" >&2
            echo "FATAL: gcov-tool merge failed on ${GCDA_LIST[${i}]}" >&2
            exit 1
        }
        acc_dir="${next_out}"
    done
    mv -f "${acc_dir}/${TARGET_BASE}.gcda" "${GCDA_FILE}"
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

TESTS_SUMMARY="$(IFS=,; echo "${TEST_RELS[*]}")"
LINKED_SUMMARY="$(IFS=,; echo "${LINKED_RELS[*]}")"

# Build a line -> enclosing C function name table from TARGET_FILE, then compute exact coverage.
FUNC_MAP="${TMP_DIR}/func_map.txt"
awk '
    BEGIN {
        brace = 0
        cur_fn = "<file-scope>"
        pending_fn = ""
        pending_line = 0
    }
    {
        line = $0
        # Capture top-level C function name right before its opening brace.
        if (brace == 0) {
            stripped = line
            sub(/\/\/.*$/, "", stripped)
            if (stripped ~ /^[[:alpha:]_].*\(/ && stripped !~ /;[[:space:]]*$/) {
                head = stripped
                sub(/\(.*$/, "", head)
                sub(/[[:space:]*]+$/, "", head)
                n = split(head, parts, /[[:space:]*]+/)
                cand = parts[n]
                if (cand ~ /^[[:alpha:]_][[:alnum:]_]*$/ && cand != "if" && cand != "for" && cand != "while" && cand != "switch" && cand != "sizeof" && cand != "typedef" && cand != "struct") {
                    pending_fn = cand
                    pending_line = NR
                }
            }
            if (index(stripped, "{") > 0 && pending_fn != "" && (NR - pending_line) <= 12) {
                cur_fn = pending_fn
                pending_fn = ""
                printf "%d\t%s\n", NR, cur_fn
            }
        }
        # Track brace depth roughly (ignoring comments/strings).
        s = line
        sub(/\/\/.*$/, "", s)
        gsub(/"([^"\\]|\\.)*"/, "", s)
        gsub(/'\''([^'\''\\]|\\.)*'\''/, "", s)
        ob = gsub(/\{/, "{", s)
        cb = gsub(/\}/, "}", s)
        brace += ob - cb
        if (brace <= 0) {
            brace = 0
        }
    }
' "${TARGET_FILE}" > "${FUNC_MAP}"

# Compute exact executed vs total executable lines and top uncovered line ranges from .gcov.
COV_REPORT="$(awk -v target="${TARGET_REL}" -v test_rel="${TESTS_SUMMARY}" -v linked_rel="${LINKED_SUMMARY}" -v top_n="${TOP_RANGES}" -v func_map="${FUNC_MAP}" '
    BEGIN {
        n_fn = 0
        while ((getline fl < func_map) > 0) {
            tab = index(fl, "\t")
            if (tab > 0) {
                n_fn++
                fn_start[n_fn] = substr(fl, 1, tab - 1) + 0
                fn_name[n_fn] = substr(fl, tab + 1)
            }
        }
        close(func_map)
        exec_lines = 0
        total_lines = 0
        in_range = 0
        r_start = 0
        r_end = 0
        n_ranges = 0
    }
    function lookup_fn(lno,    k, res) {
        res = "<unknown>"
        for (k = 1; k <= n_fn; k++) {
            if (fn_start[k] <= lno) {
                res = fn_name[k]
            } else {
                break
            }
        }
        return res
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
        printf "LINE_COVERAGE target=%s tests=%s\n", target, test_rel
        printf "LINKED_TESTS: %s\n", linked_rel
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
            fn = lookup_fn(rs[i])
            if (rs[i] == re[i]) {
                printf "  L%d (1 line) [%s]\n", rs[i], fn
            } else {
                printf "  L%d-L%d (%d lines) [%s]\n", rs[i], re[i], rl[i], fn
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
