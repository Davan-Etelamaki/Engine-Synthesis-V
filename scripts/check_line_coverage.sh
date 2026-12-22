#!/usr/bin/env bash
# check_line_coverage.sh — Measure real executed line coverage via gcc --coverage + gcov.
# Compiles target kernels/cpu/*.c file(s) with atomic gcov instrumentation into an isolated
# temp directory, links across matching V test suites, merges per-run .gcda files, and reports
# exact executed/executable line counts, percentage, and top uncovered line ranges.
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

# Default targets es_image_ops_cpu.c to stay inside fast_verify.sh's 120s budget;
# check_full_coverage_gate.sh invokes --target all to enforce all kernels/cpu/*.c files.
TARGET_ARG="es_image_ops_cpu.c"
TOP_RANGES=15
MIN_PCT=""
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET_ARG="${2:-}"
            [[ -n "${TARGET_ARG}" ]] || { echo "FATAL: --target requires a basename or 'all'" >&2; exit 2; }
            shift 2
            ;;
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
            echo "Usage: check_line_coverage.sh [--target <basename|all>] [--top N] [--min-pct FLOAT] [--self-test]"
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
    sab_rc_out="$(bash "${self_bin}" --min-pct 99.9 --top 5 2>&1)" || sab_rc=$?
    if [[ "${pos_rc}" -ne 0 ]] || ! grep -q '^\[PASS\] line coverage ' <<< "${pos_out}"; then
        echo "SELF-TEST FAIL: positive control (--min-pct 0.1) failed (rc=${pos_rc})" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if ! grep -q '^BRANCH_COVERAGE: ' <<< "${pos_out}" || ! grep -q '^BRANCH_PCT: ' <<< "${pos_out}"; then
        echo "SELF-TEST FAIL: positive control missing BRANCH_COVERAGE:/BRANCH_PCT: output" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if [[ "${sab_rc}" -ne 1 ]] || ! grep -q '^\[FAIL\] line coverage ' <<< "${sab_rc_out}"; then
        echo "SELF-TEST FAIL: sabotage control (--min-pct 99.9) did not exit 1 with [FAIL] (rc=${sab_rc})" >&2
        printf '%s\n' "${sab_rc_out}" >&2
        exit 1
    fi

    # Isolated sabotage repo for unlinked / missing-.gcda / failing-V-test proofs.
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov_selftest.XXXXXX")"
    st_repo="${TMP_DIR}/repo"
    st_bin="${TMP_DIR}/fake_bin"
    mkdir -p "${st_repo}/scripts" "${st_repo}/kernels/cpu" "${st_repo}/src/diffusion" "${st_repo}/src/server" "${st_bin}"
    cp -f "${self_bin}" "${st_repo}/scripts/check_line_coverage.sh"
    chmod +x "${st_repo}/scripts/check_line_coverage.sh"
    cat > "${st_repo}/kernels/cpu/es_image_ops_cpu.c" <<'EOF'
int es_cov_st_fn(int x) {
    if (x > 0) {
        return x + 1;
    }
    return 0;
}
EOF
    for st_test in \
        "src/diffusion/image_ops_exec_test.v" \
        "src/diffusion/image_ops_edge_test.v" \
        "src/server/image_ops_test.v" \
        "src/diffusion/image_compositing_test.v" \
        "src/diffusion/image_mask_test.v" \
        "src/diffusion/image_context_crop_test.v"; do
        : > "${st_repo}/${st_test}"
    done
    cat > "${st_bin}/v" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
case "${ES_ST_FAKE_V_MODE:-}" in
    unlinked)
        exit 0
        ;;
    no_gcda)
        if [[ -n "${ES_COV_LINK_FLAG:-}" ]]; then
            : > "${ES_COV_LINK_FLAG}"
        fi
        exit 0
        ;;
    fail)
        echo "simulated v test failure" >&2
        exit 1
        ;;
    *)
        echo "invalid fake v mode: ${ES_ST_FAKE_V_MODE:-}" >&2
        exit 2
        ;;
esac
EOF
    chmod +x "${st_bin}/v"

    st_unlinked_rc=0
    st_unlinked_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=unlinked bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_unlinked_rc=$?
    if [[ "${st_unlinked_rc}" -ne 1 ]] || ! grep -q '^FATAL: explicitly mapped test did not link ' <<< "${st_unlinked_out}"; then
        echo "SELF-TEST FAIL: sabotage control (unlinked test) did not exit 1 with FATAL link error (rc=${st_unlinked_rc})" >&2
        printf '%s\n' "${st_unlinked_out}" >&2
        exit 1
    fi

    st_nogcda_rc=0
    st_nogcda_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=no_gcda bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_nogcda_rc=$?
    if [[ "${st_nogcda_rc}" -ne 1 ]] || ! grep -q '^FATAL: explicitly mapped test did not produce .*\.gcda:' <<< "${st_nogcda_out}"; then
        echo "SELF-TEST FAIL: sabotage control (missing .gcda) did not exit 1 with FATAL missing-.gcda error (rc=${st_nogcda_rc})" >&2
        printf '%s\n' "${st_nogcda_out}" >&2
        exit 1
    fi

    st_vfail_rc=0
    st_vfail_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=fail bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_vfail_rc=$?
    if [[ "${st_vfail_rc}" -ne 1 ]] || ! grep -q '^FATAL: coverage test run failed:' <<< "${st_vfail_out}"; then
        echo "SELF-TEST FAIL: sabotage control (failing V test) did not exit 1 with FATAL test failure (rc=${st_vfail_rc})" >&2
        printf '%s\n' "${st_vfail_out}" >&2
        exit 1
    fi

    echo "SELF-TEST PASS [positive]: --min-pct 0.1 exited 0 (LINE_COVERAGE + BRANCH_COVERAGE + BRANCH_PCT)"
    echo "SELF-TEST PASS [sabotage]: --min-pct 99.9 exited 1"
    echo "SELF-TEST PASS [sabotage]: unlinked test exited 1"
    echo "SELF-TEST PASS [sabotage]: missing .gcda exited 1"
    echo "SELF-TEST PASS [sabotage]: failing V test exited 1"
    echo "SELF-TEST VERDICT: GREEN"
    exit 0
fi

for cmd in gcc gcov gcov-tool v awk find sort grep; do
    command -v "${cmd}" >/dev/null 2>&1 || { echo "FATAL: required tool not found: ${cmd}" >&2; exit 1; }
done

resolve_tests_for_target() {
    local target_base="$1"
    local -n out_arr="$2"
    local -n out_explicit="$3"
    out_arr=()
    out_explicit=0
    case "${target_base}" in
        es_image_ops_cpu)
            out_explicit=1
            out_arr=(
                "src/diffusion/image_ops_exec_test.v"
                "src/diffusion/image_ops_edge_test.v"
                "src/server/image_ops_test.v"
                "src/diffusion/image_compositing_test.v"
                "src/diffusion/image_mask_test.v"
                "src/diffusion/image_context_crop_test.v"
            )
            ;;
        es_cpu_kernels)
            out_explicit=1
            out_arr=(
                "src/model/cpu_gemv_proof_test.v"
                "src/model/turkowski_invsqrt_proof_test.v"
            )
            ;;
        es_preproc_kernels)
            out_explicit=1
            out_arr=(
                "src/diffusion/preproc_neural_test.v"
                "src/diffusion/preproc_openpose_seg_test.v"
                "src/diffusion/controlnet_preproc_test.v"
            )
            ;;
        *)
            # Dynamic fallback: discover V tests calling C.es_* functions declared in matching header.
            local hdr="${REPO_ROOT}/kernels/include/${target_base}.h"
            if [[ -f "${hdr}" ]]; then
                local sym
                local sym_re=""
                while IFS= read -r sym; do
                    [[ -n "${sym}" ]] || continue
                    if [[ -z "${sym_re}" ]]; then
                        sym_re="C\\.${sym}\\b"
                    else
                        sym_re="${sym_re}|C\\.${sym}\\b"
                    fi
                done < <(awk '/es_[[:alnum:]_]+[[:space:]]*\(/ { match($0, /es_[[:alnum:]_]+/); print substr($0, RSTART, RLENGTH) }' "${hdr}" | sort -u)
                if [[ -n "${sym_re}" ]]; then
                    local rel
                    while IFS= read -r rel; do
                        [[ -n "${rel}" ]] && out_arr+=("${rel}")
                    done < <(cd "${REPO_ROOT}" && grep -rlE "${sym_re}" src --include='*_test.v' --exclude='*_gpu_test.v' 2>/dev/null | sort)
                fi
            fi
            ;;
    esac
}

TARGET_RELS=()
if [[ "${TARGET_ARG}" == "all" ]]; then
    while IFS= read -r rel; do
        [[ -n "${rel}" ]] && TARGET_RELS+=("${rel}")
    done < <(cd "${REPO_ROOT}" && find kernels/cpu -maxdepth 1 -name '*.c' | sort)
    [[ "${#TARGET_RELS[@]}" -gt 0 ]] || { echo "FATAL: no kernels/cpu/*.c targets found" >&2; exit 1; }
else
    norm_base="$(basename "${TARGET_ARG}" .c)"
    norm_rel="kernels/cpu/${norm_base}.c"
    [[ -f "${REPO_ROOT}/${norm_rel}" ]] || { echo "FATAL: target source not found: ${REPO_ROOT}/${norm_rel}" >&2; exit 2; }
    TARGET_RELS+=("${norm_rel}")
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov.XXXXXX")"

measure_target() {
    local target_rel="$1"
    local target_base
    target_base="$(basename "${target_rel}" .c)"
    local target_file="${REPO_ROOT}/${target_rel}"
    [[ -f "${target_file}" ]] || { echo "FATAL: target source not found: ${target_file}" >&2; return 1; }

    local -a test_rels=()
    local mapped_explicit=0
    resolve_tests_for_target "${target_base}" test_rels mapped_explicit
    if [[ "${#test_rels[@]}" -eq 0 ]]; then
        echo "FATAL: no V test files mapped or discovered for ${target_rel}" >&2
        return 1
    fi

    local -a test_files=()
    local rel tf
    for rel in "${test_rels[@]}"; do
        tf="${REPO_ROOT}/${rel}"
        [[ -f "${tf}" ]] || { echo "FATAL: test file not found: ${tf}" >&2; return 1; }
        test_files+=("${tf}")
    done

    local target_tmp="${TMP_DIR}/${target_base}"
    mkdir -p "${target_tmp}"
    local cov_wrap="${target_tmp}/gcc_cov_wrap.sh"
    local obj_file="${target_tmp}/${target_base}.o"
    local gcno_file="${target_tmp}/${target_base}.gcno"
    local gcda_file="${target_tmp}/${target_base}.gcda"
    local gcov_out="${target_tmp}/gcov_stdout.txt"

    # Pre-compile the instrumented object once so parallel test builds never race on obj_file/gcno_file.
    # Omit -fprofile-dir so the default .gcda path is obj_file's directory, redirected cleanly via GCOV_PREFIX.
    gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic \
        "-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu" \
        -c "${target_file}" -o "${obj_file}"
    [[ -f "${gcno_file}" ]] || { echo "FATAL: missing .gcno artifact: ${gcno_file}" >&2; return 1; }

    cat > "${cov_wrap}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
target_file="${target_file}"
obj_file="${obj_file}"
has_target=0
args=()
for a in "\$@"; do
    if [[ "\${a}" == "\${target_file}" || "\${a}" == *"/${target_base}.c" ]]; then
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
    chmod +x "${cov_wrap}"

    # Run all matching tests in parallel, each writing its .gcda into an isolated GCOV_PREFIX dir.
    local -a pids=()
    local -a run_dirs=()
    local i run_dir
    for i in "${!test_files[@]}"; do
        run_dir="${target_tmp}/run_${i}"
        mkdir -p "${run_dir}" "${run_dir}/vtmp"
        run_dirs+=("${run_dir}")
        (
            (
                cd "${REPO_ROOT}"
                ES_COV_LINK_FLAG="${run_dir}/.linked" \
                GCOV_PREFIX="${run_dir}" \
                GCOV_PREFIX_STRIP=0 \
                VTMP="${run_dir}/vtmp" \
                v -enable-globals -path "src:@vlib:@vmodules" -cc "${cov_wrap}" test -timeout 30 "${test_rels[${i}]}" > "${run_dir}/vtest.log" 2>&1
            )
        ) &
        pids+=("$!")
    done

    local fail_count=0
    local -a linked_rels=()
    local -a gcda_list=()
    local found
    for i in "${!pids[@]}"; do
        if ! wait "${pids[${i}]}"; then
            echo "FATAL: coverage test run failed: ${test_rels[${i}]}" >&2
            cat "${run_dirs[${i}]}/vtest.log" >&2
            fail_count=$((fail_count + 1))
            continue
        fi
        if [[ -f "${run_dirs[${i}]}/.linked" ]]; then
            linked_rels+=("${test_rels[${i}]}")
        elif [[ "${mapped_explicit}" -eq 1 ]]; then
            echo "FATAL: explicitly mapped test did not link ${target_rel}: ${test_rels[${i}]}" >&2
            fail_count=$((fail_count + 1))
            continue
        fi
        found="$(find "${run_dirs[${i}]}" -name "${target_base}.gcda" -print -quit)"
        if [[ -n "${found}" && -f "${found}" ]]; then
            gcda_list+=("${found}")
        elif [[ "${mapped_explicit}" -eq 1 ]]; then
            echo "FATAL: explicitly mapped test did not produce ${target_base}.gcda: ${test_rels[${i}]}" >&2
            fail_count=$((fail_count + 1))
        fi
    done
    if [[ "${fail_count}" -ne 0 ]]; then
        return 1
    fi
    if [[ "${#gcda_list[@]}" -eq 0 ]]; then
        echo "FATAL: missing .gcda artifacts across all test runs for ${target_rel} under ${target_tmp}" >&2
        return 1
    fi

    # Merge per-test .gcda profiles into a single gcda_file via gcov-tool.
    if [[ "${#gcda_list[@]}" -eq 1 ]]; then
        mv -f "${gcda_list[0]}" "${gcda_file}"
    else
        local acc_dir="${target_tmp}/merge_0"
        mkdir -p "${acc_dir}"
        cp -f "${gcda_list[0]}" "${acc_dir}/${target_base}.gcda"
        for ((i = 1; i < ${#gcda_list[@]}; i++)); do
            local next_in="${target_tmp}/merge_in_${i}"
            local next_out="${target_tmp}/merge_${i}"
            mkdir -p "${next_in}" "${next_out}"
            cp -f "${gcda_list[${i}]}" "${next_in}/${target_base}.gcda"
            gcov-tool merge "${acc_dir}" "${next_in}" -o "${next_out}" > "${target_tmp}/merge_${i}.log" 2>&1 || {
                cat "${target_tmp}/merge_${i}.log" >&2
                echo "FATAL: gcov-tool merge failed on ${gcda_list[${i}]}" >&2
                return 1
            }
            acc_dir="${next_out}"
        done
        mv -f "${acc_dir}/${target_base}.gcda" "${gcda_file}"
    fi

    (
        cd "${target_tmp}"
        gcov -b -o "${target_tmp}" "${target_file}" > "${gcov_out}" 2>&1
    )

    local gcov_file="${target_tmp}/${target_base}.c.gcov"
    [[ -f "${gcov_file}" ]] || {
        cat "${gcov_out}" >&2
        echo "FATAL: gcov did not produce ${gcov_file}" >&2
        return 1
    }

    local tests_summary linked_summary
    tests_summary="$(IFS=,; echo "${test_rels[*]}")"
    linked_summary="$(IFS=,; echo "${linked_rels[*]}")"

    # Build a line -> enclosing C function name table from target_file, then compute exact coverage.
    local func_map="${target_tmp}/func_map.txt"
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
    ' "${target_file}" > "${func_map}"

    # Compute exact executed vs total executable lines and top uncovered line ranges from .gcov.
    local cov_report
    cov_report="$(awk -v target="${target_rel}" -v test_rel="${tests_summary}" -v linked_rel="${linked_summary}" -v top_n="${TOP_RANGES}" -v func_map="${func_map}" '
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
            branch_total = 0
            branch_exec = 0
            branch_taken = 0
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
        /^branch[[:space:]]+[0-9]+[[:space:]]+/ {
            branch_total++
            if (match($0, /taken[[:space:]]+[0-9]+/)) {
                branch_exec++
                tok = substr($0, RSTART, RLENGTH)
                sub(/^taken[[:space:]]+/, "", tok)
                if ((tok + 0) > 0) {
                    branch_taken++
                }
            }
            next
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
            bpct = (branch_total > 0) ? (100.0 * branch_taken / branch_total) : 0.0
            printf "LINE_COVERAGE target=%s tests=%s\n", target, test_rel
            printf "LINKED_TESTS: %s\n", linked_rel
            printf "EXECUTED_LINES: %d\n", exec_lines
            printf "TOTAL_EXECUTABLE_LINES: %d\n", total_lines
            printf "UNCOVERED_LINES: %d\n", (total_lines - exec_lines)
            printf "COVERAGE_PCT: %.2f%%\n", pct
            printf "BRANCH_COVERAGE: %d/%d (executed %d/%d)\n", branch_taken, branch_total, branch_exec, branch_total
            printf "BRANCH_PCT: %.2f%%\n", bpct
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
    ' "${gcov_file}")"
    printf '%s\n' "${cov_report}"

    if [[ -n "${MIN_PCT}" ]]; then
        local cov_pct
        cov_pct="$(awk -F'[ %]+' '/^COVERAGE_PCT:/ { print $2; exit }' <<< "${cov_report}")"
        if [[ -z "${cov_pct}" ]]; then
            echo "[FAIL] line coverage missing COVERAGE_PCT line for ${target_rel}" >&2
            return 1
        fi
        if awk -v p="${cov_pct}" -v m="${MIN_PCT}" 'BEGIN { exit !(p + 0 < m + 0) }'; then
            echo "[FAIL] line coverage ${cov_pct}% < min ${MIN_PCT}% (${target_rel})" >&2
            return 1
        fi
        echo "[PASS] line coverage ${cov_pct}% >= min ${MIN_PCT}% (${target_rel})"
    fi
}

OVERALL_RC=0
for idx in "${!TARGET_RELS[@]}"; do
    if [[ "${idx}" -gt 0 ]]; then
        echo ""
    fi
    if ! measure_target "${TARGET_RELS[${idx}]}"; then
        OVERALL_RC=1
    fi
done
exit "${OVERALL_RC}"
