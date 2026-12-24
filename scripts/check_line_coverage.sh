#!/usr/bin/env bash
# check_line_coverage.sh — Measure real executed line+branch coverage via gcc --coverage + gcov,
# and real V line coverage via the compiler's native `-coverage <dir>` instrumentation.
# Compiles target kernels/cpu/*.c file(s) with atomic gcov instrumentation into an isolated
# temp directory, links across matching V test suites, merges per-run .gcda files, and reports
# exact executed/executable line counts, branch counts, percentages, and top uncovered ranges.
# `--v-target <rel_test.v>` runs that V test once with `-coverage` and reports real executed V
# source lines from the emitted metadata/counter artifacts. CUDA device-code line/branch
# coverage is explicitly reported as an execution gap (nvcc cannot instrument device counters
# here); it is never claimed as 100%.
# Zero temporary .gcno/.gcda/.gcov/coverage artifacts are left inside the repository.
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
TARGET_ARG="all"
TOP_RANGES=15
MIN_PCT=""
# Repo coverage contract: branch coverage is gated fail-closed at 70.0% by default
# (measured baseline: es_cpu_kernels 75.68%, es_preproc_kernels 77.29%,
# es_image_ops_cpu 89.09%). Configurable via --min-branch-pct but never disabled.
MIN_BRANCH_PCT="70.0"
V_TARGET_REQS=()
MIN_V_PCT=""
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
        --min-branch-pct)
            MIN_BRANCH_PCT="${2:-}"
            [[ "${MIN_BRANCH_PCT}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FATAL: --min-branch-pct requires a non-negative number" >&2; exit 2; }
            shift 2
            ;;
        --v-target)
            [[ -n "${2:-}" ]] || { echo "FATAL: --v-target requires a test path, 'derived', or 'all'" >&2; exit 2; }
            V_TARGET_REQS+=("$2")
            shift 2
            ;;
        --min-v-pct)
            MIN_V_PCT="${2:-}"
            [[ "${MIN_V_PCT}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FATAL: --min-v-pct requires a non-negative number" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            echo "Usage: check_line_coverage.sh [--target <basename|all|none>] [--top N] [--min-pct FLOAT] [--min-branch-pct FLOAT] [--v-target <repo-relative-test.v|derived|all>] [--min-v-pct FLOAT] [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Pure-Bash helpers for collection, ordering, matching, and report construction.
# shellcheck source=lib/line_coverage_helpers.sh
source "${SCRIPT_DIR}/lib/line_coverage_helpers.sh"

if [[ "${SELF_TEST}" -eq 1 ]]; then
    self_bin="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    pos_rc=0
    sab_rc=0
    pos_out="$(bash "${self_bin}" --min-pct 0.1 --top 5 2>&1)" || pos_rc=$?
    sab_rc_out="$(bash "${self_bin}" --min-pct 99.9 --top 5 2>&1)" || sab_rc=$?
    if [[ "${pos_rc}" -ne 0 ]] || ! output_has_line_regex "${pos_out}" '^\[PASS\] line coverage '; then
        echo "SELF-TEST FAIL: positive control (--min-pct 0.1) failed (rc=${pos_rc})" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if ! output_has_line_regex "${pos_out}" '^BRANCH_COVERAGE: ' || ! output_has_line_regex "${pos_out}" '^BRANCH_PCT: '; then
        echo "SELF-TEST FAIL: positive control missing BRANCH_COVERAGE:/BRANCH_PCT: output" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if ! output_has_line_regex "${pos_out}" '^\[PASS\] branch coverage '; then
        echo "SELF-TEST FAIL: positive control missing [PASS] branch coverage (fail-closed branch threshold not enforced)" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi
    if [[ "${sab_rc}" -ne 1 ]] || ! output_has_line_regex "${sab_rc_out}" '^\[FAIL\] line coverage '; then
        echo "SELF-TEST FAIL: sabotage control (--min-pct 99.9) did not exit 1 with [FAIL] (rc=${sab_rc})" >&2
        printf '%s\n' "${sab_rc_out}" >&2
        exit 1
    fi
    sab_br_rc=0
    sab_br_out="$(bash "${self_bin}" --min-branch-pct 99.9 --top 5 2>&1)" || sab_br_rc=$?
    if [[ "${sab_br_rc}" -ne 1 ]] || ! output_has_line_regex "${sab_br_out}" '^\[FAIL\] branch coverage '; then
        echo "SELF-TEST FAIL: sabotage control (--min-branch-pct 99.9) did not exit 1 with [FAIL] branch coverage (rc=${sab_br_rc})" >&2
        printf '%s\n' "${sab_br_out}" >&2
        exit 1
    fi
    if ! output_has_line_regex "${pos_out}" '^COVERAGE_SCOPE: cuda_device_line=UNMEASURED '; then
        echo "SELF-TEST FAIL: positive control missing explicit CUDA execution-gap report" >&2
        printf '%s\n' "${pos_out}" >&2
        exit 1
    fi

    # Isolated sabotage repo for unlinked / missing-.gcda / failing-V-test proofs.
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov_selftest.XXXXXX")"
    st_repo="${TMP_DIR}/repo"
    st_bin="${TMP_DIR}/fake_bin"
    mkdir -p "${st_repo}/scripts/lib" "${st_repo}/kernels/cpu" "${st_repo}/src/diffusion" "${st_repo}/src/server" "${st_bin}"
    cp -f "${self_bin}" "${st_repo}/scripts/check_line_coverage.sh"
    cp -f "${SCRIPT_DIR}/lib/line_coverage_helpers.sh" "${st_repo}/scripts/lib/line_coverage_helpers.sh"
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
        mkdir -p "$(dirname "${st_repo}/${st_test}")"
        : > "${st_repo}/${st_test}"
    done
    # Dynamic mapping derives test files from production C symbols (never a
    # hardcoded op/test list), so the fixture test must reference the symbol.
    printf 'module diffusion\n\nfn C.es_cov_st_fn(x int) int\n\nfn test_uses_cov() {\n\tassert C.es_cov_st_fn(1) == 2\n}\n' \
        > "${st_repo}/src/diffusion/image_ops_exec_test.v"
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
    if [[ "${st_unlinked_rc}" -ne 1 ]] || ! output_has_line_regex "${st_unlinked_out}" '^FATAL: missing .*gcda artifacts'; then
        echo "SELF-TEST FAIL: sabotage control (unlinked test) did not exit 1 with FATAL missing-gcda error (rc=${st_unlinked_rc})" >&2
        printf '%s\n' "${st_unlinked_out}" >&2
        exit 1
    fi

    st_nogcda_rc=0
    st_nogcda_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=no_gcda bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_nogcda_rc=$?
    if [[ "${st_nogcda_rc}" -ne 1 ]] || ! output_has_line_regex "${st_nogcda_out}" '^FATAL: missing .*gcda artifacts'; then
        echo "SELF-TEST FAIL: sabotage control (missing .gcda) did not exit 1 with FATAL missing-.gcda error (rc=${st_nogcda_rc})" >&2
        printf '%s\n' "${st_nogcda_out}" >&2
        exit 1
    fi

    st_vfail_rc=0
    st_vfail_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=fail bash "${st_repo}/scripts/check_line_coverage.sh" --target es_image_ops_cpu.c 2>&1)" || st_vfail_rc=$?
    if [[ "${st_vfail_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vfail_out}" '^FATAL: coverage test run failed:'; then
        echo "SELF-TEST FAIL: sabotage control (failing V test) did not exit 1 with FATAL test failure (rc=${st_vfail_rc})" >&2
        printf '%s\n' "${st_vfail_out}" >&2
        exit 1
    fi

    # Real V line coverage measurement (`v -coverage <dir>`) positive + sabotage proof.
    mkdir -p "${st_repo}/src/vtiny"
    cat > "${st_repo}/v.mod" <<'EOF'
Module {
    name: 'vtiny'
    version: '0.1.0'
}
EOF
    cat > "${st_repo}/src/vtiny/add.v" <<'EOF'
module vtiny

pub fn add(a int, b int) int {
	if a > b {
		return a
	}
	return b
}
EOF
    cat > "${st_repo}/src/vtiny/add_test.v" <<'EOF'
module vtiny

fn test_add() {
	assert add(1, 2) == 2
}
EOF
    st_vcov_rc=0
    st_vcov_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --min-v-pct 1.0 2>&1)" || st_vcov_rc=$?
    if [[ "${st_vcov_rc}" -ne 0 ]] || ! output_has_line_regex "${st_vcov_out}" '^V_COVERAGE_PCT: ' || ! output_has_line_regex "${st_vcov_out}" '^\[PASS\] v line coverage '; then
        echo "SELF-TEST FAIL: V line coverage positive control failed (rc=${st_vcov_rc})" >&2
        printf '%s\n' "${st_vcov_out}" >&2
        exit 1
    fi
    cat > "${st_repo}/src/vtiny/bad_test.v" <<'EOF'
module vtiny

fn test_bad() {
	assert add(1, 2) == 999
}
EOF
    st_vfail2_rc=0
    st_vfail2_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/bad_test.v 2>&1)" || st_vfail2_rc=$?
    if [[ "${st_vfail2_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vfail2_out}" '^FATAL: V coverage test failed'; then
        echo "SELF-TEST FAIL: V coverage failing-test sabotage did not exit 1 with FATAL V coverage test failed (rc=${st_vfail2_rc})" >&2
        printf '%s\n' "${st_vfail2_out}" >&2
        exit 1
    fi
    st_vthresh_rc=0
    st_vthresh_out="$(bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v --min-v-pct 99.9 2>&1)" || st_vthresh_rc=$?
    if [[ "${st_vthresh_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vthresh_out}" '^\[FAIL\] v line coverage '; then
        echo "SELF-TEST FAIL: V coverage threshold sabotage did not exit 1 with [FAIL] v line coverage (rc=${st_vthresh_rc})" >&2
        printf '%s\n' "${st_vthresh_out}" >&2
        exit 1
    fi
    st_vmissing_rc=0
    st_vmissing_out="$(PATH="${st_bin}:${PATH}" ES_ST_FAKE_V_MODE=unlinked bash "${st_repo}/scripts/check_line_coverage.sh" --target none --v-target src/vtiny/add_test.v 2>&1)" || st_vmissing_rc=$?
    if [[ "${st_vmissing_rc}" -ne 1 ]] || ! output_has_line_regex "${st_vmissing_out}" '^FATAL: V coverage instrumentation produced no counters/meta'; then
        echo "SELF-TEST FAIL: V coverage missing-counters sabotage did not exit 1 (rc=${st_vmissing_rc})" >&2
        printf '%s\n' "${st_vmissing_out}" >&2
        exit 1
    fi

    echo "SELF-TEST PASS [positive]: --min-pct 0.1 exited 0 (LINE_COVERAGE + BRANCH_COVERAGE + BRANCH_PCT + [PASS] branch coverage + explicit CUDA gap report)"
    echo "SELF-TEST PASS [sabotage]: --min-pct 99.9 exited 1"
    echo "SELF-TEST PASS [sabotage]: --min-branch-pct 99.9 exited 1 ([FAIL] branch coverage)"
    echo "SELF-TEST PASS [positive]: real V -coverage line measurement exited 0 (V_COVERAGE_PCT)"
    echo "SELF-TEST PASS [sabotage]: failing V coverage test exited 1"
    echo "SELF-TEST PASS [sabotage]: V coverage threshold 99.9% exited 1"
    echo "SELF-TEST PASS [sabotage]: unlinked test exited 1"
    echo "SELF-TEST PASS [sabotage]: missing .gcda exited 1"
    echo "SELF-TEST PASS [sabotage]: V coverage run without counters/meta exited 1"
    echo "SELF-TEST PASS [sabotage]: failing V test exited 1"
    echo "SELF-TEST VERDICT: GREEN"
    exit 0
fi

for cmd in gcc gcov gcov-tool v; do
    command -v "${cmd}" >/dev/null 2>&1 || { echo "FATAL: required tool not found: ${cmd}" >&2; exit 1; }
done

is_gpu_test_path() {
    case "$(basename "$1")" in
        *_gpu_test.v|*_gpu_integration_test.v) return 0 ;;
        *) return 1 ;;
    esac
}

resolve_tests_for_target() {
    local target_base="$1"
    local -n out_arr="$2"
    local -n out_explicit="$3"
    out_arr=()
    out_explicit=0
    local target_file="${REPO_ROOT}/kernels/cpu/${target_base}.c"
    [[ -f "${target_file}" ]] || return 0

    # Derive exported C entry points from the production target source itself.
    local -a syms=()
    collect_es_symbols "${target_file}" syms
    if [[ "${#syms[@]}" -eq 0 ]]; then
        return 0
    fi
    local sym_re
    sym_re="$(IFS='|'; echo "${syms[*]}")"

    # Locate V production modules that bind/call these C symbols, then collect the
    # identifiers those modules define so wrapper-level tests are also mapped.
    local pattern="(^|[^A-Za-z0-9])(C\.)?(${sym_re})([^A-Za-z0-9_]|$)"
    local search_rc=0
    search_files_for_regex "${REPO_ROOT}/src" '*.v' "${pattern}" || search_rc=$?
    if [[ "${search_rc}" -ge 2 ]]; then
        echo "FATAL: dynamic symbol search failed for ${target_base} (rc=${search_rc})" >&2
        return 1
    fi

    local -a prod_refs=()
    local f rel
    for f in "${SEARCH_MATCHES[@]}"; do
        rel="${f#"${REPO_ROOT}/"}"
        [[ "${rel}" == *_test.v ]] && continue
        prod_refs+=("${f}")
    done

    local -a fn_names=()
    local -A seen_fn=()
    local line s
    if [[ "${#prod_refs[@]}" -gt 0 ]]; then
        for f in "${prod_refs[@]}"; do
            [[ -r "${f}" ]] || continue
            while IFS= read -r line || [[ -n "${line}" ]]; do
                if [[ "${line}" == "pub fn "* || "${line}" == "fn "* ]]; then
                    if [[ "${line}" == "pub fn "* ]]; then
                        s="${line#pub fn }"
                    else
                        s="${line#fn }"
                    fi
                    if [[ "${s}" =~ ^[[:space:]]*(.*)$ ]]; then
                        s="${BASH_REMATCH[1]}"
                    fi
                    s="${s%%(*}"
                    s="${s%%[[:space:]]*}"
                    if [[ "${s}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ && "${s}" != "main" && "${s}" != C.* ]]; then
                        if [[ -z "${seen_fn["${s}"]+x}" ]]; then
                            seen_fn["${s}"]=1
                            fn_names+=("${s}")
                        fi
                    fi
                fi
            done < "${f}"
        done
    fi
    order_strings fn_names

    local test_pattern
    if [[ "${#fn_names[@]}" -gt 0 ]]; then
        local fn_re
        fn_re="$(IFS='|'; echo "${fn_names[*]}")"
        test_pattern="(^|[^A-Za-z0-9_])(C\.)?(${sym_re})([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])(${fn_re})([^A-Za-z0-9_]|$)"
    else
        test_pattern="(^|[^A-Za-z0-9_])(C\.)?(${sym_re})([^A-Za-z0-9_]|$)"
    fi
    search_rc=0
    search_files_for_regex "${REPO_ROOT}/src" '*_test.v' "${test_pattern}" || search_rc=$?
    if [[ "${search_rc}" -ge 2 ]]; then
        echo "FATAL: dynamic test discovery failed for ${target_base} (rc=${search_rc})" >&2
        return 1
    fi
    local -a rels=()
    for f in "${SEARCH_MATCHES[@]}"; do
        rel="${f#"${REPO_ROOT}/"}"
        rels+=("${rel}")
    done
    order_unique_strings rels
    out_arr=("${rels[@]}")
}

TARGET_RELS=()
if [[ "${TARGET_ARG}" == "none" ]]; then
    :
elif [[ "${TARGET_ARG}" == "all" ]]; then
    _cpu_direct_abs=()
    list_direct_entries_ordered "${REPO_ROOT}/kernels/cpu" _cpu_direct_abs
    for _entry in "${_cpu_direct_abs[@]}"; do
        _base="${_entry##*/}"
        if [[ "${_base}" == *.c ]]; then
            TARGET_RELS+=("${_entry#"${REPO_ROOT}/"}")
        fi
    done
    [[ "${#TARGET_RELS[@]}" -gt 0 ]] || { echo "FATAL: no kernels/cpu/*.c targets found" >&2; exit 1; }
else
    norm_base="$(basename "${TARGET_ARG}" .c)"
    norm_rel="kernels/cpu/${norm_base}.c"
    [[ -f "${REPO_ROOT}/${norm_rel}" ]] || { echo "FATAL: target source not found: ${REPO_ROOT}/${norm_rel}" >&2; exit 2; }
    TARGET_RELS+=("${norm_rel}")
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_line_cov.XXXXXX")"

V_TARGETS=()
V_SCOPE_LABEL=""
V_COVERAGE_MEASURED=0
V_COVERAGE_PCT=""
V_GPU_MAPPED=()

resolve_direct_v_tests() {
    local target_base="$1"
    local -n out_arr="$2"
    out_arr=()
    local target_file="${REPO_ROOT}/kernels/cpu/${target_base}.c"
    [[ -f "${target_file}" ]] || return 0
    local -a syms=()
    collect_es_symbols "${target_file}" syms
    [[ "${#syms[@]}" -gt 0 ]] || return 0
    local sym_re
    sym_re="$(IFS='|'; echo "${syms[*]}")"
    local pattern='C\.('"${sym_re}"')([^A-Za-z0-9_]|$)'
    local search_rc=0
    search_files_for_regex "${REPO_ROOT}/src" '*_test.v' "${pattern}" || search_rc=$?
    if [[ "${search_rc}" -ge 2 ]]; then
        echo "FATAL: direct C symbol test search failed for ${target_base} (rc=${search_rc})" >&2
        return 1
    fi
    local f rel
    local -a rels=()
    for f in "${SEARCH_MATCHES[@]}"; do
        rel="${f#"${REPO_ROOT}/"}"
        rels+=("${rel}")
    done
    order_unique_strings rels
    out_arr=("${rels[@]}")
}

resolve_v_targets() {
    V_TARGETS=()
    V_SCOPE_LABEL=""
    local -a mapping_targets=()
    local rel req
    if [[ "${#TARGET_RELS[@]}" -gt 0 ]]; then
        mapping_targets=("${TARGET_RELS[@]}")
    fi
    for req in "${V_TARGET_REQS[@]}"; do
        case "${req}" in
            derived)
                if [[ "${#mapping_targets[@]}" -eq 0 ]]; then
                    _derived_cpu_abs=()
                    list_direct_entries_ordered "${REPO_ROOT}/kernels/cpu" _derived_cpu_abs
                    for _entry in "${_derived_cpu_abs[@]}"; do
                        _base="${_entry##*/}"
                        if [[ "${_base}" == *.c ]]; then
                            mapping_targets+=("${_entry#"${REPO_ROOT}/"}")
                        fi
                    done
                    [[ "${#mapping_targets[@]}" -gt 0 ]] || { echo "FATAL: --v-target derived found no kernels/cpu/*.c targets" >&2; return 1; }
                fi
                local base
                for base in "${mapping_targets[@]}"; do
                    base="$(basename "${base}" .c)"
                    local -a mapped=()
                    resolve_direct_v_tests "${base}" mapped || return 1
                    local m
                    for m in "${mapped[@]}"; do
                        if is_gpu_test_path "${m}"; then
                            V_GPU_MAPPED+=("${m}")
                        else
                            V_TARGETS+=("${m}")
                        fi
                    done
                done
                V_SCOPE_LABEL="${V_SCOPE_LABEL:+${V_SCOPE_LABEL},}derived-direct-cpu-c-symbol-tests"
                ;;
            all)
                _all_src_abs=()
                list_entries_ordered "${REPO_ROOT}/src" _all_src_abs f
                for _entry in "${_all_src_abs[@]}"; do
                    _base="${_entry##*/}"
                    if [[ "${_base}" == *_test.v && "${_base}" != *_gpu_test.v && "${_base}" != *_gpu_integration_test.v ]]; then
                        V_TARGETS+=("${_entry#"${REPO_ROOT}/"}")
                    fi
                done
                V_SCOPE_LABEL="${V_SCOPE_LABEL:+${V_SCOPE_LABEL},}all-host-tests"
                ;;
            *)
                if [[ "${req}" != *_test.v || ! -f "${REPO_ROOT}/${req}" ]]; then
                    echo "FATAL: --v-target must be an existing *_test.v path, 'derived', or 'all': ${req}" >&2
                    return 1
                fi
                V_TARGETS+=("${req}")
                V_SCOPE_LABEL="${V_SCOPE_LABEL:+${V_SCOPE_LABEL},}explicit"
                ;;
        esac
    done
    if [[ "${#V_TARGETS[@]}" -gt 0 ]]; then
        order_unique_strings V_TARGETS
    fi
    return 0
}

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

    local -a host_test_rels=()
    local -a gpu_test_rels=()
    local rel
    for rel in "${test_rels[@]}"; do
        if is_gpu_test_path "${rel}"; then
            gpu_test_rels+=("${rel}")
        else
            host_test_rels+=("${rel}")
        fi
    done
    if [[ "${#host_test_rels[@]}" -eq 0 ]]; then
        echo "FATAL: no host V tests mapped for ${target_rel} (only GPU-gated tests: $(IFS=,; echo "${gpu_test_rels[*]}"))" >&2
        return 1
    fi
    if [[ "${#gpu_test_rels[@]}" -gt 0 ]]; then
        echo "COVERAGE_SCOPE: c_gpu_tests target=${target_base} mapped=$(IFS=,; echo "${gpu_test_rels[*]}") v_line_c=UNMEASURED(execution_gap=GPU-gated V tests require -d cuda + LD_PRELOAD and are not executed in host C-coverage runs)"
    fi
    test_rels=("${host_test_rels[@]}")
    local -a test_files=()
    local tf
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
    timeout --foreground -k 5 75 gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic \
        "-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu" \
        -c "${target_file}" -o "${obj_file}"
    [[ -f "${gcno_file}" ]] || { echo "FATAL: missing .gcno artifact: ${gcno_file}" >&2; return 1; }

    local lld_flag=""
    if command -v ld.lld >/dev/null 2>&1; then
        lld_flag="-fuse-ld=lld"
    fi
    local link_cc="gcc"
    local gcov_link_arg="-lgcov"
    local libgcov_a=""
    if libgcov_a="$(gcc -print-file-name=libgcov.a 2>/dev/null)"; then
        :
    else
        libgcov_a=""
    fi
    if [[ -n "${libgcov_a}" && -f "${libgcov_a}" ]]; then
        if command -v clang-23 >/dev/null 2>&1; then
            link_cc="clang-23"
            gcov_link_arg="${libgcov_a}"
        elif command -v clang >/dev/null 2>&1; then
            link_cc="clang"
            gcov_link_arg="${libgcov_a}"
        fi
    fi
    cat > "${cov_wrap}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
target_file="${target_file}"
obj_file="${obj_file}"
link_cc="${link_cc}"
gcov_link_arg="${gcov_link_arg}"
lld_flag="${lld_flag}"
has_target=0
is_compile_only=0
args=()
for a in "\$@"; do
    case "\${a}" in
        -O|-O1|-O2|-O3|-Os|-Ofast|-Og|-g|-g1|-g2|-g3|-ggdb|-ggdb1|-ggdb2|-ggdb3)
            continue
            ;;
        -c)
            is_compile_only=1
            ;;
    esac
    if [[ "\${a}" == "\${target_file}" || "\${a}" == *"/${target_base}.c" ]]; then
        has_target=1
        args+=("-x" "none" "\${obj_file}")
    else
        args+=("\${a}")
    fi
done
extra_flags=(-O0 -g0 -pipe)
if [[ "\${link_cc}" == clang* ]]; then
    extra_flags+=(-Wno-unknown-warning-option -Wno-unused-command-line-argument -Wno-incompatible-pointer-types)
fi
if [[ "\${is_compile_only}" -eq 0 && -n "\${lld_flag}" ]]; then
    extra_flags+=("\${lld_flag}")
fi
if [[ "\${has_target}" -eq 1 ]]; then
    if [[ -n "\${ES_COV_LINK_FLAG:-}" ]]; then
        : > "\${ES_COV_LINK_FLAG}"
    fi
    exec "\${link_cc}" "\${args[@]}" "\${extra_flags[@]}" "\${gcov_link_arg}"
fi
exec "\${link_cc}" "\${args[@]}" "\${extra_flags[@]}"
EOF
    chmod +x "${cov_wrap}"

    # Run all matching tests in parallel, each writing its .gcda into an isolated GCOV_PREFIX dir.
    local -a pids=()
    local -a run_dirs=()
    local i run_dir
    for i in "${!test_files[@]}"; do
        run_dir="${target_tmp}/run_${i}"
        mkdir -p "${run_dir}" "${run_dir}/vtmp" "${run_dir}/vcache"
        run_dirs+=("${run_dir}")
        (
            (
                cd "${REPO_ROOT}"
                ES_COV_LINK_FLAG="${run_dir}/.linked" \
                GCOV_PREFIX="${run_dir}" \
                GCOV_PREFIX_STRIP=0 \
                VTMP="${run_dir}/vtmp" \
                V3CACHE="${run_dir}/vcache" \
                timeout --foreground -k 5 120 v -enable-globals -path "src:@vlib:@vmodules" -cc "${cov_wrap}" test -timeout 115 "${test_rels[${i}]}" > "${run_dir}/vtest.log" 2>&1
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
        found="$(first_entry_named "${run_dirs[${i}]}" "${target_base}.gcda")"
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
    build_func_map "${target_file}"

    # Compute exact executed vs total executable lines and top uncovered line ranges from .gcov.
    build_c_coverage_report "${gcov_file}" "${target_rel}" "${tests_summary}" "${linked_summary}" "${TOP_RANGES}"
    local cov_report="${COV_REPORT}"
    printf '%s\n' "${cov_report}"

    local rc=0
    local cov_pct=""
    local branch_pct=""
    local branch_total=""
    local cov_checked=0
    local brpct_checked=0
    local brtot_checked=0
    local rep_line
    while IFS= read -r rep_line || [[ -n "${rep_line}" ]]; do
        if (( ! cov_checked )) && [[ "${rep_line}" == "COVERAGE_PCT:"* ]]; then
            cov_checked=1
            if [[ "${rep_line}" =~ ^COVERAGE_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]]; then
                cov_pct="${BASH_REMATCH[1]}"
            fi
        fi
        if (( ! brpct_checked )) && [[ "${rep_line}" == "BRANCH_PCT:"* ]]; then
            brpct_checked=1
            if [[ "${rep_line}" =~ ^BRANCH_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]]; then
                branch_pct="${BASH_REMATCH[1]}"
            fi
        fi
        if (( ! brtot_checked )) && [[ "${rep_line}" == "BRANCH_COVERAGE:"* ]]; then
            brtot_checked=1
            if [[ "${rep_line}" =~ ([0-9]+)/([0-9]+) ]]; then
                branch_total="${BASH_REMATCH[2]}"
            fi
        fi
    done <<< "${cov_report}"

    if [[ -n "${MIN_PCT}" ]]; then
        if [[ -z "${cov_pct}" ]]; then
            echo "[FAIL] line coverage missing COVERAGE_PCT line for ${target_rel}" >&2
            rc=1
        elif decimal_lt "${cov_pct}" "${MIN_PCT}"; then
            echo "[FAIL] line coverage ${cov_pct}% < min ${MIN_PCT}% (${target_rel})" >&2
            rc=1
        else
            echo "[PASS] line coverage ${cov_pct}% >= min ${MIN_PCT}% (${target_rel})"
        fi
    fi
    # Fail-closed branch coverage threshold (always enforced; configurable but
    # never silently disabled). Missing/zero branch data is a gate failure.
    if [[ -z "${branch_pct}" || -z "${branch_total}" || "${branch_total}" -le 0 ]]; then
        echo "[FAIL] branch coverage missing or zero instrumented branches for ${target_rel}" >&2
        rc=1
    elif decimal_lt "${branch_pct}" "${MIN_BRANCH_PCT}"; then
        echo "[FAIL] branch coverage ${branch_pct}% < min ${MIN_BRANCH_PCT}% (${target_rel})" >&2
        rc=1
    else
        echo "[PASS] branch coverage ${branch_pct}% >= min ${MIN_BRANCH_PCT}% (${target_rel})"
    fi
    return "${rc}"
}

measure_v_targets() {
    local -a vtargets=("$@")
    local count="${#vtargets[@]}"
    [[ "${count}" -gt 0 ]] || { echo "FATAL: no V coverage tests resolved" >&2; return 1; }
    local v_bin=""
    v_bin="$(command -v v 2>/dev/null || echo "${HOME}/.local/bin/v")"
    [[ -x "${v_bin}" ]] || { echo "FATAL: V compiler not found for --v-target" >&2; return 1; }
    command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required for --v-target" >&2; return 1; }
    local vtmp_root="${TMP_DIR}/vcov_all_$$"
    mkdir -p "${vtmp_root}"
    local -a pids=() run_dirs=()
    local i rel run_dir
    for i in "${!vtargets[@]}"; do
        rel="${vtargets[$i]}"
        if [[ ! -f "${REPO_ROOT}/${rel}" ]]; then
            echo "FATAL: V coverage test not found: ${REPO_ROOT}/${rel}" >&2
            return 1
        fi
        run_dir="${vtmp_root}/run_${i}"
        mkdir -p "${run_dir}/cov" "${run_dir}/vtmp" "${run_dir}/vcache"
        run_dirs+=("${run_dir}")
        (
            cd "${REPO_ROOT}"
            VTMP="${run_dir}/vtmp" V3CACHE="${run_dir}/vcache" timeout --foreground -k 5 75 "${v_bin}" -coverage "${run_dir}/cov" \
                -enable-globals -path "src:@vlib:@vmodules" -o "${run_dir}/test_bin" "${rel}" || exit $?
            if [[ -x "${run_dir}/test_bin" ]]; then
                timeout --foreground -k 5 75 "${run_dir}/test_bin" || exit $?
            fi
        ) > "${run_dir}/vtest.log" 2>&1 &
        pids+=("$!")
    done
    local fail=0 csv_n meta_n
    for i in "${!pids[@]}"; do
        if ! wait "${pids[${i}]}"; then
            echo "FATAL: V coverage test failed: ${vtargets[${i}]}" >&2
            tail -n 30 "${run_dirs[${i}]}/vtest.log" >&2
            fail=1
            continue
        fi
        csv_n="$(count_files_maxdepth1 "${run_dirs[${i}]}/cov" 'vcounters_*.csv')"
        meta_n="$(count_files_maxdepth1 "${run_dirs[${i}]}/cov/meta" '*.json')"
        if [[ "${csv_n}" -eq 0 || "${meta_n}" -eq 0 ]]; then
            echo "FATAL: V coverage instrumentation produced no counters/meta for ${vtargets[${i}]}" >&2
            tail -n 20 "${run_dirs[${i}]}/vtest.log" >&2
            fail=1
        fi
    done
    if [[ "${fail}" -ne 0 ]]; then
        return 1
    fi

    local csv_list="${vtmp_root}/csv.list" meta_list="${vtmp_root}/meta.list" meta_dedup="${vtmp_root}/meta.dedup"
    local -a _vtmp_files=()
    list_entries_ordered "${vtmp_root}" _vtmp_files f
    local -a csv_arr=()
    local -a meta_arr=()
    local _vf
    for _vf in "${_vtmp_files[@]}"; do
        if [[ "${_vf}" == */cov/vcounters_*.csv ]]; then
            csv_arr+=("${_vf}")
        fi
        if [[ "${_vf}" == */cov/meta/*.json ]]; then
            meta_arr+=("${_vf}")
        fi
    done
    write_lines_file "${csv_list}" csv_arr
    write_lines_file "${meta_list}" meta_arr
    local -a meta_dedup_arr=()
    local -A _meta_base_seen=()
    local _mf _mb
    for _mf in "${meta_arr[@]}"; do
        _mb="${_mf##*/}"
        if [[ -z "${_meta_base_seen["${_mb}"]+x}" ]]; then
            _meta_base_seen["${_mb}"]=1
            meta_dedup_arr+=("${_mf}")
        fi
    done
    write_lines_file "${meta_dedup}" meta_dedup_arr
    [[ -s "${csv_list}" && -s "${meta_dedup}" ]] || {
        echo "FATAL: V coverage produced no merged counters/meta for ${count} test(s)" >&2
        return 1
    }

    local hits_file="${vtmp_root}/hits.txt" points_file="${vtmp_root}/points.tsv"
    local unc_raw="${vtmp_root}/uncovered_raw.tsv"
    local -a readable_csvs=()
    local cf
    for cf in "${csv_arr[@]}"; do
        [[ -n "${cf}" && -r "${cf}" ]] && readable_csvs+=("${cf}")
    done
    if [[ "${#readable_csvs[@]}" -gt 0 ]]; then
        awk -F',' '
            FNR <= 1 { next }
            $1 ~ /^#/ { next }
            $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && ($3 + 0) > 0 {
                k = $1 ":" $2
                if (!(k in seen)) {
                    seen[k] = 1
                    print k
                }
            }
        ' "${readable_csvs[@]}" > "${hits_file}"
    else
        : > "${hits_file}"
    fi

    local root_arg="${REPO_ROOT}"
    xargs -r -d '\n' jq -r --arg root "${root_arg}" '
        select(.file != null and (.file | startswith($root + "/src/"))) |
        .fhash as $h | .file as $f | .points | to_entries[] |
        "\($h)\t\(.key)\t\(.value)\t\($f)"
    ' < "${meta_dedup}" > "${points_file}"
    local total_points
    total_points="$(count_records_file "${points_file}")"
    if [[ "${total_points}" -le 0 ]]; then
        echo "FATAL: V coverage found zero repo src points for scope ${V_SCOPE_LABEL}" >&2
        return 1
    fi
    local scope_label="scope=${V_SCOPE_LABEL},tests=${count}"
    : > "${unc_raw}"
    local stats_line=""
    stats_line="$(awk -F'\t' -v root="${REPO_ROOT}/" -v ufile="${unc_raw}" '
        NR == FNR {
            hit[$0] = 1
            next
        }
        {
            f = $4
            if (!(f in sf)) {
                sf[f] = 1
                nf++
            }
            tot++
            k = $1 ":" $2
            if (k in hit) {
                ex++
            } else {
                lno = ($3 ~ /^-?[0-9]+$/) ? ($3 + 0) : 0
                if (index(f, root) == 1) {
                    f = substr(f, length(root) + 1)
                }
                print f "\t" lno > ufile
                nunc++
            }
        }
        END {
            printf "%d\t%d\t%d\t%d\n", nf + 0, tot + 0, ex + 0, nunc + 0
        }
    ' "${hits_file}" "${points_file}")"
    local _nfiles=0 _total=0 _exec=0 _nunc=0
    IFS=$'\t' read -r _nfiles _total _exec _nunc <<< "${stats_line}"
    local _pct
    _pct="$(format_pct2_ratio "${_exec}" "${_total}")"
    local _top_n=$((10#${TOP_RANGES}))
    local _limit="${_top_n}"
    if (( _limit > _nunc )); then
        _limit="${_nunc}"
    fi
    local -a _vlines=()
    _vlines+=("V_LINE_COVERAGE target=${scope_label} files=${_nfiles} tests=${count}")
    _vlines+=("V_EXECUTED_LINES: ${_exec}")
    _vlines+=("V_TOTAL_EXECUTABLE_LINES: ${_total}")
    _vlines+=("V_UNCOVERED_LINES: $((_total - _exec))")
    _vlines+=("V_COVERAGE_PCT: ${_pct}%")
    _vlines+=("V_TOP_UNCOVERED_RANGES (top ${_limit} of ${_nunc} lines):")
    if (( _nunc == 0 )); then
        _vlines+=("  none")
    elif (( _top_n > 0 )); then
        local _ranges_out=""
        _ranges_out="$(LC_ALL=C sort -t $'\t' -k1,1 -k2,2n "${unc_raw}" | awk -F'\t' -v top_n="${_top_n}" '
            BEGIN { printed = 0; has = 0 }
            function emit_range() {
                if (!has || printed >= top_n) return
                if (e != s) {
                    printf "  %s: L%d-L%d (%d lines)\n", cur_f, s, e, (e - s + 1)
                } else {
                    printf "  %s: L%d\n", cur_f, s
                }
                printed++
            }
            {
                if (printed >= top_n) next
                f = $1
                lno = $2 + 0
                if (!has) {
                    cur_f = f; s = lno; e = lno; has = 1
                } else if (f == cur_f && lno <= e + 1) {
                    if (lno > e) e = lno
                } else {
                    emit_range()
                    if (printed >= top_n) { has = 0; next }
                    cur_f = f; s = lno; e = lno; has = 1
                }
            }
            END { emit_range() }
        ')"
        if [[ -n "${_ranges_out}" ]]; then
            local _rl
            while IFS= read -r _rl; do
                _vlines+=("${_rl}")
            done <<< "${_ranges_out}"
        fi
    fi
    local report
    report="$(printf '%s\n' "${_vlines[@]}")"
    printf '%s\n' "${report}"
    V_COVERAGE_MEASURED=1
    local _vrep_line _vchecked=0
    V_COVERAGE_PCT=""
    while IFS= read -r _vrep_line || [[ -n "${_vrep_line}" ]]; do
        if (( ! _vchecked )) && [[ "${_vrep_line}" == "V_COVERAGE_PCT:"* ]]; then
            _vchecked=1
            if [[ "${_vrep_line}" =~ ^V_COVERAGE_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]]; then
                V_COVERAGE_PCT="${BASH_REMATCH[1]}"
            fi
        fi
    done <<< "${report}"
    if [[ -z "${V_COVERAGE_PCT}" ]]; then
        echo "FATAL: V coverage report missing V_COVERAGE_PCT for ${scope_label}" >&2
        return 1
    fi
    if [[ -n "${MIN_V_PCT}" ]]; then
        local vpct="${V_COVERAGE_PCT}"
        if decimal_lt "${vpct}" "${MIN_V_PCT}"; then
            echo "[FAIL] v line coverage ${vpct}% < min ${MIN_V_PCT}% (${scope_label})" >&2
            return 1
        fi
        echo "[PASS] v line coverage ${vpct}% >= min ${MIN_V_PCT}% (${scope_label})"
    fi
    return 0
}

print_coverage_scope_gaps() {
    echo "COVERAGE_SCOPE: cpu_c=measured(gcov line+branch)"
    if [[ "${#V_TARGET_REQS[@]}" -gt 0 ]]; then
        if [[ "${V_COVERAGE_MEASURED:-0}" -eq 1 && -n "${V_COVERAGE_PCT:-}" ]]; then
            echo "COVERAGE_SCOPE: v_line=measured(scope=${V_SCOPE_LABEL},tests=${#V_TARGETS[@]},pct=${V_COVERAGE_PCT},threshold=${MIN_V_PCT:-none})"
        else
            echo "COVERAGE_SCOPE: v_line=FAILED(scope=${V_SCOPE_LABEL}; no V_COVERAGE_PCT emitted)"
        fi
    else
        echo "COVERAGE_SCOPE: v_line=UNMEASURED(--v-target not requested)"
    fi
    echo "COVERAGE_SCOPE: v_branch=UNMEASURED execution_gap=V -coverage has line-point counters only"
    if [[ "${#V_GPU_MAPPED[@]}" -gt 0 ]]; then
        echo "COVERAGE_SCOPE: v_gpu_tests=UNMEASURED(execution_gap=mapped GPU-gated tests excluded from host V scope: $(IFS=,; echo "${V_GPU_MAPPED[*]}"))"
    else
        echo "COVERAGE_SCOPE: v_gpu_test_bodies=UNMEASURED execution_gap=V coverage scope runs host compilation; *_gpu_test.v under -d cuda are not instrumented here"
    fi
    echo "COVERAGE_SCOPE: cuda_device_line=UNMEASURED execution_gap=nvcc has no device line/branch coverage instrumentation and no usable local GPU/driver profiler run; only lexical es_* symbol coverage (check_symbol_coverage.sh) and proof-execution manifest evidence are claimed"
}

OVERALL_RC=0
TARGET_COUNT="${#TARGET_RELS[@]}"
if [[ "${TARGET_COUNT}" -gt 1 ]]; then
    # Independent C targets each own their own TMP_DIR subdirectory/gcda prefix;
    # run them concurrently and replay their captured output in original order.
    target_out_dir="${TMP_DIR}/target_outputs"
    mkdir -p "${target_out_dir}"
    target_pids=()
    target_idxs=()
    for idx in "${!TARGET_RELS[@]}"; do
        (
            target_rc=0
            if ! measure_target "${TARGET_RELS[${idx}]}"; then
                target_rc=1
            fi
            printf '%d\n' "${target_rc}" > "${target_out_dir}/${idx}.rc"
        ) > "${target_out_dir}/${idx}.out" 2> "${target_out_dir}/${idx}.err" &
        target_pids+=($!)
        target_idxs+=("${idx}")
    done
    for pid in "${target_pids[@]}"; do
        wait "${pid}"
    done
    for idx in "${target_idxs[@]}"; do
        if [[ "${idx}" -gt 0 ]]; then
            echo ""
        fi
        if [[ -s "${target_out_dir}/${idx}.err" ]]; then
            cat "${target_out_dir}/${idx}.err" >&2
        fi
        cat "${target_out_dir}/${idx}.out"
        if [[ "$(<"${target_out_dir}/${idx}.rc")" -ne 0 ]]; then
            OVERALL_RC=1
        fi
    done
else
    for idx in "${!TARGET_RELS[@]}"; do
        if [[ "${idx}" -gt 0 ]]; then
            echo ""
        fi
        if ! measure_target "${TARGET_RELS[${idx}]}"; then
            OVERALL_RC=1
        fi
    done
fi
if [[ "${#V_TARGET_REQS[@]}" -gt 0 ]]; then
    if ! resolve_v_targets; then
        OVERALL_RC=1
    elif [[ "${#V_TARGETS[@]}" -eq 0 ]]; then
        echo "FATAL: --v-target resolved to zero V tests (scope=${V_SCOPE_LABEL})" >&2
        OVERALL_RC=1
    elif ! measure_v_targets "${V_TARGETS[@]}"; then
        OVERALL_RC=1
    fi
fi
if [[ "${#TARGET_RELS[@]}" -eq 0 && "${#V_TARGET_REQS[@]}" -eq 0 ]]; then
    echo "FATAL: --target none requires --v-target" >&2
    exit 2
fi
print_coverage_scope_gaps
exit "${OVERALL_RC}"
