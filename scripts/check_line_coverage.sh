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
if [[ -f "${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh" ]]; then
    # shellcheck source=lib/verify_cov/cpu_budget.sh
    source "${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh"
fi
esv_cov_jobs() {
    local j="${ESV_COV_JOBS:-6}"
    if [[ -n "${ESV_FV_WORK_TMP:-}" ]]; then
        j="${ESV_COV_JOBS:-1}"
        if [[ ! "${j}" =~ ^[1-9][0-9]*$ ]]; then j=1; fi
    elif [[ ! "${j}" =~ ^[0-9]+$ || "${j}" -lt 1 ]]; then
        j=3
    fi
    local cap=6
    if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
        cap="$(esv_max_cpu_jobs)"
    fi
    if [[ -n "${ESV_FV_WORK_TMP:-}" ]] && declare -F esv_claim_lane_slots >/dev/null 2>&1; then
        local maxt="${ESV_FV_MAX_TOTAL:-${cap}}"
        if [[ ! "${maxt}" =~ ^[1-9][0-9]*$ || "${maxt}" -gt "${cap}" ]]; then maxt="${cap}"; fi
        j="$(esv_claim_lane_slots "${ESV_FV_WORK_TMP}" "${ESV_FV_LANE_PID:-0}" "${j}" "${maxt}" "${cap}")"
    fi
    if (( j > cap )); then j="${cap}"; fi
    if (( j < 1 )); then j=1; fi
    printf '%d\n' "${j}"
}
_clc_run_lowprio() {
    if declare -F esv_run_lowprio >/dev/null 2>&1; then
        esv_run_lowprio "$@"
    else
        nice -n 15 "$@"
    fi
}

# Default targets all kernels/cpu/*.c files inside fast_verify.sh's 120s budget;
# check_full_coverage_gate.sh enforces complete line/branch coverage across all targets.
TARGET_ARG="all"
TOP_RANGES=15
MIN_PCT=""
# Repo coverage contract: branch coverage is gated fail-closed at 70.0% by default
# (measured baseline: es_cpu_kernels 75.68%, es_preproc_kernels 77.29%,
# es_image_ops_cpu 89.09%). Configurable via --min-branch-pct but never disabled.
MIN_BRANCH_PCT="70.0"
V_TARGET_REQS=()
MIN_V_PCT=""
EMIT_ENCOUNTERS_ARG=".v3cache/coverage_encounters.json"
SUITE_NAME_ARG=""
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
        --emit-encounters)
            EMIT_ENCOUNTERS_ARG="${2:-}"
            [[ -n "${EMIT_ENCOUNTERS_ARG}" ]] || { echo "FATAL: --emit-encounters requires a path or 'none'" >&2; exit 2; }
            shift 2
            ;;
        --suite)
            SUITE_NAME_ARG="${2:-}"
            [[ -n "${SUITE_NAME_ARG}" ]] || { echo "FATAL: --suite requires a non-empty suite name" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            echo "Usage: check_line_coverage.sh [--target <basename|all|none>] [--top N] [--min-pct FLOAT] [--min-branch-pct FLOAT] [--v-target <repo-relative-test.v|derived|all>] [--min-v-pct FLOAT] [--emit-encounters <path|none>] [--suite <name>] [--self-test]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Pure-Bash helpers for collection, ordering, matching, and report construction.
# shellcheck source=lib/verify_cov/line_coverage_helpers.sh
source "${SCRIPT_DIR}/lib/verify_cov/line_coverage_helpers.sh"
# shellcheck source=lib/verify_cov/line_coverage_v_helpers.sh
source "${SCRIPT_DIR}/lib/verify_cov/line_coverage_v_helpers.sh"
# shellcheck source=lib/verify_cov/coverage_encounters.sh
source "${SCRIPT_DIR}/lib/verify_cov/coverage_encounters.sh"
if [[ -f "${SCRIPT_DIR}/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=lib/gate_helpers/gate_cache.sh
    source "${SCRIPT_DIR}/lib/gate_helpers/gate_cache.sh"
fi

# Shared helpers for coverage toolchain, persistent V3CACHE, wrapper generation, and reporting.
COV_LLD_FLAG=""
COV_CCACHE_BIN=""
COV_LINK_CC="gcc"
COV_GCOV_LINK_ARG="-lgcov"

resolve_cov_toolchain() {
    COV_LLD_FLAG=""
    if command -v ld.lld >/dev/null 2>&1; then
        COV_LLD_FLAG="-fuse-ld=lld"
    fi
    COV_CCACHE_BIN=""
    if command -v ccache >/dev/null 2>&1; then
        COV_CCACHE_BIN="$(command -v ccache)"
    fi
    COV_LINK_CC="gcc"
    COV_GCOV_LINK_ARG="-lgcov"
    local libgcov_a=""
    if libgcov_a="$(gcc -print-file-name=libgcov.a 2>/dev/null)"; then
        :
    else
        libgcov_a=""
    fi
    if [[ -n "${libgcov_a}" && -f "${libgcov_a}" ]]; then
        if command -v clang-23 >/dev/null 2>&1; then
            COV_LINK_CC="clang-23"
            COV_GCOV_LINK_ARG="${libgcov_a}"
        elif command -v clang >/dev/null 2>&1; then
            COV_LINK_CC="clang"
            COV_GCOV_LINK_ARG="${libgcov_a}"
        fi
    fi
}

# Keep cov_wrap.sh at a stable path so V3CACHE reuses compiled vlib/libgc/mbedtls objects
# across targets and runs; per-target mappings arrive via ES_COV_TARGET_MAP or ES_COV_TARGET_FILE.
ensure_cov_wrap() {
    local wrap_dir="${1:-${REPO_ROOT}/.v3cache/cov_wrap}"
    local wrap_path="${wrap_dir}/cov_wrap.sh"
    mkdir -p "${wrap_dir}"
    local cand=""
    cand="$(mktemp "${wrap_dir}/cov_wrap.cand.XXXXXX")"
    cat > "${cand}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
link_cc="${ES_COV_LINK_CC:-gcc}"
gcov_link_arg="${ES_COV_GCOV_LINK_ARG:--lgcov}"
lld_flag="${ES_COV_LLD_FLAG:-}"
ccache_bin="${ES_COV_CCACHE_BIN:-}"
linked_dir="${ES_COV_LINKED_DIR:-}"
declare -a map_bases=() map_files=() map_objs=() matched_bases=()
if [[ -n "${ES_COV_TARGET_MAP:-}" && -f "${ES_COV_TARGET_MAP}" ]]; then
    while IFS='|' read -r mb mf mo || [[ -n "${mb}" ]]; do
        [[ -n "${mb}" && -n "${mf}" && -n "${mo}" ]] || continue
        map_bases+=("${mb}")
        map_files+=("${mf}")
        map_objs+=("${mo}")
    done < "${ES_COV_TARGET_MAP}"
elif [[ -n "${ES_COV_TARGET_FILE:-}" && -n "${ES_COV_TARGET_BASE:-}" && -n "${ES_COV_OBJ_FILE:-}" ]]; then
    map_bases+=("${ES_COV_TARGET_BASE}")
    map_files+=("${ES_COV_TARGET_FILE}")
    map_objs+=("${ES_COV_OBJ_FILE}")
fi
has_target=0
is_compile_only=0
is_version_or_dep=0
declare -a args=()
for a in "$@"; do
    case "${a}" in
        -O|-O1|-O2|-O3|-Os|-Ofast|-Og|-g|-g1|-g2|-g3|-ggdb|-ggdb1|-ggdb2|-ggdb3)
            continue
            ;;
        -c)
            is_compile_only=1
            ;;
        --version|-M|-MM|-E)
            is_version_or_dep=1
            ;;
    esac
    matched_idx=-1
    for ((mi = 0; mi < ${#map_bases[@]}; mi++)); do
        if [[ "${a}" == "${map_files[${mi}]}" || "${a}" == *"/${map_bases[${mi}]}.c" ]]; then
            matched_idx="${mi}"
            break
        fi
    done
    if (( matched_idx >= 0 )); then
        has_target=1
        n_args="${#args[@]}"
        if (( n_args >= 2 )) && [[ "${args[$((n_args - 2))]}" == "-x" && "${args[$((n_args - 1))]}" == "c" ]]; then
            args=("${args[@]:0:$((n_args - 2))}")
        elif (( n_args >= 1 )) && [[ "${args[$((n_args - 1))]}" == "-xc" ]]; then
            args=("${args[@]:0:$((n_args - 1))}")
        fi
        args+=("-x" "none" "${map_objs[${matched_idx}]}")
        mb_hit="${map_bases[${matched_idx}]}"
        already=0
        for eb in "${matched_bases[@]:-}"; do
            if [[ "${eb}" == "${mb_hit}" ]]; then
                already=1
                break
            fi
        done
        if (( already == 0 )); then
            matched_bases+=("${mb_hit}")
        fi
    else
        args+=("${a}")
    fi
done
extra_flags=(-O0 -g0 -pipe)
if [[ "${link_cc}" == clang* ]]; then
    extra_flags+=(-Wno-unknown-warning-option -Wno-unused-command-line-argument -Wno-incompatible-pointer-types)
fi
if [[ "${is_compile_only}" -eq 0 && "${is_version_or_dep}" -eq 0 && -n "${lld_flag}" ]]; then
    extra_flags+=("${lld_flag}")
fi
if [[ "${has_target}" -eq 1 ]]; then
    if [[ -n "${linked_dir}" ]]; then
        mkdir -p "${linked_dir}"
        for mb_hit in "${matched_bases[@]}"; do
            : > "${linked_dir}/${mb_hit}.linked"
        done
    fi
    if [[ -n "${ES_COV_LINK_FLAG:-}" ]]; then
        : > "${ES_COV_LINK_FLAG}"
    fi
    exec "${link_cc}" "${args[@]}" "${extra_flags[@]}" "${gcov_link_arg}"
fi
if [[ "${is_compile_only}" -eq 1 && -n "${ccache_bin}" ]]; then
    exec "${ccache_bin}" "${link_cc}" "${args[@]}" "${extra_flags[@]}"
fi
exec "${link_cc}" "${args[@]}" "${extra_flags[@]}"
EOF
    chmod +x "${cand}"
    if [[ ! -f "${wrap_path}" ]] || ! cmp -s "${cand}" "${wrap_path}"; then
        local wrap_tmp=""
        wrap_tmp="$(mktemp "${wrap_path}.tmp.XXXXXX")"
        cp -f "${cand}" "${wrap_tmp}"
        chmod +x "${wrap_tmp}"
        mv -Tf "${wrap_tmp}" "${wrap_path}"
    fi
    rm -f "${cand}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    # shellcheck source=lib/verify_cov/line_coverage_selftest.sh
    source "${SCRIPT_DIR}/lib/verify_cov/line_coverage_selftest.sh"
    run_line_coverage_selftest "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    exit 0
fi

for cmd in gcc gcov v; do
    command -v "${cmd}" >/dev/null 2>&1 || { echo "FATAL: required tool not found: ${cmd}" >&2; exit 1; }
done

is_gpu_test_path() {
    case "$(basename "$1")" in
        *_gpu_test.v|*_gpu_integration_test.v) return 0 ;;
        *) return 1 ;;
    esac
}

# resolve_tests_for_target lives in scripts/lib/verify_cov/line_coverage_helpers.sh.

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
mkdir -p "${TMP_DIR}/encounters_tsv"

EMIT_ENCOUNTERS_PATH=""
if [[ "${EMIT_ENCOUNTERS_ARG}" != "none" ]]; then
    if [[ "${EMIT_ENCOUNTERS_ARG}" == /* ]]; then
        EMIT_ENCOUNTERS_PATH="${EMIT_ENCOUNTERS_ARG}"
    else
        EMIT_ENCOUNTERS_PATH="${REPO_ROOT}/${EMIT_ENCOUNTERS_ARG}"
    fi
fi

V_TARGETS=()
V_SCOPE_LABEL=""
V_COVERAGE_MEASURED=0
V_COVERAGE_PCT=""
V_GPU_MAPPED=()

# resolve_direct_v_tests and resolve_v_targets live in scripts/lib/verify_cov/line_coverage_v_helpers.sh.

resolve_c_vcache() {
    if [[ -n "${V3CACHE:-}" ]]; then
        printf '%s\n' "${V3CACHE}"
    elif [[ -w /tmp ]]; then
        printf '/tmp/es_vcache_%s\n' "$(id -u)"
    else
        printf '%s/.v3cache/v3_ccov_modcache\n' "${REPO_ROOT}"
    fi
}

compute_c_target_cache_hash() {
    local target_rel="$1"
    shift
    local -a test_rels=("$@")
    if [[ "${SELF_TEST}" -ne 0 || ! -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] || ! declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        return 0
    fi
    local c_script_hash="" c_runner_sha="ABSENT"
    c_script_hash="$(gate_cache_hash_files "${REPO_ROOT}" "scripts/check_line_coverage.sh" "scripts/lib/verify_cov/line_coverage_helpers.sh" "scripts/lib/verify_cov/coverage_encounters.sh" "scripts/lib/gate_helpers/gate_cache.sh")" || return 0
    [[ -n "${c_script_hash}" ]] || return 0
    if [[ -f "${REPO_ROOT}/build/bin/es_test_runner" ]]; then
        c_runner_sha="$(sha256sum "${REPO_ROOT}/build/bin/es_test_runner")" || c_runner_sha=""
        c_runner_sha="${c_runner_sha%% *}"
    fi
    local tests_key=""
    tests_key="$(IFS=,; echo "${test_rels[*]}")"
    {
        if declare -F gate_cache_emit_c_include_closure_nul >/dev/null 2>&1; then
            gate_cache_emit_c_include_closure_nul "${REPO_ROOT}" "${target_rel}"
        else
            printf '%s\0' "${target_rel}"
        fi
        gate_cache_emit_v_pkg_closure_nul "${REPO_ROOT}" "${test_rels[@]}"
    } | gate_cache_hash_nul_stdin "${REPO_ROOT}" "ccov:${c_script_hash}:runner=${c_runner_sha}:${target_rel}:top=${TOP_RANGES}:tests=${tests_key}"
}

try_load_c_target_cache() {
    local target_base="$1" target_tmp="$2" c_cache_hash="$3"
    local -n out_report_ref="$4"
    out_report_ref=""
    [[ -n "${c_cache_hash}" ]] || return 1
    gate_cache_try_copy "${REPO_ROOT}" "ccov_${target_base}" "${c_cache_hash}" "${target_tmp}/cached_report.txt" || return 1
    awk -v rf="${target_tmp}/cached_rep_only.txt" -v ef="${TMP_DIR}/encounters_tsv/c_${target_base}.tsv" '
        $0 == "---COV_ENCOUNTERS---" { mode = 1; next }
        mode == 0 { print > rf }
        mode == 1 { print > ef }
    ' "${target_tmp}/cached_report.txt"
    out_report_ref="$(<"${target_tmp}/cached_rep_only.txt")"
    return 0
}

finalize_c_target_report() {
    local target_rel="$1" target_base="$2" target_file="$3" target_tmp="$4" gcda_file="$5" tests_summary="$6" linked_summary="$7" c_cache_hash="$8"
    local -n out_report_ref="$9"
    local gcov_out="${target_tmp}/gcov_stdout.txt"
    ( cd "${target_tmp}" && gcov -b -o "${target_tmp}" "${target_file}" > "${gcov_out}" 2>&1 )
    local gcov_file="${target_tmp}/${target_base}.c.gcov"
    [[ -f "${gcov_file}" ]] || {
        cat "${gcov_out}" >&2
        echo "FATAL: gcov did not produce ${gcov_file}" >&2
        return 1
    }
    build_func_map "${target_file}"
    build_c_coverage_report "${gcov_file}" "${target_rel}" "${tests_summary}" "${linked_summary}" "${TOP_RANGES}"
    out_report_ref="${COV_REPORT}"
    extract_gcov_encounters_tsv "${gcov_file}" "${target_rel}" "${REPO_ROOT}" "${target_tmp}/encounters.tsv"
    cp -f "${target_tmp}/encounters.tsv" "${TMP_DIR}/encounters_tsv/c_${target_base}.tsv"
    if [[ -n "${c_cache_hash}" ]]; then
        {
            printf '%s\n' "${out_report_ref}"
            printf '%s\n' "---COV_ENCOUNTERS---"
            cat "${target_tmp}/encounters.tsv"
        } > "${target_tmp}/cov_report.txt"
        gate_cache_store "${REPO_ROOT}" "ccov_${target_base}" "${c_cache_hash}" "${target_tmp}/cov_report.txt"
    fi
    return 0
}

check_c_target_thresholds() {
    local target_rel="$1" cov_report="$2"
    printf '%s\n' "${cov_report}"
    local rc=0 cov_pct="" branch_pct="" branch_total=""
    local cov_checked=0 brpct_checked=0 brtot_checked=0 rep_line=""
    while IFS= read -r rep_line || [[ -n "${rep_line}" ]]; do
        if (( ! cov_checked )) && [[ "${rep_line}" == "COVERAGE_PCT:"* ]]; then
            cov_checked=1
            [[ "${rep_line}" =~ ^COVERAGE_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]] && cov_pct="${BASH_REMATCH[1]}"
        fi
        if (( ! brpct_checked )) && [[ "${rep_line}" == "BRANCH_PCT:"* ]]; then
            brpct_checked=1
            [[ "${rep_line}" =~ ^BRANCH_PCT:[[:space:]]*([0-9]+(\.[0-9]+)?) ]] && branch_pct="${BASH_REMATCH[1]}"
        fi
        if (( ! brtot_checked )) && [[ "${rep_line}" == "BRANCH_COVERAGE:"* ]]; then
            brtot_checked=1
            [[ "${rep_line}" =~ ([0-9]+)/([0-9]+) ]] && branch_total="${BASH_REMATCH[2]}"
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
    # Fail-closed branch coverage threshold (always enforced; missing/zero branch data fails).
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

measure_target() {
    local target_rel="$1"
    local target_base target_file
    target_base="$(basename "${target_rel}" .c)"
    target_file="${REPO_ROOT}/${target_rel}"
    [[ -f "${target_file}" ]] || { echo "FATAL: target source not found: ${target_file}" >&2; return 1; }

    local -a test_rels=() host_test_rels=() gpu_test_rels=() test_files=()
    local mapped_explicit=0 rel tf
    resolve_tests_for_target "${target_base}" test_rels mapped_explicit
    [[ "${#test_rels[@]}" -gt 0 ]] || { echo "FATAL: no V test files mapped or discovered for ${target_rel}" >&2; return 1; }
    for rel in "${test_rels[@]}"; do
        if is_gpu_test_path "${rel}"; then gpu_test_rels+=("${rel}"); else host_test_rels+=("${rel}"); fi
    done
    if [[ "${#host_test_rels[@]}" -eq 0 ]]; then
        echo "FATAL: no host V tests mapped for ${target_rel} (only GPU-gated tests: $(IFS=,; echo "${gpu_test_rels[*]}"))" >&2
        return 1
    fi
    if [[ "${#gpu_test_rels[@]}" -gt 0 ]]; then
        echo "COVERAGE_SCOPE: c_gpu_tests target=${target_base} mapped=$(IFS=,; echo "${gpu_test_rels[*]}") v_line_c=UNMEASURED(execution_gap=GPU-gated V tests require -d cuda + LD_PRELOAD and are not executed in host C-coverage runs)"
    fi
    test_rels=("${host_test_rels[@]}")
    for rel in "${test_rels[@]}"; do
        tf="${REPO_ROOT}/${rel}"
        [[ -f "${tf}" ]] || { echo "FATAL: test file not found: ${tf}" >&2; return 1; }
        test_files+=("${tf}")
    done

    local target_tmp="${TMP_DIR}/${target_base}"
    mkdir -p "${target_tmp}"
    local c_cache_hash="" cov_report="" c_cache_hit=0
    c_cache_hash="$(compute_c_target_cache_hash "${target_rel}" "${test_rels[@]}")" || c_cache_hash=""
    if try_load_c_target_cache "${target_base}" "${target_tmp}" "${c_cache_hash}" cov_report; then
        c_cache_hit=1
    fi

    if [[ "${c_cache_hit}" -eq 0 ]]; then
        local obj_file="${target_tmp}/${target_base}.o"
        local gcno_file="${target_tmp}/${target_base}.gcno"
        local gcda_file="${target_tmp}/${target_base}.gcda"
        timeout --foreground -k 5 30 gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic \
            "-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu" \
            -c "${target_file}" -o "${obj_file}"
        [[ -f "${gcno_file}" ]] || { echo "FATAL: missing .gcno artifact: ${gcno_file}" >&2; return 1; }

        resolve_cov_toolchain
        local cov_wrap="${REPO_ROOT}/.v3cache/cov_wrap/cov_wrap.sh"
        ensure_cov_wrap
        local cov_jobs c_vcache active_c=0
        c_vcache="$(resolve_c_vcache)"
        local shared_gcda_prefix="${target_tmp}/merged_gcda"
        cov_jobs="$(esv_cov_jobs)"
        mkdir -p "${c_vcache}" "${shared_gcda_prefix}"
        local -a pids=() run_dirs=()
        local i run_dir ff_aborted=0
        for i in "${!test_files[@]}"; do
            if [[ -n "${FAST_VERIFY_FAIL_FAST:-}" && -f "${FAST_VERIFY_FAIL_FAST}" ]]; then
                ff_aborted=1
                break
            fi
            run_dir="${target_tmp}/run_${i}"
            mkdir -p "${run_dir}" "${run_dir}/vtmp"
            run_dirs+=("${run_dir}")
            while (( active_c >= cov_jobs )); do
                wait -n 2>/dev/null || :
                active_c=$((active_c - 1))
            done
            (
                cd "${REPO_ROOT}"
                ES_COV_TARGET_FILE="${target_file}" \
                ES_COV_TARGET_BASE="${target_base}" \
                ES_COV_OBJ_FILE="${obj_file}" \
                ES_COV_LINK_CC="${COV_LINK_CC}" \
                ES_COV_GCOV_LINK_ARG="${COV_GCOV_LINK_ARG}" \
                ES_COV_LLD_FLAG="${COV_LLD_FLAG}" \
                ES_COV_CCACHE_BIN="${COV_CCACHE_BIN}" \
                ES_COV_LINK_FLAG="${run_dir}/.linked" \
                GCOV_PREFIX="${shared_gcda_prefix}" \
                GCOV_PREFIX_STRIP=0 \
                VTMP="${run_dir}/vtmp" \
                V3CACHE="${c_vcache}" \
                _clc_run_lowprio timeout --foreground -k 5 30 v -enable-globals -path "src:tools:@vlib:@vmodules" -cc "${cov_wrap}" test -timeout 28 "${test_rels[${i}]}" > "${run_dir}/vtest.log" 2>&1
            ) &
            pids+=("$!")
            active_c=$((active_c + 1))
        done
        if [[ "${ff_aborted}" -eq 1 ]]; then
            for i in "${!pids[@]}"; do wait "${pids[${i}]}" 2>/dev/null || :; done
            return 1
        fi
        local fail_count=0 found=""
        local -a linked_rels=()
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
        done
        [[ "${fail_count}" -eq 0 ]] || return 1
        found="$(first_entry_named "${shared_gcda_prefix}" "${target_base}.gcda")"
        if [[ -z "${found}" || ! -f "${found}" ]]; then
            echo "FATAL: missing .gcda artifacts across all test runs for ${target_rel} under ${shared_gcda_prefix}" >&2
            return 1
        fi
        mv -f "${found}" "${gcda_file}"
        local tests_summary linked_summary
        tests_summary="$(IFS=,; echo "${test_rels[*]}")"
        linked_summary="$(IFS=,; echo "${linked_rels[*]}")"
        finalize_c_target_report "${target_rel}" "${target_base}" "${target_file}" "${target_tmp}" "${gcda_file}" "${tests_summary}" "${linked_summary}" "${c_cache_hash}" cov_report || return 1
    fi
    check_c_target_thresholds "${target_rel}" "${cov_report}"
}

# Single-pass multi-target bundled C coverage via es_test_runner --mode ccov (or bounded fallback).
measure_targets_bundled() {
    local -a targets=("$@")
    local n="${#targets[@]}"
    local -a t_bases=() t_files=() t_tmps=() t_hashes=() t_reports=() t_hit=() t_tests_sum=() t_gpu_notes=()
    local -a miss_idxs=() all_miss_tests=()
    local i trel tbase tfile ttmp thash trep mapped_ex rel gpu_note
    for ((i = 0; i < n; i++)); do
        trel="${targets[${i}]}"
        tbase="$(basename "${trel}" .c)"
        tfile="${REPO_ROOT}/${trel}"
        [[ -f "${tfile}" ]] || { echo "FATAL: target source not found: ${tfile}" >&2; return 1; }
        local -a raw_rels=() host_rels=() gpu_rels=()
        mapped_ex=0
        resolve_tests_for_target "${tbase}" raw_rels mapped_ex
        [[ "${#raw_rels[@]}" -gt 0 ]] || { echo "FATAL: no V test files mapped or discovered for ${trel}" >&2; return 1; }
        for rel in "${raw_rels[@]}"; do
            if is_gpu_test_path "${rel}"; then gpu_rels+=("${rel}"); else host_rels+=("${rel}"); fi
        done
        if [[ "${#host_rels[@]}" -eq 0 ]]; then
            echo "FATAL: no host V tests mapped for ${trel} (only GPU-gated tests: $(IFS=,; echo "${gpu_rels[*]}"))" >&2
            return 1
        fi
        gpu_note=""
        if [[ "${#gpu_rels[@]}" -gt 0 ]]; then
            gpu_note="COVERAGE_SCOPE: c_gpu_tests target=${tbase} mapped=$(IFS=,; echo "${gpu_rels[*]}") v_line_c=UNMEASURED(execution_gap=GPU-gated V tests require -d cuda + LD_PRELOAD and are not executed in host C-coverage runs)"
        fi
        for rel in "${host_rels[@]}"; do
            [[ -f "${REPO_ROOT}/${rel}" ]] || { echo "FATAL: test file not found: ${REPO_ROOT}/${rel}" >&2; return 1; }
        done
        ttmp="${TMP_DIR}/${tbase}"
        mkdir -p "${ttmp}"
        thash="$(compute_c_target_cache_hash "${trel}" "${host_rels[@]}")" || thash=""
        trep=""
        t_bases+=("${tbase}"); t_files+=("${tfile}"); t_tmps+=("${ttmp}"); t_hashes+=("${thash}")
        t_tests_sum+=("$(IFS=,; echo "${host_rels[*]}")"); t_gpu_notes+=("${gpu_note}")
        if try_load_c_target_cache "${tbase}" "${ttmp}" "${thash}" trep; then
            t_hit+=(1); t_reports+=("${trep}")
        else
            t_hit+=(0); t_reports+=(""); miss_idxs+=("${i}")
            all_miss_tests+=("${host_rels[@]}")
        fi
    done

    if [[ "${#miss_idxs[@]}" -gt 0 ]]; then
        local c_budget cc_jobs active_g=0 mi idx obj_f gcno_f obj_hash obj_dir obj_stage gcc_ver
        local obj_cache_root="${REPO_ROOT}/.v3cache/ccov_objs"
        mkdir -p "${obj_cache_root}"
        gcc_ver="$(gcc --version | head -n 1)"
        local -a t_objs=() t_gcnos=()
        for ((i = 0; i < n; i++)); do t_objs+=(""); t_gcnos+=(""); done
        c_budget="$(esv_cov_jobs)"
        cc_jobs="${c_budget}"
        if (( cc_jobs < 1 )); then cc_jobs=1; fi
        local -a g_pids=()
        for idx in "${miss_idxs[@]}"; do
            obj_hash=""
            if [[ -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
                local oh_rc=0
                obj_hash="$(
                    if declare -F gate_cache_emit_c_include_closure_nul >/dev/null 2>&1; then
                        gate_cache_emit_c_include_closure_nul "${REPO_ROOT}" "${targets[${idx}]}"
                    else
                        printf '%s\0' "${targets[${idx}]}"
                    fi | gate_cache_hash_nul_stdin "${REPO_ROOT}" "ccov_obj_v1:${targets[${idx}]}:${gcc_ver}"
                )" || oh_rc=$?
                if [[ "${oh_rc}" -ne 0 || -z "${obj_hash}" ]]; then
                    echo "WARN [ccov_objs]: gate_cache_hash_nul_stdin failed for ${targets[${idx}]} (rc=${oh_rc}); compiling uncached" >&2
                    obj_hash=""
                fi
            fi
            if [[ -n "${obj_hash}" ]]; then
                obj_dir="${obj_cache_root}/${t_bases[${idx}]}_${obj_hash:0:16}"
                obj_f="${obj_dir}/${t_bases[${idx}]}.o"
                gcno_f="${obj_dir}/${t_bases[${idx}]}.gcno"
            else
                obj_dir="${t_tmps[${idx}]}"
                obj_f="${obj_dir}/${t_bases[${idx}]}.o"
                gcno_f="${obj_dir}/${t_bases[${idx}]}.gcno"
            fi
            t_objs[${idx}]="${obj_f}"
            t_gcnos[${idx}]="${gcno_f}"
            # Reuse immutable (obj, gcno) pair keyed on source closure so gcc's
            # non-deterministic coverage stamp never busts ccov_bins across runs.
            if [[ -n "${obj_hash}" && -f "${obj_f}" && -f "${gcno_f}" ]]; then
                continue
            fi
            while (( active_g >= c_budget )); do
                wait -n 2>/dev/null || :
                active_g=$((active_g - 1))
            done
            (
                if [[ -n "${obj_hash}" ]]; then
                    obj_stage="$(mktemp -d "${obj_cache_root}/.${t_bases[${idx}]}.tmp.XXXXXX")"
                    timeout --foreground -k 5 30 gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic \
                        "-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu" \
                        -c "${t_files[${idx}]}" -o "${obj_stage}/${t_bases[${idx}]}.o"
                    if [[ ! -f "${obj_stage}/${t_bases[${idx}]}.o" || ! -f "${obj_stage}/${t_bases[${idx}]}.gcno" ]]; then
                        rm -rf "${obj_stage}"
                        exit 1
                    fi
                    if [[ -f "${obj_f}" && -f "${gcno_f}" ]]; then
                        rm -rf "${obj_stage}"
                    elif ! mv -T "${obj_stage}" "${obj_dir}" 2>/dev/null; then
                        rm -rf "${obj_stage}"
                        if [[ ! -f "${obj_f}" || ! -f "${gcno_f}" ]]; then
                            echo "FATAL: failed to publish cached .o/.gcno pair to ${obj_dir}" >&2
                            exit 1
                        fi
                    fi
                else
                    timeout --foreground -k 5 30 gcc -O0 -fprofile-arcs -ftest-coverage -fprofile-update=atomic \
                        "-I${REPO_ROOT}/kernels/include" "-I${REPO_ROOT}/kernels/cpu" \
                        -c "${t_files[${idx}]}" -o "${obj_f}"
                fi
            ) &
            g_pids+=("$!")
            active_g=$((active_g + 1))
        done
        local g_rc=0
        for mi in "${!g_pids[@]}"; do
            if ! wait "${g_pids[${mi}]}"; then g_rc=1; fi
        done
        [[ "${g_rc}" -eq 0 ]] || { echo "FATAL: instrumented target compilation failed" >&2; return 1; }
        local b_dir="${TMP_DIR}/bundled_ccov"
        local tmap="${b_dir}/targets.map"
        local ccov_list="${b_dir}/ccov_tests.list"
        local linked_dir="${b_dir}/linked"
        local shared_gcda_prefix="${b_dir}/merged_gcda"
        local c_vcache
        c_vcache="$(resolve_c_vcache)"
        mkdir -p "${b_dir}" "${linked_dir}" "${shared_gcda_prefix}" "${c_vcache}"
        : > "${tmap}"
        for idx in "${miss_idxs[@]}"; do
            obj_f="${t_objs[${idx}]}"
            gcno_f="${t_gcnos[${idx}]}"
            [[ -f "${obj_f}" && -f "${gcno_f}" ]] || { echo "FATAL: missing .o/.gcno artifact: ${obj_f}" >&2; return 1; }
            if [[ "${gcno_f}" != "${t_tmps[${idx}]}/${t_bases[${idx}]}.gcno" ]]; then
                cp -f "${gcno_f}" "${t_tmps[${idx}]}/${t_bases[${idx}]}.gcno"
            fi
            printf '%s|%s|%s\n' "${t_bases[${idx}]}" "${t_files[${idx}]}" "${obj_f}" >> "${tmap}"
        done
        order_unique_strings all_miss_tests
        printf '%s\n' "${all_miss_tests[@]}" > "${ccov_list}"

        resolve_cov_toolchain
        local cov_wrap="${REPO_ROOT}/.v3cache/cov_wrap/cov_wrap.sh"
        ensure_cov_wrap
        local v_bin=""
        v_bin="$(command -v v 2>/dev/null || echo "${HOME}/.local/bin/v")"
        [[ -x "${v_bin}" ]] || { echo "FATAL: V compiler not found" >&2; return 1; }
        local runner_bin="${REPO_ROOT}/build/bin/es_test_runner"
        if [[ -x "${runner_bin}" ]]; then
            local r_out="${b_dir}/runner.out" r_rc=0 base_cc_jobs="${cc_jobs}"
            if [[ -n "${ESV_FV_WORK_TMP:-}" ]]; then
                base_cc_jobs="${ESV_COV_JOBS:-1}"
                [[ "${base_cc_jobs}" =~ ^[1-9][0-9]*$ ]] || base_cc_jobs=1
            fi
            set +e
            ES_COV_LINK_CC="${COV_LINK_CC}" \
            ES_COV_GCOV_LINK_ARG="${COV_GCOV_LINK_ARG}" \
            _clc_run_lowprio timeout --foreground -k 5 90 "${runner_bin}" \
                --repo "${REPO_ROOT}" --mode ccov --list "${ccov_list}" \
                --v-bin "${v_bin}" --vcache "${c_vcache}" --cc-wrap "${cov_wrap}" \
                --cov-target-map "${tmap}" --cov-linked-dir "${linked_dir}" \
                --cov-gcda-dir "${shared_gcda_prefix}" \
                --jobs "${base_cc_jobs}" --run-jobs "${base_cc_jobs}" --timeout 30 > "${r_out}" 2>&1
            r_rc=$?
            set -e
            if [[ "${r_rc}" -ne 0 ]]; then
                cat "${r_out}" >&2
                echo "FATAL: es_test_runner --mode ccov failed (rc=${r_rc})" >&2
                return 1
            fi
        else
            local -a fb_pids=() fb_dirs=()
            local active_f=0 ti=0 fb_d="" fb_rc=0
            for ti in "${!all_miss_tests[@]}"; do
                if [[ -n "${FAST_VERIFY_FAIL_FAST:-}" && -f "${FAST_VERIFY_FAIL_FAST}" ]]; then
                    for mi in "${!fb_pids[@]}"; do wait "${fb_pids[${mi}]}" 2>/dev/null || :; done
                    return 1
                fi
                fb_d="${b_dir}/fb_${ti}"
                mkdir -p "${fb_d}/vtmp"
                fb_dirs+=("${fb_d}")
                while (( active_f >= c_budget )); do
                    wait -n 2>/dev/null || :
                    active_f=$((active_f - 1))
                done
                (
                    cd "${REPO_ROOT}"
                    ES_COV_TARGET_MAP="${tmap}" \
                    ES_COV_LINKED_DIR="${linked_dir}" \
                    ES_COV_LINK_CC="${COV_LINK_CC}" \
                    ES_COV_GCOV_LINK_ARG="${COV_GCOV_LINK_ARG}" \
                    ES_COV_LLD_FLAG="${COV_LLD_FLAG}" \
                    ES_COV_CCACHE_BIN="${COV_CCACHE_BIN}" \
                    GCOV_PREFIX="${shared_gcda_prefix}" \
                    GCOV_PREFIX_STRIP=0 \
                    VTMP="${fb_d}/vtmp" \
                    V3CACHE="${c_vcache}" \
                    _clc_run_lowprio timeout --foreground -k 5 30 "${v_bin}" -enable-globals -path "src:tools:@vlib:@vmodules" -cc "${cov_wrap}" test -timeout 28 "${all_miss_tests[${ti}]}" > "${fb_d}/vtest.log" 2>&1
                ) &
                fb_pids+=("$!")
                active_f=$((active_f + 1))
            done
            for ti in "${!fb_pids[@]}"; do
                if ! wait "${fb_pids[${ti}]}"; then
                    echo "FATAL: coverage test run failed: ${all_miss_tests[${ti}]}" >&2
                    cat "${fb_dirs[${ti}]}/vtest.log" >&2
                    fb_rc=1
                fi
            done
            [[ "${fb_rc}" -eq 0 ]] || return 1
        fi

        local found="" gcda_f="" trep_out=""
        for idx in "${miss_idxs[@]}"; do
            if [[ ! -f "${linked_dir}/${t_bases[${idx}]}.linked" ]]; then
                echo "FATAL: bundled ccov did not link target ${targets[${idx}]} (missing ${linked_dir}/${t_bases[${idx}]}.linked)" >&2
                return 1
            fi
            found="$(first_entry_named "${shared_gcda_prefix}" "${t_bases[${idx}]}.gcda")"
            if [[ -z "${found}" || ! -f "${found}" ]]; then
                echo "FATAL: missing .gcda artifact for ${targets[${idx}]} under ${shared_gcda_prefix}" >&2
                return 1
            fi
            gcda_f="${t_tmps[${idx}]}/${t_bases[${idx}]}.gcda"
            mv -f "${found}" "${gcda_f}"
            finalize_c_target_report "${targets[${idx}]}" "${t_bases[${idx}]}" "${t_files[${idx}]}" "${t_tmps[${idx}]}" "${gcda_f}" "${t_tests_sum[${idx}]}" "${t_bases[${idx}]}.linked" "${t_hashes[${idx}]}" trep_out || return 1
            t_reports[${idx}]="${trep_out}"
        done
    fi

    local overall_t=0
    for ((i = 0; i < n; i++)); do
        if (( i > 0 )); then echo ""; fi
        if [[ -n "${t_gpu_notes[${i}]}" ]]; then echo "${t_gpu_notes[${i}]}"; fi
        if ! check_c_target_thresholds "${targets[${i}]}" "${t_reports[${i}]}"; then
            overall_t=1
        fi
    done
    return "${overall_t}"
}

# measure_v_targets lives in scripts/lib/verify_cov/line_coverage_v_helpers.sh.

print_coverage_scope_gaps() {
    echo "COVERAGE_SCOPE: cpu_c=measured(gcov line+branch)"
    if [[ "${#V_TARGET_REQS[@]}" -gt 0 ]]; then
        if [[ "${V_COVERAGE_MEASURED:-0}" -eq 1 && -n "${V_COVERAGE_PCT:-}" ]]; then
            echo "COVERAGE_SCOPE: v_line=measured(scope=${V_SCOPE_LABEL},tests=${#V_TARGETS[@]},pct=${V_COVERAGE_PCT},threshold=${MIN_V_PCT:-none})"
        elif [[ "${OVERALL_RC}" -ne 0 && "${_clc_vcov_started:-0}" -eq 0 ]]; then
            echo "COVERAGE_SCOPE: v_line=UNMEASURED(skipped after C coverage failure)"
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

CLC_TOP_HASH=""
CLC_TOP_OUT=""
if [[ "${SELF_TEST}" -eq 0 && -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    _clc_self_hash="$(gate_cache_hash_files "${REPO_ROOT}" \
        "scripts/check_line_coverage.sh" \
        "scripts/lib/verify_cov/line_coverage_helpers.sh" \
        "scripts/lib/verify_cov/line_coverage_v_helpers.sh" \
        "scripts/lib/verify_cov/coverage_encounters.sh" \
        "scripts/lib/gate_helpers/gate_cache.sh")" || _clc_self_hash=""
    if [[ -n "${_clc_self_hash}" ]]; then
        _clc_runner_sha="ABSENT"
        if [[ -f "${REPO_ROOT}/build/bin/es_test_runner" ]]; then
            _clc_runner_sha="$(sha256sum "${REPO_ROOT}/build/bin/es_test_runner")" || _clc_runner_sha=""
            _clc_runner_sha="${_clc_runner_sha%% *}"
        fi
        _clc_vreq_key="$(IFS=,; echo "${V_TARGET_REQS[*]}")"
        _clc_key="clc_top_v2:${_clc_self_hash}:runner=${_clc_runner_sha}:t=${TARGET_ARG}:top=${TOP_RANGES}:mp=${MIN_PCT}:mbp=${MIN_BRANCH_PCT}:vr=${_clc_vreq_key}:mvp=${MIN_V_PCT}:ee=${EMIT_ENCOUNTERS_ARG}:su=${SUITE_NAME_ARG}"
        _clc_cache_ok=1
        _clc_closure_file="${TMP_DIR}/clc_top_closure.nul"
        : > "${_clc_closure_file}"
        for _trel in "${TARGET_RELS[@]}"; do
            _tbase="$(basename "${_trel}" .c)"
            if declare -F gate_cache_emit_c_include_closure_nul >/dev/null 2>&1; then
                gate_cache_emit_c_include_closure_nul "${REPO_ROOT}" "${_trel}" >> "${_clc_closure_file}" || _clc_cache_ok=0
            else
                printf '%s\0' "${_trel}" >> "${_clc_closure_file}"
            fi
            _clc_trels=()
            _clc_tmap=0
            resolve_tests_for_target "${_tbase}" _clc_trels _clc_tmap || _clc_cache_ok=0
            _clc_host_trels=()
            for _tr in "${_clc_trels[@]}"; do
                if ! is_gpu_test_path "${_tr}"; then
                    _clc_host_trels+=("${_tr}")
                fi
            done
            if [[ "${#_clc_host_trels[@]}" -gt 0 ]]; then
                gate_cache_emit_v_pkg_closure_nul "${REPO_ROOT}" "${_clc_host_trels[@]}" >> "${_clc_closure_file}" || _clc_cache_ok=0
            fi
        done
        if [[ "${#V_TARGET_REQS[@]}" -gt 0 ]]; then
            if resolve_v_targets >/dev/null 2>&1 && [[ "${#V_TARGETS[@]}" -gt 0 ]]; then
                gate_cache_emit_v_pkg_closure_nul "${REPO_ROOT}" "${V_TARGETS[@]}" >> "${_clc_closure_file}" || _clc_cache_ok=0
                # Reset globals populated by resolve_v_targets so normal execution runs identically.
                V_TARGETS=()
                V_SCOPE_LABEL=""
                V_GPU_MAPPED=()
            else
                _clc_cache_ok=0
            fi
        fi
        if [[ "${_clc_cache_ok}" -eq 1 && -s "${_clc_closure_file}" ]]; then
            CLC_TOP_HASH="$(gate_cache_hash_nul_stdin "${REPO_ROOT}" "${_clc_key}" < "${_clc_closure_file}")" || CLC_TOP_HASH=""
        fi
        if [[ -n "${CLC_TOP_HASH}" ]]; then
            if [[ "${EMIT_ENCOUNTERS_ARG}" == "none" || -s "${EMIT_ENCOUNTERS_PATH}" ]]; then
                if gate_cache_try_hit "${REPO_ROOT}" "line_cov_top" "${CLC_TOP_HASH}"; then
                    exit 0
                fi
            fi
        fi
    fi
fi

if [[ -n "${CLC_TOP_HASH}" ]]; then
    CLC_TOP_OUT="${TMP_DIR}/line_cov_top.out"
    exec 3>&1
    exec > "${CLC_TOP_OUT}"
fi

OVERALL_RC=0
_clc_vcov_started=0
_clc_cov_budget="$(esv_cov_jobs)"
_clc_tjobs="${_clc_cov_budget}"
if (( _clc_tjobs > 3 )); then _clc_tjobs=3; fi
if (( _clc_tjobs < 1 )); then _clc_tjobs=1; fi
_clc_per_target_jobs=$(( _clc_cov_budget / _clc_tjobs ))
if (( _clc_per_target_jobs < 1 )); then _clc_per_target_jobs=1; fi
_clc_v_budget="${_clc_cov_budget}"
if [[ -n "${ESV_FV_WORK_TMP:-}" ]]; then
    _clc_v_budget="${ESV_COV_JOBS:-1}"
    [[ "${_clc_v_budget}" =~ ^[1-9][0-9]*$ ]] || _clc_v_budget=1
fi
if (( _clc_v_budget < 1 )); then _clc_v_budget=1; fi

if [[ "${#TARGET_RELS[@]}" -eq 1 ]]; then
    if ! ESV_COV_JOBS="${_clc_per_target_jobs}" measure_target "${TARGET_RELS[0]}"; then
        OVERALL_RC=1
    fi
elif [[ "${#TARGET_RELS[@]}" -gt 1 ]]; then
    if ! measure_targets_bundled "${TARGET_RELS[@]}"; then
        OVERALL_RC=1
    fi
fi

if [[ "${OVERALL_RC}" -eq 0 && "${#V_TARGET_REQS[@]}" -gt 0 ]]; then
    if ! resolve_v_targets; then
        OVERALL_RC=1
    elif [[ "${#V_TARGETS[@]}" -eq 0 ]]; then
        echo "FATAL: --v-target resolved to zero V tests (scope=${V_SCOPE_LABEL})" >&2
        OVERALL_RC=1
    else
        _clc_vcov_started=1
    fi
fi

if [[ "${OVERALL_RC}" -eq 0 && "${_clc_vcov_started}" -eq 1 ]]; then
    if ! ESV_COV_JOBS="${_clc_v_budget}" measure_v_targets "${V_TARGETS[@]}"; then
        OVERALL_RC=1
    elif [[ "${V_COVERAGE_MEASURED:-0}" -ne 1 || -z "${V_COVERAGE_PCT:-}" ]]; then
        OVERALL_RC=1
    fi
fi
if [[ "${#TARGET_RELS[@]}" -eq 0 && "${#V_TARGET_REQS[@]}" -eq 0 ]]; then
    if [[ -n "${CLC_TOP_OUT}" ]]; then
        exec 1>&3 3>&-
        cat "${CLC_TOP_OUT}"
    fi
    echo "FATAL: --target none requires --v-target" >&2
    exit 2
fi
resolve_suite_name() {
    if [[ -n "${SUITE_NAME_ARG}" ]]; then
        printf '%s' "${SUITE_NAME_ARG}"
        return 0
    fi
    local c_part="" v_part=""
    if [[ "${#TARGET_RELS[@]}" -gt 0 ]]; then
        if [[ "${TARGET_ARG}" == "all" ]]; then
            c_part="c:all"
        else
            c_part="c:$(basename "${TARGET_ARG}" .c)"
        fi
    fi
    if [[ "${#V_TARGET_REQS[@]}" -gt 0 ]]; then
        if [[ "${#V_TARGETS[@]}" -eq 1 && "${V_SCOPE_LABEL}" == "explicit" ]]; then
            v_part="v:${V_TARGETS[0]}"
        elif [[ -n "${V_SCOPE_LABEL}" ]]; then
            v_part="v:${V_SCOPE_LABEL}"
        else
            v_part="v:targets"
        fi
    fi
    if [[ -n "${c_part}" && -n "${v_part}" ]]; then
        printf '%s+%s' "${c_part}" "${v_part}"
    elif [[ -n "${c_part}" ]]; then
        printf '%s' "${c_part}"
    elif [[ -n "${v_part}" ]]; then
        printf '%s' "${v_part}"
    else
        printf 'default'
    fi
}

if [[ -n "${EMIT_ENCOUNTERS_PATH}" ]]; then
    _enc_tsvs=()
    for _et in "${TMP_DIR}/encounters_tsv"/*.tsv; do
        [[ -f "${_et}" ]] && _enc_tsvs+=("${_et}")
    done
    if [[ "${#_enc_tsvs[@]}" -gt 0 ]]; then
        _resolved_suite="$(resolve_suite_name)"
        _now_ms="$(date +%s%3N)"
        if merge_and_emit_coverage_encounters "${EMIT_ENCOUNTERS_PATH}" "${_resolved_suite}" "${_now_ms}" "${_enc_tsvs[@]}"; then
            echo "COVERAGE_ENCOUNTERS: path=${EMIT_ENCOUNTERS_PATH} suite=${_resolved_suite}"
        else
            OVERALL_RC=1
        fi
    fi
fi
print_coverage_scope_gaps
if [[ -n "${CLC_TOP_OUT}" ]]; then
    exec 1>&3 3>&-
    cat "${CLC_TOP_OUT}"
    if [[ "${OVERALL_RC}" -eq 0 ]]; then
        gate_cache_store "${REPO_ROOT}" "line_cov_top" "${CLC_TOP_HASH}" "${CLC_TOP_OUT}"
    fi
fi
exit "${OVERALL_RC}"
