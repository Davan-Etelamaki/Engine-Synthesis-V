#!/usr/bin/env bash
# mutation_campaign.sh — Reusable, parallel, isolated mutation-testing runner.
# Runs single-line semantic mutants inside an isolated temporary snapshot copy
# (never mutates the live repository), writes a durable JSONL report, and
# prints a summary scorecard with top survived mutation sites.
#
# Pure bash + POSIX tools (zero dynamic scripting interpreters).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
if [[ -f "${REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" ]]; then
    # shellcheck source=lib/verify_cov/cpu_budget.sh
    source "${REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh"
fi
if [[ ! -f "${REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" ]]; then
    echo "FATAL: missing ${REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" >&2
    exit 2
fi
# shellcheck source=lib/verify_cov/mutation_suite_resolve.sh
source "${REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh"
if [[ ! -f "${REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh" ]]; then
    echo "FATAL: missing ${REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh" >&2
    exit 2
fi
# shellcheck source=lib/verify_cov/mutation_discover.sh
source "${REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh"
if [[ ! -f "${REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh" ]]; then
    echo "FATAL: missing ${REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh" >&2
    exit 2
fi
# shellcheck source=lib/verify_cov/mutation_baseline.sh
source "${REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh"

DEFAULT_DIRS="src/cognition,src/kv,src/scheduler,src/tokenizer,src/diffusion,src/server,src/loader,src/model,src/draft,src/weight_reader,src/cuda,src/multimodal"
DIRS_RAW=()
FILE_ARGS=()
GATE_MODE=0
GATE_MIN_KILLED=1
GATE_MAX_SURVIVED=0
GATE_MIN_KILL_PCT="0"
MAX_MUTANTS=100
if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
    DEFAULT_JOBS="$(esv_max_cpu_jobs)"
else
    DEFAULT_JOBS=4
fi
if [[ "${DEFAULT_JOBS}" -gt 4 ]]; then
    DEFAULT_JOBS=4
fi
if [[ "${DEFAULT_JOBS}" -lt 2 ]]; then
    DEFAULT_JOBS=2
fi
JOBS="${DEFAULT_JOBS}"
SEED=42
OUT_FILE="/tmp/esv_mutation_report.jsonl"
TIMEOUT_SEC=28
MAX_FALLBACK_TESTS=6
AFFECTED_TESTS=0
COVERAGE_FILE=""
OP_MODE="all"
IMPACT_RANK=0
PREFER_DIFF=0
SELF_TEST=0
INTERNAL_RUN_ONE=0
INTERNAL_SNAP=""
INTERNAL_MID=""

usage() {
    cat <<'EOF'
Usage: mutation_campaign.sh [options]

Options:
  --dir <subdir>       Target subdir (repeatable or comma-separated).
                       Default: src/cognition,src/kv,src/scheduler,src/tokenizer,src/diffusion,src/server,
                                src/loader,src/model,src/draft,src/weight_reader,src/cuda,src/multimodal
  --file <rel.v>       Target a single non-test .v file under src/ (repeatable).
  --gate               Fail-closed gate mode: exit nonzero when zero mutants ran, zero were killed,
                       killed < --min-killed, survived > --max-survived, or kill rate < --min-kill-pct.
  --min-killed <N>     Gate minimum KILLED mutants (default: 1).
  --max-survived <N>   Gate maximum SURVIVED mutants (default: 0).
  --min-kill-pct <P>   Gate minimum kill rate percent over valid (non-compile-err) mutants (default: 0).
  --max-mutants <N>    Max mutants to execute (default: 100; 0 = all discovered).
  --jobs <J>           Parallel workers (default: esv_max_cpu_jobs, strictly < 50% host CPU).
  --seed <S>           Deterministic shuffle seed (default: 42).
  --out <path>         JSONL output path (default: /tmp/esv_mutation_report.jsonl).
  --timeout <sec>      Per-mutant test timeout in seconds (default: 28; +2s kill grace <= 30s).
  --affected-tests     Prefer solution_graph --affected-tests when available.
  --coverage <path>    Restrict mutation sites to covered lines (LCOV SF:/DA: or TSV file\tline).
  --operators <mode>   all (default) or selective4 (ERR_GUARD, ROR, LCR, AOR).
  --impact-rank        Rank mutants by fault impact (ERR_GUARD > ROR > LCR > AOR) before limit.
  --prefer-diff        Prioritize mutants on git diff -U0 HEAD lines (fallback: all).
  --repo <dir>         Override repository root (default: parent of scripts/).
  --self-test          Run isolated smoke test proving baseline pass, killed mutant, and cleanup.
  -h, --help           Show this help message.
EOF
}

run_one_mutant() {
    set +e
    trap - ERR
    local snap_root="$1"
    local mid="$2"
    local manifest="${snap_root}/selected.tsv"
    local cfg_file="${snap_root}/config.env"
    # shellcheck source=/dev/null
    source "${cfg_file}"

    local row
    row="$(LC_ALL=C awk -F '\t' -v id="${mid}" '$1 == id { print; exit }' "${manifest}")"
    if [[ -z "${row}" ]]; then
        echo "FATAL: mutant id ${mid} not found in manifest" >&2
        return 2
    fi

    local id rel_file line_num kind before_tok after_tok suite_label suite_args
    IFS=$'\t' read -r id rel_file line_num kind before_tok after_tok suite_label suite_args <<< "${row}"

    local worker_dir="${snap_root}/workers/w_${id}"
    local vtmp="${worker_dir}/.vtmp"
    local vcache="${snap_root}/.shared_vcache"
    local log_file="${worker_dir}/test.log"
    mkdir -p "${vtmp}" "${vcache}"

    setup_worker_sandbox "${snap_root}" "${worker_dir}" "${rel_file}"
    apply_mutant_to_file \
        "${snap_root}/repo/${rel_file}" \
        "${worker_dir}/${rel_file}" \
        "${line_num}" \
        "${kind}" \
        "${before_tok}" \
        "${after_tok}"

    local -a test_targets=()
    local tok
    for tok in ${suite_args}; do
        test_targets+=("${tok}")
    done

    local use_cuda=0
    local in_cuda_block=0
    if is_line_in_cuda_if_block "${snap_root}/repo/${rel_file}" "${line_num}"; then
        in_cuda_block=1
        use_cuda=1
    fi
    for tok in "${test_targets[@]}"; do
        case "${tok}" in
            *_gpu_test.v|*_gpu_integration_test.v) use_cuda=1 ;;
        esac
    done
    local cuda_preload=""
    if [[ "${in_cuda_block}" -eq 1 ]]; then
        local fdir stem gfile
        fdir="$(dirname "${rel_file}")"
        stem="$(basename "${rel_file}" .v)"
        while IFS= read -r gfile; do
            [[ -n "${gfile}" ]] || continue
            local already=0
            for tok in "${test_targets[@]}"; do
                if [[ "${tok}" == "${gfile}" ]]; then
                    already=1
                    break
                fi
            done
            if [[ "${already}" -eq 0 ]]; then
                test_targets+=("${gfile}")
            fi
        done < <(
            cd "${snap_root}/repo"
            find "${fdir}" -maxdepth 1 -type f \
                \( -name "${stem}_gpu_test.v" -o -name "${stem}_*_gpu_test.v" -o -name "${stem}_gpu_integration_test.v" \) \
                | LC_ALL=C sort
        )
        cuda_preload="$(detect_cuda_preload "${worker_dir}")"
    fi
    local -a v_flags=(-cc tcc -enable-globals)
    if [[ "${use_cuda}" -eq 1 ]]; then
        v_flags=(-cc tcc -d cuda -enable-globals)
    fi

    local start_ns end_ns elapsed_ms rc
    start_ns="$(date +%s%N)"
    rc=0
    (
        cd "${worker_dir}"
        if [[ -n "${cuda_preload}" ]]; then
            local cuda_lib_dir
            cuda_lib_dir="$(dirname "${cuda_preload}")"
            LD_LIBRARY_PATH="${cuda_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
                LD_PRELOAD="${cuda_preload}${LD_PRELOAD:+:${LD_PRELOAD}}" \
                VTMP="${vtmp}" V3CACHE="${vcache}" timeout -k 2 "${TIMEOUT_SEC}" \
                "${V_BIN}" "${v_flags[@]}" -path "src:tools:@vlib:@vmodules" test -timeout "${TIMEOUT_SEC}" \
                "${test_targets[@]}"
        else
            VTMP="${vtmp}" V3CACHE="${vcache}" timeout -k 2 "${TIMEOUT_SEC}" \
                "${V_BIN}" "${v_flags[@]}" -path "src:tools:@vlib:@vmodules" test -timeout "${TIMEOUT_SEC}" \
                "${test_targets[@]}"
        fi
    ) > "${log_file}" 2>&1 || rc=$?
    end_ns="$(date +%s%N)"
    elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))

    local status
    status="$(classify_result "${rc}" "${log_file}")"

    local out_json="${snap_root}/results/$(printf '%06d' "${id}").jsonl"
    jq -cn \
        --argjson id "${id}" \
        --arg file "${rel_file}" \
        --argjson line "${line_num}" \
        --arg kind "${kind}" \
        --arg before "${before_tok}" \
        --arg after "${after_tok}" \
        --arg status "${status}" \
        --argjson elapsed_ms "${elapsed_ms}" \
        --arg suite "${suite_label}" \
        '{id:$id,file:$file,line:$line,kind:$kind,before:$before,after:$after,status:$status,elapsed_ms:$elapsed_ms,suite:$suite}' \
        > "${out_json}"

    rm -rf "${worker_dir}"
    return 0
}

# Parse CLI args.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            [[ -n "${2:-}" ]] || { echo "FATAL: --dir requires a path" >&2; exit 2; }
            DIRS_RAW+=("${2}")
            shift 2
            ;;
        --file)
            [[ -n "${2:-}" ]] || { echo "FATAL: --file requires a path relative to repo root" >&2; exit 2; }
            FILE_ARGS+=("${2}")
            shift 2
            ;;
        --gate)
            GATE_MODE=1
            shift
            ;;
        --min-killed)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "FATAL: --min-killed requires a non-negative integer" >&2; exit 2; }
            GATE_MIN_KILLED="${2}"
            shift 2
            ;;
        --max-survived)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "FATAL: --max-survived requires a non-negative integer" >&2; exit 2; }
            GATE_MAX_SURVIVED="${2}"
            shift 2
            ;;
        --min-kill-pct)
            [[ "${2:-}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FATAL: --min-kill-pct requires a non-negative number" >&2; exit 2; }
            GATE_MIN_KILL_PCT="${2}"
            shift 2
            ;;
        --max-mutants)
            [[ -n "${2:-}" ]] || { echo "FATAL: --max-mutants requires an integer" >&2; exit 2; }
            MAX_MUTANTS="${2}"
            shift 2
            ;;
        --jobs)
            [[ -n "${2:-}" ]] || { echo "FATAL: --jobs requires an integer" >&2; exit 2; }
            JOBS="${2}"
            shift 2
            ;;
        --seed)
            [[ -n "${2:-}" ]] || { echo "FATAL: --seed requires a value" >&2; exit 2; }
            SEED="${2}"
            shift 2
            ;;
        --out)
            [[ -n "${2:-}" ]] || { echo "FATAL: --out requires a path" >&2; exit 2; }
            OUT_FILE="${2}"
            shift 2
            ;;
        --timeout)
            [[ -n "${2:-}" ]] || { echo "FATAL: --timeout requires seconds" >&2; exit 2; }
            TIMEOUT_SEC="${2}"
            shift 2
            ;;
        --affected-tests)
            AFFECTED_TESTS=1
            shift
            ;;
        --coverage)
            [[ -n "${2:-}" ]] || { echo "FATAL: --coverage requires a path" >&2; exit 2; }
            COVERAGE_FILE="${2}"
            shift 2
            ;;
        --operators)
            [[ "${2:-}" == "all" || "${2:-}" == "selective4" ]] || { echo "FATAL: --operators must be all or selective4" >&2; exit 2; }
            OP_MODE="${2}"
            shift 2
            ;;
        --impact-rank)
            IMPACT_RANK=1
            shift
            ;;
        --prefer-diff) PREFER_DIFF=1; shift ;;
        --repo)
            [[ -n "${2:-}" && -d "${2}" ]] || { echo "FATAL: --repo requires an existing directory" >&2; exit 2; }
            REPO_ROOT="$(cd "${2}" && pwd)"
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --_run-one)
            INTERNAL_RUN_ONE=1
            INTERNAL_SNAP="${2:-}"
            INTERNAL_MID="${3:-}"
            shift 3
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${INTERNAL_RUN_ONE}" -eq 1 ]]; then
    run_one_mutant "${INTERNAL_SNAP}" "${INTERNAL_MID}"
    exit $?
fi

# Validate numeric flags.
[[ "${MAX_MUTANTS}" =~ ^[0-9]+$ ]] || { echo "FATAL: --max-mutants must be non-negative integer" >&2; exit 2; }
[[ "${JOBS}" =~ ^[0-9]+$ && "${JOBS}" -ge 1 ]] || { echo "FATAL: --jobs must be positive integer" >&2; exit 2; }
if [[ ! "${TIMEOUT_SEC}" =~ ^[1-9][0-9]?$ ]] || (( 10#${TIMEOUT_SEC} + 2 > 30 )); then
    echo "FATAL: --timeout ${TIMEOUT_SEC} must be an integer in 1..28 seconds (+2s kill grace <= 30s)" >&2
    exit 2
fi

command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required" >&2; exit 2; }
command -v awk >/dev/null 2>&1 || { echo "FATAL: awk is required" >&2; exit 2; }
command -v timeout >/dev/null 2>&1 || { echo "FATAL: timeout is required" >&2; exit 2; }

V_BIN="$(command -v v || true)"
if [[ -z "${V_BIN}" ]]; then
    echo "FATAL: v compiler not found in PATH" >&2
    exit 2
fi

# Normalize comma-separated / repeatable --dir arguments.
TARGET_DIRS=()
if [[ "${#DIRS_RAW[@]}" -eq 0 ]]; then
    DIRS_RAW=("${DEFAULT_DIRS}")
fi
for raw in "${DIRS_RAW[@]}"; do
    IFS=',' read -r -a parts <<< "${raw}"
    for p in "${parts[@]}"; do
        p="${p#/}"
        p="${p%/}"
        [[ -n "${p}" ]] && TARGET_DIRS+=("${p}")
    done
done

OUT_TMP=""
SNAP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/esv_mut_$$.XXXXXX")"
cleanup() {
    if [[ -n "${OUT_TMP}" && -f "${OUT_TMP}" ]]; then
        rm -f "${OUT_TMP}"
    fi
    if [[ -n "${SNAP_ROOT}" && -d "${SNAP_ROOT}" ]]; then
        rm -rf "${SNAP_ROOT}"
    fi
}
trap cleanup EXIT INT TERM

mkdir -p "${SNAP_ROOT}/repo" "${SNAP_ROOT}/workers" "${SNAP_ROOT}/results"

select_mutants() {
    select_mutants_ranked "$1" "$2" "$3" "$4" "${OP_MODE}" "${IMPACT_RANK}"
}

apply_mutation_gate() {
    local report_file="$1"
    local discovered="$2"
    local executed="$3"
    local replaced="${4:-0}"
    local gate_stats
    gate_stats="$(jq -scr '
        def pct(a; b): if b == 0 then 0 else ((a * 10000 / b) | round / 100) end;
        . as $rows |
        ($rows | map(select(.status == "KILLED")) | length) as $killed |
        ($rows | map(select(.status == "SURVIVED")) | length) as $survived |
        ($rows | map(select(.status == "COMPILE_ERR")) | length) as $compile_err |
        ($rows | map(select(.status == "TIMEOUT")) | length) as $timeout |
        ($killed + $survived + $timeout) as $valid |
        [$killed, $survived, $compile_err, $timeout, $valid, pct($killed; $valid), ($rows | length)] | @tsv
    ' "${report_file}")"
    local g_killed g_survived g_compile_err g_timeout g_valid g_kill_pct g_total
    IFS=$'\t' read -r g_killed g_survived g_compile_err g_timeout g_valid g_kill_pct g_total <<< "${gate_stats}"
    local gate_fail=""
    if [[ "${discovered}" -le 0 || "${executed}" -le 0 || "${g_total}" -le 0 ]]; then
        gate_fail="zero_executed_mutants"
    elif [[ "${g_valid}" -le 0 ]]; then
        gate_fail="zero_valid_mutants(all compile_err/timeout)"
    elif [[ "${g_killed}" -lt "${GATE_MIN_KILLED}" ]]; then
        gate_fail="killed=${g_killed}<min_killed=${GATE_MIN_KILLED}"
    elif [[ "${g_survived}" -gt "${GATE_MAX_SURVIVED}" ]]; then
        gate_fail="survived=${g_survived}>max_survived=${GATE_MAX_SURVIVED}"
    elif awk -v p="${g_kill_pct}" -v m="${GATE_MIN_KILL_PCT}" 'BEGIN { exit !(p + 0 < m + 0) }'; then
        gate_fail="kill_rate=${g_kill_pct}%<min=${GATE_MIN_KILL_PCT}%"
    fi
    if [[ -n "${gate_fail}" ]]; then
        echo "[FAIL] mutation gate: ${gate_fail} (discovered=${discovered} selected=${executed} killed=${g_killed} survived=${g_survived} compile_err=${g_compile_err} timeout=${g_timeout} kill_rate=${g_kill_pct}% attempted=${g_total} replaced=${replaced})" >&2
        return 1
    fi
    echo "[PASS] mutation gate: discovered=${discovered} selected=${executed} killed=${g_killed} survived=${g_survived} compile_err=${g_compile_err} timeout=${g_timeout} kill_rate=${g_kill_pct}% attempted=${g_total} replaced=${replaced}"
    return 0
}

print_scorecard() {
    local report_file="$1"
    local discovered="$2"
    local executed="$3"
    local replaced="${4:-0}"

    local stats_json
    stats_json="$(jq -sc '
        def pct(a; b): if b == 0 then 0 else ((a * 10000 / b) | round / 100) end;
        . as $rows |
        ($rows | map(select(.status == "KILLED")) | length) as $killed |
        ($rows | map(select(.status == "SURVIVED")) | length) as $survived |
        ($rows | map(select(.status == "COMPILE_ERR")) | length) as $compile_err |
        ($rows | map(select(.status == "TIMEOUT")) | length) as $timeout |
        ($killed + $survived + $timeout) as $valid |
        {
            total: ($rows | length),
            killed: $killed,
            survived: $survived,
            compile_err: $compile_err,
            timeout: $timeout,
            valid: $valid,
            kill_rate_pct: pct($killed; $valid),
            top_survived: ($rows | map(select(.status == "SURVIVED")) | .[0:10])
        }
    ' "${report_file}")"

    local total killed survived compile_err timeout valid kill_rate_pct
    IFS=$'\t' read -r total killed survived compile_err timeout valid kill_rate_pct <<< "$(
        jq -r '[.total, .killed, .survived, .compile_err, .timeout, .valid, .kill_rate_pct] | @tsv' <<< "${stats_json}"
    )"

    printf '\n=== MUTATION CAMPAIGN SCORECARD ===\n'
    printf 'discovered:    %s\n' "${discovered}"
    printf 'total:         %s (executed: %s)\n' "${total}" "${executed}"
    printf 'attempted:     %s (replaced: %s)\n' "${total}" "${replaced}"
    printf 'killed:        %s\n' "${killed}"
    printf 'survived:      %s\n' "${survived}"
    printf 'compile_err:   %s\n' "${compile_err}"
    printf 'timeout:       %s\n' "${timeout}"
    printf 'kill_rate_pct: %s%% (denominator: %s non-compile-err mutants)\n' "${kill_rate_pct}" "${valid}"
    printf 'report:        %s\n' "${report_file}"

    if [[ "${survived}" -gt 0 ]]; then
        printf '\nTop survived sites (equiv triage notes are diagnostic only; gate stays fail-closed):\n'
        local sf sl sk sb sa ss note
        while IFS=$'\t' read -r sf sl sk sb sa ss; do
            note="$(equiv_triage_note "${sk}")"
            printf '  - %s:%s [%s] %s -> %s (suite: %s | triage: %s)\n' "${sf}" "${sl}" "${sk}" "${sb}" "${sa}" "${ss}" "${note}"
        done < <(jq -r '.top_survived[] | [.file, (.line | tostring), .kind, .before, .after, .suite] | @tsv' <<< "${stats_json}")
    fi
    printf '===================================\n'
}

aggregate_results() {
    local results_dir="$1"
    local out_tmp="$2"
    local -a _res_files=()
    shopt -s nullglob
    _res_files=("${results_dir}/"*.jsonl)
    shopt -u nullglob
    if [[ "${#_res_files[@]}" -eq 0 ]]; then
        return 1
    fi
    cat "${_res_files[@]}" > "${out_tmp}"
    jq -scr '[length, (map(select(.status == "KILLED" or .status == "SURVIVED" or .status == "TIMEOUT")) | length), (map(select(.status == "COMPILE_ERR")) | length)] | @tsv' "${out_tmp}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    selftest_dir="$(dirname "${SCRIPT_PATH}")/lib/mutation"
    selftest_path="${selftest_dir}/mutation_campaign_selftest.sh"
    if [[ -L "${selftest_dir}" || -L "${selftest_path}" ]]; then
        echo "FAIL [mutation_campaign] symlink not allowed: ${selftest_path}" >&2
        exit 1
    fi
    if [[ ! -f "${selftest_path}" || ! -r "${selftest_path}" ]]; then
        echo "FAIL [mutation_campaign] missing or unreadable self-test helper: ${selftest_path}" >&2
        exit 1
    fi
    MC_SELF_BIN="${SCRIPT_PATH}"
    # shellcheck source=lib/mutation/mutation_campaign_selftest.sh
    source "${selftest_path}"
    run_self_test
    exit 0
fi

# Build isolated snapshot of repository src/ and symlink read-only artifacts.
cp -a "${REPO_ROOT}/src" "${SNAP_ROOT}/repo/src"
if [[ -f "${REPO_ROOT}/v.mod" ]]; then
    cp -a "${REPO_ROOT}/v.mod" "${SNAP_ROOT}/repo/v.mod"
fi
for ro_item in build bin kernels scripts third_party tools web; do
    if [[ -e "${REPO_ROOT}/${ro_item}" ]]; then
        ln -sfn "${REPO_ROOT}/${ro_item}" "${SNAP_ROOT}/repo/${ro_item}"
    fi
done

# Collect non-test source files and map each directory to its non-GPU *_test.v files.
SRC_FILES=()
declare -A DIR_SUITE_ARGS
declare -A DIR_SUITE_LABEL

FILE_TARGETS=()
if [[ "${#FILE_ARGS[@]}" -gt 0 ]]; then
    for rawfile in "${FILE_ARGS[@]}"; do
        rel="${rawfile#./}"
        rel="${rel#/}"
        [[ -f "${SNAP_ROOT}/repo/${rel}" ]] || { echo "FATAL: --file target not found: ${rel}" >&2; exit 2; }
        case "${rel}" in
            *.v) [[ "${rel}" != *_test.v && "${rel}" != *_gpu_test.v && "${rel}" != *_gpu_integration_test.v ]] || { echo "FATAL: --file must target a non-test .v source: ${rel}" >&2; exit 2; } ;;
            *) echo "FATAL: --file must target a .v source: ${rel}" >&2; exit 2 ;;
        esac
        FILE_TARGETS+=("${rel}")
    done
    TARGET_DIRS=()
    declare -A seen_fdir=()
    for rel in "${FILE_TARGETS[@]}"; do
        fdir="$(dirname "${rel}")"
        [[ -n "${seen_fdir[${fdir}]:-}" ]] || { seen_fdir["${fdir}"]=1; TARGET_DIRS+=("${fdir}"); }
    done
fi

for dir in "${TARGET_DIRS[@]}"; do
    if [[ ! -d "${SNAP_ROOT}/repo/${dir}" ]]; then
        echo "WARN: skipping missing directory: ${dir}" >&2
        continue
    fi
    mapfile -t dir_tests < <(
        cd "${SNAP_ROOT}/repo"
        find "${dir}" -maxdepth 1 -type f -name '*_test.v' \
            ! -name '*_gpu_test.v' \
            ! -name '*_gpu_integration_test.v' | LC_ALL=C sort
    )
    if [[ "${#dir_tests[@]}" -eq 0 ]]; then
        echo "WARN: skipping directory with no non-GPU *_test.v files: ${dir}" >&2
        continue
    fi
    DIR_SUITE_ARGS["${dir}"]="${dir_tests[*]}"
    DIR_SUITE_LABEL["${dir}"]="${dir} (${#dir_tests[@]} tests)"

    if [[ "${#FILE_TARGETS[@]}" -gt 0 ]]; then
        continue
    fi
    mapfile -t dir_srcs < <(
        cd "${SNAP_ROOT}/repo"
        find "${dir}" -maxdepth 1 -type f -name '*.v' \
            ! -name '*_test.v' \
            ! -name 'admin_assets.v' | LC_ALL=C sort
    )
    for sf in "${dir_srcs[@]}"; do
        SRC_FILES+=("${sf}")
    done
done

if [[ "${#FILE_TARGETS[@]}" -gt 0 ]]; then
    SRC_FILES=("${FILE_TARGETS[@]}")
fi

if [[ "${#SRC_FILES[@]}" -eq 0 ]]; then
    echo "FATAL: no non-test .v source files found in target directories" >&2
    exit 1
fi

DISC_TSV="${SNAP_ROOT}/discovered.tsv"
discover_mutants "${SNAP_ROOT}/repo" "${SRC_FILES[@]}" > "${DISC_TSV}"
if [[ "${PREFER_DIFF}" -eq 1 ]]; then
    prefer_diff_mutants "${REPO_ROOT}" "${DISC_TSV}" "${SNAP_ROOT}/discovered_diff.tsv"
    mv -f "${SNAP_ROOT}/discovered_diff.tsv" "${DISC_TSV}"
fi
if [[ -n "${COVERAGE_FILE}" ]]; then
    COV_TSV="${SNAP_ROOT}/discovered_cov.tsv"
    filter_mutants_by_coverage "${COVERAGE_FILE}" "${REPO_ROOT}" "${DISC_TSV}" "${COV_TSV}"
    mv -f "${COV_TSV}" "${DISC_TSV}"
fi
DISC_COUNT="$(wc -l < "${DISC_TSV}" | tr -d ' ')"
if [[ "${DISC_COUNT}" -eq 0 ]]; then
    echo "FATAL: zero mutation sites discovered" >&2
    exit 1
fi

SEL_RAW="${SNAP_ROOT}/selected_raw.tsv"
POOL_TSV="${SNAP_ROOT}/pool.tsv"
SEL_TSV="${SNAP_ROOT}/selected.tsv"
REPL_BATCH="${SNAP_ROOT}/repl_batch.tsv"
BASE_SEEN="${SNAP_ROOT}/baseline_seen.txt"
select_mutants "${DISC_TSV}" "${SEL_RAW}" "${SEED}" 0

MAX_POOL_ROWS=0
if [[ "${MAX_MUTANTS}" -gt 0 ]]; then
    MAX_POOL_ROWS=$(( MAX_MUTANTS * 2 ))
fi

POOL_COUNT=0
: > "${POOL_TSV}"
while IFS=$'\t' read -r mid rel_file line_num kind before_tok after_tok; do
    fdir="$(dirname "${rel_file}")"
    all_dir_tests="${DIR_SUITE_ARGS[${fdir}]:-}"
    [[ -n "${all_dir_tests}" ]] || continue
    suite_line="$(resolve_test_suite "${fdir}" "${rel_file}" "${all_dir_tests}" "${MAX_FALLBACK_TESTS}" "${SNAP_ROOT}/repo")"
    IFS=$'\t' read -r slabel sargs <<< "${suite_line}"
    [[ -n "${sargs}" ]] || continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${mid}" "${rel_file}" "${line_num}" "${kind}" "${before_tok}" "${after_tok}" "${slabel}" "${sargs}" \
        >> "${POOL_TSV}"
    POOL_COUNT=$(( POOL_COUNT + 1 ))
    if [[ "${MAX_POOL_ROWS}" -gt 0 && "${POOL_COUNT}" -ge "${MAX_POOL_ROWS}" ]]; then
        break
    fi
done < "${SEL_RAW}"

if [[ "${POOL_COUNT}" -eq 0 ]]; then
    echo "FATAL: zero mutants selected (operators=${OP_MODE} coverage=${COVERAGE_FILE:-none})" >&2
    exit 1
fi

TARGET_VALID="${POOL_COUNT}"
ATTEMPT_CAP="${POOL_COUNT}"
if [[ "${MAX_MUTANTS}" -gt 0 ]]; then
    if [[ "${MAX_MUTANTS}" -lt "${TARGET_VALID}" ]]; then
        TARGET_VALID="${MAX_MUTANTS}"
    fi
    ATTEMPT_CAP=$(( MAX_MUTANTS * 2 ))
    if [[ "${POOL_COUNT}" -lt "${ATTEMPT_CAP}" ]]; then
        ATTEMPT_CAP="${POOL_COUNT}"
    fi
fi
INIT_COUNT="${TARGET_VALID}"

sed -n "1,${INIT_COUNT}p" "${POOL_TSV}" > "${SEL_TSV}"
printf 'mutation_campaign: discovered=%s selected=%s pool=%s cap=%s jobs=%s seed=%s timeout=%ss operators=%s impact_rank=%s\n' \
    "${DISC_COUNT}" "${INIT_COUNT}" "${POOL_COUNT}" "${ATTEMPT_CAP}" "${JOBS}" "${SEED}" "${TIMEOUT_SEC}" "${OP_MODE}" "${IMPACT_RANK}"

: > "${BASE_SEEN}"
if ! run_baseline_suites "${SNAP_ROOT}" "${SEL_TSV}" "${V_BIN}" "${TIMEOUT_SEC}" "${BASE_SEEN}"; then
    exit 1
fi
printf 'mutation_campaign: baseline PASS\n'

{
    printf 'V_BIN=%q\n' "${V_BIN}"
    printf 'TIMEOUT_SEC=%q\n' "${TIMEOUT_SEC}"
} > "${SNAP_ROOT}/config.env"

cut -f1 "${SEL_TSV}" | xargs -r -P "${JOBS}" -n 1 \
    bash "${SCRIPT_PATH}" --_run-one "${SNAP_ROOT}"

mkdir -p "$(dirname "${OUT_FILE}")"
OUT_TMP="${OUT_FILE}.tmp.$$"
if ! agg_stats="$(aggregate_results "${SNAP_ROOT}/results" "${OUT_TMP}")"; then
    echo "FAIL [mutation_campaign] zero mutant result files produced (discovered=${DISC_COUNT} selected=${INIT_COUNT} timeout=${TIMEOUT_SEC}s)" >&2
    exit 1
fi
IFS=$'\t' read -r AGG_TOTAL VALID_COUNT COMPILE_ERR_COUNT <<< "${agg_stats}"

ATTEMPTED="${INIT_COUNT}"
REPLACED=0
NEXT_IDX=$(( INIT_COUNT + 1 ))
REPL_WAVE=0
while (( VALID_COUNT < TARGET_VALID && NEXT_IDX <= POOL_COUNT && ATTEMPTED < ATTEMPT_CAP )); do
    NEED=$(( TARGET_VALID - VALID_COUNT ))
    REM_CAP=$(( ATTEMPT_CAP - ATTEMPTED ))
    REM_POOL=$(( POOL_COUNT - NEXT_IDX + 1 ))
    DRAW="${NEED}"
    if [[ "${REM_CAP}" -lt "${DRAW}" ]]; then
        DRAW="${REM_CAP}"
    fi
    if [[ "${REM_POOL}" -lt "${DRAW}" ]]; then
        DRAW="${REM_POOL}"
    fi
    END_IDX=$(( NEXT_IDX + DRAW - 1 ))
    sed -n "${NEXT_IDX},${END_IDX}p" "${POOL_TSV}" > "${REPL_BATCH}"
    if ! run_baseline_suites "${SNAP_ROOT}" "${REPL_BATCH}" "${V_BIN}" "${TIMEOUT_SEC}" "${BASE_SEEN}"; then
        exit 1
    fi
    cat "${REPL_BATCH}" >> "${SEL_TSV}"
    REPL_WAVE=$(( REPL_WAVE + 1 ))
    printf 'mutation_campaign: replacement wave=%s draw=%s (valid=%s/%s attempted=%s/%s compile_err=%s)\n' \
        "${REPL_WAVE}" "${DRAW}" "${VALID_COUNT}" "${TARGET_VALID}" "${ATTEMPTED}" "${ATTEMPT_CAP}" "${COMPILE_ERR_COUNT}"
    cut -f1 "${REPL_BATCH}" | xargs -r -P "${JOBS}" -n 1 \
        bash "${SCRIPT_PATH}" --_run-one "${SNAP_ROOT}"
    NEXT_IDX=$(( END_IDX + 1 ))
    ATTEMPTED=$(( ATTEMPTED + DRAW ))
    REPLACED=$(( REPLACED + DRAW ))
    if ! agg_stats="$(aggregate_results "${SNAP_ROOT}/results" "${OUT_TMP}")"; then
        echo "FAIL [mutation_campaign] zero mutant result files produced (discovered=${DISC_COUNT} attempted=${ATTEMPTED} timeout=${TIMEOUT_SEC}s)" >&2
        exit 1
    fi
    IFS=$'\t' read -r AGG_TOTAL VALID_COUNT COMPILE_ERR_COUNT <<< "${agg_stats}"
done

if [[ "${AGG_TOTAL}" -ne "${ATTEMPTED}" ]]; then
    echo "FAIL [mutation_campaign] missing mutant result rows (produced=${AGG_TOTAL} attempted=${ATTEMPTED})" >&2
    rm -f "${OUT_TMP}"
    exit 1
fi
mv -f "${OUT_TMP}" "${OUT_FILE}"

print_scorecard "${OUT_FILE}" "${DISC_COUNT}" "${AGG_TOTAL}" "${REPLACED}"

if [[ "${GATE_MODE}" -eq 1 ]]; then
    if ! apply_mutation_gate "${OUT_FILE}" "${DISC_COUNT}" "${AGG_TOTAL}" "${REPLACED}"; then
        exit 1
    fi
fi
