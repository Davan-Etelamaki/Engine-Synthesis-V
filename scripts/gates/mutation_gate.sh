#!/usr/bin/env bash
# mutation_gate.sh — Bounded multi-target mutation gate wired into compliance/fast_verify.
# Derives touched, host-testable production V modules from the worktree (git diff/
# untracked with fail-closed git rc handling), selects representative targets across
# changed subsystems under a bounded mutant budget, and runs mutation_campaign.sh on
# each. Fails closed on git query errors, insufficient coverage (zero testable touched
# modules or zero executed mutants), any survivor, timeout, or compile/run failure.
# Pure bash + POSIX tools; supports --repo and --self-test (positive + sabotage).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/cpu_budget.sh" ]]; then
    # shellcheck source=../lib/cpu_budget.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/cpu_budget.sh"
fi
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]]; then
    # shellcheck source=../lib/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh"
fi
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
MAX_MUTANTS=12
MAX_TARGETS=8
MAX_PARALLEL_TARGETS="${ESV_MAX_TOTAL_JOBS:-4}"
if [[ ! "${MAX_PARALLEL_TARGETS}" =~ ^[0-9]+$ || "${MAX_PARALLEL_TARGETS}" -lt 1 ]]; then MAX_PARALLEL_TARGETS=2; fi
if (( MAX_PARALLEL_TARGETS > 4 )); then MAX_PARALLEL_TARGETS=4; fi
AFFECTED_TESTS_MODE=0
PER_MUTANT_TIMEOUT=8
GATE_TIMEOUT_SEC=25
SEED=42
TMP_DIRS=()
TMP_FILES=()
WORKER_PIDS=()

kill_worker_tree() {
    local pid="$1"
    [[ -n "${pid}" && "${pid}" =~ ^[0-9]+$ ]] || return 0
    local my_pgid="" target_pgid="" children="" child=""
    set +e
    my_pgid="$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')"
    target_pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"
    children="$(pgrep -P "${pid}" 2>/dev/null)"
    set -e
    for child in ${children}; do
        kill_worker_tree "${child}"
    done
    set +e
    pkill -TERM -P "${pid}" 2>/dev/null || true
    if [[ -n "${target_pgid}" && "${target_pgid}" =~ ^[0-9]+$ && "${target_pgid}" != "${my_pgid}" ]]; then
        kill -TERM -- -"${target_pgid}" 2>/dev/null || true
    fi
    kill -TERM "${pid}" 2>/dev/null || true
    pkill -KILL -P "${pid}" 2>/dev/null || true
    if [[ -n "${target_pgid}" && "${target_pgid}" =~ ^[0-9]+$ && "${target_pgid}" != "${my_pgid}" ]]; then
        kill -KILL -- -"${target_pgid}" 2>/dev/null || true
    fi
    kill -KILL "${pid}" 2>/dev/null || true
    set -e
    return 0
}

cleanup() {
    local d f p
    if [[ "${#WORKER_PIDS[@]}" -gt 0 ]]; then
        for p in "${WORKER_PIDS[@]}"; do
            kill_worker_tree "${p}"
        done
        WORKER_PIDS=()
    fi
    if [[ "${#TMP_DIRS[@]}" -gt 0 ]]; then
        for d in "${TMP_DIRS[@]}"; do
            if [[ -n "${d}" && -d "${d}" ]]; then rm -rf "${d}"; fi
        done
    fi
    if [[ "${#TMP_FILES[@]}" -gt 0 ]]; then
        for f in "${TMP_FILES[@]}"; do
            if [[ -n "${f}" && -f "${f}" ]]; then rm -f "${f}"; fi
        done
    fi
    return 0
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ -n "${2:-}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --max-mutants)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --max-mutants requires a positive integer" >&2; exit 2; }
            MAX_MUTANTS="$2"
            shift 2
            ;;
        --max-targets)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --max-targets requires a positive integer" >&2; exit 2; }
            MAX_TARGETS="$2"
            shift 2
            ;;
        --timeout)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --timeout requires a positive integer (1..30 seconds)" >&2; exit 2; }
            if (( 10#$2 > 30 )); then
                echo "FATAL: --timeout ${2} exceeds hard 30s ceiling" >&2
                exit 2
            fi
            PER_MUTANT_TIMEOUT="$2"
            shift 2
            ;;
        --gate-timeout)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --gate-timeout requires a positive integer (1..30 seconds)" >&2; exit 2; }
            if (( 10#$2 > 30 )); then
                echo "FATAL: --gate-timeout ${2} exceeds hard 30s ceiling" >&2
                exit 2
            fi
            GATE_TIMEOUT_SEC="$2"
            shift 2
            ;;
        --seed)
            [[ -n "${2:-}" ]] || { echo "FATAL: --seed requires a value" >&2; exit 2; }
            SEED="$2"
            shift 2
            ;;
        --affected-tests)
            AFFECTED_TESTS_MODE=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            echo "Usage: mutation_gate.sh [--repo PATH] [--max-mutants N] [--max-targets N] [--timeout SEC] [--gate-timeout SEC] [--seed S] [--self-test]"
            exit 0
            ;;
        *)
            echo "FATAL: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Run one git query. Accepts rc=0 (clean query) and rc=1 (differences found);
# fails closed on rc>=2 with captured stderr.
git_query() {
    local root="$1" out_file="$2" err_file="$3"
    shift 3
    local rc=0
    git -C "${root}" "$@" > "${out_file}" 2> "${err_file}" || rc=$?
    case "${rc}" in
        0|1) return 0 ;;
        *)
            echo "FATAL: git query failed (rc=${rc}) in ${root}: git $*" >&2
            [[ -s "${err_file}" ]] && cat "${err_file}" >&2
            return 2
            ;;
    esac
}

is_prod_module_path() {
    local path="$1"
    [[ "${path}" == src/*.v ]] || return 1
    case "$(basename "${path}")" in
        *_test.v|*_gpu_test.v|*_gpu_integration_test.v|admin_assets.v) return 1 ;;
    esac
    return 0
}

# Root-level src/*.v files belong to module main, whose test compilation pulls
# the entire server/model/KV graph from a cold V3CACHE. They are valid targets
# but high compile cost, so selection prefers package-local low-cost targets and
# only falls back to these when the target budget cannot be filled otherwise.
is_high_compile_cost_target() {
    local path="$1"
    local rel="${path#src/}"
    case "${rel}" in
        */*) return 1 ;;
    esac
    return 0
}

# Host-testable: exact/prefix non-GPU test exists, OR the package has any
# non-GPU *_test.v suite (regardless of whether a *_gpu_test.v also exists).
module_has_host_tests() {
    local root="$1" path="$2"
    local dir base f
    dir="$(dirname "${path}")"
    base="$(basename "${path}" .v)"
    for f in "${root}/${dir}/${base}_test.v" "${root}/${dir}/${base}_"*_test.v; do
        [[ -f "${f}" ]] || continue
        case "$(basename "${f}")" in
            *_gpu_test.v|*_gpu_integration_test.v) ;;
            *) return 0 ;;
        esac
    done
    [[ -d "${root}/${dir}" ]] || return 1
    if find "${root}/${dir}" -maxdepth 1 -type f -name '*_test.v' \
        ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v' | grep -q .; then
        return 0
    fi
    return 1
}

module_has_direct_host_test() {
    local root="$1" path="$2"
    local dir="${path%/*}"
    local base="${path##*/}"
    base="${base%.v}"
    local f bn
    for f in "${root}/${dir}/${base}_test.v" "${root}/${dir}/${base}_"*_test.v; do
        [[ -f "${f}" ]] || continue
        bn="${f##*/}"
        case "${bn}" in
            *_gpu_test.v|*_gpu_integration_test.v) ;;
            *) return 0 ;;
        esac
    done
    return 1
}

collect_touched_modules() {
    local root="$1"
    local work_ok="${root}/.mutation_gate_git_tmp"
    local out_file err_file
    out_file="$(mktemp "${TMPDIR:-/tmp}/es_mut_gate_out.XXXXXX")"
    err_file="$(mktemp "${TMPDIR:-/tmp}/es_mut_gate_err.XXXXXX")"
    TMP_FILES+=("${out_file}" "${err_file}")

    if ! git_query "${root}" "${out_file}" "${err_file}" rev-parse --is-inside-work-tree; then
        return 2
    fi
    if [[ "$(tr -d ' \r\n' < "${out_file}")" != "true" ]]; then
        echo "FATAL: ${root} is not a git worktree; cannot derive touched modules fail-closed" >&2
        return 2
    fi

    local query
    local -a queries=(
        "diff --name-only -- src"
        "diff --cached --name-only -- src"
        "ls-files --others --exclude-standard -- src"
    )
    local -A seen=()
    local -a touched=()
    for query in "${queries[@]}"; do
        # shellcheck disable=SC2086
        if ! git_query "${root}" "${out_file}" "${err_file}" ${query}; then
            return 2
        fi
        local line path
        while IFS= read -r line; do
            [[ -n "${line}" ]] || continue
            path="${line}"
            is_prod_module_path "${path}" || continue
            [[ -f "${root}/${path}" ]] || continue
            if [[ -z "${seen[${path}]:-}" ]]; then
                seen["${path}"]=1
                touched+=("${path}")
            fi
        done < "${out_file}"
    done
    if [[ "${#touched[@]}" -gt 0 ]]; then
        printf '%s\n' "${touched[@]}" | sort -u
    fi
    return 0
}

# Prints selected target module paths (one per line), bounded by MAX_TARGETS and
# MAX_MUTANTS, spanning as many changed subsystems as the budget allows.
choose_targets() {
    local root="$1"
    local touched_file
    touched_file="$(mktemp "${TMPDIR:-/tmp}/es_mut_gate_touched.XXXXXX")"
    TMP_FILES+=("${touched_file}")
    if ! collect_touched_modules "${root}" > "${touched_file}"; then
        return 2
    fi
    local -a candidates=()
    local p
    if [[ -s "${touched_file}" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            if module_has_host_tests "${root}" "${p}"; then
                candidates+=("${p}")
            else
                echo "WARN [mutation_gate] touched module has no host-testable suite (skipping as mutation target): ${p}" >&2
            fi
        done < "${touched_file}"
        if [[ "${#candidates[@]}" -eq 0 ]]; then
            local touched_count=0
            touched_count="$(wc -l < "${touched_file}" | tr -d ' ')"
            echo "FAIL [mutation_gate] insufficient coverage: ${touched_count} touched module(s) but zero host-testable production targets" >&2
            return 2
        fi
    else
        # Clean worktree: still run a deterministic representative sample of the
        # project's host-testable modules so the gate is never vacuously green.
        local -A host_test_dirs=()
        local _tf _td _bn
        while IFS= read -r _tf; do
            [[ -n "${_tf}" ]] || continue
            _td="${_tf%/*}"
            host_test_dirs["${_td}"]=1
        done < <(cd "${root}" && find src -type f -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v')
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            _bn="${p##*/}"
            case "${_bn}" in
                *_test.v|*_gpu_test.v|*_gpu_integration_test.v|admin_assets.v) continue ;;
            esac
            _td="${p%/*}"
            if [[ -n "${host_test_dirs[${_td}]+x}" ]]; then
                candidates+=("${p}")
            fi
        done < <(cd "${root}" && find src -type f -name '*.v' ! -name '*_test.v' | sort)
        if [[ "${#candidates[@]}" -eq 0 ]]; then
            echo "FAIL [mutation_gate] insufficient coverage: zero host-testable production modules found" >&2
            return 2
        fi
    fi

    local -A sub_primary=() sub_fallback=() sub_expensive=()
    local -a subs=()
    local sub
    for p in "${candidates[@]}"; do
        sub="${p%/*}"
        if [[ -z "${sub_primary[${sub}]+x}" && -z "${sub_fallback[${sub}]+x}" && -z "${sub_expensive[${sub}]+x}" ]]; then
            subs+=("${sub}")
        fi
        if is_high_compile_cost_target "${p}"; then
            echo "WARN [mutation_gate] deprioritized high-compile-cost module (module main pulls full server/model graph; selected only after lower-cost targets): ${p}" >&2
            sub_expensive["${sub}"]="${sub_expensive[${sub}]:-}${sub_expensive[${sub}]:+$'\n'}${p}"
        elif module_has_direct_host_test "${root}" "${p}"; then
            sub_primary["${sub}"]="${sub_primary[${sub}]:-}${sub_primary[${sub}]:+$'\n'}${p}"
        else
            sub_fallback["${sub}"]="${sub_fallback[${sub}]:-}${sub_fallback[${sub}]:+$'\n'}${p}"
        fi
    done
    mapfile -t subs < <(printf '%s\n' "${subs[@]}" | sort -u)

    local limit="${MAX_TARGETS}"
    if [[ "${limit}" -gt "${MAX_MUTANTS}" ]]; then limit="${MAX_MUTANTS}"; fi
    local -a targets=()
    local pass
    for pass in primary fallback expensive; do
        for sub in "${subs[@]}"; do
            [[ "${#targets[@]}" -lt "${limit}" ]] || break 2
            local list_var=""
            if [[ "${pass}" == "primary" ]]; then
                list_var="${sub_primary[${sub}]:-}"
            elif [[ "${pass}" == "fallback" ]]; then
                list_var="${sub_fallback[${sub}]:-}"
            else
                list_var="${sub_expensive[${sub}]:-}"
            fi
            [[ -n "${list_var}" ]] || continue
            local first
            first="$(printf '%s\n' "${list_var}" | head -n 1)"
            [[ -n "${first}" ]] || continue
            targets+=("${first}")
            # Remove the selected module from its subsystem list for the next pass.
            local rest
            rest="$(printf '%s\n' "${list_var}" | tail -n +2)"
            if [[ "${pass}" == "primary" ]]; then
                sub_primary["${sub}"]="${rest}"
            elif [[ "${pass}" == "fallback" ]]; then
                sub_fallback["${sub}"]="${rest}"
            else
                sub_expensive["${sub}"]="${rest}"
            fi
        done
    done
    if [[ "${#targets[@]}" -eq 0 ]]; then
        echo "FAIL [mutation_gate] insufficient coverage: zero representative targets selected" >&2
        return 2
    fi
    printf '%s\n' "${targets[@]}"
    return 0
}

run_gate_for_repo() {
    local root="$1"
    local campaign="${root}/scripts/mutation_campaign.sh"
    [[ -f "${campaign}" ]] || { echo "FAIL [mutation_gate] missing ${campaign}" >&2; return 1; }
    command -v jq >/dev/null 2>&1 || { echo "FAIL [mutation_gate] missing jq" >&2; return 1; }
    command -v timeout >/dev/null 2>&1 || { echo "FAIL [mutation_gate] missing timeout" >&2; return 1; }
    local v_bin=""
    v_bin="$(command -v v 2>/dev/null || echo "${HOME}/.local/bin/v")"
    [[ -x "${v_bin}" ]] || { echo "FAIL [mutation_gate] V compiler not found" >&2; return 1; }

    local mut_top_hash="" mut_top_out=""
    local mut_script_hash=""
    if [[ "${SELF_TEST}" -eq 0 && -f "${root}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        mut_script_hash="$(gate_cache_hash_files "${root}" "scripts/gates/mutation_gate.sh" "scripts/mutation_campaign.sh" "scripts/lib/gate_cache.sh")" || mut_script_hash=""
        if [[ -n "${mut_script_hash}" ]]; then
            local _mg_status="" _mg_head="" _mg_meta="" _mg_git_rc=0
            _mg_status="$(git -C "${root}" status --porcelain -- src kernels 2>/dev/null)" || _mg_git_rc=$?
            if [[ "${_mg_git_rc}" -ne 0 ]]; then
                echo "FAIL [mutation_gate] git status failed (rc=${_mg_git_rc}) in ${root}" >&2
                return "${_mg_git_rc}"
            fi
            if [[ -z "${_mg_status}" ]]; then
                _mg_git_rc=0
                _mg_head="$(git -C "${root}" rev-parse HEAD 2>/dev/null)" || _mg_git_rc=$?
                if [[ "${_mg_git_rc}" -ne 0 ]]; then
                    echo "FAIL [mutation_gate] git rev-parse HEAD failed (rc=${_mg_git_rc}) in ${root}" >&2
                    return "${_mg_git_rc}"
                fi
            fi
            _mg_meta="$(printf 'mg_top_v1|s=%s|mm=%s|mt=%s|to=%s|gt=%s|seed=%s|aff=%s|head=%s|st=%s\n' \
                "${mut_script_hash}" "${MAX_MUTANTS}" "${MAX_TARGETS}" "${PER_MUTANT_TIMEOUT}" \
                "${GATE_TIMEOUT_SEC}" "${SEED}" "${AFFECTED_TESTS_MODE}" "${_mg_head}" "${_mg_status}" | sha256sum | awk '{print $1}')"
            mut_top_hash="$(
                (
                    cd "${root}"
                    [[ -d src ]] && find src -type f -name '*.v' -print0
                    [[ -d kernels/cpu ]] && find kernels/cpu -maxdepth 1 -type f \( -name '*.c' -o -name '*.h' \) -print0
                    [[ -d kernels/include ]] && find kernels/include -type f -name '*.h' -print0
                ) | gate_cache_hash_nul_stdin "${root}" "mut_top:${_mg_meta}"
            )" || mut_top_hash=""
            if [[ -n "${mut_top_hash}" ]] && gate_cache_try_hit "${root}" "mutation_gate_top" "${mut_top_hash}"; then
                return 0
            fi
        fi
    fi

    local targets_file
    targets_file="$(mktemp "${TMPDIR:-/tmp}/es_mut_gate_targets.XXXXXX")"
    TMP_FILES+=("${targets_file}")
    local choose_rc=0
    set +e
    choose_targets "${root}" > "${targets_file}"
    choose_rc=$?
    set -e
    if [[ "${choose_rc}" -ne 0 ]]; then
        return 1
    fi
    local -a targets=()
    local t
    while IFS= read -r t; do
        [[ -n "${t}" ]] && targets+=("${t}")
    done < "${targets_file}"
    if [[ "${#targets[@]}" -eq 0 ]]; then
        echo "FAIL [mutation_gate] insufficient coverage: zero targets selected" >&2
        return 1
    fi

    local tmp_dir
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/es_mutation_gate.XXXXXX")"
    TMP_DIRS+=("${tmp_dir}")
    local all_report="${tmp_dir}/report.jsonl"
    : > "${all_report}"

    local ntargets="${#targets[@]}"
    local base=$((MAX_MUTANTS / ntargets))
    local rem=$((MAX_MUTANTS % ntargets))
    local failures=0 total=0 killed=0 survived=0 compile_err=0 timeouts=0
    local gate_start="${SECONDS}"

    # Bound concurrency via esv_max_cpu_jobs() so target_parallel * campaign_jobs_cap <= max_jobs.
    local max_jobs=2
    if declare -F esv_max_cpu_jobs >/dev/null 2>&1; then
        max_jobs="$(esv_max_cpu_jobs)"
    else
        max_jobs="${ESV_MAX_TOTAL_JOBS:-2}"
        if [[ ! "${max_jobs}" =~ ^[0-9]+$ || "${max_jobs}" -lt 1 ]]; then max_jobs=2; fi
    fi
    local target_parallel="${ntargets}"
    if [[ "${target_parallel}" -gt "${max_jobs}" ]]; then target_parallel="${max_jobs}"; fi
    if [[ "${target_parallel}" -gt "${MAX_PARALLEL_TARGETS}" ]]; then target_parallel="${MAX_PARALLEL_TARGETS}"; fi
    if [[ "${target_parallel}" -lt 1 ]]; then target_parallel=1; fi
    local campaign_jobs_cap=$(( max_jobs / target_parallel ))
    if [[ "${campaign_jobs_cap}" -lt 1 ]]; then campaign_jobs_cap=1; fi
    if [[ "${campaign_jobs_cap}" -gt 8 ]]; then campaign_jobs_cap=8; fi

    local next_idx=0 active=0 idx t
    local -a target_hashes=()
    local -a target_slugs=()
    local -a target_cached=()

    for ((idx = 0; idx < ntargets; idx++)); do
        t="${targets[${idx}]}"
        local budget="${base}"
        if [[ "${idx}" -lt "${rem}" ]]; then budget=$((budget + 1)); fi
        if [[ "${budget}" -lt 1 ]]; then budget=1; fi
        local t_slug="${t//\//_}"
        target_slugs+=("${t_slug}")
        local t_hash=""
        local t_hit=0
        if [[ -n "${mut_script_hash}" ]]; then
            t_hash="$(
                gate_cache_emit_v_pkg_closure_nul "${root}" "${t}" \
                    | gate_cache_hash_nul_stdin "${root}" "mut:${mut_script_hash}:${t}:b=${budget}:to=${PER_MUTANT_TIMEOUT}:s=${SEED}"
            )" || t_hash=""
            if [[ -n "${t_hash}" ]] && gate_cache_try_copy "${root}" "mut_${t_slug}" "${t_hash}" "${tmp_dir}/report_${idx}.jsonl"; then
                printf '0\n' > "${tmp_dir}/rc_${idx}.txt"
                printf 'cache_hit %s\n' "${t_hash}" > "${tmp_dir}/campaign_${idx}.log"
                t_hit=1
            fi
        fi
        target_hashes+=("${t_hash}")
        target_cached+=("${t_hit}")
    done

    while [[ "${next_idx}" -lt "${ntargets}" || "${active}" -gt 0 ]]; do
        while [[ "${active}" -lt "${target_parallel}" && "${next_idx}" -lt "${ntargets}" ]]; do
            idx="${next_idx}"
            if [[ "${target_cached[${idx}]}" -eq 1 ]]; then
                next_idx=$((next_idx + 1))
                continue
            fi
            t="${targets[${idx}]}"
            local budget="${base}"
            if [[ "${idx}" -lt "${rem}" ]]; then budget=$((budget + 1)); fi
            if [[ "${budget}" -lt 1 ]]; then budget=1; fi
            local out_file="${tmp_dir}/report_${idx}.jsonl"
            local log_file="${tmp_dir}/campaign_${idx}.log"
            local rc_file="${tmp_dir}/rc_${idx}.txt"
            local remaining=$((GATE_TIMEOUT_SEC - (SECONDS - gate_start)))
            if [[ "${remaining}" -le 0 ]]; then
                echo "FAIL [mutation_gate] gate timeout ${GATE_TIMEOUT_SEC}s exhausted before target=${t}" >&2
                printf '124\n' > "${rc_file}"
                next_idx=$((next_idx + 1))
                continue
            fi
            local campaign_jobs="${budget}"
            if [[ "${campaign_jobs}" -gt "${campaign_jobs_cap}" ]]; then campaign_jobs="${campaign_jobs_cap}"; fi
            if [[ "${campaign_jobs}" -lt 1 ]]; then campaign_jobs=1; fi
            local -a aff_args=()
            if [[ "${AFFECTED_TESTS_MODE}" -eq 1 ]]; then
                aff_args+=(--affected-tests)
            fi
            (
                trap - EXIT ERR INT TERM
                local trc=0
                set +e
                timeout --foreground -k 5 "${remaining}" bash "${campaign}" \
                    --file "${t}" \
                    --max-mutants "${budget}" \
                    --timeout "${PER_MUTANT_TIMEOUT}" \
                    --jobs "${campaign_jobs}" \
                    --seed "${SEED}" \
                    "${aff_args[@]}" \
                    --gate --min-killed 1 --max-survived 0 --min-kill-pct 100 \
                    --out "${out_file}" > "${log_file}" 2>&1
                trc=$?
                set -e
                printf '%d\n' "${trc}" > "${rc_file}"
            ) &
            WORKER_PIDS+=("$!")
            next_idx=$((next_idx + 1))
            active=$((active + 1))
        done
        if [[ "${active}" -gt 0 ]]; then
            local wait_rc=0
            set +e
            wait -n
            wait_rc=$?
            set -e
            # Worker rc is recorded per target in rc_<idx>.txt; a non-zero wait
            # status means the worker shell itself died before writing its rc.
            if [[ "${wait_rc}" -ne 0 ]]; then
                echo "FAIL [mutation_gate] target campaign worker exited abnormally (rc=${wait_rc})" >&2
                failures=$((failures + 1))
            fi
            active=$((active - 1))
        fi
    done
    WORKER_PIDS=()

    for ((idx = 0; idx < ntargets; idx++)); do
        t="${targets[${idx}]}"
        local out_file="${tmp_dir}/report_${idx}.jsonl"
        local log_file="${tmp_dir}/campaign_${idx}.log"
        local rc_file="${tmp_dir}/rc_${idx}.txt"
        local rc=1
        if [[ -s "${rc_file}" ]]; then
            rc="$(<"${rc_file}")"
        else
            echo "FAIL [mutation_gate] target=${t} missing campaign rc (fail-closed)" >&2
            failures=$((failures + 1))
        fi
        if [[ "${rc}" -ne 0 ]]; then
            echo "FAIL [mutation_gate] target=${t} campaign rc=${rc}" >&2
            tail -n 25 "${log_file}" >&2
            failures=$((failures + 1))
        fi
        if [[ ! -s "${out_file}" ]]; then
            echo "FAIL [mutation_gate] target=${t} produced no report (fail-closed)" >&2
            tail -n 25 "${log_file}" >&2
            failures=$((failures + 1))
        else
            cat "${out_file}" >> "${all_report}"
            local pk ps
            pk="$(jq -s 'map(select(.status == "KILLED")) | length' "${out_file}")"
            ps="$(jq -s 'map(select(.status == "SURVIVED")) | length' "${out_file}")"
            if [[ "${pk}" -le 0 || "${ps}" -ne 0 ]]; then
                echo "FAIL [mutation_gate] target=${t} killed=${pk} survived=${ps}" >&2
                tail -n 25 "${log_file}" >&2
                failures=$((failures + 1))
            elif [[ "${rc}" -eq 0 && "${target_cached[${idx}]}" -eq 0 && -n "${target_hashes[${idx}]}" ]]; then
                local pt
                pt="$(jq -s 'map(select(.status == "TIMEOUT")) | length' "${out_file}")"
                if [[ "${pt}" -eq 0 ]]; then
                    gate_cache_store "${root}" "mut_${target_slugs[${idx}]}" "${target_hashes[${idx}]}" "${out_file}"
                fi
            fi
        fi
    done

    if [[ "${failures}" -ne 0 ]]; then
        return 1
    fi
    total="$(jq -s 'length' "${all_report}")"
    killed="$(jq -s 'map(select(.status == "KILLED")) | length' "${all_report}")"
    survived="$(jq -s 'map(select(.status == "SURVIVED")) | length' "${all_report}")"
    compile_err="$(jq -s 'map(select(.status == "COMPILE_ERR")) | length' "${all_report}")"
    timeouts="$(jq -s 'map(select(.status == "TIMEOUT")) | length' "${all_report}")"
    if [[ "${total}" -le 0 || "${killed}" -le 0 || "${survived}" -ne 0 || "${timeouts}" -ne 0 ]]; then
        echo "FAIL [mutation_gate] targets=${ntargets} total=${total} killed=${killed} survived=${survived} timeout=${timeouts}" >&2
        return 1
    fi
    local joined pass_line
    joined="$(IFS=,; echo "${targets[*]}")"
    pass_line="PASS [mutation_gate] targets=${ntargets} total=${total} killed=${killed} survived=${survived} compile_err=${compile_err} timeout=${timeouts} budget=${GATE_TIMEOUT_SEC}s target_list=${joined}"
    echo "${pass_line}"
    if [[ -n "${mut_top_hash}" ]]; then
        mut_top_out="${tmp_dir}/top_pass.out"
        printf '%s\n' "${pass_line}" > "${mut_top_out}"
        gate_cache_store "${root}" "mutation_gate_top" "${mut_top_hash}" "${mut_top_out}"
    fi
    return 0
}

make_fixture_repo() {
    local dir="$1" weak_sample="${2:-0}" with_decoys="${3:-1}"
    mkdir -p "${dir}/scripts/gates" "${dir}/src/mutgate" "${dir}/src/second"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/mutation_campaign.sh" "${dir}/scripts/mutation_campaign.sh"
    cp -f "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${dir}/scripts/gates/mutation_gate.sh"
    chmod +x "${dir}/scripts/mutation_campaign.sh" "${dir}/scripts/gates/mutation_gate.sh"
    cat > "${dir}/v.mod" <<'VMOD'
Module {
    name: 'mutgate'
    version: '0.1.0'
}
VMOD
    cat > "${dir}/src/mutgate/sample.v" <<'VSRC'
module mutgate

pub fn is_positive(x int) bool {
	if x > 0 {
		return true
	}
	return false
}
VSRC
    if [[ "${weak_sample}" -eq 1 ]]; then
        cat > "${dir}/src/mutgate/sample_test.v" <<'VTEST'
module mutgate

fn test_is_positive() {
	assert true
}
VTEST
    else
        cat > "${dir}/src/mutgate/sample_test.v" <<'VTEST'
module mutgate

fn test_is_positive() {
	assert is_positive(1)
	assert !is_positive(0)
	assert !is_positive(-1)
}
VTEST
    fi
    # Presence of a *_gpu_test.v must NOT cause the module/target to be dropped.
    cat > "${dir}/src/mutgate/sample_gpu_test.v" <<'VTEST'
module mutgate

fn test_sample_gpu_placeholder() {
	assert true
}
VTEST
    cat > "${dir}/src/second/second.v" <<'VSRC'
module second

pub fn is_negative(x int) bool {
	if x < 0 {
		return true
	}
	return false
}
VSRC
    cat > "${dir}/src/second/second_test.v" <<'VTEST'
module second

fn test_is_negative() {
	assert is_negative(-1)
	assert !is_negative(0)
	assert !is_negative(1)
}
VTEST
    if [[ "${with_decoys}" -eq 1 ]]; then
        mkdir -p "${dir}/src/storage" "${dir}/src/tokenizer"
        cat > "${dir}/src/storage/memory_store.v" <<'VSRC'
module storage

pub fn is_positive(x int) bool {
	if x > 0 {
		return true
	}
	return false
}
VSRC
        cat > "${dir}/src/storage/memory_store_test.v" <<'VTEST'
module storage

fn test_is_positive() {
	assert is_positive(2)
	assert !is_positive(0)
	assert !is_positive(-2)
}
VTEST
        cat > "${dir}/src/tokenizer/bpe.v" <<'VSRC'
module tokenizer

pub fn is_negative(x int) bool {
	if x < 0 {
		return true
	}
	return false
}
VSRC
        cat > "${dir}/src/tokenizer/bpe_test.v" <<'VTEST'
module tokenizer

fn test_is_negative() {
	assert is_negative(-2)
	assert !is_negative(0)
	assert !is_negative(2)
}
VTEST
    fi
    git -C "${dir}" init -q
    git -C "${dir}" config user.email "selftest@example.invalid"
    git -C "${dir}" config user.name "selftest"
    git -C "${dir}" add -A
    git -C "${dir}" commit -q -m "fixture baseline"
}

touch_fixture_modules() {
    local dir="$1"
    printf '\npub fn fixture_revision() int {\n\treturn 2\n}\n' >> "${dir}/src/mutgate/sample.v"
    printf '\npub fn fixture_revision() int {\n\treturn 2\n}\n' >> "${dir}/src/second/second.v"
}

run_self_test() {
    local tmp_root
    tmp_root="$(mktemp -d "${TMPDIR:-/tmp}/es_mut_gate_selftest.XXXXXX")"
    TMP_DIRS+=("${tmp_root}")
    local pos="${tmp_root}/pos"
    make_fixture_repo "${pos}" 0 1
    touch_fixture_modules "${pos}"
    local pos_out=""
    if ! pos_out="$(bash "${pos}/scripts/gates/mutation_gate.sh" --repo "${pos}" --max-targets 2 --max-mutants 2 --timeout 8 --gate-timeout 25 2>&1)"; then
        echo "SELF-TEST FAIL [positive]: mutation gate did not pass on strong multi-subsystem fixture" >&2
        printf '%s\n' "${pos_out}" >&2
        return 1
    fi
    if ! grep -q '^PASS \[mutation_gate\] targets=2' <<< "${pos_out}" \
        || ! grep -q 'src/mutgate/sample.v' <<< "${pos_out}" \
        || ! grep -q 'src/second/second.v' <<< "${pos_out}"; then
        echo "SELF-TEST FAIL [positive]: expected 2 touched subsystem targets (including *_gpu_test.v module)" >&2
        printf '%s\n' "${pos_out}" >&2
        return 1
    fi
    if grep -q 'src/storage/memory_store.v\|src/tokenizer/bpe.v' <<< "${pos_out}"; then
        echo "SELF-TEST FAIL [positive]: untouched hardcoded decoy targets were selected ahead of touched modules" >&2
        printf '%s\n' "${pos_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive]: 2 touched subsystem targets selected (gpu-test-presence module included, untracked decoys excluded)"

    # Sabotage 1: weak assert-true test in one touched subsystem -> survivor -> RED.
    cat > "${pos}/src/mutgate/sample_test.v" <<'VTEST'
module mutgate

fn test_is_positive() {
	assert true
}
VTEST
    git -C "${pos}" add src/mutgate/sample_test.v
    local sab_rc=0 sab_out=""
    set +e
    sab_out="$(bash "${pos}/scripts/gates/mutation_gate.sh" --repo "${pos}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 2>&1)"
    sab_rc=$?
    set -e
    if [[ "${sab_rc}" -eq 0 ]] || ! grep -q '^FAIL \[mutation_gate\]' <<< "${sab_out}"; then
        echo "SELF-TEST FAIL [sabotage-weak]: weak test fixture did not fail mutation gate (rc=${sab_rc})" >&2
        printf '%s\n' "${sab_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-weak]: survivor in touched subsystem -> mutation_gate RED"

    # Sabotage 2: touched production module with zero host-testable tests -> insufficient coverage RED.
    local notest="${tmp_root}/notest"
    mkdir -p "${notest}/scripts/gates" "${notest}/src/lone"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/mutation_campaign.sh" "${notest}/scripts/mutation_campaign.sh"
    cp -f "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${notest}/scripts/gates/mutation_gate.sh"
    chmod +x "${notest}/scripts/mutation_campaign.sh" "${notest}/scripts/gates/mutation_gate.sh"
    cat > "${notest}/v.mod" <<'VMOD'
Module {
    name: 'notest'
    version: '0.1.0'
}
VMOD
    cat > "${notest}/src/lone/x.v" <<'VSRC'
module lone

pub fn value() int {
	return 1
}
VSRC
    git -C "${notest}" init -q
    git -C "${notest}" config user.email "selftest@example.invalid"
    git -C "${notest}" config user.name "selftest"
    git -C "${notest}" add -A
    git -C "${notest}" commit -q -m "baseline"
    printf 'module lone\n\npub fn value() int {\n\treturn 2\n}\n' > "${notest}/src/lone/x.v"
    local nt_rc=0 nt_out=""
    set +e
    nt_out="$(bash "${notest}/scripts/gates/mutation_gate.sh" --repo "${notest}" --max-targets 2 --max-mutants 2 --timeout 8 --gate-timeout 25 2>&1)"
    nt_rc=$?
    set -e
    if [[ "${nt_rc}" -eq 0 ]] || ! grep -q 'insufficient coverage' <<< "${nt_out}"; then
        echo "SELF-TEST FAIL [sabotage-notest]: touched module without host tests did not fail insufficient coverage (rc=${nt_rc})" >&2
        printf '%s\n' "${nt_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-notest]: touched module without host-testable tests -> insufficient coverage RED"

    # Sabotage 3: git query rc=2 must fail closed and surface stderr (previously rc was
    # swallowed inside `if ! git ...; then git_rc=$?` and treated as 0).
    local real_git mock_git
    real_git="$(command -v git)"
    mock_git="${tmp_root}/mock_git"
    mkdir -p "${mock_git}"
    cat > "${mock_git}/git" <<MOCK
#!/usr/bin/env bash
for a in "\$@"; do
    if [[ "\${a}" == "diff" || "\${a}" == "ls-files" ]]; then
        echo "simulated git query failure" >&2
        exit 2
    fi
done
exec "${real_git}" "\$@"
MOCK
    chmod +x "${mock_git}/git"
    local git_rc=0 git_out=""
    set +e
    git_out="$(PATH="${mock_git}:${PATH}" bash "${pos}/scripts/gates/mutation_gate.sh" --repo "${pos}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 2>&1)"
    git_rc=$?
    set -e
    if [[ "${git_rc}" -eq 0 ]] || ! grep -q 'git query failed' <<< "${git_out}" || ! grep -q 'simulated git query failure' <<< "${git_out}"; then
        echo "SELF-TEST FAIL [sabotage-git-rc]: git rc>=2 did not fail closed with stderr (rc=${git_rc})" >&2
        printf '%s\n' "${git_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-git-rc]: git diff/ls-files rc=2 failed closed with captured stderr"

    # Sabotage 4: missing mutation_campaign.sh -> RED.
    local miss="${tmp_root}/missing"
    mkdir -p "${miss}/src/mutgate"
    cp -f "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${miss}/mutation_gate.sh"
    chmod +x "${miss}/mutation_gate.sh"
    local miss_rc=0 miss_out=""
    set +e
    miss_out="$(bash "${miss}/mutation_gate.sh" --repo "${miss}" 2>&1)"
    miss_rc=$?
    set -e
    if [[ "${miss_rc}" -eq 0 ]] || ! grep -q 'missing .*mutation_campaign.sh' <<< "${miss_out}"; then
        echo "SELF-TEST FAIL [sabotage-missing-campaign]: did not fail closed (rc=${miss_rc})" >&2
        printf '%s\n' "${miss_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-missing-campaign]: absent mutation_campaign.sh -> RED"

    # Sabotage 5: timeouts > 30s or invalid/non-positive must fail closed (rc=2).
    local to_case="" to_flag="" to_val="" to_rc=0 to_out=""
    for to_case in "--timeout:31" "--gate-timeout:31" "--timeout:0" "--gate-timeout:0" "--timeout:abc"; do
        to_flag="${to_case%%:*}"
        to_val="${to_case#*:}"
        to_rc=0
        set +e
        to_out="$(bash "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${to_flag}" "${to_val}" 2>&1)"
        to_rc=$?
        set -e
        if [[ "${to_rc}" -eq 0 ]] || ! grep -q "FATAL: ${to_flag}" <<< "${to_out}"; then
            echo "SELF-TEST FAIL [sabotage-timeout-ceiling]: ${to_flag} ${to_val} did not fail closed (rc=${to_rc})" >&2
            printf '%s\n' "${to_out}" >&2
            return 1
        fi
    done
    echo "SELF-TEST PASS [sabotage-timeout-ceiling]: --timeout/--gate-timeout > 30s or invalid -> RED"
    echo "SELF-TEST VERDICT: GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
[[ -d "${REPO_ROOT}" ]] || { echo "FATAL: repo root not found: ${REPO_ROOT}" >&2; exit 2; }
REPO_ROOT="$(cd "${REPO_ROOT}" && pwd)"
run_gate_for_repo "${REPO_ROOT}"
