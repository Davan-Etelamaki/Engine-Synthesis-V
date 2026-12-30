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
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" ]]; then
    # shellcheck source=../../lib/verify_cov/cpu_budget.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh"
fi
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
fi
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh" ]]; then
    source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh"
fi
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
MAX_MUTANTS=12
MAX_TARGETS=4
MAX_PARALLEL_TARGETS="${ESV_MAX_TOTAL_JOBS:-4}"
if [[ ! "${MAX_PARALLEL_TARGETS}" =~ ^[0-9]+$ || "${MAX_PARALLEL_TARGETS}" -lt 1 ]]; then MAX_PARALLEL_TARGETS=2; fi
if (( MAX_PARALLEL_TARGETS > 4 )); then MAX_PARALLEL_TARGETS=4; fi
AFFECTED_TESTS_MODE=0
PER_MUTANT_TIMEOUT=28
GATE_TIMEOUT_SEC=45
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
    pkill -TERM -P "${pid}" 2>/dev/null || :
    if [[ -n "${target_pgid}" && "${target_pgid}" =~ ^[0-9]+$ && "${target_pgid}" != "${my_pgid}" ]]; then
        kill -TERM -- -"${target_pgid}" 2>/dev/null || :
    fi
    kill -TERM "${pid}" 2>/dev/null || :
    pkill -KILL -P "${pid}" 2>/dev/null || :
    if [[ -n "${target_pgid}" && "${target_pgid}" =~ ^[0-9]+$ && "${target_pgid}" != "${my_pgid}" ]]; then
        kill -KILL -- -"${target_pgid}" 2>/dev/null || :
    fi
    kill -KILL "${pid}" 2>/dev/null || :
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
            [[ "${2:-}" =~ ^[1-9][0-9]?$ ]] || { echo "FATAL: --timeout requires a positive integer (1..28 seconds; +2s kill grace <= 30s)" >&2; exit 2; }
            if (( 10#$2 + 2 > 30 )); then
                echo "FATAL: --timeout ${2} + 2s kill grace exceeds hard 30s ceiling (max 28s)" >&2
                exit 2
            fi
            PER_MUTANT_TIMEOUT="$2"
            shift 2
            ;;
        --gate-timeout)
            [[ "${2:-}" =~ ^[1-9][0-9]?$ ]] || { echo "FATAL: --gate-timeout requires a positive integer (1..58 seconds; +2s kill grace <= 60s)" >&2; exit 2; }
            if (( 10#$2 + 2 > 60 )); then
                echo "FATAL: --gate-timeout ${2} + 2s kill grace exceeds hard 60s ceiling (max 58s)" >&2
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
    local f bn tstem
    for f in "${root}/${dir}/${base}_test.v" "${root}/${dir}/${base}_"*_test.v; do
        [[ -f "${f}" ]] || continue
        bn="${f##*/}"
        case "${bn}" in
            *_gpu_test.v|*_gpu_integration_test.v) continue ;;
        esac
        if [[ "${bn}" != "${base}_test.v" ]]; then
            tstem="${bn%_test.v}"
            [[ -f "${root}/${dir}/${tstem}.v" ]] && continue
        fi
        return 0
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
    local p host_missed=0 hm_rc=0
    if [[ -s "${touched_file}" ]]; then
        while IFS= read -r p; do
            [[ -n "${p}" ]] || continue
            if ! module_has_host_tests "${root}" "${p}"; then
                host_missed=$((host_missed + 1))
                echo "WARN [mutation_gate] touched module has no host-testable suite (skipping as mutation target): ${p}" >&2
                continue
            fi
            hm_rc=0; has_cpu_mutants "${root}" "${p}" || hm_rc=$?
            [[ "${hm_rc}" -le 1 ]] || return 2
            [[ "${hm_rc}" -ne 0 ]] || candidates+=("${p}")
        done < "${touched_file}"
        if [[ "${#candidates[@]}" -eq 0 && "${host_missed}" -gt 0 ]]; then
            local touched_count=0
            touched_count="$(wc -l < "${touched_file}" | tr -d ' ')"
            echo "FAIL [mutation_gate] insufficient coverage: ${touched_count} touched module(s) but zero host-testable production targets" >&2
            return 2
        fi
    fi
    if [[ "${#candidates[@]}" -eq 0 ]]; then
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
            local first="" hm_rc=0
            while [[ -n "${list_var}" ]]; do
                first="$(printf '%s\n' "${list_var}" | head -n 1)"
                list_var="$(printf '%s\n' "${list_var}" | tail -n +2)"
                [[ -n "${first}" ]] || continue
                hm_rc=0; has_cpu_mutants "${root}" "${first}" || hm_rc=$?
                [[ "${hm_rc}" -le 1 ]] || return 2
                [[ "${hm_rc}" -ne 0 ]] || { targets+=("${first}"); break; }
            done
            if [[ "${pass}" == "primary" ]]; then
                sub_primary["${sub}"]="${list_var}"
            elif [[ "${pass}" == "fallback" ]]; then
                sub_fallback["${sub}"]="${list_var}"
            else
                sub_expensive["${sub}"]="${list_var}"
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

is_heavy_target() {
    case "${1:-}" in
        src/server/*|src/model/*|src/diffusion/*) return 0 ;;
    esac
    if is_high_compile_cost_target "${1:-}"; then
        return 0
    fi
    return 1
}


_run_gate_targets() {
    local root="$1" campaign="$2" mut_script_hash="$3" mut_top_hash="$4" gate_start="${5:-${SECONDS}}"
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
    local -a heavy_targets=()
    local -a normal_targets=()
    local t
    while IFS= read -r t; do
        [[ -n "${t}" ]] || continue
        if is_heavy_target "${t}"; then
            heavy_targets+=("${t}")
        else
            normal_targets+=("${t}")
        fi
    done < "${targets_file}"
    # Schedule heavy packages first (LPT) so slow single-suite targets never start late inside GATE_TIMEOUT_SEC (default 45s, max 58s).
    targets=("${heavy_targets[@]}" "${normal_targets[@]}")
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
    # Assign budget=1 to heavy src/server/* (~24s/mutant), src/model/* (~10s/mutant), and
    # src/diffusion/* (and cap each fast target at <=2) when multiple targets share the
    # PER_MUTANT_TIMEOUT=28s / GATE_TIMEOUT_SEC=45s (max 58s) budget, keeping every target
    # fail-closed (min_killed=1, max_survived=0, 100% kill rate) while bounding total runtime.
    local -a target_budgets=()
    local heavy_cnt=0 fast_cnt=0
    for t in "${targets[@]}"; do
        if is_heavy_target "${t}"; then
            heavy_cnt=$((heavy_cnt + 1))
        else
            fast_cnt=$((fast_cnt + 1))
        fi
    done
    local rem_mutants="${MAX_MUTANTS}"
    if [[ "${ntargets}" -gt 1 && "${heavy_cnt}" -gt 0 && "${fast_cnt}" -gt 0 ]]; then
        rem_mutants=$((MAX_MUTANTS - heavy_cnt))
        if [[ "${rem_mutants}" -lt "${fast_cnt}" ]]; then rem_mutants="${fast_cnt}"; fi
    fi
    local base=$((MAX_MUTANTS / ntargets))
    local rem=$((MAX_MUTANTS % ntargets))
    local fast_base=1 fast_rem=0
    if [[ "${fast_cnt}" -gt 0 ]]; then
        fast_base=$((rem_mutants / fast_cnt))
        fast_rem=$((rem_mutants % fast_cnt))
    fi
    local fast_i=0 idx=0
    for ((idx = 0; idx < ntargets; idx++)); do
        t="${targets[${idx}]}"
        local b=1
        if [[ "${ntargets}" -gt 1 ]]; then
            if is_heavy_target "${t}"; then
                b=1
            else
                if [[ "${heavy_cnt}" -gt 0 && "${fast_cnt}" -gt 0 ]]; then
                    b="${fast_base}"
                    if [[ "${fast_i}" -lt "${fast_rem}" ]]; then b=$((b + 1)); fi
                    if (( b > 2 )); then b=2; fi
                    fast_i=$((fast_i + 1))
                else
                    b="${base}"
                    if [[ "${idx}" -lt "${rem}" ]]; then b=$((b + 1)); fi
                    if (( b > 2 )); then b=2; fi
                fi
            fi
        else
            if is_heavy_target "${t}"; then
                b=1
            else
                b="${base}"
                if [[ "${idx}" -lt "${rem}" ]]; then b=$((b + 1)); fi
            fi
        fi
        if [[ "${b}" -lt 1 ]]; then b=1; fi
        target_budgets+=("${b}")
    done
    local failures=0 total=0 killed=0 survived=0 compile_err=0 timeouts=0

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
        local budget="${target_budgets[${idx}]}"
        local t_slug="${t//\//_}"
        target_slugs+=("${t_slug}")
        local t_hash=""
        local t_hit=0
        if [[ -n "${mut_script_hash}" ]]; then
            local _t_dsha=""
            if declare -F prefer_diff_target_sha >/dev/null 2>&1 && _t_dsha="$(prefer_diff_target_sha "${root}" "${t}")" && [[ -n "${_t_dsha}" ]]; then
                t_hash="$(
                    gate_cache_emit_v_pkg_closure_nul "${root}" "${t}" \
                        | gate_cache_hash_nul_stdin "${root}" "mut:${mut_script_hash}:${t}:b=${budget}:to=${PER_MUTANT_TIMEOUT}:s=${SEED}:aff=${AFFECTED_TESTS_MODE}:pd=1:d=${_t_dsha}"
                )" || t_hash=""
            else
                echo "WARN [mutation_gate] prefer_diff_target_sha unavailable/failed for ${t}; disabling cache" >&2
            fi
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
            local budget="${target_budgets[${idx}]}"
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
                exec 8>&-
                local trc=0
                set +e
                timeout --foreground -k 2 "${remaining}" bash "${campaign}" \
                    --file "${t}" \
                    --max-mutants "${budget}" \
                    --timeout "${PER_MUTANT_TIMEOUT}" \
                    --jobs "${campaign_jobs}" \
                    --seed "${SEED}" --prefer-diff \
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
        local rc=1 printed_log=0
        if [[ -s "${rc_file}" ]]; then
            rc="$(<"${rc_file}")"
        else
            echo "FAIL [mutation_gate] target=${t} missing campaign rc (fail-closed)" >&2
            failures=$((failures + 1))
        fi
        if [[ "${rc}" -ne 0 ]]; then
            echo "FAIL [mutation_gate] target=${t} campaign rc=${rc}" >&2
            if [[ "${printed_log}" -eq 0 && -s "${log_file}" ]]; then
                tail -n 25 "${log_file}" >&2
                printed_log=1
            fi
            failures=$((failures + 1))
        fi
        if [[ ! -s "${out_file}" ]]; then
            echo "FAIL [mutation_gate] target=${t} produced no report (fail-closed)" >&2
            if [[ "${printed_log}" -eq 0 && -s "${log_file}" ]]; then
                tail -n 25 "${log_file}" >&2
                printed_log=1
            fi
            failures=$((failures + 1))
        else
            cat "${out_file}" >> "${all_report}"
            local pk ps
            pk="$(jq -s 'map(select(.status == "KILLED")) | length' "${out_file}")"
            ps="$(jq -s 'map(select(.status == "SURVIVED")) | length' "${out_file}")"
            if [[ "${pk}" -le 0 || "${ps}" -ne 0 ]]; then
                echo "FAIL [mutation_gate] target=${t} killed=${pk} survived=${ps}" >&2
                if [[ "${printed_log}" -eq 0 && -s "${log_file}" ]]; then
                    tail -n 25 "${log_file}" >&2
                    printed_log=1
                fi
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
    if [[ "${SELF_TEST}" -eq 0 && -f "${root}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        mut_script_hash="$(gate_cache_hash_files "${root}" "scripts/gates/release_integrity/mutation_gate.sh" "scripts/mutation_campaign.sh" "scripts/lib/verify_cov/mutation_suite_resolve.sh" "scripts/lib/verify_cov/mutation_discover.sh" "scripts/lib/verify_cov/mutation_baseline.sh" "scripts/lib/gate_helpers/gate_cache.sh")" || mut_script_hash=""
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
                    cd "${root}" || exit 1
                    if [[ -d src ]]; then find src -type f -name '*.v' -print0 || exit 1; fi
                    if [[ -d kernels/cpu ]]; then find kernels/cpu -maxdepth 1 -type f \( -name '*.c' -o -name '*.h' \) -print0 || exit 1; fi
                    if [[ -d kernels/include ]]; then find kernels/include -type f -name '*.h' -print0 || exit 1; fi
                ) | gate_cache_hash_nul_stdin "${root}" "mut_top:${_mg_meta}"
            )" || mut_top_hash=""
            if [[ -n "${mut_top_hash}" ]] && gate_cache_try_hit "${root}" "mutation_gate_top" "${mut_top_hash}"; then
                return 0
            fi
        fi
    fi

    local gate_start="${SECONDS}"
    if [[ "${SELF_TEST}" -eq 0 && -n "${mut_top_hash}" ]] && command -v flock >/dev/null 2>&1; then
        mkdir -p "${root}/.v3cache/gate_receipts"
        local _lock_file="${root}/.v3cache/gate_receipts/.mutation_gate.lock"
        local _locked_rc=0 rem_after=0
        exec 8>"${_lock_file}"
        if ! flock -w "${GATE_TIMEOUT_SEC}" 8; then
            echo "FAIL [mutation_gate] failed to acquire lock ${_lock_file} within ${GATE_TIMEOUT_SEC}s" >&2
            exec 8>&-
            return 1
        fi
        if gate_cache_try_hit "${root}" "mutation_gate_top" "${mut_top_hash}"; then
            exec 8>&-
            return 0
        fi
        rem_after=$((GATE_TIMEOUT_SEC - (SECONDS - gate_start)))
        if (( rem_after <= 0 )); then
            echo "FAIL [mutation_gate] gate timeout ${GATE_TIMEOUT_SEC}s exhausted while waiting for lock ${_lock_file}" >&2
            exec 8>&-
            return 1
        fi
        set +e
        _run_gate_targets "${root}" "${campaign}" "${mut_script_hash}" "${mut_top_hash}" "${gate_start}"
        _locked_rc=$?
        set -e
        exec 8>&-
        return "${_locked_rc}"
    fi
    _run_gate_targets "${root}" "${campaign}" "${mut_script_hash}" "${mut_top_hash}" "${gate_start}"
}

make_fixture_repo() {
    local dir="$1" weak_sample="${2:-0}" with_decoys="${3:-1}"
    mkdir -p "${dir}/scripts/gates/release_integrity" "${dir}/scripts/lib/verify_cov" "${dir}/src/mutgate" "${dir}/src/second"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/mutation_campaign.sh" "${dir}/scripts/mutation_campaign.sh"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" "${dir}/scripts/lib/verify_cov/mutation_suite_resolve.sh"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh" "${dir}/scripts/lib/verify_cov/mutation_discover.sh"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh" "${dir}/scripts/lib/verify_cov/mutation_baseline.sh"
    cp -f "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${dir}/scripts/gates/release_integrity/mutation_gate.sh"
    chmod +x "${dir}/scripts/mutation_campaign.sh" "${dir}/scripts/gates/release_integrity/mutation_gate.sh"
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
    if ! pos_out="$(bash "${pos}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${pos}" --max-targets 2 --max-mutants 2 --timeout 8 --gate-timeout 25 2>&1)"; then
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
    sab_out="$(bash "${pos}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${pos}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 2>&1)"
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
    mkdir -p "${notest}/scripts/gates/release_integrity" "${notest}/scripts/lib/verify_cov" "${notest}/src/lone"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/mutation_campaign.sh" "${notest}/scripts/mutation_campaign.sh"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" "${notest}/scripts/lib/verify_cov/mutation_suite_resolve.sh"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_discover.sh" "${notest}/scripts/lib/verify_cov/mutation_discover.sh"
    cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh" "${notest}/scripts/lib/verify_cov/mutation_baseline.sh"
    cp -f "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${notest}/scripts/gates/release_integrity/mutation_gate.sh"
    chmod +x "${notest}/scripts/mutation_campaign.sh" "${notest}/scripts/gates/release_integrity/mutation_gate.sh"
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
    nt_out="$(bash "${notest}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${notest}" --max-targets 2 --max-mutants 2 --timeout 8 --gate-timeout 25 2>&1)"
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
    git_out="$(PATH="${mock_git}:${PATH}" bash "${pos}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${pos}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 2>&1)"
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

    # Sabotage 5: --timeout (+2s > 30s, max 28s), --gate-timeout (+2s > 60s, max 58s), or invalid/non-positive must fail closed (rc=2).
    local to_case="" to_flag="" to_val="" to_rc=0 to_out=""
    for to_case in "--timeout:29" "--timeout:31" "--timeout:18446744073709551616" "--timeout:0" "--timeout:abc" "--gate-timeout:59" "--gate-timeout:61" "--gate-timeout:18446744073709551616" "--gate-timeout:0" "--gate-timeout:abc"; do
        to_flag="${to_case%%:*}"
        to_val="${to_case#*:}"
        to_rc=0
        set +e
        to_out="$(bash "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" "${to_flag}" "${to_val}" 2>&1)"
        to_rc=$?
        set -e
        if [[ "${to_rc}" -ne 2 ]] || ! grep -q "FATAL: ${to_flag}" <<< "${to_out}"; then
            echo "SELF-TEST FAIL [sabotage-timeout-ceiling]: ${to_flag} ${to_val} did not fail closed (rc=${to_rc})" >&2
            printf '%s\n' "${to_out}" >&2
            return 1
        fi
    done
    local gt_def_rc=0 gt_def_out=""
    set +e
    gt_def_out="$(bash "${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")" --gate-timeout "${GATE_TIMEOUT_SEC}" --help 2>&1)"
    gt_def_rc=$?
    set -e
    if [[ "${gt_def_rc}" -ne 0 ]]; then
        echo "SELF-TEST FAIL [sabotage-timeout-ceiling]: --gate-timeout ${GATE_TIMEOUT_SEC} was rejected (rc=${gt_def_rc})" >&2
        printf '%s\n' "${gt_def_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-timeout-ceiling]: --timeout (>28s) / --gate-timeout (>58s) / invalid -> RED; --gate-timeout ${GATE_TIMEOUT_SEC} accepted"

    # Verify heavy (src/model/*, src/diffusion/*) + fast (src/second/*, src/mutgate/*) mixed targets cap fast budget at <=2 and heavy at 1.
    local hf_pos="${tmp_root}/hf_pos"
    make_fixture_repo "${hf_pos}" 0 0
    mkdir -p "${hf_pos}/src/model" "${hf_pos}/src/diffusion"
    cat > "${hf_pos}/src/mutgate/sample.v" <<'VSRC'
module mutgate

pub fn is_positive(x int) bool {
	if x > 0 {
		if x == 5 {
			return false
		}
		return true
	}
	if x < -1 {
		return true
	}
	return false
}
VSRC
    cat > "${hf_pos}/src/mutgate/sample_test.v" <<'VTEST'
module mutgate

fn test_is_positive() {
	assert is_positive(2)
	assert !is_positive(5)
	assert !is_positive(0)
	assert !is_positive(-1)
	assert is_positive(-2)
}
VTEST
    cat > "${hf_pos}/src/second/second.v" <<'VSRC'
module second

pub fn is_second_ok(x int) bool {
	if x > 0 {
		if x == 5 {
			return false
		}
		return true
	}
	if x < -1 {
		return true
	}
	return false
}
VSRC
    cat > "${hf_pos}/src/second/second_test.v" <<'VTEST'
module second

fn test_is_second_ok() {
	assert is_second_ok(2)
	assert !is_second_ok(5)
	assert !is_second_ok(0)
	assert !is_second_ok(-1)
	assert is_second_ok(-2)
}
VTEST
    cat > "${hf_pos}/src/model/m_mod.v" <<'VSRC'
module model

pub fn m_val(x int) int {
	if x > 0 {
		if x == 5 {
			return 2
		}
		return 1
	}
	if x < -1 {
		return -1
	}
	return 0
}
VSRC
    cat > "${hf_pos}/src/model/m_mod_test.v" <<'VTEST'
module model

fn test_m_val() {
	assert m_val(2) == 1
	assert m_val(5) == 2
	assert m_val(0) == 0
	assert m_val(-1) == 0
	assert m_val(-2) == -1
}
VTEST
    cat > "${hf_pos}/src/diffusion/d_mod.v" <<'VSRC'
module diffusion

pub fn d_val(x int) int {
	if x > 0 {
		if x == 5 {
			return 2
		}
		return 1
	}
	if x < -1 {
		return -1
	}
	return 0
}
VSRC
    cat > "${hf_pos}/src/diffusion/d_mod_test.v" <<'VTEST'
module diffusion

fn test_d_val() {
	assert d_val(2) == 1
	assert d_val(5) == 2
	assert d_val(0) == 0
	assert d_val(-1) == 0
	assert d_val(-2) == -1
}
VTEST
    git -C "${hf_pos}" add -A
    git -C "${hf_pos}" commit -q -m "hf baseline"
    touch_fixture_modules "${hf_pos}"
    printf '\npub fn m_rev() int {\n\treturn 2\n}\n' >> "${hf_pos}/src/model/m_mod.v"
    printf '\npub fn d_rev() int {\n\treturn 2\n}\n' >> "${hf_pos}/src/diffusion/d_mod.v"
    local hf_out=""
    if ! hf_out="$(bash "${hf_pos}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${hf_pos}" --max-targets 4 --max-mutants 12 --timeout 8 --gate-timeout 25 2>&1)"; then
        echo "SELF-TEST FAIL [heavy-fast-cap]: mixed heavy+fast fixture failed" >&2
        printf '%s\n' "${hf_out}" >&2
        return 1
    fi
    if ! grep -q 'targets=4 total=6 killed=6 survived=0 compile_err=0 timeout=0 ' <<< "${hf_out}" \
        || ! grep -q 'target_list=src/diffusion/d_mod.v,src/model/m_mod.v,src/mutgate/sample.v,src/second/second.v' <<< "${hf_out}"; then
        echo "SELF-TEST FAIL [heavy-fast-cap]: expected 1 (model) + 1 (diffusion) + 2 + 2 (capped fast) = 6 killed mutants and LPT target_list" >&2
        printf '%s\n' "${hf_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [heavy-fast-cap]: mixed heavy(1+1)+fast(2+2)=6 budget cap verified"

    # Concurrent flock lock + cache-hit dedup check (runs with SELF_TEST=0 against temp fixtures).
    if command -v flock >/dev/null 2>&1 && [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
        local fl_pos="${tmp_root}/fl_pos" fl_bad="${tmp_root}/fl_bad"
        local fl_out1="${tmp_root}/fl_pos_1.out" fl_out2="${tmp_root}/fl_pos_2.out"
        local fl_b1="${tmp_root}/fl_bad_1.out" fl_b2="${tmp_root}/fl_bad_2.out"
        local fl_p1="" fl_p2="" fl_rc1=0 fl_rc2=0 fl_brc1=0 fl_brc2=0
        local fl_inv_log="${tmp_root}/fl_pos_invocations.log" fl_inv_cnt=0
        local -a fl_receipts=()
        : > "${fl_inv_log}"
        make_fixture_repo "${fl_pos}" 0 0
        mkdir -p "${fl_pos}/scripts/lib/gate_helpers" "${fl_pos}/scripts/lib/verify_cov"
        cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" "${fl_pos}/scripts/lib/gate_helpers/gate_cache.sh"
        [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" ]] && cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" "${fl_pos}/scripts/lib/verify_cov/cpu_budget.sh"
        mv -f "${fl_pos}/scripts/mutation_campaign.sh" "${fl_pos}/scripts/mutation_campaign_real.sh"
        cat > "${fl_pos}/scripts/mutation_campaign.sh" <<WRAP
#!/usr/bin/env bash
printf '1\n' >> "${fl_inv_log}"
exec bash "\$(dirname "\$0")/mutation_campaign_real.sh" "\$@"
WRAP
        chmod +x "${fl_pos}/scripts/mutation_campaign.sh"
        git -C "${fl_pos}" add -A
        git -C "${fl_pos}" commit -q -m "flock pos baseline"
        touch_fixture_modules "${fl_pos}"
        bash "${fl_pos}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${fl_pos}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 > "${fl_out1}" 2>&1 &
        fl_p1=$!
        bash "${fl_pos}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${fl_pos}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 > "${fl_out2}" 2>&1 &
        fl_p2=$!
        set +e
        wait "${fl_p1}"; fl_rc1=$?
        wait "${fl_p2}"; fl_rc2=$?
        set -e
        shopt -s nullglob
        fl_receipts=("${fl_pos}/.v3cache/gate_receipts/"mutation_gate_top_*.ok)
        shopt -u nullglob
        fl_inv_cnt="$(wc -l < "${fl_inv_log}" | tr -d ' ')"
        if [[ "${fl_rc1}" -ne 0 || "${fl_rc2}" -ne 0 ]] \
            || ! grep -q '^PASS \[mutation_gate\]' "${fl_out1}" \
            || ! grep -q '^PASS \[mutation_gate\]' "${fl_out2}" \
            || [[ ! -f "${fl_pos}/.v3cache/gate_receipts/.mutation_gate.lock" ]] \
            || (( ${#fl_receipts[@]} < 1 )) \
            || [[ "${fl_inv_cnt}" != "1" ]]; then
            echo "SELF-TEST FAIL [flock-dedup]: concurrent positive runs failed (rc1=${fl_rc1}, rc2=${fl_rc2}, receipts=${#fl_receipts[@]}, invocations=${fl_inv_cnt})" >&2
            cat "${fl_out1}" "${fl_out2}" >&2
            return 1
        fi
        make_fixture_repo "${fl_bad}" 1 0
        mkdir -p "${fl_bad}/scripts/lib/gate_helpers" "${fl_bad}/scripts/lib/verify_cov"
        cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" "${fl_bad}/scripts/lib/gate_helpers/gate_cache.sh"
        [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" ]] && cp -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/cpu_budget.sh" "${fl_bad}/scripts/lib/verify_cov/cpu_budget.sh"
        git -C "${fl_bad}" add -A
        git -C "${fl_bad}" commit -q -m "flock bad baseline"
        touch_fixture_modules "${fl_bad}"
        bash "${fl_bad}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${fl_bad}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 > "${fl_b1}" 2>&1 &
        fl_p1=$!
        bash "${fl_bad}/scripts/gates/release_integrity/mutation_gate.sh" --repo "${fl_bad}" --max-targets 1 --max-mutants 1 --timeout 8 --gate-timeout 25 > "${fl_b2}" 2>&1 &
        fl_p2=$!
        set +e
        wait "${fl_p1}"; fl_brc1=$?
        wait "${fl_p2}"; fl_brc2=$?
        set -e
        if [[ "${fl_brc1}" -eq 0 || "${fl_brc2}" -eq 0 ]] \
            || grep -q '^PASS \[mutation_gate\]' "${fl_b1}" \
            || grep -q '^PASS \[mutation_gate\]' "${fl_b2}" \
            || ! grep -qE 'FAIL \[mutation_gate\]' "${fl_b1}" \
            || ! grep -qE 'FAIL \[mutation_gate\]' "${fl_b2}" \
            || ! grep -qE '(SURVIVED|survived=[1-9])' "${fl_b1}" \
            || ! grep -qE '(SURVIVED|survived=[1-9])' "${fl_b2}"; then
            echo "SELF-TEST FAIL [flock-dedup]: concurrent sabotaged runs did not fail closed with survivor diagnostic (rc1=${fl_brc1}, rc2=${fl_brc2})" >&2
            cat "${fl_b1}" "${fl_b2}" >&2
            return 1
        fi
        echo "SELF-TEST PASS [flock-dedup]: concurrent positive dedup (invocations=${fl_inv_cnt}, receipts=${#fl_receipts[@]}) -> GREEN, concurrent sabotage -> RED"
    fi
    # Sibling-stem prefix-collision guard (module_has_direct_host_test + resolve_test_suite).
    local st_pfx="${tmp_root}/sib_pfx" st_out=""
    mkdir -p "${st_pfx}/src/pkg"
    printf 'pub fn a() int { return 1 }\n' > "${st_pfx}/src/pkg/foo.v"
    printf 'pub fn b() int { return 2 }\n' > "${st_pfx}/src/pkg/foo_bar.v"
    printf 'fn test_b() { assert 1 == 1 }\n' > "${st_pfx}/src/pkg/foo_bar_test.v"
    printf 'fn test_g() { assert 1 == 1 }\n' > "${st_pfx}/src/pkg/foo_bar_gpu_test.v"
    printf 'fn test_nb() { assert 1 == 1 }\n' > "${st_pfx}/src/pkg/foobar_test.v"
    if ! module_has_direct_host_test "${st_pfx}" "src/pkg/foo_bar.v" \
        || module_has_direct_host_test "${st_pfx}" "src/pkg/foo.v"; then
        echo "SELF-TEST FAIL [sibling-prefix-direct]: foo_bar.v must be 0 and foo.v must be 1 (ignoring sibling, GPU, and non-underscore tests)" >&2
        return 1
    fi
    if [[ ! -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh" ]]; then
        echo "SELF-TEST FAIL [sibling-prefix]: missing mutation_suite_resolve.sh" >&2
        return 1
    fi
    # shellcheck source=scripts/lib/verify_cov/mutation_suite_resolve.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_suite_resolve.sh"
    st_out="$(resolve_test_suite "src/pkg" "src/pkg/foo.v" "src/pkg/foo_bar_test.v src/pkg/foobar_test.v" 6 "${st_pfx}")"
    if [[ "${st_out}" != *":fallback("* ]]; then
        echo "SELF-TEST FAIL [sibling-prefix-resolve]: sibling/non-underscore test misattributed to foo.v: ${st_out}" >&2
        return 1
    fi
    st_out="$(resolve_test_suite "src/pkg" "src/pkg/foo.v" "src/pkg/foo_bar_test.v src/pkg/foobar_test.v" 6 "")"
    if [[ "${st_out}" != $'src/pkg/foo_bar_test.v\tsrc/pkg/foo_bar_test.v' ]]; then
        echo "SELF-TEST FAIL [sibling-prefix-empty-root]: expected empty repo_root fallback to match foo_bar_test.v only, got: ${st_out}" >&2
        return 1
    fi
    printf 'fn test_ext() { assert 1 == 1 }\n' > "${st_pfx}/src/pkg/foo_ext_test.v"
    st_out="$(resolve_test_suite "src/pkg" "src/pkg/foo.v" "src/pkg/foo_bar_test.v src/pkg/foo_ext_test.v" 6 "${st_pfx}")"
    if ! module_has_direct_host_test "${st_pfx}" "src/pkg/foo.v" \
        || [[ "${st_out}" != $'src/pkg/foo_ext_test.v\tsrc/pkg/foo_ext_test.v' ]]; then
        echo "SELF-TEST FAIL [sibling-prefix-ext]: expected foo_ext_test.v prefix match for foo.v, got: ${st_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sibling-prefix]: sibling/GPU/non-underscore isolated from foo.v; empty-root fallback and foo_ext_test.v verified"
    # V comptime $if / } $else $if lines must emit 0 mutants while runtime `if a || b {` emits log_or.
    if [[ ! -f "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh" ]]; then
        echo "SELF-TEST FAIL [comptime-if]: missing mutation_baseline.sh" >&2
        return 1
    fi
    # shellcheck source=scripts/lib/verify_cov/mutation_baseline.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/mutation_baseline.sh"
    cat > "${st_pfx}/src/pkg/ct.v" <<'EOF'
fn check_ct(a bool, b bool) bool {
	$if (amd64 && sse42_crc32c ?) || arm64_crc32c ? {
		return true
	} $else $if arm64_crc32c ? && true {
		return true
	}
	if a || b {
		return true
	}
	return false
}
EOF
    st_out="$(discover_mutants "${st_pfx}" "src/pkg/ct.v")"
    if printf '%s\n' "${st_out}" | awk -F'\t' '$2==2 || $2==4 { bad=1 } END { exit bad+0 }' && printf '%s\n' "${st_out}" | grep -q $'^src/pkg/ct.v\t7\tlog_or\t'; then
        echo "SELF-TEST PASS [comptime-if]: \$if and } \$else \$if emitted 0 mutants; runtime if a || b emitted log_or"
    else
        echo "SELF-TEST FAIL [comptime-if]: unexpected mutants: ${st_out}" >&2
        return 1
    fi
    run_cuda_comptime_selftest "${st_pfx}" || return 1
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
