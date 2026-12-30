#!/usr/bin/env bash
# process_efficiency_gate.sh — Enforces Three Ways process self-benchmark instrumentation,
# extended JSONL schema integrity, and stage-budget visibility via scripts/lib/verify_cov/process_bench.sh.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=../../lib/gate_helpers/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
fi
REPO_ROOT="${DEFAULT_REPO_ROOT}"
LOG_PATH=""
FAIL_ON_OVER_BUDGET=0
CHECK_REGRESSIONS=0
SELF_TEST=0
SAVE_BASELINE=0
BASELINE_OVERRIDE=""
BASELINE_OVERRIDE_SET=0
REQUIRE_LIST=()
DEFAULT_SCRIPTS=(
    "scripts/fast_verify.sh"
    "scripts/check_compliance.sh"
)
_PEG_SELF_TEST_TMP=""
declare -A _PEG_STAGE_OVERRIDES=()

_peg_contains_ere() {
    local text="$1" re="$2" line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re} ]]; then
            return 0
        fi
    done <<< "${text}"
    return 1
}

_peg_contains_fixed() {
    local text="$1" needle="$2"
    [[ "${text}" == *"${needle}"* ]]
}

_peg_contains_word() {
    local text="$1" word="$2" re
    re="(^|[^[:alnum:]_])${word}($|[^[:alnum:]_])"
    [[ "${text}" =~ ${re} ]]
}

_peg_contains_icase_fixed_file() {
    local file="$1" needle="$2" line
    [[ -r "${file}" ]] || return 2
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line,,}" == *"${needle,,}"* ]]; then
            return 0
        fi
    done < "${file}"
    return 1
}

_peg_delete_lines_fixed() {
    local file="$1" needle="$2" line
    local -a kept=()
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" == *"${needle}"* ]]; then
            continue
        fi
        kept+=("${line}")
    done < "${file}" || return 1
    if (( ${#kept[@]} == 0 )); then
        : > "${file}" || return 1
        return 0
    fi
    printf '%s\n' "${kept[@]}" > "${file}"
}

_peg_replace_all_fixed() {
    local file="$1" old="$2" new="$3" line out pre rest
    local -a updated=()
    [[ -n "${old}" ]] || return 1
    while IFS= read -r line || [[ -n "${line}" ]]; do
        out=""
        rest="${line}"
        while [[ "${rest}" == *"${old}"* ]]; do
            pre="${rest%%"${old}"*}"
            out+="${pre}${new}"
            rest="${rest#*"${old}"}"
        done
        out+="${rest}"
        updated+=("${out}")
    done < "${file}" || return 1
    if (( ${#updated[@]} == 0 )); then
        : > "${file}" || return 1
        return 0
    fi
    printf '%s\n' "${updated[@]}" > "${file}"
}

declare -a STAGE_MAX_SPECS=()
CHECK_SPAWNS=0

usage() {
    printf '%s\n' \
        "Usage: process_efficiency_gate.sh [options]" \
        "  --repo <path>                      Repository root (default: auto-detected)" \
        "  --log <path>                       JSONL benchmark log (default: <repo>/build/process_benchmarks.jsonl)" \
        "  --require-instrumented <script...> Require listed scripts to source process_bench.sh" \
        "  --enforce-wired                    Compatibility alias (strict wiring is always ON)" \
        "  --fail-on-over-budget              Fail RED on GREEN/ok runs with over_budget == true" \
        "  --check-regressions                Fail RED if latest GREEN/ok run > 1.25x rolling median (>=3 runs)" \
        "  --baseline <path>                  Alternate perf baseline descriptor (default: <repo>/scripts/gates/data/perf_baseline.json)" \
        "  --override-stage <p>:<m>=<ms>      Override live latest measurement for perf baseline check (repeatable)" \
        "  --stage-max-ms <p>:<m>=<ms>        Fail passing run if latest stage/process ms exceeds cap (repeatable)" \
        "  --check-spawns                     Audit tools/test_runner/*.v for unannotated os.exec/os.execute calls" \
        "  --save-baseline                    Refresh descriptor baseline_ms from GREEN/ok log rows (requires >=min_baseline_samples)" \
        "  --self-test                        Run positive and sabotage self-tests" \
        "  -h, --help                         Show this help"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --repo)
                [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
                REPO_ROOT="$2"
                shift 2 ;;
            --log)
                [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --log requires a path" >&2; exit 2; }
                LOG_PATH="$2"
                shift 2 ;;
            --require-instrumented)
                shift
                local count=0
                while [[ $# -gt 0 && "$1" != --* && "$1" != -h ]]; do
                    REQUIRE_LIST+=("$1")
                    count=$((count + 1))
                    shift
                done
                if (( count == 0 )); then
                    echo "FATAL: --require-instrumented requires a script path" >&2
                    exit 2
                fi
                ;;
            --enforce-wired)
                shift ;;
            --fail-on-over-budget)
                FAIL_ON_OVER_BUDGET=1
                shift ;;
            --check-regressions)
                CHECK_REGRESSIONS=1
                shift ;;
            --baseline)
                [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --baseline requires a path" >&2; exit 2; }
                BASELINE_OVERRIDE="$2"
                BASELINE_OVERRIDE_SET=1
                shift 2 ;;
            --override-stage)
                [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --override-stage requires <process>:<stage>=<ms>" >&2; exit 2; }
                if [[ ! "$2" =~ ^[a-z0-9_]+:[a-z0-9_.-]+=[0-9]+$ ]]; then
                    echo "FATAL: malformed --override-stage '$2' (expected ^[a-z0-9_]+:[a-z0-9_.-]+=[0-9]+$)" >&2
                    exit 2
                fi
                local _ov_lhs="${2%%=*}" _ov_ms="${2#*=}"
                if [[ "${_ov_lhs}" == *:total ]]; then
                    local _ov_proc="${_ov_lhs%:total}"
                    if [[ -n "${_PEG_STAGE_OVERRIDES[${_ov_proc}:total_ms]+x}" && "${_PEG_STAGE_OVERRIDES[${_ov_proc}:total_ms]}" != "${_ov_ms}" ]]; then
                        echo "FATAL: conflicting --override-stage values for ${_ov_proc}:total (${_ov_ms}) vs ${_ov_proc}:total_ms (${_PEG_STAGE_OVERRIDES[${_ov_proc}:total_ms]})" >&2
                        exit 2
                    fi
                    _PEG_STAGE_OVERRIDES["${_ov_proc}:total_ms"]="${_ov_ms}"
                elif [[ "${_ov_lhs}" == *:total_ms ]]; then
                    local _ov_proc="${_ov_lhs%:total_ms}"
                    if [[ -n "${_PEG_STAGE_OVERRIDES[${_ov_proc}:total_ms]+x}" && "${_PEG_STAGE_OVERRIDES[${_ov_proc}:total_ms]}" != "${_ov_ms}" ]]; then
                        echo "FATAL: conflicting --override-stage values for ${_ov_proc}:total_ms (${_ov_ms} vs ${_PEG_STAGE_OVERRIDES[${_ov_proc}:total_ms]})" >&2
                        exit 2
                    fi
                    _PEG_STAGE_OVERRIDES["${_ov_proc}:total_ms"]="${_ov_ms}"
                else
                    _PEG_STAGE_OVERRIDES["${_ov_lhs}"]="${_ov_ms}"
                fi
                shift 2 ;;
            --stage-max-ms)
                [[ $# -ge 2 && -n "${2}" ]] || { echo "FATAL: --stage-max-ms requires <process>:<metric>=<ms>" >&2; exit 2; }
                if [[ ! "$2" =~ ^[a-z0-9_]+:[a-z0-9_.-]+=[1-9][0-9]*$ ]]; then
                    echo "FATAL: malformed --stage-max-ms '$2' (expected ^[a-z0-9_]+:[a-z0-9_.-]+=[1-9][0-9]*$)" >&2
                    exit 2
                fi
                STAGE_MAX_SPECS+=("$2")
                shift 2 ;;
            --check-spawns)
                CHECK_SPAWNS=1
                shift ;;
            --save-baseline)
                SAVE_BASELINE=1
                shift ;;
            --self-test)
                SELF_TEST=1
                shift ;;
            -h|--help)
                usage
                exit 0 ;;
            *)
                echo "FATAL: unknown argument: $1" >&2
                exit 2 ;;
        esac
    done
}

resolve_path() {
    local repo="$1" target="$2"
    if [[ "${target}" == /* ]]; then
        printf '%s\n' "${target}"
    else
        printf '%s\n' "${repo}/${target}"
    fi
}

baseline_descriptor_path() {
    local repo="$1"
    if (( BASELINE_OVERRIDE_SET == 1 )); then
        resolve_path "${repo}" "${BASELINE_OVERRIDE}"
    else
        printf '%s\n' "${repo}/scripts/gates/data/perf_baseline.json"
    fi
}

# shellcheck source=../../lib/verify_cov/process_efficiency_lib.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/process_efficiency_lib.sh"


check_perf_baseline() {
    local repo="$1" log_path="$2" baseline_path="$3" explicit="$4"
    if [[ ! -f "${baseline_path}" ]]; then
        echo "FAIL [process-efficiency:baseline-missing] baseline descriptor missing (fail-closed, explicit=${explicit}): ${baseline_path}" >&2
        return 2
    fi
    if ! _peg_load_baseline "${baseline_path}"; then
        echo "FAIL [process-efficiency:baseline-invalid] malformed baseline descriptor: ${baseline_path}" >&2
        return 2
    fi
    if [[ ! -f "${log_path}" || ! -r "${log_path}" || ! -s "${log_path}" ]]; then
        echo "FAIL [process-efficiency:baseline-missing] opted-in processes require benchmark log: ${log_path}" >&2
        return 2
    fi
    if ! _peg_collect_evidence "${log_path}"; then return 2; fi
    if ! _peg_check_samples; then return 2; fi
    if (( _PEG_TOTAL_VIOLATIONS > 0 )); then return 1; fi
    echo "[PASS] perf baseline regression checks GREEN (${#_PEG_PROCS[@]} opted-in process(es))"
    return 0
}

save_perf_baseline() {
    local log_path="$1" baseline_path="$2"
    if [[ ! -f "${baseline_path}" ]]; then
        echo "FAIL [process-efficiency:baseline-missing] baseline descriptor missing: ${baseline_path}" >&2
        return 2
    fi
    if ! _peg_load_baseline "${baseline_path}"; then
        echo "FAIL [process-efficiency:baseline-invalid] malformed baseline descriptor: ${baseline_path}" >&2
        return 2
    fi
    if [[ ! -f "${log_path}" || ! -r "${log_path}" || ! -s "${log_path}" ]]; then
        echo "FAIL [process-efficiency:baseline-missing] --save-baseline requires benchmark log: ${log_path}" >&2
        return 2
    fi
    if ! _peg_collect_evidence "${log_path}"; then return 2; fi
    if ! _peg_compute_save_baselines; then return 2; fi
    if ! _peg_write_descriptor "${baseline_path}"; then
        echo "FAIL [process-efficiency:baseline-write] could not refresh ${baseline_path}" >&2
        return 2
    fi
    echo "[PASS] perf baseline descriptor refreshed: ${baseline_path}"
    return 0
}

check_bench_lib() {
    local lib_path="$1"
    if [[ ! -f "${lib_path}" ]]; then
        echo "FAIL [process-efficiency:lib-missing] missing ${lib_path}" >&2
        return 1
    fi
    if ! bash -n "${lib_path}"; then
        echo "FAIL [process-efficiency:lib-syntax] bash -n failed for ${lib_path}" >&2
        return 1
    fi
    echo "[PASS] process_bench.sh exists and passes bash -n"
}

script_sources_bench() {
    local file="$1" line
    local re='(^|[[:blank:];&|])(source|\.)[[:blank:]]+.*process_bench\.sh'
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        if [[ "${line}" =~ ^[[:blank:]]*# ]]; then
            continue
        fi
        if [[ "${line}" =~ ${re} ]]; then
            return 0
        fi
    done < "${file}"
    return 1
}

check_instrumentation() {
    local repo="$1"
    shift
    local scripts=("$@") failures=0 entry abs_path
    for entry in "${scripts[@]}"; do
        abs_path="$(resolve_path "${repo}" "${entry}")"
        if [[ ! -f "${abs_path}" ]]; then
            echo "FAIL [process-efficiency:script-missing] missing script: ${entry}" >&2
            failures=$((failures + 1))
            continue
        fi
        if script_sources_bench "${abs_path}"; then
            echo "[PASS] instrumented: ${entry}"
        else
            echo "FAIL [process-efficiency:uninstrumented] ${entry} does not source process_bench.sh" >&2
            failures=$((failures + 1))
        fi
    done
    (( failures == 0 ))
}

validate_log_schema() {
    local log_path="$1" err_out
    err_out="$(jq -R -n '
        def check_str_arr($v): ($v | type) == "array" and ([$v[] | select(type != "string")] | length) == 0;
        def check_row($ln; $raw):
            (try ($raw | fromjson) catch {__parse_err__: true}) as $row
            | if ($row | type) != "object" then
                "FAIL [process-efficiency:schema] line \($ln): expected JSON object"
              elif ($row.__parse_err__ // false) == true then
                "FAIL [process-efficiency:schema] line \($ln): malformed JSON"
              elif (($row.ts_utc | type) != "string") or (($row.ts_utc | length) == 0) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid ts_utc"
              elif (($row.process | type) != "string") or (($row.process | length) == 0) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid process"
              elif (($row.verdict | type) != "string") or (($row.verdict | length) == 0) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid verdict"
              elif (($row.total_ms | type) != "number") or ($row.total_ms < 0) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid total_ms"
              elif (($row.budget_ms | type) != "number") or ($row.budget_ms < 0) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid budget_ms"
              elif (($row.over_budget | type) != "boolean") then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid over_budget"
              elif (($row.slowest_stage | type) != "string") or (($row.slowest_stage | length) == 0) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid slowest_stage"
              elif (check_str_arr($row.skipped_stages) | not) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid skipped_stages"
              elif (check_str_arr($row.blocked_stages) | not) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid blocked_stages"
              elif (($row.defect_origin | type) != "string") then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid defect_origin"
              elif (($row.retry_count | type) != "number") or ($row.retry_count < 0) or (($row.retry_count | floor) != $row.retry_count) then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid retry_count"
              elif (($row.stages | type) != "object") then
                "FAIL [process-efficiency:schema] line \($ln): missing/invalid stages"
              else
                empty
              end;
        reduce inputs as $line (0; . + 1 | . as $ln |
            if ($line | gsub("^[ \t\r]+|[ \t\r]+$"; "") | length) == 0 then
                $ln
            else
                (check_row($ln; $line) | if length > 0 then error(.) else empty end),
                $ln
            end
        ) | empty
    ' "${log_path}" 2>&1)" || {
        printf '%s\n' "${err_out}" >&2
        return 1
    }
    return 0
}

check_over_budget_rows() {
    local log_path="$1" fail_mode="$2" over_out
    # Evaluate strictly the latest GREEN/ok row per process (zero RED-row laundering).
    # When a live --override-stage <proc>:total_ms=<ms> is supplied (or :total alias),
    # judge that live elapsed value against the process's budget_ms from the log.
    over_out="$(jq -sr '
        group_by(.process)[]
        | map(select(.verdict == "GREEN" or .verdict == "ok"))
        | select(length > 0)
        | .[-1]
        | (if (.slowest_pct | type) == "number" then .slowest_pct
           elif (.slowest_ms | type) == "number" and .total_ms > 0 then ((.slowest_ms * 1000.0 / .total_ms) | round / 10.0)
           else 0 end) as $pct
        | [.process, .verdict, .total_ms, .budget_ms, (.over_budget == true), .slowest_stage, $pct] | @tsv
    ' "${log_path}")" || return 1

    local proc verdict total_ms budget_ms over_budget slowest_stage slowest_pct over_count=0
    local eff_total="" eff_budget="" is_over=0
    local -A seen_procs=()
    while IFS=$'\t' read -r proc verdict total_ms budget_ms over_budget slowest_stage slowest_pct; do
        [[ -n "${proc}" ]] || continue
        seen_procs["${proc}"]=1
        eff_total="${total_ms}"
        eff_budget="${budget_ms}"
        is_over=0
        if [[ ! "${eff_budget}" =~ ^[1-9][0-9]*$ ]]; then
            echo "FATAL [process-efficiency:over-budget] missing/invalid budget_ms='${eff_budget}' for process=${proc}" >&2
            return 2
        fi
        if [[ -n "${_PEG_STAGE_OVERRIDES[${proc}:total_ms]+x}" ]]; then
            eff_total="${_PEG_STAGE_OVERRIDES[${proc}:total_ms]}"
            if (( eff_total > eff_budget )); then
                is_over=1
            fi
        elif [[ "${over_budget}" == "true" ]]; then
            is_over=1
        fi
        (( is_over == 1 )) || continue
        over_count=$((over_count + 1))
        if (( fail_mode == 1 )); then
            printf 'FAIL [process-efficiency:over-budget] process=%s verdict=%s total_ms=%s budget_ms=%s slowest_stage=%s slowest_pct=%s%%\n' \
                "${proc}" "${verdict}" "${eff_total}" "${eff_budget}" "${slowest_stage}" "${slowest_pct}" >&2
        else
            printf 'WARN [process-efficiency:over-budget] process=%s verdict=%s total_ms=%s budget_ms=%s slowest_stage=%s slowest_pct=%s%%\n' \
                "${proc}" "${verdict}" "${eff_total}" "${eff_budget}" "${slowest_stage}" "${slowest_pct}"
        fi
    done <<< "${over_out}"

    local ov_k="" ov_proc="" ov_ms="" ov_budget=""
    for ov_k in "${!_PEG_STAGE_OVERRIDES[@]}"; do
        if [[ "${ov_k}" != *:total_ms ]]; then
            continue
        fi
        ov_proc="${ov_k%:total_ms}"
        ov_ms="${_PEG_STAGE_OVERRIDES[${ov_k}]}"
        [[ -z "${seen_procs[${ov_proc}]+x}" ]] || continue
        seen_procs["${ov_proc}"]=1
        ov_budget="$(jq -rs --arg p "${ov_proc}" '[.[] | select(.process == $p and (.budget_ms | type == "number") and .budget_ms > 0) | .budget_ms] | last // empty' "${log_path}")" || ov_budget=""
        if [[ ! "${ov_budget}" =~ ^[1-9][0-9]*$ ]]; then
            echo "FATAL [process-efficiency:over-budget] missing budget_ms in ${log_path} for override process=${ov_proc}" >&2
            return 2
        fi
        if (( ov_ms > ov_budget )); then
            over_count=$((over_count + 1))
            if (( fail_mode == 1 )); then
                printf 'FAIL [process-efficiency:over-budget] process=%s verdict=LIVE total_ms=%s budget_ms=%s slowest_stage=live slowest_pct=0%%\n' \
                    "${ov_proc}" "${ov_ms}" "${ov_budget}" >&2
            else
                printf 'WARN [process-efficiency:over-budget] process=%s verdict=LIVE total_ms=%s budget_ms=%s slowest_stage=live slowest_pct=0%%\n' \
                    "${ov_proc}" "${ov_ms}" "${ov_budget}"
            fi
        fi
    done

    if (( over_count == 0 )); then
        echo "[PASS] no over-budget GREEN/ok runs in ${log_path}"
        return 0
    fi
    (( fail_mode == 1 && over_count > 0 )) && return 1
    return 0
}

check_latency_regressions() {
    local log_path="$1" reg_out proc latest_ms med_ms ratio slowest_stage count=0
    # Processes with >= 3 historical baseline samples (>= 4 GREEN/ok rows) are
    # gated by _peg_stat_check_log (Tukey IQR + 95% Student's t CI). For exactly
    # 2 historical baseline samples (3 total rows), apply the rolling median check.
    reg_out="$(jq -sr '
        def med: s'"ort"' as $s | ($s | length) as $n | if ($n % 2) == 1 then $s[($n - 1) / 2] else ($s[$n / 2 - 1] + $s[$n / 2]) / 2.0 end;
        group_by(.process)[]
        | select(length == 3)
        | .[-1] as $last
        | select($last.verdict == "GREEN" or $last.verdict == "ok")
        | (.[:-1] | map(.total_ms) | med) as $medp
        | select($medp > 0 and $last.total_ms > (1.25 * $medp))
        | [$last.process, $last.total_ms, ($medp | round), (($last.total_ms * 100.0 / $medp) | round / 100.0), ($last.slowest_stage // "none")]
        | @tsv
    ' "${log_path}")" || return 1
    if [[ -z "${reg_out}" ]]; then
        echo "[PASS] no latency regressions (>1.25x rolling median) in ${log_path}"
        return 0
    fi
    while IFS=$'\t' read -r proc latest_ms med_ms ratio slowest_stage; do
        [[ -n "${proc}" ]] || continue
        count=$((count + 1))
        printf 'FAIL [process-efficiency:regression] process=%s latest_ms=%s median_prev_ms=%s ratio=%sx slowest_stage=%s\n' \
            "${proc}" "${latest_ms}" "${med_ms}" "${ratio}" "${slowest_stage}" >&2
    done <<< "${reg_out}"
    (( count == 0 ))
}

check_log_file() {
    local log_path="$1" lib_path="$2" fail_mode="$3" reg_mode="${4:-0}"
    if [[ ! -f "${log_path}" || ! -s "${log_path}" ]]; then
        echo "[INFO] process benchmark log absent or empty (${log_path}); skipping log check"
        return 0
    fi
    validate_log_schema "${log_path}" || return 1
    echo "[PASS] log schema valid: ${log_path}"
    local cob_rc=0
    if check_over_budget_rows "${log_path}" "${fail_mode}"; then
        cob_rc=0
    else
        cob_rc=$?
    fi
    if (( cob_rc != 0 )); then
        return "${cob_rc}"
    fi
    if (( reg_mode == 1 )); then
        check_latency_regressions "${log_path}" || return 1
    fi
    _peg_stat_check_log "${log_path}" "${reg_mode}" 25.0 || return 1
    if [[ -f "${lib_path}" ]]; then
        bash "${lib_path}" --summary "${log_path}" || return 1
    fi
}

strip_sh_cmt() {
    local file="$1" rc=0
    awk '!/^[[:space:]]*#/{sub(/\r$/,""); print}' "${file}" || rc=$?
    return "${rc}"
}

check_orchestrator_governance() {
    local repo="$1" failed=0
    local repo_abs=""
    repo_abs="$(cd "${repo}" && pwd -P)" || {
        echo "FAIL [process-efficiency:governance] cannot resolve repo path: ${repo}" >&2
        return 1
    }
    local agents="${repo_abs}/AGENTS.md"
    local orch_rev="${repo_abs}/.agents/rules/orchestrator-review.md"
    local hooks_dir="${repo_abs}/.agents"
    local hooks_json="${hooks_dir}/hooks.json"
    local ro_hook="${repo_abs}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    local ro_gate="${repo_abs}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    local cc="${repo_abs}/scripts/check_compliance.sh"
    local doc="" doc_label="" cc_c=""

    for doc in "${agents}" "${orch_rev}"; do
        doc_label="${doc#"${repo_abs}/"}"
        if [[ ! -f "${doc}" || ! -r "${doc}" ]]; then
            echo "FAIL [process-efficiency:governance] missing or unreadable ${doc_label}" >&2
            failed=1
            continue
        fi
        if ! _peg_contains_icase_fixed_file "${doc}" 'overlapped per-lane validation' \
            || ! _peg_contains_icase_fixed_file "${doc}" 'immediately as it finishes'; then
            echo "FAIL [process-efficiency:governance] ${doc_label} must enforce immediate overlapped per-lane validation" >&2
            failed=1
        fi
        if ! _peg_contains_icase_fixed_file "${doc}" 'orchestrator read-only' \
            || ! _peg_contains_icase_fixed_file "${doc}" '.agents/hooks.json' \
            || ! _peg_contains_icase_fixed_file "${doc}" 'orchestrator_readonly_hook.sh' \
            || ! _peg_contains_icase_fixed_file "${doc}" 'orchestrator_readonly_gate.sh'; then
            echo "FAIL [process-efficiency:governance] ${doc_label} must enforce strict orchestrator read-only discipline" >&2
            failed=1
        fi
    done

    local _s_path="" _s_rel=""
    for _s_path in "${ro_hook}" "${ro_gate}"; do
        _s_rel="${_s_path#"${repo_abs}/"}"
        if [[ -L "${_s_path}" ]]; then
            echo "FAIL [process-efficiency:governance] ${_s_rel} must not be a symlink" >&2
            failed=1
        elif [[ ! -f "${_s_path}" || ! -s "${_s_path}" ]]; then
            echo "FAIL [process-efficiency:governance] missing or empty ${_s_rel}" >&2
            failed=1
        elif [[ ! -x "${_s_path}" ]]; then
            echo "FAIL [process-efficiency:governance] ${_s_rel} must be executable" >&2
            failed=1
        fi
    done

    if [[ -L "${hooks_json}" ]]; then
        echo "FAIL [process-efficiency:governance] .agents/hooks.json must not be a symlink" >&2
        failed=1
    elif [[ ! -f "${hooks_json}" || ! -s "${hooks_json}" || ! -r "${hooks_json}" ]]; then
        echo "FAIL [process-efficiency:governance] missing, empty, or unreadable .agents/hooks.json" >&2
        failed=1
    elif ! command -v jq >/dev/null 2>&1 || ! command -v realpath >/dev/null 2>&1; then
        echo "FAIL [process-efficiency:governance] jq and realpath are required to validate .agents/hooks.json" >&2
        failed=1
    else
        local jq_rc=0
        jq -e '
            def matches_tool($tool):
                (.matcher // "") as $m |
                ($m == "*" or $m == "" or ($tool | test("^(" + $m + ")$")));
            def valid_handler:
                (.type == "command") and
                (.timeout | type == "number" and . > 0) and
                (.command | type == "string" and length > 0) and
                ((.command | test("[ \t\r\n;|&$`<>()\u0027\"\\\\*?\\[\\]{}!]")) | not);
            (."orchestrator-readonly" | type == "object") and
            (."orchestrator-readonly".enabled == true) and
            (."orchestrator-readonly".PreToolUse | type == "array" and length > 0) and
            (all(."orchestrator-readonly".PreToolUse[]; ((.hooks | type == "array" and length > 0) and all(.hooks[]; valid_handler)))) and
            (any(."orchestrator-readonly".PreToolUse[]; matches_tool("write_file"))) and
            (any(."orchestrator-readonly".PreToolUse[]; matches_tool("edit_file"))) and
            (any(."orchestrator-readonly".PreToolUse[]; matches_tool("replace_file_content"))) and
            (any(."orchestrator-readonly".PreToolUse[]; matches_tool("multi_replace_file_content"))) and
            (any(."orchestrator-readonly".PreToolUse[]; matches_tool("run_command")))
        ' "${hooks_json}" >/dev/null 2>&1 || jq_rc=$?
        if (( jq_rc != 0 )); then
            echo "FAIL [process-efficiency:governance] .agents/hooks.json must enable orchestrator-readonly PreToolUse for all 5 tools with valid command handlers" >&2
            failed=1
        else
            local cmds="" cmd_rc=0 cmd_line="" resolved="" canon="" can_rc=0 seen_cmd=0
            cmds="$(jq -r '."orchestrator-readonly".PreToolUse[] | .hooks[] | .command' "${hooks_json}")" || cmd_rc=$?
            if (( cmd_rc != 0 )) || [[ -z "${cmds}" ]]; then
                echo "FAIL [process-efficiency:governance] .agents/hooks.json has no configured hook command" >&2
                failed=1
            else
                while IFS= read -r cmd_line || [[ -n "${cmd_line}" ]]; do
                    [[ -n "${cmd_line}" ]] || continue
                    seen_cmd=$((seen_cmd + 1))
                    if [[ "${cmd_line}" == /* ]]; then
                        resolved="${cmd_line}"
                    else
                        resolved="${hooks_dir}/${cmd_line}"
                    fi
                    if [[ -L "${resolved}" ]]; then
                        echo "FAIL [process-efficiency:governance] .agents/hooks.json command target must not be a symlink: ${cmd_line}" >&2
                        failed=1
                        continue
                    fi
                    can_rc=0
                    canon="$(realpath -m -- "${resolved}" 2>/dev/null)" || can_rc=$?
                    if (( can_rc != 0 )) || [[ "${canon}" != "${ro_hook}" || -L "${canon}" ]]; then
                        echo "FAIL [process-efficiency:governance] .agents/hooks.json command '${cmd_line}' resolves to '${canon}', expected '${ro_hook}'" >&2
                        failed=1
                    fi
                done <<< "${cmds}"
                if (( seen_cmd == 0 )); then
                    echo "FAIL [process-efficiency:governance] .agents/hooks.json has empty hook command list" >&2
                    failed=1
                fi
            fi
        fi
    fi

    if [[ ! -f "${cc}" || ! -r "${cc}" ]]; then
        echo "FAIL [process-efficiency:governance] missing or unreadable scripts/check_compliance.sh" >&2
        failed=1
    else
        cc_c="$(strip_sh_cmt "${cc}")"
        local re_sib='^[[:space:]]*"sib[0-9]+:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate\.sh"[[:space:]]*$'
        local re_exec='^[[:space:]]*bash[[:space:]]+["'\'']?(\$\{?[A-Za-z0-9_]+\}?/)?scripts/gates/release_integrity/orchestrator_readonly_gate\.sh["'\'']?[[:space:]]*$'
        if ! _peg_contains_ere "${cc_c}" "${re_sib}" \
            && ! _peg_contains_ere "${cc_c}" "${re_exec}"; then
            echo "FAIL [process-efficiency:governance] scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution (sib_specs or bash invocation)" >&2
            failed=1
        fi
    fi

    [[ "${failed}" -eq 0 ]] || return 1
    echo "[PASS] orchestrator governance (overlapped per-lane validation + read-only enforcement) GREEN"
}

check_structural_efficiency() {
    local repo="$1" failed=0
    local fv="$1/scripts/fast_verify.sh" agents="$1/AGENTS.md"
    local rel="" dep="" rel_c="" dep_c="" fv_c=""
    for rel in "${repo}/scripts"/release*.sh; do
        [[ -f "${rel}" ]] || continue
        rel_c="$(strip_sh_cmt "${rel}")"
        if ! _peg_contains_word "${rel_c}" 'rel_verify_receipt_valid' \
            || ! _peg_contains_fixed "${rel_c}" 'latest_verify_receipt.json'; then
            echo "FAIL [process-efficiency:structural] ${rel#"${repo}/"} must reuse latest_verify_receipt.json via rel_verify_receipt_valid" >&2
            failed=1
        fi
        if ! _peg_contains_word "${rel_c}" 'REL_BG_PIDS' \
            || ! _peg_contains_ere "${rel_c}" 'stage_build[[:space:]]' \
            || ! _peg_contains_ere "${rel_c}" 'stage_local_verify[[:space:]]'; then
            echo "FAIL [process-efficiency:structural] ${rel#"${repo}/"} must overlap stage_build + stage_local_verify" >&2
            failed=1
        fi
    done
    for dep in "${repo}/scripts"/deploy*.sh; do
        [[ -f "${dep}" ]] || continue
        dep_c="$(strip_sh_cmt "${dep}")"
        if ! _peg_contains_word "${dep_c}" 'dep_verify_receipt_valid' \
            || ! _peg_contains_fixed "${dep_c}" 'latest_verify_receipt.json'; then
            echo "FAIL [process-efficiency:structural] ${dep#"${repo}/"} must reuse latest_verify_receipt.json via dep_verify_receipt_valid" >&2
            failed=1
        fi
    done
    local prom="${repo}/scripts/promote_prod.sh" prom_c=""
    if [[ ! -f "${prom}" ]]; then
        echo "FAIL [process-efficiency:structural] missing ${prom}" >&2
        failed=1
    else
        prom_c="$(strip_sh_cmt "${prom}")"
        if ! _peg_contains_word "${prom_c}" 'verify_receipt_and_freshness' \
            || ! _peg_contains_fixed "${prom_c}" 'release_risk_gate.sh'; then
            echo "FAIL [process-efficiency:structural] scripts/promote_prod.sh must enforce verify_receipt_and_freshness and release_risk_gate.sh" >&2
            failed=1
        fi
    fi
    if [[ ! -f "${fv}" ]]; then
        echo "FAIL [process-efficiency:structural] missing ${fv}" >&2
        failed=1
    else
        fv_c="$(strip_sh_cmt "${fv}")"
        if [[ -f "${repo}/scripts/lib/verify_cov/fast_verify_helpers.sh" ]]; then
            fv_c+=$'\n'"$(strip_sh_cmt "${repo}/scripts/lib/verify_cov/fast_verify_helpers.sh")"
        fi
        if [[ -f "${repo}/scripts/lib/verify_cov/fast_verify_lanes.sh" ]]; then
            fv_c+=$'\n'"$(strip_sh_cmt "${repo}/scripts/lib/verify_cov/fast_verify_lanes.sh")"
        fi
        local fv_gpu_ok=0
        if _peg_contains_ere "${fv_c}" 'xargs[[:space:]].*-P[[:space:]]+"[$][{]jobs[}]"' \
            && _peg_contains_ere "${fv_c}" 'xargs[[:space:]].*-P[[:space:]]+1([^0-9]|$)' \
            && _peg_contains_word "${fv_c}" 'gpu_compile_cmd' \
            && _peg_contains_word "${fv_c}" 'gpu_run_cmd'; then
            fv_gpu_ok=1
        elif _peg_contains_ere "${fv_c}" 'xargs[[:space:]].*-P[[:space:]]+"[$][{]jobs[}]"' \
            && _peg_contains_word "${fv_c}" 'gpu_worker' \
            && _peg_contains_word "${fv_c}" 'flock'; then
            fv_gpu_ok=1
        fi
        if [[ "${fv_gpu_ok}" -ne 1 ]]; then
            echo "FAIL [process-efficiency:structural] fast_verify.sh must compile GPU tests in parallel (-P jobs) and run sequentially (-P 1 or flock)" >&2
            failed=1
        fi
        if ! _peg_contains_word "${fv_c}" 'write_verify_receipt' \
            || ! _peg_contains_fixed "${fv_c}" 'latest_verify_receipt.json'; then
            echo "FAIL [process-efficiency:structural] fast_verify.sh must write latest_verify_receipt.json" >&2
            failed=1
        fi
    fi
    if [[ ! -f "${agents}" ]]; then
        echo "FAIL [process-efficiency:structural] missing ${agents}" >&2
        failed=1
    else
        if ! _peg_contains_icase_fixed_file "${agents}" 'single-invocation' \
            || ! _peg_contains_icase_fixed_file "${agents}" 'release runner' \
            || ! _peg_contains_fixed "$(< "${agents}")" 'latest_verify_receipt.json'; then
            echo "FAIL [process-efficiency:structural] AGENTS.md must enforce single-invocation release runner + verify receipt reuse" >&2
            failed=1
        fi
        if ! _peg_contains_icase_fixed_file "${agents}" 'ZERO BLIND TRUST' \
            || ! _peg_contains_icase_fixed_file "${agents}" 'review' \
            || ! _peg_contains_icase_fixed_file "${agents}" 'diff' \
            || ! _peg_contains_icase_fixed_file "${agents}" 'send_message'; then
            echo "FAIL [process-efficiency:structural] AGENTS.md must enforce mandatory orchestrator direct diff review" >&2
            failed=1
        fi
    fi
    check_orchestrator_governance "${repo}" || failed=1
    [[ "${failed}" -eq 0 ]] || return 1
    echo "[PASS] anti-serial & orchestration structural invariants GREEN"
}

check_efficiency_invariants() {
    local repo="$1" rc=0 content="" f=""
    local fv="${repo}/scripts/fast_verify.sh"
    local cc="${repo}/scripts/check_compliance.sh"
    local fvh="${repo}/scripts/lib/verify_cov/fast_verify_helpers.sh"
    local fvl="${repo}/scripts/lib/verify_cov/fast_verify_lanes.sh"
    local clc="${repo}/scripts/check_line_coverage.sh"
    for f in "${fv}" "${cc}"; do
        [[ -f "${f}" ]] || continue
        content="$(<"${f}")"
        if _peg_contains_fixed "${content}" "systemd-run"; then
            echo "FAIL [process-efficiency:efficiency-invariants] ${f} uses systemd-run crutch" >&2
            rc=1
        fi
    done
    if [[ -d "${repo}/tools/test_runner" ]]; then
        for f in "${repo}/tools/test_runner"/*.v; do
            [[ -f "${f}" ]] || continue
            content="$(<"${f}")"
            if _peg_contains_fixed "${content}" "'--threads', '0'" || _peg_contains_fixed "${content}" "--threads 0"; then
                echo "FAIL [process-efficiency:efficiency-invariants] ${f} contains unbounded --threads 0" >&2
                rc=1
            fi
        done
    fi
    for f in "${fvh}" "${fvl}"; do
        [[ -f "${f}" ]] || continue
        content="$(<"${f}")"
        if _peg_contains_fixed "${content}" "--run-jobs 16" || _peg_contains_fixed "${content}" "gpu_run_jobs=9"; then
            echo "FAIL [process-efficiency:efficiency-invariants] ${f} hardcodes unbounded GPU run jobs (--run-jobs 16 or gpu_run_jobs=9)" >&2
            rc=1
        fi
    done
    if [[ -f "${clc}" ]]; then
        content="$(<"${clc}")"
        if _peg_contains_fixed "${content}" 'V3CACHE="${run_dir}/vcache"'; then
            echo "FAIL [process-efficiency:efficiency-invariants] scripts/check_line_coverage.sh uses ephemeral V3CACHE=\"\${run_dir}/vcache\"" >&2
            rc=1
        fi
    fi
    # Automated < 50% prod CPU ceiling gate: forbid raw unbounded nproc / -j$(nproc)
    # fan-out in Makefile and core orchestration/scan scripts.
    local -a cpu_cap_targets=(
        "Makefile"
        "scripts/fast_verify.sh"
        "scripts/check_compliance.sh"
        "scripts/check_line_coverage.sh"
        "scripts/mutation_campaign.sh"
        "scripts/lib/gate_helpers/compliance_scorecard_scan.sh"
        "scripts/lib/gate_helpers/runtime_safety_helpers.sh"
    )
    local rel_t="" full_t="" stripped_t=""
    local re_raw_nproc='(JOBS[[:space:]]*\?=[[:space:]]*\$\(shell[[:space:]]+nproc|-j\$\(nproc\)|^[[:space:]]*(jobs|vfmt_jobs|DEFAULT_JOBS)="\$\(nproc)'
    for rel_t in "${cpu_cap_targets[@]}"; do
        full_t="${repo}/${rel_t}"
        [[ -f "${full_t}" ]] || continue
        stripped_t="$(strip_sh_cmt "${full_t}")"
        if _peg_contains_ere "${stripped_t}" "${re_raw_nproc}"; then
            echo "FAIL [process-efficiency:cpu-ceiling] ${rel_t} uses raw unbounded nproc/-j\$(nproc) fan-out (must route through scripts/lib/verify_cov/cpu_budget.sh)" >&2
            rc=1
        fi
    done
    # Guard native V helpers against raw unbounded runtime.nr_cpus() fan-out.
    local -a v_cpu_targets=(
        "tools/cuda_inspect/sass.v"
        "tools/gate_scan/corpus/mmap_corpus.v"
    )
    local vt="" vf="" vcontent=""
    for vt in "${v_cpu_targets[@]}"; do
        vf="${repo}/${vt}"
        [[ -f "${vf}" ]] || continue
        vcontent="$(<"${vf}")"
        if _peg_contains_fixed "${vcontent}" "runtime.nr_cpus()"; then
            if ! _peg_contains_fixed "${vcontent}" "hard_cap" || ! _peg_contains_ere "${vcontent}" '\([a-z_]+ - 1\) / 2'; then
                echo "FAIL [process-efficiency:cpu-ceiling] ${vt} calls runtime.nr_cpus() without hard_cap=(nr-1)/2 clamping" >&2
                rc=1
            fi
        fi
    done
    # Enforce hard <= 120s --max-sec ceiling in fast_verify.sh and across repo scripts.
    if [[ -f "${fv}" ]]; then
        local fv_stripped=""
        fv_stripped="$(strip_sh_cmt "${fv}")"
        if ! _peg_contains_fixed "${fv_stripped}" "cannot exceed the hard 120s prod ceiling"; then
            echo "FAIL [process-efficiency:max-sec-cap] scripts/fast_verify.sh must fail closed on --max-sec > 120 (hard 120s prod ceiling)" >&2
            rc=1
        fi
    fi
    if [[ -d "${repo}/scripts" ]]; then
        local -a _sf_files=()
        local sf=""
        while IFS= read -r sf; do
            [[ -n "${sf}" ]] || continue
            case "${sf}" in
                *selftest*|*self_test*) continue ;;
            esac
            _sf_files+=("${sf}")
        done < <(find "${repo}/scripts" -type f -name '*.sh' | LC_ALL=C sort)
        if (( ${#_sf_files[@]} > 0 )); then
            local _scan_out="" _scan_rc=0
            _scan_out="$(awk -v pfx="${repo}/" '
                /^[[:space:]]*#/ { next }
                {
                    if (index($0, "fast_verify.sh") > 0) {
                        rest = $0
                        while (match(rest, /--max-sec[[:space:]]+[0-9]+/)) {
                            tok = substr(rest, RSTART, RLENGTH)
                            rest = substr(rest, RSTART + RLENGTH)
                            sub(/^--max-sec[[:space:]]+/, "", tok)
                            val = tok + 0
                            if (val > 120) {
                                rel = FILENAME
                                if (index(rel, pfx) == 1) rel = substr(rel, length(pfx) + 1)
                                printf "FAIL [process-efficiency:max-sec-cap] %s invokes fast_verify.sh with --max-sec %d (> 120s hard ceiling)\n", rel, val
                            }
                        }
                    }
                    rest = $0
                    while (match(rest, /FAST_VERIFY_MAX_SEC=["'"'"']?[0-9]+/)) {
                        tok = substr(rest, RSTART, RLENGTH)
                        rest = substr(rest, RSTART + RLENGTH)
                        gsub(/^FAST_VERIFY_MAX_SEC=["'"'"']?/, "", tok)
                        val = tok + 0
                        if (val > 120) {
                            rel = FILENAME
                            if (index(rel, pfx) == 1) rel = substr(rel, length(pfx) + 1)
                            printf "FAIL [process-efficiency:max-sec-cap] %s sets FAST_VERIFY_MAX_SEC=%d (> 120s hard ceiling)\n", rel, val
                        }
                    }
                }
            ' "${_sf_files[@]}")" || _scan_rc=$?
            if (( _scan_rc != 0 )); then
                echo "FAIL [process-efficiency:max-sec-cap] awk scan failed (rc=${_scan_rc})" >&2
                rc=1
            elif [[ -n "${_scan_out}" ]]; then
                printf '%s\n' "${_scan_out}" >&2
                rc=1
            fi
        fi
    fi
    if (( rc == 0 )); then
        echo "[PASS] efficiency invariants GREEN"
    fi
    return "${rc}"
}

run_gate() {
    local repo="$1" log_path="$2" fail_over="$3" reg_mode="$4"
    shift 4
    local req_scripts=("$@") lib_path="${repo}/scripts/lib/verify_cov/process_bench.sh" rc=0
    check_bench_lib "${lib_path}" || rc=1
    if (( ${#req_scripts[@]} > 0 )); then
        check_instrumentation "${repo}" "${req_scripts[@]}" || rc=1
    else
        check_instrumentation "${repo}" "${DEFAULT_SCRIPTS[@]}" || rc=1
    fi
    check_structural_efficiency "${repo}" || rc=1
    check_efficiency_invariants "${repo}" || rc=1
    local clf_rc=0
    if check_log_file "${log_path}" "${lib_path}" "${fail_over}" "${reg_mode}"; then
        clf_rc=0
    else
        clf_rc=$?
    fi
    if (( clf_rc == 2 )); then
        rc=2
    elif (( clf_rc != 0 )); then
        rc=1
    fi
    local baseline_path="" baseline_rc=0 baseline_explicit=0
    baseline_path="$(baseline_descriptor_path "${repo}")"
    if (( BASELINE_OVERRIDE_SET == 1 )); then baseline_explicit=1; fi
    check_perf_baseline "${repo}" "${log_path}" "${baseline_path}" "${baseline_explicit}" || baseline_rc=$?
    if (( baseline_rc == 2 )); then
        rc=2
    elif (( baseline_rc != 0 )); then
        rc=1
    fi
    return "${rc}"
}

populate_structural_fixture() {
    local dir="$1"
    mkdir -p "${dir}/scripts"
    cat > "${dir}/scripts/release.sh" <<'EOF'
#!/usr/bin/env bash
rel_verify_receipt_valid() { echo latest_verify_receipt.json; }
REL_BG_PIDS=()
stage_build() { :; }
stage_local_verify() { rel_verify_receipt_valid; }
stage_build "." &
stage_local_verify "." &
EOF
    cat > "${dir}/scripts/deploy.sh" <<'EOF'
#!/usr/bin/env bash
dep_verify_receipt_valid() { echo latest_verify_receipt.json; }
EOF
    cat > "${dir}/scripts/promote_prod.sh" <<'EOF'
#!/usr/bin/env bash
verify_receipt_and_freshness() { :; }
risk_gate="scripts/gates/release_integrity/release_risk_gate.sh"
verify_receipt_and_freshness "."
bash "${risk_gate}" --repo "."
EOF
    cat > "${dir}/scripts/fast_verify.sh" <<'EOF'
#!/usr/bin/env bash
echo "FAIL: --max-sec cannot exceed the hard 120s prod ceiling" >&2
write_verify_receipt() { echo latest_verify_receipt.json; }
gpu_compile_cmd=':'
gpu_run_cmd=':'
xargs -0 -r -P "${jobs}" -n 1 bash -c "${gpu_compile_cmd}"
xargs -0 -r -P 1 -n 1 bash -c "${gpu_run_cmd}"
EOF
    cat > "${dir}/scripts/check_compliance.sh" <<'EOF'
#!/usr/bin/env bash
sib_specs=(
    "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
)
printf '%s\n' "${sib_specs[@]}" >/dev/null
EOF
    mkdir -p "${dir}/scripts/lib/verify_cov" "${dir}/scripts/lib/gate_helpers" "${dir}/scripts/gates/release_integrity" "${dir}/tools/test_runner" "${dir}/.agents/rules"
    printf 'gpu_run_jobs=2\n' > "${dir}/scripts/lib/verify_cov/fast_verify_helpers.sh"
    printf 'V3CACHE="${v_vcache}"\n' > "${dir}/scripts/check_line_coverage.sh"
    printf 'fn ok() {}\n' > "${dir}/tools/test_runner/main.v"
    rm -f "${dir}/.agents/hooks.json" \
        "${dir}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh" \
        "${dir}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    cat > "${dir}/.agents/hooks.json" <<'EOF'
{
  "orchestrator-readonly": {
    "enabled": true,
    "PreToolUse": [
      {
        "matcher": "write_file|edit_file|replace_file_content|multi_replace_file_content",
        "hooks": [{"type": "command", "command": "../scripts/gates/release_integrity/orchestrator_readonly_hook.sh", "timeout": 5}]
      },
      {
        "matcher": "run_command",
        "hooks": [{"type": "command", "command": "../scripts/gates/release_integrity/orchestrator_readonly_hook.sh", "timeout": 5}]
      }
    ]
  }
}
EOF
    cat > "${dir}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    cat > "${dir}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    chmod +x "${dir}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh" \
        "${dir}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    cat > "${dir}/AGENTS.md" <<'EOF'
- Rule 20: IMMEDIATE OVERLAPPED PER-LANE VALIDATION — review and validate each lane immediately as it finishes while sibling parallel lanes run.
- Rule 24: single-invocation release runner overlapping build + verify, reusing latest_verify_receipt.json.
- Rule 34: ZERO BLIND TRUST — orchestrator directly reviews every subagent diff and calls send_message for fixes. STRICT ORCHESTRATOR READ-ONLY (P0) via .agents/hooks.json + orchestrator_readonly_hook.sh + orchestrator_readonly_gate.sh.
EOF
    cat > "${dir}/.agents/rules/orchestrator-review.md" <<'EOF'
- IMMEDIATE OVERLAPPED PER-LANE VALIDATION: review and validate each lane immediately as it finishes while sibling parallel lanes run.
- STRICT ORCHESTRATOR READ-ONLY (P0): enforced by .agents/hooks.json + orchestrator_readonly_hook.sh + orchestrator_readonly_gate.sh.
EOF
}

# shellcheck source=../../lib/verify_cov/process_efficiency_selftest.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/process_efficiency_selftest.sh"

check_stage_max_budgets() {
    local log_path="$1"
    (( ${#STAGE_MAX_SPECS[@]} > 0 )) || return 0
    [[ -f "${log_path}" ]] || { echo "FAIL [stage-max-ms] missing benchmark log: ${log_path}" >&2; return 1; }
    local spec="" lhs="" cap="" proc="" metric="" measured=""
    local fail=0
    for spec in "${STAGE_MAX_SPECS[@]}"; do
        lhs="${spec%%=*}"
        cap="${spec#*=}"
        proc="${lhs%%:*}"
        metric="${lhs#*:}"
        if [[ "${metric}" == "total" ]]; then
            lhs="${proc}:total_ms"
            metric="total_ms"
        fi
        if [[ -n "${_PEG_STAGE_OVERRIDES[${lhs}]+x}" ]]; then
            measured="${_PEG_STAGE_OVERRIDES[${lhs}]}"
        elif [[ "${metric}" == "total_ms" ]]; then
            measured="$(jq -rs --arg p "${proc}" '[.[] | select(.process == $p and (.verdict == "GREEN" or .verdict == "ok")) | .total_ms] | last // empty' "${log_path}")"
        else
            local skey="${metric#stage.}"
            measured="$(jq -rs --arg p "${proc}" --arg s "${skey}" '[.[] | select(.process == $p and (.verdict == "GREEN" or .verdict == "ok") and (.stages | type == "object") and (.stages[$s] | type == "object")) | .stages[$s].ms] | last // empty' "${log_path}")"
        fi
        if [[ -z "${measured}" || ! "${measured}" =~ ^[0-9]+$ ]]; then
            echo "FAIL [stage-max-ms] missing passing measurement for ${lhs} in ${log_path}" >&2
            fail=1
        elif (( measured > cap )); then
            echo "FAIL [stage-max-ms] ${lhs} measured=${measured}ms > hard cap ${cap}ms" >&2
            fail=1
        else
            echo "PASS [stage-max-ms] ${lhs} measured=${measured}ms <= ${cap}ms"
        fi
    done
    return "${fail}"
}

check_unannotated_spawns() {
    local root="$1"
    local dir="${root}/tools/test_runner"
    [[ -d "${dir}" ]] || return 0
    local -a v_files=()
    mapfile -d '' -t v_files < <(find "${dir}" -type f -name '*.v' ! -name '*_test.v' -print0 | LC_ALL=C sort -z)
    if (( ${#v_files[@]} == 0 )); then
        echo "PASS [check-spawns] 0 non-test .v files in tools/test_runner/"
        return 0
    fi
    local hits="" arc=0
    set +e
    hits="$(awk '
        FNR == 1 { prev = "" }
        $0 !~ /^[[:space:]]*\/\// && $0 ~ /os\.exec(ute)?\(/ {
            if ($0 !~ /\/\/[[:space:]]*allow-spawn:/ && prev !~ /\/\/[[:space:]]*allow-spawn:/) {
                printf "%s:%d:%s\n", FILENAME, FNR, $0
                found = 1
            }
        }
        { prev = $0 }
        END { exit(found ? 0 : 1) }
    ' "${v_files[@]}")"
    arc=$?
    set -e
    if [[ "${arc}" -eq 0 && -n "${hits}" ]]; then
        echo "FAIL [check-spawns] unannotated subprocess spawn(s) (add '// allow-spawn: <reason>'):" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    elif [[ "${arc}" -ge 2 ]]; then
        echo "FAIL [check-spawns] awk error rc=${arc}" >&2
        return 1
    fi
    echo "PASS [check-spawns] 0 unannotated os.exec/os.execute calls in tools/test_runner/"
    return 0
}

parse_args "$@"

if (( SELF_TEST == 1 )); then
    run_self_test
    _peg_st_tmp="$(mktemp -d "${TMPDIR:-/tmp}/es_peg_fvmax.XXXXXX")"
    trap 'rm -rf "${_PEG_SELF_TEST_TMP:-}" "${_peg_st_tmp:-}"' EXIT
    populate_structural_fixture "${_peg_st_tmp}"
    _peg_ok_val="120"
    _peg_bad_val="121"
    _peg_var="FAST_VERIFY_MAX_SEC"
    _peg_flag="--max-sec"
    printf '%s=%s bash scripts/fast_verify.sh --changed\n' "${_peg_var}" "${_peg_ok_val}" > "${_peg_st_tmp}/scripts/ok_env.sh"
    if ! check_efficiency_invariants "${_peg_st_tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [fast-verify-max-sec-env-pos]: ${_peg_var}=${_peg_ok_val} rejected" >&2
        exit 1
    fi
    printf '%s=%s cmd; %s=%s cmd\n' "${_peg_var}" "${_peg_ok_val}" "${_peg_var}" "${_peg_bad_val}" > "${_peg_st_tmp}/scripts/bad_env.sh"
    _peg_env_out=""
    _peg_env_rc=0
    if _peg_env_out="$(check_efficiency_invariants "${_peg_st_tmp}" 2>&1)"; then
        _peg_env_rc=0
    else
        _peg_env_rc=$?
    fi
    if (( _peg_env_rc == 0 )) || [[ "${_peg_env_out}" != *"${_peg_var}=${_peg_bad_val}"* ]]; then
        echo "SELF-TEST FAIL [fast-verify-max-sec-env-sab]: multi-token ${_peg_var}=${_peg_bad_val} did not fail RED (rc=${_peg_env_rc}): ${_peg_env_out}" >&2
        exit 1
    fi
    rm -f "${_peg_st_tmp}/scripts/bad_env.sh"
    printf 'bash scripts/fast_verify.sh %s %s; bash scripts/fast_verify.sh %s %s\n' "${_peg_flag}" "${_peg_ok_val}" "${_peg_flag}" "${_peg_bad_val}" > "${_peg_st_tmp}/scripts/bad_arg.sh"
    _peg_arg_out=""
    _peg_arg_rc=0
    if _peg_arg_out="$(check_efficiency_invariants "${_peg_st_tmp}" 2>&1)"; then
        _peg_arg_rc=0
    else
        _peg_arg_rc=$?
    fi
    if (( _peg_arg_rc == 0 )) || [[ "${_peg_arg_out}" != *"${_peg_flag} ${_peg_bad_val}"* ]]; then
        echo "SELF-TEST FAIL [max-sec-multi-token-sab]: multi-token ${_peg_flag} ${_peg_bad_val} did not fail RED (rc=${_peg_arg_rc}): ${_peg_arg_out}" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [fast-verify-max-sec-env-and-multi-token]: ${_peg_var}/${_peg_flag} multi-token same-line 120+121 -> RED"

    # Positive + sabotage proofs for check_orchestrator_governance
    _peg_gov_tmp="$(mktemp -d "${TMPDIR:-/tmp}/es_peg_gov.XXXXXX")"
    trap 'rm -rf "${_PEG_SELF_TEST_TMP:-}" "${_peg_st_tmp:-}" "${_peg_gov_tmp:-}"' EXIT
    populate_structural_fixture "${_peg_gov_tmp}"
    if ! check_orchestrator_governance "${_peg_gov_tmp}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [governance-pos]: clean governance fixture rejected" >&2
        exit 1
    fi
    _peg_gov_expect_red() {
        local label="$1" expected="$2" out="" rc=0
        if out="$(check_orchestrator_governance "${_peg_gov_tmp}" 2>&1)"; then
            rc=0
        else
            rc=$?
        fi
        if (( rc == 0 )) || [[ "${out}" != *"${expected}"* ]]; then
            echo "SELF-TEST FAIL [${label}]: expected RED containing '${expected}' (rc=${rc}): ${out}" >&2
            exit 1
        fi
        populate_structural_fixture "${_peg_gov_tmp}"
    }

    # Sabotage 1-4: policy docs missing overlapped validation or orchestrator read-only rules
    _peg_delete_lines_fixed "${_peg_gov_tmp}/AGENTS.md" 'OVERLAPPED PER-LANE VALIDATION'
    _peg_gov_expect_red "governance-sab-1" "AGENTS.md must enforce immediate overlapped per-lane validation"
    _peg_replace_all_fixed "${_peg_gov_tmp}/AGENTS.md" 'ORCHESTRATOR READ-ONLY' 'RELAXED'
    _peg_gov_expect_red "governance-sab-2" "AGENTS.md must enforce strict orchestrator read-only discipline"
    _peg_delete_lines_fixed "${_peg_gov_tmp}/.agents/rules/orchestrator-review.md" 'OVERLAPPED PER-LANE VALIDATION'
    _peg_gov_expect_red "governance-sab-3" "orchestrator-review.md must enforce immediate overlapped per-lane validation"
    _peg_delete_lines_fixed "${_peg_gov_tmp}/.agents/rules/orchestrator-review.md" 'ORCHESTRATOR READ-ONLY'
    _peg_gov_expect_red "governance-sab-4" "orchestrator-review.md must enforce strict orchestrator read-only discipline"

    # Sabotage 5-8: .agents/hooks.json missing, disabled, narrowed matcher, or /bin/true command
    rm -f "${_peg_gov_tmp}/.agents/hooks.json"
    _peg_gov_expect_red "governance-sab-5" "missing, empty, or unreadable .agents/hooks.json"
    _peg_replace_all_fixed "${_peg_gov_tmp}/.agents/hooks.json" '"enabled": true' '"enabled": false'
    _peg_gov_expect_red "governance-sab-6" "must enable orchestrator-readonly PreToolUse for all 5 tools"
    _peg_replace_all_fixed "${_peg_gov_tmp}/.agents/hooks.json" '"run_command"' '"other_tool"'
    _peg_gov_expect_red "governance-sab-7" "must enable orchestrator-readonly PreToolUse for all 5 tools"
    _peg_replace_all_fixed "${_peg_gov_tmp}/.agents/hooks.json" '../scripts/gates/release_integrity/orchestrator_readonly_hook.sh' '/bin/true'
    _peg_gov_expect_red "governance-sab-8" "command '/bin/true' resolves to"

    # Sabotage 9-13: hook/gate scripts missing, symlinked, or non-executable
    rm -f "${_peg_gov_tmp}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    _peg_gov_expect_red "governance-sab-9" "missing or empty scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    rm -f "${_peg_gov_tmp}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    ln -s "/bin/true" "${_peg_gov_tmp}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    _peg_gov_expect_red "governance-sab-10" "orchestrator_readonly_hook.sh must not be a symlink"
    chmod -x "${_peg_gov_tmp}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    _peg_gov_expect_red "governance-sab-11" "orchestrator_readonly_hook.sh must be executable"
    rm -f "${_peg_gov_tmp}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    _peg_gov_expect_red "governance-sab-12" "missing or empty scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    chmod -x "${_peg_gov_tmp}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    _peg_gov_expect_red "governance-sab-13" "orchestrator_readonly_gate.sh must be executable"

    # Sabotage 14-16: check_compliance.sh commented out, trailing # comment, or dead echo string
    printf '#!/usr/bin/env bash\n# "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"\necho "ok"\n' > "${_peg_gov_tmp}/scripts/check_compliance.sh"
    _peg_gov_expect_red "governance-sab-14" "scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution"
    printf '#!/usr/bin/env bash\necho "ok" # "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"\n' > "${_peg_gov_tmp}/scripts/check_compliance.sh"
    _peg_gov_expect_red "governance-sab-15" "scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution"
    printf '#!/usr/bin/env bash\necho "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"\n' > "${_peg_gov_tmp}/scripts/check_compliance.sh"
    _peg_gov_expect_red "governance-sab-16" "scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution"

    echo "SELF-TEST PASS [orchestrator-governance]: 1 GREEN + 16 RED sabotage arms verified"
    exit 0
fi

if [[ -z "${LOG_PATH}" ]]; then
    LOG_PATH="${REPO_ROOT}/build/process_benchmarks.jsonl"
else
    LOG_PATH="$(resolve_path "${REPO_ROOT}" "${LOG_PATH}")"
fi

if (( SAVE_BASELINE == 1 )); then
    BASELINE_PATH="$(baseline_descriptor_path "${REPO_ROOT}")"
    save_rc=0
    if save_perf_baseline "${LOG_PATH}" "${BASELINE_PATH}"; then
        save_rc=0
    else
        save_rc=$?
    fi
    if (( save_rc == 0 )); then
        echo "VERDICT: GREEN (perf baseline descriptor refreshed)"
        exit 0
    fi
    echo "VERDICT: RED (perf baseline refresh failed rc=${save_rc})" >&2
    exit "${save_rc}"
fi

peg_cache_hash=""
if [[ -d "${REPO_ROOT}" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_files >/dev/null 2>&1; then
    peg_root_abs="$(cd "${REPO_ROOT}" && pwd)"
    peg_bl_path="$(baseline_descriptor_path "${peg_root_abs}")"
    peg_scripts=("${DEFAULT_SCRIPTS[@]}")
    if (( ${#REQUIRE_LIST[@]} > 0 )); then
        peg_scripts=("${REQUIRE_LIST[@]}")
    fi
    peg_ov_str=""
    _ovk=""
    if (( ${#_PEG_STAGE_OVERRIDES[@]} > 0 )); then
        while IFS= read -r _ovk; do
            [[ -n "${_ovk}" ]] && peg_ov_str+="${_ovk}=${_PEG_STAGE_OVERRIDES[${_ovk}]};"
        done < <(printf '%s\n' "${!_PEG_STAGE_OVERRIDES[@]}" | LC_ALL=C sort)
    fi
    if (( ${#STAGE_MAX_SPECS[@]} > 0 )) || (( CHECK_SPAWNS == 1 )); then
        _sm_rc=0
        if (( ${#STAGE_MAX_SPECS[@]} > 0 )); then
            check_stage_max_budgets "${LOG_PATH}" || _sm_rc=1
        fi
        if (( CHECK_SPAWNS == 1 )); then
            check_unannotated_spawns "${REPO_ROOT}" || _sm_rc=1
        fi
        if (( _sm_rc != 0 )); then
            echo "VERDICT: RED (process efficiency gate budget/spawn check failed)" >&2
            exit 1
        fi
    fi
    peg_key_extra="peg:fob=${FAIL_ON_OVER_BUDGET}:cr=${CHECK_REGRESSIONS}:bo=${BASELINE_OVERRIDE_SET}:ov=${peg_ov_str}:sm=${STAGE_MAX_SPECS[*]}:cs=${CHECK_SPAWNS}:${peg_bl_path}:${peg_scripts[*]}"
    peg_core_hash="$(gate_cache_hash_files "${peg_root_abs}" \
        "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" \
        "${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/process_efficiency_lib.sh" \
        "${DEFAULT_REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" \
        "scripts/lib/verify_cov/process_bench.sh" \
        "${peg_bl_path}" \
        "${LOG_PATH}" \
        "${peg_scripts[@]}")" || peg_core_hash=""
    _peg_meta_salt="peg_inspected_v3"
    _mf=""
    _mf_abs=""
    _mf_stat=""
    for _mf in \
        ".agents/hooks.json" \
        "scripts/gates/release_integrity/orchestrator_readonly_hook.sh" \
        "scripts/gates/release_integrity/orchestrator_readonly_gate.sh"; do
        _mf_abs="${peg_root_abs}/${_mf}"
        if [[ -L "${_mf_abs}" ]]; then
            _peg_meta_salt+=":${_mf}=L"
        elif [[ -e "${_mf_abs}" ]]; then
            _mf_stat="$(stat -c '%F:%a' "${_mf_abs}" 2>/dev/null)" || _mf_stat="err"
            _peg_meta_salt+=":${_mf}=${_mf_stat}"
        else
            _peg_meta_salt+=":${_mf}=missing"
        fi
    done
    peg_inspected_hash="$(
        (
            cd "${peg_root_abs}"
            for _pf in \
                Makefile AGENTS.md .agents/rules/orchestrator-review.md .agents/hooks.json \
                tools/cuda_inspect/sass.v tools/gate_scan/corpus/mmap_corpus.v \
                scripts/fast_verify.sh scripts/check_compliance.sh scripts/check_line_coverage.sh \
                scripts/mutation_campaign.sh scripts/promote_prod.sh \
                scripts/lib/verify_cov/fast_verify_helpers.sh scripts/lib/verify_cov/fast_verify_lanes.sh \
                scripts/lib/gate_helpers/compliance_scorecard_scan.sh scripts/lib/gate_helpers/runtime_safety_helpers.sh; do
                [[ -f "${_pf}" ]] && printf '%s\0' "${_pf}"
            done
            for _pf in scripts/release*.sh scripts/deploy*.sh tools/test_runner/*.v; do
                [[ -f "${_pf}" ]] && printf '%s\0' "${_pf}"
            done
            if [[ -d scripts ]]; then
                find scripts -type f -name '*.sh' ! -name '*selftest*' ! -name '*self_test*' -print0
            fi
        ) | gate_cache_hash_nul_stdin "${peg_root_abs}" "${_peg_meta_salt}"
    )" || peg_inspected_hash=""
    peg_cache_hash=""
    if [[ -n "${peg_core_hash}" && -n "${peg_inspected_hash}" ]]; then
        peg_cache_hash="$(printf '%s:%s:%s\n' "${peg_key_extra}" "${peg_core_hash}" "${peg_inspected_hash}" | sha256sum)" || peg_cache_hash=""
        peg_cache_hash="${peg_cache_hash%% *}"
    fi
    if [[ -n "${peg_cache_hash}" ]] && gate_cache_try_hit "${peg_root_abs}" "process_efficiency_gate" "${peg_cache_hash}"; then
        exit 0
    fi
fi

peg_out="$(mktemp "${TMPDIR:-/tmp}/es_peg_out.XXXXXX")"
gate_rc=0
if (( ${#REQUIRE_LIST[@]} > 0 )); then
    if run_gate "${REPO_ROOT}" "${LOG_PATH}" "${FAIL_ON_OVER_BUDGET}" "${CHECK_REGRESSIONS}" "${REQUIRE_LIST[@]}" > "${peg_out}"; then
        gate_rc=0
    else
        gate_rc=$?
    fi
else
    if run_gate "${REPO_ROOT}" "${LOG_PATH}" "${FAIL_ON_OVER_BUDGET}" "${CHECK_REGRESSIONS}" > "${peg_out}"; then
        gate_rc=0
    else
        gate_rc=$?
    fi
fi
cat "${peg_out}"
if (( gate_rc == 2 )); then
    rm -f "${peg_out}"
    echo "VERDICT: RED (process efficiency gate: usage or missing baseline evidence)" >&2
    exit 2
fi
if (( gate_rc != 0 )); then
    rm -f "${peg_out}"
    echo "VERDICT: RED (process efficiency gate failed)" >&2
    exit 1
fi
echo "VERDICT: GREEN (process efficiency gate passed)" >> "${peg_out}"
echo "VERDICT: GREEN (process efficiency gate passed)"
if [[ -n "${peg_cache_hash}" ]]; then
    gate_cache_store "${peg_root_abs}" "process_efficiency_gate" "${peg_cache_hash}" "${peg_out}"
fi
rm -f "${peg_out}"
