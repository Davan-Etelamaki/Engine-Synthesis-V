#!/usr/bin/env bash
# process_efficiency_gate.sh — Enforces Three Ways process self-benchmark instrumentation,
# extended JSONL schema integrity, and stage-budget visibility via scripts/lib/process_bench.sh.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]]; then
    # shellcheck source=../lib/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh"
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

usage() {
    printf '%s\n' \
        "Usage: process_efficiency_gate.sh [options]" \
        "  --repo <path>                      Repository root (default: auto-detected)" \
        "  --log <path>                       JSONL benchmark log (default: <repo>/build/process_benchmarks.jsonl)" \
        "  --require-instrumented <script...> Require listed scripts to source process_bench.sh" \
        "  --enforce-wired                    Compatibility alias (strict wiring is always ON)" \
        "  --fail-on-over-budget              Fail RED on GREEN/ok runs with over_budget == true" \
        "  --check-regressions                Fail RED if latest GREEN/ok run > 1.25x rolling median (>=3 runs)" \
        "  --baseline <path>                  Alternate perf baseline descriptor (default: <repo>/scripts/gates/perf_baseline.json)" \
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
        printf '%s\n' "${repo}/scripts/gates/perf_baseline.json"
    fi
}

# shellcheck source=../lib/process_efficiency_lib.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/process_efficiency_lib.sh"


check_perf_baseline() {
    local repo="$1" log_path="$2" baseline_path="$3" explicit="$4"
    if [[ ! -f "${baseline_path}" ]]; then
        if (( explicit == 1 )); then
            echo "FAIL [process-efficiency:baseline-missing] baseline descriptor missing: ${baseline_path}" >&2
            return 2
        fi
        echo "[INFO] perf baseline descriptor absent (${baseline_path}); no processes opted in"
        return 0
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
    over_out="$(jq -r '
        select((.verdict == "GREEN" or .verdict == "ok") and .over_budget == true)
        | (if (.slowest_pct | type) == "number" then .slowest_pct
           elif (.slowest_ms | type) == "number" and .total_ms > 0 then ((.slowest_ms * 1000.0 / .total_ms) | round / 10.0)
           else 0 end) as $pct
        | [.process, .verdict, .total_ms, .budget_ms, .slowest_stage, $pct] | @tsv
    ' "${log_path}")" || return 1

    if [[ -z "${over_out}" ]]; then
        echo "[PASS] no over-budget GREEN/ok runs in ${log_path}"
        return 0
    fi

    local proc verdict total_ms budget_ms slowest_stage slowest_pct over_count=0
    while IFS=$'\t' read -r proc verdict total_ms budget_ms slowest_stage slowest_pct; do
        [[ -n "${proc}" ]] || continue
        over_count=$((over_count + 1))
        if (( fail_mode == 1 )); then
            printf 'FAIL [process-efficiency:over-budget] process=%s verdict=%s total_ms=%s budget_ms=%s slowest_stage=%s slowest_pct=%s%%\n' \
                "${proc}" "${verdict}" "${total_ms}" "${budget_ms}" "${slowest_stage}" "${slowest_pct}" >&2
        else
            printf 'WARN [process-efficiency:over-budget] process=%s verdict=%s total_ms=%s budget_ms=%s slowest_stage=%s slowest_pct=%s%%\n' \
                "${proc}" "${verdict}" "${total_ms}" "${budget_ms}" "${slowest_stage}" "${slowest_pct}"
        fi
    done <<< "${over_out}"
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
    check_over_budget_rows "${log_path}" "${fail_mode}" || return 1
    if (( reg_mode == 1 )); then
        check_latency_regressions "${log_path}" || return 1
    fi
    _peg_stat_check_log "${log_path}" "${reg_mode}" 25.0 || return 1
    if [[ -f "${lib_path}" ]]; then
        bash "${lib_path}" --summary "${log_path}" || return 1
    fi
}

strip_sh_cmt() {
    local file="$1" line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        if [[ "${line}" =~ ^[[:blank:]]*# ]]; then
            continue
        fi
        printf '%s\n' "${line}"
    done < "${file}"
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
        if [[ -f "${repo}/scripts/lib/fast_verify_helpers.sh" ]]; then
            fv_c+=$'\n'"$(strip_sh_cmt "${repo}/scripts/lib/fast_verify_helpers.sh")"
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
    [[ "${failed}" -eq 0 ]] || return 1
    echo "[PASS] anti-serial & orchestration structural invariants GREEN"
}

run_gate() {
    local repo="$1" log_path="$2" fail_over="$3" reg_mode="$4"
    shift 4
    local req_scripts=("$@") lib_path="${repo}/scripts/lib/process_bench.sh" rc=0
    check_bench_lib "${lib_path}" || rc=1
    if (( ${#req_scripts[@]} > 0 )); then
        check_instrumentation "${repo}" "${req_scripts[@]}" || rc=1
    else
        check_instrumentation "${repo}" "${DEFAULT_SCRIPTS[@]}" || rc=1
    fi
    check_structural_efficiency "${repo}" || rc=1
    check_log_file "${log_path}" "${lib_path}" "${fail_over}" "${reg_mode}" || rc=1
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
risk_gate="scripts/gates/release_risk_gate.sh"
verify_receipt_and_freshness "."
bash "${risk_gate}" --repo "."
EOF
    cat > "${dir}/scripts/fast_verify.sh" <<'EOF'
#!/usr/bin/env bash
write_verify_receipt() { echo latest_verify_receipt.json; }
gpu_compile_cmd=':'
gpu_run_cmd=':'
xargs -0 -r -P "${jobs}" -n 1 bash -c "${gpu_compile_cmd}"
xargs -0 -r -P 1 -n 1 bash -c "${gpu_run_cmd}"
EOF
    cat > "${dir}/AGENTS.md" <<'EOF'
- Rule 24: single-invocation release runner overlapping build + verify, reusing latest_verify_receipt.json.
- Rule 34: ZERO BLIND TRUST — orchestrator directly reviews every subagent diff and calls send_message for fixes.
EOF
}

run_self_test() {
    export ESV_PROCESS_BENCH_DISABLE=1
    _PEG_SELF_TEST_TMP="$(mktemp -d)"
    trap 'rm -rf "${_PEG_SELF_TEST_TMP}"' EXIT
    local tmp_dir="${_PEG_SELF_TEST_TMP}" lib_src="${DEFAULT_REPO_ROOT}/scripts/lib/process_bench.sh"
    mkdir -p "${tmp_dir}/scripts/lib"
    cp "${lib_src}" "${tmp_dir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${tmp_dir}"

    cat > "${tmp_dir}/scripts/instrumented.sh" <<'EOF'
#!/usr/bin/env bash
source "$(dirname "$0")/lib/process_bench.sh"
echo "ok"
EOF
    cat > "${tmp_dir}/scripts/uninstrumented.sh" <<'EOF'
#!/usr/bin/env bash
echo "no bench"
EOF
    cat > "${tmp_dir}/good.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:00:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4200,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2100,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"unit_tests":{"ms":2100,"status":"ok"},"lint":{"ms":900,"status":"ok"}}}
EOF
    cat > "${tmp_dir}/bad_schema.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:00:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4200,"budget_ms":120000,"over_budget":false,"skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"lint":{"ms":900,"status":"ok"}}}
EOF
    cat > "${tmp_dir}/bad_extended.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:00:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4200,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2100,"slowest_pct":50.0,"git_sha":"abcdef012345","stages":{"unit_tests":{"ms":2100,"status":"ok"}}}
EOF
    cat > "${tmp_dir}/over_budget.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:05:00Z","process":"fast_verify","verdict":"GREEN","total_ms":150000,"budget_ms":120000,"over_budget":true,"slowest_stage":"cuda_link","slowest_ms":105000,"slowest_pct":70.0,"git_sha":"abcdef012345","skipped_stages":["plateau"],"blocked_stages":[],"defect_origin":"","retry_count":1,"stages":{"cuda_link":{"ms":105000,"status":"ok"},"lint":{"ms":900,"status":"ok"}}}
EOF

    cat > "${tmp_dir}/regression.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:00:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4000,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2000,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
{"ts_utc":"2026-12-20T12:01:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4000,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2000,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
{"ts_utc":"2026-12-20T12:02:00Z","process":"fast_verify","verdict":"GREEN","total_ms":6000,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":3500,"slowest_pct":58.3,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
EOF
    cat > "${tmp_dir}/no_regression.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:00:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4000,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2000,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
{"ts_utc":"2026-12-20T12:01:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4000,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2000,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
{"ts_utc":"2026-12-20T12:02:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4800,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2200,"slowest_pct":45.8,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
EOF

    run_gate "${tmp_dir}" "${tmp_dir}/good.jsonl" 1 1 "scripts/instrumented.sh" >/dev/null
    run_gate "${tmp_dir}" "${tmp_dir}/no_regression.jsonl" 1 1 "scripts/instrumented.sh" >/dev/null
    echo "PASS [pos-1]: valid extended JSONL under budget + non-regressing + instrumented script passes GREEN"

    local out=""
    if out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/bad_schema.jsonl" 1 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-1]: missing slowest_stage unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"slowest_stage"* ]] || { echo "SELF-TEST FAIL [sabotage-1]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-1]: missing slowest_stage fails RED"

    if out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/bad_extended.jsonl" 1 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-2]: missing extended fields unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"skipped_stages"* ]] || { echo "SELF-TEST FAIL [sabotage-2]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-2]: missing extended field fails RED"

    if out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/over_budget.jsonl" 1 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-3]: over-budget GREEN run unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"cuda_link"* && "${out}" == *"70"* ]] || { echo "SELF-TEST FAIL [sabotage-3]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-3]: --fail-on-over-budget fails RED with bottleneck stage named"

    if out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/good.jsonl" 0 0 "scripts/uninstrumented.sh" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-4]: uninstrumented script unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"uninstrumented.sh"* ]] || { echo "SELF-TEST FAIL [sabotage-4]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-4]: --require-instrumented fails RED on uninstrumented script"

    if out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/good.jsonl" 0 0 ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-5]: default strict wiring check unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"check_compliance.sh"* ]] || { echo "SELF-TEST FAIL [sabotage-5]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-5]: default mode strictly enforces core scripts"

    if out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/regression.jsonl" 0 1 "scripts/instrumented.sh" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-6]: regressed GREEN run unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"process-efficiency:regression"* && "${out}" == *"unit_tests"* ]] || { echo "SELF-TEST FAIL [sabotage-6]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-6]: --check-regressions fails RED on >1.25x rolling median"

    local sdir=""
    sdir="${tmp_dir}/sab_release_serial"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/scripts/release.sh" 'REL_BG_PIDS'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-7]: release.sh without overlap passed" >&2; return 1
    fi
    [[ "${out}" == *"release.sh must overlap"* ]] || { echo "SELF-TEST FAIL [sabotage-7]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-7]: release.sh without overlap fails RED"

    sdir="${tmp_dir}/sab_deploy_no_receipt"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/scripts/deploy.sh" 'dep_verify_receipt_valid'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-8]: deploy.sh without receipt reuse passed" >&2; return 1
    fi
    [[ "${out}" == *"deploy.sh must reuse"* ]] || { echo "SELF-TEST FAIL [sabotage-8]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-8]: deploy.sh without verify receipt reuse fails RED"

    sdir="${tmp_dir}/sab_fv_serial_gpu"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_replace_all_fixed "${sdir}/scripts/fast_verify.sh" 'gpu_compile_cmd' 'serial_gpu_cmd'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-9]: fast_verify.sh without parallel GPU compile passed" >&2; return 1
    fi
    [[ "${out}" == *"compile GPU tests in parallel"* ]] || { echo "SELF-TEST FAIL [sabotage-9]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-9]: fast_verify.sh without parallel GPU compile fails RED"

    sdir="${tmp_dir}/sab_agents_no_policy"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/AGENTS.md" 'single-invocation'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-10]: AGENTS.md without single-invocation policy passed" >&2; return 1
    fi
    [[ "${out}" == *"single-invocation"* ]] || { echo "SELF-TEST FAIL [sabotage-10]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-10]: AGENTS.md without single-invocation policy fails RED"

    sdir="${tmp_dir}/sab_promote_no_risk_gate"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/scripts/promote_prod.sh" 'release_risk_gate.sh'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-11]: promote_prod.sh without release_risk_gate.sh passed" >&2; return 1
    fi
    [[ "${out}" == *"promote_prod.sh must enforce"* ]] || { echo "SELF-TEST FAIL [sabotage-11]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-11]: promote_prod.sh without release_risk_gate.sh fails RED"

    _peg_selftest_row() {
        local file="$1" verdict="$2" total="$3" stage_ms="$4" status="$5"
        printf '{"ts_utc":"2026-12-20T12:00:00Z","process":"fast_verify","verdict":"%s","total_ms":%s,"budget_ms":120000,"over_budget":false,"slowest_stage":"tests","slowest_ms":%s,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"tests":{"ms":%s,"status":"%s"}}}\n' \
            "${verdict}" "${total}" "${stage_ms}" "${stage_ms}" "${status}" >> "${file}"
    }
    _peg_selftest_desc() {
        local file="$1" rel="$2" floor_ms="$3"
        printf '{\n  "schema": "esv-process-efficiency-baseline",\n  "schema_version": 1,\n  "min_baseline_samples": 3,\n  "window": 20,\n  "processes": {\n    "fast_verify": {\n      "metrics": {\n        "total_ms": { "relative_pct": %s, "absolute_floor_ms": %s },\n        "stage.tests": { "relative_pct": %s, "absolute_floor_ms": %s }\n      }\n    }\n  }\n}\n' "${rel}" "${floor_ms}" "${rel}" "${floor_ms}" > "${file}"
    }
    _peg_selftest_desc_no_stage() {
        local file="$1" rel="$2" floor_ms="$3"
        printf '{\n  "schema": "esv-process-efficiency-baseline",\n  "schema_version": 1,\n  "min_baseline_samples": 3,\n  "window": 20,\n  "processes": {\n    "fast_verify": {\n      "metrics": {\n        "total_ms": { "relative_pct": %s, "absolute_floor_ms": %s }\n      }\n    }\n  }\n}\n' "${rel}" "${floor_ms}" > "${file}"
    }

    local bl_desc="${tmp_dir}/baseline.json" bl_floor_desc="${tmp_dir}/baseline_floor.json"
    local bl_pass="${tmp_dir}/baseline_pass.jsonl" bl_reg="${tmp_dir}/baseline_reg.jsonl"
    local bl_floor="${tmp_dir}/baseline_floor.jsonl" bl_red="${tmp_dir}/baseline_red.jsonl"
    local bl_few="${tmp_dir}/baseline_few.jsonl" bl_bad_desc="${tmp_dir}/baseline_bad.json"
    local bl_save_desc="${tmp_dir}/baseline_save.json" bl_save_log="${tmp_dir}/baseline_save.jsonl"
    local bl_out="" bl_rc=0 bl_saved="" i
    _peg_selftest_desc "${bl_desc}" "25.0" "100"
    _peg_selftest_desc_no_stage "${bl_floor_desc}" "25.0" "100"

    : > "${bl_pass}"
    for i in 1 2 3 4; do _peg_selftest_row "${bl_pass}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_pass}" "GREEN" "4500" "2200" "ok"
    BASELINE_OVERRIDE="${bl_desc}"
    BASELINE_OVERRIDE_SET=1
    if ! run_gate "${tmp_dir}" "${bl_pass}" 0 0 "scripts/instrumented.sh" >/dev/null; then
        echo "SELF-TEST FAIL [baseline-pos-1]: within-tolerance baseline log failed" >&2; return 1
    fi
    echo "PASS [baseline-pos-1]: relative guard prevents firing on +12.5% (<25%) despite >floor delta"

    _peg_selftest_desc_no_stage "${bl_floor_desc}" "25.0" "100"
    : > "${bl_floor}"
    for i in 1 2 3 4; do _peg_selftest_row "${bl_floor}" "GREEN" "200" "100" "ok"; done
    _peg_selftest_row "${bl_floor}" "GREEN" "260" "100" "ok"
    BASELINE_OVERRIDE="${bl_floor_desc}"
    if ! run_gate "${tmp_dir}" "${bl_floor}" 0 0 "scripts/instrumented.sh" >/dev/null; then
        echo "SELF-TEST FAIL [baseline-pos-2]: absolute floor guard failed" >&2; return 1
    fi
    echo "PASS [baseline-pos-2]: absolute floor prevents firing on +30% when delta 60ms <= floor 100ms"

    : > "${bl_red}"
    for i in 1 2 3 4; do _peg_selftest_row "${bl_red}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_red}" "RED" "999999" "999999" "fail"
    _peg_selftest_row "${bl_red}" "GREEN" "4500" "2200" "ok"
    BASELINE_OVERRIDE="${bl_desc}"
    if ! run_gate "${tmp_dir}" "${bl_red}" 0 0 "scripts/instrumented.sh" >/dev/null; then
        echo "SELF-TEST FAIL [baseline-pos-3]: RED/non-ok rows were not ignored" >&2; return 1
    fi
    echo "PASS [baseline-pos-3]: RED rows and non-ok stage rows are excluded from baseline/latest"

    : > "${bl_save_log}"
    _peg_selftest_row "${bl_save_log}" "GREEN" "4000" "2000" "ok"
    _peg_selftest_row "${bl_save_log}" "GREEN" "4100" "2000" "ok"
    _peg_selftest_row "${bl_save_log}" "GREEN" "4200" "2000" "ok"
    _peg_selftest_row "${bl_save_log}" "GREEN" "4300" "2000" "ok"
    _peg_selftest_desc "${bl_save_desc}" "25.0" "100"
    if ! save_perf_baseline "${bl_save_log}" "${bl_save_desc}" >/dev/null; then
        echo "SELF-TEST FAIL [baseline-pos-4]: --save-baseline refresh failed" >&2; return 1
    fi
    bl_saved="$(<"${bl_save_desc}")"
    [[ "${bl_saved}" == *'"baseline_ms": 4150'* && "${bl_saved}" == *'"baseline_ms": 2000'* \
        && "${bl_saved}" == *'"relative_pct": 25.0'* && "${bl_saved}" == *'"min_baseline_samples": 3'* ]] \
        || { echo "SELF-TEST FAIL [baseline-pos-4]: refreshed descriptor missing expected values" >&2; return 1; }
    echo "PASS [baseline-pos-4]: --save-baseline writes median baseline_ms and preserves tolerances"

    _peg_selftest_desc "${bl_reg}" "25.0" "100"
    : > "${bl_reg}"
    for i in 1 2 3 4; do _peg_selftest_row "${bl_reg}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_reg}" "GREEN" "6000" "3000" "ok"
    BASELINE_OVERRIDE="${bl_desc}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_reg}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 1 )) || { echo "SELF-TEST FAIL [baseline-sab-1]: expected rc=1 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"stage fast_verify/tests"* && "${bl_out}" == *"→"* \
        && "${bl_out}" == *"PERF_BASELINE_SUMMARY"* && "${bl_out}" == *"REGRESSION"* ]] \
        || { echo "SELF-TEST FAIL [baseline-sab-1]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-1]: relative+floor breach fires RED with stage before→after and machine summary"

    : > "${bl_few}"
    for i in 1 2; do _peg_selftest_row "${bl_few}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_few}" "GREEN" "4500" "2200" "ok"
    BASELINE_OVERRIDE="${bl_desc}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_few}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-2]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"insufficient baseline samples"* ]] || { echo "SELF-TEST FAIL [baseline-sab-2]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-2]: <min_baseline_samples fails closed rc=2 (no silent skip)"

    printf '%s\n' '{ not json' > "${bl_bad_desc}"
    BASELINE_OVERRIDE="${bl_bad_desc}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_pass}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-3]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"baseline-invalid"* ]] || { echo "SELF-TEST FAIL [baseline-sab-3]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-3]: malformed descriptor fails closed rc=2"

    BASELINE_OVERRIDE="${bl_desc}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/missing_baseline_log.jsonl" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-4]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"baseline-missing"* ]] || { echo "SELF-TEST FAIL [baseline-sab-4]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-4]: missing log evidence for opted-in process fails closed rc=2"

    _peg_selftest_desc "${tmp_dir}/baseline_save_few.json" "25.0" "100"
    : > "${bl_few}"
    for i in 1 2; do _peg_selftest_row "${bl_few}" "GREEN" "4000" "2000" "ok"; done
    bl_rc=0
    if bl_out="$( ( trap - ERR; save_perf_baseline "${bl_few}" "${tmp_dir}/baseline_save_few.json" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-5]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    echo "PASS [baseline-sab-5]: --save-baseline refuses insufficient GREEN/ok samples rc=2"

    local bl_latch="${tmp_dir}/baseline_latch.jsonl" bl_latch_bad="${tmp_dir}/baseline_latch_bad.jsonl"
    : > "${bl_latch}"
    for i in 1 2 3 4; do _peg_selftest_row "${bl_latch}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_latch}" "GREEN" "313938" "13904" "ok"
    printf '{"ts_utc":"2026-12-23T05:50:00Z","process":"fast_verify","verdict":"RED","total_ms":4200,"budget_ms":120000,"over_budget":false,"slowest_stage":"tests","slowest_ms":2100,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"process_efficiency_gate","retry_count":0,"stages":{"tests":{"ms":2100,"status":"ok"},"process_efficiency_gate":{"ms":200,"status":"fail"}}}\n' >> "${bl_latch}"
    BASELINE_OVERRIDE="${bl_desc}"
    if ! run_gate "${tmp_dir}" "${bl_latch}" 0 0 "scripts/instrumented.sh" >/dev/null; then
        echo "SELF-TEST FAIL [baseline-pos-5]: self-gate-only RED row did not break latch" >&2; return 1
    fi
    echo "PASS [baseline-pos-5]: self-gate-only RED row breaks stale-GREEN latch"

    : > "${bl_latch_bad}"
    for i in 1 2 3 4; do _peg_selftest_row "${bl_latch_bad}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_latch_bad}" "GREEN" "313938" "13904" "ok"
    printf '{"ts_utc":"2026-12-23T05:50:00Z","process":"fast_verify","verdict":"RED","total_ms":4200,"budget_ms":120000,"over_budget":false,"slowest_stage":"tests","slowest_ms":2100,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"process_efficiency_gate","retry_count":0,"stages":{"tests":{"ms":2100,"status":"ok"},"other_gate":{"ms":100,"status":"fail"},"process_efficiency_gate":{"ms":200,"status":"fail"}}}\n' >> "${bl_latch_bad}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_latch_bad}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 1 )) || { echo "SELF-TEST FAIL [baseline-sab-6]: multi-gate RED row unexpectedly broke latch (rc=${bl_rc})" >&2; return 1; }
    echo "PASS [baseline-sab-6]: RED row with another failed stage stays excluded"

    local bl_pinned="${tmp_dir}/baseline_pinned.json" bl_pinned_log="${tmp_dir}/baseline_pinned.jsonl"
    printf '{\n  "schema": "esv-process-efficiency-baseline",\n  "schema_version": 1,\n  "min_baseline_samples": 3,\n  "window": 20,\n  "processes": {\n    "fast_verify": {\n      "metrics": {\n        "total_ms": { "relative_pct": 25.0, "absolute_floor_ms": 100, "baseline_ms": 20000 }\n      }\n    }\n  }\n}\n' > "${bl_pinned}"
    : > "${bl_pinned_log}"
    for i in 1 2 3; do _peg_selftest_row "${bl_pinned_log}" "GREEN" "4000" "2000" "ok"; done
    _peg_selftest_row "${bl_pinned_log}" "GREEN" "19000" "2000" "ok"
    BASELINE_OVERRIDE="${bl_pinned}"
    if ! run_gate "${tmp_dir}" "${bl_pinned_log}" 0 0 "scripts/instrumented.sh" >/dev/null; then
        echo "SELF-TEST FAIL [baseline-pos-6]: explicit baseline_ms was not honored" >&2; return 1
    fi
    echo "PASS [baseline-pos-6]: explicit baseline_ms honors pinned baseline"

    _peg_selftest_row "${bl_pinned_log}" "GREEN" "26000" "2000" "ok"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_pinned_log}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then bl_rc=0; else bl_rc=$?; fi
    (( bl_rc == 1 )) || { echo "SELF-TEST FAIL [baseline-sab-7]: breach above explicit baseline_ms did not fail RED (rc=${bl_rc})" >&2; return 1; }
    echo "PASS [baseline-sab-7]: breach above explicit baseline_ms fails RED"

    # Statistical IQR + 95% CI significance self-tests (>= 3 historical baseline samples)
    BASELINE_OVERRIDE=""
    BASELINE_OVERRIDE_SET=0
    local st_clean="${tmp_dir}/stat_clean.jsonl" st_noisy="${tmp_dir}/stat_noisy.jsonl"
    local st_outlier="${tmp_dir}/stat_outlier.jsonl" st_reg="${tmp_dir}/stat_reg.jsonl"
    local st_out="" st_rc=0

    : > "${st_clean}"
    for v in 4000 4050 3950 4020 3980 4100; do _peg_selftest_row "${st_clean}" "GREEN" "${v}" "2000" "ok"; done
    st_out="$(run_gate "${tmp_dir}" "${st_clean}" 0 1 "scripts/instrumented.sh" 2>&1)"
    [[ "${st_out}" == *"IQR_STATS"* && "${st_out}" == *"outliers=0/5"* ]] \
        || { echo "SELF-TEST FAIL [stat-pos-1]: missing clean IQR_STATS: ${st_out}" >&2; return 1; }
    st_out="$(_peg_stat_check_log "${st_clean}" 1 25.0 awk 2>&1)"
    [[ "${st_out}" == *"IQR_STATS"* && "${st_out}" == *"outliers=0/5"* ]] \
        || { echo "SELF-TEST FAIL [stat-pos-1-awk]: awk fallback mismatch: ${st_out}" >&2; return 1; }
    echo "PASS [stat-pos-1]: >=3 tight baseline + non-regressing candidate passes GREEN with IQR_STATS (binary + awk)"

    : > "${st_noisy}"
    for v in 2000 6000 2000 6000 5200; do _peg_selftest_row "${st_noisy}" "GREEN" "${v}" "2000" "ok"; done
    if ! run_gate "${tmp_dir}" "${st_noisy}" 0 1 "scripts/instrumented.sh" >/dev/null; then
        echo "SELF-TEST FAIL [stat-pos-2]: noisy CI-overlapping series falsely failed RED" >&2; return 1
    fi
    : > "${st_outlier}"
    for v in 4000 4020 3980 4010 3990 9000 4000; do _peg_selftest_row "${st_outlier}" "GREEN" "${v}" "2000" "ok"; done
    st_out="$(run_gate "${tmp_dir}" "${st_outlier}" 0 1 "scripts/instrumented.sh" 2>&1)"
    [[ "${st_out}" == *"WARN [process-efficiency:iqr-outliers]"* ]] \
        || { echo "SELF-TEST FAIL [stat-pos-2-iqr]: >=10% Tukey outlier warning not emitted: ${st_out}" >&2; return 1; }
    echo "PASS [stat-pos-2]: noisy overlapping 95% CI passes GREEN and >=10% Tukey IQR outlier warning emitted"

    : > "${st_reg}"
    for v in 4000 4050 3950 4020 3980 5500; do _peg_selftest_row "${st_reg}" "GREEN" "${v}" "2000" "ok"; done
    st_rc=0
    if st_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${st_reg}" 0 1 "scripts/instrumented.sh" ) 2>&1 )"; then st_rc=0; else st_rc=$?; fi
    (( st_rc == 1 )) || { echo "SELF-TEST FAIL [stat-sab-1]: significant 95% CI regression did not fail RED (rc=${st_rc})" >&2; return 1; }
    [[ "${st_out}" == *"process-efficiency:stat-regression"* && "${st_out}" == *"ci95="* ]] \
        || { echo "SELF-TEST FAIL [stat-sab-1]: missing stat-regression diagnostic: ${st_out}" >&2; return 1; }
    st_rc=0
    if st_out="$( ( trap - ERR; _peg_stat_check_log "${st_reg}" 1 25.0 awk ) 2>&1 )"; then st_rc=0; else st_rc=$?; fi
    (( st_rc == 1 )) || { echo "SELF-TEST FAIL [stat-sab-1-awk]: awk fallback did not fail RED (rc=${st_rc})" >&2; return 1; }
    [[ "${st_out}" == *"process-efficiency:stat-regression"* ]] \
        || { echo "SELF-TEST FAIL [stat-sab-1-awk]: ${st_out}" >&2; return 1; }
    echo "PASS [stat-sab-1]: significant 95% CI regression fails RED on both compiled binary and awk fallback"

    echo "[PASS] process_efficiency_gate.sh --self-test (9 GREEN + 19 RED sabotage arms)"
}

parse_args "$@"

if (( SELF_TEST == 1 )); then
    run_self_test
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
if [[ -d "${REPO_ROOT}" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_files >/dev/null 2>&1; then
    peg_root_abs="$(cd "${REPO_ROOT}" && pwd)"
    peg_bl_path="$(baseline_descriptor_path "${peg_root_abs}")"
    peg_scripts=("${DEFAULT_SCRIPTS[@]}")
    if (( ${#REQUIRE_LIST[@]} > 0 )); then
        peg_scripts=("${REQUIRE_LIST[@]}")
    fi
    peg_key_extra="peg:fob=${FAIL_ON_OVER_BUDGET}:cr=${CHECK_REGRESSIONS}:bo=${BASELINE_OVERRIDE_SET}:${peg_bl_path}:${peg_scripts[*]}"
    peg_cache_hash="$(gate_cache_hash_files "${peg_root_abs}" \
        "${DEFAULT_REPO_ROOT}/scripts/gates/process_efficiency_gate.sh" \
        "${DEFAULT_REPO_ROOT}/scripts/lib/process_efficiency_lib.sh" \
        "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" \
        "scripts/lib/process_bench.sh" \
        "${peg_bl_path}" \
        "${LOG_PATH}" \
        "${peg_scripts[@]}")" || peg_cache_hash=""
    if [[ -n "${peg_cache_hash}" ]]; then
        peg_cache_hash="$(printf '%s:%s\n' "${peg_key_extra}" "${peg_cache_hash}" | sha256sum)" || peg_cache_hash=""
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
