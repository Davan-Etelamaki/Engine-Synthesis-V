#!/usr/bin/env bash
# process_efficiency_gate.sh — Enforces Three Ways process self-benchmark instrumentation,
# extended JSONL schema integrity, and stage-budget visibility via scripts/lib/process_bench.sh.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
LOG_PATH=""
FAIL_ON_OVER_BUDGET=0
CHECK_REGRESSIONS=0
SELF_TEST=0
REQUIRE_LIST=()
DEFAULT_SCRIPTS=(
    "scripts/fast_verify.sh"
    "scripts/check_compliance.sh"
)
_PEG_SELF_TEST_TMP=""

usage() {
    printf '%s\n' \
        "Usage: process_efficiency_gate.sh [options]" \
        "  --repo <path>                      Repository root (default: auto-detected)" \
        "  --log <path>                       JSONL benchmark log (default: <repo>/build/process_benchmarks.jsonl)" \
        "  --require-instrumented <script...> Require listed scripts to source process_bench.sh" \
        "  --enforce-wired                    Compatibility alias (strict wiring is always ON)" \
        "  --fail-on-over-budget              Fail RED on GREEN/ok runs with over_budget == true" \
        "  --check-regressions                Fail RED if latest GREEN/ok run > 1.25x rolling median (>=3 runs)" \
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
    awk '
        {
            sub(/\r$/, "")
            if ($0 ~ /^[ \t]*#/) next
            if ($0 ~ /(^|[ \t;&|])(source|\.)[ \t]+.*process_bench\.sh/) {
                found = 1
                exit 0
            }
        }
        END { exit !found }
    ' "$1"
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
    reg_out="$(jq -sr '
        def med: sort as $s | ($s | length) as $n | if ($n % 2) == 1 then $s[($n - 1) / 2] else ($s[$n / 2 - 1] + $s[$n / 2]) / 2.0 end;
        group_by(.process)[]
        | select(length >= 3)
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
    if [[ -f "${lib_path}" ]]; then
        bash "${lib_path}" --summary "${log_path}" || return 1
    fi
}

strip_sh_cmt() {
    awk '{ sub(/\r$/, ""); if ($0 ~ /^[ \t]*#/) next; print }' "$1"
}

check_structural_efficiency() {
    local repo="$1" failed=0
    local fv="$1/scripts/fast_verify.sh" agents="$1/AGENTS.md"
    local rel="" dep="" rel_c="" dep_c="" fv_c=""
    for rel in "${repo}/scripts"/release*.sh; do
        [[ -f "${rel}" ]] || continue
        rel_c="$(strip_sh_cmt "${rel}")"
        if ! grep -qw 'rel_verify_receipt_valid' <<< "${rel_c}" \
            || ! grep -qF 'latest_verify_receipt.json' <<< "${rel_c}"; then
            echo "FAIL [process-efficiency:structural] ${rel#"${repo}/"} must reuse latest_verify_receipt.json via rel_verify_receipt_valid" >&2
            failed=1
        fi
        if ! grep -qw 'REL_BG_PIDS' <<< "${rel_c}" \
            || ! grep -qE 'stage_build[[:space:]]' <<< "${rel_c}" \
            || ! grep -qE 'stage_local_verify[[:space:]]' <<< "${rel_c}"; then
            echo "FAIL [process-efficiency:structural] ${rel#"${repo}/"} must overlap stage_build + stage_local_verify" >&2
            failed=1
        fi
    done
    for dep in "${repo}/scripts"/deploy*.sh; do
        [[ -f "${dep}" ]] || continue
        dep_c="$(strip_sh_cmt "${dep}")"
        if ! grep -qw 'dep_verify_receipt_valid' <<< "${dep_c}" \
            || ! grep -qF 'latest_verify_receipt.json' <<< "${dep_c}"; then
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
        if ! grep -qw 'verify_receipt_and_freshness' <<< "${prom_c}" \
            || ! grep -qF 'release_risk_gate.sh' <<< "${prom_c}"; then
            echo "FAIL [process-efficiency:structural] scripts/promote_prod.sh must enforce verify_receipt_and_freshness and release_risk_gate.sh" >&2
            failed=1
        fi
    fi
    if [[ ! -f "${fv}" ]]; then
        echo "FAIL [process-efficiency:structural] missing ${fv}" >&2
        failed=1
    else
        fv_c="$(strip_sh_cmt "${fv}")"
        if ! grep -qE 'xargs[[:space:]].*-P[[:space:]]+"\$\{jobs\}"' <<< "${fv_c}" \
            || ! grep -qE 'xargs[[:space:]].*-P[[:space:]]+1([^0-9]|$)' <<< "${fv_c}" \
            || ! grep -qw 'gpu_compile_cmd' <<< "${fv_c}" \
            || ! grep -qw 'gpu_run_cmd' <<< "${fv_c}"; then
            echo "FAIL [process-efficiency:structural] fast_verify.sh must compile GPU tests in parallel (-P jobs) and run sequentially (-P 1)" >&2
            failed=1
        fi
        if ! grep -qw 'write_verify_receipt' <<< "${fv_c}" \
            || ! grep -qF 'latest_verify_receipt.json' <<< "${fv_c}"; then
            echo "FAIL [process-efficiency:structural] fast_verify.sh must write latest_verify_receipt.json" >&2
            failed=1
        fi
    fi
    if [[ ! -f "${agents}" ]]; then
        echo "FAIL [process-efficiency:structural] missing ${agents}" >&2
        failed=1
    else
        if ! grep -qi 'single-invocation' "${agents}" \
            || ! grep -qi 'release runner' "${agents}" \
            || ! grep -qF 'latest_verify_receipt.json' "${agents}"; then
            echo "FAIL [process-efficiency:structural] AGENTS.md must enforce single-invocation release runner + verify receipt reuse" >&2
            failed=1
        fi
        if ! grep -qi 'ZERO BLIND TRUST' "${agents}" \
            || ! grep -qi 'review' "${agents}" \
            || ! grep -qi 'diff' "${agents}" \
            || ! grep -qi 'send_message' "${agents}"; then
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
    sed -i '/REL_BG_PIDS/d' "${sdir}/scripts/release.sh"
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-7]: release.sh without overlap passed" >&2; return 1
    fi
    [[ "${out}" == *"release.sh must overlap"* ]] || { echo "SELF-TEST FAIL [sabotage-7]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-7]: release.sh without overlap fails RED"

    sdir="${tmp_dir}/sab_deploy_no_receipt"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    sed -i '/dep_verify_receipt_valid/d' "${sdir}/scripts/deploy.sh"
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-8]: deploy.sh without receipt reuse passed" >&2; return 1
    fi
    [[ "${out}" == *"deploy.sh must reuse"* ]] || { echo "SELF-TEST FAIL [sabotage-8]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-8]: deploy.sh without verify receipt reuse fails RED"

    sdir="${tmp_dir}/sab_fv_serial_gpu"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    sed -i 's/gpu_compile_cmd/serial_gpu_cmd/g' "${sdir}/scripts/fast_verify.sh"
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-9]: fast_verify.sh without parallel GPU compile passed" >&2; return 1
    fi
    [[ "${out}" == *"compile GPU tests in parallel"* ]] || { echo "SELF-TEST FAIL [sabotage-9]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-9]: fast_verify.sh without parallel GPU compile fails RED"

    sdir="${tmp_dir}/sab_agents_no_policy"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    sed -i '/single-invocation/d' "${sdir}/AGENTS.md"
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-10]: AGENTS.md without single-invocation policy passed" >&2; return 1
    fi
    [[ "${out}" == *"single-invocation"* ]] || { echo "SELF-TEST FAIL [sabotage-10]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-10]: AGENTS.md without single-invocation policy fails RED"

    sdir="${tmp_dir}/sab_promote_no_risk_gate"
    mkdir -p "${sdir}/scripts/lib"
    cp "${lib_src}" "${sdir}/scripts/lib/process_bench.sh"
    populate_structural_fixture "${sdir}"
    sed -i '/release_risk_gate\.sh/d' "${sdir}/scripts/promote_prod.sh"
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-11]: promote_prod.sh without release_risk_gate.sh passed" >&2; return 1
    fi
    [[ "${out}" == *"promote_prod.sh must enforce"* ]] || { echo "SELF-TEST FAIL [sabotage-11]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-11]: promote_prod.sh without release_risk_gate.sh fails RED"

    echo "[PASS] process_efficiency_gate.sh --self-test (1 GREEN + 11 RED sabotage arms)"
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

if (( ${#REQUIRE_LIST[@]} > 0 )); then
    run_gate "${REPO_ROOT}" "${LOG_PATH}" "${FAIL_ON_OVER_BUDGET}" "${CHECK_REGRESSIONS}" "${REQUIRE_LIST[@]}" || {
        echo "VERDICT: RED (process efficiency gate failed)" >&2
        exit 1
    }
else
    run_gate "${REPO_ROOT}" "${LOG_PATH}" "${FAIL_ON_OVER_BUDGET}" "${CHECK_REGRESSIONS}" || {
        echo "VERDICT: RED (process efficiency gate failed)" >&2
        exit 1
    }
fi
echo "VERDICT: GREEN (process efficiency gate passed)"
