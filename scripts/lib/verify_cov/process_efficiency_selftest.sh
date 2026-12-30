#!/usr/bin/env bash
# process_efficiency_selftest.sh — Isolated --self-test suite for scripts/gates/release_integrity/process_efficiency_gate.sh.
# Sourced only when --self-test is passed.
run_self_test() {
    export ESV_PROCESS_BENCH_DISABLE=1
    _PEG_SELF_TEST_TMP="$(mktemp -d)"
    trap 'rm -rf "${_PEG_SELF_TEST_TMP}"' EXIT
    local tmp_dir="${_PEG_SELF_TEST_TMP}" lib_src="${DEFAULT_REPO_ROOT}/scripts/lib/verify_cov/process_bench.sh"
    mkdir -p "${tmp_dir}/scripts/lib/verify_cov" "${tmp_dir}/scripts/gates/release_integrity" "${tmp_dir}/scripts/gates/data"
    cp "${lib_src}" "${tmp_dir}/scripts/lib/verify_cov/process_bench.sh"
    populate_structural_fixture "${tmp_dir}"
    cat > "${tmp_dir}/scripts/gates/data/perf_baseline.json" <<'EOF'
{
  "schema": "esv-process-efficiency-baseline",
  "schema_version": 1,
  "min_baseline_samples": 3,
  "window": 20,
  "processes": {
    "fast_verify": {
      "metrics": {
        "total_ms": {
          "relative_pct": 25.0,
          "absolute_floor_ms": 500,
          "baseline_ms": 5000
        }
      }
    }
  }
}
EOF

    cat > "${tmp_dir}/scripts/instrumented.sh" <<'EOF'
#!/usr/bin/env bash
source "$(dirname "$0")/lib/verify_cov/process_bench.sh"
echo "ok"
EOF
    cat > "${tmp_dir}/scripts/uninstrumented.sh" <<'EOF'
#!/usr/bin/env bash
echo "no bench"
EOF
    cat > "${tmp_dir}/good.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T11:57:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4100,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2050,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"unit_tests":{"ms":2050,"status":"ok"},"lint":{"ms":900,"status":"ok"}}}
{"ts_utc":"2026-12-20T11:58:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4150,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2075,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"unit_tests":{"ms":2075,"status":"ok"},"lint":{"ms":900,"status":"ok"}}}
{"ts_utc":"2026-12-20T11:59:00Z","process":"fast_verify","verdict":"GREEN","total_ms":4180,"budget_ms":120000,"over_budget":false,"slowest_stage":"unit_tests","slowest_ms":2090,"slowest_pct":50.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"unit_tests":{"ms":2090,"status":"ok"},"lint":{"ms":900,"status":"ok"}}}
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
    check_latency_regressions "${tmp_dir}/no_regression.jsonl" >/dev/null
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

    if out="$( ( trap - ERR; check_latency_regressions "${tmp_dir}/regression.jsonl" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-6]: regressed GREEN run unexpectedly passed" >&2; return 1
    fi
    [[ "${out}" == *"process-efficiency:regression"* && "${out}" == *"unit_tests"* ]] || { echo "SELF-TEST FAIL [sabotage-6]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-6]: --check-regressions fails RED on >1.25x rolling median"

    local sdir=""
    sdir="${tmp_dir}/sab_release_serial"
    mkdir -p "${sdir}/scripts/lib/verify_cov"
    cp "${lib_src}" "${sdir}/scripts/lib/verify_cov/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/scripts/release.sh" 'REL_BG_PIDS'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-7]: release.sh without overlap passed" >&2; return 1
    fi
    [[ "${out}" == *"release.sh must overlap"* ]] || { echo "SELF-TEST FAIL [sabotage-7]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-7]: release.sh without overlap fails RED"

    sdir="${tmp_dir}/sab_deploy_no_receipt"
    mkdir -p "${sdir}/scripts/lib/verify_cov"
    cp "${lib_src}" "${sdir}/scripts/lib/verify_cov/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/scripts/deploy.sh" 'dep_verify_receipt_valid'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-8]: deploy.sh without receipt reuse passed" >&2; return 1
    fi
    [[ "${out}" == *"deploy.sh must reuse"* ]] || { echo "SELF-TEST FAIL [sabotage-8]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-8]: deploy.sh without verify receipt reuse fails RED"

    sdir="${tmp_dir}/sab_fv_serial_gpu"
    mkdir -p "${sdir}/scripts/lib/verify_cov"
    cp "${lib_src}" "${sdir}/scripts/lib/verify_cov/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_replace_all_fixed "${sdir}/scripts/fast_verify.sh" 'gpu_compile_cmd' 'serial_gpu_cmd'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-9]: fast_verify.sh without parallel GPU compile passed" >&2; return 1
    fi
    [[ "${out}" == *"compile GPU tests in parallel"* ]] || { echo "SELF-TEST FAIL [sabotage-9]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-9]: fast_verify.sh without parallel GPU compile fails RED"

    sdir="${tmp_dir}/sab_agents_no_policy"
    mkdir -p "${sdir}/scripts/lib/verify_cov"
    cp "${lib_src}" "${sdir}/scripts/lib/verify_cov/process_bench.sh"
    populate_structural_fixture "${sdir}"
    _peg_delete_lines_fixed "${sdir}/AGENTS.md" 'single-invocation'
    if out="$( ( trap - ERR; check_structural_efficiency "${sdir}" ) 2>&1 )"; then
        echo "SELF-TEST FAIL [sabotage-10]: AGENTS.md without single-invocation policy passed" >&2; return 1
    fi
    [[ "${out}" == *"single-invocation"* ]] || { echo "SELF-TEST FAIL [sabotage-10]: ${out}" >&2; return 1; }
    echo "PASS [sabotage-10]: AGENTS.md without single-invocation policy fails RED"

    sdir="${tmp_dir}/sab_promote_no_risk_gate"
    mkdir -p "${sdir}/scripts/lib/verify_cov"
    cp "${lib_src}" "${sdir}/scripts/lib/verify_cov/process_bench.sh"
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
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_reg}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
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
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_few}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-2]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"insufficient baseline samples"* ]] || { echo "SELF-TEST FAIL [baseline-sab-2]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-2]: <min_baseline_samples fails closed rc=2 (no silent skip)"

    printf '%s\n' '{ not json' > "${bl_bad_desc}"
    BASELINE_OVERRIDE="${bl_bad_desc}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_pass}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-3]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"baseline-invalid"* ]] || { echo "SELF-TEST FAIL [baseline-sab-3]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-3]: malformed descriptor fails closed rc=2"

    BASELINE_OVERRIDE="${bl_desc}"
    bl_rc=0
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${tmp_dir}/missing_baseline_log.jsonl" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-4]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"baseline-missing"* ]] || { echo "SELF-TEST FAIL [baseline-sab-4]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-4]: missing log evidence for opted-in process fails closed rc=2"

    _peg_selftest_desc "${tmp_dir}/baseline_save_few.json" "25.0" "100"
    : > "${bl_few}"
    for i in 1 2; do _peg_selftest_row "${bl_few}" "GREEN" "4000" "2000" "ok"; done
    bl_rc=0
    if bl_out="$( ( trap - ERR; save_perf_baseline "${bl_few}" "${tmp_dir}/baseline_save_few.json" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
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
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_latch_bad}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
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
    if bl_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${bl_pinned_log}" 0 0 "scripts/instrumented.sh" ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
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
    if st_out="$( ( trap - ERR; run_gate "${tmp_dir}" "${st_reg}" 0 1 "scripts/instrumented.sh" ) 2>&1 )"; then
        st_rc=0
    else
        st_rc=$?
    fi
    (( st_rc == 1 )) || { echo "SELF-TEST FAIL [stat-sab-1]: significant 95% CI regression did not fail RED (rc=${st_rc})" >&2; return 1; }
    [[ "${st_out}" == *"process-efficiency:stat-regression"* && "${st_out}" == *"ci95="* ]] \
        || { echo "SELF-TEST FAIL [stat-sab-1]: missing stat-regression diagnostic: ${st_out}" >&2; return 1; }
    st_rc=0
    if st_out="$( ( trap - ERR; _peg_stat_check_log "${st_reg}" 1 25.0 awk ) 2>&1 )"; then
        st_rc=0
    else
        st_rc=$?
    fi
    (( st_rc == 1 )) || { echo "SELF-TEST FAIL [stat-sab-1-awk]: awk fallback did not fail RED (rc=${st_rc})" >&2; return 1; }
    [[ "${st_out}" == *"process-efficiency:stat-regression"* ]] \
        || { echo "SELF-TEST FAIL [stat-sab-1-awk]: ${st_out}" >&2; return 1; }
    echo "PASS [stat-sab-1]: significant 95% CI regression fails RED on both compiled binary and awk fallback"

    # Efficiency invariants positive + sabotage self-tests
    local ws_dir="${tmp_dir}/ws_guard_fix" ws_out="" ws_rc=0
    mkdir -p "${ws_dir}"
    populate_structural_fixture "${ws_dir}"
    if ! ws_out="$(check_efficiency_invariants "${ws_dir}" 2>&1)"; then
        echo "SELF-TEST FAIL [eff-inv-pos]: ${ws_out}" >&2; return 1
    fi
    echo "PASS [eff-inv-pos]: clean efficiency invariants pass GREEN"

    # Sabotage 1: systemd-run crutch in fast_verify.sh
    printf 'systemd-run --user --scope true\n' >> "${ws_dir}/scripts/fast_verify.sh"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-1]: expected RED (rc=${ws_rc})" >&2; return 1; }
    populate_structural_fixture "${ws_dir}"

    # Sabotage 2: unbounded --threads 0 in tools/test_runner/*.v
    printf "args := ['--threads', '0']\n" > "${ws_dir}/tools/test_runner/main.v"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-2]: expected RED (rc=${ws_rc})" >&2; return 1; }
    populate_structural_fixture "${ws_dir}"

    # Sabotage 3: hardcoded --run-jobs 16 in fast_verify_helpers.sh
    printf 'runner --run-jobs 16\n' > "${ws_dir}/scripts/lib/verify_cov/fast_verify_helpers.sh"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-3]: expected RED (rc=${ws_rc})" >&2; return 1; }
    populate_structural_fixture "${ws_dir}"

    # Sabotage 4: ephemeral V3CACHE="${run_dir}/vcache" in check_line_coverage.sh
    printf '%s\n' 'V3CACHE="${run_dir}/vcache"' > "${ws_dir}/scripts/check_line_coverage.sh"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-4]: expected RED (rc=${ws_rc})" >&2; return 1; }
    populate_structural_fixture "${ws_dir}"

    # Sabotage 5: raw unbounded JOBS ?= $(shell nproc ...) in Makefile
    printf 'JOBS ?= $(shell nproc 2>/dev/null || echo 16)\n' > "${ws_dir}/Makefile"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-5]: expected RED on raw Makefile nproc (rc=${ws_rc})" >&2; return 1; }
    rm -f "${ws_dir}/Makefile"

    # Sabotage 6: raw unbounded vfmt_jobs="$(nproc ...)" in compliance_scorecard_scan.sh
    printf 'vfmt_jobs="$(nproc 2>/dev/null || echo 16)"\n' > "${ws_dir}/scripts/lib/gate_helpers/compliance_scorecard_scan.sh"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-6]: expected RED on raw vfmt_jobs nproc (rc=${ws_rc})" >&2; return 1; }
    rm -f "${ws_dir}/scripts/lib/gate_helpers/compliance_scorecard_scan.sh"

    # Sabotage 7: raw unbounded runtime.nr_cpus() in tools/cuda_inspect/sass.v
    mkdir -p "${ws_dir}/tools/cuda_inspect"
    printf 'n_cpus := runtime.nr_cpus()\nn_workers := n_cpus\n' > "${ws_dir}/tools/cuda_inspect/sass.v"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [eff-inv-sab-7]: expected RED on unbounded runtime.nr_cpus() in sass.v (rc=${ws_rc})" >&2; return 1; }
    printf 'n_cpus := runtime.nr_cpus()\nhard_cap := if n_cpus > 2 { (n_cpus - 1) / 2 } else { 1 }\n' > "${ws_dir}/tools/cuda_inspect/sass.v"
    if ! ws_out="$(check_efficiency_invariants "${ws_dir}" 2>&1)"; then
        echo "SELF-TEST FAIL [eff-inv-pos-7]: clamped runtime.nr_cpus() failed: ${ws_out}" >&2; return 1
    fi
    rm -rf "${ws_dir}/tools/cuda_inspect"

    echo "PASS [eff-inv-sab-1..7]: systemd-run, --threads 0, --run-jobs 16, ephemeral V3CACHE, raw nproc, and unbounded runtime.nr_cpus() all fail RED"

    # Over-budget self-deadlock break positive + sabotage proofs
    local ob_break="${tmp_dir}/ob_break.jsonl" ob_multi="${tmp_dir}/ob_multi.jsonl" ob_fresh="${tmp_dir}/ob_fresh.jsonl" ob_out="" ob_rc=0
    cat > "${ob_break}" <<'EOF'
{"ts_utc":"2026-12-27T19:00:00Z","process":"check_compliance","verdict":"GREEN","total_ms":31394,"budget_ms":30000,"over_budget":true,"slowest_stage":"symbol_coverage_gate","slowest_ms":7283,"slowest_pct":23.2,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"symbol_coverage_gate":{"ms":7283,"status":"ok"},"process_efficiency_gate":{"ms":800,"status":"ok"}}}
{"ts_utc":"2026-12-27T19:01:00Z","process":"check_compliance","verdict":"RED","total_ms":7052,"budget_ms":30000,"over_budget":false,"slowest_stage":"symbol_coverage_gate","slowest_ms":1200,"slowest_pct":17.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"process_efficiency_gate","retry_count":0,"stages":{"symbol_coverage_gate":{"ms":1200,"status":"ok"},"process_efficiency_gate":{"ms":800,"status":"fail"}}}
EOF
    ob_rc=0
    if ob_out="$( ( trap - ERR; check_over_budget_rows "${ob_break}" 1 ) 2>&1 )"; then
        ob_rc=0
    else
        ob_rc=$?
    fi
    (( ob_rc == 1 )) || { echo "SELF-TEST FAIL [over-budget-sab-red-launder]: self-gate-only RED row wrongly cleared stale over_budget GREEN row (rc=${ob_rc})" >&2; return 1; }
    cat > "${ob_multi}" <<'EOF'
{"ts_utc":"2026-12-27T19:00:00Z","process":"check_compliance","verdict":"GREEN","total_ms":31394,"budget_ms":30000,"over_budget":true,"slowest_stage":"symbol_coverage_gate","slowest_ms":7283,"slowest_pct":23.2,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"symbol_coverage_gate":{"ms":7283,"status":"ok"},"process_efficiency_gate":{"ms":800,"status":"ok"}}}
{"ts_utc":"2026-12-27T19:01:00Z","process":"check_compliance","verdict":"RED","total_ms":7052,"budget_ms":30000,"over_budget":false,"slowest_stage":"symbol_coverage_gate","slowest_ms":1200,"slowest_pct":17.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"process_efficiency_gate","retry_count":0,"stages":{"other_gate":{"ms":100,"status":"fail"},"process_efficiency_gate":{"ms":800,"status":"fail"}}}
EOF
    ob_rc=0
    if ob_out="$( ( trap - ERR; check_over_budget_rows "${ob_multi}" 1 ) 2>&1 )"; then
        ob_rc=0
    else
        ob_rc=$?
    fi
    (( ob_rc == 1 )) || { echo "SELF-TEST FAIL [over-budget-sab-multi-red]: multi-gate RED row wrongly cleared stale over_budget (rc=${ob_rc})" >&2; return 1; }
    cat > "${ob_fresh}" <<'EOF'
{"ts_utc":"2026-12-27T19:00:00Z","process":"check_compliance","verdict":"GREEN","total_ms":7000,"budget_ms":30000,"over_budget":false,"slowest_stage":"symbol_coverage_gate","slowest_ms":1200,"slowest_pct":17.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"symbol_coverage_gate":{"ms":1200,"status":"ok"}}}
{"ts_utc":"2026-12-27T19:01:00Z","process":"check_compliance","verdict":"GREEN","total_ms":35000,"budget_ms":30000,"over_budget":true,"slowest_stage":"symbol_coverage_gate","slowest_ms":8000,"slowest_pct":22.9,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"symbol_coverage_gate":{"ms":8000,"status":"ok"}}}
EOF
    ob_rc=0
    if ob_out="$( ( trap - ERR; check_over_budget_rows "${ob_fresh}" 1 ) 2>&1 )"; then
        ob_rc=0
    else
        ob_rc=$?
    fi
    (( ob_rc == 1 )) || { echo "SELF-TEST FAIL [over-budget-sab-fresh]: fresh over_budget GREEN row did not fail RED (rc=${ob_rc})" >&2; return 1; }
    echo "PASS [over-budget-no-launder]: self-gate-only RED, multi-gate RED, and fresh over-budget GREEN all fail RED"

    # Sabotage (FR-5): absent perf_baseline.json with explicit=0 MUST fail closed rc=2
    bl_rc=0
    if bl_out="$( ( trap - ERR; check_perf_baseline "${tmp_dir}" "${bl_pass}" "${tmp_dir}/absent_implicit_baseline.json" 0 ) 2>&1 )"; then
        bl_rc=0
    else
        bl_rc=$?
    fi
    (( bl_rc == 2 )) || { echo "SELF-TEST FAIL [baseline-sab-missing-implicit]: expected rc=2 got ${bl_rc}" >&2; return 1; }
    [[ "${bl_out}" == *"baseline-missing"* ]] || { echo "SELF-TEST FAIL [baseline-sab-missing-implicit]: ${bl_out}" >&2; return 1; }
    echo "PASS [baseline-sab-missing-implicit]: absent perf_baseline.json fails closed rc=2 even without --baseline"

    # Sabotage: fast_verify.sh missing 120s --max-sec cap & caller passing --max-sec 240
    populate_structural_fixture "${ws_dir}"
    printf '#!/usr/bin/env bash\nexit 0\n' > "${ws_dir}/scripts/fast_verify.sh"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [max-sec-sab-1]: missing 120s cap in fast_verify.sh did not fail RED (rc=${ws_rc})" >&2; return 1; }
    populate_structural_fixture "${ws_dir}"
    local _bad_max=240
    printf '#!/usr/bin/env bash\nbash scripts/fast_verify.sh --max-sec %d\n' "${_bad_max}" > "${ws_dir}/scripts/bad_caller.sh"
    ws_rc=0
    if ws_out="$( ( trap - ERR; check_efficiency_invariants "${ws_dir}" ) 2>&1 )"; then
        ws_rc=0
    else
        ws_rc=$?
    fi
    (( ws_rc == 1 )) || { echo "SELF-TEST FAIL [max-sec-sab-2]: --max-sec 240 caller did not fail RED (rc=${ws_rc})" >&2; return 1; }
    rm -f "${ws_dir}/scripts/bad_caller.sh"
    echo "PASS [max-sec-cap-sab-1..2]: missing 120s cap and --max-sec 240 caller both fail RED"

    # Positive + sabotage: --override-stage live measurement overrides stale historical row without widening baseline.
    local ov_log="${tmp_dir}/ov.jsonl" ov_bl="${tmp_dir}/ov_bl.json" ov_out="" ov_rc=0
    cat > "${ov_bl}" <<'EOF'
{"schema":"esv-process-efficiency-baseline","schema_version":1,"min_baseline_samples":3,"window":20,"processes":{"check_compliance":{"metrics":{"stage.gpu_contracts_gate":{"baseline_ms":6000,"relative_pct":30.0,"absolute_floor_ms":250}}}}}
EOF
    cat > "${ov_log}" <<'EOF'
{"ts_utc":"2026-12-27T19:00:01Z","process":"check_compliance","verdict":"GREEN","total_ms":10000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":6000,"slowest_pct":60.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":6000,"status":"ok"}}}
{"ts_utc":"2026-12-27T19:00:02Z","process":"check_compliance","verdict":"GREEN","total_ms":10000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":6000,"slowest_pct":60.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":6000,"status":"ok"}}}
{"ts_utc":"2026-12-27T19:00:03Z","process":"check_compliance","verdict":"GREEN","total_ms":10000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":6000,"slowest_pct":60.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":6000,"status":"ok"}}}
{"ts_utc":"2026-12-27T19:00:04Z","process":"check_compliance","verdict":"GREEN","total_ms":20000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":13963,"slowest_pct":69.8,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":13963,"status":"ok"}}}
EOF
    ov_rc=0
    if ov_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${ov_log}" --baseline "${ov_bl}" --override-stage "check_compliance:stage.gpu_contracts_gate=1674" ) 2>&1 )"; then
        ov_rc=0
    else
        ov_rc=$?
    fi
    (( ov_rc == 0 )) || { echo "SELF-TEST FAIL [override-stage-pos]: expected GREEN on live 1674ms CLI override (rc=${ov_rc}): ${ov_out}" >&2; return 1; }
    local ov_ok_log="${tmp_dir}/ov_ok.jsonl"
    sed 's/13963/1674/g' "${ov_log}" > "${ov_ok_log}"
    ov_rc=0
    if ov_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${ov_ok_log}" --baseline "${ov_bl}" --override-stage "check_compliance:stage.gpu_contracts_gate=9500" ) 2>&1 )"; then
        ov_rc=0
    else
        ov_rc=$?
    fi
    (( ov_rc == 1 )) || { echo "SELF-TEST FAIL [override-stage-sab-reg]: expected RED on live 9500ms CLI regression (rc=${ov_rc}): ${ov_out}" >&2; return 1; }
    ov_rc=0
    if ov_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --override-stage "BAD" ) 2>&1 )"; then
        ov_rc=0
    else
        ov_rc=$?
    fi
    (( ov_rc == 2 )) || { echo "SELF-TEST FAIL [override-stage-sab-malformed]: expected rc=2 got ${ov_rc}: ${ov_out}" >&2; return 1; }
    echo "PASS [override-stage-pos+sab]: CLI stale 13963ms + live 1674ms GREEN, OK history + live 9500ms RED, malformed exit 2"
    # Positive + sabotage: --override-stage <proc>:total=<ms> clears stale over_budget latch iff live <= budget_ms.
    local obt_stale="${tmp_dir}/obt_stale.jsonl" obt_clean="${tmp_dir}/obt_clean.jsonl" obt_out="" obt_rc=0
    cat > "${obt_stale}" <<'EOF'
{"ts_utc":"2026-12-28T09:10:01Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
{"ts_utc":"2026-12-28T09:10:02Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
{"ts_utc":"2026-12-28T09:10:03Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
{"ts_utc":"2026-12-28T09:11:01Z","process":"check_compliance","verdict":"GREEN","total_ms":39452,"budget_ms":30000,"over_budget":true,"slowest_stage":"zero_compiler_warnings_gate","slowest_ms":17914,"slowest_pct":45.4,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
EOF
    cat > "${obt_clean}" <<'EOF'
{"ts_utc":"2026-12-28T09:10:01Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
{"ts_utc":"2026-12-28T09:10:02Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
{"ts_utc":"2026-12-28T09:10:03Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
{"ts_utc":"2026-12-28T09:11:01Z","process":"check_compliance","verdict":"GREEN","total_ms":4000,"budget_ms":30000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":445,"slowest_pct":11.1,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{"gpu_contracts_gate":{"ms":445,"status":"ok"}}}
EOF
    obt_rc=0
    if obt_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${obt_stale}" --baseline "${ov_bl}" --fail-on-over-budget --override-stage "check_compliance:total=4000" ) 2>&1 )"; then
        obt_rc=0
    else
        obt_rc=$?
    fi
    (( obt_rc == 0 )) || { echo "SELF-TEST FAIL [override-total-pos]: stale over_budget=true + live 4000ms expected rc=0 got ${obt_rc}: ${obt_out}" >&2; return 1; }
    obt_rc=0
    if obt_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${obt_clean}" --baseline "${ov_bl}" --fail-on-over-budget --override-stage "check_compliance:total=35000" ) 2>&1 )"; then
        obt_rc=0
    else
        obt_rc=$?
    fi
    if (( obt_rc != 1 )) || [[ "${obt_out}" != *"FAIL [process-efficiency:over-budget]"* ]] || [[ "${obt_out}" != *"total_ms=35000"* ]]; then
        echo "SELF-TEST FAIL [override-total-sab]: clean history + live 35000ms expected rc=1 FAIL [process-efficiency:over-budget] total_ms=35000, got rc=${obt_rc}: ${obt_out}" >&2
        return 1
    fi
    obt_rc=0
    if obt_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${obt_stale}" --baseline "${ov_bl}" --fail-on-over-budget --override-stage "check_compliance:total_ms=4000" --override-stage "check_compliance:total=4000" ) 2>&1 )"; then
        obt_rc=0
    else
        obt_rc=$?
    fi
    (( obt_rc == 0 )) || { echo "SELF-TEST FAIL [override-total-agree-pos]: agreeing total + total_ms expected rc=0 got ${obt_rc}: ${obt_out}" >&2; return 1; }
    obt_rc=0
    if obt_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${obt_clean}" --baseline "${ov_bl}" --fail-on-over-budget --override-stage "check_compliance:total=4000" --override-stage "check_compliance:total_ms=35000" ) 2>&1 )"; then
        obt_rc=0
    else
        obt_rc=$?
    fi
    if (( obt_rc != 2 )) || [[ "${obt_out}" != *"conflicting --override-stage"* ]]; then
        echo "SELF-TEST FAIL [override-total-conflict-sab]: expected rc=2 conflict got rc=${obt_rc}: ${obt_out}" >&2
        return 1
    fi
    obt_rc=0
    if obt_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${obt_clean}" --baseline "${ov_bl}" --fail-on-over-budget --override-stage "unseen_proc:total_ms=100" ) 2>&1 )"; then
        obt_rc=0
    else
        obt_rc=$?
    fi
    if (( obt_rc != 2 )) || [[ "${obt_out}" != *"missing budget_ms"* ]]; then
        echo "SELF-TEST FAIL [override-unseen-budget-sab]: expected rc=2 missing budget_ms got rc=${obt_rc}: ${obt_out}" >&2
        return 1
    fi
    echo "PASS [override-total-pos+sab]: stale over_budget=true + live 4000ms GREEN, clean + live 35000ms RED, conflict+missing-budget exit 2"
    # Positive + sabotage: --stage-max-ms fails passing runs exceeding tight per-target cap (A2-T17).
    local sm_out="" sm_rc=0
    if sm_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${ov_ok_log}" --baseline "${ov_bl}" --stage-max-ms "check_compliance:stage.gpu_contracts_gate=5000" ) 2>&1 )"; then
        sm_rc=0
    else
        sm_rc=$?
    fi
    (( sm_rc == 0 )) || { echo "SELF-TEST FAIL [positive-stage-max-ms]: expected rc=0 got ${sm_rc}: ${sm_out}" >&2; return 1; }
    if sm_out="$( ( trap - ERR; bash "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/process_efficiency_gate.sh" --repo "${DEFAULT_REPO_ROOT}" --log "${ov_ok_log}" --baseline "${ov_bl}" --stage-max-ms "check_compliance:stage.gpu_contracts_gate=100" ) 2>&1 )"; then
        sm_rc=0
    else
        sm_rc=$?
    fi
    if (( sm_rc == 0 )) || [[ "${sm_out}" != *"FAIL [stage-max-ms]"* ]]; then
        echo "SELF-TEST FAIL [sabotage-stage-max-ms]: expected RED got rc=${sm_rc}: ${sm_out}" >&2; return 1
    fi
    local sp_dir="${tmp_dir}/sp_repo"
    mkdir -p "${sp_dir}/tools/test_runner"
    printf 'module main\nfn f() {\n\t_ = os.execute("true") // allow-spawn: fixture\n}\n' > "${sp_dir}/tools/test_runner/ok.v"
    printf 'module main\nfn f() {\n\t// allow-spawn: prev-line fixture\n\t_ = os.execute("true")\n}\n' > "${sp_dir}/tools/test_runner/prev_ok.v"
    check_unannotated_spawns "${sp_dir}" >/dev/null 2>&1 || { echo "SELF-TEST FAIL [positive-check-spawns]: annotated spawn rejected" >&2; return 1; }
    printf 'module main\nfn f() {\n\t_ = os.execute("true")\n}\n' > "${sp_dir}/tools/test_runner/bad.v"
    if check_unannotated_spawns "${sp_dir}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [sabotage-check-spawns]: unannotated spawn not rejected" >&2; return 1
    fi
    echo "PASS [positive+sabotage-A2-T17]: --stage-max-ms + --check-spawns verified"

    echo "[PASS] process_efficiency_gate.sh --self-test (13 GREEN + 34 RED sabotage arms)"
}
