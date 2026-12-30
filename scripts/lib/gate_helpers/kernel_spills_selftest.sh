#!/usr/bin/env bash
# Self-test helpers extracted from scripts/check_kernel_spills.sh and
# scripts/gates/release_integrity/process_efficiency_gate.sh.
# Sourced exclusively when --self-test is requested.
set -o pipefail

_cks_run_self_test() {
    clean_res=$'arch = sm_120a\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:0 SHARED:1024 LOCAL:0\n'
    bad_stack=$'arch = sm_120a\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:16 SHARED:1024 LOCAL:0\n'
    bad_local=$'arch = sm_89\nFunction _Z24conv2d_3x3_s1_bf16_kernv:\n  REG:48 STACK:0 SHARED:1024 LOCAL:32\n'
    bad_diff=$'arch = sm_87\nFunction _Z22fa3_bf16_3stage_kernelv:\n  REG:96 STACK:8 SHARED:4096 LOCAL:0\n'
    multi_arch=$'arch = sm_87\nFunction _Z22fa3_bf16_3stage_kernelv:\n  REG:80 STACK:0 SHARED:4096 LOCAL:0\narch = sm_89\nFunction _Z25sage_attn2_3stage_kernelv:\n  REG:88 STACK:0 SHARED:4096 LOCAL:0\narch = sm_120a\nFunction _Z25svdquant_w4a4_dp4a_kernelv:\n  REG:72 STACK:0 SHARED:4096 LOCAL:0\n'
    clean_sass=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    bad_sass=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ MOV R4, RZ ;\n        /*0080*/ ACQBULK ;\n'

    printf '%s' "${clean_res}" | check_resource_stream "self-test-clean" >/dev/null
    if printf '%s' "${bad_stack}" | check_resource_stream "self-test-stack-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED STACK spill sabotage arm did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${bad_local}" | check_resource_stream "self-test-local-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED LOCAL spill sabotage arm did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${bad_diff}" | check_resource_stream "self-test-diff-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED diffusion (fa3_bf16_3stage_kernel) spill sabotage arm did not trigger" >&2
        exit 1
    fi
    multi_out="$(printf '%s' "${multi_arch}" | check_resource_stream "self-test-multi-arch")"
    for ak in sm_87 sm_89 sm_120a; do
        if ! awk -v pat="\\[${ak}\\].*STACK:0 LOCAL:0" 'BEGIN { ok = 0 } $0 ~ pat { ok = 1 } END { exit (ok ? 0 : 1) }' <<< "${multi_out}"; then
            echo "FAIL: self-test multi-arch output missing STACK:0 LOCAL:0 for ${ak}" >&2
            printf '%s\n' "${multi_out}" >&2
            exit 1
        fi
    done
    bad_unlisted_diff=$'arch = sm_89\nFunction _Z19custom_diff_mysteryv:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\n'
    if printf '%s' "${bad_unlisted_diff}" | check_resource_stream "self-test-unlisted-diff" "sm_89" 1 >/dev/null 2>&1; then
        echo "FAIL: self-test RED unlisted diffusion kernel spill (force_all_hot=1) did not trigger" >&2
        exit 1
    fi
    printf '%s' "${clean_sass}" | check_pdl_sass_stream "self-test-pdl-clean" "moe_exl3_down_accum_kernel" >/dev/null
    if printf '%s' "${bad_sass}" | check_pdl_sass_stream "self-test-pdl-bad" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL sabotage arm did not trigger" >&2
        exit 1
    fi
    # Exact anchored probe exemption tests
    exact_probe=$'arch = sm_120a\nFunction _Z32es_zero_stack_spill_probe_kernelPii:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:0 SHARED:0 LOCAL:0\n'
    spoof_probe_suf=$'arch = sm_120a\nFunction _Z37es_zero_stack_spill_probe_kernel_evilPii:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\n'
    spoof_probe_pre=$'arch = sm_120a\nFunction fake_es_zero_stack_spill_probe_kernel:\n  REG:64 STACK:0 SHARED:0 LOCAL:8\n'
    printf '%s' "${exact_probe}" | check_resource_stream "self-test-exact-probe" "sm_120a" 1 >/dev/null
    if printf '%s' "${spoof_probe_suf}" | check_resource_stream "self-test-spoof-probe-suf" "sm_120a" 1 >/dev/null 2>&1; then
        echo "FAIL: self-test RED spoofed suffix probe name was wrongly exempted" >&2
        exit 1
    fi
    if printf '%s' "${spoof_probe_pre}" | check_resource_stream "self-test-spoof-probe-pre" "sm_120a" 1 >/dev/null 2>&1; then
        echo "FAIL: self-test RED spoofed prefix probe name was wrongly exempted" >&2
        exit 1
    fi
    # PDL CFG reachability sabotage tests (unreachable LDG after BRA/EXIT or @!PT)
    pdl_bra_skip=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0020*/ BRA 0x0080 ;\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    pdl_false_pred=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ @!PT LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    pdl_after_exit=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0020*/ EXIT ;\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    pdl_cond_bra_ok=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0020*/ @P0 BRA 0x00c0 ;\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n        /*00c0*/ EXIT ;\n'
    if printf '%s' "${pdl_bra_skip}" | check_pdl_sass_stream "self-test-pdl-bra-skip" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL BRA-skipped unreachable LDG did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${pdl_false_pred}" | check_pdl_sass_stream "self-test-pdl-false-pred" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL @!PT LDG did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${pdl_after_exit}" | check_pdl_sass_stream "self-test-pdl-after-exit" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL post-EXIT unreachable LDG did not trigger" >&2
        exit 1
    fi
    printf '%s' "${pdl_cond_bra_ok}" | check_pdl_sass_stream "self-test-pdl-cond-bra-ok" "moe_exl3_down_accum_kernel" >/dev/null
    # Multi-arch directory matching checks (positive + sabotage RED)
    for ak in sm_87 sm_89 sm_120a; do
        if ! arch_dir_covers_key "sm_87_sm_89_sm_120" "${ak}"; then
            echo "FAIL: self-test multi-arch dir sm_87_sm_89_sm_120 should cover ${ak}" >&2
            exit 1
        fi
        if ! arch_dir_covers_key "$(arch_key_to_dir "${ak}")" "${ak}"; then
            echo "FAIL: self-test single-arch dir should cover ${ak}" >&2
            exit 1
        fi
    done
    if arch_dir_covers_key "sm_87_sm_89" "sm_120a"; then
        echo "FAIL: self-test RED sm_87_sm_89 wrongly matched sm_120a" >&2
        exit 1
    fi
    if arch_dir_covers_key "sm_1200" "sm_120a"; then
        echo "FAIL: self-test RED sm_1200 wrongly matched sm_120a" >&2
        exit 1
    fi
    # Multi-stream single-pass PDL check (positive + sabotage RED ensuring wide excludes dual)
    multi_pdl_ok=$'\t\tFunction : _Z26exl3_gemv_fast_wide_kernelv\n        /*0040*/ LDG.E.128 R4, [R2] ;\n        /*0080*/ ACQBULK ;\n\t\tFunction : _Z31exl3_gemv_fast_wide_dual_kernelv\n        /*0040*/ LDG.E.128 R4, [R2] ;\n        /*0080*/ ACQBULK ;\n'
    multi_pdl_dual_bad=$'\t\tFunction : _Z26exl3_gemv_fast_wide_kernelv\n        /*0040*/ LDG.E.128 R4, [R2] ;\n        /*0080*/ ACQBULK ;\n\t\tFunction : _Z31exl3_gemv_fast_wide_dual_kernelv\n        /*0040*/ MOV R4, RZ ;\n        /*0080*/ ACQBULK ;\n'
    multi_pdl_specs=$'gemv_exl3_wide\texl3_gemv_fast_wide\texl3_gemv_fast_wide_dual\ngemv_exl3_dual\texl3_gemv_fast_wide_dual\t'
    multi_pdl_out="$(printf '%s' "${multi_pdl_ok}" | check_pdl_sass_multi_stream "self-test-multi-pdl" "${multi_pdl_specs}")"
    if [[ "${multi_pdl_out}" != *"[PASS] self-test-multi-pdl:gemv_exl3_wide: 1 "* ]]; then
        echo "FAIL: self-test multi-stream PDL wide count mismatch" >&2
        printf '%s\n' "${multi_pdl_out}" >&2
        exit 1
    fi
    if printf '%s' "${multi_pdl_dual_bad}" | check_pdl_sass_multi_stream "self-test-multi-pdl-bad" "${multi_pdl_specs}" >/dev/null 2>&1; then
        echo "FAIL: self-test RED multi-stream PDL dual sabotage arm did not trigger" >&2
        exit 1
    fi
    # SHA256 receipt cache self-test (hit on unchanged .so + script, miss on 1-byte .so or script mutation, never cached on failure)
    rc_tmp="$(mktemp -d /tmp/es_spills_rc_st_XXXXXX)"
    TMP_DIRS+=("${rc_tmp}")
    mkdir -p "${rc_tmp}/repo/scripts/lib/gate_helpers" "${rc_tmp}/repo/build/lib/sm_89" "${rc_tmp}/bin"
    cp -f "${SCRIPT_DIR}/check_kernel_spills.sh" "${rc_tmp}/repo/scripts/check_kernel_spills.sh"
    cp -f "${SCRIPT_DIR}/lib/gate_helpers/kernel_spills_inspect.sh" "${rc_tmp}/repo/scripts/lib/gate_helpers/kernel_spills_inspect.sh"
    chmod +x "${rc_tmp}/repo/scripts/check_kernel_spills.sh"
    printf 'ELF_FAKE_SO_V1\n' > "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so"
    printf '0\n' > "${rc_tmp}/calls"
    cat > "${rc_tmp}/bin/cuobjdump" <<'MOCKEOF'
#!/usr/bin/env bash
set -euo pipefail
cnt_file="$(dirname "$0")/../calls"
c="$(cat "${cnt_file}")"
printf '%d\n' "$((c + 1))" > "${cnt_file}"
if [[ "${MOCK_SPILL_FAIL:-0}" -eq 1 ]]; then
    printf 'arch = sm_89\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:16 SHARED:0 LOCAL:0\n'
else
    printf 'arch = sm_89\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:0 SHARED:0 LOCAL:0\n'
fi
MOCKEOF
    chmod +x "${rc_tmp}/bin/cuobjdump"
    PATH="${rc_tmp}/bin:${PATH}" bash "${rc_tmp}/repo/scripts/check_kernel_spills.sh" "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so" >/dev/null
    [[ "$(cat "${rc_tmp}/calls")" -eq 1 ]] || { echo "FAIL: self-test receipt miss on first run expected 1 cuobjdump call" >&2; exit 1; }
    PATH="${rc_tmp}/bin:${PATH}" bash "${rc_tmp}/repo/scripts/check_kernel_spills.sh" "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so" >/dev/null
    [[ "$(cat "${rc_tmp}/calls")" -eq 1 ]] || { echo "FAIL: self-test receipt hit on unchanged .so should not re-run cuobjdump" >&2; exit 1; }
    printf 'ELF_FAKE_SO_V2\n' > "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so"
    PATH="${rc_tmp}/bin:${PATH}" bash "${rc_tmp}/repo/scripts/check_kernel_spills.sh" "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so" >/dev/null
    [[ "$(cat "${rc_tmp}/calls")" -eq 2 ]] || { echo "FAIL: self-test RED 1-byte .so mutation did not invalidate receipt" >&2; exit 1; }
    printf '\n# script mutation\n' >> "${rc_tmp}/repo/scripts/check_kernel_spills.sh"
    PATH="${rc_tmp}/bin:${PATH}" bash "${rc_tmp}/repo/scripts/check_kernel_spills.sh" "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so" >/dev/null
    [[ "$(cat "${rc_tmp}/calls")" -eq 3 ]] || { echo "FAIL: self-test RED script mutation did not invalidate receipt" >&2; exit 1; }
    printf 'ELF_FAKE_SO_V3\n' > "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so"
    if MOCK_SPILL_FAIL=1 PATH="${rc_tmp}/bin:${PATH}" bash "${rc_tmp}/repo/scripts/check_kernel_spills.sh" "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so" >/dev/null 2>&1; then
        echo "FAIL: self-test RED failing spill run should exit non-zero" >&2
        exit 1
    fi
    if MOCK_SPILL_FAIL=1 PATH="${rc_tmp}/bin:${PATH}" bash "${rc_tmp}/repo/scripts/check_kernel_spills.sh" "${rc_tmp}/repo/build/lib/sm_89/libes_kernels.so" >/dev/null 2>&1; then
        echo "FAIL: self-test RED failing spill run must never write a cached pass receipt" >&2
        exit 1
    fi
    [[ "$(cat "${rc_tmp}/calls")" -eq 5 ]] || { echo "FAIL: self-test RED failing runs must not cache (expected 5 calls, got $(cat "${rc_tmp}/calls"))" >&2; exit 1; }
    if ensure_cuda_inspect_bin; then
        "${CUDA_INSPECT_BIN}" --self-test >/dev/null
    fi
    echo "[PASS] check_kernel_spills.sh --self-test (9 GREEN incl. sm_87/sm_89/sm_120a + multi-arch dir + exact probe + cond BRA + multi-pdl + receipt cache + es-cuda-inspect + 16 RED sabotage arms)"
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

_peg_run_extra_selftests() {
    _PEG_ST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/es_peg_fvmax.XXXXXX")"
    trap 'rm -rf "${_PEG_SELF_TEST_TMP:-}" "${_PEG_ST_TMP:-}" "${_PEG_GOV_TMP:-}"' EXIT
    populate_structural_fixture "${_PEG_ST_TMP}"
    local _peg_ok_val="120"
    local _peg_bad_val="121"
    local _peg_var="FAST_VERIFY_MAX_SEC"
    local _peg_flag="--max-sec"
    printf '%s=%s bash scripts/fast_verify.sh --changed\n' "${_peg_var}" "${_peg_ok_val}" > "${_PEG_ST_TMP}/scripts/ok_env.sh"
    if ! check_efficiency_invariants "${_PEG_ST_TMP}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [fast-verify-max-sec-env-pos]: ${_peg_var}=${_peg_ok_val} rejected" >&2
        exit 1
    fi
    printf '%s=%s cmd; %s=%s cmd\n' "${_peg_var}" "${_peg_ok_val}" "${_peg_var}" "${_peg_bad_val}" > "${_PEG_ST_TMP}/scripts/bad_env.sh"
    local _peg_env_out="" _peg_env_rc=0
    if _peg_env_out="$(check_efficiency_invariants "${_PEG_ST_TMP}" 2>&1)"; then
        _peg_env_rc=0
    else
        _peg_env_rc=$?
    fi
    if (( _peg_env_rc == 0 )) || [[ "${_peg_env_out}" != *"${_peg_var}=${_peg_bad_val}"* ]]; then
        echo "SELF-TEST FAIL [fast-verify-max-sec-env-sab]: multi-token ${_peg_var}=${_peg_bad_val} did not fail RED (rc=${_peg_env_rc}): ${_peg_env_out}" >&2
        exit 1
    fi
    rm -f "${_PEG_ST_TMP}/scripts/bad_env.sh"
    printf 'bash scripts/fast_verify.sh %s %s; bash scripts/fast_verify.sh %s %s\n' "${_peg_flag}" "${_peg_ok_val}" "${_peg_flag}" "${_peg_bad_val}" > "${_PEG_ST_TMP}/scripts/bad_arg.sh"
    local _peg_arg_out="" _peg_arg_rc=0
    if _peg_arg_out="$(check_efficiency_invariants "${_PEG_ST_TMP}" 2>&1)"; then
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
    _PEG_GOV_TMP="$(mktemp -d "${TMPDIR:-/tmp}/es_peg_gov.XXXXXX")"
    populate_structural_fixture "${_PEG_GOV_TMP}"
    if ! check_orchestrator_governance "${_PEG_GOV_TMP}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [governance-pos]: clean governance fixture rejected" >&2
        exit 1
    fi
    _peg_gov_expect_red() {
        local label="$1" expected="$2" out="" rc=0
        if out="$(check_orchestrator_governance "${_PEG_GOV_TMP}" 2>&1)"; then
            rc=0
        else
            rc=$?
        fi
        if (( rc == 0 )) || [[ "${out}" != *"${expected}"* ]]; then
            echo "SELF-TEST FAIL [${label}]: expected RED containing '${expected}' (rc=${rc}): ${out}" >&2
            exit 1
        fi
        populate_structural_fixture "${_PEG_GOV_TMP}"
    }

    # Sabotage 1-4: policy docs missing overlapped validation or orchestrator read-only rules
    _peg_delete_lines_fixed "${_PEG_GOV_TMP}/AGENTS.md" 'OVERLAPPED PER-LANE VALIDATION'
    _peg_gov_expect_red "governance-sab-1" "AGENTS.md must enforce immediate overlapped per-lane validation"
    _peg_replace_all_fixed "${_PEG_GOV_TMP}/AGENTS.md" 'ORCHESTRATOR READ-ONLY' 'RELAXED'
    _peg_gov_expect_red "governance-sab-2" "AGENTS.md must enforce strict orchestrator read-only discipline"
    _peg_delete_lines_fixed "${_PEG_GOV_TMP}/.agents/rules/orchestrator-review.md" 'OVERLAPPED PER-LANE VALIDATION'
    _peg_gov_expect_red "governance-sab-3" "orchestrator-review.md must enforce immediate overlapped per-lane validation"
    _peg_delete_lines_fixed "${_PEG_GOV_TMP}/.agents/rules/orchestrator-review.md" 'ORCHESTRATOR READ-ONLY'
    _peg_gov_expect_red "governance-sab-4" "orchestrator-review.md must enforce strict orchestrator read-only discipline"

    # Sabotage 5-8: .agents/hooks.json missing, disabled, narrowed matcher, or /bin/true command
    rm -f "${_PEG_GOV_TMP}/.agents/hooks.json"
    _peg_gov_expect_red "governance-sab-5" "missing, empty, or unreadable .agents/hooks.json"
    _peg_replace_all_fixed "${_PEG_GOV_TMP}/.agents/hooks.json" '"enabled": true' '"enabled": false'
    _peg_gov_expect_red "governance-sab-6" "must enable orchestrator-readonly PreToolUse for all 5 tools"
    _peg_replace_all_fixed "${_PEG_GOV_TMP}/.agents/hooks.json" '"run_command"' '"other_tool"'
    _peg_gov_expect_red "governance-sab-7" "must enable orchestrator-readonly PreToolUse for all 5 tools"
    _peg_replace_all_fixed "${_PEG_GOV_TMP}/.agents/hooks.json" '../scripts/gates/release_integrity/orchestrator_readonly_hook.sh' '/bin/true'
    _peg_gov_expect_red "governance-sab-8" "command '/bin/true' resolves to"

    # Sabotage 9-13: hook/gate scripts missing, symlinked, or non-executable
    rm -f "${_PEG_GOV_TMP}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    _peg_gov_expect_red "governance-sab-9" "missing or empty scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    rm -f "${_PEG_GOV_TMP}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    ln -s "/bin/true" "${_PEG_GOV_TMP}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    _peg_gov_expect_red "governance-sab-10" "orchestrator_readonly_hook.sh must not be a symlink"
    chmod -x "${_PEG_GOV_TMP}/scripts/gates/release_integrity/orchestrator_readonly_hook.sh"
    _peg_gov_expect_red "governance-sab-11" "orchestrator_readonly_hook.sh must be executable"
    rm -f "${_PEG_GOV_TMP}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    _peg_gov_expect_red "governance-sab-12" "missing or empty scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    chmod -x "${_PEG_GOV_TMP}/scripts/gates/release_integrity/orchestrator_readonly_gate.sh"
    _peg_gov_expect_red "governance-sab-13" "orchestrator_readonly_gate.sh must be executable"

    # Sabotage 14-16: check_compliance.sh commented out, trailing # comment, or dead echo string
    printf '#!/usr/bin/env bash\n# "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"\necho "ok"\n' > "${_PEG_GOV_TMP}/scripts/check_compliance.sh"
    _peg_gov_expect_red "governance-sab-14" "scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution"
    printf '#!/usr/bin/env bash\necho "ok" # "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"\n' > "${_PEG_GOV_TMP}/scripts/check_compliance.sh"
    _peg_gov_expect_red "governance-sab-15" "scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution"
    printf '#!/usr/bin/env bash\necho "sib22:orchestrator_readonly_gate:scripts/gates/release_integrity/orchestrator_readonly_gate.sh"\n' > "${_PEG_GOV_TMP}/scripts/check_compliance.sh"
    _peg_gov_expect_red "governance-sab-16" "scripts/check_compliance.sh must wire active orchestrator_readonly_gate.sh execution"

    echo "SELF-TEST PASS [orchestrator-governance]: 1 GREEN + 16 RED sabotage arms verified"
}
