#!/usr/bin/env bash
# Self-test suite extracted from scripts/check_kernel_spills.sh.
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
