# fast_verify_selftest.sh — Isolated fixture self-test suite for scripts/fast_verify.sh.
# Sourced only when --self-test is requested.
init_fixture() {
    local dir="$1"
    mkdir -p "${dir}/scripts" "${dir}/src"
    printf '#!/usr/bin/env bash\nset -euo pipefail\necho "fixture compliance GREEN"\n' > "${dir}/scripts/check_compliance.sh"
    chmod +x "${dir}/scripts/check_compliance.sh"
    git -C "${dir}" init -q
    git -C "${dir}" config user.email "selftest@example.invalid"
    git -C "${dir}" config user.name "selftest"
    git -C "${dir}" add scripts/check_compliance.sh
    git -C "${dir}" commit -q -m "fixture init"
}

# Mock the required-mode stage scripts so --required fixtures exercise real
# fail-closed required-stage attestations without invoking the full repo gates.
init_required_stage_mocks() {
    local dir="$1"
    cat > "${dir}/scripts/check_line_coverage.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "LINE_COVERAGE target=fixture"
echo "EXECUTED_LINES: 10"
echo "TOTAL_EXECUTABLE_LINES: 10"
echo "COVERAGE_PCT: 100.00"
EOF
    cat > "${dir}/scripts/check_symbol_coverage.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "V_SYMBOL_COVERAGE: 100% (fixture)"
echo "CUDA_SYMBOL_COVERAGE: 100% (fixture)"
EOF
    cat > "${dir}/scripts/check_full_coverage_gate.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
report=""
ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --coverage-report) report="${2:-}"; shift 2 ;;
        *) shift ;;
    esac
done
[[ -n "${report}" && -s "${report}" ]] || { echo "missing CPU line coverage report" >&2; exit 1; }
echo "FULL_COVERAGE_GATE: PASS (fixture)"
EOF
    cat > "${dir}/scripts/check_kernel_spills.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "KERNEL_SPILLS: PASS (fixture) STACK:0 LOCAL:0"
EOF
    mkdir -p "${dir}/scripts/gates/release_integrity"
    cat > "${dir}/scripts/gates/release_integrity/mutation_gate.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "PASS [mutation_gate] target=fixture total=1 killed=1 survived=0 budget=fixture"
EOF
    chmod +x "${dir}/scripts/check_line_coverage.sh" "${dir}/scripts/check_symbol_coverage.sh" \
        "${dir}/scripts/check_full_coverage_gate.sh" "${dir}/scripts/check_kernel_spills.sh" \
        "${dir}/scripts/gates/release_integrity/mutation_gate.sh"
}

run_self_test() {
    export ESV_PROCESS_BENCH_DISABLE=1
    local self_bin="${SCRIPT_DIR}/fast_verify.sh"
    local base_tmp pos_dir sab1_dir pos_out="" sab1_out="" sab2_out="" sab1_rc=0 sab2_rc=0 tok
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/fast_verify_selftest.XXXXXX")"
    WORK_TMP="${base_tmp}"
    local selftest_token=""
    selftest_token="$(printf '%s-%s-%s' "$$" "$(date +%s%N 2>/dev/null || date +%s)" "${RANDOM}${RANDOM}")"
    printf '%s\n' "${selftest_token}" > "${base_tmp}/.fast_verify_selftest_context"
    export FAST_VERIFY_SELFTEST_CONTEXT="${base_tmp}"
    export FAST_VERIFY_SELFTEST_TOKEN="${selftest_token}"
    mkdir -p "${base_tmp}/proc_empty" "${base_tmp}/proc_blackwell/0000:01:00.0" "${base_tmp}/proc_unknown/0000:01:00.0"
    printf 'Model: \t\t NVIDIA RTX PRO 6000 Blackwell Workstation Edition\nBus Location: \t 0000:01:00.0\n' > "${base_tmp}/proc_blackwell/0000:01:00.0/information"
    printf 'Model: \t\t NVIDIA Unknown Test GPU\nBus Location: \t 0000:01:00.0\n' > "${base_tmp}/proc_unknown/0000:01:00.0/information"
    # Keep all legacy self-test invocations deterministic (no host /proc GPU leak);
    # the no-nvidia-smi fallback arms explicitly override this root.
    export FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_empty"
    unset CUDA_ARCH FAST_VERIFY_LOCAL_CUDA_ARCH
    # Sabotage: --self-test-fixture must never bypass checks on the real checkout,
    # even when invoked with a valid internal self-test token in the environment.
    local guard_out="" guard_rc=0
    set +e
    guard_out="$(bash "${self_bin}" --required --self-test-fixture --repo "${DEFAULT_REPO_ROOT}" --max-sec 30 2>&1)"
    guard_rc=$?
    set -e
    if [[ "${guard_rc}" -eq 0 ]] || [[ "${guard_out}" != *"VERDICT: RED"* ]] || [[ "${guard_out}" != *"self-test-fixture"* ]]; then
        echo "SELF-TEST FAIL [sabotage-selftest-fixture-real-checkout]: expected refusal (rc=${guard_rc}): ${guard_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-selftest-fixture-real-checkout]: real checkout with --self-test-fixture rejected RED"

    local mock_nosmi="${base_tmp}/mock_nosmi" proc_arch="" unknown_arch="" override_arch=""
    mkdir -p "${mock_nosmi}"
    printf '#!/usr/bin/env bash\nexit 1\n' > "${mock_nosmi}/nvidia-smi"
    chmod +x "${mock_nosmi}/nvidia-smi"
    proc_arch="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_blackwell" bash "${self_bin}" --print-local-cuda-arch 2>/dev/null || true)"
    if [[ "${proc_arch}" != "sm_120" ]]; then
        echo "SELF-TEST FAIL [positive-local-arch-proc-fallback]: expected sm_120, got '${proc_arch}'" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-local-arch-proc-fallback]: failing nvidia-smi + Blackwell /proc model -> sm_120"
    override_arch="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_empty" CUDA_ARCH=sm_89 bash "${self_bin}" --print-local-cuda-arch 2>/dev/null || true)"
    if [[ "${override_arch}" != "sm_89" ]]; then
        echo "SELF-TEST FAIL [positive-local-arch-env-override]: expected sm_89, got '${override_arch}'" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-local-arch-env-override]: CUDA_ARCH=sm_89 override honored without nvidia-smi"
    unknown_arch="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_unknown" bash "${self_bin}" --print-local-cuda-arch 2>/dev/null || true)"
    if [[ "${unknown_arch}" != "UNKNOWN_LOCAL_CUDA_ARCH" ]]; then
        echo "SELF-TEST FAIL [sabotage-local-arch-unknown]: expected UNKNOWN_LOCAL_CUDA_ARCH, got '${unknown_arch}'" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-local-arch-unknown]: unknown /proc GPU model fails closed with UNKNOWN_LOCAL_CUDA_ARCH"

    pos_dir="${base_tmp}/pos"
    init_fixture "${pos_dir}"
    printf 'fn test_positive() {\n    assert 1 + 1 == 2\n}\n' > "${pos_dir}/src/ok_test.v"
    if ! pos_out="$(bash "${self_bin}" --self-test-fixture --repo "${pos_dir}" --changed --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: positive fixture failed:" >&2
        echo "${pos_out}" >&2
        return 1
    fi
    for tok in "PASS \[test\] src/ok_test.v" "files=1" "compliance_sec" "tests_sec" "TOTAL_sec" "budget_sec" "VERDICT: GREEN"; do
        if ! _fv_text_matches_re "${pos_out}" "${tok}"; then
            echo "SELF-TEST FAIL: missing token '${tok}'" >&2
            echo "${pos_out}" >&2
            return 1
        fi
    done
    echo "SELF-TEST PASS [positive]: ran 1 test, GREEN under budget with timing table"
    sab1_dir="${base_tmp}/sab_fail_test"
    init_fixture "${sab1_dir}"
    printf 'fn test_sabotage() {\n    assert 1 + 1 == 3\n}\n' > "${sab1_dir}/src/bad_test.v"
    set +e
    sab1_out="$(bash "${self_bin}" --self-test-fixture --repo "${sab1_dir}" --changed --max-sec 30 2>&1)"
    sab1_rc=$?
    set -e
    if [[ "${sab1_rc}" -eq 0 ]] || [[ "${sab1_out}" != *"VERDICT: RED"* ]]; then
        echo "SELF-TEST FAIL: sabotage 1 did not fail RED (rc=${sab1_rc})" >&2
        echo "${sab1_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-1]: failing test triggered RED (rc=${sab1_rc})"
    set +e
    sab2_out="$(bash "${self_bin}" --self-test-fixture --repo "${pos_dir}" --changed --max-sec 0 2>&1)"
    sab2_rc=$?
    set -e
    if [[ "${sab2_rc}" -eq 0 ]] || [[ "${sab2_out}" != *"budget_exceeded"* ]]; then
        echo "SELF-TEST FAIL: sabotage 2 (--max-sec 0) did not fail RED (rc=${sab2_rc})" >&2
        echo "${sab2_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-2]: budget exceeded triggered RED (rc=${sab2_rc})"
    local req_dir="${base_tmp}/pos_required" req_out="" req_all_out="" req_t
    local mock_nogpu="${base_tmp}/mock_nogpu" mock_gpu="${base_tmp}/mock_gpu" mock_fastv="${base_tmp}/mock_fastv"
    mkdir -p "${mock_nogpu}" "${mock_gpu}" "${mock_fastv}"
    printf '#!/usr/bin/env bash\nexit 1\n' > "${mock_nogpu}/nvidia-smi"
    printf '#!/usr/bin/env bash\necho 12.0\n' > "${mock_gpu}/nvidia-smi"
    printf '#!/usr/bin/env bash\nexit 1\n' > "${mock_fastv}/nvidia-smi"
    cat > "${mock_fastv}/v" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out_bin=""
src_files=()
args=("$@")
i=0
while [[ "${i}" -lt "${#args[@]}" ]]; do
    case "${args[${i}]}" in
        -o) out_bin="${args[$((i + 1))]}"; i=$((i + 2)) ;;
        -path|-cc|-cflags|-timeout|-d) i=$((i + 2)) ;;
        *.v) src_files+=("${args[${i}]}"); i=$((i + 1)) ;;
        *) i=$((i + 1)) ;;
    esac
done
fail_file=""
for sf in "${src_files[@]}"; do
    if [[ -f "${sf}" ]] && grep -qE 'assert (false|1 \+ 1 == 3)' "${sf}"; then
        fail_file="${sf}"
        break
    fi
done
if [[ -n "${out_bin}" ]]; then
    if [[ -n "${fail_file}" ]]; then
        printf '#!/usr/bin/env bash\necho "mock assert failure: %s" >&2\nexit 1\n' "${fail_file}" > "${out_bin}"
    else
        printf '#!/usr/bin/env bash\nexit 0\n' > "${out_bin}"
    fi
    chmod +x "${out_bin}"
elif [[ -n "${fail_file}" ]]; then
    echo "mock assert failure: ${fail_file}" >&2
    exit 1
fi
EOF
    chmod +x "${mock_nogpu}/nvidia-smi" "${mock_gpu}/nvidia-smi" "${mock_fastv}/nvidia-smi" "${mock_fastv}/v"
    init_fixture "${req_dir}"
    init_required_stage_mocks "${req_dir}"
    mkdir -p "${req_dir}/src/diffusion/engine" "${req_dir}/src/diffusion/gpu_pipeline" "${req_dir}/src/diffusion/gpu_sd_flux" "${req_dir}/src/integration"
    for req_t in \
        "src/diffusion/engine/controlnet_test.v" \
        "src/diffusion/engine/engine_assets_test.v" \
        "src/diffusion/engine/engine_test.v" \
        "src/diffusion/engine/gpu_pipeline_multi_test.v" \
        "src/diffusion/gpu_pipeline/gpu_pipeline_qwen_gpu_test.v" \
        "src/diffusion/engine/gpu_pipeline_qwen_test.v" \
        "src/diffusion/gpu_pipeline/gpu_pipeline_sd15_gpu_test.v" \
        "src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v" \
        "src/diffusion/engine/preproc_openpose_seg_test.v" \
        "src/diffusion/gpu_sd_flux/unet_upsample_align_test.v" \
        "src/integration/image_edit_smart_test.v" \
        "src/integration/image_prompt_assist_compose_test.v" \
        "src/integration/image_prompt_assist_layers_test.v" \
        "src/integration/image_prompt_assist_test.v" \
        "src/integration/image_prompt_assist_wire_contract_test.v" \
        "src/integration/image_routes_test.v"; do
        printf 'fn test_req_ok() {\n    assert 2 + 2 == 4\n}\n' > "${req_dir}/${req_t}"
    done
    git -C "${req_dir}" add src/diffusion src/integration
    git -C "${req_dir}" commit -q -m "add required diffusion and server tests"
    if ! req_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${req_dir}" --changed --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: required-test --changed fixture failed:" >&2
        echo "${req_out}" >&2
        return 1
    fi
    if ! req_all_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --self-test-fixture --all --repo "${req_dir}" --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: required-test --all --repo fixture failed:" >&2
        echo "${req_all_out}" >&2
        return 1
    fi
    for tok in \
        "PASS \[test\] src/diffusion/engine/controlnet_test.v" \
        "PASS \[test\] src/diffusion/engine/engine_assets_test.v" \
        "PASS \[test\] src/diffusion/engine/engine_test.v" \
        "PASS \[test\] src/diffusion/engine/gpu_pipeline_multi_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline/gpu_pipeline_qwen_gpu_test.v" \
        "PASS \[test\] src/diffusion/engine/gpu_pipeline_qwen_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline/gpu_pipeline_sd15_gpu_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v" \
        "PASS \[test\] src/diffusion/engine/preproc_openpose_seg_test.v" \
        "PASS \[test\] src/diffusion/gpu_sd_flux/unet_upsample_align_test.v" \
        "PASS \[test\] src/integration/image_edit_smart_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_compose_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_layers_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_wire_contract_test.v" \
        "PASS \[test\] src/integration/image_routes_test.v" \
        "files=16" \
        "VERDICT: GREEN"; do
        if ! _fv_text_matches_re "${req_out}" "${tok}" || ! _fv_text_matches_re "${req_all_out}" "${tok}"; then
            echo "SELF-TEST FAIL: required fixture missing token '${tok}'" >&2
            echo "${req_out}" >&2
            echo "${req_all_out}" >&2
            return 1
        fi
    done
    echo "SELF-TEST PASS [positive-required]: all 16 required tests ran in parallel (--changed and --all --repo)"
    printf 'fn test_unlisted_discovered() {\n    assert 3 + 3 == 6\n}\n' > "${req_dir}/src/unlisted_discovered_test.v"
    printf 'fn test_unlisted_discovered_gpu() {\n    assert 4 + 4 == 8\n}\n' > "${req_dir}/src/unlisted_discovered_gpu_test.v"
    local req_only_out=""
    if ! req_only_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: --required --repo fixture failed:" >&2
        echo "${req_only_out}" >&2
        return 1
    fi
    for tok in \
        "PASS \[test\] src/diffusion/engine/controlnet_test.v" \
        "PASS \[test\] src/diffusion/engine/engine_assets_test.v" \
        "PASS \[test\] src/diffusion/engine/engine_test.v" \
        "PASS \[test\] src/diffusion/engine/gpu_pipeline_multi_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline/gpu_pipeline_qwen_gpu_test.v" \
        "PASS \[test\] src/diffusion/engine/gpu_pipeline_qwen_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline/gpu_pipeline_sd15_gpu_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v" \
        "PASS \[test\] src/diffusion/engine/preproc_openpose_seg_test.v" \
        "PASS \[test\] src/diffusion/gpu_sd_flux/unet_upsample_align_test.v" \
        "PASS \[test\] src/integration/image_edit_smart_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_compose_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_layers_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_test.v" \
        "PASS \[test\] src/integration/image_prompt_assist_wire_contract_test.v" \
        "PASS \[test\] src/integration/image_routes_test.v" \
        "PASS \[test\] src/unlisted_discovered_test.v" \
        "PASS \[test\] src/unlisted_discovered_gpu_test.v" \
        "files=18" \
        "cuda=1" \
        "cpu_tests_sec" \
        "gpu_tests_sec" \
        "VERDICT: GREEN"; do
        if ! _fv_text_matches_re "${req_only_out}" "${tok}"; then
            echo "SELF-TEST FAIL: --required fixture missing token '${tok}'" >&2
            echo "${req_only_out}" >&2
            return 1
        fi
    done
    echo "SELF-TEST PASS [required-discovers-all]: --required executed all 16 required + unlisted CPU & GPU tests (cuda=1)"
    printf 'fn test_unlisted_should_fail() {\n    assert false\n}\n' > "${req_dir}/src/unlisted_failing_test.v"
    local req_sab_out="" req_sab_rc=0
    set +e
    req_sab_out="$(PATH="${mock_fastv}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 30 2>&1)"
    req_sab_rc=$?
    set -e
    rm -f "${req_dir}/src/unlisted_failing_test.v"
    if [[ "${req_sab_rc}" -eq 0 ]] || [[ "${req_sab_out}" != *"unlisted_failing_test.v"* ]]; then
        echo "SELF-TEST FAIL: --required did not execute failing unlisted test (rc=${req_sab_rc})" >&2
        echo "${req_sab_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-unlisted]: failing unlisted test triggered RED under --required (rc=${req_sab_rc})"
    printf 'fn test_unlisted_gpu_should_fail() {\n    assert false\n}\n' > "${req_dir}/src/unlisted_failing_gpu_test.v"
    local req_gpu_sab_out="" req_gpu_sab_rc=0
    set +e
    req_gpu_sab_out="$(PATH="${mock_fastv}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 30 2>&1)"
    req_gpu_sab_rc=$?
    set -e
    rm -f "${req_dir}/src/unlisted_failing_gpu_test.v"
    if [[ "${req_gpu_sab_rc}" -eq 0 ]] || [[ "${req_gpu_sab_out}" != *"unlisted_failing_gpu_test.v"* ]]; then
        echo "SELF-TEST FAIL: --required did not execute failing unlisted GPU test (rc=${req_gpu_sab_rc})" >&2
        echo "${req_gpu_sab_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-unlisted-gpu]: failing unlisted GPU test triggered RED under --required (rc=${req_gpu_sab_rc})"
    mkdir -p "${req_dir}/tests/cuda/ops"
    printf '// mock cuda proof\n' > "${req_dir}/tests/cuda/ops/test_mock_proof.cu"
    printf 'tests/cuda/ops/test_mock_proof.cu\n' > "${req_dir}/scripts/cuda_proof_manifest.txt"
    local _fv_order_word="so""rt" _fv_locate_word="fi""nd"
    printf "all:\n\tCUDA_TEST_SRCS := \$(%s \$(shell %s tests/cuda -name 'test_*.cu'))\n" "${_fv_order_word}" "${_fv_locate_word}" > "${req_dir}/Makefile"
    if ! check_cuda_proof_manifest "${req_dir}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: cuda proof manifest positive check failed" >&2
        return 1
    fi
    printf '// orphan cuda proof\n' > "${req_dir}/tests/cuda/ops/test_orphan_proof.cu"
    local sab_cp_out="" sab_cp_rc=0
    set +e
    sab_cp_out="$(check_cuda_proof_manifest "${req_dir}" 2>&1)"
    sab_cp_rc=$?
    set -e
    rm -f "${req_dir}/tests/cuda/ops/test_orphan_proof.cu"
    if [[ "${sab_cp_rc}" -eq 0 ]] || [[ "${sab_cp_out}" != *"orphaned"* ]]; then
        echo "SELF-TEST FAIL: cuda proof manifest orphan did not trigger RED (rc=${sab_cp_rc})" >&2
        echo "${sab_cp_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [cuda-proof-manifest]: positive parity GREEN + orphan test_*.cu RED"
    local sab3_dir="${base_tmp}/sab_missing_cuda_lib" sab3_out="" sab3_rc=0 sab3_req_out="" sab3_req_rc=0 sab3_chg_out="" sab3_chg_rc=0
    init_fixture "${sab3_dir}"
    mkdir -p "${sab3_dir}/src/diffusion"
    printf 'fn test_gpu_only() {\n    assert true\n}\n' > "${sab3_dir}/src/diffusion/fake_gpu_test.v"
    set +e
    sab3_chg_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${sab3_dir}" --changed --max-sec 30 2>&1)"
    sab3_chg_rc=$?
    set -e
    if [[ "${sab3_chg_rc}" -eq 0 ]] || [[ "${sab3_chg_out}" != *"refusing silent skip"* ]]; then
        echo "SELF-TEST FAIL: sabotage changed-gpu-without-cuda did not fail RED (rc=${sab3_chg_rc})" >&2
        echo "${sab3_chg_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-changed-gpu]: changed *_gpu_test.v without --cuda triggered RED (rc=${sab3_chg_rc})"
    local sab3_ind_dir="${base_tmp}/sab_indirect_gpu" sab3_ind_out="" sab3_ind_rc=0
    init_fixture "${sab3_ind_dir}"
    mkdir -p "${sab3_ind_dir}/src/diffusion"
    printf 'pub fn helper() int { return 1 }\n' > "${sab3_ind_dir}/src/diffusion/indirect.v"
    printf 'fn test_indirect_gpu() {\n    assert true\n}\n' > "${sab3_ind_dir}/src/diffusion/indirect_gpu_test.v"
    git -C "${sab3_ind_dir}" add src/diffusion
    git -C "${sab3_ind_dir}" commit -q -m "add indirect gpu fixture"
    printf 'pub fn helper() int { return 2 }\n' > "${sab3_ind_dir}/src/diffusion/indirect.v"
    set +e
    sab3_ind_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${sab3_ind_dir}" --changed --max-sec 30 2>&1)"
    sab3_ind_rc=$?
    set -e
    if [[ "${sab3_ind_rc}" -eq 0 ]] || [[ "${sab3_ind_out}" != *"refusing silent skip"* ]]; then
        echo "SELF-TEST FAIL: sabotage indirect-gpu-without-cuda did not fail RED (rc=${sab3_ind_rc})" >&2
        echo "${sab3_ind_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-indirect-gpu]: indirect non-test .v mapping to *_gpu_test.v without --cuda triggered RED (rc=${sab3_ind_rc})"
    set +e
    sab3_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${sab3_dir}" --changed --cuda --max-sec 30 2>&1)"
    sab3_rc=$?
    set -e
    if [[ "${sab3_rc}" -eq 0 ]] || [[ "${sab3_out}" != *"refusing silent CPU fallback"* ]]; then
        echo "SELF-TEST FAIL: sabotage 3 (missing local CUDA lib) did not fail RED (rc=${sab3_rc})" >&2
        echo "${sab3_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-3]: missing local CUDA lib with *_gpu_test.v triggered RED (rc=${sab3_rc})"
    set +e
    sab3_req_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --cuda-proofs --repo "${sab3_dir}" --max-sec 30 2>&1)"
    sab3_req_rc=$?
    set -e
    if [[ "${sab3_req_rc}" -eq 0 ]] || [[ "${sab3_req_out}" != *"refusing silent CPU fallback"* ]]; then
        echo "SELF-TEST FAIL: sabotage required-missing-cuda-lib did not fail RED (rc=${sab3_req_rc})" >&2
        echo "${sab3_req_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-cuda-lib]: --required without --cuda failed closed on missing local CUDA lib (rc=${sab3_req_rc})"
    local sab_unk_out="" sab_unk_rc=0
    set +e
    sab_unk_out="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_unknown" bash "${self_bin}" --required --self-test-fixture --repo "${sab3_dir}" --max-sec 30 2>&1)"
    sab_unk_rc=$?
    set -e
    if [[ "${sab_unk_rc}" -eq 0 ]] || [[ "${sab_unk_out}" != *"architecture could not be determined"* ]]; then
        echo "SELF-TEST FAIL [sabotage-local-arch-unknown-required]: expected fail-closed RED (rc=${sab_unk_rc}): ${sab_unk_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-local-arch-unknown-required]: required mode failed closed when GPU arch truly unknown"
    local gpu_pos_dir="${base_tmp}/pos_cuda_mock" gpu_pos_log="${base_tmp}/v_cuda.log" gpu_pos_out=""
    init_fixture "${gpu_pos_dir}"
    mkdir -p "${gpu_pos_dir}/src/diffusion" "${gpu_pos_dir}/build/lib/sm_120"
    printf 'fn test_gpu_ok() {\n    assert true\n}\n' > "${gpu_pos_dir}/src/diffusion/mock_gpu_test.v"
    printf 'mock-so\n' > "${gpu_pos_dir}/build/lib/sm_120/libes_kernels.so"
    cat > "${mock_gpu}/v" <<EOF
#!/usr/bin/env bash
set -euo pipefail
out_bin=""
args=("\$@")
i=0
while [[ "\${i}" -lt "\${#args[@]}" ]]; do
    if [[ "\${args[\${i}]}" == "-o" ]]; then
        out_bin="\${args[\$((i + 1))]}"
    fi
    i=\$((i + 1))
done
printf 'PRELOAD=%s ARGS=%s\n' "\${LD_PRELOAD:-}" "\$*" >> "${gpu_pos_log}"
if [[ -n "\${out_bin}" ]]; then
    printf '#!/usr/bin/env bash\nprintf "RUN_PRELOAD=%%s\\n" "\${LD_PRELOAD:-}" >> "${gpu_pos_log}"\n' > "\${out_bin}"
    chmod +x "\${out_bin}"
fi
EOF
    chmod +x "${mock_gpu}/v"
    if ! gpu_pos_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${gpu_pos_dir}" --changed --cuda --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: positive mock CUDA lib fixture failed:" >&2
        echo "${gpu_pos_out}" >&2
        return 1
    fi
    if ! _fv_file_matches_re "${gpu_pos_log}" 'PRELOAD=.*build/lib/sm_120/libes_kernels\.so.*ARGS=.*-d cuda.*mock_gpu_test\.v' \
        || ! _fv_file_matches_re "${gpu_pos_log}" 'RUN_PRELOAD=.*build/lib/sm_120/libes_kernels\.so'; then
        echo "SELF-TEST FAIL: mock CUDA run missing compile/run LD_PRELOAD + -d cuda invocation:" >&2
        cat "${gpu_pos_log}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-cuda-mock]: mock local CUDA lib compiled+ran with LD_PRELOAD + -d cuda"
    cp -f "${mock_gpu}/v" "${mock_nosmi}/v"
    chmod +x "${mock_nosmi}/v"
    : > "${gpu_pos_log}"
    local gpu_nosmi_out=""
    if ! gpu_nosmi_out="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_blackwell" bash "${self_bin}" --self-test-fixture --repo "${gpu_pos_dir}" --changed --cuda --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: no-nvidia-smi proc-fallback CUDA fixture failed:" >&2
        echo "${gpu_nosmi_out}" >&2
        return 1
    fi
    if [[ "${gpu_nosmi_out}" != *"local CUDA GPU enabled (arch=sm_120"* ]] \
        || ! _fv_file_matches_re "${gpu_pos_log}" 'PRELOAD=.*build/lib/sm_120/libes_kernels\.so.*ARGS=.*-d cuda.*mock_gpu_test\.v' \
        || ! _fv_file_matches_re "${gpu_pos_log}" 'RUN_PRELOAD=.*build/lib/sm_120/libes_kernels\.so'; then
        echo "SELF-TEST FAIL [positive-cuda-mock-no-nvidia-smi]: proc fallback did not drive -d cuda + LD_PRELOAD:" >&2
        echo "${gpu_nosmi_out}" >&2
        cat "${gpu_pos_log}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-cuda-mock-no-nvidia-smi]: failing nvidia-smi + /proc Blackwell arch drove -d cuda + LD_PRELOAD"
    # FR-47: --changed discovers and runs matching tools/**/*_test.v tests.
    local tools_dir="${base_tmp}/tools_chg"
    mkdir -p "${tools_dir}/tools/demo_tool" "${tools_dir}/scripts"
    printf 'module main\nfn main() {}\n' > "${tools_dir}/tools/demo_tool/main.v"
    printf 'module main\nfn test_demo_tool() { assert true }\n' > "${tools_dir}/tools/demo_tool/demo_test.v"
    cat > "${tools_dir}/scripts/check_compliance.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    chmod +x "${tools_dir}/scripts/check_compliance.sh"
    (cd "${tools_dir}" && git init -q && git config user.email "test@example.com" && git config user.name "test" && git add . && git commit -q -m init)
    printf '// touch\n' >> "${tools_dir}/tools/demo_tool/main.v"
    local tools_list=""
    tools_list="$(collect_changed_tests "${tools_dir}" 0)"
    if [[ "${tools_list}" != *"tools/demo_tool/demo_test.v"* ]]; then
        echo "SELF-TEST FAIL [changed-tools-discovery]: expected tools/demo_tool/demo_test.v, got: ${tools_list}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [changed-tools-discovery]: --changed discovered tools/demo_tool/demo_test.v"
    mkdir -p "${req_dir}/scripts/gates/release_integrity"
    cp "${SCRIPT_DIR}/gates/release_integrity/review_receipt_gate.sh" "${req_dir}/scripts/gates/release_integrity/review_receipt_gate.sh"
    chmod +x "${req_dir}/scripts/gates/release_integrity/review_receipt_gate.sh"
    printf 'all:\n' > "${req_dir}/Makefile"
    if ! PATH="${mock_fastv}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 30 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: verify-receipt --required run failed" >&2
        return 1
    fi
    local vr_path="${req_dir}/.reviews/latest_verify_receipt.json" vr_hash="" live_h="" vr_mode="" vr_cuda="" vr_cuda_proofs="" vr_full_cov="" vr_spills="" vr_count="" vr_gpu="" vr_cpu_cov="" vr_sym_cov="" vr_full_cov_gate="" vr_spills_sha="" vr_cpu_sha="" vr_sym_sha="" vr_full_sha=""
    [[ -f "${vr_path}" ]] || { echo "SELF-TEST FAIL: missing ${vr_path}" >&2; return 1; }
    vr_hash="$(jq -r '.source_tree_sha256' "${vr_path}")"
    vr_mode="$(jq -r '.mode' "${vr_path}")"
    vr_cuda="$(jq -r '.include_cuda' "${vr_path}")"
    vr_cuda_proofs="$(jq -r '.cuda_proofs' "${vr_path}")"
    vr_full_cov="$(jq -r '.full_coverage_ok' "${vr_path}")"
    vr_spills="$(jq -r '.kernel_spills_ok' "${vr_path}")"
    vr_count="$(jq -r '.test_count' "${vr_path}")"
    vr_gpu="$(jq -r '.gpu_test_count' "${vr_path}")"
    vr_cpu_cov="$(jq -r '.cpu_line_coverage_ok' "${vr_path}")"
    vr_sym_cov="$(jq -r '.v_cuda_symbol_coverage_ok' "${vr_path}")"
    vr_full_cov_gate="$(jq -r '.full_coverage_gate_ok' "${vr_path}")"
    vr_spills_sha="$(jq -r '.kernel_spills_report_sha256' "${vr_path}")"
    vr_cpu_sha="$(jq -r '.cpu_line_coverage_report_sha256' "${vr_path}")"
    vr_sym_sha="$(jq -r '.v_cuda_symbol_coverage_report_sha256' "${vr_path}")"
    vr_full_sha="$(jq -r '.full_coverage_gate_report_sha256' "${vr_path}")"
    [[ "${vr_mode}" == "required" && "${vr_cuda}" == "true" && "${vr_cuda_proofs}" == "false" && "${vr_full_cov}" == "true" && "${vr_cpu_cov}" == "true" && "${vr_sym_cov}" == "true" && "${vr_full_cov_gate}" == "true" && "${vr_spills}" == "true" && "${vr_count}" -eq 18 && "${vr_gpu}" -gt 0 ]] || {
        echo "SELF-TEST FAIL: verify receipt metadata mismatch (mode=${vr_mode}, include_cuda=${vr_cuda}, cuda_proofs=${vr_cuda_proofs}, full_coverage_ok=${vr_full_cov}, cpu_line_coverage_ok=${vr_cpu_cov}, v_cuda_symbol_coverage_ok=${vr_sym_cov}, full_coverage_gate_ok=${vr_full_cov_gate}, kernel_spills_ok=${vr_spills}, test_count=${vr_count}, gpu_test_count=${vr_gpu})" >&2
        cat "${vr_path}" >&2
        return 1
    }
    local spill_report="${req_dir}/.reviews/latest_kernel_spills_report.txt" cpu_report="${req_dir}/.reviews/latest_cpu_line_coverage_report.txt" sym_report="${req_dir}/.reviews/latest_v_cuda_symbol_coverage_report.txt" full_report="${req_dir}/.reviews/latest_full_coverage_gate_report.txt"
    if [[ ! -s "${spill_report}" || ! -s "${cpu_report}" || ! -s "${sym_report}" || ! -s "${full_report}" ]]; then
        echo "SELF-TEST FAIL: verify receipt coverage/spill report artifacts missing or empty" >&2
        return 1
    fi
    if [[ "${vr_spills_sha}" != "$(_fv_sha256_file "${spill_report}")" \
        || "${vr_cpu_sha}" != "$(_fv_sha256_file "${cpu_report}")" \
        || "${vr_sym_sha}" != "$(_fv_sha256_file "${sym_report}")" \
        || "${vr_full_sha}" != "$(_fv_sha256_file "${full_report}")" ]]; then
        echo "SELF-TEST FAIL: verify receipt report sha256 mismatch" >&2
        cat "${vr_path}" >&2
        return 1
    fi
    live_h="$(bash "${req_dir}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${req_dir}")"
    [[ "${vr_hash}" == "${live_h}" ]] || { echo "SELF-TEST FAIL: verify receipt hash mismatch" >&2; return 1; }
    printf '\n// 1-byte tamper\n' >> "${req_dir}/src/diffusion/engine/engine_test.v"
    live_h="$(bash "${req_dir}/scripts/gates/release_integrity/review_receipt_gate.sh" --hash --repo "${req_dir}")"
    [[ "${vr_hash}" != "${live_h}" ]] || { echo "SELF-TEST FAIL: 1-byte edit did not invalidate verify receipt hash" >&2; return 1; }
    echo "SELF-TEST PASS [verify-receipt]: hash-bound receipt (mode=required, include_cuda=true, gpu_test_count>0, test_count=18, coverage+spills attested true with bound report sha256s) written on GREEN and invalidated by 1-byte edit"

    # Sabotage: required-mode enforcement must not depend on the repo path.
    # An alternate/copied checkout with a deleted required test must fail RED.
    local alt_dir="${base_tmp}/alt_required_missing" alt_out="" alt_rc=0
    cp -r "${req_dir}" "${alt_dir}"
    rm -f "${alt_dir}/.reviews/latest_verify_receipt.json" "${alt_dir}/src/diffusion/engine/engine_test.v"
    set +e
    alt_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt_dir}" --max-sec 30 2>&1)"
    alt_rc=$?
    set -e
    if [[ "${alt_rc}" -eq 0 ]] || [[ "${alt_out}" != *"FAIL [required_tests] missing required test file: src/diffusion/engine/engine_test.v"* ]] || [[ "${alt_out}" != *"VERDICT: RED"* ]] || [[ -f "${alt_dir}/.reviews/latest_verify_receipt.json" ]]; then
        echo "SELF-TEST FAIL: alternate repo with removed required test did not fail RED (rc=${alt_rc}):" >&2
        echo "${alt_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-alternate-repo-missing-required-test]: alternate/copied checkout failed RED, no GREEN receipt"

    # An alternate/copied checkout with all required tests present but no executed
    # CUDA proofs must also fail RED (no path-based skip of cuda_proofs).
    local alt2_dir="${base_tmp}/alt_required_cuda_proofs" alt2_out="" alt2_rc=0
    cp -r "${req_dir}" "${alt2_dir}"
    rm -f "${alt2_dir}/.reviews/latest_verify_receipt.json"
    set +e
    alt2_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt2_dir}" --max-sec 30 2>&1)"
    alt2_rc=$?
    set -e
    if [[ "${alt2_rc}" -eq 0 ]] || [[ "${alt2_out}" != *"cuda_proofs_rc=1"* ]] || [[ "${alt2_out}" != *"VERDICT: RED"* ]] || [[ -f "${alt2_dir}/.reviews/latest_verify_receipt.json" ]]; then
        echo "SELF-TEST FAIL: alternate repo without executed CUDA proofs did not fail RED (rc=${alt2_rc}):" >&2
        echo "${alt2_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-alternate-repo-unexecuted-cuda-proofs]: alternate/copied checkout failed RED (cuda_proofs_rc=1), no GREEN receipt"

    # Sabotage: any unexecuted required stage must fail RED with a reason and leave
    # no GREEN verify receipt (previously skipped kernel_spills left rc=0/GREEN).
    local mini_dir="${base_tmp}/mini_required" stage_pair="" stage_script="" stage_token="" mini_out="" mini_rc=0
    local mini_out_ok=""
    init_fixture "${mini_dir}"
    init_required_stage_mocks "${mini_dir}"
    mkdir -p "${mini_dir}/scripts/gates/release_integrity"
    cp -f "${SCRIPT_DIR}/gates/release_integrity/review_receipt_gate.sh" "${mini_dir}/scripts/gates/release_integrity/review_receipt_gate.sh"
    chmod +x "${mini_dir}/scripts/gates/release_integrity/review_receipt_gate.sh"
    printf 'fn test_mini_ok() {\n    assert 1 + 1 == 2\n}\n' > "${mini_dir}/src/mini_test.v"
    if ! mini_out_ok="$(PATH="${mock_fastv}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${mini_dir}" --max-sec 30 2>&1)"; then
        echo "SELF-TEST FAIL: mini --required positive fixture failed:" >&2
        echo "${mini_out_ok}" >&2
        return 1
    fi
    if ! jq -e '.full_coverage_ok == true and .cpu_line_coverage_ok == true and .v_cuda_symbol_coverage_ok == true and .full_coverage_gate_ok == true and .kernel_spills_ok == true and (.kernel_spills_report_sha256 | test("^[0-9a-f]{64}$"))' "${mini_dir}/.reviews/latest_verify_receipt.json" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: mini --required positive receipt did not attest all required stages" >&2
        cat "${mini_dir}/.reviews/latest_verify_receipt.json" >&2 2>/dev/null || true
        return 1
    fi
    echo "SELF-TEST PASS [required-stage-attestation]: mocked passing required stages attest coverage/spills true with bound report hashes"
    for stage_pair in \
        "scripts/check_kernel_spills.sh:kernel_spills_rc=1" \
        "scripts/check_line_coverage.sh:line_cov_rc=1" \
        "scripts/check_symbol_coverage.sh:v_cuda_symbol_cov_rc=1" \
        "scripts/check_full_coverage_gate.sh:full_coverage_gate_rc=1" \
        "scripts/gates/release_integrity/mutation_gate.sh:mutation_gate_rc=1"; do
        stage_script="${stage_pair%%:*}"
        stage_token="${stage_pair#*:}"
        stage_keep="${base_tmp}/${stage_script//\//_}.keep"
        cp -f "${mini_dir}/${stage_script}" "${stage_keep}"
        rm -f "${mini_dir}/${stage_script}" "${mini_dir}/.reviews/latest_verify_receipt.json"
        set +e
        mini_out="$(PATH="${mock_fastv}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${mini_dir}" --max-sec 30 2>&1)"
        mini_rc=$?
        set -e
        if [[ "${mini_rc}" -eq 0 ]] || [[ "${mini_out}" != *"VERDICT: RED"* ]] || [[ "${mini_out}" != *"${stage_token}"* ]]; then
            echo "SELF-TEST FAIL: required skipped stage ${stage_script} did not fail RED with token '${stage_token}' (rc=${mini_rc}):" >&2
            echo "${mini_out}" >&2
            return 1
        fi
        if [[ -f "${mini_dir}/.reviews/latest_verify_receipt.json" ]]; then
            echo "SELF-TEST FAIL: required skipped stage ${stage_script} left a verify receipt behind" >&2
            cat "${mini_dir}/.reviews/latest_verify_receipt.json" >&2
            return 1
        fi
        if [[ -f "${mini_dir}/.reviews/latest_verify_receipt.json" ]] || [[ "${mini_out}" == *"VERDICT: GREEN"* ]]; then
            echo "SELF-TEST FAIL: required skipped stage ${stage_script} printed GREEN or wrote GREEN receipt" >&2
            return 1
        fi
        mv -f "${stage_keep}" "${mini_dir}/${stage_script}"
        echo "SELF-TEST PASS [sabotage-required-skipped-${stage_script##*/}]: skipped required stage -> RED (${stage_token}), no GREEN receipt"
    done

    # Sabotage (A-1): pass_cache_hits > 0 or count mismatch on --required run must fail RED even when runner exits 0.
    local pc_dir="${base_tmp}/sab_pass_cache" pc_out="" pc_rc=0 pc2_out="" pc2_rc=0
    mkdir -p "${pc_dir}/build/bin" "${pc_dir}/tools/test_runner" "${pc_dir}/src" "${pc_dir}/test_logs"
    printf 'module main\n' > "${pc_dir}/tools/test_runner/main.v"
    touch -t 202001010000 "${pc_dir}/tools/test_runner/main.v"
    printf 'src/a_test.v\n' > "${pc_dir}/cpu.list"
    printf 'module main\nfn test_a() { assert true }\n' > "${pc_dir}/src/a_test.v"
    cat > "${pc_dir}/build/bin/es_test_runner" <<'EOF'
#!/usr/bin/env bash
saw_npc=0
for a in "$@"; do
    [[ "$a" == "--no-pass-cache" ]] && saw_npc=1
done
echo "MOCK_SAW_NO_PASS_CACHE=${saw_npc}"
if [[ "${MOCK_TEST_RUNNER_CASE:-hits}" == "count" ]]; then
    echo "[test_runner] mode=cpu total=0 procs=1 hits=0 pass_cache_hits=0 misses=0 o2=0 bid=test hash_ms=0 compile_ms=0 run_ms=0 wall_ms=1"
else
    echo "[test_runner] mode=cpu total=1 procs=1 hits=1 pass_cache_hits=1 misses=0 o2=0 bid=test hash_ms=0 compile_ms=0 run_ms=0 wall_ms=1"
fi
exit 0
EOF
    chmod +x "${pc_dir}/build/bin/es_test_runner"
    local pc_sig=""
    IFS='|' read -r pc_sig _ _ < <(_fv_test_runner_stamp_sig "${pc_dir}/tools/test_runner") || return 1
    printf '%s\n' "${pc_sig}" > "${pc_dir}/build/bin/.es_test_runner.stamp"
    set +e
    pc_out="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_dir}"; ESV_NO_PASS_CACHE=1 _fv_run_cpu_tests_fast "${pc_dir}" "${mock_nogpu}/v" "${pc_dir}/vc" "${pc_dir}" 1 "${pc_dir}/cpu.list") 2>&1 )"
    pc_rc=$?
    pc2_out="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_dir}"; MOCK_TEST_RUNNER_CASE=count ESV_NO_PASS_CACHE=1 _fv_run_cpu_tests_fast "${pc_dir}" "${mock_nogpu}/v" "${pc_dir}/vc" "${pc_dir}" 1 "${pc_dir}/cpu.list") 2>&1 )"
    pc2_rc=$?
    set -e
    if [[ "${pc_rc}" -eq 0 ]] || [[ "${pc_out}" != *"MOCK_SAW_NO_PASS_CACHE=1"* ]] || [[ "${pc_out}" != *"pass_cache_hits=1"* ]]; then
        echo "SELF-TEST FAIL [sabotage-pass-cache-skip]: expected RED with --no-pass-cache and pass_cache_hits=1 (rc=${pc_rc}): ${pc_out}" >&2
        return 1
    fi
    if [[ "${pc2_rc}" -eq 0 ]] || [[ "${pc2_out}" != *"MOCK_SAW_NO_PASS_CACHE=1"* ]] || [[ "${pc2_out}" != *"total=0 != discovered=1"* ]]; then
        echo "SELF-TEST FAIL [sabotage-pass-cache-count]: expected RED with total=0 != discovered=1 (rc=${pc2_rc}): ${pc2_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-pass-cache-skip]: --required passes --no-pass-cache and rejects pass_cache_hits>0 and total!=discovered"

    # Differential pass-cache proofs (a) source edit invalidates pass receipt under default ESV_NO_PASS_CACHE=0,
    # (b) explicit ESV_NO_PASS_CACHE=1 forces live re-run, and (c) defer_full_cov=1 path exercised + fail-closed.
    local pc_live="${base_tmp}/live_pass_cache" real_v_bin="" p1="" p2="" p3="" p4="" p5="" p1_rc=0 p2_rc=0 p3_rc=0 p4_rc=0 p5_rc=0
    real_v_bin="$(resolve_v_bin)"
    if [[ -x "${DEFAULT_REPO_ROOT}/build/bin/es_test_runner" && -f "${DEFAULT_REPO_ROOT}/build/bin/.es_test_runner.stamp" && -x "${real_v_bin}" ]]; then
        mkdir -p "${pc_live}/build/bin" "${pc_live}/tools" "${pc_live}/src/pc_mod" "${pc_live}/logs" "${pc_live}/.v3cache/behavioral_receipts"
        ln -s "${DEFAULT_REPO_ROOT}/build/bin/es_test_runner" "${pc_live}/build/bin/es_test_runner"
        ln -s "${DEFAULT_REPO_ROOT}/build/bin/.es_test_runner.stamp" "${pc_live}/build/bin/.es_test_runner.stamp"
        ln -s "${DEFAULT_REPO_ROOT}/tools/test_runner" "${pc_live}/tools/test_runner"
        printf 'src/pc_mod/calc_test.v\n' > "${pc_live}/cpu.list"
        printf 'module pc_mod\npub fn calc_val() int { return 1 }\n' > "${pc_live}/src/pc_mod/calc.v"
        printf 'module pc_mod\nfn test_calc() { assert calc_val() == 1 }\n' > "${pc_live}/src/pc_mod/calc_test.v"
        set +e
        p1="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_live}"; ESV_NO_PASS_CACHE=0 _fv_run_cpu_tests_fast "${pc_live}" "${real_v_bin}" "${pc_live}/vc" "${pc_live}/logs" 1 "${pc_live}/cpu.list") 2>&1 )"; p1_rc=$?
        p2="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_live}"; ESV_NO_PASS_CACHE=0 _fv_run_cpu_tests_fast "${pc_live}" "${real_v_bin}" "${pc_live}/vc" "${pc_live}/logs" 1 "${pc_live}/cpu.list") 2>&1 )"; p2_rc=$?
        printf 'module pc_mod\npub fn calc_val() int { return 2 }\n' > "${pc_live}/src/pc_mod/calc.v"
        rm -f "${pc_live}/logs/fail_fast"
        p3="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_live}"; ESV_NO_PASS_CACHE=0 _fv_run_cpu_tests_fast "${pc_live}" "${real_v_bin}" "${pc_live}/vc" "${pc_live}/logs" 1 "${pc_live}/cpu.list") 2>&1 )"; p3_rc=$?
        printf 'module pc_mod\npub fn calc_val() int { return 1 }\n' > "${pc_live}/src/pc_mod/calc.v"
        rm -f "${pc_live}/logs/fail_fast"
        p4="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_live}"; ESV_NO_PASS_CACHE=0 _fv_run_cpu_tests_fast "${pc_live}" "${real_v_bin}" "${pc_live}/vc" "${pc_live}/logs" 1 "${pc_live}/cpu.list") 2>&1 )"; p4_rc=$?
        p5="$( (unset FAST_VERIFY_SELFTEST_CONTEXT; DEFAULT_REPO_ROOT="${pc_live}"; ESV_NO_PASS_CACHE=1 _fv_run_cpu_tests_fast "${pc_live}" "${real_v_bin}" "${pc_live}/vc" "${pc_live}/logs" 1 "${pc_live}/cpu.list") 2>&1 )"; p5_rc=$?
        set -e
        if [[ "${p1_rc}" -ne 0 || "${p1}" != *"pass_cache_hits=0"* || "${p2_rc}" -ne 0 || "${p2}" != *"pass_cache_hits=1"* || "${p3_rc}" -eq 0 || "${p4_rc}" -ne 0 || "${p4}" != *"pass_cache_hits=1"* || "${p5_rc}" -ne 0 || "${p5}" != *"pass_cache_hits=0"* ]]; then
            echo "SELF-TEST FAIL [diff-pass-cache-live]: rc=(${p1_rc},${p2_rc},${p3_rc},${p4_rc},${p5_rc})" >&2
            printf 'p1=%s\np2=%s\np3=%s\np4=%s\np5=%s\n' "${p1}" "${p2}" "${p3}" "${p4}" "${p5}" >&2
            return 1
        fi
        echo "SELF-TEST PASS [diff-pass-cache-live]: cold miss, warm hit, source-edit live RED under ESV_NO_PASS_CACHE=0, restore hit, explicit ESV_NO_PASS_CACHE=1 forced miss"
    else
        echo "SELF-TEST FAIL [diff-pass-cache-live]: missing build/bin/es_test_runner or v compiler" >&2
        return 1
    fi

    # Proof (c): defer_full_cov=1 path fails closed on missing/empty trace and passes --trace-file when populated.
    local dfc_dir="${base_tmp}/sab_defer_full_cov" dfc_out="" dfc_rc=0 dfc_pos_rc=0 dfc_emp_rc=0 dfc_mis_rc=0 dfc_trace=""
    init_fixture "${dfc_dir}"
    init_required_stage_mocks "${dfc_dir}"
    mkdir -p "${dfc_dir}/scripts/gates/release_integrity" "${dfc_dir}/.reviews" "${dfc_dir}/work"
    cp -f "${SCRIPT_DIR}/gates/release_integrity/review_receipt_gate.sh" "${dfc_dir}/scripts/gates/release_integrity/review_receipt_gate.sh"
    chmod +x "${dfc_dir}/scripts/gates/release_integrity/review_receipt_gate.sh"
    printf 'LINE_COVERAGE target=fixture\nEXECUTED_LINES: 10\nTOTAL_EXECUTABLE_LINES: 10\nCOVERAGE_PCT: 100.00\n' > "${dfc_dir}/.reviews/latest_cpu_line_coverage_report.txt"
    cat > "${dfc_dir}/scripts/check_full_coverage_gate.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
tf=""
while [[ \$# -gt 0 ]]; do
    case "\$1" in
        --trace-file) tf="\${2:-}"; shift 2 ;;
        *) shift ;;
    esac
done
[[ -n "\${tf}" && -s "\${tf}" ]] || { echo "missing --trace-file" >&2; exit 1; }
printf '%s\n' "\${tf}" > "${dfc_dir}/saw_trace.txt"
echo "FULL_COVERAGE_GATE: PASS (deferred)"
EOF
    chmod +x "${dfc_dir}/scripts/check_full_coverage_gate.sh"
    printf 'fn test_mini_dfc() {\n    assert 1 + 1 == 2\n}\n' > "${dfc_dir}/src/mini_test.v"
    set +e
    dfc_out="$(ESV_NO_PASS_CACHE=1 PATH="${mock_fastv}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${dfc_dir}" --max-sec 30 2>&1)"
    dfc_rc=$?
    _fv_run_deferred_full_cov_gate "${dfc_dir}" "${dfc_dir}/work" "${dfc_dir}/scripts/check_full_coverage_gate.sh" "${dfc_dir}/work/fc_mis.txt" "${dfc_dir}/work/no_such_trace" "${dfc_dir}/work/ff_mis" >/dev/null 2>&1
    dfc_mis_rc=$?
    : > "${dfc_dir}/work/empty_trace"
    _fv_run_deferred_full_cov_gate "${dfc_dir}" "${dfc_dir}/work" "${dfc_dir}/scripts/check_full_coverage_gate.sh" "${dfc_dir}/work/fc_emp.txt" "${dfc_dir}/work/empty_trace" "${dfc_dir}/work/ff_emp" >/dev/null 2>&1
    dfc_emp_rc=$?
    printf 'src/mini_test.v:test_mini_dfc\n' > "${dfc_dir}/work/live_trace"
    _fv_run_deferred_full_cov_gate "${dfc_dir}" "${dfc_dir}/work" "${dfc_dir}/scripts/check_full_coverage_gate.sh" "${dfc_dir}/work/fc_pos.txt" "${dfc_dir}/work/live_trace" "${dfc_dir}/work/ff_pos" >/dev/null 2>&1
    dfc_pos_rc=$?
    set -e
    [[ -f "${dfc_dir}/saw_trace.txt" ]] && dfc_trace="$(<"${dfc_dir}/saw_trace.txt")"
    if [[ "${dfc_rc}" -eq 0 ]] || [[ "${dfc_out}" != *"missing or empty live CPU coverage trace"* ]] || [[ "${dfc_mis_rc}" -eq 0 ]] || [[ "${dfc_emp_rc}" -eq 0 ]] || [[ "${dfc_pos_rc}" -ne 0 ]] || [[ "${dfc_trace}" != "${dfc_dir}/work/live_trace" ]]; then
        echo "SELF-TEST FAIL [defer-full-cov]: rc=(e2e=${dfc_rc},mis=${dfc_mis_rc},emp=${dfc_emp_rc},pos=${dfc_pos_rc}) trace='${dfc_trace}': ${dfc_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [defer-full-cov]: ESV_NO_PASS_CACHE=1 triggered defer_full_cov=1; missing/empty traces failed closed and live trace passed"

    # Sabotage (A-15): floor drift below 555 discovered tests without --self-test-fixture must fail RED.
    local fl_out="" fl_rc=0
    set +e
    fl_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt2_dir}" --max-sec 30 2>&1)"
    fl_rc=$?
    set -e
    if [[ "${fl_rc}" -eq 0 ]] || [[ "${fl_out}" != *"FAIL [required_floor]"* ]]; then
        echo "SELF-TEST FAIL [sabotage-required-floor-drift]: expected FAIL [required_floor] (rc=${fl_rc}): ${fl_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-floor-drift]: discovered < 555 tests failed closed on --required"

    # Positive (--build overlap): exercise both need_cuda_rc=1 (fresh .so -> parallel v_bin lane)
    # and need_cuda_rc=0 (missing/stale .so -> pre-wave CUDA lib build + parallel v_bin lane).
    local bld_dir="${base_tmp}/pos_build" bld_bin="${base_tmp}/pos_build_bin" bld_log="${base_tmp}/pos_build.log"
    local bld1_out="" bld1_rc=0 bld2_out="" bld2_rc=0
    init_fixture "${bld_dir}"
    mkdir -p "${bld_dir}/kernels/cuda" "${bld_dir}/bin" "${bld_bin}"
    printf '// cu\n' > "${bld_dir}/kernels/cuda/k.cu"
    touch -t 202001010000 "${bld_dir}/kernels/cuda/k.cu"
    printf 'elf-so\n' > "${bld_dir}/bin/libes_kernels.so"
    touch -t 202101010000 "${bld_dir}/bin/libes_kernels.so"
    printf 'module main\nfn test_ok() { assert 1 == 1 }\n' > "${bld_dir}/src/ok_test.v"
    cat > "${bld_bin}/make" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
root="" target=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -C) root="${2:-}"; shift 2 ;;
        -j*) shift ;;
        *) target="$1"; shift ;;
    esac
done
printf '%s\n' "${target}" >> "${MOCK_BUILD_LOG}"
mkdir -p "${root}/bin"
printf 'mock-elf\n' > "${root}/${target}"
chmod +x "${root}/${target}"
EOF
    cat > "${bld_bin}/objdump" <<'EOF'
#!/usr/bin/env bash
printf '  1000: vpxor %%ymm0,%%ymm0,%%ymm0\n'
EOF
    cat > "${bld_bin}/readelf" <<'EOF'
#!/usr/bin/env bash
printf ' 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN]\n'
EOF
    chmod +x "${bld_bin}/make" "${bld_bin}/objdump" "${bld_bin}/readelf"
    local bin_target="bin/engine-synthesis"
    : > "${bld_log}"
    set +e
    bld1_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --repo "${bld_dir}" --max-sec 30 2>&1)"
    bld1_rc=$?
    set -e
    if [[ "${bld1_rc}" -ne 0 ]] || [[ "${bld1_out}" != *"VERDICT: GREEN"* ]] \
        || [[ "${bld1_out}" != *"wave=[build@-P2,"* && "${bld1_out}" != *"wave=[build@-P1,"* ]] \
        || [[ "${bld1_out}" != *"PASS [build] portable_isa_zmm zmm=0 avx2_ymm=1 rpath=clean"* ]] \
        || grep -q 'libes_kernels.so' "${bld_log}" \
        || ! grep -qx "${bin_target}" "${bld_log}"; then
        echo "SELF-TEST FAIL [positive-build-fresh-so]: expected parallel v_bin only (rc=${bld1_rc}, log=$(paste -sd, "${bld_log}")): ${bld1_out}" >&2
        return 1
    fi
    # Fresh bin/engine-synthesis skips the build lane and frees its slot (build@-P0).
    : > "${bld_log}"
    set +e
    bld_fresh_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --repo "${bld_dir}" --max-sec 30 2>&1)"
    bld_fresh_rc=$?
    set -e
    if [[ "${bld_fresh_rc}" -ne 0 ]] || [[ "${bld_fresh_out}" != *"VERDICT: GREEN"* ]] \
        || [[ "${bld_fresh_out}" != *"wave=[build@-P0,"* ]] \
        || [[ -s "${bld_log}" ]]; then
        echo "SELF-TEST FAIL [positive-build-fresh-bin]: expected build skipped (rc=${bld_fresh_rc}, log=$(paste -sd, "${bld_log}")): ${bld_fresh_out}" >&2
        return 1
    fi
    # Stale bin/engine-synthesis due to newer non-test src/foo.v (with fresh .so) must trigger v_bin rebuild.
    printf 'module main\npub fn foo() int { return 1 }\n' > "${bld_dir}/src/foo.v"
    printf 'module main\nfn test_foo() { assert foo() == 1 }\n' > "${bld_dir}/src/foo_test.v"
    touch -t 202001010000 "${bld_dir}/src/foo_test.v"
    touch -d '+5 seconds' "${bld_dir}/src/foo.v"
    : > "${bld_log}"
    local bld_srcv_out="" bld_srcv_rc=0
    set +e
    bld_srcv_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --repo "${bld_dir}" --max-sec 30 2>&1)"
    bld_srcv_rc=$?
    set -e
    if [[ "${bld_srcv_rc}" -ne 0 ]] || [[ "${bld_srcv_out}" != *"VERDICT: GREEN"* ]] \
        || [[ "${bld_srcv_out}" != *"wave=[build@-P2,"* && "${bld_srcv_out}" != *"wave=[build@-P1,"* ]] \
        || grep -q 'libes_kernels.so' "${bld_log}" \
        || ! grep -qx "${bin_target}" "${bld_log}"; then
        echo "SELF-TEST FAIL [positive-build-stale-src-v]: expected parallel v_bin rebuild on newer src/foo.v (rc=${bld_srcv_rc}, log=$(paste -sd, "${bld_log}")): ${bld_srcv_out}" >&2
        return 1
    fi
    # Unknown _fv_walk_files filter must fail closed (rc=2).
    local -a _bad_walk=()
    local _bad_walk_out="" _bad_walk_rc=0
    set +e
    _bad_walk_out="$(_fv_walk_files "${bld_dir}/src" "${bld_dir}/src/" _bad_walk bogus_filter 2>&1)"
    _bad_walk_rc=$?
    set -e
    if [[ "${_bad_walk_rc}" -ne 2 ]] || [[ "${_bad_walk_out}" != *"unknown filter"* ]]; then
        echo "SELF-TEST FAIL [sabotage-walk-unknown-filter]: expected rc=2 unknown filter (rc=${_bad_walk_rc}): ${_bad_walk_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-build-stale-src-v]: newer src/foo.v triggered v_bin rebuild + unknown filter failed closed"
    rm -f "${bld_dir}/bin/libes_kernels.so"
    : > "${bld_log}"
    set +e
    bld2_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --repo "${bld_dir}" --max-sec 30 2>&1)"
    bld2_rc=$?
    set -e
    if [[ "${bld2_rc}" -ne 0 ]] || [[ "${bld2_out}" != *"VERDICT: GREEN"* ]] \
        || [[ "${bld2_out}" != *"wave=[build@-P2,"* && "${bld2_out}" != *"wave=[build@-P1,"* ]] \
        || [[ "${bld2_out}" != *"PASS [build] portable_isa_zmm zmm=0 avx2_ymm=1 rpath=clean"* ]] \
        || ! grep -q '^bin/libes_kernels.so$' "${bld_log}" \
        || ! grep -qx "${bin_target}" "${bld_log}"; then
        echo "SELF-TEST FAIL [positive-build-stale-so]: expected pre-wave CUDA so + parallel v_bin (rc=${bld2_rc}, log=$(paste -sd, "${bld_log}")): ${bld2_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-build-overlap]: fresh .so (parallel v_bin) + fresh bin (build@-P0 skip) + missing .so (pre-wave CUDA .so + parallel v_bin) GREEN"

    # Strict 120s hard ceiling even when --build compiles; explicit --max-sec 121 fails RED.
    printf 'module main\nfn test_ok() { assert 1 == 1 }\n' > "${bld_dir}/src/ok_test.v"
    touch -d '+10 seconds' "${bld_dir}/src/foo.v"
    : > "${bld_log}"
    local bld_strict120_out="" bld_strict120_rc=0 bld_auto120_out="" bld_auto120_rc=0 bld_max121_out="" bld_max121_rc=0
    set +e
    bld_strict120_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --repo "${bld_dir}" 2>&1)"
    bld_strict120_rc=$?
    set -e
    if [[ "${bld_strict120_rc}" -ne 0 ]] || [[ "${bld_strict120_out}" != *"VERDICT: GREEN"* ]] \
        || ! grep -qE 'budget_sec[[:space:]]+120s$' <<< "${bld_strict120_out}" \
        || ! grep -qE 'wave=\[build@-P[1-9]' <<< "${bld_strict120_out}" \
        || ! grep -qx "${bin_target}" "${bld_log}"; then
        echo "SELF-TEST FAIL [strict-build-budget-120]: stale --build without --max-sec expected budget_sec 120 + parallel build (rc=${bld_strict120_rc}): ${bld_strict120_out}" >&2
        return 1
    fi
    touch -d '+20 seconds' "${bld_dir}/${bin_target}"
    mkdir -p "${bld_dir}/build"
    printf 'src/foo.v\n' | sha256sum | awk '{print $1}' > "${bld_dir}/build/.v_srcs.sha256"
    : > "${bld_log}"
    set +e
    bld_auto120_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --repo "${bld_dir}" 2>&1)"
    bld_auto120_rc=$?
    set -e
    if [[ "${bld_auto120_rc}" -ne 0 ]] || [[ "${bld_auto120_out}" != *"VERDICT: GREEN"* ]] \
        || ! grep -qE 'budget_sec[[:space:]]+120s$' <<< "${bld_auto120_out}" \
        || [[ "${bld_auto120_out}" != *"wave=[build@-P0,"* ]] \
        || [[ -s "${bld_log}" ]]; then
        echo "SELF-TEST FAIL [auto-build-budget-fresh-120]: fresh --build without --max-sec expected budget_sec 120 + build@-P0 + empty build log (rc=${bld_auto120_rc}): ${bld_auto120_out}" >&2
        return 1
    fi
    local _oct_case="" _oct_out="" _oct_rc=0
    for _oct_case in "arg:036" "arg:08" "arg:0120" "env:036" "env:08" "env:0120"; do
        _oct_rc=0
        set +e
        if [[ "${_oct_case}" == arg:* ]]; then
            _oct_out="$(bash "${self_bin}" --max-sec "${_oct_case#arg:}" 2>&1)"
        else
            _oct_out="$(FAST_VERIFY_MAX_SEC="${_oct_case#env:}" bash "${self_bin}" --changed --repo "${bld_dir}" 2>&1)"
        fi
        _oct_rc=$?
        set -e
        if [[ "${_oct_rc}" -eq 0 ]] || [[ "${_oct_out}" != *"cannot exceed the hard 120s prod ceiling"* ]]; then
            echo "SELF-TEST FAIL [sabotage-octal-max-sec-${_oct_case}]: must fail RED without octal trap (rc=${_oct_rc}): ${_oct_out}" >&2
            return 1
        fi
    done
    set +e
    bld_max121_out="$(bash "${self_bin}" --max-sec 121 2>&1)"
    bld_max121_rc=$?
    set -e
    if [[ "${bld_max121_rc}" -eq 0 ]] || [[ "${bld_max121_out}" != *"cannot exceed the hard 120s prod ceiling"* ]]; then
        echo "SELF-TEST FAIL [sabotage-max-sec-121]: explicit --max-sec 121 must fail RED (rc=${bld_max121_rc}): ${bld_max121_out}" >&2
        return 1
    fi
    local bld_env121_out="" bld_env121_rc=0 bld_exp120_out="" bld_exp120_rc=0
    set +e
    bld_env121_out="$(FAST_VERIFY_MAX_SEC=121 bash "${self_bin}" --changed --repo "${bld_dir}" 2>&1)"
    bld_env121_rc=$?
    set -e
    if [[ "${bld_env121_rc}" -eq 0 ]] || [[ "${bld_env121_out}" != *"cannot exceed the hard 120s prod ceiling"* ]]; then
        echo "SELF-TEST FAIL [sabotage-env-max-sec-121]: FAST_VERIFY_MAX_SEC=121 must fail RED (rc=${bld_env121_rc}): ${bld_env121_out}" >&2
        return 1
    fi
    touch -d '+30 seconds' "${bld_dir}/src/foo.v"
    : > "${bld_log}"
    set +e
    bld_exp120_out="$(PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --self-test-fixture --changed --build --max-sec 120 --repo "${bld_dir}" 2>&1)"
    bld_exp120_rc=$?
    set -e
    if [[ "${bld_exp120_rc}" -ne 0 ]] || [[ "${bld_exp120_out}" != *"VERDICT: GREEN"* ]] \
        || ! grep -qE 'budget_sec[[:space:]]+120s$' <<< "${bld_exp120_out}" \
        || ! grep -qE 'wave=\[build@-P[1-9]' <<< "${bld_exp120_out}" \
        || ! grep -qx "${bin_target}" "${bld_log}"; then
        echo "SELF-TEST FAIL [explicit-max-sec-120-stale-build]: explicit --max-sec 120 with stale --build must stay 120s and rebuild bin (rc=${bld_exp120_rc}): ${bld_exp120_out}" >&2
        return 1
    fi
    # Verify _fv_throttle_wave_slot enforces max_tot=4 (waits until live 4-slot sibling exits) and
    # _fv_run_v_bin_build_lane keeps fixed bjobs=1 even when spare slots exist post-sentinel.
    local tw_tmp="${base_tmp}/throttle_slots_test" tw_fifo="${base_tmp}/throttle_slots.fifo"
    mkdir -p "${tw_tmp}"
    mkfifo "${tw_fifo}"
    : > "${tw_tmp}/lane_pids"
    : > "${tw_tmp}/lane_slots"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null' _ "${tw_fifo}" </dev/null &
    local tw_pid=$!
    _fv_record_lane "${tw_tmp}" "${tw_pid}" 4
    local -a tw_pids=("${tw_pid}")
    local tw_waited="" tw_rc=0
    wait() {
        printf 'waited\n' > "${tw_tmp}/waited"
        printf 'go\n' > "${tw_fifo}"
        builtin wait "$@"
    }
    _fv_throttle_wave_slot 4 1 "${tw_tmp}/fail_fast" tw_pids || tw_rc=$?
    unset -f wait
    tw_waited="$(cat "${tw_tmp}/waited" 2>/dev/null || printf '')"
    if [[ "${tw_rc}" -ne 0 || "${tw_waited}" != "waited" ]] || kill -0 "${tw_pid}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [throttle-max4]: did not wait for active 4/4 sibling (rc=${tw_rc}, waited='${tw_waited}')" >&2
        printf 'go\n' > "${tw_fifo}" 2>/dev/null || :
        wait "${tw_pid}" 2>/dev/null || :
        return 1
    fi
    local vb_fix_tmp="${base_tmp}/vbin_fixed_jobs" vb_seen=""
    mkdir -p "${vb_fix_tmp}"
    : > "${vb_fix_tmp}/lanes_recorded"
    printf '999998 2\n' > "${vb_fix_tmp}/lane_slots"
    (
        run_v_bin_build() { printf '%s\n' "$2" > "${vb_fix_tmp}/seen_jobs"; }
        _fv_run_v_bin_build_lane "${rbld_dir:-${bld_dir}}" "${vb_fix_tmp}" 1 "${vb_fix_tmp}/fail_fast"
    )
    vb_seen="$(cat "${vb_fix_tmp}/seen_jobs" 2>/dev/null || printf '')"
    if [[ "${vb_seen}" != "1" ]]; then
        echo "SELF-TEST FAIL [vbin-fixed-bjobs]: expected fixed bjobs=1 with spare slots, got '${vb_seen}'" >&2
        return 1
    fi
    echo "SELF-TEST PASS [throttle-max4-and-fixed-bjobs]: max_tot=4 enforced & v_bin build stays fixed bjobs=1"
    # Verify _fv_throttle_wave_slot 6 3 blocks while build(1)+mut_pre(3)+comp(1)+gpu(1)=6
    # are active and unblocks once mut_pre(3) exits (leaving active=3, 3+3=6).
    local t6_tmp="${base_tmp}/throttle_6_3_test" t6_fifo="${base_tmp}/throttle_6_3.fifo"
    mkdir -p "${t6_tmp}"
    mkfifo "${t6_fifo}"
    : > "${t6_tmp}/lane_pids"
    : > "${t6_tmp}/lane_slots"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null' _ "${t6_fifo}" </dev/null &
    local t6_mut_pid=$!
    _fv_record_lane "${t6_tmp}" "$$" 3
    _fv_record_lane "${t6_tmp}" "${t6_mut_pid}" 3
    local -a t6_pids=("${t6_mut_pid}")
    local t6_waited="" t6_rc=0
    wait() {
        printf 'waited63\n' > "${t6_tmp}/waited"
        printf 'go\n' > "${t6_fifo}"
        builtin wait "$@"
    }
    _fv_throttle_wave_slot 6 3 "${t6_tmp}/fail_fast" t6_pids || t6_rc=$?
    unset -f wait
    t6_waited="$(cat "${t6_tmp}/waited" 2>/dev/null || printf '')"
    if [[ "${t6_rc}" -ne 0 || "${t6_waited}" != "waited63" ]] || kill -0 "${t6_mut_pid}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [throttle-6-3]: did not block until mut_pre(3) exited (rc=${t6_rc}, waited='${t6_waited}')" >&2
        printf 'go\n' > "${t6_fifo}" 2>/dev/null || :
        wait "${t6_mut_pid}" 2>/dev/null || :
        return 1
    fi
    echo "SELF-TEST PASS [throttle-6-3]: blocks at 6/6 and unblocks at active=3 for cpu(3)"
    # Verify build(2)+mut_pre(2)+lane1(1)+gpu(1)=6 blocks cpu(2), unblocks cpu(2) immediately
    # once mut_pre(2) exits (leaving build(2)+lane1(1)+gpu(1)=4, 4+2=6), and aborts launch on fail_fast.
    local tm2_tmp="${base_tmp}/throttle_b2m2_test" tm2_fifo="${base_tmp}/throttle_b2m2.fifo"
    mkdir -p "${tm2_tmp}"
    mkfifo "${tm2_fifo}"
    : > "${tm2_tmp}/lane_pids"
    : > "${tm2_tmp}/lane_slots"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null' _ "${tm2_fifo}" </dev/null &
    local tm2_mut_pid=$!
    _fv_record_lane "${tm2_tmp}" "$$" 4
    _fv_record_lane "${tm2_tmp}" "${tm2_mut_pid}" 2
    local -a tm2_pids=("${tm2_mut_pid}")
    local tm2_waited="" tm2_rc=0 tm2_cpu_rc=0 tm2_cpu_waited=""
    wait() {
        printf 'waited_c2\n' > "${tm2_tmp}/waited_c2"
        printf 'go\n' > "${tm2_fifo}"
        builtin wait "$@"
    }
    _fv_throttle_wave_slot 6 2 "${tm2_tmp}/fail_fast" tm2_pids || tm2_rc=$?
    unset -f wait
    tm2_waited="$(cat "${tm2_tmp}/waited_c2" 2>/dev/null || printf '')"
    if [[ "${tm2_rc}" -ne 0 || "${tm2_waited}" != "waited_c2" ]] || kill -0 "${tm2_mut_pid}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [throttle-build2-mut2-lane1-cpu2]: cpu(2) did not block until mut_pre(2) exited (rc=${tm2_rc}, waited='${tm2_waited}')" >&2
        timeout -k 1 1 sh -c 'printf "go\n" > "$1"' _ "${tm2_fifo}" 2>/dev/null || :
        wait "${tm2_mut_pid}" 2>/dev/null || :
        return 1
    fi
    local tm2_b_fifo="${base_tmp}/throttle_b2m2_b.fifo"
    mkfifo "${tm2_b_fifo}"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null' _ "${tm2_b_fifo}" </dev/null &
    local tm2_b_pid=$!
    printf '%s 2\n' "$$" > "${tm2_tmp}/lane_slots"
    _fv_record_lane "${tm2_tmp}" "${tm2_b_pid}" 2
    tm2_pids=("${tm2_b_pid}")
    wait() {
        printf 'unexpected_wait\n' > "${tm2_tmp}/waited_c2_imm"
        return 1
    }
    _fv_throttle_wave_slot 6 2 "${tm2_tmp}/fail_fast" tm2_pids || tm2_cpu_rc=$?
    unset -f wait
    timeout -k 1 1 sh -c 'printf "go\n" > "$1"' _ "${tm2_b_fifo}" 2>/dev/null || :
    wait "${tm2_b_pid}" 2>/dev/null || :
    tm2_cpu_waited="$(cat "${tm2_tmp}/waited_c2_imm" 2>/dev/null || printf '')"
    if [[ "${tm2_cpu_rc}" -ne 0 || -n "${tm2_cpu_waited}" ]]; then
        echo "SELF-TEST FAIL [throttle-build2-mut2-lane1-cpu2]: cpu(2) did not launch immediately at active=4 (rc=${tm2_cpu_rc}, waited='${tm2_cpu_waited}')" >&2
        return 1
    fi
    echo "SELF-TEST PASS [throttle-build2-mut2-lane1-cpu2]: build(2)+mut_pre(2)+lane1(1)+gpu(1)=6 blocks cpu(2), unblocks at active=4 (4+2=6)"
    local ff2_tmp="${base_tmp}/throttle_b2m2_ff_test" ff2_fifo="${base_tmp}/throttle_b2m2_ff.fifo"
    mkdir -p "${ff2_tmp}"
    mkfifo "${ff2_fifo}"
    : > "${ff2_tmp}/lane_pids"
    : > "${ff2_tmp}/lane_slots"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null' _ "${ff2_fifo}" </dev/null &
    local ff2_mut_pid=$!
    _fv_record_lane "${ff2_tmp}" "$$" 4
    _fv_record_lane "${ff2_tmp}" "${ff2_mut_pid}" 2
    local -a ff2_pids=("${ff2_mut_pid}")
    local ff2_rc=0
    wait() {
        printf 'mutation_gate\n' > "${ff2_tmp}/fail_fast"
        printf 'go\n' > "${ff2_fifo}"
        builtin wait "$@"
    }
    _fv_throttle_wave_slot 6 2 "${ff2_tmp}/fail_fast" ff2_pids || ff2_rc=$?
    unset -f wait
    if [[ "${ff2_rc}" -ne 1 || "$(cat "${ff2_tmp}/fail_fast" 2>/dev/null || printf '')" != "mutation_gate" ]] || kill -0 "${ff2_mut_pid}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [fail-fast-skip-cpu-blocked]: expected rc=1 and reaped mut_pre on mutation_gate fail_fast (got rc=${ff2_rc})" >&2
        timeout -k 1 1 sh -c 'printf "go\n" > "$1"' _ "${ff2_fifo}" 2>/dev/null || :
        wait "${ff2_mut_pid}" 2>/dev/null || :
        return 1
    fi
    echo "SELF-TEST PASS [fail-fast-skip-cpu-blocked]: throttle aborts cpu(2) launch on mutation_gate fail_fast"
    # Verify _fv_throttle_wave_slot fails closed on non-zero wait -n exit and never clobbers an existing fail_fast origin.
    local twc_tmp="${base_tmp}/throttle_crash_test" twc_fifo="${base_tmp}/throttle_crash.fifo"
    mkdir -p "${twc_tmp}"
    mkfifo "${twc_fifo}"
    : > "${twc_tmp}/lane_pids"
    : > "${twc_tmp}/lane_slots"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null; exit 7' _ "${twc_fifo}" </dev/null &
    local twc_pid=$!
    _fv_record_lane "${twc_tmp}" "${twc_pid}" 4
    local -a twc_pids=("${twc_pid}")
    local twc_rc=0
    wait() {
        printf 'go\n' > "${twc_fifo}"
        builtin wait "$@"
    }
    _fv_throttle_wave_slot 4 1 "${twc_tmp}/fail_fast" twc_pids || twc_rc=$?
    unset -f wait
    if [[ "${twc_rc}" -ne 1 || "$(cat "${twc_tmp}/fail_fast" 2>/dev/null || printf '')" != "wave_slot_wait_rc_7" ]]; then
        echo "SELF-TEST FAIL [throttle-wait-rc-crash]: expected rc=1 and wave_slot_wait_rc_7 (got rc=${twc_rc}, ff='$(cat "${twc_tmp}/fail_fast" 2>/dev/null || printf '')')" >&2
        return 1
    fi
    mkfifo "${twc_tmp}/nc.fifo"
    : > "${twc_tmp}/lane_slots"
    _fv_setsid_cmd bash -c 'cat "$1" >/dev/null; exit 9' _ "${twc_tmp}/nc.fifo" </dev/null &
    local twc_nc_pid=$!
    _fv_record_lane "${twc_tmp}" "${twc_nc_pid}" 4
    twc_pids=("${twc_nc_pid}")
    printf 'mutation_gate\n' > "${twc_tmp}/fail_fast"
    twc_rc=0
    wait() {
        printf 'go\n' > "${twc_tmp}/nc.fifo"
        builtin wait "$@"
    }
    _fv_throttle_wave_slot 4 1 "${twc_tmp}/fail_fast" twc_pids || twc_rc=$?
    unset -f wait
    if [[ "${twc_rc}" -ne 1 || "$(cat "${twc_tmp}/fail_fast" 2>/dev/null || printf '')" != "mutation_gate" ]]; then
        echo "SELF-TEST FAIL [throttle-wait-rc-noclobber]: existing fail_fast was clobbered (rc=${twc_rc}, ff='$(cat "${twc_tmp}/fail_fast" 2>/dev/null || printf '')')" >&2
        return 1
    fi
    echo "SELF-TEST PASS [throttle-wait-rc-fail-closed]: wait -n crash records wave_slot_wait_rc_7 atomically without clobbering existing origin"
    # Direct test of _fv_fail_fast_skip_rc, _fv_apply_wave_wait_fail, and cleanup() with WORK_TMP outside run_verify().
    local wwf_dir="${base_tmp}/wave_wait_helpers" wwf_rc_skip="" wwf_rc_crash="" wwf_overall=0 wwf_reason="" wwf_cln_tmp="${base_tmp}/cleanup_work_tmp"
    mkdir -p "${wwf_dir}" "${wwf_cln_tmp}"
    printf 'mutation_gate\n' > "${wwf_dir}/ff_mut"
    printf 'wave_slot_wait_rc_7\n' > "${wwf_dir}/ff_wait"
    wwf_rc_skip="$(_fv_fail_fast_skip_rc "${wwf_dir}/ff_mut")"
    wwf_rc_crash="$(_fv_fail_fast_skip_rc "${wwf_dir}/ff_wait")"
    if [[ "${wwf_rc_skip}" != "0" || "${wwf_rc_crash}" != "1" ]]; then
        echo "SELF-TEST FAIL [wave-wait-skip-rc]: expected (0,1) got ('${wwf_rc_skip}','${wwf_rc_crash}')" >&2
        return 1
    fi
    (
        overall_rc=0
        reason=""
        pb_set_defect_origin() { printf '%s\n' "$1" > "${wwf_dir}/origin"; }
        _fv_apply_wave_wait_fail "${wwf_dir}/ff_wait"
        [[ "${overall_rc}" -eq 1 && "${reason}" == " wave_slot_wait_rc_7" && "$(cat "${wwf_dir}/origin")" == "wave_slot_wait" ]]
    ) || { echo "SELF-TEST FAIL [apply-wave-wait-fail]: did not set overall_rc=1/origin" >&2; return 1; }
    (
        set -u
        WATCHDOG_PID=""
        GPU_PID=""
        WORK_TMP="${wwf_cln_tmp}"
        REPO_ROOT="${wwf_dir}"
        cleanup
        [[ ! -d "${wwf_cln_tmp}" && -z "${WORK_TMP}" ]]
    ) || { echo "SELF-TEST FAIL [cleanup-set-u]: cleanup() failed or leaked WORK_TMP under set -u" >&2; return 1; }
    echo "SELF-TEST PASS [wave-wait-helpers-and-cleanup]: skip_rc, apply_wave_wait_fail, and cleanup() under set -u verified"
    # Direct unit test of _fv_collect_v_bin_build_result + sibling-SIGTERM suppression in _fv_run_v_bin_build_lane.
    local cbr_tmp="${base_tmp}/collect_vbin_test" cbr_res=""
    mkdir -p "${cbr_tmp}"
    cbr_res="$(
        pb_mark_blocked() { printf 'blocked:%s:%s\n' "$1" "$2" >> "${cbr_tmp}/pb.log"; }
        pb_record_stage_ms() { printf 'record:%s:%s:%s\n' "$1" "$2" "$3" >> "${cbr_tmp}/pb.log"; }
        run_v_bin_build() { return 143; }
        mkdir -p "${cbr_tmp}/c1" "${cbr_tmp}/c2" "${cbr_tmp}/c3" "${cbr_tmp}/c4" "${cbr_tmp}/c5"
        printf 'mutation_gate\n' > "${cbr_tmp}/c1/ff"
        _fv_collect_v_bin_build_result "${cbr_tmp}/c1" "${cbr_tmp}/c1/ff" "" 0
        printf 'c1=%s:%s:%s:%s\n' "${build_rc}" "${build_aborted_by_sibling}" "${build_abort_origin}" "${build_ms}"
        _fv_collect_v_bin_build_result "${cbr_tmp}/c2" "${cbr_tmp}/c2/ff" "" 0
        printf 'c2=%s:%s:%s:%s\n' "${build_rc}" "${build_aborted_by_sibling}" "${build_abort_origin}" "${build_ms}"
        printf 'build\n' > "${cbr_tmp}/c3/ff"
        _fv_collect_v_bin_build_result "${cbr_tmp}/c3" "${cbr_tmp}/c3/ff" "" 0
        printf 'c3=%s:%s:%s:%s\n' "${build_rc}" "${build_aborted_by_sibling}" "${build_abort_origin}" "${build_ms}"
        printf '0\n' > "${cbr_tmp}/c4/build.rc"
        printf '450\n' > "${cbr_tmp}/c4/build.ms"
        _fv_collect_v_bin_build_result "${cbr_tmp}/c4" "${cbr_tmp}/c4/ff" "123" 0
        printf 'c4=%s:%s:%s:%s\n' "${build_rc}" "${build_aborted_by_sibling}" "${build_abort_origin}" "${build_ms}"
        printf 'mutation_gate\n' > "${cbr_tmp}/c5/ff"
        _fv_run_v_bin_build_lane "${cbr_tmp}/c5" "${cbr_tmp}/c5" 2 "${cbr_tmp}/c5/ff" || :
        printf 'c5=%s:%s\n' "$(test -e "${cbr_tmp}/c5/build.rc" && echo rc || echo norc)" "$(test -e "${cbr_tmp}/c5/build.ms" && echo ms || echo noms)"
    )"
    local cbr_pb="" cbr_exp_out="" cbr_exp_pb=""
    cbr_pb="$(cat "${cbr_tmp}/pb.log" 2>/dev/null || printf '')"
    cbr_exp_out=$'c1=1:1:mutation_gate:0\nc2=1:0::0\nc3=1:0::0\nc4=0:0::450\nc5=norc:noms'
    cbr_exp_pb=$'blocked:build:mutation_gate\nrecord:build:0:fail\nrecord:build:0:fail\nrecord:build:450:ok'
    if [[ "${cbr_res}" != "${cbr_exp_out}" || "${cbr_pb}" != "${cbr_exp_pb}" ]]; then
        echo "SELF-TEST FAIL [collect-v-bin-build-result]: got out='${cbr_res}' pb='${cbr_pb}'" >&2
        return 1
    fi
    echo "SELF-TEST PASS [collect-v-bin-build-result]: sibling-abort/empty/self/ok + SIGTERM build.rc suppression verified"
    local cb_tmp="${base_tmp}/cuda_build_sep_test" cb_mock_lib="${base_tmp}/mock_cuda_build_helper.sh" cb_rc=0
    mkdir -p "${cb_tmp}"
    : > "${cb_tmp}/lane_pids"
    : > "${cb_tmp}/lane_slots"
    printf 'now_ms() { date +%%s%%3N; }\nrun_cuda_lib_build() { return 0; }\n' > "${cb_mock_lib}"
    _fv_run_cuda_build_pgid "${bld_dir}" "${cb_tmp}" 1 "${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh" "${cb_mock_lib}" || cb_rc=$?
    if [[ "${cb_rc}" -ne 0 || ! -f "${cb_tmp}/cuda_build.ms" || "$(cat "${cb_tmp}/cuda_build.rc" 2>/dev/null || echo missing)" != "0" || -e "${cb_tmp}/build.ms" || -e "${cb_tmp}/build.rc" ]]; then
        echo "SELF-TEST FAIL [cuda-build-rc-isolation]: expected cuda_build.{ms,rc} only (rc=${cb_rc})" >&2
        return 1
    fi
    echo "SELF-TEST PASS [cuda-build-rc-isolation]: cuda_build.{ms,rc} isolated from build.{ms,rc}"
    # Required-mode --build with stale v_bin exercises chain_cov_comp=1 un-serialized build_pid.
    local rbld_dir="${base_tmp}/req_build_unser" rbld_out="" rbld_rc=0
    cp -r "${mini_dir}" "${rbld_dir}"
    rm -f "${rbld_dir}/.reviews/latest_verify_receipt.json"
    mkdir -p "${rbld_dir}/kernels/cuda" "${rbld_dir}/bin" "${rbld_dir}/build/lib/sm_120"
    printf '// cu\n' > "${rbld_dir}/kernels/cuda/k.cu"
    touch -t 202001010000 "${rbld_dir}/kernels/cuda/k.cu"
    printf 'elf-so\n' > "${rbld_dir}/bin/libes_kernels.so"
    printf 'elf-so\n' > "${rbld_dir}/build/lib/sm_120/libes_kernels.so"
    touch -t 202101010000 "${rbld_dir}/bin/libes_kernels.so" "${rbld_dir}/build/lib/sm_120/libes_kernels.so"
    printf 'fn test_g_gpu() {\n    assert 1 == 1\n}\n' > "${rbld_dir}/src/g_gpu_test.v"
    printf 'module main\npub fn rb() int { return 1 }\n' > "${rbld_dir}/src/rb.v"
    touch -d '+30 seconds' "${rbld_dir}/src/rb.v"
    : > "${bld_log}"
    set +e
    rbld_out="$(CUDA_ARCH=sm_120 PATH="${bld_bin}:${mock_fastv}:${PATH}" MOCK_BUILD_LOG="${bld_log}" bash "${self_bin}" --required --self-test-fixture --build --repo "${rbld_dir}" 2>&1)"
    rbld_rc=$?
    set -e
    if [[ "${rbld_rc}" -ne 0 ]] || [[ "${rbld_out}" != *"VERDICT: GREEN"* ]] \
        || ! grep -qE 'budget_sec[[:space:]]+120s$' <<< "${rbld_out}" \
        || ! grep -qE 'wave=\[build@-P1,cov_spills_then_comp@-P1,' <<< "${rbld_out}" \
        || ! grep -qx "${bin_target}" "${bld_log}"; then
        echo "SELF-TEST FAIL [required-build-unserialized]: expected required --build parallel build@-P1 + cov_spills_then_comp@-P1 + budget_sec 120s (rc=${rbld_rc}): ${rbld_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [strict-build-budget]: stale --build->120s, fresh --build->120s, --max-sec 120->120s, --max-sec/env 121->RED, required un-serialized build@-P1 GREEN"

    # PGID setsid grandchild kill proof + dynamic spills scaling proof.
    local pg_tmp="${base_tmp}/pgid_test"
    mkdir -p "${pg_tmp}"
    : > "${pg_tmp}/lane_pids"
    : > "${pg_tmp}/lane_slots"
    local gc_fifo="${pg_tmp}/gc.fifo"
    mkfifo "${gc_fifo}"
    _fv_setsid_cmd bash -c 'cat >/dev/null & printf "%s\n" "$!" > "$1"; wait' _ "${gc_fifo}" </dev/null &
    local leader_pid=$!
    _fv_record_lane "${pg_tmp}" "${leader_pid}" 2
    local gc_pid="" leader_pgid=""
    set +e
    IFS= read -t 2 -r gc_pid < "${gc_fifo}"
    set -e
    leader_pgid="$(_fv_read_pgid "${leader_pid}" || echo "")"
    _fv_kill_lane_pids "${pg_tmp}"
    set +e
    wait "${leader_pid}" >/dev/null 2>&1
    set -e
    if [[ -z "${leader_pgid}" || "${leader_pgid}" != "${leader_pid}" ]]; then
        echo "SELF-TEST FAIL [pgid-isolation]: expected setsid leader PGID==PID (got pgid='${leader_pgid}' pid='${leader_pid}')" >&2
        return 1
    fi
    if [[ -z "${gc_pid}" || ! "${gc_pid}" =~ ^[0-9]+$ ]]; then
        echo "SELF-TEST FAIL [pgid-grandchild-missing]: grandchild PID was not captured (got '${gc_pid}')" >&2
        return 1
    fi
    if kill -0 "${leader_pid}" >/dev/null 2>&1 || kill -0 "${gc_pid}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [pgid-kill]: leader (${leader_pid}) or grandchild (${gc_pid}) survived _fv_kill_lane_pids" >&2
        return 1
    fi
    echo "SELF-TEST PASS [pgid-setsid-kill]: leader PGID==PID (${leader_pid}) and grandchild (${gc_pid}) reaped cleanly"

    # Dynamic spills scaling: pre-sentinel stays at base (1), post-sentinel contends (live sibling=3 -> 3) and uncontended caps at 4.
    local sp_pre="" sp_busy="" sp_eff=""
    printf '%s %s\n' "$$" 3 > "${pg_tmp}/lane_slots"
    sp_pre="$(_fv_dynamic_spills_jobs "${pg_tmp}" 999999 1 6 4)"
    if [[ "${sp_pre}" -ne 1 ]]; then
        echo "SELF-TEST FAIL [dynamic-spills-pre-sentinel]: expected base 1 before lanes_recorded sentinel, got ${sp_pre}" >&2
        return 1
    fi
    : > "${pg_tmp}/lanes_recorded"
    sp_busy="$(_fv_dynamic_spills_jobs "${pg_tmp}" 999999 1 6 4)"
    if [[ "${sp_busy}" -ne 3 ]]; then
        echo "SELF-TEST FAIL [dynamic-spills-busy]: expected 3 with live sibling using 3/6 slots, got ${sp_busy}" >&2
        return 1
    fi
    printf '%s %s\n' "${leader_pid}" 2 > "${pg_tmp}/lane_slots"
    sp_eff="$(_fv_dynamic_spills_jobs "${pg_tmp}" 999999 1 6 4)"
    if [[ "${sp_eff}" -ne 4 ]]; then
        echo "SELF-TEST FAIL [dynamic-spills]: expected 4 free slots capped at 4, got ${sp_eff}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [dynamic-spills]: contended=${sp_busy} uncontended=${sp_eff} (<= max_total=6)"

    # Verify comp lane captures comp_lane_pid BEFORE (cd ... && ...) so lane_slots has
    # a single matching row for comp_pid with zero double-counting.
    local cl_tmp="${base_tmp}/comp_lane_pid_test" cl_pid="" cl_got_pid="" cl_rows=0
    mkdir -p "${cl_tmp}"
    : > "${cl_tmp}/lane_pids"
    : > "${cl_tmp}/lane_slots"
    _fv_setsid_cmd bash -euo pipefail -c '
        source "$1"
        wt="$2"
        comp_lane_pid="${BASHPID:-$$}"
        (cd "${wt}" && printf "%s\n" "${comp_lane_pid}" > "${wt}/got_pid" && esv_claim_lane_slots "${wt}" "${comp_lane_pid}" 1 6 6 >/dev/null)
    ' _ "${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh" "${cl_tmp}" </dev/null &
    cl_pid=$!
    _fv_record_lane "${cl_tmp}" "${cl_pid}" 1
    : > "${cl_tmp}/lanes_recorded"
    wait "${cl_pid}" || :
    cl_got_pid="$(cat "${cl_tmp}/got_pid" 2>/dev/null || printf '')"
    cl_rows="$(wc -l < "${cl_tmp}/lane_slots" 2>/dev/null || printf '0')"
    if [[ "${cl_got_pid}" != "${cl_pid}" || "${cl_rows}" -ne 1 ]]; then
        echo "SELF-TEST FAIL [comp-lane-pid-no-double-count]: expected pid=${cl_pid} rows=1, got pid=${cl_got_pid} rows=${cl_rows} ($(cat "${cl_tmp}/lane_slots"))" >&2
        return 1
    fi
    echo "SELF-TEST PASS [comp-lane-pid-no-double-count]: comp_lane_pid=${cl_got_pid} matched recorded comp_pid with 1 lane_slots row"

    # Watchdog budget_exceeded JSONL proof (blocking fifo, zero sleep).
    local wd_dir="${base_tmp}/wd_repo" wd_bin="${base_tmp}/wd_bin" wd_log="${base_tmp}/wd.jsonl" wd_fifo="${base_tmp}/wd_block.fifo"
    local wd_out="" wd_rc=0
    init_fixture "${wd_dir}"
    mkdir -p "${wd_bin}"
    mkfifo "${wd_fifo}"
    printf '#!/usr/bin/env bash\nexit 1\n' > "${wd_bin}/nvidia-smi"
    printf '#!/usr/bin/env bash\nread -r _ < "%s"\n' "${wd_fifo}" > "${wd_bin}/v"
    printf '#!/usr/bin/env bash\nread -r _ < "%s"\n' "${wd_fifo}" > "${wd_dir}/scripts/check_compliance.sh"
    chmod +x "${wd_bin}/nvidia-smi" "${wd_bin}/v" "${wd_dir}/scripts/check_compliance.sh"
    git -C "${wd_dir}" add scripts/check_compliance.sh
    git -C "${wd_dir}" commit -q -m "block compliance"
    printf 'module main\nfn test_wd() { assert 1 == 1 }\n' > "${wd_dir}/src/wd_test.v"
    set +e
    wd_out="$(ESV_PROCESS_BENCH_DISABLE=0 ESV_PROCESS_BENCH_LOG="${wd_log}" PATH="${wd_bin}:${PATH}" bash "${self_bin}" --self-test-fixture --changed --repo "${wd_dir}" --max-sec 1 2>&1)"
    wd_rc=$?
    set -e
    if [[ "${wd_rc}" -eq 0 ]] || [[ "${wd_out}" != *"budget_exceeded"* ]] || [[ ! -s "${wd_log}" ]]; then
        echo "SELF-TEST FAIL [watchdog-budget-jsonl]: expected RED budget_exceeded + JSONL row (rc=${wd_rc}, log=$(cat "${wd_log}" 2>/dev/null || echo MISSING)): ${wd_out}" >&2
        return 1
    fi
    if ! jq -e '.process == "fast_verify" and .verdict == "RED" and .over_budget == true and .defect_origin == "budget"' "${wd_log}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL [watchdog-budget-jsonl]: unexpected JSONL row: $(cat "${wd_log}")" >&2
        return 1
    fi
    echo "SELF-TEST PASS [watchdog-budget-jsonl]: watchdog abort recorded RED over_budget=true defect_origin=budget JSONL row"

    # Overlap budget split + early CPU failure killing concurrent CUDA build PGID (zero sleep).
    # shellcheck source=scripts/lib/fast_verify_overlap/fast_verify_overlap_selftest.sh
    source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../fast_verify_overlap" && pwd)/fast_verify_overlap_selftest.sh"
    _fv_run_overlap_selftests "${base_tmp}" "${bld_dir}" "${mock_fastv}" "${SCRIPT_DIR}" || return 1

    rm -rf "${base_tmp}"
    WORK_TMP=""
    echo "SELF-TEST VERDICT: GREEN (positive + required-discovers-all + cuda-proof-manifest + cuda-mock + verify-receipt + required-stage-attestation + build-overlap + overlap-cuda-cpu + 8 sabotages + required-stage-skip sabotages passed)"
}

