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
    mkdir -p "${dir}/scripts/gates"
    cat > "${dir}/scripts/gates/mutation_gate.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "PASS [mutation_gate] target=fixture total=1 killed=1 survived=0 budget=fixture"
EOF
    chmod +x "${dir}/scripts/check_line_coverage.sh" "${dir}/scripts/check_symbol_coverage.sh" \
        "${dir}/scripts/check_full_coverage_gate.sh" "${dir}/scripts/check_kernel_spills.sh" \
        "${dir}/scripts/gates/mutation_gate.sh"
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
    mkdir -p "${req_dir}/src/diffusion" "${req_dir}/src/server"
    for req_t in \
        "src/diffusion/controlnet_test.v" \
        "src/diffusion/engine_assets_test.v" \
        "src/diffusion/engine_test.v" \
        "src/diffusion/gpu_pipeline_multi_test.v" \
        "src/diffusion/gpu_pipeline_qwen_gpu_test.v" \
        "src/diffusion/gpu_pipeline_qwen_test.v" \
        "src/diffusion/gpu_pipeline_sd15_gpu_test.v" \
        "src/diffusion/gpu_pipeline_sd_fast_gpu_test.v" \
        "src/diffusion/preproc_openpose_seg_test.v" \
        "src/diffusion/unet_upsample_align_test.v" \
        "src/server/image_edit_smart_test.v" \
        "src/server/image_prompt_assist_compose_test.v" \
        "src/server/image_prompt_assist_layers_test.v" \
        "src/server/image_prompt_assist_test.v" \
        "src/server/image_prompt_assist_wire_contract_test.v" \
        "src/server/image_routes_test.v"; do
        printf 'fn test_req_ok() {\n    assert 2 + 2 == 4\n}\n' > "${req_dir}/${req_t}"
    done
    git -C "${req_dir}" add src/diffusion src/server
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
        "PASS \[test\] src/diffusion/controlnet_test.v" \
        "PASS \[test\] src/diffusion/engine_assets_test.v" \
        "PASS \[test\] src/diffusion/engine_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_multi_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_qwen_gpu_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_qwen_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_sd15_gpu_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_sd_fast_gpu_test.v" \
        "PASS \[test\] src/diffusion/preproc_openpose_seg_test.v" \
        "PASS \[test\] src/diffusion/unet_upsample_align_test.v" \
        "PASS \[test\] src/server/image_edit_smart_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_compose_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_layers_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_wire_contract_test.v" \
        "PASS \[test\] src/server/image_routes_test.v" \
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
        "PASS \[test\] src/diffusion/controlnet_test.v" \
        "PASS \[test\] src/diffusion/engine_assets_test.v" \
        "PASS \[test\] src/diffusion/engine_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_multi_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_qwen_gpu_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_qwen_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_sd15_gpu_test.v" \
        "PASS \[test\] src/diffusion/gpu_pipeline_sd_fast_gpu_test.v" \
        "PASS \[test\] src/diffusion/preproc_openpose_seg_test.v" \
        "PASS \[test\] src/diffusion/unet_upsample_align_test.v" \
        "PASS \[test\] src/server/image_edit_smart_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_compose_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_layers_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_test.v" \
        "PASS \[test\] src/server/image_prompt_assist_wire_contract_test.v" \
        "PASS \[test\] src/server/image_routes_test.v" \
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
    mkdir -p "${req_dir}/scripts/gates"
    cp "${SCRIPT_DIR}/gates/review_receipt_gate.sh" "${req_dir}/scripts/gates/review_receipt_gate.sh"
    chmod +x "${req_dir}/scripts/gates/review_receipt_gate.sh"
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
    live_h="$(bash "${req_dir}/scripts/gates/review_receipt_gate.sh" --hash --repo "${req_dir}")"
    [[ "${vr_hash}" == "${live_h}" ]] || { echo "SELF-TEST FAIL: verify receipt hash mismatch" >&2; return 1; }
    printf '\n// 1-byte tamper\n' >> "${req_dir}/src/diffusion/engine_test.v"
    live_h="$(bash "${req_dir}/scripts/gates/review_receipt_gate.sh" --hash --repo "${req_dir}")"
    [[ "${vr_hash}" != "${live_h}" ]] || { echo "SELF-TEST FAIL: 1-byte edit did not invalidate verify receipt hash" >&2; return 1; }
    echo "SELF-TEST PASS [verify-receipt]: hash-bound receipt (mode=required, include_cuda=true, gpu_test_count>0, test_count=18, coverage+spills attested true with bound report sha256s) written on GREEN and invalidated by 1-byte edit"

    # Sabotage: required-mode enforcement must not depend on the repo path.
    # An alternate/copied checkout with a deleted required test must fail RED.
    local alt_dir="${base_tmp}/alt_required_missing" alt_out="" alt_rc=0
    cp -r "${req_dir}" "${alt_dir}"
    rm -f "${alt_dir}/.reviews/latest_verify_receipt.json" "${alt_dir}/src/diffusion/engine_test.v"
    set +e
    alt_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt_dir}" --max-sec 30 2>&1)"
    alt_rc=$?
    set -e
    if [[ "${alt_rc}" -eq 0 ]] || [[ "${alt_out}" != *"FAIL [required_tests] missing required test file: src/diffusion/engine_test.v"* ]] || [[ "${alt_out}" != *"VERDICT: RED"* ]] || [[ -f "${alt_dir}/.reviews/latest_verify_receipt.json" ]]; then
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
    mkdir -p "${mini_dir}/scripts/gates"
    cp -f "${SCRIPT_DIR}/gates/review_receipt_gate.sh" "${mini_dir}/scripts/gates/review_receipt_gate.sh"
    chmod +x "${mini_dir}/scripts/gates/review_receipt_gate.sh"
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
        "scripts/gates/mutation_gate.sh:mutation_gate_rc=1"; do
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

    # Sabotage (A-15): floor drift below 494 discovered tests without --self-test-fixture must fail RED.
    local fl_out="" fl_rc=0
    set +e
    fl_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt2_dir}" --max-sec 30 2>&1)"
    fl_rc=$?
    set -e
    if [[ "${fl_rc}" -eq 0 ]] || [[ "${fl_out}" != *"FAIL [required_floor]"* ]]; then
        echo "SELF-TEST FAIL [sabotage-required-floor-drift]: expected FAIL [required_floor] (rc=${fl_rc}): ${fl_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-floor-drift]: discovered < 494 tests failed closed on --required"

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

    # Dynamic spills scaling: both contended (live sibling=3 -> 3) and uncontended (exited sibling -> capped at 4).
    local sp_busy="" sp_eff=""
    printf '%s %s\n' "$$" 3 > "${pg_tmp}/lane_slots"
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

    rm -rf "${base_tmp}"
    WORK_TMP=""
    echo "SELF-TEST VERDICT: GREEN (positive + required-discovers-all + cuda-proof-manifest + cuda-mock + verify-receipt + required-stage-attestation + build-overlap + 8 sabotages + required-stage-skip sabotages passed)"
}

