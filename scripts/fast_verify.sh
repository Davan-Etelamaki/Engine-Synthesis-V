#!/usr/bin/env bash
# fast_verify.sh — Parallel local verification runner (compliance + V tests + optional smart build).
# Zero repo mutation in --self-test; strict wall-clock budget enforcement; zero dynamic scripts.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export SCRIPT_DIR DEFAULT_REPO_ROOT
REPO_ROOT="${DEFAULT_REPO_ROOT}"
source "${SCRIPT_DIR}/lib/verify_cov/process_bench.sh"
source "${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh"
FAST_VERIFY_HELPERS="${SCRIPT_DIR}/lib/verify_cov/fast_verify_helpers.sh"
if [[ ! -f "${FAST_VERIFY_HELPERS}" ]]; then
    echo "FATAL: missing ${FAST_VERIFY_HELPERS}" >&2
    exit 2
fi
# shellcheck source=scripts/lib/verify_cov/fast_verify_helpers.sh
source "${FAST_VERIFY_HELPERS}"
MODE="changed"
INCLUDE_CUDA=0
CUDA_PROOFS=0
DO_BUILD=0
MAX_SEC=120
MAX_SEC_SET=0
if [[ -n "${FAST_VERIFY_MAX_SEC:-}" ]]; then
    if [[ ! "${FAST_VERIFY_MAX_SEC}" =~ ^[0-9]+$ ]]; then
        echo "FAIL: --max-sec cannot exceed the hard 120s prod ceiling (got FAST_VERIFY_MAX_SEC='${FAST_VERIFY_MAX_SEC}')" >&2
        exit 1
    fi
    if [[ ! "${FAST_VERIFY_MAX_SEC}" =~ ^[1-9][0-9]{0,2}$ ]]; then
        echo "FAIL: --max-sec cannot exceed the hard 120s prod ceiling (got FAST_VERIFY_MAX_SEC=${FAST_VERIFY_MAX_SEC}, budget_exceeded)" >&2
        exit 1
    fi
    _fv_max_env_val=$((10#${FAST_VERIFY_MAX_SEC}))
    if (( _fv_max_env_val > 120 || _fv_max_env_val <= 0 )); then
        echo "FAIL: --max-sec cannot exceed the hard 120s prod ceiling (got FAST_VERIFY_MAX_SEC=${FAST_VERIFY_MAX_SEC}, budget_exceeded)" >&2
        exit 1
    fi
    MAX_SEC="${_fv_max_env_val}"
    MAX_SEC_SET=1
fi
SELF_TEST=0
SELFTEST_FIXTURE=0
LIST_TESTS=0
PRINT_LOCAL_CUDA_ARCH=0
WORK_TMP=""
GPU_PID=""
WATCHDOG_PID=""

cleanup() {
    if [[ -n "${WATCHDOG_PID}" ]]; then
        _fv_stop_watchdog "${WATCHDOG_PID}" "${WORK_TMP}"
        WATCHDOG_PID=""
    fi
    if [[ -n "${GPU_PID}" ]]; then
        _fv_kill_tree "${GPU_PID}"
        set +e
        wait "${GPU_PID}" >/dev/null 2>&1
        set -e
        GPU_PID=""
    fi
    if [[ -n "${WORK_TMP}" && -d "${WORK_TMP}" ]]; then
        _fv_kill_lane_pids "${WORK_TMP}"
        rm -rf "${WORK_TMP}"
        WORK_TMP=""
    fi
    if [[ -n "${REPO_ROOT:-}" && -d "${REPO_ROOT}/src" ]]; then
        find "${REPO_ROOT}/src" -type f \( -name '_es_bundle_*_test.v' -o -name '_es_vcov_bundle_*_test.v' -o -name '_es_gpu_bundle_*_test.v' \) -delete 2>/dev/null || :
    fi
}
trap cleanup EXIT

usage() {
    cat <<'EOF'
Usage: fast_verify.sh [--changed|--all|--required] [--cuda] [--cuda-proofs] [--build] [--max-sec N] [--repo PATH] [--self-test] [--self-test-fixture]
  --changed      Run tests matching changed .v files via git status (default)
  --all          Run all src/**/*_test.v (verifies critical required_tests[] exist; includes GPU tests with --cuda)
  --required     Run all discovered src/**/*_test.v (CPU+GPU, implies --cuda; auto-enables --cuda-proofs on real repo with local GPU) in parallel and fail-closed verify every critical required_tests[] entry exists
  --cuda         Include *_gpu_test.v and *_gpu_integration_test.v
  --cuda-proofs  Verify tests/cuda/**/test_*.cu manifest parity (zero orphans) and compile/run CUDA proof binaries
  --build        Smart build (CUDA .so if .cu/.cuh newer, else V binary)
  --max-sec <N>  Fail if total wall-clock seconds exceed N (default: 120; hard watchdog kills children on timeout)
  --repo <path>  Repository root to verify (default: parent of scripts/)
  --self-test    Run positive + sabotage proofs in isolated temp fixtures
  --self-test-fixture  Internal: fixture repo used by --self-test (allows missing required_tests[] / unexecuted CUDA proofs only)
  --list-tests   Dry mode: print the test files that the selected mode would run, then exit
  --print-local-cuda-arch  Dry mode: print resolved local CUDA arch (or sentinel), then exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --changed)
            MODE="changed"
            shift
            ;;
        --all)
            MODE="all"
            shift
            ;;
        --required)
            MODE="required"
            INCLUDE_CUDA=1
            shift
            ;;
        --cuda)
            INCLUDE_CUDA=1
            shift
            ;;
        --cuda-proofs)
            CUDA_PROOFS=1
            shift
            ;;
        --build)
            DO_BUILD=1
            shift
            ;;
        --max-sec)
            [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || { echo "FATAL: --max-sec requires non-negative integer" >&2; exit 2; }
            if [[ ! "$2" =~ ^[1-9][0-9]{0,2}$ ]]; then
                echo "FAIL: --max-sec cannot exceed the hard 120s prod ceiling (got --max-sec $2, budget_exceeded)" >&2
                exit 1
            fi
            _fv_max_arg_val=$((10#$2))
            if (( _fv_max_arg_val > 120 || _fv_max_arg_val <= 0 )); then
                echo "FAIL: --max-sec cannot exceed the hard 120s prod ceiling (got --max-sec $2, budget_exceeded)" >&2
                exit 1
            fi
            MAX_SEC="${_fv_max_arg_val}"
            MAX_SEC_SET=1
            shift 2
            ;;
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --self-test-fixture)
            SELFTEST_FIXTURE=1
            shift
            ;;
        --list-tests)
            LIST_TESTS=1
            shift
            ;;
        --print-local-cuda-arch)
            PRINT_LOCAL_CUDA_ARCH=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "FATAL: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${SELFTEST_FIXTURE}" -eq 1 ]]; then
    # --self-test-fixture is internal-only: require the per-run token created by
    # run_self_test() AND a repo root that is a generated temp fixture under that
    # self-test base dir (never the real checkout, even with a valid token).
    selftest_ctx="${FAST_VERIFY_SELFTEST_CONTEXT:-}"
    selftest_tok="${FAST_VERIFY_SELFTEST_TOKEN:-}"
    selftest_guard_ok=0
    if [[ -n "${selftest_ctx}" && -n "${selftest_tok}" && -f "${selftest_ctx}/.fast_verify_selftest_context" ]]; then
        selftest_ctx_real="$(cd -P "${selftest_ctx}" 2>/dev/null && pwd -P || true)"
        selftest_root_real="$(cd -P "${REPO_ROOT}" 2>/dev/null && pwd -P || true)"
        selftest_repo_real="$(cd -P "${DEFAULT_REPO_ROOT}" 2>/dev/null && pwd -P || true)"
        if [[ -n "${selftest_ctx_real}" && -n "${selftest_root_real}" && -n "${selftest_repo_real}" \
            && "$(cat "${selftest_ctx_real}/.fast_verify_selftest_context" 2>/dev/null || true)" == "${selftest_tok}" \
            && "${selftest_root_real}" != "${selftest_repo_real}" \
            && "${selftest_root_real}" == "${selftest_ctx_real}/"* ]]; then
            selftest_guard_ok=1
        fi
    fi
    if [[ "${selftest_guard_ok}" -ne 1 ]]; then
        echo "FAIL [self-test-fixture] --self-test-fixture is internal-only and requires a generated temp fixture root under the active --self-test run" >&2
        echo "VERDICT: RED (self_test_fixture_guard)" >&2
        exit 2
    fi
fi

now_ms() {
    local ts
    ts="$(date +%s%N 2>/dev/null || true)"
    if [[ "${ts}" =~ ^[0-9]{13,}$ ]]; then
        echo $((ts / 1000000))
    else
        echo $(($(date +%s) * 1000))
    fi
}

resolve_v_bin() {
    if [[ -n "${V:-}" && -x "${V}" ]]; then
        echo "${V}"
        return 0
    fi
    if command -v v >/dev/null 2>&1; then
        command -v v
        return 0
    fi
    if [[ -x "${HOME}/.local/bin/v" ]]; then
        echo "${HOME}/.local/bin/v"
        return 0
    fi
    echo "FATAL: V compiler not found in PATH or ~/.local/bin/v" >&2
    return 1
}

is_cuda_test() {
    [[ "$1" == *_gpu_test.v || "$1" == *_gpu_integration_test.v ]]
}

resolve_cuobjdump_bin() {
    if command -v cuobjdump >/dev/null 2>&1; then
        command -v cuobjdump
        return 0
    fi
    local cand
    for cand in /usr/local/cuda-13.5/bin/cuobjdump /usr/local/cuda-13.4/bin/cuobjdump /usr/local/cuda/bin/cuobjdump; do
        if [[ -x "${cand}" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

run_verify() {
    local root="$1" mode="$2" include_cuda="$3" do_build="$4" max_sec="$5" do_cuda_proofs="${6:-0}" selftest_fixture="${7:-0}"
    [[ -d "${root}" ]] || { echo "FATAL: repo root not found: ${root}" >&2; return 2; }
    if [[ "${mode}" == "required" ]]; then
        include_cuda=1
        if [[ "${do_cuda_proofs}" -eq 0 && "${selftest_fixture}" -eq 0 ]]; then
            local auto_cuda_arch=""
            auto_cuda_arch="$(resolve_local_cuda_arch)"
            if [[ -n "${auto_cuda_arch}" ]]; then
                do_cuda_proofs=1
            fi
        fi
    fi
    local max_total_jobs jobs t_pre0
    t_pre0="$(now_ms)"
    max_total_jobs="$(esv_max_cpu_jobs)"
    jobs="${max_total_jobs}"
    export ESV_MAX_TOTAL_JOBS="${max_total_jobs}"
    local need_cuda_rc=1 need_v_rc=1
    if [[ "${do_build}" -eq 1 ]]; then
        if needs_cuda_lib_rebuild "${root}"; then
            need_cuda_rc=0
        else
            need_cuda_rc=$?
        fi
        if [[ "${need_cuda_rc}" -eq 1 ]]; then
            if needs_v_bin_rebuild "${root}"; then
                need_v_rc=0
            else
                need_v_rc=$?
            fi
        fi
    fi
    pb_init "fast_verify" "${max_sec}"
    _PB_START_MS="${t_pre0}"
    local pb_finished=0
    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/fast_verify.XXXXXX")"
    : > "${WORK_TMP}/lane_pids"
    : > "${WORK_TMP}/lane_slots"
    if [[ "${max_sec}" -gt 0 ]]; then
        WATCHDOG_PID="$(_fv_start_watchdog "$$" "${max_sec}" "${WORK_TMP}")"
        trap '_fv_handle_watchdog_term "${WORK_TMP}" "${build_lane_mode:-}" "${pb_finished:-0}"' TERM
    fi
    if [[ "${mode}" == "required" ]]; then
        # Fail closed from the first step: never leave stale GREEN required-mode
        # receipts or stage artifacts behind if an early stage fails.
        rm -f "${root}/.reviews/latest_cpu_line_coverage_report.txt" \
            "${root}/.reviews/latest_v_cuda_symbol_coverage_report.txt" \
            "${root}/.reviews/latest_full_coverage_gate_report.txt" \
            "${root}/.reviews/latest_kernel_spills_report.txt" \
            "${root}/.reviews/latest_verify_receipt.json"
    fi
    local t_total_start t_total_end total_ms build_ms=0 comp_ms=0 tests_ms=0 cpu_tests_ms=0 gpu_tests_ms=0 cuda_proofs_ms=0
    local build_rc=0 comp_rc=0 tests_rc=0 cuda_proofs_rc=0
    local test_count=0 gpu_test_count=0
    local cpu_line_coverage_ok=0 cpu_cov_report_sha=""
    local v_line_coverage_state="UNMEASURED" v_line_coverage_pct=""
    local local_cuda_lib_state="not_applicable" local_cuda_lib_path="" local_cuda_lib_sha="" local_cuda_kernels_dig=""
    local v_cuda_symbol_coverage_ok=0 sym_cov_report_sha=""
    local full_coverage_gate_ok=0 full_cov_report_sha=""
    local full_coverage_ok=0
    local kernel_spills_report_sha=""
    local line_cov_rc=0 line_cov_ms=0 line_cov_ran=0
    local sym_cov_rc=0 sym_cov_ran=0 sym_cov_ms=0 full_cov_rc=0 full_cov_ran=0 full_cov_ms=0
    local kernel_spills_rc=0 kernel_spills_ms=0 kernel_spills_ran=0 kernel_spills_ok=0
    local mutation_gate_rc=0 mutation_gate_ms=0 mutation_gate_ran=0
    local aborted_early=0
    local build_pid="" build_lane_mode="" cuda_build_ms=0 build_jobs=0
    local build_aborted_by_sibling=0 build_abort_origin=""
    local defer_cuda_build=0 cpu_pre_started=0 cpu_pre_pid="" cpu_pre_done=0 cpu_pre_jobs=0 cuda_pre_jobs=0
    local _fv_helpers="${SCRIPT_DIR}/lib/verify_cov/fast_verify_helpers.sh"
    local _fv_cpu_budget="${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh"
    t_total_start="${t_pre0}"
    if [[ "${do_build}" -eq 1 ]]; then
        if [[ "${need_cuda_rc}" -eq 2 ]]; then
            build_rc=1
            aborted_early=1
            pb_record_stage_ms "build" "0" "fail"
        elif [[ "${need_cuda_rc}" -eq 0 ]]; then
            if [[ "${mode}" == "required" && "${selftest_fixture}" -eq 0 ]] && (( max_total_jobs >= 6 )); then
                defer_cuda_build=1
            else
                _fv_run_sync_cuda_build_phase "${root}" "${jobs}"
                if [[ "${aborted_early}" -eq 0 && "${build_rc}" -eq 0 ]]; then
                    _fv_check_v_bin_after_cuda_build "${root}"
                fi
            fi
        else
            # CUDA .so is already fresh: reuse pre-computed need_v_rc.
            if [[ "${need_v_rc}" -eq 2 ]]; then
                build_rc=1
                aborted_early=1
                pb_record_stage_ms "build" "0" "fail"
            elif [[ "${need_v_rc}" -eq 0 ]]; then
                build_lane_mode="v_bin"
                build_jobs=1
            else
                echo "[build] bin/engine-synthesis already fresh -> skipping build lane, freeing slot"
                build_lane_mode=""
                build_jobs=0
                build_rc=0
                build_ms=0
            fi
        fi
    else
        pb_mark_skipped "build"
    fi
    local comp_out="${WORK_TMP}/compliance.out"
    local comp_script="${root}/scripts/check_compliance.sh"
    local fail_fast_file="${WORK_TMP}/fail_fast"
    export FAST_VERIFY_FAIL_FAST="${fail_fast_file}"
    local comp_pid="" comp_jobs=2
    local mut_pre_jobs=0 mut_pre_pid=""
    if [[ "${aborted_early}" -eq 0 && ! -f "${comp_script}" ]]; then
        echo "WARN: ${comp_script} absent; compliance lane marked FAIL" >"${comp_out}"
        printf '0\n' > "${WORK_TMP}/comp.ms"
        printf '1\n' > "${WORK_TMP}/comp.rc"
        comp_ms=0
        comp_rc=1
        aborted_early=1
    fi
    local t_tests0=0 t_tests1=0 test_list_file="${WORK_TMP}/tests.list" discovered_count=0 changed_unmatched=0
    local cpu_list_file="${WORK_TMP}/cpu_tests.list" gpu_list_file="${WORK_TMP}/gpu_tests.list"
    local cpu_count=0 gpu_count=0 v_bin="" vcache="" local_cuda_dir=""
    : >"${test_list_file}"
    : >"${cpu_list_file}"
    : >"${gpu_list_file}"
    if [[ "${aborted_early}" -eq 0 ]]; then
        t_tests0="$(now_ms)"
        if [[ "${mode}" == "all" || "${mode}" == "required" ]]; then
            collect_all_tests "${root}" "${include_cuda}" >"${test_list_file}"
            if [[ "${mode}" == "required" ]]; then
                discovered_count="$(_fv_count_lines_text "$(collect_all_tests "${root}" 1)")"
            fi
        else
            local cc_rc=0
            set +e
            collect_changed_tests "${root}" "${include_cuda}" >"${test_list_file}"
            cc_rc=$?
            set -e
            if [[ "${cc_rc}" -eq 3 ]]; then
                changed_unmatched=1
                echo "FAIL [tests] changed production module(s) lack a discoverable mapped test suite (mode=${mode}); refusing to fall back to required_tests[]" >&2
                tests_rc=1
            elif [[ "${cc_rc}" -eq 4 ]]; then
                echo "FAIL [tests] changed GPU test file(s) skipped without --cuda (mode=${mode})" >&2
                tests_rc=1
                : >"${test_list_file}"
            elif [[ "${cc_rc}" -ne 0 ]]; then
                echo "FAIL [tests] collect_changed_tests failed in ${root} (rc=${cc_rc})" >&2
                tests_rc=1
                : >"${test_list_file}"
            fi
        fi
        local req_test
        local -a required_tests=(
            "src/cognition/grammar/gbnf_regex_test.v"
            "src/cognition/policy/linucb_cohort_ctrl_edge_test.v"
            "src/cognition/parser/stream_parser_dst_fuzz_test.v"
            "src/diffusion/engine/controlnet_loader_test.v"
            "src/diffusion/engine/controlnet_test.v"
            "src/integration/diffusion_dst_sim_test.v"
            "src/integration/diffusion_param_wiring_test.v"
            "src/diffusion/preproc/edit_graph_test.v"
            "src/diffusion/engine/engine_assets_test.v"
            "src/diffusion/engine/engine_test.v"
            "src/diffusion/engine/engine_wiring_split_test.v"
            "src/diffusion/engine/gpu_pipeline_multi_test.v"
            "src/diffusion/gpu_pipeline/gpu_pipeline_param_wiring_test.v"
            "src/diffusion/gpu_pipeline/gpu_pipeline_qwen_gpu_test.v"
            "src/diffusion/engine/gpu_pipeline_qwen_test.v"
            "src/diffusion/gpu_pipeline/gpu_pipeline_sd15_gpu_test.v"
            "src/diffusion/gpu_pipeline/gpu_pipeline_sd_fast_gpu_test.v"
            "src/diffusion/imaging/image_compositing_test.v"
            "src/diffusion/imaging/image_context_crop_test.v"
            "src/diffusion/ops/image_ops_edge_test.v"
            "src/diffusion/ops/image_ops_exec_test.v"
            "src/diffusion/ops/image_ops_sel_xform_draw_oracle_test.v"
            "src/diffusion/ops/image_ops_tone_comp_oracle_test.v"
            "src/diffusion/ops/image_ops_comp_oracle_test.v"
            "src/diffusion/engine/lora_arch_test.v"
            "src/diffusion/engine/lora_test.v"
            "src/diffusion/engine/preproc_openpose_seg_test.v"
            "src/diffusion/gpu_sd_flux/unet_upsample_align_gpu_test.v"
            "src/diffusion/gpu_sd_flux/unet_upsample_align_test.v"
            "src/kv/core/memory_bounds_adversarial_test.v"
            "src/integration/vmm_hier_edge_test.v"
            "src/integration/admission_scheduler_adversarial_test.v"
            "src/integration/admission_scheduler_policies_test.v"
            "src/scheduler/core/prefix_disk_evict_race_test.v"
            "src/scheduler/core/prefix_wait_sample_params_test.v"
            "src/scheduler/core/resident_slot_test.v"
            "src/scheduler/core/scheduler_dispatch_fault_test.v"
            "src/scheduler/core/scheduler_dst_sim_test.v"
            "src/scheduler/core/scheduler_leak_and_dynamic_slots_test.v"
            "src/integration/memory_hygiene_test.v"
            "src/integration/server_tools_exec_test.v"
            "src/server/web_tools/web_tools_net_test.v"
            "src/storage/session_spill_bounds_test.v"
            "src/diffusion/engine/gpu_memory_lifecycle_gpu_test.v"
            "src/integration/all_routes_coverage_test.v"
            "src/integration/dynamic_contract_sweep_test.v"
            "src/integration/dynamic_http_routes_sweep_test.v"
            "src/integration/http_batch_forward_parity_test.v"
            "src/integration/image_agent_all_tools_behavioral_test.v"
            "src/integration/image_agent_all_tools_test.v"
            "src/integration/image_agent_audit_fixes_test.v"
            "src/integration/image_agent_dst_sim_test.v"
            "src/integration/image_agent_skills_test.v"
            "src/integration/image_agent_test.v"
            "src/integration/image_agent_tools_payload_contract_test.v"
            "src/integration/image_agent_web_tools_test.v"
            "src/server/image_routes/image_client_ops_contract_test.v"
            "src/integration/image_edit_smart_test.v"
            "src/integration/image_ops_all_54_test.v"
            "src/server/image_routes/image_ops_54_contract_extra_test.v"
            "src/integration/image_ops_routes_test.v"
            "src/server/image_routes/image_ops_test.v"
            "src/integration/image_prompt_assist_compose_test.v"
            "src/integration/image_prompt_assist_layers_test.v"
            "src/integration/image_prompt_assist_test.v"
            "src/integration/image_prompt_assist_wire_contract_test.v"
            "src/server/image_agent/critic/critic_unit_test.v"
            "src/server/infra/infra_unit_test.v"
            "src/server/prompt_assist/prompt_assist_unit_test.v"
            "src/server/protocols/shared/shared_unit_test.v"
            "src/server/wire/wire_unit_test.v"
            "src/integration/image_routes_test.v"
            "src/integration/image_routes_validation_test.v"
            "src/integration/llm_param_wiring_test.v"
            "src/integration/nemochonk_prefix_sync_test.v"
            "src/integration/runtime_knob_wiring_test.v"
            "src/loader/fitq/fitq_core_test.v"
            "src/loader/fitq/fitq_codec_json_test.v"
            "src/loader/fitq/fitq_vectors_test.v"
            "src/loader/runtime/fitq_loader_integration_test.v"
            "src/loader/runtime/fitq_hooks_test.v"
            "src/model/qwen4/fitq_hooks_test.v"
            "src/model/qwen4/fitq_qwen4_gdn_gpu_test.v"
            "src/model/qwen4/qwen4_fitq_bf16_exact_gpu_test.v"
            "src/sys/cpu_ops/cpu_kernels_test.v"
            "src/sys/telemetry/request_log_fitq_test.v"
            "src/sys/telemetry/substrate_telemetry_test.v"
            "src/contracts/telemetry_schema_test.v"
            "src/loader/exlr8/exlr8_core_format_codec_test.v"
            "src/loader/exlr8/exlr8_core_dense_test.v"
            "src/loader/exlr8/exlr8_core_xxhash_test.v"
            "src/integration/exlr8_vectors_test.v"
            "src/integration/exlr8_loader_test.v"
            "src/integration/exlr8_adversarial_test.v"
            "src/integration/exlr8_gpu_test.v"
            "src/model/qwen4/exlr8_hooks_test.v"
            "src/model/qwen4/infra/exlr8_hooks_gpu_test.v"
            "src/model/qwen4/infra/exlr8_weights_test.v"
            "src/weight_reader/exlr8_e4m3_q4bin_lifecycle_test.v"
            "src/tokenizer/bpe_load_unigram_edge_test.v"
        )
        for req_test in "${required_tests[@]}"; do
            if [[ -f "${root}/${req_test}" ]]; then
                printf '%s\n' "${req_test}" >>"${test_list_file}"
            elif [[ "${selftest_fixture}" -ne 1 ]]; then
                echo "FAIL [required_tests] missing required test file: ${req_test}" >&2
                tests_rc=1
            fi
        done
        _fv_order_unique_file "${test_list_file}"
        test_count="$(_fv_count_lines_file "${test_list_file}")"
        if [[ "${mode}" == "required" && "${test_count}" -ne "${discovered_count}" ]]; then
            echo "FAIL [tests] required mode selected ${test_count} tests but discovered ${discovered_count} src/tools *_test.v files" >&2
            tests_rc=1
        fi
        local required_test_floor=555
        if [[ "${mode}" == "required" && "${selftest_fixture}" -eq 0 && "${discovered_count}" -lt "${required_test_floor}" ]]; then
            echo "FAIL [required_floor] discovered ${discovered_count} tests < floor ${required_test_floor} (possible missing/excluded test files)" >&2
            tests_rc=1
        fi
        if [[ "${mode}" == "required" ]]; then
            export ESV_NO_PASS_CACHE="${ESV_NO_PASS_CACHE:-0}"
        else
            export ESV_NO_PASS_CACHE=0
        fi
        if [[ "${changed_unmatched}" -eq 1 && "${test_count}" -eq 0 ]]; then
            echo "FAIL [tests] dirty src/*.v mapped to 0 test files and no required_tests[] available (mode=${mode})" >&2
            tests_rc=1
        elif [[ "${tests_rc}" -eq 0 && "${test_count}" -gt 0 ]]; then
            local cache_base="/tmp"
            v_bin="$(resolve_v_bin)"
            export ESV_V_BIN="${v_bin}"
            if [[ -w /dev/shm ]]; then
                cache_base="/dev/shm"
            elif [[ -n "${TMPDIR:-}" ]]; then
                cache_base="${TMPDIR}"
            fi
            vcache="${V3CACHE:-${cache_base}/es_vcache_$(id -u)}"
            mkdir -p "${vcache}" "${WORK_TMP}/test_logs"
            local local_cuda_arch="" has_gpu_test=0 tf_item=""
            local cpu_tools_chained=0 cpu_src_list="${WORK_TMP}/cpu_src.list" cpu_tools_list="${WORK_TMP}/cpu_tools.list"
            local cpu_src_cnt=0 cpu_tools_cnt=0 cpu_lane_list="${cpu_list_file}"
            local defer_full_cov=0 cpu_cov_trace="" merge_cpu_into_vcov=0
            while IFS= read -r tf_item; do
                if is_cuda_test "${tf_item}"; then
                    has_gpu_test=1
                    printf '%s\n' "${tf_item}" >>"${gpu_list_file}"
                else
                    printf '%s\n' "${tf_item}" >>"${cpu_list_file}"
                fi
            done < "${test_list_file}"
            cpu_count="$(_fv_count_lines_file "${cpu_list_file}")"
            gpu_count="$(_fv_count_lines_file "${gpu_list_file}")"
            gpu_test_count="${gpu_count}"
            if [[ "${defer_cuda_build}" -eq 1 && "${aborted_early}" -eq 0 ]]; then
                _fv_run_deferred_cuda_build_phase "${root}"
            fi
            if [[ "${aborted_early}" -eq 0 && "${tests_rc}" -eq 0 ]]; then
                local_cuda_arch="$(resolve_local_cuda_arch)"
                if ! local_cuda_dir="$(resolve_local_cuda_lib_dir "${root}")"; then
                    tests_rc=1
                fi
                IFS='|' read -r local_cuda_lib_state local_cuda_lib_path local_cuda_lib_sha local_cuda_kernels_dig \
                    <<< "$(local_cuda_lib_build_state "${root}" "${local_cuda_dir}")"
            fi
            if [[ "${aborted_early}" -ne 0 || "${tests_rc}" -ne 0 ]]; then
                :
            elif [[ "${has_gpu_test}" -eq 1 && "${local_cuda_arch}" == "MISSING_NVIDIA_SMI" ]]; then
                echo "FAIL [tests] /dev/nvidia0 present but nvidia-smi missing and no /proc GPU arch information; refusing silent CPU fallback" >&2
                tests_rc=1
            elif [[ "${has_gpu_test}" -eq 1 && "${local_cuda_arch}" == "UNKNOWN_LOCAL_CUDA_ARCH" ]]; then
                echo "FAIL [tests] local NVIDIA GPU present but architecture could not be determined; refusing silent CPU fallback" >&2
                tests_rc=1
            elif [[ "${has_gpu_test}" -eq 1 && -n "${local_cuda_arch}" && -z "${local_cuda_dir}" ]]; then
                echo "FAIL [tests] local NVIDIA GPU detected (arch=${local_cuda_arch}) but missing matching build/lib/${local_cuda_arch}/libes_kernels.so; refusing silent CPU fallback" >&2
                tests_rc=1
            elif [[ "${has_gpu_test}" -eq 1 && -n "${local_cuda_dir}" ]]; then
                if [[ "${local_cuda_lib_state}" == "stale" ]]; then
                    local stale_src=""
                    stale_src="$(local_cuda_lib_newer_sources "${root}" "${local_cuda_lib_path}")"
                    if [[ "${mode}" == "required" ]]; then
                        echo "FAIL [cuda] local CUDA kernel lib ${local_cuda_lib_path} is STALE (newer source: ${stale_src}); required mode demands a fresh local kernel build (run make build / fast_verify --build)" >&2
                        tests_rc=1
                    else
                        echo "WARN [cuda] local CUDA kernel lib ${local_cuda_lib_path} is stale (newer source: ${stale_src}); required mode would fail closed" >&2
                    fi
                fi
                if [[ "${tests_rc}" -eq 0 ]]; then
                    echo "[tests] local CUDA GPU enabled (arch=${local_cuda_arch}, lib=${local_cuda_dir}, build_state=${local_cuda_lib_state}) for *_gpu_test.v"
                fi
            fi
            if [[ "${aborted_early}" -eq 0 && "${tests_rc}" -eq 0 ]]; then
                local cov_jobs=1 gpu_jobs=0 spills_jobs=0 cpu_jobs=0 cov_spills_jobs=1
                local gpu_run_jobs=1
                local need_gpu_lane=0
                local chain_cov_comp=0 lane1_jobs=1
                if [[ "${cpu_pre_started}" -eq 0 && "${mode}" == "required" && "${cpu_count}" -gt 0 && "${merge_cpu_into_vcov:-0}" -eq 0 ]]; then
                    defer_full_cov=1
                    cpu_cov_trace="${WORK_TMP}/cpu_cov_trace"
                fi
                # Single parallel wave: optional build + compliance + (coverage -> kernel_spills) + CPU + GPU+proofs
                # overlap strictly <= max_total_jobs (< 50% host CPU); no serial V-build or precheck barrier.
                if [[ "${gpu_count}" -gt 0 || "${do_cuda_proofs}" -eq 1 ]]; then
                    need_gpu_lane=1
                fi
                if [[ "${build_lane_mode}" == "v_bin" ]]; then
                    if (( max_total_jobs >= 6 )); then
                        build_jobs=2
                    else
                        build_jobs=1
                    fi
                else
                    build_jobs=0
                fi
                if [[ "${mode}" == "required" && "${cpu_count}" -gt 0 && "${need_gpu_lane}" -eq 1 && -f "${comp_script}" ]]; then
                    if [[ "${selftest_fixture}" -eq 0 ]] && (( max_total_jobs >= 6 )); then
                        # Overlap compliance (runs mutation_gate first + scales dynamically) with
                        # (line_coverage -> spills -> cpu_tools), CPU, GPU, and optional build at T=0
                        # within exact 6-slot budget so slow ccov/vcov never starves compliance.
                        chain_cov_comp=0
                        mut_pre_jobs=0
                        comp_jobs=1
                        cov_spills_jobs=1
                        cov_jobs=1
                        spills_jobs=1
                        gpu_run_jobs=1
                        if [[ "${build_lane_mode}" == "v_bin" ]]; then
                            build_jobs=1
                            gpu_jobs=1
                        else
                            build_jobs=0
                            gpu_jobs=2
                        fi
                        cpu_jobs=$(( max_total_jobs - build_jobs - comp_jobs - cov_spills_jobs - gpu_jobs ))
                        if (( cpu_jobs < 1 )); then cpu_jobs=1; fi
                    else
                        chain_cov_comp=1
                        lane1_jobs=1
                        gpu_jobs=1
                        gpu_run_jobs=1
                        mut_pre_jobs=0
                        if [[ "${build_lane_mode}" == "v_bin" ]]; then
                            build_jobs=1
                        else
                            build_jobs=0
                        fi
                        cpu_jobs=$(( max_total_jobs - build_jobs - lane1_jobs - gpu_jobs ))
                        if (( cpu_jobs < 1 )); then cpu_jobs=1; fi
                        comp_jobs="${lane1_jobs}"
                        cov_spills_jobs="${lane1_jobs}"
                        cov_jobs="${lane1_jobs}"
                        spills_jobs="${lane1_jobs}"
                    fi
                elif [[ "${mode}" == "required" ]]; then
                    cov_spills_jobs=1
                    comp_jobs=1
                    if (( max_total_jobs >= 6 )); then
                        if (( build_jobs >= 2 )); then
                            gpu_jobs=1
                            gpu_run_jobs=1
                        elif (( build_jobs == 1 )); then
                            gpu_jobs=2
                            gpu_run_jobs=1
                        else
                            gpu_jobs=3
                            gpu_run_jobs=1
                        fi
                    else
                        gpu_jobs=1
                        gpu_run_jobs=1
                    fi
                    cov_jobs="${cov_spills_jobs}"
                    spills_jobs="${cov_spills_jobs}"
                else
                    cov_spills_jobs=1
                    cov_jobs=1
                    spills_jobs=0
                    if (( max_total_jobs <= 5 )) || { (( build_jobs >= 2 )) && (( max_total_jobs <= 6 )); }; then
                        comp_jobs=1
                    else
                        comp_jobs=2
                    fi
                    gpu_jobs=1
                    gpu_run_jobs=1
                fi
                if [[ "${chain_cov_comp}" -eq 0 ]]; then
                    if [[ "${need_gpu_lane}" -eq 0 ]]; then
                        gpu_jobs=0
                        gpu_run_jobs=1
                        if [[ "${cpu_pre_started}" -eq 1 ]]; then
                            cpu_jobs=$([[ "${cpu_pre_done}" -eq 0 ]] && echo "${cpu_pre_jobs}" || echo 0)
                        else
                            cpu_jobs=$(( max_total_jobs - build_jobs - comp_jobs - cov_spills_jobs ))
                        fi
                    elif [[ "${cpu_count}" -eq 0 || ( "${cpu_pre_started}" -eq 1 && "${cpu_pre_done}" -eq 1 ) ]]; then
                        cpu_jobs=0
                        gpu_jobs=$(( max_total_jobs - build_jobs - comp_jobs - cov_spills_jobs ))
                        if (( gpu_jobs < 1 )); then gpu_jobs=1; fi
                        gpu_run_jobs=1
                    elif [[ "${cpu_pre_started}" -eq 1 ]]; then
                        cpu_jobs="${cpu_pre_jobs}"
                        gpu_jobs=$(( max_total_jobs - build_jobs - comp_jobs - cov_spills_jobs - cpu_pre_jobs ))
                        if (( gpu_jobs < 1 )); then gpu_jobs=1; fi
                        gpu_run_jobs=1
                    else
                        cpu_jobs=$(( max_total_jobs - build_jobs - comp_jobs - cov_spills_jobs - gpu_jobs ))
                    fi
                fi
                if [[ "${cpu_pre_started}" -eq 0 && "${mode}" == "required" && "${cpu_count}" -gt 0 && "${merge_cpu_into_vcov:-0}" -eq 0 ]]; then
                    local _ct_counts=""
                    if _ct_counts="$(_fv_partition_cpu_src_tools "${cpu_list_file}" "${cpu_src_list}" "${cpu_tools_list}" "${cpu_count}")"; then
                        read -r cpu_src_cnt cpu_tools_cnt <<< "${_ct_counts}"
                        if (( cpu_src_cnt > 0 && cpu_tools_cnt > 0 )); then
                            cpu_tools_chained=1
                            cpu_lane_list="${cpu_src_list}"
                        fi
                    else
                        tests_rc=1
                    fi
                fi
                if [[ "${cpu_count}" -gt 0 && ! ( "${cpu_pre_started}" -eq 1 && "${cpu_pre_done}" -eq 1 ) ]] && (( cpu_jobs < 1 )); then cpu_jobs=1; fi
                if [[ "${need_gpu_lane}" -eq 1 ]] && (( gpu_jobs < 1 )); then gpu_jobs=1; fi
                export ESV_COV_JOBS="${cov_spills_jobs}"
                export ESV_MAX_GPU_RUN_JOBS="${gpu_run_jobs}"
                export ESV_SPILLS_JOBS="${spills_jobs}"
                local _chain_lbl="cov_spills_then_comp"
                if [[ "${cpu_tools_chained}" -eq 1 ]]; then
                    _chain_lbl="cov_spills_comp_tools(${cpu_tools_cnt})"
                fi
                _fv_emit_wave_banner "${test_count}" "${mode}" "${max_total_jobs}" "${mut_pre_jobs}" "${build_lane_mode}" "${build_jobs}" "${chain_cov_comp}" "${_chain_lbl}" "${lane1_jobs}" "${comp_jobs}" "${cov_spills_jobs}" "${cov_jobs}" "${spills_jobs}" "${cpu_tools_chained}" "${cpu_src_cnt}" "${cpu_count}" "${cpu_jobs}" "${gpu_count}" "${do_cuda_proofs}" "${gpu_jobs}" "${gpu_run_jobs}" "${merge_cpu_into_vcov}" "${include_cuda}"
            fi
        elif [[ "${tests_rc}" -eq 0 ]]; then
            echo "[tests] 0 test files selected (mode=${mode}, cuda=${include_cuda})"
        fi
        if [[ "${tests_rc}" -ne 0 ]]; then
            if [[ -n "${cpu_pre_pid}" ]]; then
                _fv_ov_stop_drop "${WORK_TMP}" "${cpu_pre_pid}"
                cpu_pre_pid=""
            fi
            aborted_early=1
            if [[ "${mode}" == "required" && "${do_cuda_proofs}" -eq 0 && "${selftest_fixture}" -eq 0 ]]; then
                cuda_proofs_rc=1
                echo "FAIL [cuda_proofs] required mode requires executed CUDA proofs (no local CUDA GPU detected and --cuda-proofs not enabled)" >&2
                pb_record_stage_ms "cuda_proofs" "0" "fail"
            fi
            t_tests1="$(now_ms)"
            tests_ms=$((t_tests1 - t_tests0))
        fi
    fi

    # Parallel post-compliance fan-out: overlap CPU tests, GPU tests + CUDA proofs,
    # line_coverage -> full_coverage_gate, symbol_coverage, kernel_spills, and mutation_gate.
    local line_cov_script="${root}/scripts/check_line_coverage.sh"
    local line_cov_report="${WORK_TMP}/cpu_line_coverage_report.txt"
    local sym_cov_script="${root}/scripts/check_symbol_coverage.sh"
    local sym_cov_report="${WORK_TMP}/v_cuda_symbol_coverage_report.txt"
    local full_cov_script="${root}/scripts/check_full_coverage_gate.sh"
    local full_cov_report="${WORK_TMP}/full_coverage_gate_report.txt"
    local kernel_spills_script="${root}/scripts/check_kernel_spills.sh"
    local kernel_spills_report="${WORK_TMP}/kernel_spills_report.txt"
    local mutation_gate_script="${root}/scripts/gates/release_integrity/mutation_gate.sh"
    local mutation_gate_report="${WORK_TMP}/mutation_gate_report.txt"
    local rbg_script="${root}/scripts/gates/parity_runtime/runtime_behavioral_gate.sh"
    local rbg_report="${WORK_TMP}/runtime_behavioral_gate_report.txt"
    local ui_gate_script="${root}/scripts/gates/parity_runtime/admin_ui_runtime_gate.sh"
    local ui_gate_report="${WORK_TMP}/admin_ui_runtime_gate_report.txt"

    if [[ "${aborted_early}" -ne 0 ]]; then
        if [[ -n "${comp_pid}" ]]; then
            _fv_ov_stop_drop "${WORK_TMP}" "${comp_pid}"
            comp_pid=""
        fi
        if [[ -n "${cpu_pre_pid}" ]]; then
            _fv_ov_stop_drop "${WORK_TMP}" "${cpu_pre_pid}"
            cpu_pre_pid=""
        fi
    fi
    if [[ "${aborted_early}" -eq 0 ]]; then
        local lane_pid="" pre_failed=0 wait_rc=0 apid=""
        local -a remaining_pids=()
        # Fast fail-closed manifest parity check (~12ms) before launching the single parallel wave.
        if [[ "${do_cuda_proofs}" -eq 1 ]]; then
            local manifest_rc=0 tcp_m0 tcp_m1
            tcp_m0="$(now_ms)"
            set +e
            check_cuda_proof_manifest "${root}"
            manifest_rc=$?
            set -e
            tcp_m1="$(now_ms)"
            if [[ "${manifest_rc}" -ne 0 ]]; then
                printf '%d\n' "$((tcp_m1 - tcp_m0))" > "${WORK_TMP}/cuda_proofs.ms"
                printf '%d\n' "${manifest_rc}" > "${WORK_TMP}/cuda_proofs.rc"
                if [[ ! -f "${fail_fast_file}" ]]; then
                    printf 'cuda_proofs_manifest\n' > "${fail_fast_file}"
                fi
                pre_failed=1
                tests_rc=1
                cuda_proofs_rc="${manifest_rc}"
            fi
        fi

        # Single parallel wave: each lane runs in its own setsid process group (PGID == PID)
        # so watchdog/fail-fast kills reap all grandchildren cleanly; sum <= max_total_jobs (< 50% host CPU).
        if [[ "${pre_failed}" -eq 0 && ! -f "${fail_fast_file}" ]]; then
            if [[ "${selftest_fixture}" -eq 0 && "${cpu_pre_started}" -eq 0 ]]; then
                local _etr_rc=0
                if _fv_ensure_test_runner >/dev/null; then
                    _etr_rc=0
                else
                    _etr_rc=$?
                    echo "WARN [test_runner] pre-wave _fv_ensure_test_runner failed (rc=${_etr_rc})" >&2
                fi
            fi
            local -a wave_pids=()
            _fv_prepare_cpu_pre_for_wave wave_pids
            if [[ "${pre_failed}" -eq 0 && ! -f "${fail_fast_file}" ]]; then
            rm -f "${WORK_TMP}/lanes_recorded"
            if [[ "${pre_failed}" -eq 0 && "${build_lane_mode}" == "v_bin" ]]; then
                rm -f "${WORK_TMP}/build.ms" "${WORK_TMP}/build.rc"
                if [[ ! -f "${fail_fast_file}" ]] && _fv_throttle_wave_slot "${max_total_jobs}" "${build_jobs}" "${fail_fast_file}" wave_pids; then
                    _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_v_bin_build_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${WORK_TMP}" "${build_jobs}" "${fail_fast_file}" "${max_total_jobs}" </dev/null &
                    build_pid=$!
                    wave_pids+=("${build_pid}")
                    _fv_record_lane "${WORK_TMP}" "${build_pid}" "${build_jobs}"
                fi
            fi
            if [[ "${chain_cov_comp}" -eq 1 ]]; then
                if [[ ! -f "${fail_fast_file}" ]] && _fv_throttle_wave_slot "${max_total_jobs}" "${lane1_jobs}" "${fail_fast_file}" wave_pids; then
                    _fv_setsid_cmd bash -euo pipefail -c '
                        source "$1"; source "$2"; shift 2
                        _fv_run_cov_spills_comp_lane "$@"
                    ' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${WORK_TMP}" "${mode}" "${cov_spills_jobs}" "${max_total_jobs}" "${kernel_spills_script}" "${kernel_spills_report}" "${comp_script}" "${comp_out}" "${comp_jobs}" "${fail_fast_file}" "${v_bin}" "${vcache}" "${cpu_tools_chained}" "${cpu_tools_list}" "${defer_full_cov}" </dev/null &
                    comp_pid=$!
                    wave_pids+=("${comp_pid}")
                    _fv_record_lane "${WORK_TMP}" "${comp_pid}" "${lane1_jobs}"
                fi
            else
                if [[ "${selftest_fixture}" -eq 0 && "${mode}" == "required" && -f "${line_cov_script}" ]] && command -v gcc >/dev/null 2>&1 && command -v gcov >/dev/null 2>&1; then
                    printf '%d\n' "$$" > "${WORK_TMP}/fv_owns_v_line_cov"
                fi
                if [[ -f "${comp_script}" && ! -f "${fail_fast_file}" ]] && _fv_throttle_wave_slot "${max_total_jobs}" "${comp_jobs}" "${fail_fast_file}" wave_pids; then
                    _fv_setsid_cmd bash -euo pipefail -c '
                        source "$1"; source "$2"
                        root="$3"; work_tmp="$4"; comp_script="$5"; comp_out="$6"; cjobs="$7"; ff="$8"; max_tot="$9"
                        comp_lane_pid="${BASHPID:-$$}"
                        set +e
                        tc0="$(now_ms)"
                        (cd "${root}" && ESV_FV_WORK_TMP="${work_tmp}" ESV_FV_LANE_PID="${comp_lane_pid}" ESV_FV_MAX_TOTAL="${max_tot}" ESV_MAX_TOTAL_JOBS="${cjobs}" ESV_COV_JOBS=1 esv_run_lowprio bash "${comp_script}" --strict) >"${comp_out}" 2>&1
                        crc=$?
                        tc1="$(now_ms)"
                        echo "[lane] compliance done (rc=${crc}, ms=$((tc1 - tc0)))"
                        printf "%d\n" "$((tc1 - tc0))" > "${work_tmp}/comp.ms"
                        printf "%d\n" "${crc}" > "${work_tmp}/comp.rc"
                        if [[ "${crc}" -ne 0 && ! -f "${ff}" ]]; then
                            printf "compliance\n" > "${ff}"
                        fi
                        exit "${crc}"
                    ' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${WORK_TMP}" "${comp_script}" "${comp_out}" "${comp_jobs}" "${fail_fast_file}" "${max_total_jobs}" </dev/null &
                    comp_pid=$!
                    wave_pids+=("${comp_pid}")
                    _fv_record_lane "${WORK_TMP}" "${comp_pid}" "${comp_jobs}"
                fi
                if _fv_throttle_wave_slot "${max_total_jobs}" "${cov_spills_jobs}" "${fail_fast_file}" wave_pids; then
                    _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_cov_then_spills_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${WORK_TMP}" "${mode}" "${cov_spills_jobs}" "${max_total_jobs}" "${kernel_spills_script}" "${kernel_spills_report}" "${fail_fast_file}" "${defer_full_cov}" "${v_bin}" "${vcache}" "${cpu_tools_chained}" "${cpu_tools_list}" </dev/null &
                    lane_pid=$!
                    wave_pids+=("${lane_pid}")
                    _fv_record_lane "${WORK_TMP}" "${lane_pid}" "${cov_spills_jobs}"
                fi
            fi
            if [[ "${mode}" == "required" && -z "${comp_pid}" && ! -f "${fail_fast_file}" ]]; then
                _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_script_stage_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${WORK_TMP}" "sym_cov" "v_cuda_symbol_coverage" "${sym_cov_script}" "${sym_cov_report}" </dev/null &
                lane_pid=$!
                wave_pids+=("${lane_pid}")
                _fv_record_lane "${WORK_TMP}" "${lane_pid}" 1
                _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_script_stage_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${WORK_TMP}" "mutation_gate" "mutation_gate" "${mutation_gate_script}" "${mutation_gate_report}" --repo "${root}" </dev/null &
                lane_pid=$!
                wave_pids+=("${lane_pid}")
                _fv_record_lane "${WORK_TMP}" "${lane_pid}" 1
                if [[ -f "${rbg_script}" ]]; then
                    _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_script_stage_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${WORK_TMP}" "rbg" "runtime_behavioral_gate" "${rbg_script}" "${rbg_report}" --repo "${root}" </dev/null &
                    lane_pid=$!
                    wave_pids+=("${lane_pid}")
                    _fv_record_lane "${WORK_TMP}" "${lane_pid}" 1
                fi
                if [[ -f "${ui_gate_script}" ]]; then
                    _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_script_stage_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${WORK_TMP}" "ui_gate" "admin_ui_runtime_gate" "${ui_gate_script}" "${ui_gate_report}" --repo "${root}" </dev/null &
                    lane_pid=$!
                    wave_pids+=("${lane_pid}")
                    _fv_record_lane "${WORK_TMP}" "${lane_pid}" 1
                fi
            fi
            if [[ "${cpu_pre_started}" -eq 0 ]]; then
                t_tests0="$(now_ms)"
            fi
            if [[ "${gpu_count}" -gt 0 || "${do_cuda_proofs}" -eq 1 || ( "${mode}" == "required" && "${do_cuda_proofs}" -eq 0 ) ]] && [[ ! -f "${fail_fast_file}" ]] && _fv_throttle_wave_slot "${max_total_jobs}" "${gpu_jobs:-${jobs}}" "${fail_fast_file}" wave_pids; then
                _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_gpu_chain_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${v_bin}" "${vcache}" "${WORK_TMP}" "${gpu_jobs:-${jobs}}" "${local_cuda_dir}" "${gpu_list_file}" "${gpu_count}" "${do_cuda_proofs}" "${mode}" "${selftest_fixture}" "${local_cuda_lib_sha}" "${max_total_jobs}" </dev/null &
                lane_pid=$!
                GPU_PID="${lane_pid}"
                wave_pids+=("${lane_pid}")
                _fv_record_lane "${WORK_TMP}" "${lane_pid}" "${gpu_jobs:-${jobs}}"
            fi
            if [[ "${cpu_pre_started}" -eq 0 && "${cpu_count}" -gt 0 && "${merge_cpu_into_vcov:-0}" -eq 0 && ! -f "${fail_fast_file}" ]] && _fv_throttle_wave_slot "${max_total_jobs}" "${cpu_jobs:-${jobs}}" "${fail_fast_file}" wave_pids; then
                _fv_setsid_cmd bash -euo pipefail -c '
                    source "$1"; source "$2"
                    root="$3"; v_bin="$4"; vcache="$5"; work_tmp="$6"; cjobs="$7"; clist="$8"; ff="$9"; ctrace="${10}"; max_tot="${11}"
                    set +e
                    t0="$(now_ms)"
                    ESV_FV_WORK_TMP="${work_tmp}" ESV_FV_LANE_PID="${BASHPID:-$$}" ESV_FV_MAX_TOTAL="${max_tot}" \
                        _fv_run_cpu_tests_fast "${root}" "${v_bin}" "${vcache}" "${work_tmp}" "${cjobs}" "${clist}" "${ctrace}"
                    rc=$?
                    t1="$(now_ms)"
                    printf "%d\n" "$((t1 - t0))" > "${work_tmp}/cpu_tests.ms"
                    printf "%d\n" "${rc}" > "${work_tmp}/cpu_tests.rc"
                    if [[ "${rc}" -ne 0 && ! -f "${ff}" ]]; then
                        printf "cpu_tests\n" > "${ff}"
                    fi
                    exit "${rc}"
                ' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${v_bin}" "${vcache}" "${WORK_TMP}" "${cpu_jobs:-${jobs}}" "${cpu_lane_list}" "${fail_fast_file}" "${cpu_cov_trace}" "${max_total_jobs}" </dev/null &
                lane_pid=$!
                wave_pids+=("${lane_pid}")
                _fv_record_lane "${WORK_TMP}" "${lane_pid}" "${cpu_jobs:-${jobs}}"
            fi
            if (( mut_pre_jobs > 0 )) && [[ -f "${mutation_gate_script}" && ! -f "${fail_fast_file}" ]] && _fv_throttle_wave_slot "${max_total_jobs}" "${mut_pre_jobs}" "${fail_fast_file}" wave_pids; then
                _fv_setsid_cmd bash -euo pipefail -c 'source "$1"; source "$2"; shift 2; _fv_run_mut_pre_lane "$@"' _ "${_fv_cpu_budget}" "${_fv_helpers}" "${root}" "${WORK_TMP}" "${mutation_gate_script}" "${mut_pre_jobs}" "${fail_fast_file}" </dev/null &
                mut_pre_pid=$!
                wave_pids+=("${mut_pre_pid}")
                _fv_record_lane "${WORK_TMP}" "${mut_pre_pid}" "${mut_pre_jobs}"
            fi
            : > "${WORK_TMP}/lanes_recorded"
            while [[ "${#wave_pids[@]}" -gt 0 ]]; do
                if [[ -f "${fail_fast_file}" ]]; then
                    for apid in "${wave_pids[@]}"; do
                        if kill -0 "${apid}" >/dev/null 2>&1; then
                            _fv_kill_tree "${apid}"
                        fi
                    done
                    for apid in "${wave_pids[@]}"; do
                        set +e
                        wait "${apid}" >/dev/null 2>&1
                        set -e
                    done
                    break
                fi
                set +e
                wait -n "${wave_pids[@]}"
                wait_rc=$?
                set -e
                remaining_pids=()
                for apid in "${wave_pids[@]}"; do
                    if kill -0 "${apid}" >/dev/null 2>&1; then
                        remaining_pids+=("${apid}")
                    fi
                done
                if [[ "${wait_rc}" -ne 0 || -f "${fail_fast_file}" ]]; then
                    for apid in "${remaining_pids[@]}"; do
                        _fv_kill_tree "${apid}"
                    done
                    for apid in "${remaining_pids[@]}"; do
                        set +e
                        wait "${apid}" >/dev/null 2>&1
                        set -e
                    done
                    break
                fi
                wave_pids=("${remaining_pids[@]}")
            done
            cpu_pre_pid=""
            fi
        elif [[ -n "${comp_pid}" || -n "${cpu_pre_pid}" ]]; then
            if [[ -n "${comp_pid}" ]]; then
                _fv_ov_stop_drop "${WORK_TMP}" "${comp_pid}"
                comp_pid=""
            fi
            if [[ -n "${cpu_pre_pid}" ]]; then
                _fv_ov_stop_drop "${WORK_TMP}" "${cpu_pre_pid}"
                cpu_pre_pid=""
            fi
        fi
        GPU_PID=""
        if [[ -n "${comp_pid}" ]]; then
            comp_rc="$(cat "${WORK_TMP}/comp.rc" 2>/dev/null || echo 1)"
            comp_ms="$(cat "${WORK_TMP}/comp.ms" 2>/dev/null || echo 0)"
            comp_pid=""
            if [[ "${mode}" == "required" && "${comp_rc}" -eq 0 && ! -f "${fail_fast_file}" ]]; then
                _fv_reuse_comp_gates "${root}" "${WORK_TMP}" "${comp_out}" "${sym_cov_script}" "${sym_cov_report}" "${mutation_gate_script}" "${mutation_gate_report}" "${rbg_script}" "${rbg_report}" "${ui_gate_script}" "${ui_gate_report}"
            fi
        fi
        t_tests1="$(now_ms)"
        tests_ms=$((t_tests1 - t_tests0))

        # Collect per-lane results and persist receipt reports for passing stages.
        if [[ "${build_lane_mode}" == "v_bin" ]]; then
            _fv_collect_v_bin_build_result "${WORK_TMP}" "${fail_fast_file}" "${build_pid}" "${cuda_build_ms}"
            build_pid=""
        fi
        local cpu_rc=0 gpu_rc=0
        if [[ "${cpu_count}" -gt 0 ]]; then
            cpu_rc="$(cat "${WORK_TMP}/cpu_tests.rc" 2>/dev/null || echo 1)"
            cpu_tests_ms="$(cat "${WORK_TMP}/cpu_tests.ms" 2>/dev/null || echo 0)"
            if [[ "${cpu_tools_chained}" -eq 1 ]]; then
                local ct_rc_col=1 ct_ms_col=0
                if [[ -f "${WORK_TMP}/cpu_tools.rc" ]]; then
                    ct_rc_col="$(cat "${WORK_TMP}/cpu_tools.rc")"
                else
                    ct_rc_col=1
                fi
                ct_ms_col="$(cat "${WORK_TMP}/cpu_tools.ms" 2>/dev/null || echo 0)"
                if [[ "${ct_rc_col}" -ne 0 ]]; then
                    cpu_rc=1
                fi
                if [[ "${ct_ms_col}" =~ ^[0-9]+$ && "${cpu_tests_ms}" =~ ^[0-9]+$ ]] && (( ct_ms_col > cpu_tests_ms )); then
                    cpu_tests_ms="${ct_ms_col}"
                fi
            fi
        fi
        if [[ "${gpu_count}" -gt 0 ]]; then
            gpu_rc="$(cat "${WORK_TMP}/gpu_tests.rc" 2>/dev/null || echo 1)"
            gpu_tests_ms="$(cat "${WORK_TMP}/gpu_tests.ms" 2>/dev/null || echo 0)"
        fi
        if [[ "${cpu_rc}" -ne 0 || "${gpu_rc}" -ne 0 ]]; then
            tests_rc=1
        fi
        if [[ "${do_cuda_proofs}" -eq 1 ]]; then
            cuda_proofs_rc="$(cat "${WORK_TMP}/cuda_proofs.rc" 2>/dev/null || echo 1)"
            cuda_proofs_ms="$(cat "${WORK_TMP}/cuda_proofs.ms" 2>/dev/null || echo 0)"
            pb_record_stage_ms "cuda_proofs" "${cuda_proofs_ms}" "$([[ "${cuda_proofs_rc}" -eq 0 ]] && echo ok || echo fail)"
        elif [[ "${mode}" == "required" ]]; then
            if [[ "${selftest_fixture}" -eq 1 && "${do_cuda_proofs}" -eq 0 ]]; then
                pb_mark_skipped "cuda_proofs"
            else
                cuda_proofs_rc="$(cat "${WORK_TMP}/cuda_proofs.rc" 2>/dev/null || echo 1)"
                pb_record_stage_ms "cuda_proofs" "0" "fail"
            fi
        else
            pb_mark_skipped "cuda_proofs"
        fi
        line_cov_ran="$(cat "${WORK_TMP}/line_cov.ran" 2>/dev/null || echo 0)"
        line_cov_ms="$(cat "${WORK_TMP}/line_cov.ms" 2>/dev/null || echo 0)"
        if [[ -f "${WORK_TMP}/line_cov.rc" ]]; then
            line_cov_rc="$(cat "${WORK_TMP}/line_cov.rc")"
        fi
        if [[ -s "${line_cov_report}" ]]; then
            cat "${line_cov_report}"
        fi
        if [[ "${line_cov_ran}" -eq 1 ]]; then
            if [[ "${line_cov_rc}" -eq 0 ]] && _fv_file_matches_re "${line_cov_report}" '^COVERAGE_SCOPE: v_line=measured'; then
                v_line_coverage_state="measured"
                v_line_coverage_pct="$(_fv_report_field2 "${line_cov_report}" "V_COVERAGE_PCT:")"
                if [[ -z "${v_line_coverage_pct}" ]]; then
                    v_line_coverage_state="FAILED"
                    line_cov_rc=1
                fi
            elif [[ "${line_cov_rc}" -ne 0 ]]; then
                v_line_coverage_state="FAILED"
            elif [[ "${line_cov_rc}" -eq 0 && -f "${WORK_TMP}/fv_owns_v_line_cov" ]]; then
                echo "FAIL [line_coverage] missing COVERAGE_SCOPE: v_line=measured in delegated v_line_coverage run" >&2
                v_line_coverage_state="FAILED"
                line_cov_rc=1
            fi
            if [[ "${line_cov_rc}" -eq 0 ]]; then
                cpu_line_coverage_ok=1
                if [[ "${mode}" == "required" ]]; then
                    cpu_cov_report_sha="$(cat "${WORK_TMP}/cpu_cov.sha" 2>/dev/null || echo "")"
                    if [[ ! "${cpu_cov_report_sha}" =~ ^[0-9a-f]{64}$ ]]; then
                        cpu_line_coverage_ok=0
                        line_cov_rc=1
                    fi
                fi
            fi
            pb_record_stage_ms "line_coverage" "${line_cov_ms}" "$([[ "${line_cov_rc}" -eq 0 ]] && echo ok || echo fail)"
        elif [[ "${mode}" == "required" && "${line_cov_rc}" -ne 0 ]]; then
            pb_record_stage_ms "line_coverage" "0" "fail"
        else
            pb_mark_skipped "line_coverage"
        fi
        if [[ "${mode}" == "required" ]]; then
            sym_cov_ran="$(cat "${WORK_TMP}/sym_cov.ran" 2>/dev/null || echo 0)"
            sym_cov_ms="$(cat "${WORK_TMP}/sym_cov.ms" 2>/dev/null || echo 0)"
            if [[ -f "${WORK_TMP}/sym_cov.rc" ]]; then
                sym_cov_rc="$(cat "${WORK_TMP}/sym_cov.rc")"
            elif [[ -f "${fail_fast_file}" ]]; then
                sym_cov_rc=0
            else
                sym_cov_rc=1
            fi
            if [[ "${sym_cov_ran}" -eq 1 ]]; then
                if [[ "${sym_cov_rc}" -eq 0 ]]; then
                    v_cuda_symbol_coverage_ok=1
                    if ! sym_cov_report_sha="$(persist_receipt_report "${root}" "${sym_cov_report}" "latest_v_cuda_symbol_coverage_report.txt")"; then
                        v_cuda_symbol_coverage_ok=0
                        sym_cov_rc=1
                    fi
                else
                    echo "FAIL [v_cuda_symbol_coverage] check_symbol_coverage.sh exited ${sym_cov_rc}" >&2
                    if [[ -s "${sym_cov_report}" ]]; then
                        tail -n 20 "${sym_cov_report}" >&2
                    else
                        echo "(no output captured: ${sym_cov_report})" >&2
                    fi
                fi
                pb_record_stage_ms "v_cuda_symbol_coverage" "${sym_cov_ms}" "$([[ "${sym_cov_rc}" -eq 0 ]] && echo ok || echo fail)"
            elif [[ "${sym_cov_rc}" -ne 0 ]]; then
                pb_record_stage_ms "v_cuda_symbol_coverage" "0" "fail"
            fi
            if [[ "${defer_full_cov}" -eq 1 && "${line_cov_rc}" -eq 0 && "${cpu_rc}" -eq 0 && ! -f "${fail_fast_file}" ]]; then
                _fv_run_deferred_full_cov_gate "${root}" "${WORK_TMP}" "${full_cov_script}" "${full_cov_report}" "${cpu_cov_trace}" "${fail_fast_file}" "${ESV_NO_PASS_CACHE:-0}" || :
            fi
            full_cov_ran="$(cat "${WORK_TMP}/full_cov.ran" 2>/dev/null || echo 0)"
            full_cov_ms="$(cat "${WORK_TMP}/full_cov.ms" 2>/dev/null || echo 0)"
            if [[ -f "${WORK_TMP}/full_cov.rc" ]]; then
                full_cov_rc="$(cat "${WORK_TMP}/full_cov.rc")"
            elif [[ -f "${fail_fast_file}" ]]; then
                full_cov_rc=0
            else
                full_cov_rc=1
            fi
            if [[ "${full_cov_ran}" -eq 1 ]]; then
                if [[ "${full_cov_rc}" -eq 0 ]]; then
                    full_coverage_gate_ok=1
                    if ! full_cov_report_sha="$(persist_receipt_report "${root}" "${full_cov_report}" "latest_full_coverage_gate_report.txt")"; then
                        full_coverage_gate_ok=0
                        full_cov_rc=1
                    fi
                else
                    echo "FAIL [full_coverage_gate] check_full_coverage_gate.sh exited ${full_cov_rc}" >&2
                    if [[ -s "${full_cov_report}" ]]; then
                        tail -n 30 "${full_cov_report}" >&2
                    else
                        echo "(no output captured: ${full_cov_report})" >&2
                    fi
                fi
                pb_record_stage_ms "full_coverage_gate" "${full_cov_ms}" "$([[ "${full_cov_rc}" -eq 0 ]] && echo ok || echo fail)"
            elif [[ "${full_cov_rc}" -ne 0 ]]; then
                pb_record_stage_ms "full_coverage_gate" "0" "fail"
            fi
            if [[ "${cpu_line_coverage_ok}" -eq 1 && "${v_cuda_symbol_coverage_ok}" -eq 1 && "${full_coverage_gate_ok}" -eq 1 ]]; then
                full_coverage_ok=1
            fi
            kernel_spills_ran="$(cat "${WORK_TMP}/kernel_spills.ran" 2>/dev/null || echo 0)"
            kernel_spills_ms="$(cat "${WORK_TMP}/kernel_spills.ms" 2>/dev/null || echo 0)"
            if [[ -f "${WORK_TMP}/kernel_spills.rc" ]]; then
                kernel_spills_rc="$(cat "${WORK_TMP}/kernel_spills.rc")"
            elif [[ -f "${fail_fast_file}" ]]; then
                kernel_spills_rc=0
            else
                kernel_spills_rc=1
            fi
            if [[ -s "${kernel_spills_report}" ]]; then
                cat "${kernel_spills_report}"
            fi
            if [[ "${kernel_spills_ran}" -eq 1 ]]; then
                if [[ "${kernel_spills_rc}" -eq 0 ]]; then
                    kernel_spills_ok=1
                    if ! kernel_spills_report_sha="$(persist_receipt_report "${root}" "${kernel_spills_report}" "latest_kernel_spills_report.txt")"; then
                        kernel_spills_ok=0
                        kernel_spills_rc=1
                    fi
                else
                    echo "FAIL [kernel_spills] check_kernel_spills.sh exited ${kernel_spills_rc}" >&2
                fi
                pb_record_stage_ms "kernel_spills" "${kernel_spills_ms}" "$([[ "${kernel_spills_rc}" -eq 0 ]] && echo ok || echo fail)"
            elif [[ "${kernel_spills_rc}" -ne 0 ]]; then
                pb_record_stage_ms "kernel_spills" "0" "fail"
            fi
            mutation_gate_ran="$(cat "${WORK_TMP}/mutation_gate.ran" 2>/dev/null || echo 0)"
            mutation_gate_ms="$(cat "${WORK_TMP}/mutation_gate.ms" 2>/dev/null || echo 0)"
            if [[ -f "${WORK_TMP}/mutation_gate.rc" ]]; then
                mutation_gate_rc="$(cat "${WORK_TMP}/mutation_gate.rc")"
            elif [[ -f "${fail_fast_file}" ]]; then
                mutation_gate_rc=0
            else
                mutation_gate_rc=1
            fi
            if [[ -n "${mut_pre_pid}" ]]; then
                _fv_merge_mut_pre_result "${WORK_TMP}" "${fail_fast_file}" "${mutation_gate_report}"
                mut_pre_pid=""
            fi
            if [[ -s "${mutation_gate_report}" ]]; then
                cat "${mutation_gate_report}"
            fi
            if [[ "${mutation_gate_ran}" -eq 1 ]]; then
                if [[ "${mutation_gate_rc}" -ne 0 ]]; then
                    echo "FAIL [mutation_gate] scripts/gates/release_integrity/mutation_gate.sh exited ${mutation_gate_rc}" >&2
                fi
                pb_record_stage_ms "mutation_gate" "${mutation_gate_ms}" "$([[ "${mutation_gate_rc}" -eq 0 ]] && echo ok || echo fail)"
            elif [[ "${mutation_gate_rc}" -ne 0 ]]; then
                pb_record_stage_ms "mutation_gate" "0" "fail"
            fi
            if [[ -f "${WORK_TMP}/rbg.rc" && "$(cat "${WORK_TMP}/rbg.rc")" -ne 0 ]]; then
                echo "FAIL [runtime_behavioral_gate] scripts/gates/parity_runtime/runtime_behavioral_gate.sh failed" >&2
                if [[ -s "${rbg_report}" ]]; then
                    tail -n 20 "${rbg_report}" >&2
                else
                    echo "(no output captured: ${rbg_report})" >&2
                fi
                comp_rc=1
            fi
            if [[ -f "${WORK_TMP}/ui_gate.rc" && "$(cat "${WORK_TMP}/ui_gate.rc")" -ne 0 ]]; then
                echo "FAIL [admin_ui_runtime_gate] scripts/gates/parity_runtime/admin_ui_runtime_gate.sh failed" >&2
                if [[ -s "${ui_gate_report}" ]]; then
                    tail -n 20 "${ui_gate_report}" >&2
                else
                    echo "(no output captured: ${ui_gate_report})" >&2
                fi
                comp_rc=1
            fi
        else
            pb_mark_skipped "kernel_spills"
            pb_mark_skipped "mutation_gate"
        fi
    fi
    if [[ -n "${WATCHDOG_PID}" ]]; then
        _fv_stop_watchdog "${WATCHDOG_PID}" "${WORK_TMP}"
        WATCHDOG_PID=""
    fi
    trap - TERM
    if [[ "${comp_rc}" -ne 0 ]]; then
        echo "FAIL [compliance] scripts/check_compliance.sh --strict (rc=${comp_rc})" >&2
        if [[ -s "${comp_out}" ]]; then
            tail -n 40 "${comp_out}" >&2
        else
            echo "(no compliance output captured; lane aborted before compliance started)" >&2
        fi
    fi
    t_total_end="$(now_ms)"
    total_ms=$((t_total_end - t_total_start))
    local budget_ms=$((max_sec * 1000)) budget_rc=0
    if [[ "${total_ms}" -gt "${budget_ms}" ]]; then budget_rc=1; fi
    echo ""
    echo "=== fast_verify Timing Table ==="
    if [[ "${do_build}" -eq 1 ]]; then
        if [[ "${build_aborted_by_sibling}" -eq 1 ]]; then
            printf "  %-16s %8ss  (aborted by %s)\n" "build_sec" "$(fmt_sec "${build_ms}")" "${build_abort_origin}"
        else
            printf "  %-16s %8ss  (rc=%d)\n" "build_sec" "$(fmt_sec "${build_ms}")" "${build_rc}"
        fi
    fi
    printf "  %-16s %8ss  (rc=%d)\n" "compliance_sec" "$(fmt_sec "${comp_ms}")" "${comp_rc}"
    printf "  %-16s %8ss  (rc=%d, files=%d)\n" "tests_sec" "$(fmt_sec "${tests_ms}")" "${tests_rc}" "${test_count}"
    printf "  %-16s %8ss\n" "cpu_tests_sec" "$(fmt_sec "${cpu_tests_ms}")"
    printf "  %-16s %8ss\n" "gpu_tests_sec" "$(fmt_sec "${gpu_tests_ms}")"
    if [[ "${do_cuda_proofs}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "cuda_proofs_sec" "$(fmt_sec "${cuda_proofs_ms}")" "${cuda_proofs_rc}"
    fi
    if [[ "${line_cov_ran}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "line_cov_sec" "$(fmt_sec "${line_cov_ms}")" "${line_cov_rc}"
    fi
    if [[ "${sym_cov_ran}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "symbol_cov_sec" "$(fmt_sec "${sym_cov_ms}")" "${sym_cov_rc}"
    fi
    if [[ "${full_cov_ran}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "full_cov_sec" "$(fmt_sec "${full_cov_ms}")" "${full_cov_rc}"
    fi
    if [[ "${kernel_spills_ran}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "kernel_spills_sec" "$(fmt_sec "${kernel_spills_ms}")" "${kernel_spills_rc}"
    fi
    if [[ "${mutation_gate_ran}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "mutation_gate_sec" "$(fmt_sec "${mutation_gate_ms}")" "${mutation_gate_rc}"
    fi
    printf "  %-16s %8ss\n" "TOTAL_sec" "$(fmt_sec "${total_ms}")"
    printf "  %-16s %8ss\n" "budget_sec" "${max_sec}"
    pb_record_stage_ms "compliance" "${comp_ms}" "$([[ "${comp_rc}" -eq 0 ]] && echo ok || echo fail)"
    pb_record_stage_ms "tests" "${tests_ms}" "$([[ "${tests_rc}" -eq 0 ]] && echo ok || echo fail)"
    local overall_rc=0 reason=""
    if [[ "${build_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} build_rc=${build_rc}"
        if [[ "${build_aborted_by_sibling}" -eq 0 ]]; then
            pb_set_defect_origin "build"
        fi
    fi
    if [[ "${comp_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} compliance_rc=${comp_rc}"
        pb_set_defect_origin "compliance"
    fi
    if [[ "${tests_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} tests_rc=${tests_rc}"
        pb_set_defect_origin "tests"
    fi
    if [[ "${cuda_proofs_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} cuda_proofs_rc=${cuda_proofs_rc}"
        pb_set_defect_origin "cuda_proofs"
    fi
    if [[ "${line_cov_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} line_cov_rc=${line_cov_rc}"
        pb_set_defect_origin "line_coverage"
    fi
    if [[ "${sym_cov_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} v_cuda_symbol_cov_rc=${sym_cov_rc}"
        pb_set_defect_origin "line_coverage"
    fi
    if [[ "${full_cov_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} full_coverage_gate_rc=${full_cov_rc}"
        pb_set_defect_origin "line_coverage"
    fi
    if [[ "${kernel_spills_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} kernel_spills_rc=${kernel_spills_rc}"
        pb_set_defect_origin "kernel_spills"
    fi
    if [[ "${mutation_gate_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} mutation_gate_rc=${mutation_gate_rc}"
        pb_set_defect_origin "mutation_gate"
    fi
    if [[ "${budget_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} budget_exceeded"
        pb_set_defect_origin "budget"
    fi
    rm -rf "${WORK_TMP}"
    WORK_TMP=""
    if [[ "${overall_rc}" -eq 0 ]]; then
        if [[ "${mode}" == "required" && "${comp_rc}" -eq 0 && "${tests_rc}" -eq 0 ]]; then
            if ! write_verify_receipt "${root}" "${mode}" "${include_cuda}" "${test_count}" "${do_cuda_proofs}" "${gpu_test_count}" \
                "${cpu_line_coverage_ok}" "${cpu_cov_report_sha}" "${v_cuda_symbol_coverage_ok}" "${sym_cov_report_sha}" \
                "${full_coverage_gate_ok}" "${full_cov_report_sha}" "${full_coverage_ok}" "${kernel_spills_ok}" "${kernel_spills_report_sha}" \
                "${do_build}" "${build_rc}" "${local_cuda_lib_state}" "${local_cuda_lib_path}" "${local_cuda_lib_sha}" "${local_cuda_kernels_dig}" \
                "${v_line_coverage_state}" "${v_line_coverage_pct}"; then
                pb_finish "RED"
                echo "VERDICT: RED (verify_receipt_failed)" >&2
                return 1
            fi
        fi
        pb_finish "GREEN"
        pb_finished=1
        echo "VERDICT: GREEN"
        return 0
    fi
    pb_finish "RED"
    pb_finished=1
    echo "VERDICT: RED (${reason# })" >&2
    return 1
}

if [[ "${PRINT_LOCAL_CUDA_ARCH}" -eq 1 ]]; then
    resolve_local_cuda_arch
    exit 0
fi
if [[ "${SELF_TEST}" -eq 1 ]]; then
    # shellcheck source=scripts/lib/verify_cov/fast_verify_selftest.sh
    source "${SCRIPT_DIR}/lib/verify_cov/fast_verify_selftest.sh"
    run_self_test
    exit $?
fi
if [[ "${LIST_TESTS}" -eq 1 ]]; then
    [[ -d "${REPO_ROOT}" ]] || { echo "FATAL: repo root not found: ${REPO_ROOT}" >&2; exit 2; }
    if [[ "${MODE}" == "required" ]]; then
        INCLUDE_CUDA=1
    fi
    collect_all_tests "${REPO_ROOT}" "${INCLUDE_CUDA}"
    exit 0
fi

run_verify "${REPO_ROOT}" "${MODE}" "${INCLUDE_CUDA}" "${DO_BUILD}" "${MAX_SEC}" "${CUDA_PROOFS}" "${SELFTEST_FIXTURE}"
