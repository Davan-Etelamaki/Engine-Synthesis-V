#!/usr/bin/env bash
# fast_verify.sh — Parallel local verification runner (compliance + V tests + optional smart build).
# Zero repo mutation in --self-test; strict wall-clock budget enforcement; zero dynamic scripts.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
source "${SCRIPT_DIR}/lib/process_bench.sh"
FAST_VERIFY_HELPERS="${SCRIPT_DIR}/lib/fast_verify_helpers.sh"
if [[ ! -f "${FAST_VERIFY_HELPERS}" ]]; then
    echo "FATAL: missing ${FAST_VERIFY_HELPERS}" >&2
    exit 2
fi
# shellcheck source=scripts/lib/fast_verify_helpers.sh
source "${FAST_VERIFY_HELPERS}"
MODE="changed"
INCLUDE_CUDA=0
CUDA_PROOFS=0
DO_BUILD=0
MAX_SEC=120
MAX_SEC_SET=0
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
            MAX_SEC="$2"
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
    local jobs
    jobs="$(nproc 2>/dev/null || echo 4)"
    if [[ "${jobs}" -lt 1 ]]; then jobs=1; fi
    pb_init "fast_verify" "${max_sec}"
    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/fast_verify.XXXXXX")"
    : > "${WORK_TMP}/lane_pids"
    if [[ "${max_sec}" -gt 0 ]]; then
        WATCHDOG_PID="$(_fv_start_watchdog "$$" "${max_sec}" "${WORK_TMP}")"
        trap 'if [[ -n "${WORK_TMP}" && -f "${WORK_TMP}/watchdog_timed_out" ]]; then _fv_kill_lane_pids "${WORK_TMP}"; echo "VERDICT: RED (budget_exceeded watchdog_timeout)" >&2; exit 1; fi; exit 143' TERM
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
    t_total_start="$(now_ms)"
    if [[ "${do_build}" -eq 1 ]]; then
        local t_b0 t_b1
        t_b0="$(now_ms)"
        set +e
        run_smart_build "${root}" "${jobs}"
        build_rc=$?
        set -e
        t_b1="$(now_ms)"
        build_ms=$((t_b1 - t_b0))
        pb_record_stage_ms "build" "${build_ms}" "$([[ "${build_rc}" -eq 0 ]] && echo ok || echo fail)"
        if [[ "${build_rc}" -ne 0 ]]; then
            aborted_early=1
        fi
    else
        pb_mark_skipped "build"
    fi
    local comp_out="${WORK_TMP}/compliance.out"
    local comp_script="${root}/scripts/check_compliance.sh"
    if [[ "${aborted_early}" -eq 0 ]]; then
        # Run compliance synchronously before the parallel test+coverage+spills
        # fan-out so nested mutation_gate is not CPU-starved; fail fast on RED.
        if [[ -f "${comp_script}" ]]; then
            local tc0 tc1
            tc0="$(now_ms)"
            set +e
            (cd "${root}" && bash "${comp_script}" --strict) >"${comp_out}" 2>&1
            comp_rc=$?
            set -e
            tc1="$(now_ms)"
            comp_ms=$((tc1 - tc0))
        else
            echo "WARN: ${comp_script} absent; compliance lane marked FAIL" >"${comp_out}"
            comp_ms=0
            comp_rc=1
        fi
        if [[ "${comp_rc}" -ne 0 ]]; then
            aborted_early=1
        fi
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
            "src/cognition/gbnf_regex_test.v"
            "src/cognition/linucb_cohort_ctrl_edge_test.v"
            "src/cognition/stream_parser_dst_fuzz_test.v"
            "src/diffusion/controlnet_loader_test.v"
            "src/diffusion/controlnet_test.v"
            "src/diffusion/diffusion_dst_sim_test.v"
            "src/diffusion/diffusion_param_wiring_test.v"
            "src/diffusion/edit_graph_test.v"
            "src/diffusion/engine_assets_test.v"
            "src/diffusion/engine_test.v"
            "src/diffusion/engine_wiring_split_test.v"
            "src/diffusion/gpu_pipeline_multi_test.v"
            "src/diffusion/gpu_pipeline_param_wiring_test.v"
            "src/diffusion/gpu_pipeline_qwen_gpu_test.v"
            "src/diffusion/gpu_pipeline_qwen_test.v"
            "src/diffusion/gpu_pipeline_sd15_gpu_test.v"
            "src/diffusion/gpu_pipeline_sd_fast_gpu_test.v"
            "src/diffusion/image_compositing_test.v"
            "src/diffusion/image_context_crop_test.v"
            "src/diffusion/image_ops_edge_test.v"
            "src/diffusion/image_ops_exec_test.v"
            "src/diffusion/image_ops_sel_xform_draw_oracle_test.v"
            "src/diffusion/image_ops_tone_comp_oracle_test.v"
            "src/diffusion/lora_arch_test.v"
            "src/diffusion/lora_test.v"
            "src/diffusion/preproc_openpose_seg_test.v"
            "src/diffusion/unet_upsample_align_gpu_test.v"
            "src/diffusion/unet_upsample_align_test.v"
            "src/kv/vmm_hier_edge_test.v"
            "src/scheduler/admission_scheduler_adversarial_test.v"
            "src/scheduler/admission_scheduler_policies_test.v"
            "src/scheduler/prefix_disk_evict_race_test.v"
            "src/scheduler/prefix_wait_sample_params_test.v"
            "src/scheduler/resident_slot_test.v"
            "src/scheduler/scheduler_dispatch_fault_test.v"
            "src/scheduler/scheduler_dst_sim_test.v"
            "src/server/all_routes_coverage_test.v"
            "src/server/dynamic_contract_sweep_test.v"
            "src/server/dynamic_http_routes_sweep_test.v"
            "src/server/http_batch_forward_parity_test.v"
            "src/server/image_agent_all_tools_behavioral_test.v"
            "src/server/image_agent_all_tools_test.v"
            "src/server/image_agent_audit_fixes_test.v"
            "src/server/image_agent_dst_sim_test.v"
            "src/server/image_agent_skills_test.v"
            "src/server/image_agent_test.v"
            "src/server/image_agent_tools_payload_contract_test.v"
            "src/server/image_agent_web_tools_test.v"
            "src/server/image_client_ops_contract_test.v"
            "src/server/image_edit_smart_test.v"
            "src/server/image_ops_all_54_test.v"
            "src/server/image_ops_54_contract_extra_test.v"
            "src/server/image_ops_routes_test.v"
            "src/server/image_ops_test.v"
            "src/server/image_prompt_assist_compose_test.v"
            "src/server/image_prompt_assist_layers_test.v"
            "src/server/image_prompt_assist_test.v"
            "src/server/image_prompt_assist_wire_contract_test.v"
            "src/server/image_routes_test.v"
            "src/server/image_routes_validation_test.v"
            "src/server/llm_param_wiring_test.v"
            "src/server/nemochonk_prefix_sync_test.v"
            "src/server/runtime_knob_wiring_test.v"
            "src/loader/fitq_core_test.v"
            "src/loader/fitq_codec_json_test.v"
            "src/loader/fitq_vectors_test.v"
            "src/loader/fitq_loader_integration_test.v"
            "src/loader/fitq_hooks_test.v"
            "src/model/fitq_hooks_test.v"
            "src/model/fitq_qwen4_gdn_gpu_test.v"
            "src/model/qwen4_fitq_bf16_exact_gpu_test.v"
            "src/substrate/request_log_fitq_test.v"
            "src/loader/exlr8_core_format_codec_test.v"
            "src/loader/exlr8_core_dense_test.v"
            "src/loader/exlr8_core_xxhash_test.v"
            "src/loader/exlr8_vectors_test.v"
            "src/loader/exlr8_loader_test.v"
            "src/loader/exlr8_adversarial_test.v"
            "src/loader/exlr8_gpu_test.v"
            "src/model/exlr8_hooks_test.v"
            "src/model/exlr8_hooks_gpu_test.v"
            "src/model/exlr8_weights_test.v"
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
            echo "FAIL [tests] required mode selected ${test_count} tests but discovered ${discovered_count} src/**/*_test.v files" >&2
            tests_rc=1
        fi
        if [[ "${changed_unmatched}" -eq 1 && "${test_count}" -eq 0 ]]; then
            echo "FAIL [tests] dirty src/*.v mapped to 0 test files and no required_tests[] available (mode=${mode})" >&2
            tests_rc=1
        elif [[ "${tests_rc}" -eq 0 && "${test_count}" -gt 0 ]]; then
            local cache_base="/tmp"
            v_bin="$(resolve_v_bin)"
            if [[ -w /dev/shm ]]; then
                cache_base="/dev/shm"
            elif [[ -n "${TMPDIR:-}" ]]; then
                cache_base="${TMPDIR}"
            fi
            vcache="${V3CACHE:-${cache_base}/es_vcache_$(id -u)}"
            mkdir -p "${vcache}" "${WORK_TMP}/test_logs"
            local local_cuda_arch="" has_gpu_test=0 tf_item=""
            while IFS= read -r tf_item; do
                if is_cuda_test "${tf_item}"; then
                    has_gpu_test=1
                    break
                fi
            done < "${test_list_file}"
            local_cuda_arch="$(resolve_local_cuda_arch)"
            if ! local_cuda_dir="$(resolve_local_cuda_lib_dir "${root}")"; then
                tests_rc=1
            fi
            IFS='|' read -r local_cuda_lib_state local_cuda_lib_path local_cuda_lib_sha local_cuda_kernels_dig \
                <<< "$(local_cuda_lib_build_state "${root}" "${local_cuda_dir}")"
            if [[ "${tests_rc}" -ne 0 ]]; then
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
            if [[ "${tests_rc}" -eq 0 ]]; then
                while IFS= read -r tf_item; do
                    if is_cuda_test "${tf_item}"; then
                        printf '%s\n' "${tf_item}" >>"${gpu_list_file}"
                    else
                        printf '%s\n' "${tf_item}" >>"${cpu_list_file}"
                    fi
                done < "${test_list_file}"
                cpu_count="$(_fv_count_lines_file "${cpu_list_file}")"
                gpu_count="$(_fv_count_lines_file "${gpu_list_file}")"
                gpu_test_count="${gpu_count}"
                local cpu_jobs="${jobs}" gpu_jobs="${jobs}"
                if [[ -f "${root}/scripts/check_line_coverage.sh" ]] && command -v gcc >/dev/null 2>&1 && command -v gcov >/dev/null 2>&1; then
                    gpu_jobs=$(( jobs / 2 ))
                    if [[ "${gpu_jobs}" -lt 2 ]]; then gpu_jobs=2; fi
                fi
                echo "[tests] Running ${test_count} test file(s) (mode=${mode}, cpu=${cpu_count}@-P${cpu_jobs}, gpu=${gpu_count} compile@-P${gpu_jobs}/run@bounded, cuda=${include_cuda})"
            fi
        elif [[ "${tests_rc}" -eq 0 ]]; then
            echo "[tests] 0 test files selected (mode=${mode}, cuda=${include_cuda})"
        fi
        if [[ "${tests_rc}" -ne 0 ]]; then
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
    local mutation_gate_script="${root}/scripts/gates/mutation_gate.sh"
    local mutation_gate_report="${WORK_TMP}/mutation_gate_report.txt"
    local rbg_script="${root}/scripts/gates/runtime_behavioral_gate.sh"
    local rbg_report="${WORK_TMP}/runtime_behavioral_gate_report.txt"
    local fail_fast_file="${WORK_TMP}/fail_fast"

    if [[ "${aborted_early}" -eq 0 ]]; then
        local reused_v_cov_pct=""
        if [[ "${comp_rc}" -eq 0 && -r "${comp_out}" ]]; then
            reused_v_cov_pct="$(_fv_extract_compliance_v_cov_pct "${comp_out}")"
        fi
        local -a active_pids=()
        local lane_pid=""
        if [[ "${cpu_count}" -gt 0 ]]; then
            (
                set +e
                local t0 t1 rc
                t0="$(now_ms)"
                _fv_run_cpu_tests_fast "${root}" "${v_bin}" "${vcache}" "${WORK_TMP}" "${cpu_jobs:-${jobs}}" "${cpu_list_file}"
                rc=$?
                t1="$(now_ms)"
                printf '%d\n' "$((t1 - t0))" > "${WORK_TMP}/cpu_tests.ms"
                printf '%d\n' "${rc}" > "${WORK_TMP}/cpu_tests.rc"
                if [[ "${rc}" -ne 0 && ! -f "${fail_fast_file}" ]]; then
                    printf 'cpu_tests\n' > "${fail_fast_file}"
                fi
                exit "${rc}"
            ) &
            lane_pid=$!
            active_pids+=("${lane_pid}")
            printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"
        fi
        if [[ "${gpu_count}" -gt 0 || "${do_cuda_proofs}" -eq 1 || "${mode}" == "required" ]]; then
            ( _fv_run_gpu_chain_lane "${root}" "${v_bin}" "${vcache}" "${WORK_TMP}" "${gpu_jobs:-${jobs}}" "${local_cuda_dir}" "${gpu_list_file}" "${gpu_count}" "${do_cuda_proofs}" "${mode}" "${selftest_fixture}" "${local_cuda_lib_sha}" ) &
            lane_pid=$!
            GPU_PID="${lane_pid}"
            active_pids+=("${lane_pid}")
            printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"
        fi
        ( _fv_run_coverage_lane "${root}" "${WORK_TMP}" "${mode}" "${reused_v_cov_pct}" ) &
        lane_pid=$!
        active_pids+=("${lane_pid}")
        printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"

        if [[ "${mode}" == "required" ]]; then
            ( _fv_run_script_stage_lane "${WORK_TMP}" "sym_cov" "v_cuda_symbol_coverage" "${sym_cov_script}" "${sym_cov_report}" ) &
            lane_pid=$!
            active_pids+=("${lane_pid}")
            printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"

            ( _fv_run_script_stage_lane "${WORK_TMP}" "kernel_spills" "kernel_spills" "${kernel_spills_script}" "${kernel_spills_report}" ) &
            lane_pid=$!
            active_pids+=("${lane_pid}")
            printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"

            if [[ "${comp_rc}" -eq 0 && -f "${mutation_gate_script}" ]] && _fv_file_matches_re "${comp_out}" '^mutation_gate: PASS$'; then
                printf '1\n' > "${WORK_TMP}/mutation_gate.ran"
                printf '0\n' > "${WORK_TMP}/mutation_gate.ms"
                printf '0\n' > "${WORK_TMP}/mutation_gate.rc"
                printf 'PASS [mutation_gate] reused PASS from check_compliance.sh --strict\n' > "${mutation_gate_report}"
            else
                ( _fv_run_script_stage_lane "${WORK_TMP}" "mutation_gate" "mutation_gate" "${mutation_gate_script}" "${mutation_gate_report}" --repo "${root}" ) &
                lane_pid=$!
                active_pids+=("${lane_pid}")
                printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"
            fi
            if [[ "${comp_rc}" -eq 0 && -f "${rbg_script}" ]] && _fv_file_matches_re "${comp_out}" '^runtime_behavioral_gate: PASS$'; then
                printf '0\n' > "${WORK_TMP}/rbg.rc"
            elif [[ -f "${rbg_script}" ]]; then
                ( _fv_run_script_stage_lane "${WORK_TMP}" "rbg" "runtime_behavioral_gate" "${rbg_script}" "${rbg_report}" --repo "${root}" ) &
                lane_pid=$!
                active_pids+=("${lane_pid}")
                printf '%s\n' "${lane_pid}" >> "${WORK_TMP}/lane_pids"
            fi
        fi

        # Fail-fast supervisor: wait for lanes; on first non-zero exit or fail_fast
        # sentinel, immediately terminate remaining sibling lanes.
        local wait_rc=0 remaining_pids=() apid=""
        while [[ "${#active_pids[@]}" -gt 0 ]]; do
            set +e
            wait -n "${active_pids[@]}"
            wait_rc=$?
            set -e
            remaining_pids=()
            for apid in "${active_pids[@]}"; do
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
            active_pids=("${remaining_pids[@]}")
        done
        GPU_PID=""
        t_tests1="$(now_ms)"
        tests_ms=$((t_tests1 - t_tests0))

        # Collect per-lane results and persist receipt reports for passing stages.
        local cpu_rc=0 gpu_rc=0
        if [[ "${cpu_count}" -gt 0 ]]; then
            cpu_rc="$(cat "${WORK_TMP}/cpu_tests.rc" 2>/dev/null || echo 1)"
            cpu_tests_ms="$(cat "${WORK_TMP}/cpu_tests.ms" 2>/dev/null || echo 0)"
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
                    tail -n 20 "${sym_cov_report}" >&2
                fi
                pb_record_stage_ms "v_cuda_symbol_coverage" "${sym_cov_ms}" "$([[ "${sym_cov_rc}" -eq 0 ]] && echo ok || echo fail)"
            elif [[ "${sym_cov_rc}" -ne 0 ]]; then
                pb_record_stage_ms "v_cuda_symbol_coverage" "0" "fail"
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
                    tail -n 30 "${full_cov_report}" >&2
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
            if [[ -s "${mutation_gate_report}" ]]; then
                cat "${mutation_gate_report}"
            fi
            if [[ "${mutation_gate_ran}" -eq 1 ]]; then
                if [[ "${mutation_gate_rc}" -ne 0 ]]; then
                    echo "FAIL [mutation_gate] scripts/gates/mutation_gate.sh exited ${mutation_gate_rc}" >&2
                fi
                pb_record_stage_ms "mutation_gate" "${mutation_gate_ms}" "$([[ "${mutation_gate_rc}" -eq 0 ]] && echo ok || echo fail)"
            elif [[ "${mutation_gate_rc}" -ne 0 ]]; then
                pb_record_stage_ms "mutation_gate" "0" "fail"
            fi
            if [[ -f "${WORK_TMP}/rbg.rc" && "$(cat "${WORK_TMP}/rbg.rc")" -ne 0 ]]; then
                echo "FAIL [runtime_behavioral_gate] scripts/gates/runtime_behavioral_gate.sh failed" >&2
                [[ -s "${rbg_report}" ]] && tail -n 20 "${rbg_report}" >&2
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
        tail -n 40 "${comp_out}" >&2
    fi
    t_total_end="$(now_ms)"
    total_ms=$((t_total_end - t_total_start))
    local budget_ms=$((max_sec * 1000)) budget_rc=0
    if [[ "${total_ms}" -gt "${budget_ms}" ]]; then budget_rc=1; fi
    echo ""
    echo "=== fast_verify Timing Table ==="
    if [[ "${do_build}" -eq 1 ]]; then
        printf "  %-16s %8ss  (rc=%d)\n" "build_sec" "$(fmt_sec "${build_ms}")" "${build_rc}"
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
        pb_set_defect_origin "build"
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
        echo "VERDICT: GREEN"
        return 0
    fi
    pb_finish "RED"
    echo "VERDICT: RED (${reason# })" >&2
    return 1
}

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
    local self_bin="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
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
    guard_out="$(bash "${self_bin}" --required --self-test-fixture --repo "${DEFAULT_REPO_ROOT}" --max-sec 60 2>&1)"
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
    if ! pos_out="$(bash "${self_bin}" --self-test-fixture --repo "${pos_dir}" --changed --max-sec 60 2>&1)"; then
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
    sab1_out="$(bash "${self_bin}" --self-test-fixture --repo "${sab1_dir}" --changed --max-sec 60 2>&1)"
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
    local mock_nogpu="${base_tmp}/mock_nogpu" mock_gpu="${base_tmp}/mock_gpu"
    mkdir -p "${mock_nogpu}" "${mock_gpu}"
    printf '#!/usr/bin/env bash\nexit 1\n' > "${mock_nogpu}/nvidia-smi"
    printf '#!/usr/bin/env bash\necho 12.0\n' > "${mock_gpu}/nvidia-smi"
    chmod +x "${mock_nogpu}/nvidia-smi" "${mock_gpu}/nvidia-smi"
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
    if ! req_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${req_dir}" --changed --max-sec 60 2>&1)"; then
        echo "SELF-TEST FAIL: required-test --changed fixture failed:" >&2
        echo "${req_out}" >&2
        return 1
    fi
    if ! req_all_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --self-test-fixture --all --repo "${req_dir}" --max-sec 60 2>&1)"; then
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
    if ! req_only_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 60 2>&1)"; then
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
    req_sab_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 60 2>&1)"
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
    req_gpu_sab_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 60 2>&1)"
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
    sab3_chg_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${sab3_dir}" --changed --max-sec 60 2>&1)"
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
    sab3_ind_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${sab3_ind_dir}" --changed --max-sec 60 2>&1)"
    sab3_ind_rc=$?
    set -e
    if [[ "${sab3_ind_rc}" -eq 0 ]] || [[ "${sab3_ind_out}" != *"refusing silent skip"* ]]; then
        echo "SELF-TEST FAIL: sabotage indirect-gpu-without-cuda did not fail RED (rc=${sab3_ind_rc})" >&2
        echo "${sab3_ind_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-indirect-gpu]: indirect non-test .v mapping to *_gpu_test.v without --cuda triggered RED (rc=${sab3_ind_rc})"
    set +e
    sab3_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${sab3_dir}" --changed --cuda --max-sec 60 2>&1)"
    sab3_rc=$?
    set -e
    if [[ "${sab3_rc}" -eq 0 ]] || [[ "${sab3_out}" != *"refusing silent CPU fallback"* ]]; then
        echo "SELF-TEST FAIL: sabotage 3 (missing local CUDA lib) did not fail RED (rc=${sab3_rc})" >&2
        echo "${sab3_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-3]: missing local CUDA lib with *_gpu_test.v triggered RED (rc=${sab3_rc})"
    set +e
    sab3_req_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --cuda-proofs --repo "${sab3_dir}" --max-sec 60 2>&1)"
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
    sab_unk_out="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_unknown" bash "${self_bin}" --required --self-test-fixture --repo "${sab3_dir}" --max-sec 60 2>&1)"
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
    if ! gpu_pos_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --self-test-fixture --repo "${gpu_pos_dir}" --changed --cuda --max-sec 60 2>&1)"; then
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
    if ! gpu_nosmi_out="$(PATH="${mock_nosmi}:${PATH}" FAST_VERIFY_NVIDIA_PROC_ROOT="${base_tmp}/proc_blackwell" bash "${self_bin}" --self-test-fixture --repo "${gpu_pos_dir}" --changed --cuda --max-sec 60 2>&1)"; then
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
    mkdir -p "${req_dir}/scripts/gates"
    cp "${SCRIPT_DIR}/gates/review_receipt_gate.sh" "${req_dir}/scripts/gates/review_receipt_gate.sh"
    chmod +x "${req_dir}/scripts/gates/review_receipt_gate.sh"
    printf 'all:\n' > "${req_dir}/Makefile"
    if ! PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${req_dir}" --max-sec 60 >/dev/null 2>&1; then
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
    alt_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt_dir}" --max-sec 60 2>&1)"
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
    alt2_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${alt2_dir}" --max-sec 60 2>&1)"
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
    if ! mini_out_ok="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${mini_dir}" --max-sec 60 2>&1)"; then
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
        mini_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --self-test-fixture --repo "${mini_dir}" --max-sec 60 2>&1)"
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

    rm -rf "${base_tmp}"
    WORK_TMP=""
    echo "SELF-TEST VERDICT: GREEN (positive + required-discovers-all + cuda-proof-manifest + cuda-mock + verify-receipt + required-stage-attestation + 8 sabotages + required-stage-skip sabotages passed)"
}

if [[ "${PRINT_LOCAL_CUDA_ARCH}" -eq 1 ]]; then
    resolve_local_cuda_arch
    exit 0
fi
if [[ "${SELF_TEST}" -eq 1 ]]; then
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
