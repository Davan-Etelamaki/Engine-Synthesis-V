#!/usr/bin/env bash
# fast_verify.sh — Parallel local verification runner (compliance + V tests + optional smart build).
# Zero repo mutation in --self-test; strict wall-clock budget enforcement; zero dynamic scripts.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
source "${SCRIPT_DIR}/lib/process_bench.sh"
MODE="changed"
INCLUDE_CUDA=0
CUDA_PROOFS=0
DO_BUILD=0
MAX_SEC=120
SELF_TEST=0
WORK_TMP=""
COMP_PID=""
GPU_PID=""

cleanup() {
    if [[ -n "${COMP_PID}" ]]; then
        kill "${COMP_PID}" >/dev/null 2>&1 || true
        wait "${COMP_PID}" >/dev/null 2>&1 || true
        COMP_PID=""
    fi
    if [[ -n "${GPU_PID}" ]]; then
        kill "${GPU_PID}" >/dev/null 2>&1 || true
        wait "${GPU_PID}" >/dev/null 2>&1 || true
        GPU_PID=""
    fi
    if [[ -n "${WORK_TMP}" && -d "${WORK_TMP}" ]]; then
        rm -rf "${WORK_TMP}"
        WORK_TMP=""
    fi
}
trap cleanup EXIT

usage() {
    cat <<'EOF'
Usage: fast_verify.sh [--changed|--all|--required] [--cuda] [--cuda-proofs] [--build] [--max-sec N] [--repo PATH] [--self-test]
  --changed      Run tests matching changed .v files via git status (default)
  --all          Run all src/**/*_test.v (verifies critical required_tests[] exist; includes GPU tests with --cuda)
  --required     Run all discovered src/**/*_test.v (CPU+GPU, implies --cuda; auto-enables --cuda-proofs on real repo with local GPU) in parallel and fail-closed verify every critical required_tests[] entry exists
  --cuda         Include *_gpu_test.v and *_gpu_integration_test.v
  --cuda-proofs  Verify tests/cuda/**/test_*.cu manifest parity (zero orphans) and compile/run CUDA proof binaries
  --build        Smart build (CUDA .so if .cu/.cuh newer, else V binary)
  --max-sec <N>  Fail if total wall-clock seconds exceed N (default: 120)
  --repo <path>  Repository root to verify (default: parent of scripts/)
  --self-test    Run positive + sabotage proofs in isolated temp fixtures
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

now_ms() {
    local ts
    ts="$(date +%s%N 2>/dev/null || true)"
    if [[ "${ts}" =~ ^[0-9]{13,}$ ]]; then
        echo $((ts / 1000000))
    else
        echo $(($(date +%s) * 1000))
    fi
}

fmt_sec() {
    awk -v m="$1" 'BEGIN { printf "%.2f", m / 1000.0 }'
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

resolve_local_cuda_arch() {
    local smi_bin="" cap="" major minor
    if command -v nvidia-smi >/dev/null 2>&1; then
        smi_bin="$(command -v nvidia-smi)"
    elif [[ -x /usr/bin/nvidia-smi ]]; then
        smi_bin="/usr/bin/nvidia-smi"
    elif [[ -e /dev/nvidia0 ]]; then
        echo "MISSING_NVIDIA_SMI"
        return 0
    else
        return 0
    fi
    cap="$("${smi_bin}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \r' || true)"
    if [[ ! "${cap}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
        return 0
    fi
    major="${BASH_REMATCH[1]}"
    minor="${BASH_REMATCH[2]}"
    echo "sm_${major}${minor}"
}

resolve_local_cuda_lib_dir() {
    local root="$1" local_arch="" lib_dir lib_path magic="" cuobj="" elf_list=""
    local_arch="$(resolve_local_cuda_arch)"
    if [[ -z "${local_arch}" || "${local_arch}" == "MISSING_NVIDIA_SMI" ]]; then
        return 0
    fi
    lib_dir="${root}/build/lib/${local_arch}"
    lib_path="${lib_dir}/libes_kernels.so"
    if [[ ! -f "${lib_path}" ]]; then
        return 0
    fi
    magic="$(od -An -tx1 -N4 "${lib_path}" 2>/dev/null | tr -d ' \n' || echo "")"
    if [[ "${magic}" == "7f454c46" ]]; then
        if ! cuobj="$(resolve_cuobjdump_bin)"; then
            echo "FAIL [cuda] local GPU arch=${local_arch} and ELF ${lib_path} present, but cuobjdump not found; refusing to skip ELF arch verification" >&2
            return 1
        fi
        if ! elf_list="$("${cuobj}" --list-elf "${lib_path}" 2>/dev/null)"; then
            echo "FAIL [cuda] cuobjdump --list-elf failed on ${lib_path}" >&2
            return 1
        fi
        if ! grep -qE "\.${local_arch}(a)?\.cubin" <<< "${elf_list}"; then
            return 0
        fi
    fi
    echo "${lib_dir}"
    return 0
}

write_verify_receipt() {
    local root="$1" mode="${2:-}" include_cuda="${3:-0}" test_count="${4:-0}" cuda_proofs="${5:-0}"
    local rr_script="${root}/scripts/gates/review_receipt_gate.sh"
    if [[ ! -f "${rr_script}" ]]; then
        if [[ "$(cd "${root}" && pwd)" == "${DEFAULT_REPO_ROOT}" ]]; then
            echo "FAIL [receipt] missing ${rr_script}" >&2
            return 1
        fi
        return 0
    fi
    local tree_hash="" now_epoch="" now_utc="" rdir="${root}/.reviews" rpath tmp_r include_cuda_json="false" cuda_proofs_json="false"
    if [[ "${include_cuda}" -eq 1 ]]; then
        include_cuda_json="true"
    fi
    if [[ "${cuda_proofs}" -eq 1 ]]; then
        cuda_proofs_json="true"
    fi
    if ! [[ "${test_count}" =~ ^[0-9]+$ ]]; then
        echo "FAIL [receipt] invalid test_count='${test_count}'" >&2
        return 1
    fi
    if ! tree_hash="$(bash "${rr_script}" --hash --repo "${root}")"; then
        echo "FAIL [receipt] review_receipt_gate.sh --hash failed" >&2
        return 1
    fi
    if [[ ! "${tree_hash}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "FAIL [receipt] invalid source_tree_sha256='${tree_hash}'" >&2
        return 1
    fi
    rpath="${rdir}/latest_verify_receipt.json"
    tmp_r="${rpath}.tmp.$$"
    now_epoch="$(date +%s)"
    now_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mkdir -p "${rdir}"
    if ! jq -n \
        --arg source_tree_sha256 "${tree_hash}" \
        --arg verdict "GREEN" \
        --arg mode "${mode}" \
        --argjson include_cuda "${include_cuda_json}" \
        --argjson cuda_proofs "${cuda_proofs_json}" \
        --argjson test_count "${test_count}" \
        --argjson compliance_ok true \
        --argjson tests_ok true \
        --argjson timestamp_epoch "${now_epoch}" \
        --arg timestamp_utc "${now_utc}" \
        '{source_tree_sha256:$source_tree_sha256,verdict:$verdict,mode:$mode,include_cuda:$include_cuda,cuda_proofs:$cuda_proofs,test_count:$test_count,compliance_ok:$compliance_ok,tests_ok:$tests_ok,timestamp_epoch:$timestamp_epoch,timestamp_utc:$timestamp_utc}' \
        > "${tmp_r}"; then
        rm -f "${tmp_r}"
        echo "FAIL [receipt] jq failed writing ${rpath}" >&2
        return 1
    fi
    chmod 644 "${tmp_r}"
    mv -f "${tmp_r}" "${rpath}"
    echo "[receipt] wrote ${rpath} (sha256=${tree_hash:0:12}, mode=${mode}, include_cuda=${include_cuda_json}, cuda_proofs=${cuda_proofs_json}, test_count=${test_count}, utc=${now_utc})"
}

collect_changed_tests() {
    local root="$1" include_cuda="$2" raw_lines=""
    if ! raw_lines="$(git -C "${root}" status --porcelain -uall)"; then
        echo "FAIL [tests] git status failed in ${root}" >&2
        return 1
    fi
    local -A seen=()
    local -a results=()
    local line path dir base stem matched_direct saw_unmatched_src=0 saw_skipped_gpu=0
    record_test() {
        local rel="$1"
        if [[ "${include_cuda}" -eq 0 ]] && is_cuda_test "${rel}"; then
            echo "WARN [tests] skipping matched GPU test ${rel} without --cuda" >&2
            return 0
        fi
        if [[ -z "${seen[${rel}]:-}" ]]; then
            seen["${rel}"]=1
            results+=("${rel}")
        fi
    }
    while IFS= read -r line; do
        [[ -n "${line}" ]] || continue
        path="${line:3}"
        if [[ "${path}" == *" -> "* ]]; then path="${path##* -> }"; fi
        path="${path#\"}"
        path="${path%\"}"
        [[ "${path}" == src/*.v && -f "${root}/${path}" ]] || continue
        if [[ "${path}" == *_test.v ]]; then
            if [[ "${include_cuda}" -eq 0 ]] && is_cuda_test "${path}"; then
                saw_skipped_gpu=1
                echo "FAIL [tests] changed GPU test ${path} requires --cuda; refusing silent skip" >&2
                continue
            fi
            record_test "${path}"
            continue
        fi
        dir="$(dirname "${path}")"
        base="$(basename "${path}" .v)"
        matched_direct=0
        for stem in "${root}/${dir}/${base}_test.v" "${root}/${dir}/${base}_"*_test.v; do
            [[ -f "${stem}" ]] || continue
            record_test "${stem#"${root}"/}"
            matched_direct=1
        done
        if [[ "${matched_direct}" -eq 0 ]]; then
            if [[ "${dir}" != "src" ]]; then
                while IFS= read -r stem; do
                    [[ -n "${stem}" ]] || continue
                    record_test "${stem#"${root}"/}"
                    matched_direct=1
                done < <(find "${root}/${dir}" -maxdepth 1 -type f -name '*_test.v' | sort)
            fi
            if [[ "${matched_direct}" -eq 0 ]]; then
                saw_unmatched_src=1
                echo "WARN [tests] changed ${path} matched 0 direct tests; falling back to required_tests[]" >&2
            fi
        fi
    done <<< "${raw_lines}"
    if [[ "${saw_skipped_gpu}" -eq 1 ]]; then
        return 4
    fi
    if [[ "${#results[@]}" -gt 0 ]]; then
        printf '%s\n' "${results[@]}" | sort -u
    elif [[ "${saw_unmatched_src}" -eq 1 ]]; then
        echo "WARN [tests] dirty src/*.v files mapped to 0 changed test files; refusing silent empty pass" >&2
        return 3
    fi
}

collect_all_tests() {
    local root="$1" include_cuda="$2"
    [[ -d "${root}/src" ]] || return 0
    if [[ "${include_cuda}" -eq 1 ]]; then
        (cd "${root}" && find src -type f -name '*_test.v' | sort)
    else
        (cd "${root}" && find src -type f -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v' | sort)
    fi
}

run_smart_build() {
    local root="$1" jobs="$2" so_path="$1/bin/libes_kernels.so" need_cuda=0 newer_cu=""
    if [[ ! -f "${so_path}" ]]; then
        need_cuda=1
    elif [[ -d "${root}/kernels" ]]; then
        newer_cu="$(find "${root}/kernels" -type f \( -name '*.cu' -o -name '*.cuh' \) -newer "${so_path}" -print -quit 2>/dev/null || true)"
        if [[ -n "${newer_cu}" ]]; then need_cuda=1; fi
    fi
    if [[ "${need_cuda}" -eq 1 ]]; then
        echo "[build] CUDA sources newer or missing bin/libes_kernels.so -> make -j${jobs} bin/libes_kernels.so"
        make -C "${root}" -j"${jobs}" bin/libes_kernels.so
    else
        echo "[build] No .cu/.cuh newer than bin/libes_kernels.so -> V-only make -j${jobs} bin/engine-synthesis"
        make -C "${root}" -j"${jobs}" bin/engine-synthesis
    fi
}

check_cuda_proof_manifest() {
    local root="$1"
    local manifest="${root}/scripts/cuda_proof_manifest.txt"
    if [[ ! -f "${manifest}" ]]; then
        echo "FAIL [cuda-proofs] missing manifest: ${manifest}" >&2
        return 1
    fi
    if [[ ! -d "${root}/tests/cuda" ]]; then
        echo "FAIL [cuda-proofs] missing tests/cuda directory in ${root}" >&2
        return 1
    fi
    local disk_list manifest_list orphans stale
    disk_list="$(cd "${root}" && find tests/cuda -type f -name 'test_*.cu' | sort -u)"
    manifest_list="$(grep -vE '^[[:space:]]*(#|$)' "${manifest}" | sort -u)"
    orphans="$(comm -23 <(printf '%s\n' "${disk_list}") <(printf '%s\n' "${manifest_list}") | sed '/^$/d')"
    stale="$(comm -13 <(printf '%s\n' "${disk_list}") <(printf '%s\n' "${manifest_list}") | sed '/^$/d')"
    local failed=0
    if [[ -n "${orphans}" ]]; then
        echo "FAIL [cuda-proofs] orphaned tests/cuda/**/test_*.cu not listed in scripts/cuda_proof_manifest.txt:" >&2
        printf '  %s\n' ${orphans} >&2
        failed=1
    fi
    if [[ -n "${stale}" ]]; then
        echo "FAIL [cuda-proofs] stale manifest entries missing on disk:" >&2
        printf '  %s\n' ${stale} >&2
        failed=1
    fi
    if [[ -f "${root}/Makefile" ]]; then
        if ! grep -qE "find tests/cuda -name 'test_\*\.cu'" "${root}/Makefile"; then
            local mk_miss="" entry
            while IFS= read -r entry; do
                [[ -n "${entry}" ]] || continue
                if ! grep -qF "${entry}" "${root}/Makefile"; then
                    mk_miss="${mk_miss} ${entry}"
                fi
            done <<< "${manifest_list}"
            if [[ -n "${mk_miss}" ]]; then
                echo "FAIL [cuda-proofs] Makefile missing CUDA proof entries:${mk_miss}" >&2
                failed=1
            fi
        fi
    fi
    if [[ "${failed}" -ne 0 ]]; then
        return 1
    fi
    local mcount
    mcount="$(printf '%s\n' "${manifest_list}" | sed '/^$/d' | wc -l | tr -d ' ')"
    echo "PASS [cuda-proofs] manifest parity verified (${mcount} CUDA proof files, 0 orphans)"
    return 0
}

run_cuda_proofs() {
    local root="$1" jobs="$2"
    check_cuda_proof_manifest "${root}" || return 1
    if [[ ! -f "${root}/Makefile" ]]; then
        echo "FAIL [cuda-proofs] missing Makefile in ${root}" >&2
        return 1
    fi
    local cuda_arch=""
    cuda_arch="$(resolve_local_cuda_arch)"
    if [[ "${cuda_arch}" == "MISSING_NVIDIA_SMI" ]]; then
        echo "FAIL [cuda-proofs] /dev/nvidia0 present but nvidia-smi missing" >&2
        return 1
    fi
    if [[ -z "${cuda_arch}" ]]; then
        echo "FAIL [cuda-proofs] no local CUDA GPU detected for executing CUDA proof binaries" >&2
        return 1
    fi
    echo "[cuda-proofs] Running make -j${jobs} test-cuda (arch=${cuda_arch})"
    make -C "${root}" -j"${jobs}" test-cuda
}

run_verify() {
    local root="$1" mode="$2" include_cuda="$3" do_build="$4" max_sec="$5" do_cuda_proofs="${6:-0}"
    [[ -d "${root}" ]] || { echo "FATAL: repo root not found: ${root}" >&2; return 2; }
    local is_real_repo=0
    if [[ "$(cd "${root}" && pwd)" == "${DEFAULT_REPO_ROOT}" ]]; then
        is_real_repo=1
    fi
    if [[ "${mode}" == "required" ]]; then
        include_cuda=1
        if [[ "${do_cuda_proofs}" -eq 0 && "${is_real_repo}" -eq 1 ]]; then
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
    local t_total_start t_total_end total_ms build_ms=0 comp_ms=0 tests_ms=0 cpu_tests_ms=0 gpu_tests_ms=0 cuda_proofs_ms=0
    local build_rc=0 comp_rc=0 tests_rc=0 cuda_proofs_rc=0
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
    else
        pb_mark_skipped "build"
    fi
    local comp_out="${WORK_TMP}/compliance.out" comp_ms_file="${WORK_TMP}/compliance.ms" comp_rc_file="${WORK_TMP}/compliance.rc"
    local comp_script="${root}/scripts/check_compliance.sh"
    if [[ -f "${comp_script}" ]]; then
        (
            local tc0 tc1 crc
            tc0="$(now_ms)"
            set +e
            (cd "${root}" && bash "${comp_script}" --strict) >"${comp_out}" 2>&1
            crc=$?
            set -e
            tc1="$(now_ms)"
            echo "$((tc1 - tc0))" >"${comp_ms_file}"
            echo "${crc}" >"${comp_rc_file}"
        ) &
        COMP_PID=$!
    else
        echo "WARN: ${comp_script} absent; compliance lane marked FAIL" >"${comp_out}"
        echo "0" >"${comp_ms_file}"
        echo "1" >"${comp_rc_file}"
    fi
    local t_tests0 t_tests1 test_list_file="${WORK_TMP}/tests.list" test_count discovered_count=0 changed_unmatched=0
    t_tests0="$(now_ms)"
    if [[ "${mode}" == "all" || "${mode}" == "required" ]]; then
        collect_all_tests "${root}" "${include_cuda}" >"${test_list_file}"
        if [[ "${mode}" == "required" ]]; then
            discovered_count="$(collect_all_tests "${root}" 1 | wc -l | tr -d ' ')"
        fi
    else
        local cc_rc=0
        set +e
        collect_changed_tests "${root}" "${include_cuda}" >"${test_list_file}"
        cc_rc=$?
        set -e
        if [[ "${cc_rc}" -eq 3 ]]; then
            changed_unmatched=1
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
        "src/cognition/linucb_cohort_ctrl_edge_test.v"
        "src/cognition/stream_parser_dst_fuzz_test.v"
        "src/diffusion/controlnet_loader_test.v"
        "src/diffusion/controlnet_test.v"
        "src/diffusion/diffusion_dst_sim_test.v"
        "src/diffusion/edit_graph_test.v"
        "src/diffusion/engine_assets_test.v"
        "src/diffusion/engine_test.v"
        "src/diffusion/engine_wiring_split_test.v"
        "src/diffusion/gpu_pipeline_multi_test.v"
        "src/diffusion/gpu_pipeline_qwen_gpu_test.v"
        "src/diffusion/gpu_pipeline_qwen_test.v"
        "src/diffusion/gpu_pipeline_sd15_gpu_test.v"
        "src/diffusion/gpu_pipeline_sd_fast_gpu_test.v"
        "src/diffusion/image_compositing_test.v"
        "src/diffusion/image_context_crop_test.v"
        "src/diffusion/image_ops_edge_test.v"
        "src/diffusion/image_ops_exec_test.v"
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
        "src/server/image_agent_all_tools_test.v"
        "src/server/image_agent_audit_fixes_test.v"
        "src/server/image_agent_dst_sim_test.v"
        "src/server/image_agent_skills_test.v"
        "src/server/image_agent_test.v"
        "src/server/image_agent_web_tools_test.v"
        "src/server/image_client_ops_contract_test.v"
        "src/server/image_edit_smart_test.v"
        "src/server/image_ops_all_54_test.v"
        "src/server/image_ops_test.v"
        "src/server/image_prompt_assist_compose_test.v"
        "src/server/image_prompt_assist_layers_test.v"
        "src/server/image_prompt_assist_test.v"
        "src/server/image_prompt_assist_wire_contract_test.v"
        "src/server/image_routes_test.v"
        "src/server/image_routes_validation_test.v"
        "src/server/nemochonk_prefix_sync_test.v"
        "src/tokenizer/bpe_load_unigram_edge_test.v"
    )
    for req_test in "${required_tests[@]}"; do
        if [[ -f "${root}/${req_test}" ]]; then
            printf '%s\n' "${req_test}" >>"${test_list_file}"
        elif [[ "${is_real_repo}" -eq 1 ]]; then
            echo "FAIL [required_tests] missing required test file: ${req_test}" >&2
            tests_rc=1
        fi
    done
    sort -u "${test_list_file}" -o "${test_list_file}"
    test_count="$(wc -l < "${test_list_file}" | tr -d ' ')"
    if [[ "${mode}" == "required" && "${test_count}" -ne "${discovered_count}" ]]; then
        echo "FAIL [tests] required mode selected ${test_count} tests but discovered ${discovered_count} src/**/*_test.v files" >&2
        tests_rc=1
    fi
    if [[ "${changed_unmatched}" -eq 1 && "${test_count}" -eq 0 ]]; then
        echo "FAIL [tests] dirty src/*.v mapped to 0 test files and no required_tests[] available (mode=${mode})" >&2
        tests_rc=1
    elif [[ "${tests_rc}" -eq 0 && "${test_count}" -gt 0 ]]; then
        local v_bin cache_base="/tmp" vcache
        v_bin="$(resolve_v_bin)"
        if [[ -w /dev/shm ]]; then
            cache_base="/dev/shm"
        elif [[ -n "${TMPDIR:-}" ]]; then
            cache_base="${TMPDIR}"
        fi
        vcache="${V3CACHE:-${cache_base}/es_vcache_$(id -u)}"
        mkdir -p "${vcache}" "${WORK_TMP}/test_logs"
        local local_cuda_dir="" local_cuda_arch="" has_gpu_test=0 tf_item=""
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
        if [[ "${tests_rc}" -ne 0 ]]; then
            :
        elif [[ "${has_gpu_test}" -eq 1 && "${local_cuda_arch}" == "MISSING_NVIDIA_SMI" ]]; then
            echo "FAIL [tests] /dev/nvidia0 present but nvidia-smi missing; refusing silent CPU fallback" >&2
            tests_rc=1
        elif [[ "${has_gpu_test}" -eq 1 && -n "${local_cuda_arch}" && -z "${local_cuda_dir}" ]]; then
            echo "FAIL [tests] local NVIDIA GPU detected (arch=${local_cuda_arch}) but missing matching build/lib/${local_cuda_arch}/libes_kernels.so; refusing silent CPU fallback" >&2
            tests_rc=1
        elif [[ "${has_gpu_test}" -eq 1 && -n "${local_cuda_dir}" ]]; then
            echo "[tests] local CUDA GPU enabled (arch=${local_cuda_arch}, lib=${local_cuda_dir}) for *_gpu_test.v"
        fi
        if [[ "${tests_rc}" -eq 0 ]]; then
            local cpu_list_file="${WORK_TMP}/cpu_tests.list" gpu_list_file="${WORK_TMP}/gpu_tests.list"
            local cpu_count=0 gpu_count=0 cpu_rc=0 gpu_rc=0 gpu_rc_file="${WORK_TMP}/gpu_tests.rc" gpu_ms_file="${WORK_TMP}/gpu_tests.ms"
            : >"${cpu_list_file}"
            : >"${gpu_list_file}"
            while IFS= read -r tf_item; do
                if is_cuda_test "${tf_item}"; then
                    printf '%s\n' "${tf_item}" >>"${gpu_list_file}"
                else
                    printf '%s\n' "${tf_item}" >>"${cpu_list_file}"
                fi
            done < "${test_list_file}"
            cpu_count="$(wc -l < "${cpu_list_file}" | tr -d ' ')"
            gpu_count="$(wc -l < "${gpu_list_file}" | tr -d ' ')"
            local gpu_bins_dir="${WORK_TMP}/gpu_bins"
            mkdir -p "${gpu_bins_dir}"
            echo "[tests] Running ${test_count} test file(s) (mode=${mode}, cpu=${cpu_count}@-P${jobs}, gpu=${gpu_count} compile@-P${jobs}/run@-P1, cuda=${include_cuda})"
            local cpu_worker_cmd='
                set +e
                root="$1"
                v_bin="$2"
                vcache="$3"
                log_dir="$4"
                tfile="$5"
                slug="${tfile//\//__}"
                vtmp="$(mktemp -d "${log_dir}/vt.XXXXXX")"
                out="${log_dir}/${slug}.out"
                (cd "${root}" && VTMP="${vtmp}" V3CACHE="${vcache}" "${v_bin}" -enable-globals -path "src:@vlib:@vmodules" test -timeout 30 "${tfile}") >"${out}" 2>&1
                rc=$?
                rm -rf "${vtmp}"
                if [[ "${rc}" -ne 0 ]]; then
                    echo "FAIL [test] ${tfile} (rc=${rc})" >&2
                    tail -n 30 "${out}" >&2
                    exit 1
                fi
                echo "PASS [test] ${tfile}"
            '
            local gpu_compile_cmd='
                set +e
                root="$1"
                v_bin="$2"
                vcache="$3"
                log_dir="$4"
                local_cuda_dir="$5"
                gpu_bins_dir="$6"
                tfile="$7"
                slug="${tfile//\//__}"
                vtmp="$(mktemp -d "${log_dir}/vt.XXXXXX")"
                out="${log_dir}/${slug}.out"
                if [[ -n "${local_cuda_dir}" ]]; then
                    local_ld_path="${local_cuda_dir}"
                    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then local_ld_path="${local_cuda_dir}:${LD_LIBRARY_PATH}"; fi
                    local_lib_path="${local_cuda_dir}"
                    if [[ -n "${LIBRARY_PATH:-}" ]]; then local_lib_path="${local_cuda_dir}:${LIBRARY_PATH}"; fi
                    local_preload="${local_cuda_dir}/libes_kernels.so"
                    if [[ -n "${LD_PRELOAD:-}" ]]; then local_preload="${local_cuda_dir}/libes_kernels.so:${LD_PRELOAD}"; fi
                    (cd "${root}" && LD_PRELOAD="${local_preload}" LD_LIBRARY_PATH="${local_ld_path}" LIBRARY_PATH="${local_lib_path}" VTMP="${vtmp}" V3CACHE="${vcache}" "${v_bin}" -cc gcc -cflags -O2 -enable-globals -d cuda -ldflags "-L${local_cuda_dir} -Wl,-rpath,${local_cuda_dir}" -path "src:@vlib:@vmodules" -o "${gpu_bins_dir}/${slug}" "${tfile}") >"${out}" 2>&1
                else
                    (cd "${root}" && VTMP="${vtmp}" V3CACHE="${vcache}" "${v_bin}" -cc gcc -cflags -O2 -enable-globals -path "src:@vlib:@vmodules" -o "${gpu_bins_dir}/${slug}" "${tfile}") >"${out}" 2>&1
                fi
                rc=$?
                rm -rf "${vtmp}"
                if [[ "${rc}" -ne 0 ]]; then
                    echo "FAIL [test] ${tfile} (compile rc=${rc})" >&2
                    tail -n 30 "${out}" >&2
                    exit 1
                fi
            '
            local gpu_run_cmd='
                set +e
                root="$1"
                log_dir="$2"
                local_cuda_dir="$3"
                gpu_bins_dir="$4"
                tfile="$5"
                slug="${tfile//\//__}"
                out="${log_dir}/${slug}.out"
                bin_path="${gpu_bins_dir}/${slug}"
                if [[ ! -x "${bin_path}" ]]; then
                    echo "FAIL [test] ${tfile} (missing compiled binary ${bin_path})" >&2
                    exit 1
                fi
                if [[ -n "${local_cuda_dir}" ]]; then
                    local_ld_path="${local_cuda_dir}"
                    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then local_ld_path="${local_cuda_dir}:${LD_LIBRARY_PATH}"; fi
                    local_preload="${local_cuda_dir}/libes_kernels.so"
                    if [[ -n "${LD_PRELOAD:-}" ]]; then local_preload="${local_cuda_dir}/libes_kernels.so:${LD_PRELOAD}"; fi
                    (cd "${root}" && LD_PRELOAD="${local_preload}" LD_LIBRARY_PATH="${local_ld_path}" timeout 30 "${bin_path}") >>"${out}" 2>&1
                else
                    (cd "${root}" && timeout 30 "${bin_path}") >>"${out}" 2>&1
                fi
                rc=$?
                if [[ "${rc}" -ne 0 ]]; then
                    echo "FAIL [test] ${tfile} (rc=${rc})" >&2
                    tail -n 30 "${out}" >&2
                    exit 1
                fi
                echo "PASS [test] ${tfile}"
            '
            if [[ "${gpu_count}" -gt 0 ]]; then
                (
                    set +e
                    tg0="$(now_ms)"
                    tr '\n' '\0' < "${gpu_list_file}" | xargs -0 -r -P "${jobs}" -n 1 \
                        bash -c "${gpu_compile_cmd}" _ "${root}" "${v_bin}" "${vcache}" "${WORK_TMP}/test_logs" "${local_cuda_dir}" "${gpu_bins_dir}"
                    comp_gpu_rc=$?
                    run_gpu_rc=0
                    if [[ "${comp_gpu_rc}" -eq 0 ]]; then
                        tr '\n' '\0' < "${gpu_list_file}" | xargs -0 -r -P 1 -n 1 \
                            bash -c "${gpu_run_cmd}" _ "${root}" "${WORK_TMP}/test_logs" "${local_cuda_dir}" "${gpu_bins_dir}"
                        run_gpu_rc=$?
                    fi
                    tg1="$(now_ms)"
                    echo "$((tg1 - tg0))" >"${gpu_ms_file}"
                    if [[ "${comp_gpu_rc}" -ne 0 || "${run_gpu_rc}" -ne 0 ]]; then
                        echo 1 >"${gpu_rc_file}"
                    else
                        echo 0 >"${gpu_rc_file}"
                    fi
                ) &
                GPU_PID=$!
            fi
            if [[ "${cpu_count}" -gt 0 ]]; then
                local tcpu0 tcpu1
                tcpu0="$(now_ms)"
                set +e
                tr '\n' '\0' < "${cpu_list_file}" | xargs -0 -r -P "${jobs}" -n 1 \
                    bash -c "${cpu_worker_cmd}" _ "${root}" "${v_bin}" "${vcache}" "${WORK_TMP}/test_logs"
                cpu_rc=$?
                set -e
                tcpu1="$(now_ms)"
                cpu_tests_ms=$((tcpu1 - tcpu0))
            fi
            if [[ -n "${GPU_PID}" ]]; then
                wait "${GPU_PID}" || true
                GPU_PID=""
                gpu_rc="$(cat "${gpu_rc_file}" 2>/dev/null || echo 1)"
                gpu_tests_ms="$(cat "${gpu_ms_file}" 2>/dev/null || echo 0)"
            fi
            if [[ "${cpu_rc}" -ne 0 || "${gpu_rc}" -ne 0 ]]; then
                tests_rc=1
            fi
        fi
    else
        echo "[tests] 0 test files selected (mode=${mode}, cuda=${include_cuda})"
    fi
    t_tests1="$(now_ms)"
    tests_ms=$((t_tests1 - t_tests0))
    if [[ "${do_cuda_proofs}" -eq 1 ]]; then
        local tcp0 tcp1
        tcp0="$(now_ms)"
        set +e
        run_cuda_proofs "${root}" "${jobs}"
        cuda_proofs_rc=$?
        set -e
        tcp1="$(now_ms)"
        cuda_proofs_ms=$((tcp1 - tcp0))
        pb_record_stage_ms "cuda_proofs" "${cuda_proofs_ms}" "$([[ "${cuda_proofs_rc}" -eq 0 ]] && echo ok || echo fail)"
    else
        pb_mark_skipped "cuda_proofs"
    fi
    local line_cov_rc=0 line_cov_ms=0 line_cov_ran=0 line_cov_script="${root}/scripts/check_line_coverage.sh"
    if [[ -f "${line_cov_script}" ]] && command -v gcc >/dev/null 2>&1 && command -v gcov >/dev/null 2>&1; then
        local t_lc0 t_lc1
        line_cov_ran=1
        t_lc0="$(now_ms)"
        if bash "${line_cov_script}" --min-pct 98.0; then
            line_cov_rc=0
        else
            line_cov_rc=$?
        fi
        t_lc1="$(now_ms)"
        line_cov_ms=$((t_lc1 - t_lc0))
        pb_record_stage_ms "line_coverage" "${line_cov_ms}" "$([[ "${line_cov_rc}" -eq 0 ]] && echo ok || echo fail)"
    elif [[ "${mode}" == "required" && "${is_real_repo}" -eq 1 ]]; then
        local lc_miss=""
        [[ -f "${line_cov_script}" ]] || lc_miss+=" check_line_coverage.sh"
        command -v gcc >/dev/null 2>&1 || lc_miss+=" gcc"
        command -v gcov >/dev/null 2>&1 || lc_miss+=" gcov"
        echo "FAIL [line_coverage] missing prerequisite(s) in required mode:${lc_miss}" >&2
        line_cov_rc=1
        pb_record_stage_ms "line_coverage" "0" "fail"
    else
        pb_mark_skipped "line_coverage"
    fi
    if [[ -n "${COMP_PID}" ]]; then
        wait "${COMP_PID}" || true
        COMP_PID=""
    fi
    comp_ms="$(cat "${comp_ms_file}")"
    comp_rc="$(cat "${comp_rc_file}")"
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
    if [[ "${budget_rc}" -ne 0 ]]; then
        overall_rc=1
        reason="${reason} budget_exceeded"
        pb_set_defect_origin "budget"
    fi
    rm -rf "${WORK_TMP}"
    WORK_TMP=""
    if [[ "${overall_rc}" -eq 0 ]]; then
        if [[ "${mode}" == "required" && "${comp_rc}" -eq 0 && "${tests_rc}" -eq 0 ]]; then
            if ! write_verify_receipt "${root}" "${mode}" "${include_cuda}" "${test_count}" "${do_cuda_proofs}"; then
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

run_self_test() {
    export ESV_PROCESS_BENCH_DISABLE=1
    local self_bin="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    local base_tmp pos_dir sab1_dir pos_out="" sab1_out="" sab2_out="" sab1_rc=0 sab2_rc=0 tok
    base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/fast_verify_selftest.XXXXXX")"
    WORK_TMP="${base_tmp}"
    pos_dir="${base_tmp}/pos"
    init_fixture "${pos_dir}"
    printf 'fn test_positive() {\n    assert 1 + 1 == 2\n}\n' > "${pos_dir}/src/ok_test.v"
    if ! pos_out="$(bash "${self_bin}" --repo "${pos_dir}" --changed --max-sec 60 2>&1)"; then
        echo "SELF-TEST FAIL: positive fixture failed:" >&2
        echo "${pos_out}" >&2
        return 1
    fi
    for tok in "PASS \[test\] src/ok_test.v" "files=1" "compliance_sec" "tests_sec" "TOTAL_sec" "budget_sec" "VERDICT: GREEN"; do
        if ! grep -qE "${tok}" <<< "${pos_out}"; then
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
    sab1_out="$(bash "${self_bin}" --repo "${sab1_dir}" --changed --max-sec 60 2>&1)"
    sab1_rc=$?
    set -e
    if [[ "${sab1_rc}" -eq 0 ]] || ! grep -q "VERDICT: RED" <<< "${sab1_out}"; then
        echo "SELF-TEST FAIL: sabotage 1 did not fail RED (rc=${sab1_rc})" >&2
        echo "${sab1_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-1]: failing test triggered RED (rc=${sab1_rc})"
    set +e
    sab2_out="$(bash "${self_bin}" --repo "${pos_dir}" --changed --max-sec 0 2>&1)"
    sab2_rc=$?
    set -e
    if [[ "${sab2_rc}" -eq 0 ]] || ! grep -q "budget_exceeded" <<< "${sab2_out}"; then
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
    if ! req_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --repo "${req_dir}" --changed --max-sec 60 2>&1)"; then
        echo "SELF-TEST FAIL: required-test --changed fixture failed:" >&2
        echo "${req_out}" >&2
        return 1
    fi
    if ! req_all_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --all --repo "${req_dir}" --max-sec 60 2>&1)"; then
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
        if ! grep -qE "${tok}" <<< "${req_out}" || ! grep -qE "${tok}" <<< "${req_all_out}"; then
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
    if ! req_only_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${req_dir}" --max-sec 60 2>&1)"; then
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
        if ! grep -qE "${tok}" <<< "${req_only_out}"; then
            echo "SELF-TEST FAIL: --required fixture missing token '${tok}'" >&2
            echo "${req_only_out}" >&2
            return 1
        fi
    done
    echo "SELF-TEST PASS [required-discovers-all]: --required executed all 16 required + unlisted CPU & GPU tests (cuda=1)"
    printf 'fn test_unlisted_should_fail() {\n    assert false\n}\n' > "${req_dir}/src/unlisted_failing_test.v"
    local req_sab_out="" req_sab_rc=0
    set +e
    req_sab_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${req_dir}" --max-sec 60 2>&1)"
    req_sab_rc=$?
    set -e
    rm -f "${req_dir}/src/unlisted_failing_test.v"
    if [[ "${req_sab_rc}" -eq 0 ]] || ! grep -q "unlisted_failing_test.v" <<< "${req_sab_out}"; then
        echo "SELF-TEST FAIL: --required did not execute failing unlisted test (rc=${req_sab_rc})" >&2
        echo "${req_sab_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-unlisted]: failing unlisted test triggered RED under --required (rc=${req_sab_rc})"
    printf 'fn test_unlisted_gpu_should_fail() {\n    assert false\n}\n' > "${req_dir}/src/unlisted_failing_gpu_test.v"
    local req_gpu_sab_out="" req_gpu_sab_rc=0
    set +e
    req_gpu_sab_out="$(PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${req_dir}" --max-sec 60 2>&1)"
    req_gpu_sab_rc=$?
    set -e
    rm -f "${req_dir}/src/unlisted_failing_gpu_test.v"
    if [[ "${req_gpu_sab_rc}" -eq 0 ]] || ! grep -q "unlisted_failing_gpu_test.v" <<< "${req_gpu_sab_out}"; then
        echo "SELF-TEST FAIL: --required did not execute failing unlisted GPU test (rc=${req_gpu_sab_rc})" >&2
        echo "${req_gpu_sab_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-unlisted-gpu]: failing unlisted GPU test triggered RED under --required (rc=${req_gpu_sab_rc})"
    mkdir -p "${req_dir}/tests/cuda/ops"
    printf '// mock cuda proof\n' > "${req_dir}/tests/cuda/ops/test_mock_proof.cu"
    printf 'tests/cuda/ops/test_mock_proof.cu\n' > "${req_dir}/scripts/cuda_proof_manifest.txt"
    printf "all:\n\tCUDA_TEST_SRCS := \$(sort \$(shell find tests/cuda -name 'test_*.cu'))\n" > "${req_dir}/Makefile"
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
    if [[ "${sab_cp_rc}" -eq 0 ]] || ! grep -q "orphaned" <<< "${sab_cp_out}"; then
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
    sab3_chg_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --repo "${sab3_dir}" --changed --max-sec 60 2>&1)"
    sab3_chg_rc=$?
    set -e
    if [[ "${sab3_chg_rc}" -eq 0 ]] || ! grep -qF "refusing silent skip" <<< "${sab3_chg_out}"; then
        echo "SELF-TEST FAIL: sabotage changed-gpu-without-cuda did not fail RED (rc=${sab3_chg_rc})" >&2
        echo "${sab3_chg_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-changed-gpu]: changed *_gpu_test.v without --cuda triggered RED (rc=${sab3_chg_rc})"
    set +e
    sab3_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --repo "${sab3_dir}" --changed --cuda --max-sec 60 2>&1)"
    sab3_rc=$?
    set -e
    if [[ "${sab3_rc}" -eq 0 ]] || ! grep -qF "refusing silent CPU fallback" <<< "${sab3_out}"; then
        echo "SELF-TEST FAIL: sabotage 3 (missing local CUDA lib) did not fail RED (rc=${sab3_rc})" >&2
        echo "${sab3_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-3]: missing local CUDA lib with *_gpu_test.v triggered RED (rc=${sab3_rc})"
    set +e
    sab3_req_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --repo "${sab3_dir}" --required --max-sec 60 2>&1)"
    sab3_req_rc=$?
    set -e
    if [[ "${sab3_req_rc}" -eq 0 ]] || ! grep -qF "refusing silent CPU fallback" <<< "${sab3_req_out}"; then
        echo "SELF-TEST FAIL: sabotage required-missing-cuda-lib did not fail RED (rc=${sab3_req_rc})" >&2
        echo "${sab3_req_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [sabotage-required-cuda-lib]: --required without --cuda failed closed on missing local CUDA lib (rc=${sab3_req_rc})"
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
    if ! gpu_pos_out="$(PATH="${mock_gpu}:${PATH}" bash "${self_bin}" --repo "${gpu_pos_dir}" --changed --cuda --max-sec 60 2>&1)"; then
        echo "SELF-TEST FAIL: positive mock CUDA lib fixture failed:" >&2
        echo "${gpu_pos_out}" >&2
        return 1
    fi
    if ! grep -qE 'PRELOAD=.*build/lib/sm_120/libes_kernels\.so.*ARGS=.*-d cuda.*mock_gpu_test\.v' "${gpu_pos_log}" \
        || ! grep -qE 'RUN_PRELOAD=.*build/lib/sm_120/libes_kernels\.so' "${gpu_pos_log}"; then
        echo "SELF-TEST FAIL: mock CUDA run missing compile/run LD_PRELOAD + -d cuda invocation:" >&2
        cat "${gpu_pos_log}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [positive-cuda-mock]: mock local CUDA lib compiled+ran with LD_PRELOAD + -d cuda"
    mkdir -p "${req_dir}/scripts/gates"
    cp "${SCRIPT_DIR}/gates/review_receipt_gate.sh" "${req_dir}/scripts/gates/review_receipt_gate.sh"
    chmod +x "${req_dir}/scripts/gates/review_receipt_gate.sh"
    printf 'all:\n' > "${req_dir}/Makefile"
    if ! PATH="${mock_nogpu}:${PATH}" bash "${self_bin}" --required --repo "${req_dir}" --max-sec 60 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: verify-receipt --required run failed" >&2
        return 1
    fi
    local vr_path="${req_dir}/.reviews/latest_verify_receipt.json" vr_hash="" live_h="" vr_mode="" vr_cuda="" vr_cuda_proofs="" vr_count=""
    [[ -f "${vr_path}" ]] || { echo "SELF-TEST FAIL: missing ${vr_path}" >&2; return 1; }
    vr_hash="$(jq -r '.source_tree_sha256' "${vr_path}")"
    vr_mode="$(jq -r '.mode' "${vr_path}")"
    vr_cuda="$(jq -r '.include_cuda' "${vr_path}")"
    vr_cuda_proofs="$(jq -r '.cuda_proofs' "${vr_path}")"
    vr_count="$(jq -r '.test_count' "${vr_path}")"
    [[ "${vr_mode}" == "required" && "${vr_cuda}" == "true" && "${vr_cuda_proofs}" == "false" && "${vr_count}" -eq 18 ]] || {
        echo "SELF-TEST FAIL: verify receipt metadata mismatch (mode=${vr_mode}, include_cuda=${vr_cuda}, cuda_proofs=${vr_cuda_proofs}, test_count=${vr_count})" >&2
        cat "${vr_path}" >&2
        return 1
    }
    live_h="$(bash "${req_dir}/scripts/gates/review_receipt_gate.sh" --hash --repo "${req_dir}")"
    [[ "${vr_hash}" == "${live_h}" ]] || { echo "SELF-TEST FAIL: verify receipt hash mismatch" >&2; return 1; }
    printf '\n// 1-byte tamper\n' >> "${req_dir}/src/diffusion/engine_test.v"
    live_h="$(bash "${req_dir}/scripts/gates/review_receipt_gate.sh" --hash --repo "${req_dir}")"
    [[ "${vr_hash}" != "${live_h}" ]] || { echo "SELF-TEST FAIL: 1-byte edit did not invalidate verify receipt hash" >&2; return 1; }
    echo "SELF-TEST PASS [verify-receipt]: hash-bound receipt (mode=required, include_cuda=true, test_count=18) written on GREEN and invalidated by 1-byte edit"
    rm -rf "${base_tmp}"
    WORK_TMP=""
    echo "SELF-TEST VERDICT: GREEN (positive + required-discovers-all + cuda-proof-manifest + cuda-mock + verify-receipt + 7 sabotages passed)"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
run_verify "${REPO_ROOT}" "${MODE}" "${INCLUDE_CUDA}" "${DO_BUILD}" "${MAX_SEC}" "${CUDA_PROOFS}"
