#!/usr/bin/env bash
# check_gpu_contracts.sh — Dispatcher for static GPU contract gates (1-26).
# Sources domain modules under scripts/gates/ (1-16, 17-24, 25, and 26) and preserves
# CLI flags, output format, and exit codes.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GATES_DIR="${SCRIPT_DIR}/gates"

for _gate_mod in \
    common.sh \
    dflash_gates.sh \
    pdl_gates.sh \
    cuda_coverage_gates.sh \
    nemochonk_wiring_gates.sh \
    hygiene_layout_gates.sh \
    runtime_safety_gates.sh \
    diffusion_parity_gates.sh \
    solution_hardening_gates.sh \
    self_test.sh \
    runtime_safety_self_test.sh; do
    if [[ ! -f "${GATES_DIR}/${_gate_mod}" ]]; then
        echo "ERROR: missing gate module ${GATES_DIR}/${_gate_mod}" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${GATES_DIR}/${_gate_mod}"
done
unset _gate_mod

trap 'es_gates_cleanup_tmp' EXIT

SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            es_gates_print_usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

eval "$(echo "_orig_check_gate_14_zero_stubs()"; declare -f check_gate_14_zero_stubs | tail -n +2)"
eval "$(echo "_orig_check_gate_26a_cuda_isa_and_safety()"; declare -f check_gate_26a_cuda_isa_and_safety | tail -n +2)"
eval "$(echo "_orig_check_gate_26b_security_and_parsers()"; declare -f check_gate_26b_security_and_parsers | tail -n +2)"
eval "$(echo "_orig_check_gate_26d_perf_and_concurrency()"; declare -f check_gate_26d_perf_and_concurrency | tail -n +2)"

check_gate_14_zero_stubs() {
    local root="$1"
    local files=()
    local d f
    for d in "${root}/kernels/cuda" "${root}/src"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] && files+=("${f}")
        done < <(find "${d}" -type d \( -name tests -o -name third_party -o -name vendor -o -name .git \) -prune -o \
            -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) \
            ! -name '*_test.v' ! -name '*_test.cu' ! -name '*_test.cuh' ! -name 'test_*' -print | sort)
    done
    local total_files="${#files[@]}"
    if [[ "${total_files}" -eq 0 ]]; then
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): 0 production files scanned under ${root}" >&2
        return 1
    fi
    local -a cand_files=()
    if command -v rg >/dev/null 2>&1; then
        local rg_rc=0 rg_raw=""
        rg_raw="$(rg -i -l --no-messages -e '(^|[^A-Za-z0-9_])(todo|fixme|hack|stub|notimplementedexception|not[ _-]+implemented|unimplemented)([^A-Za-z0-9_]|$)' -- "${files[@]}")" || rg_rc=$?
        if (( rg_rc >= 2 )); then
            echo "  [FAIL] Gate 14 (Zero stubs/placeholders): rg pre-filter failed (rc=${rg_rc})" >&2
            return 1
        fi
        if (( rg_rc == 0 )) && [[ -n "${rg_raw}" ]]; then
            while IFS= read -r f; do
                [[ -n "${f}" ]] && cand_files+=("${f}")
            done <<< "${rg_raw}"
            _es_sort_array cand_files
        fi
    else
        cand_files=("${files[@]}")
    fi
    if [[ "${#cand_files[@]}" -eq 0 ]]; then
        return 0
    fi
    local err_out="" rc=0
    err_out="$(_es_parallel_scan _es_scan_gate14 "${root}" "${cand_files[@]}" 2>&1)" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        printf '%s\n' "${err_out}" | awk -v tot="${total_files}" '
            /Gate 14 \(Zero stubs\/placeholders: [0-9]+ hit\(s\) in [0-9]+ files\)/ {
                sub(/in [0-9]+ files/, "in " tot " files")
            }
            { print }
        ' >&2
        return "${rc}"
    fi
    return 0
}

check_gate_26b_security_and_parsers() {
    local root="$1"
    local srv_dir="${root}/src/server"
    if [[ ! -d "${srv_dir}" ]]; then
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    fi
    local jobs
    jobs="$(nproc 2>/dev/null || echo 8)"
    local srv_files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && srv_files+=("${f}")
    done < <(find "${srv_dir}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | sort)
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    fi
    local srv_hits=""
    srv_hits="$(printf '%s\0' "${srv_files[@]}" | xargs -0 -P "${jobs}" -n 64 sh -c '
        grep -lE -- "reset_for_test|is_localhost_name" "$@" || {
            rc=$?
            [ "$rc" -eq 1 ] && exit 0
            exit 255
        }
    ' _)" || {
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    }
    if [[ -n "${srv_hits}" ]]; then
        _orig_check_gate_26b_security_and_parsers "${root}"
        return $?
    fi
    local tmp_root
    tmp_root="$(mktemp -d)"
    es_gates_register_tmp "${tmp_root}"
    mkdir -p "${tmp_root}/src/server"
    : > "${tmp_root}/src/server/clean.v"
    if [[ -f "${root}/src/tokenizer/bpe_chat.v" ]]; then
        mkdir -p "${tmp_root}/src/tokenizer"
        cp -p "${root}/src/tokenizer/bpe_chat.v" "${tmp_root}/src/tokenizer/bpe_chat.v"
    fi
    if [[ -f "${root}/src/weight_reader/safetensors.v" ]]; then
        mkdir -p "${tmp_root}/src/weight_reader"
        cp -p "${root}/src/weight_reader/safetensors.v" "${tmp_root}/src/weight_reader/safetensors.v"
    fi
    local err_out=""
    local rc=0
    err_out="$(_orig_check_gate_26b_security_and_parsers "${tmp_root}" 2>&1)" || rc=$?
    rm -rf "${tmp_root}"
    if [[ "${rc}" -ne 0 ]]; then
        printf '%s\n' "${err_out//"${tmp_root}"/"${root}"}" >&2
        return "${rc}"
    fi
    return 0
}

check_gate_26a_cuda_isa_and_safety() {
    local root="$1"
    local cuda_dir="${root}/kernels/cuda"
    if [[ ! -d "${cuda_dir}" ]] || ! command -v rg >/dev/null 2>&1; then
        _orig_check_gate_26a_cuda_isa_and_safety "${root}"
        return $?
    fi
    local -a files=()
    _g26_collect_files "${cuda_dir}" files -type f \( -name '*.cu' -o -name '*.cuh' \)
    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26a: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi
    local -a cand_files=()
    _es_rg_prefilter '__CUDA_ARCH__|kind::mxf4|kind::mxf8f6f4|cvt\.rn\.f16x2\.e2m1x2|self_rearming_grid_barrier|launch_bf_int4_batch_fast' cand_files "${files[@]}" || return 1
    if [[ "${#cand_files[@]}" -eq 0 ]]; then
        return 0
    fi
    local hits=""
    if ! hits="$(_es_parallel_scan _g26_scan_26a "${root}" "${cand_files[@]}" 2>&1)"; then
        echo "  [FAIL] Gate 26a: CUDA ISA / arch-fallback / occupancy safety violation:" >&2
        printf '%s\n' "${hits}" >&2
        return 1
    fi
    return 0
}

check_gate_26d_perf_and_concurrency() {
    local root="$1"
    local strict_zero="${2:-0}"
    local cuda_dir="${root}/kernels/cuda"
    local srv_dir="${root}/src/server"
    if [[ ! -d "${cuda_dir}" || ! -d "${srv_dir}" ]] || ! command -v rg >/dev/null 2>&1; then
        _orig_check_gate_26d_perf_and_concurrency "${root}" "${strict_zero}"
        return $?
    fi
    local rc=0
    local -a cu_files=()
    _g26_collect_files "${cuda_dir}" cu_files -type f \( -name '*.cu' -o -name '*.cuh' \)
    if [[ "${#cu_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi
    local sync_base="" launch_base=""
    if [[ "${strict_zero}" -eq 0 ]]; then
        local sync_entries=(
            "kernels/cuda/diffusion/conv_vae.cu=2"
            "kernels/cuda/diffusion/graph_ops.cu=1"
            "kernels/cuda/kv/qsa_fused_prepare.cu=1"
        )
        local launch_entries=(
            "kernels/cuda/common/es_graph_switch_dma.cu=1"
            "kernels/cuda/ops/ops_fused_norm_lora_gumbel.cu=1"
            "kernels/cuda/gr_mix/gr_mix_fp16_prefill.cu=4"
            "kernels/cuda/gemv/gemv_had128_exl3_unembed.cu=2"
            "kernels/cuda/moe/moe_routing_fused.cu=1"
            "kernels/cuda/gdn/gdn_reap_quant_audit.cu=1"
        )
        sync_base="$(IFS=,; echo "${sync_entries[*]}")"
        launch_base="$(IFS=,; echo "${launch_entries[*]}")"
    fi
    local -a cu_cands=()
    _es_rg_prefilter 'cudaStreamSynchronize|<<<' cu_cands "${cu_files[@]}" || return 1
    if [[ "${#cu_cands[@]}" -gt 0 ]]; then
        _g26_scan_26d_cuda_bound() {
            local _r="$1"; shift
            _g26_scan_26d_cuda "${_r}" "${sync_base}" "${launch_base}" "$@"
        }
        local cuda_hits=""
        if ! cuda_hits="$(_es_parallel_scan _g26_scan_26d_cuda_bound "${root}" "${cu_cands[@]}" 2>&1)"; then
            echo "  [FAIL] Gate 26d-1/2 (loop cudaStreamSynchronize / <<<...,1>>> launch):" >&2
            printf '%s\n' "${cuda_hits}" >&2
            rc=1
        fi
    fi

    local -a srv_files=()
    _g26_collect_files "${srv_dir}" srv_files -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v'
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 non-test src/server/*.v files" >&2
        return 1
    fi
    local -a srv_cands=()
    _es_rg_prefilter 'run_barrier|run_serialized|\bspawn\b' srv_cands "${srv_files[@]}" || return 1
    if [[ "${#srv_cands[@]}" -gt 0 ]]; then
        local srv_perf_hits=""
        if ! srv_perf_hits="$(_es_parallel_scan _g26_scan_26d_server "${root}" "${srv_cands[@]}" 2>&1)"; then
            echo "  [FAIL] Gate 26d-3/4 (run_barrier disk I/O / unbounded spawn in loop):" >&2
            printf '%s\n' "${srv_perf_hits}" >&2
            rc=1
        fi
    fi
    return "${rc}"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    run_runtime_safety_self_tests
    run_solution_hardening_self_tests
    exit $?
fi

_gc_cache_hash=""
_gc_cap_out=""
if [[ -f "${SCRIPT_DIR}/lib/gate_cache.sh" ]]; then
    # shellcheck source=lib/gate_cache.sh
    source "${SCRIPT_DIR}/lib/gate_cache.sh"
fi
if [[ -d "${REPO_ROOT}" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    _gc_self_hash="$(
        (
            cd "${REPO_ROOT}"
            printf '%s\0' "scripts/check_gpu_contracts.sh" "scripts/lib/gate_cache.sh"
            [[ -f scripts/legacy_gpu_debt.baseline ]] && printf '%s\0' "scripts/legacy_gpu_debt.baseline"
            [[ -f Makefile ]] && printf '%s\0' "Makefile"
            find scripts/gates -maxdepth 1 -type f -name '*.sh' -print0
        ) | gate_cache_hash_nul_stdin "${REPO_ROOT}" "gpu_contracts_scripts_v1"
    )" || _gc_self_hash=""
    if [[ -n "${_gc_self_hash}" ]]; then
        _gc_cache_hash="$(
            (
                cd "${REPO_ROOT}"
                [[ -d src ]] && find src -type f -name '*.v' -print0
                [[ -d kernels/cuda ]] && find kernels/cuda -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) -print0
                [[ -d kernels/include ]] && find kernels/include -type f -name '*.h' -print0
                [[ -d tests/cuda ]] && find tests/cuda -type f \( -name '*.cu' -o -name '*.cuh' \) -print0
            ) | gate_cache_hash_nul_stdin "${REPO_ROOT}" "gpu_contracts_v1:${_gc_self_hash}"
        )" || _gc_cache_hash=""
        if [[ -n "${_gc_cache_hash}" ]] && gate_cache_try_hit "${REPO_ROOT}" "gpu_contracts_gate" "${_gc_cache_hash}"; then
            exit 0
        fi
    fi
fi

_par_tmp="$(mktemp -d)"
es_gates_register_tmp "${_par_tmp}"
if [[ -n "${_gc_cache_hash}" ]]; then
    _gc_cap_out="${_par_tmp}/captured.out"
    exec 3>&1
    exec > "${_gc_cap_out}"
fi
echo "=== check_gpu_contracts.sh ==="
echo "Repo: ${REPO_ROOT}"
_run_par_gate() {
    local idx="$1"
    shift
    (
        set +e
        "$@" >"${_par_tmp}/${idx}.out" 2>"${_par_tmp}/${idx}.err"
        printf '%d\n' "$?" >"${_par_tmp}/${idx}.rc"
        exit 0
    ) &
}
_run_all_gates_parallel() {
    local root="$1"
    local drafter="${root}/src/model/dflash_drafter.v"
    local nemochonk="${root}/src/model/nemochonk.v"
    local nc_files=()
    local nc_tmp=""
    if [[ -f "${nemochonk}" ]]; then
        nc_files=("${nemochonk}")
    else
        local f
        for f in "${root}"/src/model/nemochonk_*.v; do
            [[ -f "${f}" ]] || continue
            [[ "${f}" == *_test.v ]] && continue
            nc_files+=("${f}")
        done
        if [[ "${#nc_files[@]}" -gt 0 ]]; then
            nc_tmp="$(mktemp)"
            es_gates_register_tmp "${nc_tmp}"
            cat "${nc_files[@]}" > "${nc_tmp}"
            nemochonk="${nc_tmp}"
        fi
    fi
    local nc_cfg_test="${root}/src/nemochonk_config_tokenizer_test.v"
    local cu_test="${root}/tests/cuda/draft/test_dflash2_e2e_gpu.cu"
    local kernels_dir="${root}/kernels/cuda"

    local ptmp
    ptmp="$(mktemp -d)"
    es_gates_register_tmp "${ptmp}"
    local -a pids=()
    _spawn_g() {
        local gi="$1"
        shift
        (
            set +e
            "$@" >"${ptmp}/${gi}.out" 2>"${ptmp}/${gi}.err"
            printf '%d\n' "$?" >"${ptmp}/${gi}.rc"
            exit 0
        ) &
        pids+=($!)
    }
    _g11_run() {
        if [[ "${#nc_files[@]}" -eq 0 ]]; then
            echo "  [FAIL] Gate 11: missing src/model/nemochonk.v or src/model/nemochonk_*.v" >&2
            return 1
        fi
        local ncf rc11=0
        for ncf in "${nc_files[@]}"; do
            if ! check_gate_11_no_silent_cuda_swallow "${ncf}"; then
                rc11=1
            fi
        done
        return "${rc11}"
    }
    _spawn_g 1 check_gate_1_dtype_isolation "${drafter}"
    _spawn_g 2 check_gate_2_weight_binding "${drafter}"
    _spawn_g 3 check_gate_3_buffer_invariants "${drafter}"
    _spawn_g 4 check_gate_4_e2e_gpu_proof "${cu_test}"
    _spawn_g 5 check_gate_5_pdl_wait_completeness "${kernels_dir}"
    _spawn_g 6 check_gate_6_pdl_trigger_safety "${kernels_dir}"
    _spawn_g 7 check_gate_7_pdl_mutable_ldg "${kernels_dir}"
    _spawn_g 8 check_gate_8_zero_dead_global_kernels "${kernels_dir}"
    _spawn_g 9 check_gate_9_model_cuda_gpu_test_coverage "${root}"
    _spawn_g 10 check_gate_10_zero_dead_device_helpers "${kernels_dir}"
    _spawn_g 11 _g11_run
    _spawn_g 12 check_gate_12_no_silent_nil_noop_and_weight_validation "${nemochonk}"
    _spawn_g 13 check_gate_13_real_config_and_output_consumption "${nemochonk}" "${nc_cfg_test}"
    _spawn_g 14 check_gate_14_zero_stubs "${root}"
    _spawn_g 15 check_gate_15_repo_layout_naming_docblocks "${root}"
    _spawn_g 16 check_gate_16_fullstack_proofs_and_monolith_ratchet "${root}"
    local pid
    for pid in "${pids[@]}"; do wait "${pid}"; done

    local -a g_pass=(
        ""
        "  [PASS] Gate 1: BF16/FP16 FFI dtype isolation"
        "  [PASS] Gate 2: Checkpoint weight-binding completeness"
        "  [PASS] Gate 3: Buffer-capacity & bidirectional conv size invariants"
        "  [PASS] Gate 4: End-to-end GPU proof existence & reference check"
        "  [PASS] Gate 5: Static PDL wait completeness"
        "  [PASS] Gate 6: Static PDL trigger safety"
        "  [PASS] Gate 7: Static PDL mutable-buffer __ldg() coherency"
        "  [PASS] Gate 8: Zero dead __global__ CUDA kernels"
        "  [PASS] Gate 9: 100% GPU test coverage of model-invoked CUDA kernels"
        "  [PASS] Gate 10: Zero dead __device__ CUDA helpers"
        "  [PASS] Gate 11: No silent CUDA/linear_proj error swallowing"
        "  [PASS] Gate 12: No silent nil no-op & weight validation"
        "  [PASS] Gate 13: Real config assertions & idx_topk_buf consumption"
        "  [PASS] Gate 14: Zero stub/placeholder markers in production source"
        "  [PASS] Gate 15: Repository layout, domain naming & header docblocks"
        "  [PASS] Gate 16: Full-stack proofs & zero-new-monolith ratchet (<= 1500 LOC)"
    )
    local gi grc fails=0
    for gi in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
        [[ -s "${ptmp}/${gi}.out" ]] && cat "${ptmp}/${gi}.out"
        [[ -s "${ptmp}/${gi}.err" ]] && cat "${ptmp}/${gi}.err" >&2
        grc="$(cat "${ptmp}/${gi}.rc" 2>/dev/null || echo 1)"
        if [[ "${grc}" -eq 0 ]]; then
            echo "${g_pass[gi]}"
        else
            fails=$((fails + 1))
        fi
    done
    rm -rf "${ptmp}"
    if [[ -n "${nc_tmp}" && -f "${nc_tmp}" ]]; then
        rm -f "${nc_tmp}"
    fi
    return "${fails}"
}

_run_par_gate 0 _run_all_gates_parallel "${REPO_ROOT}"
_run_par_gate 1 run_runtime_safety_gates "${REPO_ROOT}"
_run_par_gate 2 check_gate_25_diffusion_parity "${REPO_ROOT}"
_run_par_gate 3 check_gate_26a_cuda_isa_and_safety "${REPO_ROOT}"
_run_par_gate 4 check_gate_26b_security_and_parsers "${REPO_ROOT}"
_run_par_gate 5 check_gate_26c_no_synthetic_fallback_or_stubs "${REPO_ROOT}"
_run_par_gate 6 check_gate_26d_perf_and_concurrency "${REPO_ROOT}"
wait

total_rc=0
for _idx in 0 1 2; do
    if [[ -s "${_par_tmp}/${_idx}.out" ]]; then cat "${_par_tmp}/${_idx}.out"; fi
    if [[ -s "${_par_tmp}/${_idx}.err" ]]; then cat "${_par_tmp}/${_idx}.err" >&2; fi
    if [[ "$(cat "${_par_tmp}/${_idx}.rc" 2>/dev/null || echo 1)" -ne 0 ]]; then
        total_rc=1
    fi
done
_g26_rc=0
for _idx in 3 4 5 6; do
    if [[ -s "${_par_tmp}/${_idx}.out" ]]; then cat "${_par_tmp}/${_idx}.out"; fi
    if [[ -s "${_par_tmp}/${_idx}.err" ]]; then cat "${_par_tmp}/${_idx}.err" >&2; fi
    if [[ "$(cat "${_par_tmp}/${_idx}.rc" 2>/dev/null || echo 1)" -ne 0 ]]; then
        _g26_rc=1
    fi
done
if [[ "${_g26_rc}" -eq 0 ]]; then
    echo "  [PASS] Gate 26: Solution hardening (CUDA ISA/occupancy, security/SSRF/injection/traversal, no synthetic fallback/swallowed errors/media stubs, REV-PERF-1..3 perf/concurrency)"
else
    total_rc=1
fi
if [[ "${total_rc}" -eq 0 ]]; then
    echo "VERDICT: GREEN (all 26 GPU contract gates passed)"
    if [[ -n "${_gc_cap_out}" && -f "${_gc_cap_out}" ]]; then
        exec 1>&3 3>&-
        cat "${_gc_cap_out}"
        gate_cache_store "${REPO_ROOT}" "gpu_contracts_gate" "${_gc_cache_hash}" "${_gc_cap_out}"
    fi
    exit 0
else
    if [[ -n "${_gc_cap_out}" && -f "${_gc_cap_out}" ]]; then
        exec 1>&3 3>&-
        cat "${_gc_cap_out}"
    fi
    echo "VERDICT: RED (GPU contract violations detected)" >&2
    exit 1
fi
