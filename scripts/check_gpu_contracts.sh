#!/usr/bin/env bash
# check_gpu_contracts.sh — Dispatcher for static GPU contract gates (1-26).
# Sources domain modules under scripts/gates/ (1-16, 17-24, 25, and 26) and fast
# mawk scanners under scripts/lib/gate_helpers/gpu_contracts_fast.sh, enforces CPU budget via
# scripts/lib/verify_cov/cpu_budget.sh (zero nested fan-out), and caches per-domain results
# via scripts/lib/gate_helpers/gate_cache.sh. Preserves CLI flags, output format, and exit codes.
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GATES_DIR="${SCRIPT_DIR}/gates"

for _gate_mod in \
    release_integrity/common.sh \
    cuda/dflash_gates.sh \
    cuda/pdl_gates.sh \
    cuda/cuda_coverage_gates.sh \
    cuda/nemochonk_wiring_gates.sh \
    safety/hygiene_layout_gates.sh \
    parity_runtime/runtime_safety_gates.sh \
    parity_runtime/diffusion_parity_gates.sh \
    safety/solution_hardening_gates.sh \
    release_integrity/self_test.sh \
    parity_runtime/runtime_safety_self_test.sh; do
    if [[ ! -f "${GATES_DIR}/${_gate_mod}" ]]; then
        echo "ERROR: missing gate module ${GATES_DIR}/${_gate_mod}" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${GATES_DIR}/${_gate_mod}"
done
unset _gate_mod

for _lib_mod in verify_cov/cpu_budget.sh gate_helpers/gate_cache.sh gate_helpers/gpu_contracts_fast.sh; do
    if [[ ! -f "${SCRIPT_DIR}/lib/${_lib_mod}" ]]; then
        echo "ERROR: missing helper library ${SCRIPT_DIR}/lib/${_lib_mod}" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${SCRIPT_DIR}/lib/${_lib_mod}"
done
unset _lib_mod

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

# Hard-zero override: never grandfather GPU contract debt via legacy_gpu_debt.baseline.
es_check_legacy_debt_baseline() {
    local root="$1"
    local prefix="$2"
    local label="$3"
    local tmp_hits
    tmp_hits="$(mktemp)"
    es_gates_register_tmp "${tmp_hits}"
    cat > "${tmp_hits}"
    if [[ -s "${tmp_hits}" ]]; then
        echo "  [FAIL] ${label} (hard-zero; baseline grandfathering disabled):" >&2
        local line detail rest
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ "$line" == *$'\t'* ]]; then
                rest="${line#*$'\t'}"
                detail="${rest%%$'\t'*}"
            else
                detail="${line}"
            fi
            printf '    %s\n' "${detail}" >&2
        done < "${tmp_hits}"
        rm -f "${tmp_hits}"
        return 1
    fi
    rm -f "${tmp_hits}"
    return 0
}

# Wire fast LC_ALL=C awk implementations preserving exact Gate 1-26 semantics.
check_gate_5_pdl_wait_completeness() { gcf_check_gate_5_pdl_wait_completeness "$@"; }
check_gate_6_pdl_trigger_safety() { gcf_check_gate_6_pdl_trigger_safety "$@"; }
check_gate_7_pdl_mutable_ldg() { gcf_check_gate_7_pdl_mutable_ldg "$@"; }
check_gate_12_no_silent_nil_noop_and_weight_validation() { gcf_check_gate_12_no_silent_nil_noop_and_weight_validation "$@"; }
_es_gate17_scan() { gcf_scan_gate17 "$@"; }
_es_gate20_scan() { gcf_scan_gate20 "$@"; }
_es_gate21_scan() { gcf_scan_gate21 "$@"; }
_es_gate23_scan() { gcf_scan_gate23 "$@"; }
_es_gate24a_scan() { gcf_scan_gate24a "$@"; }
_es_gate24b_scan() { gcf_scan_gate24b "$@"; }
_g26_scan_26a() { gcf_scan_26a "$@"; }
_g26_scan_26b_server() { gcf_scan_26b_server "$@"; }
_g26_scan_26b_tokenizer() { gcf_scan_26b_tokenizer "$@"; }
_g26_scan_26b_safetensors() { gcf_scan_26b_safetensors "$@"; }
_g26_scan_26c_step() { gcf_scan_26c_step "$@"; }
_g26_scan_26c_loop() { gcf_scan_26c_loop "$@"; }
_g26_scan_26c_media() { gcf_scan_26c_media "$@"; }
_g26_scan_26d_cuda() { gcf_scan_26d_cuda "$@"; }
_g26_scan_26d_server() { gcf_scan_26d_server "$@"; }

_gc_make_db_file=""
_gc_expand_make_var_orig() { :; }
eval "$(echo "_gc_expand_make_var_orig()"; declare -f _es_expand_make_var | tail -n +2)"
_es_expand_make_var() {
    local root="$1"
    local var="$2"
    if [[ "${SELF_TEST:-0}" -ne 0 || "${root}" != "${REPO_ROOT}" || -z "${_gc_make_db_file}" ]]; then
        _gc_expand_make_var_orig "${root}" "${var}"
        return $?
    fi
    if [[ ! -s "${_gc_make_db_file}" ]]; then
        local tmp_db="${_gc_make_db_file}.tmp.$$"
        local mrc=0
        timeout --foreground 15 make -r -R -p -q -C "${root}" .es_print_db_only_nonexistent </dev/null >"${tmp_db}" 2>/dev/null || mrc=$?
        : "${mrc}"
        mv -f "${tmp_db}" "${_gc_make_db_file}"
    fi
    local LC_ALL=C line last="" had=0 re="^${var}[${_ES_WS}]*:?=[${_ES_WS}]*"
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${re} ]]; then
            line="${line#"${BASH_REMATCH[0]}"}"
            last="${line}"
            had=1
        fi
    done < "${_gc_make_db_file}"
    if (( had == 1 )); then
        printf '%s\n' "${last}"
    fi
    return 0
}

check_gate_14_zero_stubs() {
    local root="$1"
    local -a files=() cand_files=()
    local d f
    for d in "${root}/kernels/cuda" "${root}/src"; do
        [[ -d "${d}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] && files+=("${f}")
        done < <(find "${d}" -type d \( -name tests -o -name third_party -o -name vendor -o -name .git \) -prune -o \
            -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.v' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) \
            ! -name '*_test.v' ! -name '*_test.cu' ! -name '*_test.cuh' ! -name 'test_*' -print | LC_ALL=C sort)
    done
    local total_files="${#files[@]}"
    if [[ "${total_files}" -eq 0 ]]; then
        echo "  [FAIL] Gate 14 (Zero stubs/placeholders): 0 production files scanned under ${root}" >&2
        return 1
    fi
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
    [[ "${#cand_files[@]}" -gt 0 ]] || return 0
    local err_out="" rc=0
    err_out="$(_es_scan_gate14 "${root}" "${cand_files[@]}" 2>&1)" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        printf '%s\n' "${err_out}" | LC_ALL=C awk -v tot="${total_files}" '
            /Gate 14 \(Zero stubs\/placeholders: [0-9]+ hit\(s\) in [0-9]+ files\)/ {
                sub(/in [0-9]+ files/, "in " tot " files")
            }
            { print }
        ' >&2
        return "${rc}"
    fi
    return 0
}

check_gate_26a_cuda_isa_and_safety() {
    local root="$1"
    local cuda_dir="${root}/kernels/cuda"
    if [[ ! -d "${cuda_dir}" ]]; then
        echo "  [FAIL] Gate 26a: missing ${cuda_dir}" >&2
        return 1
    fi
    local -a files=() cand_files=()
    _es_collect_sorted_files files "${cuda_dir}" -1 '*.cu' '*.cuh'
    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26a: scanned 0 CUDA files under ${cuda_dir}" >&2
        return 1
    fi
    _es_rg_prefilter '__CUDA_ARCH__|kind::mxf4|kind::mxf8f6f4|cvt\.rn\.f16x2\.e2m1x2|self_rearming_grid_barrier|launch_bf_int4_batch_fast' cand_files "${files[@]}" || return 1
    if [[ "${#cand_files[@]}" -gt 0 ]]; then
        local hits=""
        if ! hits="$(gcf_scan_26a "${root}" "${cand_files[@]}" 2>&1)"; then
            echo "  [FAIL] Gate 26a: CUDA ISA / arch-fallback / occupancy safety violation:" >&2
            printf '%s\n' "${hits}" >&2
            return 1
        fi
    fi
    return 0
}

check_gate_26b_security_and_parsers() {
    local root="$1"
    local rc=0
    local srv_dir="${root}/src/server"
    if [[ ! -d "${srv_dir}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${srv_dir}" >&2
        rc=1
    else
        local -a raw_srv=() srv_files=() cand_srv=()
        _es_collect_sorted_files raw_srv "${srv_dir}" -1 '*.v'
        local f
        for f in "${raw_srv[@]}"; do
            [[ "${f##*/}" == *_test.v || "${f##*/}" == *_gpu_test.v ]] && continue
            srv_files+=("${f}")
        done
        if [[ "${#srv_files[@]}" -eq 0 ]]; then
            echo "  [FAIL] Gate 26b: scanned 0 non-test src/server/**/*.v files" >&2
            rc=1
        else
            _es_rg_prefilter 'reset_for_test|is_localhost_name' cand_srv "${srv_files[@]}" || return 1
            if [[ "${#cand_srv[@]}" -gt 0 ]]; then
                local srv_hits=""
                if ! srv_hits="$(gcf_scan_26b_server "${root}" "${cand_srv[@]}" 2>&1)"; then
                    echo "  [FAIL] Gate 26b (server auth/SSRF):" >&2
                    printf '%s\n' "${srv_hits}" >&2
                    rc=1
                fi
            fi
        fi
    fi
    local bpe_chat="${root}/src/tokenizer/bpe_chat.v"
    if [[ ! -f "${bpe_chat}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${bpe_chat}" >&2
        rc=1
    else
        local tok_hits=""
        if ! tok_hits="$(gcf_scan_26b_tokenizer "${root}" "${bpe_chat}" 2>&1)"; then
            echo "  [FAIL] Gate 26b (special-token injection):" >&2
            printf '%s\n' "${tok_hits}" >&2
            rc=1
        fi
    fi
    local st_file="${root}/src/weight_reader/safetensors.v"
    if [[ ! -f "${st_file}" ]]; then
        echo "  [FAIL] Gate 26b: missing ${st_file}" >&2
        rc=1
    else
        local st_hits=""
        if ! st_hits="$(gcf_scan_26b_safetensors "${root}" "${st_file}" 2>&1)"; then
            echo "  [FAIL] Gate 26b (shard path traversal):" >&2
            printf '%s\n' "${st_hits}" >&2
            rc=1
        fi
    fi
    return "${rc}"
}

_gc_scan_26d_cuda_part() {
    local root="$1"
    local strict_zero="${2:-0}"
    local cuda_dir="${root}/kernels/cuda"
    [[ -d "${cuda_dir}" ]] || { echo "  [FAIL] Gate 26d: missing ${cuda_dir}" >&2; return 1; }
    local -a cu_files=() cu_cands=()
    _es_collect_sorted_files cu_files "${cuda_dir}" -1 '*.cu' '*.cuh'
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
            "kernels/cuda/ops/sampling/ops_fused_norm_lora_gumbel.cu=1"
            "kernels/cuda/gr_mix/gr_mix_fp16_prefill.cu=4"
            "kernels/cuda/gemv/gemv_had128_exl3_unembed.cu=2"
            "kernels/cuda/moe/moe_routing_fused.cu=1"
            "kernels/cuda/gdn/core/gdn_reap_quant_audit.cu=1"
        )
        sync_base="$(IFS=,; echo "${sync_entries[*]}")"
        launch_base="$(IFS=,; echo "${launch_entries[*]}")"
    fi
    _es_rg_prefilter 'cudaStreamSynchronize|<<<' cu_cands "${cu_files[@]}" || return 1
    if [[ "${#cu_cands[@]}" -gt 0 ]]; then
        local cuda_hits=""
        if ! cuda_hits="$(gcf_scan_26d_cuda "${root}" "${sync_base}" "${launch_base}" "${cu_cands[@]}" 2>&1)"; then
            echo "  [FAIL] Gate 26d-1/2 (loop cudaStreamSynchronize / <<<...,1>>> launch):" >&2
            printf '%s\n' "${cuda_hits}" >&2
            return 1
        fi
    fi
    return 0
}

_gc_scan_26d_srv_part() {
    local root="$1"
    local srv_dir="${root}/src/server"
    [[ -d "${srv_dir}" ]] || { echo "  [FAIL] Gate 26d: missing ${srv_dir}" >&2; return 1; }
    local -a raw_srv=() srv_files=() srv_cands=()
    _es_collect_sorted_files raw_srv "${srv_dir}" -1 '*.v'
    local f
    for f in "${raw_srv[@]}"; do
        [[ "${f##*/}" == *_test.v || "${f##*/}" == *_gpu_test.v ]] && continue
        srv_files+=("${f}")
    done
    if [[ "${#srv_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 26d: scanned 0 non-test src/server/**/*.v files" >&2
        return 1
    fi
    _es_rg_prefilter 'run_barrier|run_serialized|\bspawn\b' srv_cands "${srv_files[@]}" || return 1
    if [[ "${#srv_cands[@]}" -gt 0 ]]; then
        local srv_perf_hits=""
        if ! srv_perf_hits="$(gcf_scan_26d_server "${root}" "${srv_cands[@]}" 2>&1)"; then
            echo "  [FAIL] Gate 26d-3/4 (run_barrier disk I/O / unbounded spawn in loop):" >&2
            printf '%s\n' "${srv_perf_hits}" >&2
            return 1
        fi
    fi
    return 0
}

check_gate_26d_perf_and_concurrency() {
    local root="$1"
    local strict_zero="${2:-0}"
    local rc=0
    _gc_scan_26d_cuda_part "${root}" "${strict_zero}" || rc=1
    _gc_scan_26d_srv_part "${root}" || rc=1
    return "${rc}"
}

# Override grouped runners to prevent nested unthrottled background fan-out.
run_runtime_safety_gates() {
    local root="$1"
    local fails=0 i
    local -a g_fns=(
        check_gate_17_stream_isolated_device_globals
        check_gate_18_gpu_fence_before_gpu_atomic
        check_gate_19_makefile_parallel_atomic
        check_gate_20_cuda_scratch_graph_retire
        check_gate_21_v_free_device_graph_invalidate
        check_gate_22_independent_oracle
        check_gate_23_host_static_handle_desc_guard
        check_gate_24_no_swallows_and_think_dialect
    )
    local -a g_msgs=(
        "  [PASS] Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation"
        "  [PASS] Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics"
        "  [PASS] Gate 19: Parallel/atomic/zero-bypass Makefile (MAKEFLAGS -j, xargs -P, .tmp+mv)"
        "  [PASS] Gate 20: Whole-repo resizable CUDA scratch pins & retires graph-captured pointers"
        "  [PASS] Gate 21: Whole-repo V cuda.free_device() guarded by graph invalidation"
        "  [PASS] Gate 22: Independent oracle & anti-circular-test guard"
        "  [PASS] Gate 23: Host static per-device CUDA/cuBLAS handle/desc/plan cache guard"
        "  [PASS] Gate 24: Zero silent swallows & canonical [THINK]/<think> dialect guard"
    )
    for ((i = 0; i < ${#g_fns[@]}; i++)); do
        if "${g_fns[i]}" "${root}"; then
            echo "${g_msgs[i]}"
        else
            fails=$((fails + 1))
        fi
    done
    return "${fails}"
}

check_gate_25_diffusion_parity() {
    local root="$1"
    local rc=0
    check_gate_25a_no_fake_diffusion_gpu "${root}" || rc=1
    check_gate_25b_diffusion_gpu_cpu_parity "${root}" || rc=1
    check_gate_25c_anti_deception_shortcuts "${root}" || rc=1
    check_gate_25d_runtime_wiring_invariants "${root}" || rc=1
    check_gate_25e_ptr_identity_and_git_sha "${root}" || rc=1
    if [[ "${rc}" -eq 0 ]]; then
        echo "  [PASS] Gate 25: Zero fabricated/shortcut/deceptive diffusion GPU pipelines, runtime wiring/ptr-identity/git-sha invariants clean & 13/13 GPU-vs-CPU parity tests"
        return 0
    fi
    return 1
}

# Explicit per-scanner positive + seeded sabotage RED proofs for all 15 gcf_* fast scanners.
_gc_self_test_fast_scanners() {
    local td="" fails=0
    td="$(mktemp -d)"
    es_gates_register_tmp "${td}"

    _gcf_expect_pos() {
        local label="$1"; shift
        if ! "$@" >/dev/null 2>&1; then
            echo "SELF-TEST FAIL [gcf-pos]: ${label} unexpectedly failed" >&2
            fails=$((fails + 1))
        fi
        return 0
    }
    _gcf_expect_red() {
        local label="$1"; shift
        if "$@" >/dev/null 2>&1; then
            echo "SELF-TEST FAIL [gcf-sab]: ${label} unexpectedly passed" >&2
            fails=$((fails + 1))
        fi
        return 0
    }

    # 1. Gate 5: PDL wait completeness
    mkdir -p "${td}/g5_pos" "${td}/g5_sab"
    printf '__global__ void k(float* x){ es_pdl_wait(); x[0]=1.0f; }\nvoid l(float* x, cudaStream_t s){ launch_kernel_pdl(k, dim3(1), dim3(32), 0, s, x); }\n' > "${td}/g5_pos/a.cu"
    printf '__global__ void k(float* x){ x[0]=1.0f; }\nvoid l(float* x, cudaStream_t s){ launch_kernel_pdl(k, dim3(1), dim3(32), 0, s, x); }\n' > "${td}/g5_sab/a.cu"
    _gcf_expect_pos "gcf_g5" gcf_check_gate_5_pdl_wait_completeness "${td}/g5_pos"
    _gcf_expect_red "gcf_g5" gcf_check_gate_5_pdl_wait_completeness "${td}/g5_sab"

    # 2. Gate 6: PDL trigger safety
    mkdir -p "${td}/g6_pos" "${td}/g6_sab"
    printf '__global__ void k(float* x) {\n    __syncthreads();\n    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();\n}\n' > "${td}/g6_pos/a.cu"
    printf '__global__ void k(float* x) {\n    cudaTriggerProgrammaticLaunchCompletion();\n    x[0] = 1.0f;\n}\n' > "${td}/g6_sab/a.cu"
    _gcf_expect_pos "gcf_g6" gcf_check_gate_6_pdl_trigger_safety "${td}/g6_pos"
    _gcf_expect_red "gcf_g6" gcf_check_gate_6_pdl_trigger_safety "${td}/g6_sab"

    # 3. Gate 7: PDL mutable __ldg
    mkdir -p "${td}/g7_pos" "${td}/g7_sab"
    printf 'void l(const float* w){ float v = __ldg(w); (void)v; launch_kernel_pdl(); }\n' > "${td}/g7_pos/a.cu"
    printf 'void l(const float* h4){ float v = __ldg(h4); (void)v; launch_kernel_pdl(); }\n' > "${td}/g7_sab/a.cu"
    _gcf_expect_pos "gcf_g7" gcf_check_gate_7_pdl_mutable_ldg "${td}/g7_pos"
    _gcf_expect_red "gcf_g7" gcf_check_gate_7_pdl_mutable_ldg "${td}/g7_sab"

    # 4. Gate 12: nc_linear_proj nil no-op + validate_nemochonk_weights
    printf 'fn nc_linear_proj(lin L) int {\n    if lin.w == unsafe { nil } {\n        return -1\n    }\n    return 0\n}\nfn validate_nemochonk_weights() {\n}\nfn load_nemochonk_weights() {\n    validate_nemochonk_weights()\n}\n' > "${td}/g12_pos.v"
    printf 'fn nc_linear_proj(lin L) int {\n    if lin.w == unsafe { nil } {\n        return 0\n    }\n    return 0\n}\nfn validate_nemochonk_weights() {\n}\nfn load_nemochonk_weights() {\n    validate_nemochonk_weights()\n}\n' > "${td}/g12_sab.v"
    _gcf_expect_pos "gcf_g12" gcf_check_gate_12_no_silent_nil_noop_and_weight_validation "${td}/g12_pos.v"
    _gcf_expect_red "gcf_g12" gcf_check_gate_12_no_silent_nil_noop_and_weight_validation "${td}/g12_sab.v"

    # 5. Gate 17: mutable __device__ global
    printf '__constant__ float g_ok[4];\n' > "${td}/g17_pos.cu"
    printf '__device__ float g_bad_global[4];\n' > "${td}/g17_sab.cu"
    _gcf_expect_pos "gcf_g17" bash -c 'source "$1"; out="$(gcf_scan_gate17 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g17_pos.cu"
    _gcf_expect_red "gcf_g17" bash -c 'source "$1"; out="$(gcf_scan_gate17 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g17_sab.cu"

    # 6. Gate 20: multiple cudaFree(p) lambda (guards RSTART/RLENGTH regression) + un-pinned free
    printf 'void grow(void* a, void* b){ auto f = [](void* p){ if (p) cudaFree(p); }; f(a); f(b); }\n' > "${td}/g20_pos.cu"
    printf 'void grow(){ void* p = 0; cudaMalloc(&p, 16); cudaFree(s.buf); }\n' > "${td}/g20_sab.cu"
    _gcf_expect_pos "gcf_g20" bash -c 'source "$1"; out="$(gcf_scan_gate20 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g20_pos.cu"
    _gcf_expect_red "gcf_g20" bash -c 'source "$1"; out="$(gcf_scan_gate20 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g20_sab.cu"

    # 7. Gate 21: V free_device invalidation
    printf 'fn shrink(mut m M) { m.invalidate_captured(); cuda.free_device(m.p) }\n' > "${td}/g21_pos.v"
    printf 'fn shrink(mut m M) { cuda.free_device(m.p) }\n' > "${td}/g21_sab.v"
    _gcf_expect_pos "gcf_g21" bash -c 'source "$1"; out="$(gcf_scan_gate21 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g21_pos.v"
    _gcf_expect_red "gcf_g21" bash -c 'source "$1"; out="$(gcf_scan_gate21 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g21_sab.v"

    # 8. Gate 23: static handle unlocked matmul
    printf 'void mm() {\n    std::lock_guard<std::mutex> lk(mu);\n    static cublasLtHandle_t h;\n    cublasLtMatmul(h);\n}\n' > "${td}/g23_pos.cu"
    printf 'void mm() {\n    static cublasLtHandle_t h;\n    cublasLtMatmul(h);\n}\n' > "${td}/g23_sab.cu"
    _gcf_expect_pos "gcf_g23" bash -c 'source "$1"; out="$(gcf_scan_gate23 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g23_pos.cu"
    _gcf_expect_red "gcf_g23" bash -c 'source "$1"; out="$(gcf_scan_gate23 "$2" "$3")"; [[ -z "${out}" ]]' _ "${SCRIPT_DIR}/lib/gate_helpers/gpu_contracts_fast.sh" "${td}" "${td}/g23_sab.cu"

    # 9-10. Gate 24a/24b
    printf 'fn ok() { x := forward_step() or { return err } _ = x }\n' > "${td}/g24a_pos.v"
    printf 'fn bad() { _ = forward_step() or { false } }\n' > "${td}/g24a_sab.v"
    printf 'const s = "[THINK]</think><think>[/THINK]"\n' > "${td}/g24b_pos.v"
    printf 'const s = "<think></think>"\n' > "${td}/g24b_sab.v"
    _gcf_expect_pos "gcf_g24a" gcf_scan_gate24a "${td}" "${td}/g24a_pos.v"
    _gcf_expect_red "gcf_g24a" gcf_scan_gate24a "${td}" "${td}/g24a_sab.v"
    _gcf_expect_pos "gcf_g24b" gcf_scan_gate24b "${td}" "${td}/g24b_pos.v"
    _gcf_expect_red "gcf_g24b" gcf_scan_gate24b "${td}" "${td}/g24b_sab.v"

    # 11. Gate 26a: __CUDA_ARCH__ >= 890 fallback
    printf '#if __CUDA_ARCH__ >= 890\n__global__ void k(){}\n#else\n__global__ void k(){ int y = 0; (void)y; }\n#endif\n' > "${td}/g26a_pos.cu"
    printf '#if __CUDA_ARCH__ >= 890\n__global__ void k(){}\n#endif\n' > "${td}/g26a_sab.cu"
    _gcf_expect_pos "gcf_g26a" gcf_scan_26a "${td}" "${td}/g26a_pos.cu"
    _gcf_expect_red "gcf_g26a" gcf_scan_26a "${td}" "${td}/g26a_sab.cu"

    # 12. Gate 26b: server (incl. 120KB single-line literal guarding O(N^2) regression) + tokenizer + safetensors
    printf 'fn ok() { const big = "%0120000d" }\n' 0 > "${td}/g26b_srv_pos.v"
    printf 'fn bad() { reset_for_test() }\n' > "${td}/g26b_srv_sab.v"
    printf 'fn ok(s string) { _ = Segment{ text: s, allow_special: false } }\n' > "${td}/g26b_tok_pos.v"
    printf 'fn bad(s string) { _ = Segment{ text: "${s}", allow_special: true } }\n' > "${td}/g26b_tok_sab.v"
    printf 'fn ok(base_dir string, shard_rel string) { if shard_rel.contains("..") { return } p := os.real_path(os.join_path(base_dir, shard_rel)); if !p.starts_with(base_dir) { return } }\n' > "${td}/g26b_st_pos.v"
    printf 'fn bad(base_dir string, shard_rel string) { _ = os.join_path(base_dir, shard_rel) }\n' > "${td}/g26b_st_sab.v"
    _gcf_expect_pos "gcf_g26b_srv_120k" gcf_scan_26b_server "${td}" "${td}/g26b_srv_pos.v"
    _gcf_expect_red "gcf_g26b_srv" gcf_scan_26b_server "${td}" "${td}/g26b_srv_sab.v"
    _gcf_expect_pos "gcf_g26b_tok" gcf_scan_26b_tokenizer "${td}" "${td}/g26b_tok_pos.v"
    _gcf_expect_red "gcf_g26b_tok" gcf_scan_26b_tokenizer "${td}" "${td}/g26b_tok_sab.v"
    _gcf_expect_pos "gcf_g26b_st" gcf_scan_26b_safetensors "${td}" "${td}/g26b_st_pos.v"
    _gcf_expect_red "gcf_g26b_st" gcf_scan_26b_safetensors "${td}" "${td}/g26b_st_sab.v"

    # 13. Gate 26c: step/loop/media
    printf 'fn s() { if batch_outs := batch_fn() {\n    _ = batch_outs\n} else {\n    batch_faulted = true\n} }\n' > "${td}/g26c_step_pos.v"
    printf 'fn s() { if batch_outs := batch_fn() {\n    _ = batch_outs\n} else {\n    dry_run_verify()\n} }\n' > "${td}/g26c_step_sab.v"
    printf 'fn l() { _ = step_batch_with_cfg(a) or { return err } }\n' > "${td}/g26c_loop_pos.v"
    printf 'fn l() { _ = step_batch_with_cfg(a) or {} }\n' > "${td}/g26c_loop_sab.v"
    printf 'fn synthesize_tts_lfm3_wav() { return 0 }\n' > "${td}/g26c_med_pos.v"
    printf 'fn synthesize_tts_lfm3_wav() { _ = math.sin(2.0 * math.pi) }\n' > "${td}/g26c_med_sab.v"
    _gcf_expect_pos "gcf_g26c_step" gcf_scan_26c_step "${td}" "${td}/g26c_step_pos.v"
    _gcf_expect_red "gcf_g26c_step" gcf_scan_26c_step "${td}" "${td}/g26c_step_sab.v"
    _gcf_expect_pos "gcf_g26c_loop" gcf_scan_26c_loop "${td}" "${td}/g26c_loop_pos.v"
    _gcf_expect_red "gcf_g26c_loop" gcf_scan_26c_loop "${td}" "${td}/g26c_loop_sab.v"
    _gcf_expect_pos "gcf_g26c_med" gcf_scan_26c_media "${td}" "${td}/g26c_med_pos.v"
    _gcf_expect_red "gcf_g26c_med" gcf_scan_26c_media "${td}" "${td}/g26c_med_sab.v"

    # 14. Gate 26d CUDA
    printf 'void f(){ k<<<4, 256, 0, s>>>(x); }\n' > "${td}/g26d_cu_pos.cu"
    printf 'void f(){ k<<<1, 1, 0, s>>>(x); }\n' > "${td}/g26d_cu_sab.cu"
    _gcf_expect_pos "gcf_g26d_cu" gcf_scan_26d_cuda "${td}" "" "" "${td}/g26d_cu_pos.cu"
    _gcf_expect_red "gcf_g26d_cu" gcf_scan_26d_cuda "${td}" "" "" "${td}/g26d_cu_sab.cu"

    # 15. Gate 26d server
    printf 'fn ok() { run_barrier(fn() { x := 1 _ = x }) }\n' > "${td}/g26d_srv_pos.v"
    printf 'fn bad() { run_barrier(fn() { C.fsync(fd) }) }\n' > "${td}/g26d_srv_sab.v"
    _gcf_expect_pos "gcf_g26d_srv" gcf_scan_26d_server "${td}" "${td}/g26d_srv_pos.v"
    _gcf_expect_red "gcf_g26d_srv" gcf_scan_26d_server "${td}" "${td}/g26d_srv_sab.v"

    rm -rf "${td}"
    if (( fails > 0 )); then
        echo "SELF-TEST FAIL [gcf_parity]: ${fails} fast-scanner proof(s) failed" >&2
        return 1
    fi
    echo "  [PASS] gcf_parity: 15/15 fast scanners (incl. 120KB single-line & multi-cudaFree lambda) passed positive GREEN + sabotage RED"
    return 0
}

_gc_self_test_nested_scanners() {
    local td="" fails=0 nc_found=""
    td="$(mktemp -d)"
    es_gates_register_tmp "${td}"
    mkdir -p "${td}/a/src/model/sub" "${td}/a/src/server/sub" "${td}/a/src/tokenizer" "${td}/a/src/weight_reader" "${td}/b/src/cognition/sub" "${td}/c/src/model/sub"
    printf 'fn bad_free(mut m M) { cuda.free_device(m.p) }\n' > "${td}/a/src/model/sub/bad.v"
    printf 'fn bad_sw() { _ = forward_step() or { false } }\n' > "${td}/a/src/server/sub/bad_sw.v"
    printf 'fn bad_srv() { reset_for_test() }\n' > "${td}/a/src/server/sub/bad_srv.v"
    printf 'fn bad_sp() { for i in 0..4 { spawn worker() } }\n' > "${td}/a/src/server/sub/bad_sp.v"
    printf 'fn ok(s string) { _ = Segment{ text: s, allow_special: false } }\n' > "${td}/a/src/tokenizer/bpe_chat.v"
    printf 'fn ok(base_dir string, shard_rel string) { if shard_rel.contains("..") { return } p := os.real_path(os.join_path(base_dir, shard_rel)); if !p.starts_with(base_dir) { return } }\n' > "${td}/a/src/weight_reader/safetensors.v"
    printf 'const t = "<think></think>"\n' > "${td}/b/src/cognition/sub/bad_think.v"
    printf 'module model\nfn nc_ok() {}\n' > "${td}/c/src/model/sub/nemochonk_part.v"
    if check_gate_21_v_free_device_graph_invalidate "${td}/a" >/dev/null 2>&1; then fails=$((fails + 1)); fi
    if check_gate_24_no_swallows_and_think_dialect "${td}/a" >/dev/null 2>&1; then fails=$((fails + 1)); fi
    if check_gate_24_no_swallows_and_think_dialect "${td}/b" >/dev/null 2>&1; then fails=$((fails + 1)); fi
    if check_gate_26b_security_and_parsers "${td}/a" >/dev/null 2>&1; then fails=$((fails + 1)); fi
    if _gc_scan_26d_srv_part "${td}/a" >/dev/null 2>&1; then fails=$((fails + 1)); fi
    nc_found="$(find "${td}/c/src/model" -type f -name 'nemochonk_*.v' ! -name '*_test.v')"
    [[ "${nc_found}" == *"src/model/sub/nemochonk_part.v" ]] || fails=$((fails + 1))
    rm -rf "${td}"
    if (( fails > 0 )); then
        echo "SELF-TEST FAIL [nested]: ${fails} nested scanner proof(s) failed" >&2
        return 1
    fi
    echo "  [PASS] nested: Gates 21/24a/24b/26b/26d + nemochonk_*.v caught nested subpackages"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    _HL_NO_CACHE=1
    export ESV_MAX_TOTAL_JOBS=1
    run_self_test
    run_runtime_safety_self_tests
    run_solution_hardening_self_tests
    _gc_self_test_fast_scanners
    _gc_self_test_nested_scanners
    exit $?
fi

_gc_max_jobs="$(esv_max_cpu_jobs)"
if [[ -n "${ESV_CPU_JOBS:-}" && "${ESV_CPU_JOBS}" =~ ^[0-9]+$ && "${ESV_CPU_JOBS}" -ge 1 ]]; then
    if (( ESV_CPU_JOBS < _gc_max_jobs )); then
        _gc_max_jobs="${ESV_CPU_JOBS}"
    fi
fi
if (( _gc_max_jobs > 6 )); then _gc_max_jobs=6; fi
if (( _gc_max_jobs < 1 )); then _gc_max_jobs=1; fi

_par_tmp="$(mktemp -d)"
es_gates_register_tmp "${_par_tmp}"
_gc_make_db_file="${_par_tmp}/make.db"

declare -A _GC_DOM_HASH=()
_gc_cache_hash=""
_gc_cap_out=""
# Build a single-pass SHA-256 manifest and derive per-domain hashes into associative array _GC_DOM_HASH.
_gc_compute_domain_hashes() {
    local repo_root="$1" max_jobs="$2" tmp_dir="$3"
    local -n _dom_out="$4"
    _dom_out=()
    local h_jobs="${max_jobs}"
    (( h_jobs > 4 )) && h_jobs=4
    (( h_jobs < 1 )) && h_jobs=1

    local manifest="${tmp_dir}/all.sha256"
    local self_manifest="${tmp_dir}/self.sha256"
    local layout_list="${tmp_dir}/layout.paths"
    local dom_dir="${tmp_dir}/doms"
    mkdir -p "${dom_dir}"

    (
        cd "${repo_root}"
        gate_cache_emit_sh_source_closure_nul "${repo_root}" "scripts/check_gpu_contracts.sh"
        [[ -f Makefile ]] && printf '%s\0' "Makefile"
        [[ -f scripts/cuda_proof_manifest.txt ]] && printf '%s\0' "scripts/cuda_proof_manifest.txt"
    ) | LC_ALL=C sort -zu | (cd "${repo_root}" && xargs -0 -r -P "${h_jobs}" -n 64 sha256sum) | LC_ALL=C sort > "${self_manifest}" || return 1

    # Scope per-domain script self-hashes so editing one domain module does not bust unrelated domains.
    local -A dom_self=()
    local _sh_all=""
    _sh_all="$( { printf 'KEY:gpu_contracts_scripts_v5\n'; cat "${self_manifest}"; } | sha256sum )" || return 1
    _sh_all="${_sh_all%% *}"
    _dom_out[self]="${_sh_all}"
    dom_self[all]="${_sh_all}"

    local _dspec="" _dgrp="" _droots="" _dh=""
    local -a _droot_arr=()
    for _dspec in \
        "g1_4_9_11_13:scripts/gates/release_integrity/common.sh scripts/gates/cuda/dflash_gates.sh scripts/gates/cuda/pdl_gates.sh scripts/gates/cuda/cuda_coverage_gates.sh scripts/gates/cuda/nemochonk_wiring_gates.sh scripts/lib/verify_cov/cpu_budget.sh scripts/lib/gate_helpers/gate_cache.sh" \
        "cuda:scripts/gates/release_integrity/common.sh scripts/gates/cuda/pdl_gates.sh scripts/gates/cuda/cuda_coverage_gates.sh scripts/gates/parity_runtime/runtime_safety_gates.sh scripts/gates/safety/solution_hardening_gates.sh scripts/lib/gate_helpers/gpu_contracts_fast.sh scripts/lib/verify_cov/cpu_budget.sh scripts/lib/gate_helpers/gate_cache.sh" \
        "diff:scripts/gates/release_integrity/common.sh scripts/gates/parity_runtime/diffusion_parity_gates.sh scripts/lib/verify_cov/cpu_budget.sh scripts/lib/gate_helpers/gate_cache.sh" \
        "hyg:scripts/gates/release_integrity/common.sh scripts/gates/safety/hygiene_layout_gates.sh scripts/lib/verify_cov/cpu_budget.sh scripts/lib/gate_helpers/gate_cache.sh" \
        "rt:scripts/gates/release_integrity/common.sh scripts/gates/parity_runtime/runtime_safety_gates.sh scripts/lib/gate_helpers/gpu_contracts_fast.sh scripts/lib/verify_cov/cpu_budget.sh scripts/lib/gate_helpers/gate_cache.sh" \
        "g26:scripts/gates/release_integrity/common.sh scripts/gates/safety/solution_hardening_gates.sh scripts/lib/gate_helpers/gpu_contracts_fast.sh scripts/lib/verify_cov/cpu_budget.sh scripts/lib/gate_helpers/gate_cache.sh"; do
        _dgrp="${_dspec%%:*}"
        _droots="${_dspec#*:}"
        read -r -a _droot_arr <<< "${_droots}"
        _dh="$(
            {
                gate_cache_emit_sh_source_closure_nul "${repo_root}" "${_droot_arr[@]}"
                if [[ "${_dgrp}" == "g1_4_9_11_13" && -f "${repo_root}/scripts/cuda_proof_manifest.txt" ]]; then
                    printf 'scripts/cuda_proof_manifest.txt\0'
                fi
            } | gate_cache_hash_nul_stdin "${repo_root}" "gc_dom_self_v1:${_dgrp}"
        )" || return 1
        dom_self["${_dgrp}"]="${_dh}"
    done
    local self_hash="${_sh_all}"

    (
        cd "${repo_root}"
        [[ -d src ]] && find src -type f -print0
        [[ -d tests ]] && find tests -type f -print0
    ) | LC_ALL=C sort -zu | tr '\0' '\n' > "${layout_list}" || return 1

    local layout_hash=""
    layout_hash="$(sha256sum "${layout_list}")" || return 1
    layout_hash="${layout_hash%% *}"

    (
        cd "${repo_root}"
        [[ -d src ]] && find src -type f \( -name '*.v' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) -print0
        [[ -d kernels/cuda ]] && find kernels/cuda -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) -print0
        [[ -d kernels/include ]] && find kernels/include -type f -name '*.h' -print0
        [[ -d tests/cuda ]] && find tests/cuda -type f \( -name '*.cu' -o -name '*.cuh' \) -print0
        [[ -d scripts ]] && find scripts -maxdepth 1 -type f -name '*.sh' -print0
        [[ -d scripts/gates ]] && find scripts/gates -type f -name '*.sh' -print0
    ) | LC_ALL=C awk '
        BEGIN { RS = "\0"; ORS = "\0" }
        {
            p = $0; bn = p; sub(/^.*\//, "", bn)
            if (bn ~ /^_es_(bundle|vcov_bundle|gpu_bundle)_.*_test\.v$/) next
            if (p != "") print p
        }
    ' | LC_ALL=C sort -zu | (cd "${repo_root}" && xargs -0 -r -P "${h_jobs}" -n 64 sha256sum) | LC_ALL=C sort > "${manifest}" || return 1

    LC_ALL=C awk -v dd="${dom_dir}" -v lh="${layout_hash}" \
        -v sh_all="${dom_self[all]}" -v sh_g1="${dom_self[g1_4_9_11_13]}" \
        -v sh_cu="${dom_self[cuda]}" -v sh_diff="${dom_self[diff]}" \
        -v sh_hyg="${dom_self[hyg]}" -v sh_rt="${dom_self[rt]}" \
        -v sh_g26="${dom_self[g26]}" '
        function emit(k, line) { print line > (dd "/" k ".txt") }
        BEGIN {
            dsh["all"] = sh_all
            dsh["g1_4_9_11_13"] = sh_g1
            dsh["cuda"] = sh_cu
            dsh["diff"] = sh_diff
            dsh["g14"] = sh_hyg; dsh["g15"] = sh_hyg; dsh["g16"] = sh_hyg
            dsh["g21"] = sh_rt; dsh["g22"] = sh_rt; dsh["g24"] = sh_rt
            dsh["srv"] = sh_g26; dsh["g26b"] = sh_g26; dsh["g26c"] = sh_g26
            keys = "all cuda srv diff g24 g21 g22 g14 g15 g16 g26b g26c g1_4_9_11_13"
            n = split(keys, ka, " ")
            for (i = 1; i <= n; i++) {
                printf "KEY:gc_v5:%s:%s\n", ka[i], dsh[ka[i]] > (dd "/" ka[i] ".txt")
            }
            printf "LAYOUT:%s\n", lh > (dd "/all.txt")
            printf "LAYOUT:%s\n", lh > (dd "/g15.txt")
        }
        {
            sp = index($0, "  ")
            if (sp == 0) next
            p = substr($0, sp + 2)
            bn = p; sub(/^.*\//, "", bn)
            emit("all", $0)
            if (index(p, "scripts/") == 1) {
                emit("diff", $0)
            } else if (index(p, "kernels/cuda/") == 1 || index(p, "kernels/include/") == 1) {
                emit("cuda", $0)
                if (p ~ /^kernels\/cuda\/(.*\/)?nemochonk\//) emit("g16", $0)
                if (index(p, "kernels/cuda/") == 1 && bn !~ /_test\.(cu|cuh)$/ && bn !~ /^test_/ && p !~ /\/(tests|third_party|vendor)\//) emit("g14", $0)
            } else if (index(p, "tests/cuda/") == 1) {
                emit("g22", $0)
                if (p ~ /\.cu$/) emit("g15", $0)
                if (p ~ /^tests\/cuda\/(.*\/)?nemochonk\//) emit("g16", $0)
                if (p == "tests/cuda/draft/test_dflash2_e2e_gpu.cu") emit("g1_4_9_11_13", $0)
            } else if (index(p, "src/") == 1) {
                if (p ~ /^src\/server\/.*\.v$/) {
                    emit("srv", $0); emit("g24", $0); emit("g26b", $0)
                }
                if (p ~ /^src\/diffusion\/.*\.v$/) emit("diff", $0)
                if (p ~ /^src\/model\/.*\.v$/) {
                    emit("g21", $0); emit("g24", $0); emit("g1_4_9_11_13", $0)
                }
                if (p ~ /^src\/cognition\/.*\.v$/) emit("g24", $0)
                if (p ~ /^src\/cuda\/.*_gpu_test\.v$/) emit("g1_4_9_11_13", $0)
                if (p ~ /_gpu_test\.v$/) emit("g22", $0)
                if (p ~ /_test\.v$/) emit("g15", $0)
                if (bn !~ /_test\.(cu|cuh|v)$/ && bn !~ /^test_/ && p !~ /\/(tests|third_party|vendor)\//) emit("g14", $0)
                if (p ~ /^src\/tokenizer\/(.*\/)?tekken/ || p ~ /^src\/model\/(.*\/)?nemochonk/) emit("g16", $0)
                if (p == "src/tokenizer/bpe_chat.v" || p == "src/weight_reader/safetensors.v") emit("g26b", $0)
                if (p == "src/scheduler/core/scheduler_step.v" || p == "src/scheduler/core/owner_loop.v" || p == "src/multimodal/vision_media_ext.v") emit("g26c", $0)
                if (p == "src/integration/nemochonk_config_tokenizer_test.v" || p ~ /^src\/.*\/nemochonk_config_tokenizer_test\.v$/) emit("g1_4_9_11_13", $0)
            }
        }
    ' "${manifest}" || return 1

    local h_lines="" h_line digest path_part dname
    h_lines="$(sha256sum "${dom_dir}"/*.txt)" || return 1
    while IFS= read -r h_line || [[ -n "${h_line}" ]]; do
        [[ -n "${h_line}" ]] || continue
        digest="${h_line%% *}"
        path_part="${h_line#*  }"
        dname="${path_part##*/}"
        dname="${dname%.txt}"
        _dom_out["${dname}"]="${digest}"
    done <<< "${h_lines}"
    return 0
}

if [[ -d "${REPO_ROOT}" ]]; then
    if _gc_compute_domain_hashes "${REPO_ROOT}" "${_gc_max_jobs}" "${_par_tmp}" _GC_DOM_HASH; then
        _gc_cache_hash="${_GC_DOM_HASH[all]:-}"
        if [[ -n "${_gc_cache_hash}" ]] && gate_cache_try_hit "${REPO_ROOT}" "gpu_contracts_gate" "${_gc_cache_hash}"; then
            exit 0
        fi
    fi
fi

if [[ -n "${_gc_cache_hash}" ]]; then
    _gc_cap_out="${_par_tmp}/captured.out"
    exec 3>&1
    exec > "${_gc_cap_out}"
fi
echo "=== check_gpu_contracts.sh ==="
echo "Repo: ${REPO_ROOT}"

_gc_nc_files=()
_gc_nc_arg=""
_gc_nc_tmp=""
if [[ -f "${REPO_ROOT}/src/model/nemochonk.v" ]]; then
    _gc_nc_files=("${REPO_ROOT}/src/model/nemochonk.v")
    _gc_nc_arg="${REPO_ROOT}/src/model/nemochonk.v"
elif [[ -d "${REPO_ROOT}/src/model" ]]; then
    _gc_nc_list="$(find "${REPO_ROOT}/src/model" -type f -name 'nemochonk_*.v' ! -name '*_test.v' | LC_ALL=C sort)"
    while IFS= read -r _f; do
        [[ -f "${_f}" ]] || continue
        _gc_nc_files+=("${_f}")
    done <<< "${_gc_nc_list}"
    if [[ "${#_gc_nc_files[@]}" -gt 0 ]]; then
        _gc_nc_tmp="${_par_tmp}/nemochonk_joined.v"
        cat "${_gc_nc_files[@]}" > "${_gc_nc_tmp}"
        _gc_nc_arg="${_gc_nc_tmp}"
    fi
fi
_gc_drafter="${REPO_ROOT}/src/model/dflash/dflash_drafter.v"
_gc_cu_test="${REPO_ROOT}/tests/cuda/draft/test_dflash2_e2e_gpu.cu"
_gc_nc_cfg_test="${REPO_ROOT}/src/integration/nemochonk_config_tokenizer_test.v"
_gc_kdir="${REPO_ROOT}/kernels/cuda"

_gc_run_cached() {
    local dkey="$1" dhash="$2"
    shift 2
    if [[ -n "${dkey}" && -n "${dhash}" ]] && gate_cache_try_hit "${REPO_ROOT}" "${dkey}" "${dhash}" >/dev/null; then
        return 0
    fi
    "$@"
    local grc=$?
    if [[ "${grc}" -eq 0 && -n "${dkey}" && -n "${dhash}" ]]; then
        gate_cache_store "${REPO_ROOT}" "${dkey}" "${dhash}" ""
    fi
    return "${grc}"
}

_gc_task_g1_13() {
    local fails=0
    if check_gate_1_dtype_isolation "${_gc_drafter}"; then
        echo "  [PASS] Gate 1: BF16/FP16 FFI dtype isolation"
    else
        fails=$((fails + 1))
    fi
    if check_gate_2_weight_binding "${_gc_drafter}"; then
        echo "  [PASS] Gate 2: Checkpoint weight-binding completeness"
    else
        fails=$((fails + 1))
    fi
    if check_gate_3_buffer_invariants "${_gc_drafter}"; then
        echo "  [PASS] Gate 3: Buffer-capacity & bidirectional conv size invariants"
    else
        fails=$((fails + 1))
    fi
    if check_gate_4_e2e_gpu_proof "${_gc_cu_test}"; then
        echo "  [PASS] Gate 4: End-to-end GPU proof existence & reference check"
    else
        fails=$((fails + 1))
    fi
    if check_gate_9_model_cuda_gpu_test_coverage "${REPO_ROOT}"; then
        echo "  [PASS] Gate 9: 100% GPU test coverage of model-invoked CUDA kernels"
    else
        fails=$((fails + 1))
    fi
    local rc11=0 ncf
    if [[ "${#_gc_nc_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 11: missing src/model/nemochonk.v or src/model/nemochonk_*.v" >&2
        rc11=1
    else
        for ncf in "${_gc_nc_files[@]}"; do
            check_gate_11_no_silent_cuda_swallow "${ncf}" || rc11=1
        done
    fi
    if [[ "${rc11}" -eq 0 ]]; then
        echo "  [PASS] Gate 11: No silent CUDA/linear_proj error swallowing"
    else
        fails=$((fails + 1))
    fi
    if check_gate_12_no_silent_nil_noop_and_weight_validation "${_gc_nc_arg}"; then
        echo "  [PASS] Gate 12: No silent nil no-op & weight validation"
    else
        fails=$((fails + 1))
    fi
    if check_gate_13_real_config_and_output_consumption "${_gc_nc_arg}" "${_gc_nc_cfg_test}"; then
        echo "  [PASS] Gate 13: Real config assertions & idx_topk_buf consumption"
    else
        fails=$((fails + 1))
    fi
    return "${fails}"
}

_gc_task_g1_13_cached() {
    local dhash="${_GC_DOM_HASH[g1_4_9_11_13]:-}"
    if [[ -n "${dhash}" ]] && gate_cache_try_hit "${REPO_ROOT}" "gc_dom_g1_13_v5" "${dhash}"; then
        return 0
    fi
    local out_f="${_par_tmp}/g1_13.cap"
    local rc=0
    _gc_task_g1_13 > "${out_f}" || rc=$?
    cat "${out_f}"
    if [[ "${rc}" -eq 0 && -n "${dhash}" ]]; then
        gate_cache_store "${REPO_ROOT}" "gc_dom_g1_13_v5" "${dhash}" "${out_f}"
    fi
    return "${rc}"
}

# Ordered heaviest-first so bounded wait -n pool finishes with minimal tail latency.
_gc_active=0
_gc_spawn_slot() {
    local tid="$1"
    shift
    if (( _gc_max_jobs <= 1 )); then
        set +e
        ESV_MAX_TOTAL_JOBS=1 "$@" >"${_par_tmp}/${tid}.out" 2>"${_par_tmp}/${tid}.err"
        printf '%d\n' "$?" >"${_par_tmp}/${tid}.rc"
        set -e
        return 0
    fi
    while (( _gc_active >= _gc_max_jobs )); do
        set +e
        wait -n
        set -e
        _gc_active=$((_gc_active - 1))
    done
    (
        set +e
        ESV_MAX_TOTAL_JOBS=1 "$@" >"${_par_tmp}/${tid}.out" 2>"${_par_tmp}/${tid}.err"
        printf '%d\n' "$?" >"${_par_tmp}/${tid}.rc"
        exit 0
    ) &
    _gc_active=$((_gc_active + 1))
}

_gc_cu_h="${_GC_DOM_HASH[cuda]:-}"
_gc_spawn_slot g16    _gc_run_cached "gc_dom_g16_v5"      "${_GC_DOM_HASH[g16]:-}"  check_gate_16_fullstack_proofs_and_monolith_ratchet "${REPO_ROOT}"
_gc_spawn_slot g25    _gc_run_cached "gc_dom_diff_g25_v5" "${_GC_DOM_HASH[diff]:-}" check_gate_25_diffusion_parity "${REPO_ROOT}"
_gc_spawn_slot g1_13  _gc_task_g1_13_cached
_gc_spawn_slot g14    _gc_run_cached "gc_dom_g14_v5"      "${_GC_DOM_HASH[g14]:-}"  check_gate_14_zero_stubs "${REPO_ROOT}"
_gc_spawn_slot g26a   _gc_run_cached "gc_dom_cu_g26a_v5"  "${_gc_cu_h}"             check_gate_26a_cuda_isa_and_safety "${REPO_ROOT}"
_gc_spawn_slot g26d_c _gc_run_cached "gc_dom_cu_g26d_v5"  "${_gc_cu_h}"             _gc_scan_26d_cuda_part "${REPO_ROOT}" 0
_gc_spawn_slot g26d_s _gc_run_cached "gc_dom_srv_g26d_v5" "${_GC_DOM_HASH[srv]:-}"  _gc_scan_26d_srv_part "${REPO_ROOT}"
_gc_spawn_slot g5     _gc_run_cached "gc_dom_cu_g5_v5"    "${_gc_cu_h}"             check_gate_5_pdl_wait_completeness "${_gc_kdir}"
_gc_spawn_slot g6     _gc_run_cached "gc_dom_cu_g6_v5"    "${_gc_cu_h}"             check_gate_6_pdl_trigger_safety "${_gc_kdir}"
_gc_spawn_slot g7     _gc_run_cached "gc_dom_cu_g7_v5"    "${_gc_cu_h}"             check_gate_7_pdl_mutable_ldg "${_gc_kdir}"
_gc_spawn_slot g8     _gc_run_cached "gc_dom_cu_g8_v5"    "${_gc_cu_h}"             check_gate_8_zero_dead_global_kernels "${_gc_kdir}"
_gc_spawn_slot g10    _gc_run_cached "gc_dom_cu_g10_v5"   "${_gc_cu_h}"             check_gate_10_zero_dead_device_helpers "${_gc_kdir}"
_gc_spawn_slot g15    _gc_run_cached "gc_dom_g15_v5"      "${_GC_DOM_HASH[g15]:-}"  check_gate_15_repo_layout_naming_docblocks "${REPO_ROOT}"
_gc_spawn_slot g17    _gc_run_cached "gc_dom_cu_g17_v5"   "${_gc_cu_h}"             check_gate_17_stream_isolated_device_globals "${REPO_ROOT}"
_gc_spawn_slot g18    _gc_run_cached "gc_dom_cu_g18_v5"   "${_gc_cu_h}"             check_gate_18_gpu_fence_before_gpu_atomic "${REPO_ROOT}"
_gc_spawn_slot g19    check_gate_19_makefile_parallel_atomic "${REPO_ROOT}"
_gc_spawn_slot g20    _gc_run_cached "gc_dom_cu_g20_v5"   "${_gc_cu_h}"             check_gate_20_cuda_scratch_graph_retire "${REPO_ROOT}"
_gc_spawn_slot g21    _gc_run_cached "gc_dom_g21_v5"      "${_GC_DOM_HASH[g21]:-}"  check_gate_21_v_free_device_graph_invalidate "${REPO_ROOT}"
_gc_spawn_slot g22    _gc_run_cached "gc_dom_g22_v5"      "${_GC_DOM_HASH[g22]:-}"  check_gate_22_independent_oracle "${REPO_ROOT}"
_gc_spawn_slot g23    _gc_run_cached "gc_dom_cu_g23_v5"   "${_gc_cu_h}"             check_gate_23_host_static_handle_desc_guard "${REPO_ROOT}"
_gc_spawn_slot g24    _gc_run_cached "gc_dom_g24_v5"      "${_GC_DOM_HASH[g24]:-}"  check_gate_24_no_swallows_and_think_dialect "${REPO_ROOT}"
_gc_spawn_slot g26b   _gc_run_cached "gc_dom_g26b_v5"     "${_GC_DOM_HASH[g26b]:-}" check_gate_26b_security_and_parsers "${REPO_ROOT}"
_gc_spawn_slot g26c   _gc_run_cached "gc_dom_g26c_v5"     "${_GC_DOM_HASH[g26c]:-}" check_gate_26c_no_synthetic_fallback_or_stubs "${REPO_ROOT}"
wait

total_rc=0
_emit_task() {
    local tid="$1" pass_msg="$2"
    [[ -s "${_par_tmp}/${tid}.out" ]] && cat "${_par_tmp}/${tid}.out"
    [[ -s "${_par_tmp}/${tid}.err" ]] && cat "${_par_tmp}/${tid}.err" >&2
    local trc
    trc="$(cat "${_par_tmp}/${tid}.rc" 2>/dev/null || echo 1)"
    if [[ "${trc}" -eq 0 ]]; then
        [[ -n "${pass_msg}" ]] && echo "${pass_msg}"
        return 0
    fi
    return 1
}

_g1_13_rc=0
if ! _emit_task g1_13 ""; then _g1_13_rc=1; total_rc=1; fi
# Keep canonical 1..26 output ordering (Gates 1,2,3,4,9,11,12,13 printed from g1_13).
_emit_task g5  "  [PASS] Gate 5: Static PDL wait completeness" || total_rc=1
_emit_task g6  "  [PASS] Gate 6: Static PDL trigger safety" || total_rc=1
_emit_task g7  "  [PASS] Gate 7: Static PDL mutable-buffer __ldg() coherency" || total_rc=1
_emit_task g8  "  [PASS] Gate 8: Zero dead __global__ CUDA kernels" || total_rc=1
_emit_task g10 "  [PASS] Gate 10: Zero dead __device__ CUDA helpers" || total_rc=1
_emit_task g14 "  [PASS] Gate 14: Zero stub/placeholder markers in production source" || total_rc=1
_emit_task g15 "  [PASS] Gate 15: Repository layout, domain naming & header docblocks" || total_rc=1
_emit_task g16 "  [PASS] Gate 16: Full-stack proofs & zero-new-monolith ratchet (<= 1500 LOC)" || total_rc=1
_emit_task g17 "  [PASS] Gate 17: Whole-repo multi-stream CUDA __device__ globals & ws_ptrs isolation" || total_rc=1
_emit_task g18 "  [PASS] Gate 18: Whole-repo GPU-scope __threadfence() before GPU-scope atomics" || total_rc=1
_emit_task g19 "  [PASS] Gate 19: Parallel/atomic/zero-bypass Makefile (MAKEFLAGS -j, xargs -P, .tmp+mv)" || total_rc=1
_emit_task g20 "  [PASS] Gate 20: Whole-repo resizable CUDA scratch pins & retires graph-captured pointers" || total_rc=1
_emit_task g21 "  [PASS] Gate 21: Whole-repo V cuda.free_device() guarded by graph invalidation" || total_rc=1
_emit_task g22 "  [PASS] Gate 22: Independent oracle & anti-circular-test guard" || total_rc=1
_emit_task g23 "  [PASS] Gate 23: Host static per-device CUDA/cuBLAS handle/desc/plan cache guard" || total_rc=1
_emit_task g24 "  [PASS] Gate 24: Zero silent swallows & canonical [THINK]/<think> dialect guard" || total_rc=1
_emit_task g25 "" || total_rc=1

_g26_rc=0
for _tid in g26a g26b g26c g26d_c g26d_s; do
    _emit_task "${_tid}" "" || _g26_rc=1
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
