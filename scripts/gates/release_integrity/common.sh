# Scope: Shared helpers, usage text, temp cleanup, and gate runner for GPU contracts.
# Sourced by scripts/check_gpu_contracts.sh (do not execute directly).
# Invariants: registers temp artifacts for EXIT cleanup; runs all 16 gates without early abort.

ES_GATES_TMP_PATHS=()

es_gates_register_tmp() {
    local path="$1"
    if [[ -n "${path}" ]]; then
        ES_GATES_TMP_PATHS+=("${path}")
    fi
}

es_gates_cleanup_tmp() {
    local p
    for p in "${ES_GATES_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
}

es_gates_print_usage() {
            cat <<'EOF'
Usage: check_gpu_contracts.sh [--self-test]

Static GPU contract gates for Engine-Synthesis-V DFlash2 drafter:
  Gate 1: BF16/FP16 FFI dtype isolation in src/model/dflash/dflash_drafter.v
          (forbids cuda.swiglu_f16, cuda.residual_add_f16, cuda.embed_lookup_f16,
           cuda.gemv_dense(..., 0, ...), and cuda.rmsnorm_f16 without unit_offset=2).
  Gate 2: Checkpoint weight-binding completeness
          (validate_manifest_bindings in load_gpu_weights; attn_conv_base_w /
           attn_conv_proj_w / mlp_conv_base_w / mlp_conv_proj_w bound & run in
           run_backbone_gpu).
  Gate 3: Buffer-capacity & bidirectional conv size invariants
          (tap_cap_rows clamping in capture_target_tap & append_context_kv;
           conv_dyn_buf allocation includes * 2 * 2 or dflash_conv_dyn_dim).
  Gate 4: End-to-end GPU proof existence & reference check
          (tests/cuda/draft/test_dflash2_e2e_gpu.cu exists and verifies rel_l2,
           es_dflash2_embed_block_bf16, es_dflash2_swiglu_bf16,
           es_dflash2_residual_add_bf16, and canary OOB check).
  Gate 5: Static PDL wait completeness
          (every launch_kernel_pdl() call in kernels/cuda/**/*.cu whose
           __global__ void <kernel_name> is defined in the same file must
           contain es_pdl_wait or cudaGridDependencySynchronize in its body).
  Gate 6: Static PDL trigger safety
          (every raw cudaTriggerProgrammaticLaunchCompletion() in kernels/cuda/
           outside es_pdl.cuh must be thread-0/lane-0 guarded and preceded by
           __syncthreads() unless in an early-return; no PDL trigger may be
           followed by post-trigger statements in the same block).
  Gate 14: Zero stub/placeholder markers in production source
           (kernels/cuda/ and src/, excluding tests/third_party/vendor: forbids
           TODO, FIXME, HACK, STUB, NotImplementedException, not implemented,
           and unimplemented in executable code; asserts files_scanned > 0).
  Gate 15: Repository layout, domain naming & header docblocks
           (bans *wave[0-9]*, *wave_nc*, *wave_e[0-9]*, *proof_audit*,
           *_audit_proofs*, *_full_coverage*, test_hotpath_*_coverage* under
           src/ and tests/; bans loose test_*.cu / *.cuh at tests/cuda/ root;
           requires all tests/cuda/*.cu files inside approved domain folders;
           requires // or /* header docblock within top 5 lines of 100% of
           tests/cuda/**/*.cu and src/cuda/ffi_*_gpu_test.v; empty-scan guard).
  Gate 16: Full-stack proofs & zero-new-monolith ratchet (> 1500 LOC)
           (requires src/tokenizer/tekken_encode_test.v wired in Makefile
           V_TEST_SRCS covering hex, ordinary words, and allow_special;
           requires src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v wired in
           Makefile test-model-gpu covering pending_mtp, hole-jump, and
           fallback replay; forbids > 1500 LOC in kernels/cuda/nemochonk/*,
           src/model/nemochonk*, src/tokenizer/tekken*, tests/cuda/nemochonk/*).
  Gate 25: Diffusion GPU pipeline anti-fabrication & GPU-vs-CPU parity
           (25a forbids synthetic weight fabricators, dummy seq_len/num_heads
           shortcuts, single-layer role-picking helpers, and synthetic fallback
           comments in non-test src/diffusion/gpu_*.v; 25b requires executable
           rel_l2/max_abs + assert parity tests for all 8 architectures, both
           VAEs, both text encoders, and controlnet).

Options:
  --self-test   Run positive-control + sabotaged negative-control proofs in a temp dir.
EOF
}

# Extract a top-level V function body (non-comment code with inline comments stripped)
extract_v_fn_body() {
    local file="$1"
    local fn_name="$2"
    local line stripped nr=0 in_fn=0
    local pat="^(pub[[:space:]]+)?fn[[:space:]]+(\\([^)]*\\)[[:space:]]+)?${fn_name}\\("
    while IFS= read -r line || [[ -n "${line}" ]]; do
        nr=$((nr + 1))
        line="${line%$'\r'}"
        if [[ "${line}" =~ ${pat} ]]; then
            in_fn=1
        fi
        if (( in_fn )); then
            stripped="${line%%//*}"
            if [[ ! "${stripped}" =~ ^[[:space:]]*$ ]]; then
                printf '%d:%s\n' "${nr}" "${stripped}"
            fi
            if [[ "${line}" == "}"* ]]; then
                in_fn=0
            fi
        fi
    done < "${file}"
}

run_all_gates() {
    local root="$1"
    local drafter="${root}/src/model/dflash/dflash_drafter.v"
    local nemochonk="${root}/src/model/nemochonk.v"
    local nc_files=()
    local nc_tmp=""
    if [[ -f "${nemochonk}" ]]; then
        nc_files=("${nemochonk}")
    elif [[ -d "${root}/src/model" ]]; then
        local _nc_raw="" _nc_list="" _f=""
        if ! _nc_raw="$(find "${root}/src/model" -type f -name 'nemochonk_*.v' ! -name '*_test.v')"; then
            echo "  [FAIL] Gate 11: failed to scan ${root}/src/model for nemochonk_*.v" >&2
            return 1
        fi
        if [[ -n "${_nc_raw}" ]]; then
            if ! _nc_list="$(printf '%s\n' "${_nc_raw}" | LC_ALL=C sort)"; then
                echo "  [FAIL] Gate 11: failed to sort nemochonk_*.v list" >&2
                return 1
            fi
            while IFS= read -r _f; do
                [[ -f "${_f}" ]] || continue
                nc_files+=("${_f}")
            done <<< "${_nc_list}"
        fi
        if [[ "${#nc_files[@]}" -gt 0 ]]; then
            nc_tmp="$(mktemp)"
            es_gates_register_tmp "${nc_tmp}"
            cat "${nc_files[@]}" > "${nc_tmp}"
            nemochonk="${nc_tmp}"
        fi
    fi
    local nc_cfg_test="${root}/src/integration/nemochonk_config_tokenizer_test.v"
    local cu_test="${root}/tests/cuda/draft/test_dflash2_e2e_gpu.cu"
    local kernels_dir="${root}/kernels/cuda"
    local fails=0

    if check_gate_1_dtype_isolation "${drafter}"; then
        echo "  [PASS] Gate 1: BF16/FP16 FFI dtype isolation"
    else
        fails=$((fails + 1))
    fi

    if check_gate_2_weight_binding "${drafter}"; then
        echo "  [PASS] Gate 2: Checkpoint weight-binding completeness"
    else
        fails=$((fails + 1))
    fi

    if check_gate_3_buffer_invariants "${drafter}"; then
        echo "  [PASS] Gate 3: Buffer-capacity & bidirectional conv size invariants"
    else
        fails=$((fails + 1))
    fi

    if check_gate_4_e2e_gpu_proof "${cu_test}"; then
        echo "  [PASS] Gate 4: End-to-end GPU proof existence & reference check"
    else
        fails=$((fails + 1))
    fi

    if check_gate_5_pdl_wait_completeness "${kernels_dir}"; then
        echo "  [PASS] Gate 5: Static PDL wait completeness"
    else
        fails=$((fails + 1))
    fi

    if check_gate_6_pdl_trigger_safety "${kernels_dir}"; then
        echo "  [PASS] Gate 6: Static PDL trigger safety"
    else
        fails=$((fails + 1))
    fi

    if check_gate_7_pdl_mutable_ldg "${kernels_dir}"; then
        echo "  [PASS] Gate 7: Static PDL mutable-buffer __ldg() coherency"
    else
        fails=$((fails + 1))
    fi

    if check_gate_8_zero_dead_global_kernels "${kernels_dir}"; then
        echo "  [PASS] Gate 8: Zero dead __global__ CUDA kernels"
    else
        fails=$((fails + 1))
    fi

    if check_gate_9_model_cuda_gpu_test_coverage "${root}"; then
        echo "  [PASS] Gate 9: 100% GPU test coverage of model-invoked CUDA kernels"
    else
        fails=$((fails + 1))
    fi

    if check_gate_10_zero_dead_device_helpers "${kernels_dir}"; then
        echo "  [PASS] Gate 10: Zero dead __device__ CUDA helpers"
    else
        fails=$((fails + 1))
    fi

    local g11_rc=0
    if [[ "${#nc_files[@]}" -eq 0 ]]; then
        echo "  [FAIL] Gate 11: missing src/model/nemochonk.v or src/model/nemochonk_*.v" >&2
        g11_rc=1
    else
        local ncf
        for ncf in "${nc_files[@]}"; do
            if ! check_gate_11_no_silent_cuda_swallow "${ncf}"; then
                g11_rc=1
            fi
        done
    fi
    if [[ "${g11_rc}" -eq 0 ]]; then
        echo "  [PASS] Gate 11: No silent CUDA/linear_proj error swallowing"
    else
        fails=$((fails + 1))
    fi

    if check_gate_12_no_silent_nil_noop_and_weight_validation "${nemochonk}"; then
        echo "  [PASS] Gate 12: No silent nil no-op & weight validation"
    else
        fails=$((fails + 1))
    fi

    if check_gate_13_real_config_and_output_consumption "${nemochonk}" "${nc_cfg_test}"; then
        echo "  [PASS] Gate 13: Real config assertions & idx_topk_buf consumption"
    else
        fails=$((fails + 1))
    fi

    if [[ -n "${nc_tmp}" && -f "${nc_tmp}" ]]; then
        rm -f "${nc_tmp}"
    fi

    if check_gate_14_zero_stubs "${root}"; then
        echo "  [PASS] Gate 14: Zero stub/placeholder markers in production source"
    else
        fails=$((fails + 1))
    fi

    if check_gate_15_repo_layout_naming_docblocks "${root}"; then
        echo "  [PASS] Gate 15: Repository layout, domain naming & header docblocks"
    else
        fails=$((fails + 1))
    fi

    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${root}"; then
        echo "  [PASS] Gate 16: Full-stack proofs & zero-new-monolith ratchet (<= 1500 LOC)"
    else
        fails=$((fails + 1))
    fi

    return "${fails}"
}
