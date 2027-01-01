# Scope: Positive-control and sabotage negative-control proofs for GPU contract Gates 1-16 and 25.
# Runs inside an isolated temporary directory registered with es_gates_register_tmp.
# Sourced by scripts/check_gpu_contracts.sh.

run_self_test() {
    TMP_DIR="$(mktemp -d)"
    es_gates_register_tmp "${TMP_DIR}"

    # Build clean positive-control fixture in temp dir
    GREEN_ROOT="${TMP_DIR}/green"
    mkdir -p "${GREEN_ROOT}/src/model" "${GREEN_ROOT}/src/model/dflash" "${GREEN_ROOT}/src/model/nemochonk" "${GREEN_ROOT}/src/cuda" "${GREEN_ROOT}/tests/cuda/draft" "${GREEN_ROOT}/kernels/cuda/test"
    cat > "${GREEN_ROOT}/src/cuda/fixture_gpu_test.v" <<'EOF'
// Scope: Positive-control GPU fixture for contract self-test.
module cuda
fn test_gpu_fixture() {
	_ = rmsnorm_f16()
	_ = gemv_dense()
	_ = dflash2_dynamic_conv_bf16()
	_ = dflash2_swiglu_bf16()
	_ = dflash2_residual_add_bf16()
	_ = nc_dsa_indexer_topk_f16()
	_ = nc_dsa_sparse_attn()
}
EOF
    cat > "${GREEN_ROOT}/src/model/dflash/dflash_drafter.v" <<'EOF'
module model
pub fn (mut d DFlashDrafter) load_gpu_weights(dry_run bool) ! {
	d.bind_layer_weights()
	d.validate_manifest_bindings()!
}
fn (mut d DFlashDrafter) bind_layer_weights() {
	_ = DFlashLayerWeights{
		attn_conv_base_w: d.lookup_weight(['a'])
		attn_conv_proj_w: d.lookup_weight(['b'])
		mlp_conv_base_w:  d.lookup_weight(['c'])
		mlp_conv_proj_w:  d.lookup_weight(['d'])
	}
}
pub fn (mut d DFlashDrafter) ensure_runtime_buffers(max_slots int, max_bsz int) ! {
	d.conv_dyn_buf = cuda.malloc_device(tot_rows * conv_groups * conv_k * 2 * 2)!
	d.tap_cap_rows = int(tot_rows)
}
pub fn (mut d DFlashDrafter) capture_target_tap() !bool {
	cap := if d.tap_cap_rows > 0 { d.tap_cap_rows } else { 64 }
	_ = cap
	return true
}
pub fn (mut d DFlashDrafter) append_context_kv() ! {
	cap := if d.tap_cap_rows > 0 { d.tap_cap_rows } else { 64 }
	_ = cap
}
fn (mut d DFlashDrafter) run_backbone_gpu(bsz int, lm_head_w voidptr, stream cuda.Stream) ! {
	_ = cuda.rmsnorm_f16(d.x_buf, d.norm_w, unsafe { nil }, d.x_norm_buf, 8, 2048, 1e-6, 0, 2, stream)
	_ = cuda.gemv_dense(d.x_norm_buf, lw.attn_conv_proj_w, d.conv_dyn_buf, 8, 2048, 512, 1, stream)
	_ = cuda.dflash2_dynamic_conv_bf16(d.x_norm_buf, lw.attn_conv_base_w, d.conv_dyn_buf, d.conv_out_buf, bsz, 8, 2048, 16, 2, stream)
	_ = cuda.gemv_dense(d.x_norm_buf, lw.mlp_conv_proj_w, d.conv_dyn_buf, 8, 2048, 512, 1, stream)
	_ = cuda.dflash2_dynamic_conv_bf16(d.x_norm_buf, lw.mlp_conv_base_w, d.conv_dyn_buf, d.conv_out_buf, bsz, 8, 2048, 16, 2, stream)
	_ = cuda.dflash2_swiglu_bf16(d.mlp_gate_buf, d.mlp_up_buf, d.mlp_gate_buf, 8, 6144, stream)
	_ = cuda.dflash2_residual_add_bf16(d.x_buf, d.mlp_out_buf, d.x_buf, 8, 2048, stream)
}
EOF
    cat > "${GREEN_ROOT}/tests/cuda/draft/test_dflash2_e2e_gpu.cu" <<'EOF'
// Scope: Fixture end-to-end DFlash2 GPU contract proof.
// Invariants: rel_l2 bound and OOB canary check.
int main() {
    float rel_l2 = 0.0f;
    es_dflash2_embed_block_bf16();
    es_dflash2_swiglu_bf16();
    es_dflash2_residual_add_bf16();
    uint32_t canary_guard = 0xDEADBEEFu;
    return (rel_l2 < 1e-2f && canary_guard == 0xDEADBEEFu) ? 0 : 1;
}
EOF
    cat > "${GREEN_ROOT}/kernels/cuda/test/pdl_clean.cu" <<'EOF'
__global__ void clean_pdl_kernel(float* x) {
    es_pdl_wait();
    x[threadIdx.x] = 1.0f;
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
}
void launch_clean(float* x, cudaStream_t stream) {
    es_internal::launch_kernel_pdl(
        clean_pdl_kernel,
        dim3(1), dim3(32), 0, stream, x);
}
EOF
    cat > "${GREEN_ROOT}/src/model/nemochonk.v" <<'EOF'
module model
fn nc_linear_proj(x voidptr, lin LinearTensor, y voidptr, stream cuda.Stream) int {
	if lin.w == unsafe { nil } {
		return -1
	}
	return 0
}
fn (m &Qwen4ExpModel) validate_nemochonk_weights() ! {
}
fn (mut m Qwen4ExpModel) load_nemochonk_weights(dry_run bool) !int {
	m.validate_nemochonk_weights()!
	return 0
}
fn (mut m Qwen4ExpModel) run_dsa_layer(stream cuda.Stream) int {
	rc1 := cuda.nc_dsa_indexer_topk_f16(m.nc.idx_w_buf, m.nc.idx_topk_buf, stream)
	if rc1 != 0 {
		return rc1
	}
	rc2 := cuda.nc_dsa_sparse_attn(m.nc.q_buf, m.nc.idx_topk_buf, m.nc.attn_out_buf, stream)
	if rc2 != 0 {
		return rc2
	}
	return 0
}
EOF
    mkdir -p "${GREEN_ROOT}/src/integration"
    cat > "${GREEN_ROOT}/src/integration/nemochonk_config_tokenizer_test.v" <<'EOF'
// Scope: Positive-control NemoChonk config test fixture.
module integration
fn test_nemochonk_config() {
	assert cfg.mistral5_params.enabled
	assert cfg.int8_w32
}
EOF
    mkdir -p "${GREEN_ROOT}/src/tokenizer"
    cat > "${GREEN_ROOT}/Makefile" <<'EOF'
V_TEST_SRCS := \
	src/tokenizer/tekken_encode_test.v
test-model-gpu: bin/libes_kernels.so
	$(V) test src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v
EOF
    cat > "${GREEN_ROOT}/src/tokenizer/tekken_encode_test.v" <<'EOF'
// Scope: Positive-control Tekken differential test fixture.
module tokenizer
fn test_tekken_fixture(tok TekkenTokenizer) {
	assert pretokenize_tekken('0x04a7780b', tekken_v15_pattern) == ['0', 'x', '04', 'a', '7',
		'780', 'b']
	assert pretokenize_tekken('hello verbatim string', tekken_v15_pattern) == ['hello',
		' verbatim', ' string']
	ids := tok.encode_segments([
		EncodeSegment{
			text:          'hello'
			allow_special: false
		},
	]) or { panic(err) }
	assert ids.len == 1 && ids[0] == u32(1000)
}
EOF
    cat > "${GREEN_ROOT}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" <<'EOF'
// Scope: Positive-control NemoChonk MTP lifecycle GPU test fixture.
module model
fn test_mtp_lifecycle_fixture(mut mdl Qwen4ExpModel) {
	commit_nemochonk_verify_slot(mut mdl, 0, 3, 4) or { panic(err) }
	assert mdl.nc.mtp_dsa_kv_lens[0] == 6
	assert mdl.nc.pending_mtp_valid[0]
	assert mdl.nc.pending_mtp_pos[0] == 6
	restore_nemochonk_slot(mut mdl, 0) or { panic(err) }
	assert !mdl.nc.pending_mtp_valid[0]
	drafts := mdl.propose_nemochonk_mtp_draft(u32(1), 2, 0) or { panic(err) }
	keep_end := 3
	// hole-jump guard and fallback replay
	commit_nemochonk_verify_slot(mut mdl, 0, keep_end, 8) or { panic(err) }
	assert mdl.nc.mtp_dsa_kv_lens[0] == 8 - 1
	assert mdl.nc.pending_mtp_valid[0]
}
EOF

    if ! run_all_gates "${GREEN_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: positive-control fixture failed unexpectedly" >&2
        run_all_gates "${GREEN_ROOT}" || true
        exit 1
    fi

    # Copy relevant repo file (if present) or clean fixture into sabotage roots
    SRC_DRAFTER="${REPO_ROOT}/src/model/dflash/dflash_drafter.v"
    BASE_DRAFTER="${GREEN_ROOT}/src/model/dflash/dflash_drafter.v"
    if [[ -f "${SRC_DRAFTER}" ]]; then
        cp "${SRC_DRAFTER}" "${TMP_DIR}/repo_dflash_drafter.v"
    else
        cp "${BASE_DRAFTER}" "${TMP_DIR}/repo_dflash_drafter.v"
    fi

    # Sabotage 1: inject cuda.swiglu_f16 into dflash_drafter.v -> Gate 1 must trip RED
    SAB1="${TMP_DIR}/sab1_dflash_drafter.v"
    cp "${TMP_DIR}/repo_dflash_drafter.v" "${SAB1}"
    printf '\nfn _sabotage_fp16() { _ = cuda.swiglu_f16(a, b, c, 1, 1, stream) }\n' >> "${SAB1}"
    if check_gate_1_dtype_isolation "${SAB1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 1 (cuda.swiglu_f16 injection) did not trip Gate 1 RED" >&2
        exit 1
    fi

    # Sabotage 2: strip validate_manifest_bindings from dflash_drafter.v -> Gate 2 must trip RED
    SAB2="${TMP_DIR}/sab2_dflash_drafter.v"
    src_grep_rc=0
    grep -v 'validate_manifest_bindings' "${TMP_DIR}/repo_dflash_drafter.v" > "${SAB2}" || src_grep_rc=$?
    if [[ "${src_grep_rc}" -ge 2 ]]; then
        echo "SELF-TEST FAIL: grep error rc=${src_grep_rc} building SAB2" >&2
        exit 1
    fi
    if check_gate_2_weight_binding "${SAB2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 2 (strip validate_manifest_bindings) did not trip Gate 2 RED" >&2
        exit 1
    fi

    # Sabotage 3: strip tap_cap_rows from dflash_drafter.v -> Gate 3 must trip RED
    SAB3="${TMP_DIR}/sab3_dflash_drafter.v"
    src_grep_rc=0
    grep -v 'tap_cap_rows' "${TMP_DIR}/repo_dflash_drafter.v" > "${SAB3}" || src_grep_rc=$?
    if [[ "${src_grep_rc}" -ge 2 ]]; then
        echo "SELF-TEST FAIL: grep error rc=${src_grep_rc} building SAB3" >&2
        exit 1
    fi
    if check_gate_3_buffer_invariants "${SAB3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 3 (strip tap_cap_rows) did not trip Gate 3 RED" >&2
        exit 1
    fi

    # Sabotage 4: PDL-launched kernel missing es_pdl_wait / cudaGridDependencySynchronize -> Gate 5 must trip RED
    SAB4_DIR="${TMP_DIR}/sab4_kernels"
    mkdir -p "${SAB4_DIR}"
    cat > "${SAB4_DIR}/pdl_missing_wait.cu" <<'EOF'
__global__ void unguarded_pdl_kernel(float* x) {
    x[0] = 1.0f;
}
void launch_unguarded(float* x, cudaStream_t stream) {
    es_internal::launch_kernel_pdl(unguarded_pdl_kernel, dim3(1), dim3(32), 0, stream, x);
}
EOF
    if check_gate_5_pdl_wait_completeness "${SAB4_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 4 (PDL kernel missing wait) did not trip Gate 5 RED" >&2
        exit 1
    fi

    # Sabotage 5: unguarded PDL trigger without __syncthreads() AND post-trigger store -> Gate 6 must trip RED
    SAB5A_DIR="${TMP_DIR}/sab5a_kernels"
    mkdir -p "${SAB5A_DIR}"
    cat > "${SAB5A_DIR}/pdl_unguarded_trigger.cu" <<'EOF'
__global__ void bad_trigger_kernel(float* x) {
    x[threadIdx.x] = 1.0f;
    cudaTriggerProgrammaticLaunchCompletion();
}
EOF
    if check_gate_6_pdl_trigger_safety "${SAB5A_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 5a (unguarded PDL trigger without __syncthreads) did not trip Gate 6 RED" >&2
        exit 1
    fi

    SAB5B_DIR="${TMP_DIR}/sab5b_kernels"
    mkdir -p "${SAB5B_DIR}"
    cat > "${SAB5B_DIR}/pdl_post_trigger_store.cu" <<'EOF'
__global__ void premature_trigger_kernel(float* x) {
    es_internal::es_pdl_trigger();
    x[threadIdx.x] = 2.0f;
}
EOF
    if check_gate_6_pdl_trigger_safety "${SAB5B_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 5b (post-trigger global store) did not trip Gate 6 RED" >&2
        exit 1
    fi

    # Sabotage 6: non-coherent __ldg() on mutable activation pointer h4 in PDL file -> Gate 7 must trip RED
    SAB6_DIR="${TMP_DIR}/sab6_kernels"
    mkdir -p "${SAB6_DIR}"
    cat > "${SAB6_DIR}/pdl_mutable_ldg.cu" <<'EOF'
__global__ void bad_ldg_kernel(const uint4* h4, float* out) {
    es_internal::es_pdl_wait();
    uint4 hv = __ldg(h4 + threadIdx.x);
    out[threadIdx.x] = (float)hv.x;
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}
void launch_bad_ldg(const uint4* h4, float* out, cudaStream_t stream) {
    es_internal::launch_kernel_pdl(bad_ldg_kernel, dim3(1), dim3(32), 0, stream, h4, out);
}
EOF
    if check_gate_7_pdl_mutable_ldg "${SAB6_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 6 (mutable __ldg(h4) in PDL file) did not trip Gate 7 RED" >&2
        exit 1
    fi

    # Sabotage 7: PDL trigger inside __device__ helper -> Gate 6 must trip RED
    SAB7_DIR="${TMP_DIR}/sab7_kernels"
    mkdir -p "${SAB7_DIR}"
    cat > "${SAB7_DIR}/pdl_device_helper_trigger.cuh" <<'EOF'
__device__ __forceinline__ void bad_compute_helper(float* x) {
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
}
EOF
    if check_gate_6_pdl_trigger_safety "${SAB7_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 7 (PDL trigger inside __device__ helper) did not trip Gate 6 RED" >&2
        exit 1
    fi

    # Sabotage 8: unreferenced __global__ kernel -> Gate 8 must trip RED
    SAB8_DIR="${TMP_DIR}/sab8_kernels"
    mkdir -p "${SAB8_DIR}"
    cat > "${SAB8_DIR}/dead_kernel.cu" <<'EOF'
__global__ void orphan_dead_kernel(float* x) { x[0] = 0.0f; }
EOF
    if check_gate_8_zero_dead_global_kernels "${SAB8_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 8 (dead __global__ kernel) did not trip Gate 8 RED" >&2
        exit 1
    fi

    # Sabotage 9: untested model CUDA kernel call -> Gate 9 must trip RED
    SAB9_ROOT="${TMP_DIR}/sab9_root"
    mkdir -p "${SAB9_ROOT}/src/model" "${SAB9_ROOT}/src/cuda"
    cat > "${SAB9_ROOT}/src/model/untested_call.v" <<'EOF'
module model
fn f() { _ = cuda.untested_new_kernel(0) }
EOF
    if check_gate_9_model_cuda_gpu_test_coverage "${SAB9_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 9 (untested model CUDA call) did not trip Gate 9 RED" >&2
        exit 1
    fi

    # Sabotage 10: unreferenced __device__ helper -> Gate 10 must trip RED
    SAB10_DIR="${TMP_DIR}/sab10_kernels"
    mkdir -p "${SAB10_DIR}"
    cat > "${SAB10_DIR}/dead_device_helper.cu" <<'EOF'
__device__ __forceinline__ float orphan_dead_device_helper(float x) { return x * 2.0f; }
EOF
    if check_gate_10_zero_dead_device_helpers "${SAB10_DIR}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 10 (dead __device__ helper) did not trip Gate 10 RED" >&2
        exit 1
    fi

    # Sabotage 11: silent CUDA error swallow -> Gate 11 must trip RED
    SAB11="${TMP_DIR}/sab11_nemochonk.v"
    cp "${GREEN_ROOT}/src/model/nemochonk.v" "${SAB11}"
    printf '\nfn _sabotage_swallow(stream cuda.Stream) { _ = cuda.nc_gdp_step_f16(0, 0, stream) }\n' >> "${SAB11}"
    if check_gate_11_no_silent_cuda_swallow "${SAB11}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 11 (silent cuda.nc_gdp_step_f16 swallow) did not trip Gate 11 RED" >&2
        exit 1
    fi

    # Sabotage 12a: silent nil no-op return 0 in nc_linear_proj -> Gate 12 must trip RED
    SAB12A="${TMP_DIR}/sab12a_nemochonk.v"
    sed 's/return -1/return 0/' "${GREEN_ROOT}/src/model/nemochonk.v" > "${SAB12A}"
    if check_gate_12_no_silent_nil_noop_and_weight_validation "${SAB12A}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 12a (silent nil no-op return 0) did not trip Gate 12 RED" >&2
        exit 1
    fi

    # Sabotage 12b: missing validate_nemochonk_weights call -> Gate 12 must trip RED
    SAB12B="${TMP_DIR}/sab12b_nemochonk.v"
    src_grep_rc=0
    grep -v 'm\.validate_nemochonk_weights' "${GREEN_ROOT}/src/model/nemochonk.v" > "${SAB12B}" || src_grep_rc=$?
    if [[ "${src_grep_rc}" -ge 2 ]]; then
        echo "SELF-TEST FAIL: grep error rc=${src_grep_rc} building SAB12B" >&2
        exit 1
    fi
    if check_gate_12_no_silent_nil_noop_and_weight_validation "${SAB12B}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 12b (missing validate_nemochonk_weights call) did not trip Gate 12 RED" >&2
        exit 1
    fi

    # Sabotage 13a: remove idx_topk_buf from attention call -> Gate 13 must trip RED
    SAB13A="${TMP_DIR}/sab13a_nemochonk.v"
    sed 's/nc_dsa_sparse_attn(m\.nc\.q_buf, m\.nc\.idx_topk_buf/nc_dsa_sparse_attn(m.nc.q_buf, m.nc.other_buf/' "${GREEN_ROOT}/src/model/nemochonk.v" > "${SAB13A}"
    if check_gate_13_real_config_and_output_consumption "${SAB13A}" "${GREEN_ROOT}/src/integration/nemochonk_config_tokenizer_test.v" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 13a (idx_topk_buf omitted from attention call) did not trip Gate 13 RED" >&2
        exit 1
    fi

    # Sabotage 13b: remove mistral5_params / int8_w32 from config test -> Gate 13 must trip RED
    SAB13B="${TMP_DIR}/sab13b_config_test.v"
    src_grep_rc=0
    grep -vE 'mistral5_params|int8_w32' "${GREEN_ROOT}/src/integration/nemochonk_config_tokenizer_test.v" > "${SAB13B}" || src_grep_rc=$?
    if [[ "${src_grep_rc}" -ge 2 ]]; then
        echo "SELF-TEST FAIL: grep error rc=${src_grep_rc} building SAB13B" >&2
        exit 1
    fi
    if check_gate_13_real_config_and_output_consumption "${GREEN_ROOT}/src/model/nemochonk.v" "${SAB13B}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 13b (missing mistral5_params/int8_w32 assertions) did not trip Gate 13 RED" >&2
        exit 1
    fi

    # Positive control 14: prose doc comment mentioning unimplemented must stay GREEN
    POS14_ROOT="${TMP_DIR}/pos14_root"
    mkdir -p "${POS14_ROOT}/src/config"
    cat > "${POS14_ROOT}/src/config/guard.v" <<'EOF'
module config
// rejects unimplemented codecs at startup
fn check_codec(raw string) bool { return raw == 'fp16' }
EOF
    if ! check_gate_14_zero_stubs "${POS14_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive control 14 (prose comment) tripped Gate 14 RED" >&2
        exit 1
    fi

    # Sabotage 14a: inject TODO comment into .cu file -> Gate 14 must trip RED
    SAB14A_ROOT="${TMP_DIR}/sab14a_root"
    mkdir -p "${SAB14A_ROOT}/kernels/cuda/test"
    cat > "${SAB14A_ROOT}/kernels/cuda/test/stub_todo.cu" <<'EOF'
// TODO: implement real kernel
__global__ void k(float* x) { x[0] = 1.0f; }
EOF
    if check_gate_14_zero_stubs "${SAB14A_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 14a (TODO marker in .cu) did not trip Gate 14 RED" >&2
        exit 1
    fi

    # Sabotage 14b: inject 'not implemented' error in .v file -> Gate 14 must trip RED
    SAB14B_ROOT="${TMP_DIR}/sab14b_root"
    mkdir -p "${SAB14B_ROOT}/src/model"
    cat > "${SAB14B_ROOT}/src/model/stub_fn.v" <<'EOF'
module model
fn f() ! { return error('not implemented') }
EOF
    if check_gate_14_zero_stubs "${SAB14B_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 14b ('not implemented' in .v) did not trip Gate 14 RED" >&2
        exit 1
    fi

    # Sabotage 14c: inject executable 'unimplemented' in .v file -> Gate 14 must trip RED
    SAB14C_ROOT="${TMP_DIR}/sab14c_root"
    mkdir -p "${SAB14C_ROOT}/src/model"
    cat > "${SAB14C_ROOT}/src/model/stub_unimpl.v" <<'EOF'
module model
fn f() { panic('unimplemented') }
EOF
    if check_gate_14_zero_stubs "${SAB14C_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 14c ('unimplemented' code in .v) did not trip Gate 14 RED" >&2
        exit 1
    fi

    # Sabotage 14d: empty directory (0 files scanned) -> Gate 14 must trip RED
    SAB14D_ROOT="${TMP_DIR}/sab14d_empty"
    mkdir -p "${SAB14D_ROOT}"
    if check_gate_14_zero_stubs "${SAB14D_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 14d (0 files scanned) did not trip Gate 14 RED" >&2
        exit 1
    fi

    # Positive control 15: clean domain subfolder + docblock -> Gate 15 must stay GREEN
    POS15_ROOT="${TMP_DIR}/pos15_root"
    mkdir -p "${POS15_ROOT}/tests/cuda/ops" "${POS15_ROOT}/src/cuda" "${POS15_ROOT}/src/ops"
    cat > "${POS15_ROOT}/tests/cuda/ops/test_clean_ops.cu" <<'EOF'
// Scope: Clean ops fixture for Gate 15 positive control.
int main() { return 0; }
EOF
    cat > "${POS15_ROOT}/src/cuda/ffi_clean_ops_gpu_test.v" <<'EOF'
// Scope: Clean FFI fixture for Gate 15 positive control.
module cuda
EOF
    cat > "${POS15_ROOT}/src/ops/clean_ops_test.v" <<'EOF'
// Scope: Clean non-FFI V test fixture for Gate 15 positive control.
module ops
fn test_clean_ops() { assert true }
EOF
    if ! check_gate_15_repo_layout_naming_docblocks "${POS15_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive control 15 (clean domain subfolder + docblock) tripped Gate 15 RED" >&2
        exit 1
    fi

    # Sabotage 15a: banned wave filename -> Gate 15 must trip RED
    SAB15A_ROOT="${TMP_DIR}/sab15a_wave"
    cp -r "${POS15_ROOT}" "${SAB15A_ROOT}"
    printf '// Scope: wave test\nint main() { return 0; }\n' > "${SAB15A_ROOT}/tests/cuda/ops/test_wave99_foo.cu"
    if check_gate_15_repo_layout_naming_docblocks "${SAB15A_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 15a (banned wave filename) did not trip Gate 15 RED" >&2
        exit 1
    fi

    # Sabotage 15b: banned audit filename -> Gate 15 must trip RED
    SAB15B_ROOT="${TMP_DIR}/sab15b_audit"
    cp -r "${POS15_ROOT}" "${SAB15B_ROOT}"
    printf '// Scope: audit test\nmodule cuda\n' > "${SAB15B_ROOT}/src/proof_audit_extra_test.v"
    if check_gate_15_repo_layout_naming_docblocks "${SAB15B_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 15b (banned audit filename) did not trip Gate 15 RED" >&2
        exit 1
    fi

    # Sabotage 15c: loose root tests/cuda/test_loose.cu -> Gate 15 must trip RED
    SAB15C_ROOT="${TMP_DIR}/sab15c_loose"
    cp -r "${POS15_ROOT}" "${SAB15C_ROOT}"
    printf '// Scope: loose test\nint main() { return 0; }\n' > "${SAB15C_ROOT}/tests/cuda/test_loose.cu"
    if check_gate_15_repo_layout_naming_docblocks "${SAB15C_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 15c (loose root tests/cuda/test_loose.cu) did not trip Gate 15 RED" >&2
        exit 1
    fi

    # Sabotage 15d: missing top-5-line header docblock (.cu and ffi_*_gpu_test.v) -> Gate 15 must trip RED
    SAB15D_ROOT="${TMP_DIR}/sab15d_nodoc"
    cp -r "${POS15_ROOT}" "${SAB15D_ROOT}"
    printf '#include <cstdio>\nint main() { return 0; }\n' > "${SAB15D_ROOT}/tests/cuda/ops/test_nodoc.cu"
    if check_gate_15_repo_layout_naming_docblocks "${SAB15D_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 15d (missing top-5-line header docblock in .cu) did not trip Gate 15 RED" >&2
        exit 1
    fi

    SAB15E_ROOT="${TMP_DIR}/sab15e_ffi_nodoc"
    cp -r "${POS15_ROOT}" "${SAB15E_ROOT}"
    printf 'module cuda\n\nfn test_x() {}\n' > "${SAB15E_ROOT}/src/cuda/ffi_nodoc_gpu_test.v"
    if check_gate_15_repo_layout_naming_docblocks "${SAB15E_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 15e (missing top-5-line header docblock in ffi_*_gpu_test.v) did not trip Gate 15 RED" >&2
        exit 1
    fi

    SAB15F_ROOT="${TMP_DIR}/sab15f_vtest_nodoc"
    cp -r "${POS15_ROOT}" "${SAB15F_ROOT}"
    printf 'module ops\n\nfn test_nodoc() {}\n' > "${SAB15F_ROOT}/src/ops/nodoc_ops_test.v"
    if check_gate_15_repo_layout_naming_docblocks "${SAB15F_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 15f (missing top-5-line header docblock in non-ffi src/**/*_test.v) did not trip Gate 15 RED" >&2
        exit 1
    fi

    # Positive control 16: wired tekken + mtp tests + <=1500 LOC + non-guarded bpe.v (1777 LOC) stays GREEN
    POS16_ROOT="${TMP_DIR}/pos16_root"
    mkdir -p "${POS16_ROOT}/src/tokenizer" "${POS16_ROOT}/src/model" "${POS16_ROOT}/src/model/nemochonk"
    cp "${GREEN_ROOT}/Makefile" "${POS16_ROOT}/Makefile"
    cp "${GREEN_ROOT}/src/tokenizer/tekken_encode_test.v" "${POS16_ROOT}/src/tokenizer/tekken_encode_test.v"
    cp "${GREEN_ROOT}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" "${POS16_ROOT}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v"
    awk 'BEGIN { for (i = 0; i < 1777; i++) print "// non-nemochonk bpe filler" }' > "${POS16_ROOT}/src/tokenizer/bpe.v"
    if ! check_gate_16_fullstack_proofs_and_monolith_ratchet "${POS16_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive control 16 (wired tests + non-guarded bpe.v 1777 LOC) tripped Gate 16 RED" >&2
        check_gate_16_fullstack_proofs_and_monolith_ratchet "${POS16_ROOT}" || true
        exit 1
    fi

    # Sabotage 16a: tekken_encode_test.v missing from Makefile V_TEST_SRCS -> Gate 16 must trip RED
    SAB16A_ROOT="${TMP_DIR}/sab16a_no_vtest"
    cp -r "${POS16_ROOT}" "${SAB16A_ROOT}"
    grep -v 'tekken_encode_test.v' "${POS16_ROOT}/Makefile" > "${SAB16A_ROOT}/Makefile"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16A_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16a (tekken_encode_test.v missing from V_TEST_SRCS) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16b: nemochonk_mtp_lifecycle_gpu_test.v missing from test-model-gpu -> Gate 16 must trip RED
    SAB16B_ROOT="${TMP_DIR}/sab16b_no_tmg"
    cp -r "${POS16_ROOT}" "${SAB16B_ROOT}"
    grep -v 'nemochonk_mtp_lifecycle_gpu_test.v' "${POS16_ROOT}/Makefile" > "${SAB16B_ROOT}/Makefile"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16B_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16b (nemochonk_mtp_lifecycle_gpu_test.v missing from test-model-gpu) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16c: tekken_encode_test.v missing allow_special -> Gate 16 must trip RED
    SAB16C_ROOT="${TMP_DIR}/sab16c_no_allow_special"
    cp -r "${POS16_ROOT}" "${SAB16C_ROOT}"
    grep -v 'allow_special' "${POS16_ROOT}/src/tokenizer/tekken_encode_test.v" > "${SAB16C_ROOT}/src/tokenizer/tekken_encode_test.v"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16C_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16c (missing allow_special assertion) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16d: nemochonk_mtp_lifecycle_gpu_test.v missing pending_mtp -> Gate 16 must trip RED
    SAB16D_ROOT="${TMP_DIR}/sab16d_no_pending_mtp"
    cp -r "${POS16_ROOT}" "${SAB16D_ROOT}"
    grep -v 'pending_mtp' "${POS16_ROOT}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" > "${SAB16D_ROOT}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16D_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16d (missing pending_mtp assertion) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16e: nemochonk file > 1500 LOC -> Gate 16 must trip RED
    SAB16E_ROOT="${TMP_DIR}/sab16e_nc_monolith"
    cp -r "${POS16_ROOT}" "${SAB16E_ROOT}"
    awk 'BEGIN { for (i = 0; i < 1501; i++) print "// nemochonk bloat line" }' > "${SAB16E_ROOT}/src/model/nemochonk_bloat.v"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16E_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16e (src/model/nemochonk_bloat.v at 1501 LOC) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16f: tekken file > 1500 LOC -> Gate 16 must trip RED
    SAB16F_ROOT="${TMP_DIR}/sab16f_tk_monolith"
    cp -r "${POS16_ROOT}" "${SAB16F_ROOT}"
    awk 'BEGIN { for (i = 0; i < 1501; i++) print "// tekken bloat line" }' > "${SAB16F_ROOT}/src/tokenizer/tekken_bloat.v"
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16F_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16f (src/tokenizer/tekken_bloat.v at 1501 LOC) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Positive control 16-auto: Makefile find-based auto-discovery resolves both tests via make -p -n
    POS16_AUTO_ROOT="${TMP_DIR}/pos16_auto_root"
    cp -r "${POS16_ROOT}" "${POS16_AUTO_ROOT}"
    cat > "${POS16_AUTO_ROOT}/Makefile" <<'EOF'
V_GPU_TEST_SRCS := $(sort $(shell find src -name '*_gpu_test.v' -o -name '*_gpu_integration_test.v'))
V_TEST_SRCS := $(sort $(shell find src -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v'))
test-model-gpu: bin/libes_kernels.so
	$(V) test $(V_GPU_TEST_SRCS)
EOF
    if ! check_gate_16_fullstack_proofs_and_monolith_ratchet "${POS16_AUTO_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive control 16-auto (find auto-discovery Makefile) tripped Gate 16 RED" >&2
        check_gate_16_fullstack_proofs_and_monolith_ratchet "${POS16_AUTO_ROOT}" || true
        exit 1
    fi

    # Sabotage 16g: auto-discovery Makefile excludes tekken_encode_test.v -> Gate 16 must trip RED
    SAB16G_ROOT="${TMP_DIR}/sab16g_auto_excl_tk"
    cp -r "${POS16_AUTO_ROOT}" "${SAB16G_ROOT}"
    cat > "${SAB16G_ROOT}/Makefile" <<'EOF'
V_GPU_TEST_SRCS := $(sort $(shell find src -name '*_gpu_test.v' -o -name '*_gpu_integration_test.v'))
V_TEST_SRCS := $(sort $(shell find src -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v' ! -name 'tekken_encode_test.v'))
test-model-gpu: bin/libes_kernels.so
	$(V) test $(V_GPU_TEST_SRCS)
EOF
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16G_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16g (auto-discovery excluding tekken_encode_test.v) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16h: auto-discovery Makefile excludes nemochonk_mtp_lifecycle_gpu_test.v -> Gate 16 must trip RED
    SAB16H_ROOT="${TMP_DIR}/sab16h_auto_excl_mtp"
    cp -r "${POS16_AUTO_ROOT}" "${SAB16H_ROOT}"
    cat > "${SAB16H_ROOT}/Makefile" <<'EOF'
V_GPU_TEST_SRCS := $(sort $(shell find src -name '*_gpu_test.v' ! -name 'nemochonk_mtp_lifecycle_gpu_test.v'))
V_TEST_SRCS := $(sort $(shell find src -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v'))
test-model-gpu: bin/libes_kernels.so
	$(V) test $(V_GPU_TEST_SRCS)
EOF
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16H_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16h (auto-discovery excluding nemochonk_mtp_lifecycle_gpu_test.v) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16i: tokenizer fixture with token-string/boolean tautologies only -> Gate 16 RED
    SAB16I_ROOT="${TMP_DIR}/sab16i_weak_tk"
    cp -r "${POS16_ROOT}" "${SAB16I_ROOT}"
    cat > "${SAB16I_ROOT}/src/tokenizer/tekken_encode_test.v" <<'EOF'
// Scope: weak tokenizer fixture.
module tokenizer
fn test_tekken_fixture() {
	assert '0x04a7780b' != ''
	assert 'hello' != '' && 'verbatim' != '' && 'string' != ''
	allow_special := false
	assert !allow_special
}
EOF
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16I_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16i (weak tokenizer token/boolean fixture) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Sabotage 16j: MTP fixture relying on local booleans instead of production state -> Gate 16 RED
    SAB16J_ROOT="${TMP_DIR}/sab16j_weak_mtp"
    cp -r "${POS16_ROOT}" "${SAB16J_ROOT}"
    cat > "${SAB16J_ROOT}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" <<'EOF'
// Scope: weak MTP fixture.
module model
fn test_mtp_lifecycle_fixture() {
	pending_mtp_valid := true
	mtp_dsa_kv_lens := 0
	keep_end := 1
	// hole-jump guard and fallback replay
	assert pending_mtp_valid && mtp_dsa_kv_lens == 0 && keep_end == 1
}
EOF
    if check_gate_16_fullstack_proofs_and_monolith_ratchet "${SAB16J_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 16j (weak MTP local-boolean fixture) did not trip Gate 16 RED" >&2
        exit 1
    fi

    # Gate 25 positive control: clean prod gpu_pipeline.v + all 13 parity tests (rel_l2/max_abs + assert)
    G25_BIN="${REPO_ROOT}/scripts/gates/parity_runtime/diffusion_parity_gates.sh"
    POS25_ROOT="${TMP_DIR}/pos25_root"
    mkdir -p "${POS25_ROOT}/src/diffusion"
    cat > "${POS25_ROOT}/src/diffusion/gpu_pipeline_clean.v" <<'EOF'
// Scope: Clean diffusion GPU pipeline fixture (replaced old pick_dit_exl3_layer shortcut).
module diffusion
fn run_clean_block(dim int, seq_len int, num_heads int) int {
	return dim + seq_len + num_heads
}
EOF
    cat > "${POS25_ROOT}/src/diffusion/diffusion_oracle_gpu_test.v" <<'EOF'
// Scope: Clean Gate 25 GPU-vs-CPU differential parity fixture covering all 13 targets.
module diffusion
import math
fn oracle_diff_rel_l2(gpu f32, cpu f32) f64 {
	diff := f64(gpu) - f64(cpu)
	return math.sqrt(diff * diff)
}
fn oracle_diff_max_abs(gpu f32, cpu f32) f64 {
	return math.abs(f64(gpu) - f64(cpu))
}
fn assert_oracle_rel_l2(gpu f32, cpu f32) {
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_qwen_image_21_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	max_abs := oracle_diff_max_abs(gpu, cpu)
	assert max_abs < 1e-2
}
fn test_qwen_image_v1_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_flux3_klein_parity() { assert_oracle_rel_l2(0.0, 0.0) }
fn test_flux1_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_flux2_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	max_abs := oracle_diff_max_abs(gpu, cpu)
	assert max_abs < 1e-2
}
fn test_sd35_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_sdxl_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	max_abs := oracle_diff_max_abs(gpu, cpu)
	assert max_abs < 1e-2
}
fn test_sd15_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_vae_qwen21_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_vae_kl_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	max_abs := oracle_diff_max_abs(gpu, cpu)
	assert max_abs < 1e-2
}
fn test_text_encoder_qwen_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
fn test_text_encoder_clip_t5_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	max_abs := oracle_diff_max_abs(gpu, cpu)
	assert max_abs < 1e-2
}
fn test_controlnet_parity() {
	gpu := f32(0.0)
	cpu := f32(0.0)
	rel_l2 := oracle_diff_rel_l2(gpu, cpu)
	assert rel_l2 < 1e-2
}
EOF
    if ! bash "${G25_BIN}" --repo "${POS25_ROOT}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive control 25 (clean prod + 13/13 parity tests) tripped Gate 25 RED" >&2
        bash "${G25_BIN}" --repo "${POS25_ROOT}" || true
        exit 1
    fi

    # Sabotage 25a-1: make_bf16_const
    SAB25A1="${TMP_DIR}/sab25a1"
    cp -r "${POS25_ROOT}" "${SAB25A1}"
    printf '\nfn bad_const() []u16 { return make_bf16_const(4, 1.0) }\n' >> "${SAB25A1}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25A1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25a-1 (make_bf16_const) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25a-2: center_w :=
    SAB25A2="${TMP_DIR}/sab25a2"
    cp -r "${POS25_ROOT}" "${SAB25A2}"
    printf '\nfn bad_cw() f32 { center_w := f32(0.5); return center_w }\n' >> "${SAB25A2}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25A2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25a-2 (center_w :=) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25a-3: hardcoded seq_len := 4 / num_heads := 2
    SAB25A3="${TMP_DIR}/sab25a3"
    cp -r "${POS25_ROOT}" "${SAB25A3}"
    printf '\nfn bad_dims() int { seq_len := 4; num_heads := 2; return seq_len + num_heads }\n' >> "${SAB25A3}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25A3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25a-3 (seq_len := 4 / num_heads := 2) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25a-4: pick_dit_exl3_layer shortcut
    SAB25A4="${TMP_DIR}/sab25a4"
    cp -r "${POS25_ROOT}" "${SAB25A4}"
    printf '\nfn bad_pick() int { return pick_dit_exl3_layer() }\n' >> "${SAB25A4}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25A4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25a-4 (pick_dit_exl3_layer) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25a-5: comment admitting arbitrary synthetic weights
    SAB25A5="${TMP_DIR}/sab25a5"
    cp -r "${POS25_ROOT}" "${SAB25A5}"
    printf '\n// keeps arbitrary synthetic weights finite\n' >> "${SAB25A5}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25A5}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25a-5 (arbitrary synthetic weights comment) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25b-1: missing flux3_klein parity test
    SAB25B1="${TMP_DIR}/sab25b1"
    cp -r "${POS25_ROOT}" "${SAB25B1}"
    grep -v 'test_flux3_klein_parity' "${POS25_ROOT}/src/diffusion/diffusion_oracle_gpu_test.v" > "${SAB25B1}/src/diffusion/diffusion_oracle_gpu_test.v"
    if bash "${G25_BIN}" --repo "${SAB25B1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25b-1 (missing flux3_klein parity test) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25b-2: comment-only rel_l2 / string-only rel_l2 for flux3_klein
    SAB25B2="${TMP_DIR}/sab25b2"
    cp -r "${POS25_ROOT}" "${SAB25B2}"
    sed 's/fn test_flux3_klein_parity() { assert_oracle_rel_l2(0.0, 0.0) }/fn test_flux3_klein_parity() { \/\/ rel_l2 < 1e-2\n\tassert true, "rel_l2"\n}/' "${POS25_ROOT}/src/diffusion/diffusion_oracle_gpu_test.v" > "${SAB25B2}/src/diffusion/diffusion_oracle_gpu_test.v"
    if bash "${G25_BIN}" --repo "${SAB25B2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25b-2 (comment/string-only rel_l2 for flux3_klein) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Sabotage 25b-3: un-asserted rel_l2 computation for flux3_klein
    SAB25B3="${TMP_DIR}/sab25b3"
    cp -r "${POS25_ROOT}" "${SAB25B3}"
    sed 's/fn test_flux3_klein_parity() { assert_oracle_rel_l2(0.0, 0.0) }/fn test_flux3_klein_parity() { rel_l2 := f32(0.0); _ = rel_l2 }/' "${POS25_ROOT}/src/diffusion/diffusion_oracle_gpu_test.v" > "${SAB25B3}/src/diffusion/diffusion_oracle_gpu_test.v"
    if bash "${G25_BIN}" --repo "${SAB25B3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25b-3 (un-asserted rel_l2 for flux3_klein) did not trip Gate 25 RED" >&2
        exit 1
    fi

    # Positive control 25c: decode_image(cm.data) and cm.data.len == 0 stay GREEN
    POS25C="${TMP_DIR}/pos25c"
    cp -r "${POS25_ROOT}" "${POS25C}"
    printf '\nfn load_ctrl(cm EncodedImage) !int { if cm.data.len == 0 { return 0 }; dec := decode_image(cm.data)!; return dec.width }\n' >> "${POS25C}/src/diffusion/gpu_pipeline_clean.v"
    if ! bash "${G25_BIN}" --repo "${POS25C}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Positive control 25c (decode_image(cm.data)) tripped Gate 25 RED" >&2
        bash "${G25_BIN}" --repo "${POS25C}" || true
        exit 1
    fi

    # Sabotage 25c-1: math.tanh soft-bound hack
    SAB25C1="${TMP_DIR}/sab25c1"
    cp -r "${POS25_ROOT}" "${SAB25C1}"
    printf '\nfn bad_tanh(x f64) f64 { return math.tanh(x) }\n' >> "${SAB25C1}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25C1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25c-1 (math.tanh) did not trip Gate 25c RED" >&2
        exit 1
    fi

    # Sabotage 25c-2: single-row hardcoded gpu_linear_bf16(..., 1, ...) (wrapped across lines)
    SAB25C2="${TMP_DIR}/sab25c2"
    cp -r "${POS25_ROOT}" "${SAB25C2}"
    printf '\nfn bad_lin() {\n\tgpu_linear_bf16(x, exl3, none, y, 1,\n\t\tk, n, mut ws, loras, s)!\n}\n' >> "${SAB25C2}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25C2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25c-2 (gpu_linear_bf16(..., 1, ...)) did not trip Gate 25c RED" >&2
        exit 1
    fi

    # Sabotage 25c-3: direct dec.pixels pixel-addition shortcut
    SAB25C3="${TMP_DIR}/sab25c3"
    cp -r "${POS25_ROOT}" "${SAB25C3}"
    printf '\nfn dit_step(dec DecodedImage) f32 { return f32(dec.pixels[0]) / 255.0 }\n' >> "${SAB25C3}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25C3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25c-3 (dec.pixels shortcut) did not trip Gate 25c RED" >&2
        exit 1
    fi

    # Sabotage 25c-4: direct cm.data pixel-addition/indexing shortcut
    SAB25C4="${TMP_DIR}/sab25c4"
    cp -r "${POS25_ROOT}" "${SAB25C4}"
    printf '\nfn bad_cm(cm EncodedImage) int { return int(cm.data[0]) + 1 }\n' >> "${SAB25C4}/src/diffusion/gpu_pipeline_clean.v"
    if bash "${G25_BIN}" --repo "${SAB25C4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 25c-4 (cm.data shortcut) did not trip Gate 25c RED" >&2
        exit 1
    fi

    echo "=== check_gpu_contracts.sh --self-test ==="
    echo "  [PASS] Positive control (clean BF16 + bindings + invariants + E2E proof + PDL wait + PDL trigger + PDL __ldg + 0 dead kernels + 100% GPU test coverage + 0 dead device helpers + nemochonk anti-deception gates 11-13 + zero stubs gate 14 + repo layout/naming/docblocks gate 15 + full-stack proofs & monolith ratchet gate 16): GREEN"
    echo "  [PASS] Sabotage 1 (inject cuda.swiglu_f16): Gate 1 fired RED as expected"
    echo "  [PASS] Sabotage 2 (strip validate_manifest_bindings): Gate 2 fired RED as expected"
    echo "  [PASS] Sabotage 3 (strip tap_cap_rows): Gate 3 fired RED as expected"
    echo "  [PASS] Sabotage 4 (PDL kernel missing wait): Gate 5 fired RED as expected"
    echo "  [PASS] Sabotage 5 (unguarded/premature PDL trigger): Gate 6 fired RED as expected"
    echo "  [PASS] Sabotage 6 (mutable __ldg(h4) in PDL file): Gate 7 fired RED as expected"
    echo "  [PASS] Sabotage 7 (PDL trigger inside __device__ helper): Gate 6 fired RED as expected"
    echo "  [PASS] Sabotage 8 (dead __global__ kernel): Gate 8 fired RED as expected"
    echo "  [PASS] Sabotage 9 (untested model CUDA call): Gate 9 fired RED as expected"
    echo "  [PASS] Sabotage 10 (dead __device__ helper): Gate 10 fired RED as expected"
    echo "  [PASS] Sabotage 11 (silent cuda.nc_gdp_step_f16 swallow): Gate 11 fired RED as expected"
    echo "  [PASS] Sabotage 12a (silent nil no-op return 0): Gate 12 fired RED as expected"
    echo "  [PASS] Sabotage 12b (missing validate_nemochonk_weights call): Gate 12 fired RED as expected"
    echo "  [PASS] Sabotage 13a (idx_topk_buf omitted from attention call): Gate 13 fired RED as expected"
    echo "  [PASS] Sabotage 13b (missing mistral5_params/int8_w32 assertions): Gate 13 fired RED as expected"
    echo "  [PASS] Positive control 14 (prose comment mentioning unimplemented): Gate 14 stayed GREEN as expected"
    echo "  [PASS] Sabotage 14a (TODO marker in .cu): Gate 14 fired RED as expected"
    echo "  [PASS] Sabotage 14b ('not implemented' in .v): Gate 14 fired RED as expected"
    echo "  [PASS] Sabotage 14c ('unimplemented' code in .v): Gate 14 fired RED as expected"
    echo "  [PASS] Sabotage 14d (0 files scanned): Gate 14 fired RED as expected"
    echo "  [PASS] Positive control 15 (clean domain subfolder + docblock): Gate 15 stayed GREEN as expected"
    echo "  [PASS] Sabotage 15a (banned wave filename): Gate 15 fired RED as expected"
    echo "  [PASS] Sabotage 15b (banned audit filename): Gate 15 fired RED as expected"
    echo "  [PASS] Sabotage 15c (loose root tests/cuda/test_loose.cu): Gate 15 fired RED as expected"
    echo "  [PASS] Sabotage 15d (missing top-5-line header docblock in .cu): Gate 15 fired RED as expected"
    echo "  [PASS] Sabotage 15e (missing top-5-line header docblock in ffi_*_gpu_test.v): Gate 15 fired RED as expected"
    echo "  [PASS] Sabotage 15f (missing top-5-line header docblock in non-ffi src/**/*_test.v): Gate 15 fired RED as expected"
    echo "  [PASS] Positive control 16 (wired tekken+mtp tests + bpe.v 1777 LOC outside scope): Gate 16 stayed GREEN as expected"
    echo "  [PASS] Sabotage 16a (tekken_encode_test.v missing from V_TEST_SRCS): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16b (nemochonk_mtp_lifecycle_gpu_test.v missing from test-model-gpu): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16c (missing allow_special assertion): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16d (missing pending_mtp assertion): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16e (src/model/nemochonk_bloat.v at 1501 LOC): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16f (src/tokenizer/tekken_bloat.v at 1501 LOC): Gate 16 fired RED as expected"
    echo "  [PASS] Positive control 16-auto (find auto-discovery Makefile): Gate 16 stayed GREEN as expected"
    echo "  [PASS] Sabotage 16g (auto-discovery excluding tekken_encode_test.v): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16h (auto-discovery excluding nemochonk_mtp_lifecycle_gpu_test.v): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16i (weak tokenizer token/boolean fixture): Gate 16 fired RED as expected"
    echo "  [PASS] Sabotage 16j (weak MTP local-boolean fixture): Gate 16 fired RED as expected"
    echo "  [PASS] Positive control 25 (clean diffusion prod + 13/13 GPU-vs-CPU parity tests incl. helper): Gate 25 stayed GREEN as expected"
    echo "  [PASS] Sabotage 25a-1..5 (make_bf16_const, center_w :=, seq_len:=4/num_heads:=2, pick_dit_exl3_layer, synthetic comment): all 5 fired RED"
    echo "  [PASS] Sabotage 25b-1..3 (missing flux3_klein, comment/string-only rel_l2, un-asserted rel_l2): all 3 fired RED"
    echo "  [PASS] Positive control 25c (decode_image(cm.data) + cm.data.len): stayed GREEN as expected"
    echo "  [PASS] Sabotage 25c-1..4 (math.tanh, gpu_linear_bf16 row=1, dec.pixels shortcut, cm.data shortcut): all 4 fired RED"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}
