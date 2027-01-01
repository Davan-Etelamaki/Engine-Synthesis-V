#!/usr/bin/env bash
# Scope: Gate 26 self-test harness (positive controls + sabotage fixtures for
# solution_hardening_gates.sh). Sourced by solution_hardening_gates.sh or invoked
# standalone for debugging. Pure bash (zero dynamic interpreters).

_g26_make_green_fixture() {
    local dst="$1"
    mkdir -p \
        "${dst}/kernels/cuda/moe" \
        "${dst}/src/server" \
        "${dst}/src/tokenizer" \
        "${dst}/src/weight_reader" \
        "${dst}/src/scheduler/core" \
        "${dst}/src/multimodal"
    cat > "${dst}/kernels/cuda/moe/clean.cu" <<'EOF'
__device__ void self_rearming_grid_barrier(uint32_t* buf, uint32_t target) {}
__device__ void mxf4_helper() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 ");
#else
    return;
#endif
}
__global__ void fp8_kernel(float* x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    x[threadIdx.x] = 1.0f;
#else
    x[threadIdx.x] = 2.0f;
#endif
}
void launch_clean(uint32_t* buf) {
    int bpsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, fp8_kernel, 128, 0);
}
EOF
    cat > "${dst}/src/server/compat_routes.v" <<'EOF'
module server
pub fn (mut s P3CompatState) reset_for_test() {
	s.count = 0
}
EOF
    cat > "${dst}/src/server/web_tools.v" <<'EOF'
module server
fn allow_url(host string) bool {
	return host != ''
}
EOF
    cat > "${dst}/src/tokenizer/bpe_chat.v" <<'EOF'
module tokenizer
fn push_chat(mut segs []EncodeSegment, user_text string) {
	push_segment(mut segs, '<|im_start|>', true)
	push_segment(mut segs, user_text, false)
	segs << EncodeSegment{
		text: user_text
		allow_special: false
	}
}
EOF
    cat > "${dst}/src/weight_reader/safetensors.v" <<'EOF'
module weight_reader
fn validate_index_shard_path(base_dir string, shard_rel string) !string {
	if shard_rel.contains('..') || shard_rel.contains('/') {
		return error('unsafe shard')
	}
	base_real := os.real_path(base_dir)
	shard_full := os.join_path(base_dir, shard_rel)
	shard_real := os.real_path(shard_full)
	if !shard_real.starts_with(base_real + '/') {
		return error('escape')
	}
	return shard_real
}
EOF
    cat > "${dst}/src/scheduler/core/scheduler_step.v" <<'EOF'
module scheduler
pub fn (mut s Scheduler) step_batch_with_cfg() {
	if batch_outs := batch_fn(batch_inps) {
		_ = batch_outs
	} else {
		for pi in elig_indices {
			preps[pi].batch_faulted = true
			preps[pi].batch_fault_msg = err.msg()
		}
	}
	vout := if p.has_vout {
		p.vout
	} else if fwd := s.forward_fn {
		fwd(p.input) or { continue }
	} else if s.forward_batch_fn == none {
		s.dry_run_verify(j, draft_tokens)
	} else {
		continue
	}
	_ = vout
}
EOF
    cat > "${dst}/src/scheduler/core/owner_loop.v" <<'EOF'
module scheduler
fn run_one(mut o OwnerLoop) ! {
	outs := unsafe { o.sched.step_batch_with_cfg(ctx.cfg) }!
	_ = outs
}
EOF
    cat > "${dst}/src/multimodal/vision_media_ext.v" <<'EOF'
module multimodal
pub fn transcribe_audio_asr(wav []u8) !string {
	return error('asr model weights not loaded')
}
pub fn synthesize_tts_lfm3_wav(text string) ![]u8 {
	return error('tts model weights not loaded')
}
pub fn run_qwen_image_diffusion(prompt string) ![]u8 {
	return error('diffusion backend not wired')
}
EOF
}

run_solution_hardening_self_tests() {
    local tmp
    tmp="$(mktemp -d)"
    if declare -F es_gates_register_tmp >/dev/null 2>&1; then
        es_gates_register_tmp "${tmp}"
    fi
    local _cleanup_self=0
    if ! declare -F es_gates_register_tmp >/dev/null 2>&1; then
        _cleanup_self=1
    fi

    local green="${tmp}/green"
    _g26_make_green_fixture "${green}"

    echo "=== solution_hardening_gates.sh --self-test (Gate 26) ==="
    if ! check_gate_26_solution_hardening "${green}"; then
        echo "SELF-TEST FAIL: Gate 26 positive control tripped RED" >&2
        [[ "${_cleanup_self}" -eq 1 ]] && rm -rf "${tmp}"
        return 1
    fi
    echo "  [PASS] Positive control 26 (clean CUDA/security/scheduler/media fixture): GREEN"

    local sab
    # 26a-1: Blackwell PTX without defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    sab="${tmp}/sab26a_mxf4_fam"
    cp -r "${green}" "${sab}"
    sed -i 's/ && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)//' "${sab}/kernels/cuda/moe/clean.cu"
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-1 (kind::mxf4 missing __CUDA_ARCH_FAMILY_SPECIFIC__) did not trip RED" >&2
        return 1
    fi

    # 26a-2: kind::mxf8f6f4 without family-specific guard
    sab="${tmp}/sab26a_mxf8_fam"
    cp -r "${green}" "${sab}"
    cat >> "${sab}/kernels/cuda/moe/clean.cu" <<'EOF'
__device__ void bad_mxf8() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale ");
#endif
}
EOF
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-2 (kind::mxf8f6f4 missing __CUDA_ARCH_FAMILY_SPECIFIC__) did not trip RED" >&2
        return 1
    fi

    # 26a-3: cvt.rn.f16x2.e2m1x2 without family-specific guard
    sab="${tmp}/sab26a_e2m1_fam"
    cp -r "${green}" "${sab}"
    cat >> "${sab}/kernels/cuda/moe/clean.cu" <<'EOF'
__device__ void bad_e2m1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("cvt.rn.f16x2.e2m1x2 %0, b0;");
#endif
}
EOF
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-3 (cvt.rn.f16x2.e2m1x2 missing __CUDA_ARCH_FAMILY_SPECIFIC__) did not trip RED" >&2
        return 1
    fi

    # 26a-4: __CUDA_ARCH__ >= 890 inside __global__ kernel with no #else fallback
    sab="${tmp}/sab26a_890_no_else"
    cp -r "${green}" "${sab}"
    sed -i \
        -e '/fp8_kernel/,/^}/ { /#else/d }' \
        -e '/fp8_kernel/,/^}/ { /x\[threadIdx.x\] = 2.0f;/d }' \
        "${sab}/kernels/cuda/moe/clean.cu"
    grep -q 'fp8_kernel' "${sab}/kernels/cuda/moe/clean.cu"
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-4 (__CUDA_ARCH__ >= 890 kernel missing #else fallback) did not trip RED" >&2
        return 1
    fi

    # 26a-5: __CUDA_ARCH__ >= 890 wrapping entire __global__ kernel with no #else
    sab="${tmp}/sab26a_890_wrap_global"
    cp -r "${green}" "${sab}"
    cat >> "${sab}/kernels/cuda/moe/clean.cu" <<'EOF'
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__global__ void hidden_kernel(float* x) { x[0] = 1.0f; }
#endif
EOF
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-5 (__CUDA_ARCH__ >= 890 wrapping __global__ without #else) did not trip RED" >&2
        return 1
    fi

    # 26a-6: self_rearming_grid_barrier missing cudaOccupancyMaxActiveBlocksPerMultiprocessor
    sab="${tmp}/sab26a_occ_barrier"
    cp -r "${green}" "${sab}"
    grep -v 'cudaOccupancyMaxActiveBlocksPerMultiprocessor' \
        "${green}/kernels/cuda/moe/clean.cu" > "${sab}/kernels/cuda/moe/clean.cu"
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-6 (self_rearming_grid_barrier missing occupancy check) did not trip RED" >&2
        return 1
    fi

    # 26a-7: launch_bf_int4_batch_fast definition missing cudaOccupancyMaxActiveBlocksPerMultiprocessor
    sab="${tmp}/sab26a_occ_launcher"
    cp -r "${green}" "${sab}"
    cat > "${sab}/kernels/cuda/moe/launcher_bad.cu" <<'EOF'
cudaError_t launch_bf_int4_batch_fast(void* p) {
    return cudaSuccess;
}
EOF
    if check_gate_26a_cuda_isa_and_safety "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26a-7 (launch_bf_int4_batch_fast missing occupancy check) did not trip RED" >&2
        return 1
    fi

    # 26b-1: reset_for_test( call in live src/server/**/*.v
    sab="${tmp}/sab26b_reset"
    cp -r "${green}" "${sab}"
    cat > "${sab}/src/server/ops.v" <<'EOF'
module server
fn route() {
	mut s := P3CompatState{}
	s.reset_for_test()
}
EOF
    if check_gate_26b_security_and_parsers "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26b-1 (reset_for_test( in live server route) did not trip RED" >&2
        return 1
    fi

    # 26b-2: is_localhost_name SSRF bypass in src/server/web_tools.v
    sab="${tmp}/sab26b_ssrf"
    cp -r "${green}" "${sab}"
    printf 'fn is_localhost_name(h string) bool { return h == "localhost" }\n' >> "${sab}/src/server/web_tools.v"
    if check_gate_26b_security_and_parsers "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26b-2 (is_localhost_name SSRF bypass) did not trip RED" >&2
        return 1
    fi

    # 26b nested positive + sabotage (src/server/http/*.v)
    local pos26b_nested="${tmp}/pos26b_nested"
    cp -r "${green}" "${pos26b_nested}"
    mkdir -p "${pos26b_nested}/src/server/http"
    cat > "${pos26b_nested}/src/server/http/clean_nested.v" <<'EOF'
module http
fn nested_ok(host string) bool {
	return host != ''
}
EOF
    if ! check_gate_26b_security_and_parsers "${pos26b_nested}"; then
        echo "SELF-TEST FAIL: Positive 26b-nested (clean src/server/http/*.v) tripped RED" >&2
        return 1
    fi
    sab="${tmp}/sab26b_nested_reset"
    cp -r "${pos26b_nested}" "${sab}"
    cat > "${sab}/src/server/http/nested_ops.v" <<'EOF'
module http
fn nested_route() {
	mut s := P3CompatState{}
	s.reset_for_test()
}
EOF
    if check_gate_26b_security_and_parsers "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26b-nested-reset (reset_for_test( in src/server/http/*.v) did not trip RED" >&2
        return 1
    fi
    sab="${tmp}/sab26b_nested_ssrf"
    cp -r "${pos26b_nested}" "${sab}"
    printf 'fn is_localhost_name(h string) bool { return h == "localhost" }\n' > "${sab}/src/server/http/nested_ssrf.v"
    if check_gate_26b_security_and_parsers "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26b-nested-ssrf (is_localhost_name in src/server/http/*.v) did not trip RED" >&2
        return 1
    fi

    # 26b-3: allow_special: true with ${ interpolation in src/tokenizer/bpe_chat.v
    sab="${tmp}/sab26b_inject"
    cp -r "${green}" "${sab}"
    printf 'fn bad(u string) { _ = EncodeSegment{ text: "<|im_start|>${u}", allow_special: true } }\n' >> "${sab}/src/tokenizer/bpe_chat.v"
    if check_gate_26b_security_and_parsers "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26b-3 (allow_special: true with interpolation) did not trip RED" >&2
        return 1
    fi

    # 26b-4: unvalidated os.join_path(base_dir, shard_rel) in src/weight_reader/safetensors.v
    sab="${tmp}/sab26b_traversal"
    cp -r "${green}" "${sab}"
    cat > "${sab}/src/weight_reader/safetensors.v" <<'EOF'
module weight_reader
fn validate_index_shard_path(base_dir string, shard_rel string) !string {
	return os.join_path(base_dir, shard_rel)
}
EOF
    if check_gate_26b_security_and_parsers "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26b-4 (unvalidated shard join_path) did not trip RED" >&2
        return 1
    fi

    # 26c-1a: forward_batch_fn error branch missing batch_faulted = true
    sab="${tmp}/sab26c_batch_fallthrough"
    cp -r "${green}" "${sab}"
    grep -v 'batch_faulted' "${green}/src/scheduler/core/scheduler_step.v" > "${sab}/src/scheduler/core/scheduler_step.v"
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-1a (forward_batch_fn error fallthrough without batch_faulted) did not trip RED" >&2
        return 1
    fi

    # 26c-1b: dry_run_verify( directly inside forward_batch_fn error branch
    sab="${tmp}/sab26c_dry_in_err"
    cp -r "${green}" "${sab}"
    sed -i 's/preps\[pi\].batch_fault_msg = err.msg()/s.dry_run_verify(j, draft_tokens)/' \
        "${sab}/src/scheduler/core/scheduler_step.v"
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-1b (dry_run_verify inside forward_batch_fn error branch) did not trip RED" >&2
        return 1
    fi

    # 26c-1c: dry_run_verify( without forward_batch_fn == none guard
    sab="${tmp}/sab26c_dry_unguarded"
    cp -r "${green}" "${sab}"
    sed -i 's/else if s.forward_batch_fn == none {/else {/' "${sab}/src/scheduler/core/scheduler_step.v"
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-1c (unguarded else dry_run_verify) did not trip RED" >&2
        return 1
    fi

    # 26c-2: swallowed step_batch_with_cfg(...) or { []StepOutput{} }
    sab="${tmp}/sab26c_swallow_step"
    cp -r "${green}" "${sab}"
    sed -i 's/step_batch_with_cfg(ctx.cfg) }!/step_batch_with_cfg(ctx.cfg) } or { []StepOutput{} }/' \
        "${sab}/src/scheduler/core/owner_loop.v"
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-2 (swallowed step_batch_with_cfg error) did not trip RED" >&2
        return 1
    fi

    # 26c-3a: '[audio:' placeholder stub
    sab="${tmp}/sab26c_audio_stub"
    cp -r "${green}" "${sab}"
    sed -i "s/return error('asr model weights not loaded')/return '[audio:1.00s voiced=1\/1 dmel80]'/" \
        "${sab}/src/multimodal/vision_media_ext.v"
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-3a ('[audio:' stub) did not trip RED" >&2
        return 1
    fi

    # 26c-3b: sine-wave beep TTS stub
    sab="${tmp}/sab26c_tts_stub"
    cp -r "${green}" "${sab}"
    cat > "${sab}/src/multimodal/vision_media_ext.v" <<'EOF'
module multimodal
pub fn transcribe_audio_asr(wav []u8) !string {
	return error('asr model weights not loaded')
}
pub fn synthesize_tts_lfm3_wav(text string) ![]u8 {
	_ = math.sin(2.0 * math.pi * f0 * ts)
	return []u8{}
}
pub fn run_qwen_image_diffusion(prompt string) ![]u8 {
	return error('diffusion backend not wired')
}
EOF
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-3b (sine-wave beep TTS stub) did not trip RED" >&2
        return 1
    fi

    # 26c-3c: toy SHA-256 diffusion stub
    sab="${tmp}/sab26c_sha_diff"
    cp -r "${green}" "${sab}"
    printf 'fn dit_text_encode(p string) []u8 { return sha256.sum256(p.bytes()) }\n' >> "${sab}/src/multimodal/vision_media_ext.v"
    if check_gate_26c_no_synthetic_fallback_or_stubs "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26c-3c (SHA-256 diffusion stub) did not trip RED" >&2
        return 1
    fi

    # Empty-scan guard: empty dir must fail RED
    sab="${tmp}/sab26_empty"
    mkdir -p "${sab}"
    if check_gate_26_solution_hardening "${sab}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26-empty (missing dirs / 0 files) did not trip RED" >&2
        return 1
    fi

    # 26d Positive control: non-loop sync, dim3(rows,1,1),256 launch, clean run_barrier, capped spawn loop
    local pos26d="${tmp}/pos26d"
    mkdir -p "${pos26d}/kernels/cuda/kv" "${pos26d}/src/server"
    cat > "${pos26d}/kernels/cuda/kv/good.cu" <<'EOF'
void run_good(cudaStream_t s, int rows) {
    my_k<<<dim3((unsigned)rows, 1, 1), 256, 0, s>>>();
    for (int i = 0; i < 4; ++i) {
        my_k<<<rows, 128, 0, s>>>();
    }
    cudaStreamSynchronize(s);
}
EOF
    cat > "${pos26d}/src/server/good_srv.v" <<'EOF'
module server
fn good_barrier(mut h Handler) {
	h.owner.run_barrier(fn () {
		x := 1
		_ = x
	})
}
fn good_bounded_spawn(items []int) {
	batch_cap := 4
	mut s := 0
	for s < items.len {
		mut e := s + batch_cap
		if e > items.len { e = items.len }
		for i := s; i < e; i++ {
			spawn fn [i] () { _ = i }()
		}
		s = e
	}
}
fn good_sem_spawn(conn_sem chan bool) {
	for {
		select {
			conn_sem <- true { }
			else { continue }
		}
		spawn handle_conn()
	}
}
EOF
    if ! check_gate_26d_perf_and_concurrency "${pos26d}" 1; then
        echo "SELF-TEST FAIL: Gate 26d positive control tripped RED" >&2
        return 1
    fi
    echo "  [PASS] Positive control 26d (non-loop sync, 256-thread launch, clean run_barrier, capped/sem spawn): GREEN"

    # 26d-1 sabotage: cudaStreamSynchronize inside for loop
    sab="${tmp}/sab26d_loop_sync"
    cp -r "${pos26d}" "${sab}"
    cat >> "${sab}/kernels/cuda/kv/good.cu" <<'EOF'
void bad(cudaStream_t s) {
    for (int p = 0; p < 4; ++p) {
        cudaStreamSynchronize(s);
    }
}
EOF
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-1 (cudaStreamSynchronize in loop) did not trip RED" >&2
        return 1
    fi

    # 26d-2 sabotage: <<<1, 1>>> and <<<grid, 1>>> launches
    sab="${tmp}/sab26d_1x1"
    cp -r "${pos26d}" "${sab}"
    printf 'void bad(cudaStream_t s) { k<<<1, 1, 0, s>>>(); }\n' >> "${sab}/kernels/cuda/kv/good.cu"
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-2a (<<<1, 1>>>) did not trip RED" >&2
        return 1
    fi
    sab="${tmp}/sab26d_grid1"
    cp -r "${pos26d}" "${sab}"
    printf 'void bad(cudaStream_t s, int g) { k<<<g, 1, 0, s>>>(); }\n' >> "${sab}/kernels/cuda/kv/good.cu"
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-2b (<<<g, 1>>>) did not trip RED" >&2
        return 1
    fi

    # 26d-3 sabotage: put_page( and C.fsync inside run_barrier closure
    sab="${tmp}/sab26d_barrier_put"
    cp -r "${pos26d}" "${sab}"
    printf 'fn bad_b(mut h Handler) { h.owner.run_barrier(fn () { disk.put_page(1, data) }) }\n' >> "${sab}/src/server/good_srv.v"
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-3a (put_page in run_barrier) did not trip RED" >&2
        return 1
    fi
    sab="${tmp}/sab26d_barrier_fsync"
    cp -r "${pos26d}" "${sab}"
    cat >> "${sab}/src/server/good_srv.v" <<'EOF'
fn bad_fsync(mut h Handler, fd int) {
	h.owner.run_barrier(fn [fd] () {
		_ = C.fsync(fd)
	})
}
EOF
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-3b (C.fsync in run_barrier) did not trip RED" >&2
        return 1
    fi

    # 26d-4 sabotage: unbounded spawn inside for loop
    sab="${tmp}/sab26d_spawn_unbounded"
    cp -r "${pos26d}" "${sab}"
    cat >> "${sab}/src/server/good_srv.v" <<'EOF'
fn bad_spawn(items []int) {
	for i := 0; i < items.len; i++ {
		spawn fn [i] () { _ = i }()
	}
}
EOF
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-4 (unbounded spawn in for loop) did not trip RED" >&2
        return 1
    fi

    # 26d nested positive + sabotage (src/server/http/*.v)
    local pos26d_nested="${tmp}/pos26d_nested"
    cp -r "${pos26d}" "${pos26d_nested}"
    mkdir -p "${pos26d_nested}/src/server/http"
    cat > "${pos26d_nested}/src/server/http/clean_nested.v" <<'EOF'
module http
fn nested_barrier(mut h Handler) {
	h.owner.run_barrier(fn () {
		x := 2
		_ = x
	})
}
fn nested_bounded_spawn(items []int) {
	batch_cap := 4
	mut s := 0
	for s < items.len {
		mut e := s + batch_cap
		if e > items.len { e = items.len }
		for i := s; i < e; i++ {
			spawn fn [i] () { _ = i }()
		}
		s = e
	}
}
EOF
    if ! check_gate_26d_perf_and_concurrency "${pos26d_nested}" 1; then
        echo "SELF-TEST FAIL: Positive 26d-nested (clean src/server/http/*.v) tripped RED" >&2
        return 1
    fi
    sab="${tmp}/sab26d_nested_barrier_put"
    cp -r "${pos26d_nested}" "${sab}"
    printf 'fn bad_nb(mut h Handler) { h.owner.run_barrier(fn () { disk.put_page(1, data) }) }\n' > "${sab}/src/server/http/nested_barrier.v"
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-3-nested (put_page in src/server/http/*.v run_barrier) did not trip RED" >&2
        return 1
    fi
    sab="${tmp}/sab26d_nested_spawn"
    cp -r "${pos26d_nested}" "${sab}"
    cat > "${sab}/src/server/http/nested_spawn.v" <<'EOF'
module http
fn bad_nested_spawn(items []int) {
	for i := 0; i < items.len; i++ {
		spawn fn [i] () { _ = i }()
	}
}
EOF
    if check_gate_26d_perf_and_concurrency "${sab}" 1 >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: Sabotage 26d-4-nested (unbounded spawn in src/server/http/*.v) did not trip RED" >&2
        return 1
    fi

    echo "  [PASS] Sabotage 26a-1..7 (mxf4/mxf8/e2m1 family guard, 890 no-#else kernel/wrapper, barrier/launcher occupancy): all 7 fired RED"
    echo "  [PASS] Sabotage 26b-1..4 + nested (reset_for_test route, is_localhost_name SSRF, allow_special interpolation, shard traversal, src/server/http/*): all 6 fired RED"
    echo "  [PASS] Sabotage 26c-1a..c, 2, 3a..c (batch fallthrough, dry_run_verify, swallowed step, audio/TTS/SHA-256 stubs): all 7 fired RED"
    echo "  [PASS] Sabotage 26d-1..4 + nested (loop stream sync, <<<1,1>>>/<<<g,1>>>, run_barrier put_page/C.fsync, unbounded spawn, src/server/http/*): all 8 fired RED"
    echo "  [PASS] Sabotage 26-empty (missing dirs / 0 files): fired RED"
    echo "VERDICT: GATE 26 SELF-TEST GREEN"
    [[ "${_cleanup_self}" -eq 1 ]] && rm -rf "${tmp}"
    return 0
}
