// Scope: Unit and sabotage tests for L5.2b gate_scan hardening: O_NOFOLLOW/
// S_ISREG rejection of symlinks and FIFOs in open_mapped_file, SWAR newline
// counter parity vs naive scan, and positive/sabotage checks for UNUSED_IGNORE,
// OMISSION_PLACEHOLDER, MUTEX_ACROSS_IO, and CUDA static safety checks.
module main

import escape
import corpus
import os

fn naive_count_newlines(data []u8) int {
	if data.len == 0 {
		return 0
	}
	mut c := 0
	for b in data {
		if b == `\n` {
			c++
		}
	}
	if data[data.len - 1] != `\n` {
		c++
	}
	return c
}

fn scan_safety_source(rel string, content string) []SafetyFinding {
	ac := new_blocking_io_ac()
	return scan_safety_source_with_ac(rel, content, &ac)
}

fn test_swar_count_newlines_parity() {
	for sz in [0, 1, 7, 8, 9, 63, 64, 255, 256, 2040, 2048, 2055] {
		mut buf := []u8{len: sz}
		for i := 0; i < sz; i++ {
			buf[i] = if i % 5 == 0 { `\n` } else { `x` }
		}
		assert corpus.count_newlines_fast(buf) == naive_count_newlines(buf), 'mismatch at size ${sz}'
		if sz > 0 {
			buf[sz - 1] = `\n`
			assert corpus.count_newlines_fast(buf) == naive_count_newlines(buf), 'trailing nl mismatch at size ${sz}'
		}
	}
}

fn test_open_mapped_file_rejects_symlink_and_dir_and_fifo() {
	dir := os.join_path(os.temp_dir(), 'es_gs_mmap_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	reg := os.join_path(dir, 'ok.v')
	os.write_file(reg, 'line1\nline2\n') or { assert false }
	mut mf := corpus.open_mapped_file(reg) or {
		assert false, 'regular file open failed: ${err}'
		return
	}
	assert corpus.count_newlines_fast(mf.bytes()) == 2
	mf.close()

	sym := os.join_path(dir, 'link.v')
	os.symlink(reg, sym) or { assert false }
	if _ := corpus.open_mapped_file(sym) {
		assert false, 'symlink must be rejected by O_NOFOLLOW'
	}
	if _ := corpus.open_mapped_file(dir) {
		assert false, 'directory must be rejected by S_ISREG'
	}
	fifo := os.join_path(dir, 'pipe.v')
	assert os.exec(['mkfifo', fifo]).exit_code == 0
	if _ := corpus.open_mapped_file(fifo) {
		assert false, 'FIFO must be rejected by S_ISREG without blocking'
	}
}

fn test_safety_lint_positive_and_sabotage() {
	// Clean V source: zero findings.
	clean_v := [
		'module demo',
		'fn good_io(mut mu Mutex) {',
		'\tmu.lock()',
		'\tx := 1',
		'\tmu.unlock()',
		'\t_ = os.read_file("a.txt") or { "" }',
		'\t_ = x',
		'}',
	].join('\n')
	assert scan_safety_source('src/demo/clean.v', clean_v).len == 0

	// Sabotage 1: stale/bare ignore directives.
	bad_ignore := '// nolint\nfn f() {}\n// es-ignore: some-rule\n}\n'
	ihits := scan_safety_source('src/demo/ig.v', bad_ignore)
	assert ihits.len == 2 && ihits[0].code == 'UNUSED_IGNORE' && ihits[1].code == 'UNUSED_IGNORE'

	// Sabotage 2: omission placeholder markers.
	bad_om := '// ...\nfn f() {\n\t// rest unchanged\n}\n'
	ohits := scan_safety_source('src/demo/om.v', bad_om)
	assert ohits.len == 2 && ohits[0].code == 'OMISSION_PLACEHOLDER' && ohits[1].code == 'OMISSION_PLACEHOLDER'

	// Sabotage 3: mutex held across blocking I/O.
	bad_mu := 'fn f(mut mu Mutex) {\n\tmu.lock()\n\t_ = os.read_file("x") or { "" }\n\tmu.unlock()\n}\n'
	mhits := scan_safety_source('src/demo/mu.v', bad_mu)
	assert mhits.len == 1 && mhits[0].code == 'MUTEX_ACROSS_IO'

	// Sabotage 4: CUDA static hazards.
	bad_cu := [
		'__device__ float g_scratch[128];',
		'__global__ void k(float* out, const float* in) {',
		'\tfloat v = __ldg(out[0]);',
		'\tcudaFree(out);',
		'}',
	].join('\n')
	chits := scan_safety_source('kernels/cuda/ops/bad.cu', bad_cu)
	mut codes := map[string]bool{}
	for h in chits {
		codes[h.code] = true
	}
	assert codes['CUDA_DEVICE_SCRATCH']
	assert codes['CUDA_UNSAFE_LDG']
	assert codes['CUDA_UNSAFE_FREE']

	// Teardown helper, cudaFree(nullptr|0), C++ destructor, and scoped rollback/cleanup lambdas pass.
	clean_cu := [
		'void free_buf(float* p) {',
		'\tcudaFree(p);',
		'}',
		'void init_ctx() {',
		'\tcudaFree(nullptr);',
		'\tcudaFree(0);',
		'}',
		'struct BufHolder {',
		'\tfloat* ptr;',
		'\t~BufHolder() {',
		'\t\tcudaFree(ptr);',
		'\t}',
		'};',
		'void do_work(float* p) {',
		'\tauto rollback = [&]() {',
		'\t\tcudaFree(p);',
		'\t};',
		'\tauto cleanup = [&]() {',
		'\t\tcudaFree(p);',
		'\t};',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/ok.cu', clean_cu).len == 0

	// Sabotage: cudaFree AFTER rollback lambda closes in a normal function MUST still fail RED.
	after_lambda_cu := [
		'void do_work(float* p) {',
		'\tauto rollback = [&]() {',
		'\t\treturn;',
		'\t};',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	al_hits := scan_safety_source('kernels/cuda/ops/after_lambda.cu', after_lambda_cu)
	assert al_hits.len == 1 && al_hits[0].code == 'CUDA_UNSAFE_FREE'

	// Namespace wrapper: teardown helper inside `namespace {` passes; unguarded normal fn fails RED.
	ns_cu := [
		'namespace {',
		'inline void es_free_buf_on_dev(int dev, void* ptr) {',
		'\tcudaFree(ptr);',
		'}',
		'void run_kernel(float* ptr) {',
		'\tcudaFree(ptr);',
		'}',
		'}',
	].join('\n')
	ns_hits := scan_safety_source('kernels/cuda/ops/ns.cu', ns_cu)
	assert ns_hits.len == 1 && ns_hits[0].code == 'CUDA_UNSAFE_FREE' && ns_hits[0].line == 6

	// extern "C" wrapper, drain_retired helper, and string literal containing cudaFree(.
	ext_cu := [
		'extern "C" {',
		'int es_cuda_free_tracked(void* p) {',
		'\tcudaFree(p);',
		'\treturn 0;',
		'}',
		'inline size_t es_drain_retired_bufs(void* p) {',
		'\tcudaFree(p);',
		'\treturn 1;',
		'}',
		'void get_slot(void* unused_p, cudaStream_t s) {',
		'\tfprintf(stderr, "demo: cudaFree(unused) failed\\n");',
		'\tcudaMemsetAsync(unused_p, 0, 16, s);',
		'\tcudaFree(unused_p);',
		'}',
		'}',
	].join('\n')
	ext_hits := scan_safety_source('kernels/cuda/ops/ext.cu', ext_cu)
	assert ext_hits.len == 1 && ext_hits[0].code == 'CUDA_UNSAFE_FREE' && ext_hits[0].line == 13, 'expected only line 13 real unsynced cudaFree, got ${ext_hits}'
}

fn test_cuda_pre_launch_rollback_vs_async_uaf() {
	// (1) Pure cudaMalloc OOM/error rollback -> clean.
	oom_cu := [
		'bool alloc_pair(float** out_a, float** out_b) {',
		'\tfloat* a = nullptr; float* b = nullptr;',
		'\tif (cudaMalloc(&a, 64) != cudaSuccess) { return false; }',
		'\tif (cudaMalloc(&b, 64) != cudaSuccess) {',
		'\t\tcudaFree(a);',
		'\t\treturn false;',
		'\t}',
		'\t*out_a = a; *out_b = b;',
		'\treturn true;',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/oom.cu', oom_cu).len == 0

	// (2) Unused race-loser cudaMalloc freed before any async call -> clean.
	race_cu := [
		'void* get_scratch(bool lost) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return nullptr; }',
		'\tvoid* unused_p = nullptr;',
		'\tif (lost) { unused_p = p; }',
		'\tif (unused_p) { cudaFree(unused_p); }',
		'\treturn p;',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/race.cu', race_cu).len == 0

	// (3) cudaMemsetAsync(p, ...) then cudaFree(p) without sync -> RED.
	memset_cu := [
		'void bad_memset(cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tcudaMemsetAsync(p, 0, 64, s);',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	m_hits := scan_safety_source('kernels/cuda/ops/memset_bad.cu', memset_cu)
	assert m_hits.len == 1 && m_hits[0].code == 'CUDA_UNSAFE_FREE' && m_hits[0].line == 5

	// (4) kernel<<<...>>>(p) then cudaFree(p) without sync -> RED.
	launch_cu := [
		'void bad_launch(cudaStream_t s) {',
		'\tfloat* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tk<<<1, 32, 0, s>>>(p);',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	l_hits := scan_safety_source('kernels/cuda/ops/launch_bad.cu', launch_cu)
	assert l_hits.len == 1 && l_hits[0].code == 'CUDA_UNSAFE_FREE' && l_hits[0].line == 5

	// (5) cudaMemcpyAsync(p, ...) then cudaFree(p) without sync -> RED.
	cpy_cu := [
		'void bad_cpy(const void* h, cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tcudaMemcpyAsync(p, h, 64, cudaMemcpyHostToDevice, s);',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	c_hits := scan_safety_source('kernels/cuda/ops/cpy_bad.cu', cpy_cu)
	assert c_hits.len == 1 && c_hits[0].code == 'CUDA_UNSAFE_FREE' && c_hits[0].line == 5

	// (6) Same async ops WITH cudaStreamSynchronize(s) before cudaFree(p) -> clean.
	sync_cu := [
		'void good_sync(const void* h, cudaStream_t s) {',
		'\tfloat* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tcudaMemsetAsync(p, 0, 64, s);',
		'\tcudaMemcpyAsync(p, h, 64, cudaMemcpyHostToDevice, s);',
		'\tk<<<1, 32, 0, s>>>(p);',
		'\tcudaStreamSynchronize(s);',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/sync_ok.cu', sync_cu).len == 0

	// (7) Launch AFTER sync re-taints and fires RED; (8) alias taint fires RED.
	resync_cu := [
		'void bad_resync(cudaStream_t s) {',
		'\tfloat* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tcudaStreamSynchronize(s);',
		'\tk<<<1, 32, 0, s>>>(p);',
		'\tfloat* alias_p = p;',
		'\tcudaFree(alias_p);',
		'}',
	].join('\n')
	r_hits := scan_safety_source('kernels/cuda/ops/resync_bad.cu', resync_cu)
	assert r_hits.len == 1 && r_hits[0].code == 'CUDA_UNSAFE_FREE' && r_hits[0].line == 7
}

fn test_cuda_cublas_call_token_and_if_else_branch_taint() {
	// Variable names containing cublas/cudnn/nccl must NOT taint after sync.
	var_name_cu := [
		'void ok_cublas_var(cudaStream_t s) {',
		'\tfloat* cublas_x_buf = nullptr;',
		'\tfloat* cudnn_y_buf = nullptr;',
		'\tfloat* nccl_z_buf = nullptr;',
		'\tif (cudaMalloc(&cublas_x_buf, 64) != cudaSuccess) { return; }',
		'\tif (cudaMalloc(&cudnn_y_buf, 64) != cudaSuccess) { cudaFree(cublas_x_buf); return; }',
		'\tif (cudaMalloc(&nccl_z_buf, 64) != cudaSuccess) { cudaFree(cublas_x_buf); cudaFree(cudnn_y_buf); return; }',
		'\tcudaStreamSynchronize(s);',
		'\tcudaFree(cublas_x_buf);',
		'\tcudaFree(cudnn_y_buf);',
		'\tcudaFree(nccl_z_buf);',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/var_ok.cu', var_name_cu).len == 0

	// Real cublasGemmEx(...) call MUST invalidate prior sync and taint -> RED.
	cublas_call_cu := [
		'void bad_cublas_call(cublasHandle_t h, cudaStream_t s) {',
		'\tfloat* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tcudaStreamSynchronize(s);',
		'\tcublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, nullptr, p, CUDA_R_32F, 1, p, CUDA_R_32F, 1, nullptr, p, CUDA_R_32F, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	cb_hits := scan_safety_source('kernels/cuda/ops/cublas_bad.cu', cublas_call_cu)
	assert cb_hits.len == 1 && cb_hits[0].code == 'CUDA_UNSAFE_FREE' && cb_hits[0].line == 6, 'expected cublasGemmEx taint RED, got ${cb_hits}'

	// Sibling if/else: taint in `if` must NOT leak into `else` -> clean.
	sibling_cu := [
		'void ok_sibling(bool win, cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tif (win) {',
		'\t\tcudaMemsetAsync(p, 0, 64, s);',
		'\t} else {',
		'\t\tcudaFree(p);',
		'\t}',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/sibling_ok.cu', sibling_cu).len == 0

	// Next-line `else {` and `else if` sibling branches stay isolated, while post-if merge is RED.
	elseif_merge_cu := [
		'void elseif_and_merge(bool a, bool b, cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tif (a) {',
		'\t\tcudaMemsetAsync(p, 0, 64, s);',
		'\t}',
		'\telse if (b) {',
		'\t\tcudaFree(p);',
		'\t}',
		'\telse {',
		'\t\tcudaFree(p);',
		'\t}',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	em_hits := scan_safety_source('kernels/cuda/ops/elseif_merge.cu', elseif_merge_cu)
	assert em_hits.len == 1 && em_hits[0].code == 'CUDA_UNSAFE_FREE' && em_hits[0].line == 13, 'expected only post-if merge line 13 RED, got ${em_hits}'

	// Single-line if/else sibling clean; post-if without else MUST stay RED.
	inline_sibling_cu := [
		'void ok_inline(bool win, cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tif (win) { cudaMemsetAsync(p, 0, 64, s); } else { cudaFree(p); }',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/inline_ok.cu', inline_sibling_cu).len == 0

	post_if_cu := [
		'void bad_post_if(bool win, cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tif (win) {',
		'\t\tcudaMemsetAsync(p, 0, 64, s);',
		'\t}',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	pi_hits := scan_safety_source('kernels/cuda/ops/post_if_bad.cu', post_if_cu)
	assert pi_hits.len == 1 && pi_hits[0].code == 'CUDA_UNSAFE_FREE' && pi_hits[0].line == 7, 'expected post-if merge line 7 RED, got ${pi_hits}'

	// Conditional sync inside `if` without `else` must NOT prove unconditional sync.
	cond_sync_cu := [
		'void bad_cond_sync(bool do_sync, cudaStream_t s) {',
		'\tvoid* p = nullptr;',
		'\tif (cudaMalloc(&p, 64) != cudaSuccess) { return; }',
		'\tcudaMemsetAsync(p, 0, 64, s);',
		'\tif (do_sync) {',
		'\t\tcudaStreamSynchronize(s);',
		'\t}',
		'\tcudaFree(p);',
		'}',
	].join('\n')
	cs_hits := scan_safety_source('kernels/cuda/ops/cond_sync_bad.cu', cond_sync_cu)
	assert cs_hits.len == 1 && cs_hits[0].code == 'CUDA_UNSAFE_FREE' && cs_hits[0].line == 8, 'expected conditional sync line 8 RED, got ${cs_hits}'

	// Multi-line `if (cudaMalloc(...) != cudaSuccess || ...)` rollback lambda stays clean.
	ml_oom_cu := [
		'struct S { float* a; float* b; };',
		'bool alloc_s(S& sc) {',
		'\tif (cudaMalloc(&sc.a, 64) != cudaSuccess ||',
		'\t\tcudaMalloc(&sc.b, 64) != cudaSuccess) {',
		'\t\tauto free_p = [](auto*& p) {',
		'\t\t\tif (p) { cudaFree(p); p = nullptr; }',
		'\t\t};',
		'\t\tfree_p(sc.a);',
		'\t\tfree_p(sc.b);',
		'\t\treturn false;',
		'\t}',
		'\treturn true;',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/ml_oom_ok.cu', ml_oom_cu).len == 0
}

fn test_cuda_struct_method_sync_does_not_leak_to_siblings() {
	// Sibling method A syncing inside `struct Foo` MUST NOT grant `fn_has_sync` to method B.
	leak_cu := [
		'struct Foo {',
		'\tstatic cudaError_t sync_stream_before_free(cudaStream_t s) {',
		'\t\treturn cudaStreamSynchronize(s);',
		'\t}',
		'\tvoid bad_sibling(void* p) {',
		'\t\tcudaFree(p);',
		'\t}',
		'};',
	].join('\n')
	hits := scan_safety_source('kernels/cuda/ops/struct_leak.cu', leak_cu)
	assert hits.len == 1 && hits[0].code == 'CUDA_UNSAFE_FREE' && hits[0].line == 6, 'expected sibling method line 6 RED, got ${hits}'

	// Calling a helper by name is NOT silently exempted; inline sync inside the method is clean.
	helper_call_cu := [
		'namespace es {',
		'struct Bar {',
		'\tstatic cudaError_t sync_stream_before_free(cudaStream_t s) {',
		'\t\treturn cudaStreamSynchronize(s);',
		'\t}',
		'\tvoid calls_helper(void* p, cudaStream_t s) {',
		'\t\tif (sync_stream_before_free(s) == cudaSuccess) {',
		'\t\t\tcudaFree(p);',
		'\t\t}',
		'\t}',
		'\tvoid inline_sync(void* p, cudaStream_t s) {',
		'\t\tcudaStreamSynchronize(s);',
		'\t\tcudaFree(p);',
		'\t}',
		'};',
		'}',
	].join('\n')
	h_hits := scan_safety_source('kernels/cuda/ops/struct_helper.cu', helper_call_cu)
	assert h_hits.len == 1 && h_hits[0].code == 'CUDA_UNSAFE_FREE' && h_hits[0].line == 8, 'expected helper-call line 8 RED (no fake exemption) and inline_sync clean, got ${h_hits}'
}

fn test_cuda_grow_predicate_not_treated_as_error_branch() {
	// Generic grow predicate `if (need > cap || !buf)` MUST NOT mask unsynced cudaFree(old_buf).
	grow_cu := [
		'void grow_bad(size_t need, size_t cap, float* buf, float* old_buf) {',
		'\tfloat* tmp = nullptr;',
		'\tif (cudaMalloc(&tmp, need * sizeof(float)) != cudaSuccess) { return; }',
		'\tif (need > cap || !buf) {',
		'\t\tcudaFree(old_buf);',
		'\t}',
		'}',
	].join('\n')
	g_hits := scan_safety_source('kernels/cuda/ops/grow_bad.cu', grow_cu)
	assert g_hits.len == 1 && g_hits[0].code == 'CUDA_UNSAFE_FREE' && g_hits[0].line == 5, 'expected grow predicate line 5 RED, got ${g_hits}'

	// Real standalone `if (!buf)` allocation-failure rollback stays clean when untainted.
	null_rb_cu := [
		'bool alloc_with_null_check(float* buf) {',
		'\tfloat* a = nullptr;',
		'\tif (cudaMalloc(&a, 64) != cudaSuccess) { return false; }',
		'\tif (!buf) {',
		'\t\tcudaFree(a);',
		'\t\treturn false;',
		'\t}',
		'\treturn true;',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cuda/ops/null_rb_ok.cu', null_rb_cu).len == 0

	// Real `if (!buf)` MUST still fire RED if `a` was already used asynchronously without sync.
	null_rb_bad_cu := [
		'bool alloc_null_after_async(float* buf, cudaStream_t s) {',
		'\tfloat* a = nullptr;',
		'\tif (cudaMalloc(&a, 64) != cudaSuccess) { return false; }',
		'\tcudaMemsetAsync(a, 0, 64, s);',
		'\tif (!buf) {',
		'\t\tcudaFree(a);',
		'\t\treturn false;',
		'\t}',
		'\treturn true;',
		'}',
	].join('\n')
	nb_hits := scan_safety_source('kernels/cuda/ops/null_rb_bad.cu', null_rb_bad_cu)
	assert nb_hits.len == 1 && nb_hits[0].code == 'CUDA_UNSAFE_FREE' && nb_hits[0].line == 6, 'expected tainted if (!buf) line 6 RED, got ${nb_hits}'
}

fn test_rca_t_skip_line_sha256_file_and_atomic_copy_verified() {
	assert escape.rca_t_skip_line('cur_sha="\$(sha256_file "\${repo}/bin/engine-synthesis")"')
	assert escape.rca_t_skip_line('sha256_file "\${repo}/bin/engine-synthesis"')
	assert escape.rca_t_skip_line('atomic_copy_verified "\${src}" "\${repo}/bin/engine-synthesis"')
	assert escape.rca_t_skip_line('if atomic_copy_verified "\${src}" "\${dst}" "0755" >/dev/null; then')
	// Sabotage: real un-detached launch MUST NOT be skipped.
	assert !escape.rca_t_skip_line('./bin/engine-synthesis --port 8888 &')
	assert !escape.rca_t_skip_line('bin/engine-synthesis --serve')
	assert !escape.rca_t_skip_line('evil="\$(bin/engine-synthesis --serve)"')
}

fn test_banned_c_funcs_positive_and_sabotage() {
	clean_c := [
		'// strcpy(dst, src);',
		'/* sprintf(buf, "%s", x); */',
		'const char* s = "gets(buf)";',
		'void ok(char* dst, const char* src, size_t n) {',
		'\tmy_strcpy(dst, src);',
		'\tobj.strcpy(dst, src);',
		'\tptr->strcat(dst, src);',
		'\tsnprintf(dst, n, "%s", src);',
		'}',
	].join('\n')
	assert scan_safety_source('kernels/cpu/clean.c', clean_c).len == 0

	bad_c := [
		'void bad(char* dst, const char* src) {',
		'\tsprintf(dst, "%s", src);',
		'\tstrcpy(dst, src);',
		'\tstrcat(dst, src);',
		'\tgets(dst);',
		'}',
	].join('\n')
	chits := scan_safety_source('kernels/cpu/bad.c', bad_c)
	assert chits.len == 4, 'expected 4 BANNEDFUNC hits, got ${chits.len}: ${chits}'
	for h in chits {
		assert h.code == 'BANNEDFUNC'
	}

	// V source: os.getwd() is allowed; explicit C.strcpy() MUST fail RED.
	clean_v := 'module demo\nimport os\nfn f() string { return os.getwd() }\n'
	assert scan_safety_source('src/demo/cwd.v', clean_v).len == 0
	bad_v := 'module demo\nfn f(a &char, b &char) {\n\tC.strcpy(a, b)\n}\n'
	vhits := scan_safety_source('src/demo/bad_c.v', bad_v)
	assert vhits.len == 1 && vhits[0].code == 'BANNEDFUNC' && vhits[0].line == 3
}
