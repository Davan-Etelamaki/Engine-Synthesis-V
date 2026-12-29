# Scope: Positive-control and sabotage negative-control proofs for GPU contract Gates 17-24.
# Hard-zero compliance (zero legacy_gpu_debt.baseline grandfathering).
# Pure bash/awk implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.

set -o pipefail
run_runtime_safety_self_tests() {
    local td
    td="$(mktemp -d)"
    es_gates_register_tmp "${td}"

    # Shared clean positive-control fixture covering Gates 17-24
    local pos="${td}/pos"
    mkdir -p "${pos}/kernels/cuda/nemochonk" "${pos}/kernels/cuda/gemv" "${pos}/kernels/cuda/ops" \
        "${pos}/src/model" "${pos}/src/cuda" "${pos}/src/server" "${pos}/src/cognition" \
        "${pos}/tests/cuda/ops" "${pos}/scripts"

    cat > "${pos}/kernels/cuda/gemv/clean_runtime.cu" <<'EOF'
__device__ float g_wide_splitk_buf[16];
__device__ __constant__ float kCleanConstTab[4] = {0.0f, 1.0f, 2.0f, 3.0f};
__device__ __forceinline__ int32_t wide_atom_add_acq_rel_gpu(int32_t* p, int32_t v) {
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
float* get_clean_buf(cudaStream_t s) {
    static void* ws_ptrs[16][16] = {};
    (void)ws_ptrs;
    float* p = nullptr;
    if (cudaGetSymbolAddress((void**)&p, g_wide_splitk_buf) != cudaSuccess) return nullptr;
    return p;
}
__global__ void clean_k(int32_t* done) {
    __threadfence_block();
    __threadfence();
    wide_atom_add_acq_rel_gpu(done, 1);
}
bool clean_cublas_locked(void* api_ptr, cudaStream_t stream) {
    static std::mutex mu;
    static cublasLtHandle_t handles[16] = {};
    std::lock_guard<std::mutex> lock(mu);
    (void)handles; (void)api_ptr;
    cublasLtMatmul(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, stream);
    return true;
}
EOF
    cat > "${pos}/kernels/cuda/nemochonk/clean_scratch.cu" <<'EOF'
struct CleanScratch {
    struct Retired { void* ptr; Retired* next; };
    void* ptr = nullptr;
    size_t cap = 0;
    bool pinned_by_graph = false;
    Retired* retired = nullptr;
};
void* get_clean_scratch(CleanScratch& s, size_t need, bool capturing) {
    if (s.cap < need || !s.ptr) {
        if (capturing) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) return nullptr;
        if (s.ptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void)cudaFree(p);
                return nullptr;
            }
            if (s.pinned_by_graph) s.retired = new CleanScratch::Retired{s.ptr, s.retired};
            else (void)cudaFree(s.ptr);
            s.pinned_by_graph = false;
        }
        s.ptr = p;
        s.cap = need;
    }
    if (capturing) s.pinned_by_graph = true;
    return s.ptr;
}
void* init_once_clean(void*& d_a, void*& d_b, size_t n) {
    if (cudaMalloc(&d_a, n) != cudaSuccess ||
        cudaMalloc(&d_b, n) != cudaSuccess) {
        if (d_a) { cudaFree(d_a); d_a = nullptr; }
        if (d_b) { cudaFree(d_b); d_b = nullptr; }
        return nullptr;
    }
    return d_a;
}
EOF
    cat > "${pos}/Makefile" <<'EOF'
MAKEFLAGS += -j$(JOBS)
$(OUT_BIN): src/main.v bin/libes_kernels.so
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; v -o "$$tmp" src && mv -f "$$tmp" $@
bin/libes_kernels.so: build/lib/libes_kernels.so
	@tmp="$@.tmp.$$$$"; trap 'rm -f "$$tmp"' EXIT; cp -f $< "$$tmp" && mv -f "$$tmp" $@
	@printf '%s\n' a b | xargs -P 4 -I{} echo {}
check-c:
	@printf '%s\n' a.h | xargs -P 4 -I{} echo {}
test-cuda:
	@printf '%s\n' t1 | xargs -P 4 -I{} echo {}
test-model-gpu:
	@printf '%s\n' g1 | xargs -P 4 -I{} echo {}
EOF
    cat > "${pos}/src/model/nemochonk_proj_keep.v" <<'EOF'
module model
fn (mut m Qwen4ExpModel) ensure_nemochonk_proj_keep_slot(sid int, stride int) ! {
	if old_cap > 0 {
		m.nc.verify_graph.invalidate_captured()
		m.nc.verify_graph_captured.clear()
	}
	for p in m.nc.proj_keep_q[sid] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}
fn (mut m Qwen4ExpModel) free_nc_helper(p voidptr) {
	cuda.free_device(p)
}
fn nc_grow_dsa_buffer(old_ptr voidptr, new_bytes u64) !voidptr {
	new_ptr := cuda.malloc_device(new_bytes)!
	cuda.free_device(old_ptr)
	return new_ptr
}
fn (mut m Qwen4ExpModel) alloc_with_rollback(n u64) !voidptr {
	p := cuda.malloc_device(n)!
	nc_check(cuda.memset_async(p, 0, n, m.streams.compute), 'm') or {
		cuda.free_device(p)
		return err
	}
	return p
}
EOF
    mkdir -p "${pos}/src/model/nemochonk" "${pos}/src/model/qwen4/infra"
    cat > "${pos}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
module infra
fn kst_clean_priv() ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	q := cuda.malloc_device(64)!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('warn')
		}
		cuda.free_device(p)
		cuda.stream_destroy(s)
	}
	defer { cuda.stream_synchronize(s); cuda.free_device(q) }
}
EOF
    cat > "${pos}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" <<'EOF'
// Scope: Positive-control MTP lifecycle oracle fixture.
module model
fn test_mtp_oracle() {
	// Independent sequential stride=1 reference oracle.
	lh_before := [1]
	lh_after := [1]
	v_last_h := [1]
	assert lh_after == lh_before
	assert lh_after == v_last_h
}
EOF
    cat > "${pos}/src/cuda/ffi_nemochonk_gdp_dsa_batched_gpu_test.v" <<'EOF'
// Scope: Positive-control GDP/DSA oracle fixture.
module cuda
fn test_gdp_oracle() {
	rel_l2 := nc_gd_rel_l2_f32([f32(1.0)], [f32(1.0)], 1, 'ok')
	assert rel_l2 < 1e-4
}
EOF
    cat > "${pos}/tests/cuda/ops/test_clean_oracle.cu" <<'EOF'
// Scope: Clean CUDA oracle test fixture.
int main() { return 0; }
EOF
    cat > "${pos}/src/server/clean_server.v" <<'EOF'
module server
fn handle_clean() ![]int {
	toks := propose_clean_draft()!
	hit := loop_guard.push_text_and_check('ok')
	if hit { return []int{} }
	return toks
}
EOF
    cat > "${pos}/src/cognition/clean_think.v" <<'EOF'
module cognition
fn has_think(s string) bool {
	return s.contains('<think>') || s.contains('</think>') || s.contains('[THINK]') || s.contains('[/THINK]')
}
EOF

    # Positive controls for Gates 17-24
    check_gate_17_stream_isolated_device_globals "${pos}" || { echo "SELF-TEST FAIL: Gate 17 positive control failed" >&2; return 1; }
    check_gate_18_gpu_fence_before_gpu_atomic "${pos}" || { echo "SELF-TEST FAIL: Gate 18 positive control failed" >&2; return 1; }
    check_gate_19_makefile_parallel_atomic "${pos}" || { echo "SELF-TEST FAIL: Gate 19 positive control failed" >&2; return 1; }
    check_gate_20_cuda_scratch_graph_retire "${pos}" || { echo "SELF-TEST FAIL: Gate 20 positive control failed" >&2; return 1; }
    check_gate_21_v_free_device_graph_invalidate "${pos}" || { echo "SELF-TEST FAIL: Gate 21 positive control failed" >&2; return 1; }
    check_gate_22_independent_oracle "${pos}" || { echo "SELF-TEST FAIL: Gate 22 positive control failed" >&2; return 1; }
    check_gate_23_host_static_handle_desc_guard "${pos}" || { echo "SELF-TEST FAIL: Gate 23 positive control failed" >&2; return 1; }
    check_gate_24_no_swallows_and_think_dialect "${pos}" || { echo "SELF-TEST FAIL: Gate 24 positive control failed" >&2; return 1; }

    # Gate 17 sabotages (including whole-repo ops/ directory + baseline shrink-only / forbidden nemochonk debt)
    local s17a="${td}/s17a"; cp -r "${pos}" "${s17a}"
    printf '\n__device__ float g_bad_scratch[64];\n' >> "${s17a}/kernels/cuda/ops/bad.cu"
    if check_gate_17_stream_isolated_device_globals "${s17a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 17a (whole-repo un-keyed __device__ global in ops/) did not fire RED" >&2; return 1
    fi

    local s17b="${td}/s17b"; cp -r "${pos}" "${s17b}"
    printf '\nstatic void* ws_ptrs[16] = {};\n' >> "${s17b}/kernels/cuda/gemv/bad_ws.cu"
    if check_gate_17_stream_isolated_device_globals "${s17b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 17b (per-device-only ws_ptrs[16]) did not fire RED" >&2; return 1
    fi

    local s17c="${td}/s17c"; cp -r "${pos}" "${s17c}"
    printf '\n__global__ void bad_acc() { g_wide_splitk_buf[0] = 1.0f; }\n' >> "${s17c}/kernels/cuda/gemv/bad_acc.cu"
    if check_gate_17_stream_isolated_device_globals "${s17c}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 17c (direct access to allow-listed symbol) did not fire RED" >&2; return 1
    fi

    # Hard-zero compliance: even if legacy_gpu_debt.baseline exists, Gate 17 must FAIL RED on any violation.
    local s17base="${td}/s17base"; cp -r "${pos}" "${s17base}"
    printf '\n__device__ float g_legacy_ops[4];\n' >> "${s17base}/kernels/cuda/ops/legacy.cu"
    printf 'gate17:kernels/cuda/ops/legacy.cu:g_legacy_ops\n' > "${s17base}/scripts/legacy_gpu_debt.baseline"
    if check_gate_17_stream_isolated_device_globals "${s17base}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 17d (legacy_gpu_debt.baseline grandfathering) did not fire RED" >&2; return 1
    fi
    rm -f "${s17base}/scripts/legacy_gpu_debt.baseline"
    if check_gate_17_stream_isolated_device_globals "${s17base}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 17e (un-keyed __device__ global without baseline) did not fire RED" >&2; return 1
    fi

    # Gate 18 sabotages
    local s18a="${td}/s18a"; cp -r "${pos}" "${s18a}"
    cat > "${s18a}/kernels/cuda/nemochonk/bad_fence.cu" <<'EOF'
__global__ void bad_fence_k(int32_t* done) {
    __threadfence_block();
    nc_atom_add_acq_rel_gpu(done, 1);
}
EOF
    if check_gate_18_gpu_fence_before_gpu_atomic "${s18a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 18a did not fire RED" >&2; return 1
    fi

    local s18b="${td}/s18b"; cp -r "${pos}" "${s18b}"
    cat > "${s18b}/kernels/cuda/ops/bad_fence_ptx.cu" <<'EOF'
__global__ void bad_ptx_k(int32_t* done) {
    __threadfence_block();
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n" : "=r"(x) : "l"(done), "r"(1) : "memory");
}
EOF
    if check_gate_18_gpu_fence_before_gpu_atomic "${s18b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 18b did not fire RED" >&2; return 1
    fi

    # Gate 19 sabotages (including SKIP_WIRING_GATES bypass)
    local s19a="${td}/s19a"; cp -r "${pos}" "${s19a}"
    sed -i '/MAKEFLAGS/d' "${s19a}/Makefile"
    if check_gate_19_makefile_parallel_atomic "${s19a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 19a (missing MAKEFLAGS -j) did not fire RED" >&2; return 1
    fi

    local s19b="${td}/s19b"; cp -r "${pos}" "${s19b}"
    sed -i 's/xargs -P 4 -I{} echo {}/sh -c "echo t1"/' "${s19b}/Makefile"
    if check_gate_19_makefile_parallel_atomic "${s19b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 19b (missing xargs -P) did not fire RED" >&2; return 1
    fi

    local s19c="${td}/s19c"; cp -r "${pos}" "${s19c}"
    sed -i 's|@tmp="\$@.tmp\.\$\$\$\$"; trap .* mv -f "\$\$tmp" \$@|v -o $@ src|' "${s19c}/Makefile"
    if check_gate_19_makefile_parallel_atomic "${s19c}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 19c (non-atomic link) did not fire RED" >&2; return 1
    fi

    local s19d="${td}/s19d"; cp -r "${pos}" "${s19d}"
    printf '\nbuild:\n\t@if [ "$${SKIP_WIRING_GATES:-0}" != "1" ]; then ./scripts/check_compliance.sh; fi\n' >> "${s19d}/Makefile"
    if check_gate_19_makefile_parallel_atomic "${s19d}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 19d (SKIP_WIRING_GATES bypass) did not fire RED" >&2; return 1
    fi

    local s19e="${td}/s19e"; cp -r "${pos}" "${s19e}"
    mkdir -p "${s19e}/scripts/bench"
    printf '#!/usr/bin/env bash\nif [[ "${ESV_SKIP_PERF_FLOOR:-0}" != "1" ]]; then echo ok; fi\n' > "${s19e}/scripts/bench/bad_skip.sh"
    if check_gate_19_makefile_parallel_atomic "${s19e}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 19e (ESV_SKIP_PERF_FLOOR in scripts/) did not fire RED" >&2; return 1
    fi

    # Gate 20 sabotages (including whole-repo ops/ directory)
    local s20a="${td}/s20a"; cp -r "${pos}" "${s20a}"
    cat > "${s20a}/kernels/cuda/ops/bad_scratch.cu" <<'EOF'
void* get_bad_scratch(CleanScratch& s, size_t need) {
    if (s.cap < need || !s.ptr) {
        void* p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) return nullptr;
        if (s.ptr) { (void)cudaFree(s.ptr); }
        s.ptr = p; s.cap = need;
    }
    return s.ptr;
}
EOF
    if check_gate_20_cuda_scratch_graph_retire "${s20a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 20a (un-pinned cudaFree(s.ptr) in ops/) did not fire RED" >&2; return 1
    fi

    local s20b="${td}/s20b"; cp -r "${pos}" "${s20b}"
    cat > "${s20b}/kernels/cuda/gemv/bad_static.cu" <<'EOF'
void* get_bad_static(size_t need) {
    static void* g_buf = nullptr;
    static size_t g_cap = 0;
    if (g_cap < need || !g_buf) {
        void* p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) return nullptr;
        if (g_buf) { (void)cudaFree(g_buf); }
        g_buf = p; g_cap = need;
    }
    return g_buf;
}
EOF
    if check_gate_20_cuda_scratch_graph_retire "${s20b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 20b (un-pinned static cudaFree) did not fire RED" >&2; return 1
    fi

    # Gate 21 sabotages (including whole-repo non-nemochonk src/model/*.v)
    local s21a="${td}/s21a"; cp -r "${pos}" "${s21a}"
    sed -i '/invalidate_captured/d' "${s21a}/src/model/nemochonk_proj_keep.v"
    if check_gate_21_v_free_device_graph_invalidate "${s21a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21a (un-invalidated proj_keep grow) did not fire RED" >&2; return 1
    fi

    local s21b="${td}/s21b"; cp -r "${pos}" "${s21b}"
    cat > "${s21b}/src/model/other_bad_grow.v" <<'EOF'
module model
fn (mut m OtherModel) ensure_bad_buf(need u64) ! {
	new_buf := cuda.malloc_device(need)!
	if m.bad_buf != unsafe { nil } { cuda.free_device(m.bad_buf) }
	m.bad_buf = new_buf
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21b (whole-repo un-invalidated ensure_bad_buf) did not fire RED" >&2; return 1
    fi

    local s21c="${td}/s21c"; cp -r "${pos}" "${s21c}"
    cat >> "${s21c}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
fn kst_no_create(s cuda.Stream) ! {
	p := cuda.malloc_device(64)!
	defer {
		cuda.stream_synchronize(s)
		cuda.free_device(p)
	}
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21c}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21c (kst_* missing stream_create) did not fire RED" >&2; return 1
    fi

    local s21d="${td}/s21d"; cp -r "${pos}" "${s21d}"
    cat >> "${s21d}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
fn kst_no_sync() ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	cuda.stream_synchronize(s)
	defer {
		cuda.free_device(p)
	}
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21d}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21d (kst_* missing stream_synchronize inside defer) did not fire RED" >&2; return 1
    fi

    local s21e="${td}/s21e"; cp -r "${pos}" "${s21e}"
    cat >> "${s21e}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
fn kst_bad_order() ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	defer {
		cuda.free_device(p)
		cuda.stream_synchronize(s)
	}
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21e}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21e (kst_* free_device before stream_synchronize) did not fire RED" >&2; return 1
    fi

    local s21f="${td}/s21f"; cp -r "${pos}" "${s21f}"
    cat >> "${s21f}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
fn kst_no_defer() ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	cuda.stream_synchronize(s)
	cuda.free_device(p)
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21f}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21f (kst_* without defer) did not fire RED" >&2; return 1
    fi

    local s21g="${td}/s21g"; cp -r "${pos}" "${s21g}"
    cat > "${s21g}/src/model/other_selftest.v" <<'EOF'
module model
fn kst_wrong_file() ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	defer {
		cuda.stream_synchronize(s)
		cuda.free_device(p)
	}
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21g}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21g (kst_* outside kernel_selftest_cli.v) did not fire RED" >&2; return 1
    fi

    local s21h="${td}/s21h"; cp -r "${pos}" "${s21h}"
    cat >> "${s21h}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
fn kst_cond_sync(ok bool) ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	defer {
		if ok {
			cuda.stream_synchronize(s)
		}
		cuda.free_device(p)
	}
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21h}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21h (kst_* conditional stream_synchronize) did not fire RED" >&2; return 1
    fi

    local s21i="${td}/s21i"; cp -r "${pos}" "${s21i}"
    cat >> "${s21i}/src/model/qwen4/infra/kernel_selftest_cli.v" <<'EOF'
fn helper_free() ! {
	s := cuda.stream_create_non_blocking()
	p := cuda.malloc_device(64)!
	defer {
		cuda.stream_synchronize(s)
		cuda.free_device(p)
	}
}
EOF
    if check_gate_21_v_free_device_graph_invalidate "${s21i}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 21i (non-kst_ fn in kernel_selftest_cli.v) did not fire RED" >&2; return 1
    fi

    # Gate 22 sabotages (circular assert without oracle + missing anchor)
    local s22a="${td}/s22a"; cp -r "${pos}" "${s22a}"
    cat > "${s22a}/src/model/bad_circ_gpu_test.v" <<'EOF'
// Scope: Circular self-compare sabotage fixture.
module model
fn test_circ() {
	assert state_after == state_before
}
EOF
    if check_gate_22_independent_oracle "${s22a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 22a (circular assert without independent oracle) did not fire RED" >&2; return 1
    fi

    local s22b="${td}/s22b"; cp -r "${pos}" "${s22b}"
    mkdir -p "${s22b}/src/model/nemochonk"
    cat > "${s22b}/src/model/nemochonk/nemochonk_mtp_lifecycle_gpu_test.v" <<'EOF'
// Scope: Stripped oracle anchor sabotage.
module model
fn test_mtp() { assert true }
EOF
    if check_gate_22_independent_oracle "${s22b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 22b (missing MTP sequential reference oracle) did not fire RED" >&2; return 1
    fi

    # Gate 23 sabotages (per-device handle/descriptor cache unlocked during matmul)
    local s23a="${td}/s23a"; cp -r "${pos}" "${s23a}"
    cat > "${s23a}/kernels/cuda/ops/bad_lt.cu" <<'EOF'
bool bad_lt_call(cudaStream_t stream) {
    static cublasLtHandle_t handles[16] = {};
    (void)handles;
    cublasLtMatmul(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, stream);
    return true;
}
EOF
    if check_gate_23_host_static_handle_desc_guard "${s23a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 23a (unlocked static cublasLtHandle_t[16]) did not fire RED" >&2; return 1
    fi

    local s23b="${td}/s23b"; cp -r "${pos}" "${s23b}"
    cat > "${s23b}/kernels/cuda/gemv/bad_unlocked.cu" <<'EOF'
bool bad_unlocked_plan(cudaStream_t stream) {
    static std::mutex mu;
    static PlanCacheEntry plan_cache[64];
    std::unique_lock<std::mutex> lock(mu);
    (void)plan_cache;
    lock.unlock();
    cublasLtMatmul(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, stream);
    return true;
}
EOF
    if check_gate_23_host_static_handle_desc_guard "${s23b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 23b (unlocked static PlanCacheEntry during matmul) did not fire RED" >&2; return 1
    fi

    # Gate 24 sabotages (silent swallow, discarded loop_guard, single-dialect <think>)
    local s24a="${td}/s24a"; cp -r "${pos}" "${s24a}"
    cat > "${s24a}/src/model/bad_swallow.v" <<'EOF'
module model
fn f() { _ = propose_mtp_draft() or { []int{} } }
EOF
    if check_gate_24_no_swallows_and_think_dialect "${s24a}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 24a (silent or { []int{} } swallow) did not fire RED" >&2; return 1
    fi

    local s24b="${td}/s24b"; cp -r "${pos}" "${s24b}"
    cat > "${s24b}/src/server/bad_loop_guard.v" <<'EOF'
module server
fn f() { loop_guard.push_text_and_check('abc') }
EOF
    if check_gate_24_no_swallows_and_think_dialect "${s24b}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 24b (discarded loop_guard.push_text_and_check) did not fire RED" >&2; return 1
    fi

    local s24c="${td}/s24c"; cp -r "${pos}" "${s24c}"
    cat > "${s24c}/src/cognition/bad_think.v" <<'EOF'
module cognition
fn is_think(s string) bool { return s.contains('<think>') || s.contains('</think>') }
EOF
    if check_gate_24_no_swallows_and_think_dialect "${s24c}" 2>/dev/null; then
        echo "SELF-TEST FAIL: Sabotage 24c (single-dialect <think> without [THINK]/[/THINK]) did not fire RED" >&2; return 1
    fi

    echo "  [PASS] Positive controls 17-24: all 8 stayed GREEN"
    echo "  [PASS] Sabotage 17a-17e (whole-repo global, ws_ptrs[16], direct symbol, stale baseline, forbidden nemochonk debt): all fired RED"
    echo "  [PASS] Sabotage 18a-18b (__threadfence_block before GPU-scope atomics): all fired RED"
    echo "  [PASS] Sabotage 19a-19e (missing -j, serial xargs, non-atomic link, SKIP_WIRING_GATES, scripts/ ESV_SKIP_PERF_FLOOR): all fired RED"
    echo "  [PASS] Sabotage 20a-20b (whole-repo un-pinned cudaFree in grow): all fired RED"
    echo "  [PASS] Sabotage 21a-21i (un-invalidated proj_keep, ensure_bad_buf, kst_* private-stream negative arms): all fired RED"
    echo "  [PASS] Sabotage 22a-22b (circular assert without oracle + missing MTP oracle anchor): all fired RED"
    echo "  [PASS] Sabotage 23a-23b (unlocked static cublasLtHandle_t[16] + PlanCacheEntry unlocked matmul): all fired RED"
    echo "  [PASS] Sabotage 24a-24c (silent or { []int{} }, discarded loop_guard, single-dialect <think>): all fired RED"
    echo "VERDICT: SELF-TEST GREEN (Gates 1-24)"
    return 0
}
