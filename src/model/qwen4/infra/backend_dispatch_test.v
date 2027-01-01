module infra

// Scope: compute backend name parsing, live capability detection, fail-closed
// startup validation, RDNA UMA allocation guard, Vulkan/Seismic/NVRTC/dual-GPU
// preflight blocks, and backend priority selection.
// Targets: backend_from_name, detect_backend_capabilities, validate_backend_startup.
// Invariants: unknown/unavailable backends fail closed; UMA guard never wraps on
// 64-bit overflow and rejects misconfiguration; every enforced preflight blocks.

import cuda
import math
import model.adapters
import os

fn test_backend_from_name_aliases_and_failures() {
	cases := {
		'cuda':         ComputeBackend.cuda
		'CUDA':         ComputeBackend.cuda
		'  cuDa  ':     ComputeBackend.cuda
		'rocm':         ComputeBackend.rocm_hip
		'rocm_hip':     ComputeBackend.rocm_hip
		'hip':          ComputeBackend.rocm_hip
		'metal':        ComputeBackend.metal4
		'metal4':       ComputeBackend.metal4
		'vulkan':       ComputeBackend.vulkan_spirv
		'vulkan_spirv': ComputeBackend.vulkan_spirv
		'spirv':        ComputeBackend.vulkan_spirv
		'sycl':         ComputeBackend.intel_sycl
		'intel_sycl':   ComputeBackend.intel_sycl
		'xdna':         ComputeBackend.amd_xdna
		'amd_xdna':     ComputeBackend.amd_xdna
		'cpu_avx512':   ComputeBackend.cpu_avx512
		'cpu_avx2':     ComputeBackend.cpu_avx2
		'cpu_neon':     ComputeBackend.cpu_neon
		'cpu':          ComputeBackend.cpu_scalar
		'cpu_scalar':   ComputeBackend.cpu_scalar
		'scalar':       ComputeBackend.cpu_scalar
	}
	for name, want in cases {
		got := backend_from_name(name) or { panic('backend_from_name(${name}) failed: ${err}') }
		assert got == want
	}
	if _ := backend_from_name('') {
		assert false, 'empty backend name must fail'
	}
	if _ := backend_from_name('   ') {
		assert false, 'whitespace backend name must fail'
	}
	if _ := backend_from_name('tpu_x') {
		assert false, 'unknown backend name must fail'
	}
	if _ := backend_from_name('cuda2') {
		assert false, 'near-miss backend name must fail'
	}
}

fn test_detect_backend_capabilities_live_probe_contract() {
	catalog := default_backend_catalog()
	caps := detect_backend_capabilities()
	assert caps.len >= 1
	mut saw_scalar := false
	mut seen := map[ComputeBackend]bool{}
	for c in caps {
		assert !(c.backend in seen), 'duplicate backend in detection: ${c.backend}'
		seen[c.backend] = true
		if c.backend == .cpu_scalar {
			saw_scalar = true
			assert c.vendor == 'cpu'
			assert c.max_shared_mem_bytes == 16384
			assert c.warp_size == 1
			assert c.supports_fp8 == false
			assert c.supports_nvfp4 == false
			assert c.supports_nvrtc == false
		}
		mut in_catalog := false
		for base in catalog {
			if base.backend == c.backend {
				in_catalog = true
				assert c.vendor == base.vendor
				assert c.arch_tag == base.arch_tag
				assert c.warp_size == base.warp_size
			}
		}
		assert in_catalog, 'detected backend not in catalog: ${c.backend}'
		if c.backend == .cuda {
			// Live CUDA probe must override catalog fp8/nvrtc claims.
			assert c.supports_fp8 == cuda.supports_fp8_tc()
			assert c.supports_nvrtc == cuda.is_cuda_enabled()
			assert cuda.is_cuda_enabled()
			assert cuda.device_count() > 0
		}
	}
	assert saw_scalar, 'cpu_scalar runtime is always present and must be detected'
}

fn test_validate_backend_startup_fail_closed_negatives() {
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend: 'tpu_x'
	}, 32.0) {
		assert false, 'unknown requested backend must fail'
	}
	// cpu_scalar is guaranteed available and lacks FP8/sufficient SMEM.
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend: 'cpu_scalar'
		require_fp8:       true
	}, 32.0) {
		assert false, 'cpu_scalar cannot satisfy require_fp8'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend: 'cpu_scalar'
		min_smem_bytes:    1 << 30
	}, 32.0) {
		assert false, 'cpu_scalar cannot satisfy oversized min_smem_bytes'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		min_smem_bytes: 1 << 30
	}, 32.0) {
		assert false, 'auto selection must fail when no backend has enough SMEM'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend:     'cpu_scalar'
		vulkan_preflight:      true
		vulkan_smem_bytes:     1024
		vulkan_workgroup_size: 64
	}, 32.0) {
		assert false, 'Vulkan preflight on non-Vulkan backend must fail'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend:     'vulkan_spirv'
		vulkan_preflight:      true
		vulkan_smem_bytes:     0
		vulkan_workgroup_size: 64
	}, 32.0) {
		assert false, 'Vulkan preflight with zero smem must fail (kills log_or)'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend:     'vulkan_spirv'
		vulkan_preflight:      true
		vulkan_smem_bytes:     1024
		vulkan_workgroup_size: 0
	}, 32.0) {
		assert false, 'Vulkan preflight with zero workgroup must fail (kills log_or)'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend: 'cpu_scalar'
		nvrtc_validate:    true
		nvrtc_sm_arch:     120
	}, 32.0) {
		assert false, 'NVRTC validation on cpu_scalar must fail'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend: 'cpu_scalar'
		dual_gpu_validate: true
		dual_gpu_payload:  1024
	}, 32.0) {
		assert false, 'dual-GPU validation on non-CUDA backend must fail'
	}
	if _ := validate_backend_startup(BackendStartupRequest{
		requested_backend:    'cpu_scalar'
		rdna_guard_validate:  true
		rdna_requested_bytes: 1024
	}, 32.0) {
		assert false, 'RDNA UMA guard on non-UMA backend must fail'
	}
	// Seismic negatives.
	bad_seismic := [
		SeismicKernelPlan{
			op:     .gemv_quant
			tile_m: 0
			tile_n: 4
			tile_k: 4
		},
		SeismicKernelPlan{
			op:         .gemv_quant
			tile_m:     4
			tile_n:     4
			tile_k:     4
			smem_bytes: 20000
		},
		SeismicKernelPlan{
			op:           .gemv_quant
			tile_m:       4
			tile_n:       4
			tile_k:       4
			smem_bytes:   1024
			requires_fp8: true
		},
		SeismicKernelPlan{
			op:             .gemv_quant
			tile_m:         4
			tile_n:         4
			tile_k:         4
			smem_bytes:     1024
			requires_nvfp4: true
		},
	]
	for plan in bad_seismic {
		if _ := validate_backend_startup(BackendStartupRequest{
			requested_backend: 'cpu_scalar'
			seismic_validate:  true
			seismic_plan:      plan
		}, 32.0) {
			assert false, 'invalid seismic plan must fail: ${plan}'
		}
	}
}

fn test_validate_backend_startup_valid_decision_fields() {
	req := BackendStartupRequest{
		requested_backend: ' ScalaR '
		seismic_validate:  true
		seismic_plan:      SeismicKernelPlan{
			op:         .rmsnorm_fused
			tile_m:     1
			tile_n:     2
			tile_k:     3
			smem_bytes: 1024
		}
	}
	d := validate_backend_startup(req, 64.0) or { panic(err) }
	assert d.selected.backend == .cpu_scalar
	assert d.selected.vendor == 'cpu'
	assert d.selected.max_shared_mem_bytes == 16384
	assert d.seismic_checked == true
	assert d.vulkan_checked == false
	assert d.uma_checked == false
	assert d.nvrtc_flags.len == 0
	assert d.detected.len >= 1
	mut has_scalar := false
	for b in d.detected {
		if b == .cpu_scalar {
			has_scalar = true
		}
	}
	assert has_scalar

	// Auto selection with explicit requirements returns a candidate that satisfies them.
	d2 := validate_backend_startup(BackendStartupRequest{
		requested_backend: ''
		require_fp8:       false
		min_smem_bytes:    1024
	}, 64.0) or { panic(err) }
	assert d2.selected.max_shared_mem_bytes >= 1024
	mut in_detected := false
	for b in d2.detected {
		if b == d2.selected.backend {
			in_detected = true
		}
	}
	assert in_detected

	// Exercise NVRTC startup flag validation on CPU so the
	// flags.len == 0 || flags[0] == '' guard is actively tested (kills rel_eq).
	nvrtc_flags := validate_nvrtc_startup_flags(120, true, true) or {
		panic('validate_nvrtc_startup_flags failed: ${err}')
	}
	assert nvrtc_flags.len == 4
	assert nvrtc_flags[0] == '--gpu-architecture=compute_120a'
	assert '--use_fast_math' in nvrtc_flags
	assert '-DES_ENABLE_FP8=1' in nvrtc_flags
	if _ := validate_nvrtc_startup_flags(0, false, false) {
		assert false, 'zero sm_arch must fail validate_nvrtc_startup_flags'
	}
	if cuda.is_cuda_enabled() && cuda.device_count() > 0 {
		d_nvrtc := validate_backend_startup(BackendStartupRequest{
			requested_backend: 'cuda'
			nvrtc_validate:    true
			nvrtc_sm_arch:     120
			nvrtc_fast_math:   true
			nvrtc_fp8:         true
		}, 64.0) or { panic('cuda nvrtc validation failed: ${err}') }
		assert d_nvrtc.selected.backend == .cuda
		assert d_nvrtc.nvrtc_flags.len == 4
		assert d_nvrtc.nvrtc_flags[0] == '--gpu-architecture=compute_120a'
		assert '--use_fast_math' in d_nvrtc.nvrtc_flags
		assert '-DES_ENABLE_FP8=1' in d_nvrtc.nvrtc_flags
	}

	// Non-finite UMA host_ram_gib validation is reachable only on a UMA backend;
	// exercise the guard helper directly instead.
	uma := RdnaUmaGuard{
		total_uma_bytes:    u64(24) * 1024 * 1024 * 1024
		os_reserve_bytes:   u64(4) * 1024 * 1024 * 1024
		max_alloc_fraction: 0.85
	}
	limit := u64(20) * 1024 * 1024 * 1024
	assert (uma.check_allocation(0, 0) or { panic(err) }) == true
	assert (uma.check_allocation(limit, 0) or { panic(err) }) == true
	if _ := uma.check_allocation(limit + 1, 0) {
		assert false, 'allocation above UMA limit must be blocked'
	}
	if _ := uma.check_allocation(1, limit) {
		assert false, 'allocation with full current usage must be blocked'
	}
	if _ := uma.check_allocation(~u64(0), 1) {
		assert false, 'overflowing current+requested must be blocked, never wrap to 0'
	}
	if _ := uma.check_allocation(1, ~u64(0)) {
		assert false, 'overflowing current usage must be blocked'
	}
	// Misconfiguration must fail closed.
	bad_total := RdnaUmaGuard{
		total_uma_bytes:  u64(1) << 30
		os_reserve_bytes: u64(1) << 30
	}
	if _ := bad_total.check_allocation(1, 0) {
		assert false, 'total <= reserve must fail closed'
	}
	for frac in [f64(0.0), 1.5, -0.1, math.nan(), math.inf(1)] {
		bad_frac := RdnaUmaGuard{
			total_uma_bytes:    u64(24) * 1024 * 1024 * 1024
			os_reserve_bytes:   u64(4) * 1024 * 1024 * 1024
			max_alloc_fraction: frac
		}
		if _ := bad_frac.check_allocation(1, 0) {
			assert false, 'invalid max_alloc_fraction ${frac} must fail closed'
		}
	}
}

fn test_vulkan_preflight_and_nvrtc_flags_and_seismic_helpers() {
	// Vulkan preflight boundaries.
	assert (vulkan_smem_preflight(49152, 49152, 1024) or { panic(err) }) == true
	assert (vulkan_smem_preflight(1024, 49152, 1) or { panic(err) }) == true
	if _ := vulkan_smem_preflight(1024, 49152, 0) {
		assert false, 'zero workgroup must fail'
	}
	if _ := vulkan_smem_preflight(1024, 49152, 1025) {
		assert false, 'workgroup > 1024 must fail'
	}
	if _ := vulkan_smem_preflight(49153, 49152, 64) {
		assert false, 'SMEM above device max must fail'
	}

	// NVRTC flag generation.
	f120 := build_nvrtc_flags(120, true, true) or { panic(err) }
	assert f120.len == 4
	assert f120[0] == '--gpu-architecture=compute_120a'
	assert f120[1] == '--std=c++20'
	assert '--use_fast_math' in f120
	assert '-DES_ENABLE_FP8=1' in f120
	f89 := build_nvrtc_flags(89, false, false) or { panic(err) }
	assert f89.len == 2
	assert f89[0] == '--gpu-architecture=compute_89'
	f80 := build_nvrtc_flags(80, false, false) or { panic(err) }
	assert f80[0] == '--gpu-architecture=compute_80'
	// Unsupported pre-sm_80 architecture must fail closed instead of silently
	// emitting compute_89 flags.
	if _ := build_nvrtc_flags(70, false, false) {
		assert false, 'sm_70 NVRTC flags must fail closed'
	}
	if _ := build_nvrtc_flags(0, false, false) {
		assert false, 'zero sm_arch NVRTC flags must fail closed'
	}

	// Seismic plan helper direct boundaries on a CPU backend cap.
	cap := BackendCapability{
		backend:              .cpu_scalar
		vendor:               'cpu'
		arch_tag:             'portable_scalar'
		max_shared_mem_bytes: 16384
	}
	validate_seismic_plan(SeismicKernelPlan{
		op:         .moe_route
		tile_m:     2
		tile_n:     2
		tile_k:     2
		smem_bytes: 16384
	}, &cap) or { panic(err) }
	mut seismic_failed := false
	validate_seismic_plan(SeismicKernelPlan{
		op:     .moe_route
		tile_m: 0
		tile_n: 2
		tile_k: 2
	}, &cap) or { seismic_failed = true }
	assert seismic_failed, 'zero tile_m must fail'
}

fn test_select_best_backend_and_dual_gpu_peer_plan() {
	low := BackendCapability{
		backend:              .cpu_scalar
		vendor:               'cpu'
		arch_tag:             'portable_scalar'
		max_shared_mem_bytes: 16384
		priority_score:       10
	}
	mid := BackendCapability{
		backend:              .cpu_avx2
		vendor:               'cpu'
		arch_tag:             'x86_64_avx2'
		max_shared_mem_bytes: 32768
		priority_score:       30
	}
	high := BackendCapability{
		backend:              .rocm_hip
		vendor:               'amd'
		arch_tag:             'gfx1100'
		max_shared_mem_bytes: 65536
		supports_fp8:         true
		priority_score:       85
	}
	caps := [low, mid, high]
	best := select_best_backend(caps, false, 0) or { panic(err) }
	assert best.backend == .rocm_hip
	best_smem := select_best_backend(caps, false, 40000) or { panic(err) }
	assert best_smem.backend == .rocm_hip
	best_fp8 := select_best_backend(caps, true, 32768) or { panic(err) }
	assert best_fp8.backend == .rocm_hip
	if _ := select_best_backend(caps, true, 70000) {
		assert false, 'no backend satisfies fp8+smem'
	}
	if _ := select_best_backend([low, mid], true, 0) {
		assert false, 'no fp8 backend must fail closed'
	}
	// Tie keeps the first catalog entry.
	tie_a := BackendCapability{
		backend:        .cpu_avx2
		priority_score: 30
	}
	tie_b := BackendCapability{
		backend:        .cpu_neon
		priority_score: 30
	}
	tie := select_best_backend([tie_a, tie_b], false, 0) or { panic(err) }
	assert tie.backend == .cpu_avx2

	// Dual-GPU peer plan.
	payload := u64(64) * 1024 * 1024
	p := plan_dual_gpu_peer_graph(0, 1, true, 32.0, payload) or { panic(err) }
	assert p.gpu_a == 0
	assert p.gpu_b == 1
	assert p.use_direct_p2p == true
	assert p.use_peer_cuda_graph == true
	assert p.requires_host_staging == false
	assert p.payload_bytes == payload
	// bytes / (GB/s) -> us: 64MiB / 32GB/s = 2097.152us.
	assert math.abs(p.est_transfer_us - (f64(payload) / 32.0e9) * 1e6) <= 0.01
	h := plan_dual_gpu_peer_graph(0, 1, false, 32.0, payload) or { panic(err) }
	assert h.use_direct_p2p == false
	assert h.use_peer_cuda_graph == false
	assert h.requires_host_staging == true
	// Conservative 12 GB/s bounce: 64MiB / 12GB/s = 5592.405us.
	assert math.abs(h.est_transfer_us - (f64(payload) / 12.0e9) * 1e6) <= 0.01
	if _ := plan_dual_gpu_peer_graph(-1, 1, true, 32.0, payload) {
		assert false, 'negative GPU ordinal must fail'
	}
	if _ := plan_dual_gpu_peer_graph(0, 0, true, 32.0, payload) {
		assert false, 'self peer graph must fail'
	}
	if _ := plan_dual_gpu_peer_graph(0, 1, true, 32.0, 0) {
		assert false, 'zero payload must fail'
	}
}

fn test_cpu_simd_reference_kernels() {
	// Independent oracle for the 4-way unrolled dot and RMSNorm.
	a := [f32(1.0), 2.0, 3.0, 4.0, 5.0, -6.0, 0.5]
	b := [f32(2.0), -1.0, 0.5, 3.0, 4.0, 2.0, -4.0]
	mut oracle := 0.0
	for i in 0 .. a.len {
		oracle += f64(a[i]) * f64(b[i])
	}
	dot := cpu_simd_dot_f32(a, b) or { panic(err) }
	assert math.abs(f64(dot) - oracle) <= 1e-4
	if _ := cpu_simd_dot_f32(a, [f32(1.0)]) {
		assert false, 'dot len mismatch must fail'
	}
	w := [f32(1.0), 0.5, 2.0, 1.0, 0.25, 1.5, 1.0]
	eps := 1e-5
	mut ss := 0.0
	for v in a {
		ss += f64(v) * f64(v)
	}
	inv := 1.0 / math.sqrt(ss / f64(a.len) + eps)
	out := cpu_simd_rmsnorm_f32(a, w, f32(eps)) or { panic(err) }
	for i in 0 .. a.len {
		assert math.abs(f64(out[i]) - f64(a[i]) * inv * f64(w[i])) <= 1e-4
	}
	if _ := cpu_simd_rmsnorm_f32(a, [f32(1.0)], f32(eps)) {
		assert false, 'rmsnorm len mismatch must fail'
	}
	if _ := cpu_simd_rmsnorm_f32([]f32{}, []f32{}, f32(eps)) {
		assert false, 'rmsnorm empty input must fail'
	}
}

fn test_infra_arch_backend_and_kv_coverage() {
	reg := new_default_arch_registry()
	fams := reg.supported_family_ids()
	assert fams.contains('qwen4_exp') && fams.contains('nemochonk')
	assert (validate_mhc_iters(4) or { panic(err) }) == 4
	if _ := validate_mhc_iters(-1) {
		assert false, 'negative mhc iters must fail'
	}
	en, tmp := validate_depth_attn_cfg(true, f32(0.5)) or { panic(err) }
	assert en && tmp == f32(0.5)
	if _, _ := validate_depth_attn_cfg(true, f32(0.0)) {
		assert false, 'non-positive depth attn temp must fail'
	}
	assert is_dense_arch_manifest('llama', 0)
	assert !is_dense_arch_manifest('qwen4_exp', 48)
	assert kv_bytes_per_token_for(4, 2, 128) == u64(12480)
	assert kv_bytes_per_token_for(64, 8, 128) == (u64(64) * u64(8) * u64(64) * u64(100)) / u64(35)

	mut mhc := MhcState{}
	mut mixer := adapters.CrossPassMixer{}
	hc := HyperConnectionSlots{}
	st := mhc.apply_stream_projection(mut mixer, &hc, cuda.StreamPair{}, 0, 0, 0) or { panic(err) }
	assert !st.applied

	// Converged Sinkhorn projection (iters=20, rows=0) verifies max_row_dev/max_col_dev without CUDA DMA.
	mut hc_dummy := f32(0.0)
	hc_live := HyperConnectionSlots{
		streams_f32: &hc_dummy
	}
	mut mhc_ok := MhcState{
		sinkhorn_iters: 20
	}
	mut mixer_ok := adapters.CrossPassMixer{
		mix_weights: [
			[f32(1.0), 0.1, -0.2, 0.3]!,
			[f32(-0.2), 1.0, 0.2, 0.0]!,
			[f32(0.1), -0.1, 1.0, 0.2]!,
			[f32(0.0), 0.2, -0.1, 1.0]!,
		]!
	}
	st_ok := mhc_ok.apply_stream_projection(mut mixer_ok, &hc_live, cuda.StreamPair{}, 0, 0, 4) or {
		panic(err)
	}
	assert !st_ok.applied && st_ok.max_row_dev <= 1e-3 && st_ok.max_col_dev <= 1e-3

	// 1-step Sinkhorn on skewed matrix keeps col_dev~0 while row_dev>>1e-3 (kills || -> &&).
	mut mhc_bad := MhcState{
		sinkhorn_iters: 1
	}
	mut mixer_bad := adapters.CrossPassMixer{
		mix_weights: [
			[f32(10.0), 0.0, 0.0, 0.0]!,
			[f32(10.0), 0.0, 0.0, 0.0]!,
			[f32(0.0), 0.0, 0.0, 0.0]!,
			[f32(0.0), 0.0, 0.0, 0.0]!,
		]!
	}
	mut bad_err := ''
	_ = mhc_bad.apply_stream_projection(mut mixer_bad, &hc_live, cuda.StreamPair{}, 0, 0, 4) or {
		bad_err = err.msg()
		MhcStreamProjectionStats{}
	}
	assert bad_err.contains('not doubly-stochastic')

	env := HostGpuEnvProbe{}
	assert backend_runtime_present_with_env(.rocm_hip, env) == (os.exists('/dev/kfd') || os.exists('/opt/rocm/bin/hipcc'))
	caps := detect_backend_capabilities_with_env(env)
	assert caps.len > 0
	if _ := validate_backend_startup_with_env(BackendStartupRequest{ requested_backend: 'metal4' }, 16.0, env) {
		assert false, 'unavailable backend must fail closed'
	}
}
