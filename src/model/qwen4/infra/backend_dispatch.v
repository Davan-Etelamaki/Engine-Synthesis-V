module infra

import cuda
import math
import os

// D5-18: Multi-vendor GPU/NPU/CPU backends (AMD ROCm/HIP + RDNA UMA guard, Apple Metal 4,
// Vulkan SPIR-V + static SMEM preflight, Intel SYCL, AMD XDNA, AVX-512/AVX2/NEON SIMD CPU,
// Seismic DSL, runtime NVRTC) & dual-GPU peer CUDA graphs.

pub enum ComputeBackend {
	cuda
	rocm_hip
	metal4
	vulkan_spirv
	intel_sycl
	amd_xdna
	cpu_avx512
	cpu_avx2
	cpu_neon
	cpu_scalar
}

pub struct BackendCapability {
pub mut:
	backend              ComputeBackend
	vendor               string
	arch_tag             string
	max_shared_mem_bytes u32
	warp_size            u32
	supports_fp8         bool
	supports_bf16        bool
	supports_nvfp4       bool
	supports_peer_graphs bool
	is_uma               bool
	uma_budget_bytes     u64
	supports_nvrtc       bool
	priority_score       int
}

pub struct RdnaUmaGuard {
pub:
	total_uma_bytes    u64
	os_reserve_bytes   u64
	max_alloc_fraction f64 = 0.85
}

pub enum SeismicOpKind {
	gemv_quant
	rmsnorm_fused
	flash_attn
	moe_route
	gdn_recur
}

pub struct SeismicKernelPlan {
pub:
	op             SeismicOpKind
	tile_m         u32
	tile_n         u32
	tile_k         u32
	smem_bytes     u32
	requires_fp8   bool
	requires_nvfp4 bool
}

pub struct DualGpuPeerGraphPlan {
pub:
	gpu_a                 int
	gpu_b                 int
	use_direct_p2p        bool
	use_peer_cuda_graph   bool
	payload_bytes         u64
	est_transfer_us       f64
	requires_host_staging bool
}

pub fn default_backend_catalog() []BackendCapability {
	return [
		BackendCapability{
			backend:              .cuda
			vendor:               'nvidia'
			arch_tag:             'sm_120a'
			max_shared_mem_bytes: 232448
			warp_size:            32
			supports_fp8:         true
			supports_bf16:        true
			supports_nvfp4:       true
			supports_peer_graphs: true
			supports_nvrtc:       true
			priority_score:       100
		},
		BackendCapability{
			backend:              .rocm_hip
			vendor:               'amd'
			arch_tag:             'gfx1100'
			max_shared_mem_bytes: 65536
			warp_size:            32
			supports_fp8:         true
			supports_bf16:        true
			is_uma:               true
			uma_budget_bytes:     u64(24) * 1024 * 1024 * 1024
			priority_score:       85
		},
		BackendCapability{
			backend:              .metal4
			vendor:               'apple'
			arch_tag:             'apple_gpu_family9'
			max_shared_mem_bytes: 32768
			warp_size:            32
			supports_bf16:        true
			is_uma:               true
			uma_budget_bytes:     u64(64) * 1024 * 1024 * 1024
			priority_score:       80
		},
		BackendCapability{
			backend:              .vulkan_spirv
			vendor:               'khronos'
			arch_tag:             'spirv_1_6'
			max_shared_mem_bytes: 49152
			warp_size:            32
			supports_bf16:        true
			priority_score:       70
		},
		BackendCapability{
			backend:              .intel_sycl
			vendor:               'intel'
			arch_tag:             'xe2_hpg'
			max_shared_mem_bytes: 131072
			warp_size:            16
			supports_fp8:         true
			supports_bf16:        true
			priority_score:       75
		},
		BackendCapability{
			backend:              .amd_xdna
			vendor:               'amd_npu'
			arch_tag:             'xdna2'
			max_shared_mem_bytes: 65536
			warp_size:            16
			supports_bf16:        true
			is_uma:               true
			uma_budget_bytes:     u64(16) * 1024 * 1024 * 1024
			priority_score:       65
		},
		BackendCapability{
			backend:              .cpu_avx512
			vendor:               'cpu'
			arch_tag:             'x86_64_avx512'
			max_shared_mem_bytes: 32768
			warp_size:            16
			supports_bf16:        true
			priority_score:       40
		},
		BackendCapability{
			backend:              .cpu_avx2
			vendor:               'cpu'
			arch_tag:             'x86_64_avx2'
			max_shared_mem_bytes: 32768
			warp_size:            8
			priority_score:       30
		},
		BackendCapability{
			backend:              .cpu_neon
			vendor:               'cpu'
			arch_tag:             'aarch64_neon'
			max_shared_mem_bytes: 32768
			warp_size:            4
			supports_bf16:        true
			priority_score:       30
		},
		BackendCapability{
			backend:              .cpu_scalar
			vendor:               'cpu'
			arch_tag:             'portable_scalar'
			max_shared_mem_bytes: 16384
			warp_size:            1
			priority_score:       10
		},
	]
}

pub fn select_runtime_backend(sm_arch int) BackendCapability {
	cat := default_backend_catalog()
	if sm_arch >= 80 {
		return BackendCapability{
			backend:              .cuda
			vendor:               'nvidia'
			arch_tag:             if sm_arch >= 120 { 'sm_120a' } else { 'sm_${sm_arch}' }
			max_shared_mem_bytes: if sm_arch >= 120 { u32(232448) } else { u32(101376) }
			warp_size:            32
			supports_fp8:         sm_arch >= 89
			supports_bf16:        true
			supports_nvfp4:       sm_arch >= 120
			supports_peer_graphs: sm_arch >= 80
			supports_nvrtc:       true
			priority_score:       100
		}
	}
	return cat[cat.len - 1]
}

pub fn select_best_backend(available []BackendCapability, needs_fp8 bool, min_smem_bytes u32) !BackendCapability {
	mut best := BackendCapability{}
	mut found := false
	for b in available {
		if needs_fp8 && !b.supports_fp8 {
			continue
		}
		if b.max_shared_mem_bytes < min_smem_bytes {
			continue
		}
		if !found || b.priority_score > best.priority_score {
			best = b
			found = true
		}
	}
	if !found {
		return error('no compute backend satisfies needs_fp8=${needs_fp8} min_smem=${min_smem_bytes}')
	}
	return best
}

// check_allocation enforces AMD RDNA UMA memory headroom so GPU allocations cannot starve OS RAM.
pub fn (g &RdnaUmaGuard) check_allocation(requested_bytes u64, current_used_bytes u64) !bool {
	if math.is_nan(g.max_alloc_fraction) || math.is_inf(g.max_alloc_fraction, 0)
		|| g.max_alloc_fraction <= 0.0 || g.max_alloc_fraction > 1.0 {
		return error('RDNA UMA guard misconfigured: max_alloc_fraction=${g.max_alloc_fraction} must be finite in (0, 1]')
	}
	if g.total_uma_bytes <= g.os_reserve_bytes {
		return error('RDNA UMA guard misconfigured: total=${g.total_uma_bytes} <= reserve=${g.os_reserve_bytes}')
	}
	usable := g.total_uma_bytes - g.os_reserve_bytes
	cap_by_frac := u64(f64(g.total_uma_bytes) * g.max_alloc_fraction)
	limit := if usable < cap_by_frac { usable } else { cap_by_frac }
	if requested_bytes > limit || current_used_bytes > limit - requested_bytes {
		return error('RDNA UMA guard blocked allocation: used(${current_used_bytes}) + req(${requested_bytes}) > limit(${limit})')
	}
	return true
}

// vulkan_smem_preflight statically verifies Vulkan SPIR-V shared memory & workgroup bounds
// before vkCreateComputePipelines to prevent driver crashes.
pub fn vulkan_smem_preflight(kernel_smem_bytes u32, device_max_smem_bytes u32, workgroup_size u32) !bool {
	if workgroup_size == 0 || workgroup_size > 1024 {
		return error('Vulkan preflight rejected invalid workgroup_size=${workgroup_size}')
	}
	if kernel_smem_bytes > device_max_smem_bytes {
		return error('Vulkan static SMEM preflight failed: kernel=${kernel_smem_bytes}B > device_max=${device_max_smem_bytes}B')
	}
	return true
}

pub fn validate_seismic_plan(plan SeismicKernelPlan, cap &BackendCapability) ! {
	if plan.tile_m == 0 || plan.tile_n == 0 || plan.tile_k == 0 {
		return error('Seismic plan requires non-zero tile dimensions')
	}
	if plan.smem_bytes > cap.max_shared_mem_bytes {
		return error('Seismic kernel smem ${plan.smem_bytes}B exceeds ${cap.arch_tag} limit ${cap.max_shared_mem_bytes}B')
	}
	if plan.requires_fp8 && !cap.supports_fp8 {
		return error('Seismic kernel requires FP8 unsupported on ${cap.arch_tag}')
	}
	if plan.requires_nvfp4 && !cap.supports_nvfp4 {
		return error('Seismic kernel requires NVFP4 unsupported on ${cap.arch_tag}')
	}
}

pub fn build_nvrtc_flags(sm_arch int, fast_math bool, use_fp8 bool) ![]string {
	if sm_arch < 80 {
		return error('unsupported NVRTC sm_arch=${sm_arch}: engine requires sm_80 or newer CUDA hardware')
	}
	arch := if sm_arch >= 120 { 'compute_120a' } else { 'compute_${sm_arch}' }
	mut flags := ['--gpu-architecture=${arch}', '--std=c++20']
	if fast_math {
		flags << '--use_fast_math'
	}
	if use_fp8 {
		flags << '-DES_ENABLE_FP8=1'
	}
	return flags
}

// CPU SIMD-friendly reference kernels (4-way unrolled dot product & RMSNorm).
pub fn cpu_simd_dot_f32(a []f32, b []f32) !f32 {
	if a.len != b.len {
		return error('cpu_simd_dot_f32 len mismatch: ${a.len} != ${b.len}')
	}
	mut s0 := f64(0.0)
	mut s1 := f64(0.0)
	mut s2 := f64(0.0)
	mut s3 := f64(0.0)
	mut i := 0
	for i + 4 <= a.len {
		s0 += f64(a[i]) * f64(b[i])
		s1 += f64(a[i + 1]) * f64(b[i + 1])
		s2 += f64(a[i + 2]) * f64(b[i + 2])
		s3 += f64(a[i + 3]) * f64(b[i + 3])
		i += 4
	}
	mut tail := f64(0.0)
	for i < a.len {
		tail += f64(a[i]) * f64(b[i])
		i++
	}
	return f32((s0 + s1) + (s2 + s3) + tail)
}

pub fn cpu_simd_rmsnorm_f32(x []f32, w []f32, eps f32) ![]f32 {
	if x.len == 0 || x.len != w.len {
		return error('cpu_simd_rmsnorm_f32 invalid len: x=${x.len} w=${w.len}')
	}
	mut ss := f64(0.0)
	for v in x {
		ss += f64(v) * f64(v)
	}
	inv_rms := f64(1.0) / math.sqrt(ss / f64(x.len) + f64(eps))
	mut out := []f32{len: x.len}
	for i := 0; i < x.len; i++ {
		out[i] = f32(f64(x[i]) * inv_rms * f64(w[i]))
	}
	return out
}

// plan_dual_gpu_peer_graph validates a dual-GPU peer transfer topology and selects direct
// peer CUDA Graph memcpy vs host-staged fallback.
pub fn plan_dual_gpu_peer_graph(gpu_a int, gpu_b int, p2p_accessible bool, link_bw_gbps f64, payload_bytes u64) !DualGpuPeerGraphPlan {
	if gpu_a < 0 || gpu_b < 0 {
		return error('negative GPU ordinal in peer graph plan: (${gpu_a}, ${gpu_b})')
	}
	if gpu_a == gpu_b {
		return error('dual-GPU peer graph cannot link GPU ${gpu_a} to itself')
	}
	if payload_bytes == 0 {
		return error('dual-GPU peer graph requires non-zero payload_bytes')
	}
	eff_bw := if p2p_accessible && link_bw_gbps > 0.0 {
		link_bw_gbps
	} else {
		12.0 // conservative host-staged PCIe bounce GB/s
	}
	// bytes / (GB/s) -> nanoseconds; divide by 1000 -> microseconds
	est_us := (f64(payload_bytes) / (eff_bw * 1e9)) * 1e6
	return DualGpuPeerGraphPlan{
		gpu_a:                 gpu_a
		gpu_b:                 gpu_b
		use_direct_p2p:        p2p_accessible
		use_peer_cuda_graph:   p2p_accessible
		payload_bytes:         payload_bytes
		est_transfer_us:       est_us
		requires_host_staging: !p2p_accessible
	}
}

// ---- Startup capability detection & fail-closed backend selection ----

pub struct BackendStartupRequest {
pub:
	requested_backend     string
	require_fp8           bool
	min_smem_bytes        u32
	vulkan_preflight      bool
	vulkan_smem_bytes     u32
	vulkan_workgroup_size u32
	seismic_validate      bool
	seismic_plan          SeismicKernelPlan
	nvrtc_validate        bool
	nvrtc_fast_math       bool
	nvrtc_fp8             bool
	nvrtc_sm_arch         int
	dual_gpu_validate     bool
	dual_gpu_a            int
	dual_gpu_b            int
	dual_gpu_payload      u64
	rdna_guard_validate   bool
	rdna_requested_bytes  u64
}

pub struct BackendStartupDecision {
pub mut:
	selected        BackendCapability
	detected        []ComputeBackend
	vulkan_checked  bool
	seismic_checked bool
	nvrtc_flags     []string
	peer_plan       DualGpuPeerGraphPlan
	uma_checked     bool
}

pub struct HostGpuEnvProbe {
pub:
	vk_icd_filenames string
	sycl_home        string
}

pub fn backend_runtime_present_with_env(b ComputeBackend, env HostGpuEnvProbe) bool {
	match b {
		.cuda {
			return cuda.is_cuda_enabled() && cuda.device_count() > 0
		}
		.rocm_hip {
			return os.exists('/dev/kfd') || os.exists('/opt/rocm/bin/hipcc')
		}
		.metal4 {
			$if macos {
				return true
			} $else {
				return false
			}
		}
		.vulkan_spirv {
			if env.vk_icd_filenames.len > 0 {
				return true
			}
			return os.exists('/usr/share/vulkan/icd.d') || os.exists('/etc/vulkan/icd.d')
		}
		.intel_sycl {
			return os.exists('/opt/intel/oneapi') || env.sycl_home.len > 0
		}
		.amd_xdna {
			return os.exists('/dev/accel') || os.exists('/dev/xdna')
		}
		.cpu_avx512 {
			return cpu_flag_present('avx512f')
		}
		.cpu_avx2 {
			return cpu_flag_present('avx2')
		}
		.cpu_neon {
			return cpu_flag_present('asimd') || cpu_flag_present('neon')
		}
		.cpu_scalar {
			return true
		}
	}
}

fn cpu_flag_present(flag string) bool {
	txt := os.read_file('/proc/cpuinfo') or {
		eprintln('[backend_dispatch] WARN: read /proc/cpuinfo failed: ${err}')
		return false
	}
	for line in txt.split_into_lines() {
		low := line.to_lower().trim_space()
		if low.starts_with('features') || low.starts_with('flags') {
			for tok in low.all_after(':').fields() {
				if tok == flag {
					return true
				}
			}
		}
	}
	return false
}

pub fn backend_from_name(name string) !ComputeBackend {
	low := name.trim_space().to_lower()
	if low.len == 0 {
		return error('empty backend name')
	}
	return match low {
		'cuda' { ComputeBackend.cuda }
		'rocm', 'rocm_hip', 'hip' { ComputeBackend.rocm_hip }
		'metal', 'metal4' { ComputeBackend.metal4 }
		'vulkan', 'vulkan_spirv', 'spirv' { ComputeBackend.vulkan_spirv }
		'intel_sycl', 'sycl' { ComputeBackend.intel_sycl }
		'amd_xdna', 'xdna' { ComputeBackend.amd_xdna }
		'cpu_avx512' { ComputeBackend.cpu_avx512 }
		'cpu_avx2' { ComputeBackend.cpu_avx2 }
		'cpu_neon' { ComputeBackend.cpu_neon }
		'cpu', 'cpu_scalar', 'scalar' { ComputeBackend.cpu_scalar }
		else {
			error('unknown backend name: ${name} (expected cuda|rocm_hip|metal4|vulkan_spirv|intel_sycl|amd_xdna|cpu_avx512|cpu_avx2|cpu_neon|cpu_scalar)')
		}
	}
}

// detect_backend_capabilities returns only backends whose runtime is actually
// present on this host, using live probes (CUDA runtime, /dev/kfd, Vulkan ICD
// directories, /proc/cpuinfo ISA flags, etc.). No capability is assumed.
pub fn detect_backend_capabilities_with_env(env HostGpuEnvProbe) []BackendCapability {
	mut out := []BackendCapability{}
	for b in default_backend_catalog() {
		if !backend_runtime_present_with_env(b.backend, env) {
			continue
		}
		mut cap := b
		if cap.backend == .cuda {
			cap.supports_fp8 = cuda.supports_fp8_tc()
			cap.supports_nvrtc = cuda.is_cuda_enabled()
		}
		out << cap
	}
	return out
}

pub fn detect_backend_capabilities() []BackendCapability {
	return detect_backend_capabilities_with_env(HostGpuEnvProbe{})
}

fn backend_cap_by_kind(caps []BackendCapability, kind ComputeBackend) ?BackendCapability {
	for c in caps {
		if c.backend == kind {
			return c
		}
	}
	return none
}

fn backend_name(kind ComputeBackend) string {
	return match kind {
		.cuda { 'cuda' }
		.rocm_hip { 'rocm_hip' }
		.metal4 { 'metal4' }
		.vulkan_spirv { 'vulkan_spirv' }
		.intel_sycl { 'intel_sycl' }
		.amd_xdna { 'amd_xdna' }
		.cpu_avx512 { 'cpu_avx512' }
		.cpu_avx2 { 'cpu_avx2' }
		.cpu_neon { 'cpu_neon' }
		.cpu_scalar { 'cpu_scalar' }
	}
}

// validate_nvrtc_startup_flags validates positive sm_arch and verifies that
// build_nvrtc_flags returns a non-empty flag list with a non-empty arch entry.
fn validate_nvrtc_startup_flags(sm_arch int, fast_math bool, fp8 bool) ![]string {
	if sm_arch <= 0 {
		return error('NVRTC validation requires positive sm_arch, got ${sm_arch}')
	}
	flags := build_nvrtc_flags(sm_arch, fast_math, fp8)!
	if flags.len == 0 || flags[0] == '' {
		return error('NVRTC flag generation returned empty flags')
	}
	return flags
}

// validate_backend_startup resolves the requested backend against live host
// capability detection and validates every configured backend-specific option
// fail-closed (Vulkan SMEM preflight, Seismic plan, NVRTC flags, dual-GPU peer
// graph, RDNA UMA allocation guard).
pub fn validate_backend_startup(req BackendStartupRequest, host_ram_gib f64) !BackendStartupDecision {
	return validate_backend_startup_with_env(req, host_ram_gib, HostGpuEnvProbe{})
}

pub fn validate_backend_startup_with_env(req BackendStartupRequest, host_ram_gib f64, env HostGpuEnvProbe) !BackendStartupDecision {
	caps := detect_backend_capabilities_with_env(env)
	if caps.len == 0 {
		return error('no compute backend runtime detected on this host')
	}
	mut detected := []ComputeBackend{cap: caps.len}
	for c in caps {
		detected << c.backend
	}
	mut selected := BackendCapability{}
	if req.requested_backend.trim_space().len > 0 {
		want := backend_from_name(req.requested_backend)!
		selected = backend_cap_by_kind(caps, want) or {
			mut names := []string{}
			for d in detected {
				names << backend_name(d)
			}
			return error('requested backend ${backend_name(want)} is unavailable on this host (detected: ${names.join(', ')})')
		}
	} else {
		selected = select_best_backend(caps, req.require_fp8, req.min_smem_bytes)!
	}
	if req.require_fp8 && !selected.supports_fp8 {
		return error('backend ${backend_name(selected.backend)} does not support FP8 (required by configuration)')
	}
	if selected.max_shared_mem_bytes < req.min_smem_bytes {
		return error('backend ${backend_name(selected.backend)} max shared mem ${selected.max_shared_mem_bytes}B < required ${req.min_smem_bytes}B')
	}
	mut decision := BackendStartupDecision{
		selected: selected
		detected: detected
	}
	if req.vulkan_preflight {
		if selected.backend != .vulkan_spirv {
			return error('Vulkan SMEM preflight requires selected backend vulkan_spirv, got ${backend_name(selected.backend)}')
		}
		if req.vulkan_smem_bytes == 0 || req.vulkan_workgroup_size == 0 {
			return error('Vulkan SMEM preflight requires non-zero shared memory and workgroup size')
		}
		vulkan_smem_preflight(req.vulkan_smem_bytes, selected.max_shared_mem_bytes, req.vulkan_workgroup_size)!
		decision.vulkan_checked = true
	}
	if req.seismic_validate {
		validate_seismic_plan(req.seismic_plan, &selected)!
		decision.seismic_checked = true
	}
	if req.nvrtc_validate {
		if !selected.supports_nvrtc {
			return error('NVRTC flag generation requested but backend ${backend_name(selected.backend)} has no NVRTC runtime')
		}
		decision.nvrtc_flags = validate_nvrtc_startup_flags(req.nvrtc_sm_arch, req.nvrtc_fast_math,
			req.nvrtc_fp8)!
	}
	if req.dual_gpu_validate {
		if selected.backend != .cuda {
			return error('dual-GPU peer graph requires CUDA backend, got ${backend_name(selected.backend)}')
		}
		devs := cuda.device_count()
		if devs < 2 {
			return error('dual-GPU peer graph requires >=2 CUDA devices, detected ${devs}')
		}
		if req.dual_gpu_a < 0 || req.dual_gpu_b < 0 || req.dual_gpu_a >= devs || req.dual_gpu_b >= devs {
			return error('dual-GPU peer graph ordinals (${req.dual_gpu_a}, ${req.dual_gpu_b}) out of range for ${devs} device(s)')
		}
		p2p := selected.supports_peer_graphs && devs >= 2
		decision.peer_plan = plan_dual_gpu_peer_graph(req.dual_gpu_a, req.dual_gpu_b, p2p, 0.0, req.dual_gpu_payload)!
	}
	if req.rdna_guard_validate {
		if !selected.is_uma {
			return error('RDNA UMA guard requested but selected backend ${backend_name(selected.backend)} is not a UMA backend')
		}
		if selected.uma_budget_bytes == 0 {
			return error('RDNA UMA guard requires a detected UMA budget (backend ${backend_name(selected.backend)})')
		}
		if math.is_nan(host_ram_gib) || math.is_inf(host_ram_gib, 0) || host_ram_gib < 0.0 {
			return error('RDNA UMA guard requires finite non-negative host_ram_gib, got ${host_ram_gib}')
		}
		host_bytes := u64(host_ram_gib * f64(u64(1) << 30))
		mut reserve := host_bytes / 10
		const_min := u64(4) * 1024 * 1024 * 1024
		if reserve < const_min {
			reserve = const_min
		}
		guard := RdnaUmaGuard{
			total_uma_bytes:  selected.uma_budget_bytes
			os_reserve_bytes: reserve
		}
		guard.check_allocation(req.rdna_requested_bytes, 0)!
		decision.uma_checked = true
	}
	return decision
}
