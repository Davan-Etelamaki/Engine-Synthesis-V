// Hardware-agnostic CUDA driver probing and JSON hardware spec round-trip.
module planner

import json2
import os

#flag linux -ldl
#include <dlfcn.h>

fn C.dlopen(filename &char, flags int) voidptr
fn C.dlsym(handle voidptr, symbol &char) voidptr
fn C.dlclose(handle voidptr) int

const hp_rtld_lazy = 1
const hp_rtld_local = 0
const hp_rtld_noload = 4

// CUDA driver CUdevice_attribute constants.
const cu_attr_max_threads_per_sm = 39
const cu_attr_multiprocessor_count = 16
const cu_attr_warp_size = 10
const cu_attr_clock_rate = 13
const cu_attr_memory_clock_rate = 36
const cu_attr_global_mem_bus_width = 37
const cu_attr_l2_cache_size = 38
const cu_attr_cc_major = 75
const cu_attr_cc_minor = 76
const cu_attr_max_smem_per_sm = 81
const cu_attr_max_regs_per_sm = 82
const cu_attr_max_smem_per_block_optin = 97

type FnCuInit = fn (flags u32) int
type FnCuDeviceGetCount = fn (count &int) int
type FnCuDeviceGet = fn (dev &int, ordinal int) int
type FnCuDeviceGetName = fn (name &char, len int, dev int) int
type FnCuDeviceGetAttribute = fn (pi &int, attrib int, dev int) int

pub struct HardwareSpec {
pub mut:
	arch                       string
	device_index               int
	device_name                string
	cc_major                   int
	cc_minor                   int
	sms                        int
	smem_per_sm_bytes          int
	optin_smem_per_block_bytes int
	regs_per_sm                int
	max_threads_per_sm         int
	warp_size                  int = 32
	l2_bytes                   i64
	sm_clock_khz               i64
	mem_clock_khz              i64
	mem_bus_width_bits         int
	mem_bw_gbs                 f64
	mem_bw_overridden          bool
	tc_fp16_flops_per_sm_cycle f64
	tc_fp8_flops_per_sm_cycle  f64
	tc_fp4_flops_per_sm_cycle  f64
	has_fp8_tc                 bool
	has_fp4_tc                 bool
	peak_fp16_tflops           f64
	peak_fp8_tflops            f64
	peak_fp4_tflops            f64
	fingerprint                string
	source                     string
	warnings                   []string
}

fn derive_isa_tc_caps(cc_major int, cc_minor int) (f64, f64, f64, bool, bool, string) {
	if cc_major < 7 {
		return 0.0, 0.0, 0.0, false, false, 'unknown/legacy ISA sm_${cc_major}${cc_minor}: TC FLOPs defaulted to 0; supply --hw-spec JSON override'
	}
	if cc_major == 7 {
		return 512.0, 0.0, 0.0, false, false, ''
	}
	if cc_major == 8 {
		// Ampere/Ada ISA class: FP16 TC only in generic baseline table (tc_fp4_flops = 0.0).
		fp16 := if cc_minor == 0 { 2048.0 } else { 1024.0 }
		return fp16, 0.0, 0.0, false, false, ''
	}
	if cc_major == 9 {
		return 4096.0, 8192.0, 0.0, true, false, ''
	}
	if cc_major == 10 {
		return 4096.0, 8192.0, 16384.0, true, true, ''
	}
	if cc_major == 12 {
		return 2048.0, 4096.0, 8192.0, true, true, ''
	}
	return 2048.0, 4096.0, 8192.0, true, true, 'WARNING: unrecognized future ISA sm_${cc_major}${cc_minor}; using cc>=10 baseline TC FLOPs/SM/cycle — override via --hw-spec JSON'
}

fn recompute_peak_tflops(mut spec HardwareSpec) {
	cycles_per_s := f64(spec.sm_clock_khz) * 1e3
	sms_f := f64(spec.sms)
	spec.peak_fp16_tflops = (sms_f * cycles_per_s * spec.tc_fp16_flops_per_sm_cycle) / 1e12
	spec.peak_fp8_tflops = (sms_f * cycles_per_s * spec.tc_fp8_flops_per_sm_cycle) / 1e12
	spec.peak_fp4_tflops = (sms_f * cycles_per_s * spec.tc_fp4_flops_per_sm_cycle) / 1e12
	spec.has_fp8_tc = spec.tc_fp8_flops_per_sm_cycle > 0.0
	spec.has_fp4_tc = spec.tc_fp4_flops_per_sm_cycle > 0.0
	spec.fingerprint = hardware_spec_fingerprint(spec, 'hw_spec')
}

fn compute_peak_mem_bw_gbs(mem_clock_khz i64, bus_width_bits int) f64 {
	if mem_clock_khz <= 0 || bus_width_bits <= 0 {
		return 0.0
	}
	return (f64(mem_clock_khz) * 1e3 * 2.0 * (f64(bus_width_bits) / 8.0)) / 1e9
}

fn cu_get_attr(fn_attr FnCuDeviceGetAttribute, dev int, attr int, name string) !int {
	mut val := 0
	rc := fn_attr(&val, attr, dev)
	if rc != 0 {
		return error('cuDeviceGetAttribute(${name}=${attr}) failed on device ${dev}: rc=${rc}')
	}
	return val
}

pub fn probe_hardware_live(device_idx int, mem_bw_gbs_override f64) !HardwareSpec {
	mut h := C.dlopen(c'libcuda.so.1', hp_rtld_lazy | hp_rtld_local | hp_rtld_noload)
	mut owns_handle := false
	if h == unsafe { nil } {
		h = C.dlopen(c'libcuda.so.1', hp_rtld_lazy | hp_rtld_local)
		owns_handle = h != unsafe { nil }
	}
	if h == unsafe { nil } {
		return error('libcuda.so.1 unavailable; pass --hw-spec <path> for offline modeling')
	}
	defer {
		if owns_handle {
			_ = C.dlclose(h)
		}
	}
	p_init := C.dlsym(h, c'cuInit')
	p_count := C.dlsym(h, c'cuDeviceGetCount')
	p_get := C.dlsym(h, c'cuDeviceGet')
	p_name := C.dlsym(h, c'cuDeviceGetName')
	p_attr := C.dlsym(h, c'cuDeviceGetAttribute')
	if p_init == unsafe { nil } || p_count == unsafe { nil } || p_get == unsafe { nil }
		|| p_name == unsafe { nil } || p_attr == unsafe { nil } {
		return error('libcuda.so.1 missing required driver symbols')
	}
	fn_init := FnCuInit(p_init)
	fn_count := FnCuDeviceGetCount(p_count)
	fn_get := FnCuDeviceGet(p_get)
	fn_name := FnCuDeviceGetName(p_name)
	fn_attr := FnCuDeviceGetAttribute(p_attr)
	rc_init := fn_init(0)
	if rc_init != 0 {
		return error('cuInit(0) failed: rc=${rc_init}')
	}
	mut dev_count := 0
	rc_count := fn_count(&dev_count)
	if rc_count != 0 || dev_count <= 0 {
		return error('cuDeviceGetCount failed or no CUDA devices (rc=${rc_count}, count=${dev_count})')
	}
	if device_idx < 0 || device_idx >= dev_count {
		return error('device index ${device_idx} out of range 0..${dev_count - 1}')
	}
	mut dev := 0
	rc_get := fn_get(&dev, device_idx)
	if rc_get != 0 {
		return error('cuDeviceGet(${device_idx}) failed: rc=${rc_get}')
	}
	mut name_buf := [256]u8{}
	rc_name := fn_name(unsafe { &char(&name_buf[0]) }, 256, dev)
	dev_name := if rc_name == 0 {
		unsafe { cstring_to_vstring(&char(&name_buf[0])) }.trim_space()
	} else {
		'cuda_device_${device_idx}'
	}
	sms := cu_get_attr(fn_attr, dev, cu_attr_multiprocessor_count, 'sms')!
	cc_maj := cu_get_attr(fn_attr, dev, cu_attr_cc_major, 'cc_major')!
	cc_min := cu_get_attr(fn_attr, dev, cu_attr_cc_minor, 'cc_minor')!
	smem_sm := cu_get_attr(fn_attr, dev, cu_attr_max_smem_per_sm, 'smem_per_sm')!
	optin_smem := cu_get_attr(fn_attr, dev, cu_attr_max_smem_per_block_optin, 'optin_smem_per_block')!
	regs_sm := cu_get_attr(fn_attr, dev, cu_attr_max_regs_per_sm, 'regs_per_sm')!
	max_thr := cu_get_attr(fn_attr, dev, cu_attr_max_threads_per_sm, 'max_threads_per_sm')!
	warp_sz := cu_get_attr(fn_attr, dev, cu_attr_warp_size, 'warp_size')!
	l2_b := i64(cu_get_attr(fn_attr, dev, cu_attr_l2_cache_size, 'l2_bytes')!)
	sm_khz := i64(cu_get_attr(fn_attr, dev, cu_attr_clock_rate, 'sm_clock_khz')!)
	mem_khz := i64(cu_get_attr(fn_attr, dev, cu_attr_memory_clock_rate, 'mem_clock_khz')!)
	bus_bits := cu_get_attr(fn_attr, dev, cu_attr_global_mem_bus_width, 'mem_bus_width_bits')!

	computed_bw := compute_peak_mem_bw_gbs(mem_khz, bus_bits)
	use_override := mem_bw_gbs_override > 0.0
	final_bw := if use_override { mem_bw_gbs_override } else { computed_bw }
	fp16, fp8, fp4, has_fp8, has_fp4, warn := derive_isa_tc_caps(cc_maj, cc_min)
	mut warnings := []string{}
	if warn.len > 0 {
		warnings << warn
	}
	if final_bw <= 0.0 {
		warnings << 'memory bandwidth is 0 GB/s; supply --mem-bw-gbs or --hw-spec JSON'
	}
	mut spec := HardwareSpec{
		arch: 'sm_${cc_maj}${cc_min}', device_index: device_idx, device_name: dev_name
		cc_major: cc_maj, cc_minor: cc_min, sms: sms
		smem_per_sm_bytes: smem_sm, optin_smem_per_block_bytes: optin_smem
		regs_per_sm: regs_sm, max_threads_per_sm: max_thr
		warp_size: if warp_sz > 0 { warp_sz } else { 32 }
		l2_bytes: l2_b, sm_clock_khz: sm_khz, mem_clock_khz: mem_khz
		mem_bus_width_bits: bus_bits, mem_bw_gbs: final_bw, mem_bw_overridden: use_override
		tc_fp16_flops_per_sm_cycle: fp16, tc_fp8_flops_per_sm_cycle: fp8
		tc_fp4_flops_per_sm_cycle: fp4, has_fp8_tc: has_fp8, has_fp4_tc: has_fp4
		source: 'driver_live', warnings: warnings
	}
	recompute_peak_tflops(mut spec)
	return spec
}

pub fn dump_hw_spec(path string, spec HardwareSpec) ! {
	payload := json2.encode(spec, prettify: true)
	os.write_file(path, payload + '\n')!
}

pub fn load_hw_spec(path string) !HardwareSpec {
	txt := os.read_file(path)!
	mut spec := json2.decode[HardwareSpec](txt)!
	if spec.cc_major <= 0 {
		return error('invalid hw-spec JSON (${path}): cc_major must be > 0')
	}
	if spec.sms <= 0 {
		return error('invalid hw-spec JSON (${path}): sms must be > 0')
	}
	if spec.warp_size <= 0 {
		spec.warp_size = 32
	}
	if spec.arch.len == 0 {
		spec.arch = 'sm_${spec.cc_major}${spec.cc_minor}'
	}
	if spec.tc_fp16_flops_per_sm_cycle == 0.0 && spec.tc_fp8_flops_per_sm_cycle == 0.0
		&& spec.tc_fp4_flops_per_sm_cycle == 0.0 {
		fp16, fp8, fp4, _, _, warn := derive_isa_tc_caps(spec.cc_major, spec.cc_minor)
		spec.tc_fp16_flops_per_sm_cycle = fp16
		spec.tc_fp8_flops_per_sm_cycle = fp8
		spec.tc_fp4_flops_per_sm_cycle = fp4
		if warn.len > 0 {
			spec.warnings << warn
		}
	}
	if spec.mem_bw_gbs <= 0.0 {
		spec.mem_bw_gbs = compute_peak_mem_bw_gbs(spec.mem_clock_khz, spec.mem_bus_width_bits)
	}
	spec.source = 'hw_spec_json'
	recompute_peak_tflops(mut spec)
	return spec
}

pub fn resolve_hardware_spec(hw_spec_path string, device_idx int, mem_bw_gbs_override f64) !HardwareSpec {
	if hw_spec_path.len > 0 {
		mut spec := load_hw_spec(hw_spec_path)!
		if mem_bw_gbs_override > 0.0 {
			spec.mem_bw_gbs = mem_bw_gbs_override
			spec.mem_bw_overridden = true
		}
		recompute_peak_tflops(mut spec)
		return spec
	}
	return probe_hardware_live(device_idx, mem_bw_gbs_override)
}
