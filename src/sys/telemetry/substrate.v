module telemetry

import os
import sys

pub struct HostCapabilities {
pub:
	gpu_name         string
	compute_cap      string = '12.0'
	vram_gib         f64    = 95.6
	host_ram_gib     f64    = 124.0
	nvme_table_ready bool
	nvme_free_gib    f64
	nvme_path        string
	gpu_count        int = 1
	compositor_live  bool
	nvml_allowed     bool
	shm_dir          string
	shm_default_path string
}

pub fn check_volume_ready(path string) bool {
	return os.exists(path)
}

pub fn probe_host_ram_gib() f64 {
	hw := sys.probe_hardware_resources('/')
	if !hw.meminfo_ok || hw.host_ram_total_bytes == 0 {
		eprintln('[substrate] WARNING: probe_host_ram_gib failed: /proc/meminfo unavailable')
		return 0.0
	}
	return f64(hw.host_ram_total_bytes) / f64(u64(1) << 30)
}

pub fn probe_nvme_free_gib(path string) f64 {
	target := if path.len > 0 && os.exists(path) { path } else { '.' }
	free_bytes := sys.statvfs_free_bytes(target) or {
		eprintln('[substrate] WARN: probe_nvme_free_gib(${target}) failed: ${err}')
		return 0.0
	}
	return f64(free_bytes) / f64(u64(1) << 30)
}

pub struct GpuProbeInfo {
pub:
	name        string
	compute_cap string
	vram_gib    f64
	count       int
}

fn infer_gpu_specs(model_name string) (string, f64) {
	lower := model_name.to_lower()
	if lower.contains('rtx pro 6000') || (lower.contains('blackwell') && lower.contains('6000')) {
		return '12.0', 95.6
	}
	if lower.contains('5090') {
		return '12.0', 32.0
	}
	if lower.contains('5080') {
		return '12.0', 16.0
	}
	if lower.contains('b200') {
		return '10.0', 192.0
	}
	if lower.contains('b100') {
		return '10.0', 192.0
	}
	if lower.contains('h200') {
		return '9.0', 141.0
	}
	if lower.contains('h100') {
		return '9.0', 80.0
	}
	if lower.contains('4090') {
		return '8.9', 24.0
	}
	if lower.contains('4080') {
		return '8.9', 16.0
	}
	if lower.contains('l40') || lower.contains('6000 ada') {
		return '8.9', 48.0
	}
	if lower.contains(' l4') || lower.ends_with('l4') {
		return '8.9', 24.0
	}
	if lower.contains('a100') {
		if lower.contains('40gb') || lower.contains('40g') {
			return '8.0', 40.0
		}
		return '8.0', 80.0
	}
	if lower.contains('a6000') {
		return '8.6', 48.0
	}
	if lower.contains('3090') {
		return '8.6', 24.0
	}
	if lower.contains('blackwell') {
		return '12.0', 95.6
	}
	return '12.0', 95.6
}

fn probe_drm_vram_gib() f64 {
	drm_entries := os.ls('/sys/class/drm') or {
		eprintln('[substrate] warn=drm_ls_failed code=${err.code()}')
		return 0.0
	}
	for entry in drm_entries {
		if !entry.starts_with('card') || entry.contains('-') {
			continue
		}
		vram_path := os.join_path('/sys/class/drm', entry, 'device', 'mem_info_vram_total')
		if txt := os.read_file(vram_path) {
			bytes := txt.trim_space().u64()
			if bytes > 0 {
				return f64(bytes) / f64(u64(1) << 30)
			}
		}
	}
	return 0.0
}

pub fn probe_gpu_readonly() ?GpuProbeInfo {
	gpus_dir := '/proc/driver/nvidia/gpus'
	entries := os.ls(gpus_dir) or {
		eprintln('[substrate] warn=nvidia_gpus_ls_failed code=${err.code()}')
		return none
	}
	mut count := 0
	mut first_name := ''
	for entry in entries {
		info_path := os.join_path(gpus_dir, entry, 'information')
		txt := os.read_file(info_path) or {
			eprintln('[substrate] warn=nvidia_gpu_info_read_failed code=${err.code()}')
			continue
		}
		count++
		if first_name.len == 0 {
			for line in txt.split_into_lines() {
				if line.starts_with('Model:') {
					first_name = line.all_after('Model:').trim_space()
					break
				}
			}
		}
	}
	if count == 0 || first_name.len == 0 {
		return none
	}
	cc, fallback_vram := infer_gpu_specs(first_name)
	drm_vram := probe_drm_vram_gib()
	vram_gib := if drm_vram > 0.0 { drm_vram } else { fallback_vram }
	return GpuProbeInfo{
		name: first_name
		compute_cap: cc
		vram_gib: vram_gib
		count: count
	}
}

pub fn probe_host(model_dir string) HostCapabilities {
	ram_gib := probe_host_ram_gib()
	nvme_dir := if model_dir.len > 0 && os.exists(model_dir) { model_dir } else { '.' }
	nvme_free := probe_nvme_free_gib(nvme_dir)
	ple_ok := check_volume_ready(os.join_path(model_dir, 'ngram_embedding.safetensors'))
	comp_live := sys.desktop_compositor_present()
	nvml_ok := sys.nvml_allowed()
	shm_dir := sys.shm_telemetry_dir()
	shm_path := sys.shm_telemetry_path(8888)
	if gpu := probe_gpu_readonly() {
		return HostCapabilities{
			gpu_name: gpu.name
			compute_cap: gpu.compute_cap
			vram_gib: gpu.vram_gib
			host_ram_gib: ram_gib
			nvme_table_ready: ple_ok
			nvme_free_gib: nvme_free
			nvme_path: nvme_dir
			gpu_count: gpu.count
			compositor_live: comp_live
			nvml_allowed: nvml_ok
			shm_dir: shm_dir
			shm_default_path: shm_path
		}
	}
	return HostCapabilities{
		host_ram_gib: ram_gib
		nvme_table_ready: ple_ok
		nvme_free_gib: nvme_free
		nvme_path: nvme_dir
		compositor_live: comp_live
		nvml_allowed: nvml_ok
		shm_dir: shm_dir
		shm_default_path: shm_path
	}
}
