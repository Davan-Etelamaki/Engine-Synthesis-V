module substrate

import os

#include <sys/statvfs.h>

struct C.statvfs {
mut:
	f_bsize  u64
	f_frsize u64
	f_blocks u64
	f_bfree  u64
	f_bavail u64
}

fn C.statvfs(path &char, buf &C.statvfs) int

pub struct HostCapabilities {
pub:
	gpu_name         string = 'RTX PRO 6000 Blackwell'
	compute_cap      string = '12.0'
	vram_gib         f64    = 95.6
	host_ram_gib     f64    = 124.0
	nvme_table_ready bool
	nvme_free_gib    f64
	nvme_path        string
	gpu_count        int = 1
}

pub fn check_volume_ready(path string) bool {
	return os.exists(path)
}

pub fn probe_host_ram_gib() f64 {
	txt := os.read_file('/proc/meminfo') or { return 124.0 }
	for line in txt.split_into_lines() {
		if line.starts_with('MemTotal:') {
			parts := line.fields()
			if parts.len >= 2 {
				kb := parts[1].u64()
				return f64(kb) / (1024.0 * 1024.0)
			}
		}
	}
	return 124.0
}

pub fn probe_nvme_free_gib(path string) f64 {
	target := if path.len > 0 && os.exists(path) { path } else { '.' }
	mut st := C.statvfs{}
	rc := C.statvfs(target.str, &st)
	if rc != 0 {
		return 0.0
	}
	free_bytes := f64(st.f_bavail) * f64(st.f_frsize)
	return free_bytes / f64(u64(1) << 30)
}

pub struct GpuProbeInfo {
pub:
	name        string
	compute_cap string
	vram_gib    f64
	count       int
}

pub fn probe_gpu_readonly() ?GpuProbeInfo {
	smi_bin := os.find_abs_path_of_executable('nvidia-smi') or { return none }
	mut p := os.new_process(smi_bin)
	p.set_args(['--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader,nounits'])
	p.set_redirect_stdio()
	p.run()
	out := p.stdout_slurp()
	p.wait()
	if p.code != 0 || out.trim_space().len == 0 {
		return none
	}
	lines := out.trim_space().split_into_lines()
	if lines.len == 0 {
		return none
	}
	cols := lines[0].split(',')
	if cols.len < 3 {
		return none
	}
	name := cols[0].trim_space()
	cc := cols[1].trim_space()
	mib := cols[2].trim_space().f64()
	return GpuProbeInfo{
		name: name
		compute_cap: cc
		vram_gib: mib / 1024.0
		count: lines.len
	}
}

pub fn probe_host(model_dir string) HostCapabilities {
	ram_gib := probe_host_ram_gib()
	nvme_dir := if model_dir.len > 0 && os.exists(model_dir) { model_dir } else { '.' }
	nvme_free := probe_nvme_free_gib(nvme_dir)
	ple_ok := check_volume_ready(os.join_path(model_dir, 'ngram_embedding.safetensors'))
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
		}
	}
	return HostCapabilities{
		host_ram_gib: ram_gib
		nvme_table_ready: ple_ok
		nvme_free_gib: nvme_free
		nvme_path: nvme_dir
	}
}
