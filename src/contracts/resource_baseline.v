// Scope: Host process (VmRSS, Threads, open FDs) and optional GPU free-VRAM invariance baseline helpers.
// Targets: ResourceSnapshot, ResourceLimits, ResourceDelta, capture_resource_snapshot, check_resource_invariance.
// Invariants: non-inverted free-VRAM check (drop > threshold fails), fail-closed on has_gpu mismatch or /proc read error.
module contracts

import os
import strconv

// ResourceSnapshot captures host process memory, thread count, open FD count, and optional GPU free VRAM.
pub struct ResourceSnapshot {
pub:
	vm_rss_kb       i64
	threads         int
	open_fds        int
	gpu_free_bytes  u64
	gpu_total_bytes u64
	has_gpu         bool
}

// ResourceLimits bounds allowed growth (positive delta) after teardown, compaction, or multi-iteration reuse.
pub struct ResourceLimits {
pub:
	max_rss_growth_kb   i64 = 1024
	max_thread_growth   int
	max_fd_growth       int
	max_vram_drop_bytes u64 = 1024 * 1024
}

// ResourceDelta reports signed growth from before -> after across tracked resource dimensions.
pub struct ResourceDelta {
pub:
	rss_growth_kb   i64
	thread_growth   int
	fd_growth       int
	vram_drop_bytes i64
}

// parse_proc_status_i64 extracts an integer field (such as "VmRSS:" or "Threads:") from /proc/self/status text.
pub fn parse_proc_status_i64(status_text string, key string) !i64 {
	for raw_line in status_text.split_into_lines() {
		line := raw_line.trim_space()
		if line.starts_with(key) {
			rest := line[key.len..].trim_space()
			fields := rest.fields()
			if fields.len == 0 {
				return error('resource_baseline: empty value for ${key}')
			}
			val := strconv.parse_int(fields[0], 10, 64) or {
				return error('resource_baseline: invalid integer for ${key}: ${fields[0]}')
			}
			if val < 0 {
				return error('resource_baseline: negative value for ${key}: ${val}')
			}
			return val
		}
	}
	return error('resource_baseline: missing key ${key} in /proc/self/status')
}

// GpuMemProbe queries (has_gpu, free_bytes, total_bytes) from an optional
// caller-supplied GPU runtime adapter so L0 contracts never imports cuda.
pub type GpuMemProbe = fn () !(bool, u64, u64)

fn no_gpu_mem_probe() !(bool, u64, u64) {
	return false, u64(0), u64(0)
}

fn capture_resource_snapshot_with_probe(include_gpu bool, probe GpuMemProbe) !ResourceSnapshot {
	status_text := os.read_file('/proc/self/status') or {
		return error('resource_baseline: failed to read /proc/self/status: ${err}')
	}
	rss_kb := parse_proc_status_i64(status_text, 'VmRSS:')!
	threads_i64 := parse_proc_status_i64(status_text, 'Threads:')!
	fds := os.ls('/proc/self/fd') or {
		return error('resource_baseline: failed to list /proc/self/fd: ${err}')
	}
	mut gpu_free := u64(0)
	mut gpu_total := u64(0)
	mut has_gpu := false
	if include_gpu {
		has_gpu, gpu_free, gpu_total = probe() or {
			return error('resource_baseline: gpu_mem_probe failed: ${err}')
		}
	}
	return ResourceSnapshot{
		vm_rss_kb:       rss_kb
		threads:         int(threads_i64)
		open_fds:        fds.len
		gpu_free_bytes:  gpu_free
		gpu_total_bytes: gpu_total
		has_gpu:         has_gpu
	}
}

// capture_resource_snapshot reads live host /proc counters. L0 contracts does
// not import cuda directly, so include_gpu=true fails closed here unless a
// caller injects a GpuMemProbe.
pub fn capture_resource_snapshot(include_gpu bool) !ResourceSnapshot {
	if include_gpu {
		return error('resource_baseline: include_gpu=true requires a caller-supplied GpuMemProbe (contracts L0 does not import cuda)')
	}
	return capture_resource_snapshot_with_probe(false, no_gpu_mem_probe)
}

// compute_resource_delta computes growth (positive = more used / less free VRAM) from before to after.
pub fn compute_resource_delta(before ResourceSnapshot, after ResourceSnapshot) ResourceDelta {
	mut vram_drop := i64(0)
	if before.has_gpu && after.has_gpu {
		if after.gpu_free_bytes < before.gpu_free_bytes {
			diff := before.gpu_free_bytes - after.gpu_free_bytes
			vram_drop = if diff > u64(max_i64) { max_i64 } else { i64(diff) }
		} else {
			gain := after.gpu_free_bytes - before.gpu_free_bytes
			vram_drop = if gain > u64(max_i64) { -max_i64 } else { -i64(gain) }
		}
	}
	return ResourceDelta{
		rss_growth_kb:   after.vm_rss_kb - before.vm_rss_kb
		thread_growth:   after.threads - before.threads
		fd_growth:       after.open_fds - before.open_fds
		vram_drop_bytes: vram_drop
	}
}

// check_resource_invariance verifies that resource growth stays within limits.
// GPU VRAM check is non-inverted: a DROP in free VRAM beyond max_vram_drop_bytes fails.
pub fn check_resource_invariance(before ResourceSnapshot, after ResourceSnapshot, limits ResourceLimits, label string) !ResourceDelta {
	if limits.max_rss_growth_kb < 0 || limits.max_thread_growth < 0 || limits.max_fd_growth < 0 {
		return error('resource_baseline[${label}]: negative invariance limit configured')
	}
	if before.has_gpu != after.has_gpu {
		return error('resource_baseline[${label}]: has_gpu mismatch before=${before.has_gpu} after=${after.has_gpu}')
	}
	delta := compute_resource_delta(before, after)
	mut violations := []string{}
	if delta.rss_growth_kb > limits.max_rss_growth_kb {
		violations << 'VmRSS grew ${delta.rss_growth_kb} kB > limit ${limits.max_rss_growth_kb} kB (before=${before.vm_rss_kb}, after=${after.vm_rss_kb})'
	}
	if delta.thread_growth > limits.max_thread_growth {
		violations << 'Threads grew ${delta.thread_growth} > limit ${limits.max_thread_growth} (before=${before.threads}, after=${after.threads})'
	}
	if delta.fd_growth > limits.max_fd_growth {
		violations << 'open_fds grew ${delta.fd_growth} > limit ${limits.max_fd_growth} (before=${before.open_fds}, after=${after.open_fds})'
	}
	if before.has_gpu && after.gpu_free_bytes < before.gpu_free_bytes {
		drop := before.gpu_free_bytes - after.gpu_free_bytes
		if drop > limits.max_vram_drop_bytes {
			violations << 'GPU free VRAM dropped ${drop} bytes > limit ${limits.max_vram_drop_bytes} bytes (before=${before.gpu_free_bytes}, after=${after.gpu_free_bytes})'
		}
	}
	if violations.len > 0 {
		return error('resource_baseline[${label}] violated: ' + violations.join('; '))
	}
	return delta
}

// assert_resource_invariance enforces check_resource_invariance and panics with full delta details on violation.
pub fn assert_resource_invariance(before ResourceSnapshot, after ResourceSnapshot, limits ResourceLimits, label string) {
	check_resource_invariance(before, after, limits, label) or { panic(err.msg()) }
}
