module sys

import os
import runtime
import strconv
import sync
import time

#include <sys/statvfs.h>
#insert "@VMODROOT/src/sys/malloc_trim_helper.h"

struct C.statvfs {
mut:
	f_bsize   u64
	f_frsize  u64
	f_blocks  u64
	f_bfree   u64
	f_bavail  u64
	f_files   u64
	f_ffree   u64
	f_favail  u64
	f_fsid    u64
	f_flag    u64
	f_namemax u64
	__f_spare [6]i32
}

@[nonnull: 'path, buf']
@[noescape: 'path, buf']
fn C.statvfs(path &char, buf &C.statvfs) int

@[c_extern]
fn C.GC_gcollect()

@[c_extern]
fn C.GC_set_free_space_divisor(uint)

@[c_extern]
fn C.GC_set_force_unmap_on_gcollect(int)

@[c_extern]
fn C.GC_get_heap_usage_safe(pheap_size &uint, pfree_bytes &uint, punmapped_bytes &uint, pbytes_since_gc &uint, ptotal_bytes &uint)

fn C.esv_malloc_trim(pad uint) int
fn C.esv_configure_glibc_allocator() int

pub struct HostGcUsage {
pub:
	heap_bytes     u64
	free_bytes     u64
	unmapped_bytes u64
	bytes_since_gc u64
	total_bytes    u64
}

pub struct HostMemoryBreakdown {
pub:
	rss_bytes         u64
	rss_anon_bytes    u64
	gc_heap_bytes     u64
	gc_free_bytes     u64
	gc_unmapped_bytes u64
	// Upper-bound mapped non-free GC heap bytes (GC_heapsize - GC_large_free_bytes);
	// includes objects on small-block freelists in addition to live allocations.
	gc_live_bytes         u64
	rss_non_gc_anon_bytes u64
}

pub enum HardwareBottleneckKind {
	none
	host_ram
	gpu_vram
	disk_space
	memory_pressure
	cpu_pressure
	io_pressure
}

pub struct GpuDeviceMemInfo {
pub:
	device_id   int
	free_bytes  u64
	total_bytes u64
}

pub struct PsiPressure {
pub:
	some_avg10 f64
	some_avg60 f64
	full_avg10 f64
	available  bool
}

pub struct HardwareResourceSnapshot {
pub:
	// Host RAM (/proc/meminfo)
	host_ram_total_bytes     u64
	host_ram_available_bytes u64
	host_ram_free_bytes      u64
	host_swap_total_bytes    u64
	host_swap_free_bytes     u64
	meminfo_ok               bool
	// Cgroup (v2 & v1 nested slice resolution)
	cgroup_limit_bytes      u64
	cgroup_high_bytes       u64
	cgroup_max_bytes        u64
	cgroup_level_high_bytes u64
	cgroup_level_max_bytes  u64
	cgroup_swap_limit_bytes u64
	cgroup_current_bytes    u64
	cgroup_available_bytes  u64
	cgroup_active           bool
	// Guard policy & accounting
	effective_available_bytes u64
	reserve_headroom_bytes    u64
	inflight_reserved_bytes   u64
	pinned_live_bytes         u64
	process_rss_bytes         u64
	allocatable_bytes         u64
	// GPU VRAM
	gpu_devices           []GpuDeviceMemInfo
	gpu_vram_free_bytes   u64
	gpu_vram_total_bytes  u64
	gpu_device_live_bytes u64
	// Disk
	disk_path        string
	disk_free_bytes  u64
	disk_total_bytes u64
	// CPU & Linux PSI pressure
	cpu_cores   int
	load_avg_1m f64
	psi_memory  PsiPressure
	psi_cpu     PsiPressure
	psi_io      PsiPressure
	// Bottleneck summary
	bottleneck              HardwareBottleneckKind
	host_ram_headroom_ratio f64
	gpu_vram_headroom_ratio f64
}

pub struct ProcMemInfo {
pub:
	total_bytes      u64
	available_bytes  u64
	free_bytes       u64
	swap_total_bytes u64
	swap_free_bytes  u64
	ok               bool
}

pub struct CgroupMemReading {
pub:
	limit_bytes          u64
	high_bytes           u64
	max_bytes            u64
	level_high_bytes     u64
	level_max_bytes      u64
	swap_limit_bytes     u64
	current_bytes        u64
	available_bytes      u64
	hard_available_bytes u64
	has_hard_limit       bool
	leaf_dir             string
	active               bool
}

const default_host_ram_reserve_bytes = u64(2048) * 1024 * 1024
const cgroup_v1_unlimited_threshold = u64(1) << 60
pub const max_u64_val = u64(0xffffffffffffffff)

@[heap]
pub struct HostRamGuardState {
pub mut:
	mu                       &sync.Mutex = sync.new_mutex()
	reserve_headroom_bytes   u64         = default_host_ram_reserve_bytes
	configured_limit_bytes   u64
	inflight_reserved_bytes  u64
	pinned_live_bytes        u64
	pinned_allocs            map[u64]u64
	denials_total            u64
	gc_hygiene_configured    bool
	gc_unmap_disabled_warned bool
	glibc_alloc_configured   bool
	glibc_alloc_ok           bool
	cached_hw_snap           HardwareResourceSnapshot
	cached_hw_disk_path      string
	cached_hw_mono_ns        i64
	cached_hw_valid          bool
}

pub const g_host_ram_guard = &HostRamGuardState{
	mu:                     sync.new_mutex()
	reserve_headroom_bytes: default_host_ram_reserve_bytes
}

@[inline]
pub fn min_nonzero_u64(a u64, b u64) u64 {
	if a == 0 {
		return b
	}
	if b == 0 {
		return a
	}
	return if a < b { a } else { b }
}

@[inline]
pub fn saturating_sub_u64(a u64, b u64) u64 {
	if a > b {
		return a - b
	}
	return 0
}

@[inline]
pub fn saturating_add_u64(a u64, b u64) u64 {
	sum := a + b
	if sum < a {
		return max_u64_val
	}
	return sum
}

@[inline]
pub fn checked_kib_to_bytes(kib u64) u64 {
	if kib > max_u64_val / 1024 {
		return max_u64_val
	}
	return kib * 1024
}

@[inline]
pub fn checked_mib_to_bytes(mib int) u64 {
	if mib <= 0 {
		return 0
	}
	u := u64(mib)
	if u > max_u64_val / (1024 * 1024) {
		return max_u64_val
	}
	return u * 1024 * 1024
}

// parse_proc_meminfo parses Linux /proc/meminfo contents.
// Fail-closed: ok is true only when both MemTotal and MemAvailable are present and > 0.
pub fn parse_proc_meminfo(raw string) ProcMemInfo {
	mut total_b := u64(0)
	mut avail_b := u64(0)
	mut free_b := u64(0)
	mut swap_total_b := u64(0)
	mut swap_free_b := u64(0)
	mut saw_total := false
	mut saw_avail := false
	for line in raw.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.len == 0 {
			continue
		}
		fields := trimmed.fields()
		if fields.len < 2 {
			continue
		}
		key := fields[0]
		val := strconv.parse_uint(fields[1], 10, 64) or {
			eprintln('[hardware_resource_guard] WARN: parse_proc_meminfo invalid value for ${key}: ${err}')
			continue
		}
		bytes := checked_kib_to_bytes(val)
		match key {
			'MemTotal:' {
				total_b = bytes
				saw_total = true
			}
			'MemAvailable:' {
				avail_b = bytes
				saw_avail = true
			}
			'MemFree:' {
				free_b = bytes
			}
			'SwapTotal:' {
				swap_total_b = bytes
			}
			'SwapFree:' {
				swap_free_b = bytes
			}
			else {}
		}
	}
	return ProcMemInfo{
		total_bytes:      total_b
		available_bytes:  avail_b
		free_bytes:       free_b
		swap_total_bytes: swap_total_b
		swap_free_bytes:  swap_free_b
		ok:               saw_total && saw_avail && total_b > 0 && avail_b > 0
	}
}

fn sanitize_cgroup_rel_path(raw string) string {
	s := raw.trim_space().trim_left('/')
	if s.len == 0 {
		return ''
	}
	mut clean_parts := []string{}
	for seg in s.split('/') {
		if seg.len == 0 || seg == '.' {
			continue
		}
		if seg == '..' {
			return ''
		}
		clean_parts << seg
	}
	return clean_parts.join('/')
}

// parse_cgroup_v2_path extracts the unified cgroup v2 relative slice path from /proc/self/cgroup.
pub fn parse_cgroup_v2_path(proc_self_cgroup string) string {
	for line in proc_self_cgroup.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('0::') {
			return sanitize_cgroup_rel_path(trimmed[3..])
		}
	}
	return ''
}

// parse_cgroup_v1_memory_path extracts the cgroup v1 memory controller relative path from /proc/self/cgroup.
pub fn parse_cgroup_v1_memory_path(proc_self_cgroup string) string {
	for line in proc_self_cgroup.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.len == 0 {
			continue
		}
		parts := trimmed.split_nth(':', 3)
		if parts.len < 3 {
			continue
		}
		controllers := parts[1].split(',')
		for c in controllers {
			if c.trim_space() == 'memory' {
				return sanitize_cgroup_rel_path(parts[2])
			}
		}
	}
	return ''
}

fn parse_cgroup_u64_file(path string) (u64, bool) {
	raw := os.read_file(path) or { return 0, false }
	s := raw.trim_space()
	if s.len == 0 || s == 'max' {
		return 0, false
	}
	v := strconv.parse_uint(s, 10, 64) or { return 0, false }
	return v, true
}

// parse_cgroup_stat_u64 extracts an exact decimal u64 value for key from a
// cgroup memory.stat payload. Fails closed to (0, false) on missing or malformed entries.
fn parse_cgroup_stat_u64(raw string, key string) (u64, bool) {
	for line in raw.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.len == 0 {
			continue
		}
		parts := trimmed.fields()
		if parts.len != 2 || parts[0] != key {
			continue
		}
		v := strconv.parse_uint(parts[1], 10, 64) or { return 0, false }
		return v, true
	}
	return 0, false
}

fn read_cgroup_reclaimable_bytes(dir string, v1 bool) u64 {
	stat_path := os.join_path(dir, 'memory.stat')
	if !os.exists(stat_path) {
		return 0
	}
	raw := os.read_file(stat_path) or {
		eprintln('[sys] WARN: failed to read cgroup memory.stat path=${stat_path}: ${err}')
		return 0
	}
	if v1 {
		v1_val, v1_ok := parse_cgroup_stat_u64(raw, 'total_inactive_file')
		if v1_ok {
			return v1_val
		}
		v, ok := parse_cgroup_stat_u64(raw, 'inactive_file')
		return if ok { v } else { u64(0) }
	}
	inact, inact_ok := parse_cgroup_stat_u64(raw, 'inactive_file')
	slab, slab_ok := parse_cgroup_stat_u64(raw, 'slab_reclaimable')
	mut total := if inact_ok { inact } else { u64(0) }
	if slab_ok {
		total = saturating_add_u64(total, slab)
	}
	return total
}

// read_cgroup_mem_for_root resolves cgroup v2 (walking nested parent slices to find the
// tightest finite memory.high / memory.max and optional memory.swap.max, crediting
// reclaimable inactive_file + slab_reclaimable without adding swap to available_bytes)
// and falls back to cgroup v1 memory controller limits (walking parents for
// memory.soft_limit_in_bytes and memory.limit_in_bytes, crediting total_inactive_file /
// inactive_file). Fails closed when memory.current / memory.usage_in_bytes is unreadable.
pub fn read_cgroup_mem_for_root(proc_self_cgroup string, cgroup_root string) CgroupMemReading {
	v2_rel := parse_cgroup_v2_path(proc_self_cgroup)
	v2_leaf := if v2_rel.len > 0 { os.join_path(cgroup_root, v2_rel) } else { cgroup_root }
	if os.is_dir(v2_leaf) {
		mut tightest_avail := max_u64_val
		mut tightest_hard_avail := max_u64_val
		mut has_hard_limit := false
		mut tightest_limit := u64(0)
		mut tightest_high := u64(0)
		mut tightest_max := u64(0)
		mut tightest_level_high := u64(0)
		mut tightest_level_max := u64(0)
		mut tightest_swap := u64(0)
		mut found_swap := false
		mut tightest_cur := u64(0)
		mut found_limit := false
		mut cur_rel := v2_rel
		for {
			dir := if cur_rel.len > 0 { os.join_path(cgroup_root, cur_rel) } else { cgroup_root }
			high_raw, high_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.high'))
			max_raw, max_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.max'))
			swap_raw, swap_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.swap.max'))
			high_lim := if high_ok && high_raw > 0 { high_raw } else { u64(0) }
			max_lim := if max_ok && max_raw > 0 { max_raw } else { u64(0) }
			if high_lim > 0 {
				tightest_high = min_nonzero_u64(tightest_high, high_lim)
			}
			if max_lim > 0 {
				tightest_max = min_nonzero_u64(tightest_max, max_lim)
			}
			if swap_ok && (!found_swap || swap_raw < tightest_swap) {
				tightest_swap = swap_raw
				found_swap = true
			}
			eff_lim := min_nonzero_u64(high_lim, max_lim)
			if eff_lim > 0 || max_lim > 0 {
				cur, cur_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.current'))
				reclaimable := read_cgroup_reclaimable_bytes(dir, false)
				if eff_lim > 0 {
					eff_cur := if cur_ok { cur } else { eff_lim }
					eff_used := if cur_ok {
						saturating_sub_u64(eff_cur, reclaimable)
					} else {
						eff_lim
					}
					avail := saturating_sub_u64(eff_lim, eff_used)
					if !found_limit || avail < tightest_avail {
						tightest_avail = avail
						tightest_limit = eff_lim
						tightest_level_high = high_lim
						tightest_level_max = max_lim
						tightest_cur = eff_cur
						found_limit = true
					}
				}
				if max_lim > 0 {
					hard_used := if cur_ok {
						saturating_sub_u64(cur, reclaimable)
					} else {
						max_lim
					}
					hard_avail := saturating_sub_u64(max_lim, hard_used)
					if !has_hard_limit || hard_avail < tightest_hard_avail {
						tightest_hard_avail = hard_avail
						has_hard_limit = true
					}
				}
			}
			if cur_rel.len == 0 {
				break
			}
			if idx := cur_rel.last_index('/') {
				cur_rel = cur_rel[..idx]
			} else {
				cur_rel = ''
			}
		}
		if found_limit {
			return CgroupMemReading{
				limit_bytes:          tightest_limit
				high_bytes:           tightest_high
				max_bytes:            tightest_max
				level_high_bytes:     tightest_level_high
				level_max_bytes:      tightest_level_max
				swap_limit_bytes:     tightest_swap
				current_bytes:        tightest_cur
				available_bytes:      tightest_avail
				hard_available_bytes: if has_hard_limit { tightest_hard_avail } else { u64(0) }
				has_hard_limit:       has_hard_limit
				leaf_dir:             v2_leaf
				active:               true
			}
		}
	}
	v1_rel := parse_cgroup_v1_memory_path(proc_self_cgroup)
	v1_base := os.join_path(cgroup_root, 'memory')
	v1_leaf := if v1_rel.len > 0 { os.join_path(v1_base, v1_rel) } else { v1_base }
	if os.is_dir(v1_leaf) {
		mut tightest_avail := max_u64_val
		mut tightest_hard_avail := max_u64_val
		mut has_hard_limit := false
		mut tightest_limit := u64(0)
		mut tightest_high := u64(0)
		mut tightest_max := u64(0)
		mut tightest_level_high := u64(0)
		mut tightest_level_max := u64(0)
		mut tightest_swap := u64(0)
		mut found_swap := false
		mut tightest_cur := u64(0)
		mut found_limit := false
		mut cur_rel := v1_rel
		for {
			dir := if cur_rel.len > 0 { os.join_path(v1_base, cur_rel) } else { v1_base }
			soft_raw, soft_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.soft_limit_in_bytes'))
			hard_raw, hard_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.limit_in_bytes'))
			memsw_raw, memsw_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.memsw.limit_in_bytes'))
			soft_lim := if soft_ok && soft_raw > 0 && soft_raw < cgroup_v1_unlimited_threshold {
				soft_raw
			} else {
				u64(0)
			}
			hard_lim := if hard_ok && hard_raw > 0 && hard_raw < cgroup_v1_unlimited_threshold {
				hard_raw
			} else {
				u64(0)
			}
			if soft_lim > 0 {
				tightest_high = min_nonzero_u64(tightest_high, soft_lim)
			}
			if hard_lim > 0 {
				tightest_max = min_nonzero_u64(tightest_max, hard_lim)
			}
			if memsw_ok && memsw_raw < cgroup_v1_unlimited_threshold && hard_lim > 0 {
				swap_lim := saturating_sub_u64(memsw_raw, hard_lim)
				if !found_swap || swap_lim < tightest_swap {
					tightest_swap = swap_lim
					found_swap = true
				}
			}
			eff_lim := min_nonzero_u64(soft_lim, hard_lim)
			if eff_lim > 0 || hard_lim > 0 {
				cur, cur_ok := parse_cgroup_u64_file(os.join_path(dir, 'memory.usage_in_bytes'))
				reclaimable := read_cgroup_reclaimable_bytes(dir, true)
				if eff_lim > 0 {
					eff_cur := if cur_ok { cur } else { eff_lim }
					eff_used := if cur_ok {
						saturating_sub_u64(eff_cur, reclaimable)
					} else {
						eff_lim
					}
					avail := saturating_sub_u64(eff_lim, eff_used)
					if !found_limit || avail < tightest_avail {
						tightest_avail = avail
						tightest_limit = eff_lim
						tightest_level_high = soft_lim
						tightest_level_max = hard_lim
						tightest_cur = eff_cur
						found_limit = true
					}
				}
				if hard_lim > 0 {
					hard_used := if cur_ok {
						saturating_sub_u64(cur, reclaimable)
					} else {
						hard_lim
					}
					hard_avail := saturating_sub_u64(hard_lim, hard_used)
					if !has_hard_limit || hard_avail < tightest_hard_avail {
						tightest_hard_avail = hard_avail
						has_hard_limit = true
					}
				}
			}
			if cur_rel.len == 0 {
				break
			}
			if idx := cur_rel.last_index('/') {
				cur_rel = cur_rel[..idx]
			} else {
				cur_rel = ''
			}
		}
		if found_limit {
			return CgroupMemReading{
				limit_bytes:          tightest_limit
				high_bytes:           tightest_high
				max_bytes:            tightest_max
				level_high_bytes:     tightest_level_high
				level_max_bytes:      tightest_level_max
				swap_limit_bytes:     tightest_swap
				current_bytes:        tightest_cur
				available_bytes:      tightest_avail
				hard_available_bytes: if has_hard_limit { tightest_hard_avail } else { u64(0) }
				has_hard_limit:       has_hard_limit
				leaf_dir:             v1_leaf
				active:               true
			}
		}
	}
	return CgroupMemReading{}
}

fn read_live_cgroup_mem() CgroupMemReading {
	cg_raw := os.read_file('/proc/self/cgroup') or { return CgroupMemReading{} }
	return read_cgroup_mem_for_root(cg_raw, '/sys/fs/cgroup')
}

pub fn parse_psi_line(raw string) PsiPressure {
	mut some10 := 0.0
	mut some60 := 0.0
	mut full10 := 0.0
	mut saw_any := false
	for line in raw.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.len == 0 {
			continue
		}
		is_some := trimmed.starts_with('some ')
		is_full := trimmed.starts_with('full ')
		if !is_some && !is_full {
			continue
		}
		for tok in trimmed.fields() {
			if tok.starts_with('avg10=') {
				val := strconv.atof64(tok.all_after('avg10=')) or {
					eprintln('[hardware_resource_guard] WARN: parse_psi_line invalid avg10 token: ${err}')
					continue
				}
				if is_some {
					some10 = val
				} else {
					full10 = val
				}
				saw_any = true
			} else if is_some && tok.starts_with('avg60=') {
				val := strconv.atof64(tok.all_after('avg60=')) or {
					eprintln('[hardware_resource_guard] WARN: parse_psi_line invalid avg60 token: ${err}')
					continue
				}
				some60 = val
			}
		}
	}
	return PsiPressure{
		some_avg10: some10
		some_avg60: some60
		full_avg10: full10
		available:  saw_any
	}
}

fn read_psi_file(path string) PsiPressure {
	raw := os.read_file(path) or { return PsiPressure{} }
	return parse_psi_line(raw)
}

fn parse_loadavg_1m(raw string) f64 {
	fields := raw.trim_space().fields()
	if fields.len == 0 {
		return 0.0
	}
	return strconv.atof64(fields[0]) or { 0.0 }
}

fn parse_vm_rss_bytes(proc_self_status string) u64 {
	for line in proc_self_status.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('VmRSS:') {
			fields := trimmed.fields()
			if fields.len >= 2 {
				kib := strconv.parse_uint(fields[1], 10, 64) or {
					eprintln('[hardware_resource_guard] WARN: parse_vm_rss_bytes invalid VmRSS: ${err}')
					return 0
				}
				return checked_kib_to_bytes(kib)
			}
		}
	}
	return 0
}

fn read_live_vm_rss_bytes() u64 {
	raw := os.read_file('/proc/self/status') or {
		eprintln('[hardware_resource_guard] WARN: read /proc/self/status failed: ${err}')
		return 0
	}
	return parse_vm_rss_bytes(raw)
}

pub fn parse_rss_anon_bytes(proc_self_status string) u64 {
	for line in proc_self_status.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('RssAnon:') {
			fields := trimmed.fields()
			if fields.len < 3 || fields[2] != 'kB' {
				eprintln('[hardware_resource_guard] WARN: parse_rss_anon_bytes missing or non-kB unit')
				return 0
			}
			kib := strconv.parse_uint(fields[1], 10, 64) or {
				eprintln('[hardware_resource_guard] WARN: parse_rss_anon_bytes invalid RssAnon: ${err}')
				return 0
			}
			return checked_kib_to_bytes(kib)
		}
	}
	return 0
}

@[inline]
pub fn compute_rss_non_gc_anon_bytes(rss_anon_bytes u64, gc_heap_bytes u64) u64 {
	return saturating_sub_u64(rss_anon_bytes, gc_heap_bytes)
}

pub fn read_host_memory_breakdown() HostMemoryBreakdown {
	raw := os.read_file('/proc/self/status') or {
		eprintln('[hardware_resource_guard] WARN: read /proc/self/status failed: ${err}')
		''
	}
	rss_b := if raw.len > 0 { parse_vm_rss_bytes(raw) } else { u64(0) }
	rss_anon_b := if raw.len > 0 { parse_rss_anon_bytes(raw) } else { u64(0) }
	gc := read_host_gc_usage()
	return HostMemoryBreakdown{
		rss_bytes:             rss_b
		rss_anon_bytes:        rss_anon_b
		gc_heap_bytes:         gc.heap_bytes
		gc_free_bytes:         gc.free_bytes
		gc_unmapped_bytes:     gc.unmapped_bytes
		// Upper-bound mapped non-free bytes (GC_heapsize - GC_large_free_bytes); includes small-block freelists.
		gc_live_bytes:         saturating_sub_u64(gc.heap_bytes, gc.free_bytes)
		rss_non_gc_anon_bytes: compute_rss_non_gc_anon_bytes(rss_anon_b, gc.heap_bytes)
	}
}

pub fn trigger_host_malloc_trim() bool {
	return C.esv_malloc_trim(uint(0)) != 0
}

pub fn configure_host_glibc_allocator() bool {
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	if g.glibc_alloc_configured {
		return g.glibc_alloc_ok
	}
	ok := C.esv_configure_glibc_allocator() != 0
	g.glibc_alloc_configured = true
	g.glibc_alloc_ok = ok
	eprintln('[hardware_resource_guard] INFO configure_host_glibc_allocator: ok=${ok} mmap_threshold=131072 arena_max=4')
	return ok
}

fn should_force_boehm_unmap() bool {
	return os.getenv('GC_FORCE_UNMAP_ON_GCOLLECT') != '0'
}

fn warn_gc_unmap_disabled_once() {
	mut g := g_host_ram_guard
	g.mu.lock()
	already := g.gc_unmap_disabled_warned
	if !already {
		g.gc_unmap_disabled_warned = true
	}
	g.mu.unlock()
	if !already {
		eprintln('[hardware_resource_guard] WARN: GC_UNMAP_THRESHOLD=0 disables Boehm GC page unmapping')
	}
}

fn run_boehm_gcollect_unmap_passes(max_passes int) {
	$if gcboehm ? {
		// In V's bundled bdwgc (gc.c:14591, 14962, 13528, 13571, 15048, 12917):
		// - GC_gc_no++ runs in GC_stopped_mark() before GC_start_reclaim(FALSE).
		// - GC_freehblk() stamps hb_last_reclaimed = GC_gc_no on newly freed blocks
		//   (and overwrites prevhdr->hb_last_reclaimed = GC_gc_no when coalescing).
		// - GC_try_to_collect_general() sets GC_unmap_threshold = 1 when
		//   GC_force_unmap_on_gcollect != 0 && old_unmap_threshold > 0 (default 7),
		//   without setting GC_heapsize_at_forced_unmap (avoiding SIGABRT "Too many
		//   retries in GC_alloc_large").
		// - GC_unmap_old(1) only unmaps blocks where (GC_gc_no - hb_last_reclaimed) >= 1,
		//   so a single GC_gcollect() leaves blocks freed or coalesced during that pass
		//   mapped in RSS. A second GC_gcollect() advances GC_gc_no by 1 so those free
		//   hblks are returned to the OS synchronously via madvise(..., MADV_DONTNEED).
		limit := if max_passes < 1 {
			1
		} else if max_passes > 3 {
			3
		} else {
			max_passes
		}
		force_unmap := should_force_boehm_unmap()
		unmap_disabled := os.getenv('GC_UNMAP_THRESHOLD') == '0'
		if unmap_disabled {
			warn_gc_unmap_disabled_once()
		}
		if force_unmap {
			C.GC_set_force_unmap_on_gcollect(1)
		}
		C.GC_gcollect()
		if limit < 2 || unmap_disabled || !force_unmap {
			return
		}
		after1 := read_host_gc_usage()
		if after1.free_bytes >= u64(1 * 1024 * 1024) {
			C.GC_gcollect()
			if limit < 3 {
				return
			}
			after2 := read_host_gc_usage()
			// If coalescing with newly freed blocks during pass 2 stamped fresh
			// hb_last_reclaimed = GC_gc_no on a large free span (or partial unmap
			// progressed), run one bounded third pass.
			if after2.free_bytes >= u64(64 * 1024 * 1024)
				&& (after2.unmapped_bytes > after1.unmapped_bytes || after2.free_bytes > after1.free_bytes) {
				C.GC_gcollect()
			}
		}
	}
}

// trigger_host_gc_and_malloc_trim_bounded runs Boehm GC collection + unmap capped
// at max_passes (clamped to [1, 3]; emergency under-load paths pass 2) plus malloc_trim(0).
pub fn trigger_host_gc_and_malloc_trim_bounded(max_passes int) (HostMemoryBreakdown, bool) {
	configure_host_gc_hygiene()
	run_boehm_gcollect_unmap_passes(max_passes)
	trimmed := trigger_host_malloc_trim()
	return read_host_memory_breakdown(), trimmed
}

pub fn trigger_host_gc_and_malloc_trim() (HostMemoryBreakdown, bool) {
	return trigger_host_gc_and_malloc_trim_bounded(3)
}

pub fn read_process_rss_bytes() u64 {
	return read_live_vm_rss_bytes()
}

pub fn configure_host_gc_hygiene() {
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	if g.gc_hygiene_configured {
		return
	}
	$if gcboehm ? {
		// Keep Boehm's safe default free_space_divisor=3: larger divisors shrink
		// the proportional expansion term
		// `(GC_heapsize - GC_heapsize_at_forced_unmap) / (HBLKSIZE * GC_free_space_divisor)`
		// in GC_collect_or_expand, leaving `blocks_to_get` too small to clear
		// BL_LIMIT under conservative blacklisting on multi-MiB allocations.
		// Enabling GC_force_unmap_on_gcollect(1) returns free pages to the OS on
		// explicit GC_gcollect() (unless the user disables unmapping via
		// GC_UNMAP_THRESHOLD=0) without clamping GC_heapsize_at_forced_unmap.
		C.GC_set_free_space_divisor(uint(3))
		C.GC_set_force_unmap_on_gcollect(if should_force_boehm_unmap() { 1 } else { 0 })
	}
	g.gc_hygiene_configured = true
}

pub fn read_host_gc_usage() HostGcUsage {
	$if gcboehm ? {
		mut heap_b := uint(0)
		mut free_b := uint(0)
		mut unmapped_b := uint(0)
		mut since_b := uint(0)
		mut total_b := uint(0)
		C.GC_get_heap_usage_safe(&heap_b, &free_b, &unmapped_b, &since_b, &total_b)
		return HostGcUsage{
			heap_bytes:     u64(heap_b)
			free_bytes:     u64(free_b)
			unmapped_bytes: u64(unmapped_b)
			bytes_since_gc: u64(since_b)
			total_bytes:    u64(total_b)
		}
	} $else {
		return HostGcUsage{}
	}
}

pub fn trigger_host_gc_unmap() u64 {
	// Use GC_set_force_unmap_on_gcollect(1) + multi-pass GC_gcollect() instead of
	// GC_gcollect_and_unmap(): GC_gcollect_and_unmap() clamps
	// GC_heapsize_at_forced_unmap = GC_heapsize, zeroing the proportional expansion
	// term in GC_collect_or_expand and triggering SIGABRT ("Too many retries in
	// GC_alloc_large") on subsequent multi-MiB allocations.
	run_boehm_gcollect_unmap_passes(3)
	return read_live_vm_rss_bytes()
}

fn probe_disk_space(path string) (string, u64, u64) {
	mut target := path.trim_space()
	if target.len == 0 {
		target = '/'
	}
	for target.len > 1 && !os.exists(target) {
		parent := os.dir(target)
		if parent == target || parent.len == 0 {
			target = '/'
			break
		}
		target = parent
	}
	if !os.exists(target) {
		target = '/'
	}
	mut st := C.statvfs{}
	rc := C.statvfs(target.str, &st)
	if rc != 0 {
		return target, 0, 0
	}
	blk := if st.f_frsize > 0 { st.f_frsize } else { st.f_bsize }
	free_b := if blk > 0 && st.f_bavail > max_u64_val / blk {
		max_u64_val
	} else {
		st.f_bavail * blk
	}
	total_b := if blk > 0 && st.f_blocks > max_u64_val / blk {
		max_u64_val
	} else {
		st.f_blocks * blk
	}
	return target, free_b, total_b
}

pub fn compute_effective_available(mem_avail u64, cg CgroupMemReading, configured_limit u64, rss_bytes u64, pinned_bytes u64) u64 {
	mut eff := mem_avail
	if cg.active && cg.available_bytes < eff {
		eff = cg.available_bytes
	}
	if configured_limit > 0 {
		used := if rss_bytes >= pinned_bytes { rss_bytes } else { pinned_bytes }
		rem := saturating_sub_u64(configured_limit, used)
		if rem < eff {
			eff = rem
		}
	}
	return eff
}

pub fn classify_hardware_bottleneck(snap &HardwareResourceSnapshot) HardwareBottleneckKind {
	if !snap.meminfo_ok || snap.allocatable_bytes == 0
		|| (snap.host_ram_total_bytes > 0 && snap.host_ram_headroom_ratio < 0.08) {
		return .host_ram
	}
	double_reserve := saturating_add_u64(snap.reserve_headroom_bytes, snap.reserve_headroom_bytes)
	sustained_mem_psi := snap.psi_memory.full_avg10 >= 20.0
		|| (snap.psi_memory.some_avg10 >= 35.0
			&& (snap.allocatable_bytes < double_reserve || snap.psi_memory.some_avg60 >= 20.0))
	if snap.psi_memory.available && sustained_mem_psi {
		return .memory_pressure
	}
	if snap.gpu_vram_total_bytes > 0 && snap.gpu_vram_headroom_ratio < 0.08 {
		return .gpu_vram
	}
	if snap.disk_total_bytes > 0
		&& (f64(snap.disk_free_bytes) / f64(snap.disk_total_bytes)) < 0.05 {
		return .disk_space
	}
	if snap.psi_io.available
		&& (snap.psi_io.full_avg10 >= 15.0 || snap.psi_io.some_avg10 >= 30.0) {
		return .io_pressure
	}
	if (snap.psi_cpu.available && snap.psi_cpu.some_avg10 >= 40.0)
		|| (snap.cpu_cores > 0 && snap.load_avg_1m >= f64(snap.cpu_cores) * 1.5) {
		return .cpu_pressure
	}
	return .none
}

pub fn configure_host_ram_guard(reserve_mb int, limit_mb int) {
	res_b := checked_mib_to_bytes(if reserve_mb < 0 { 0 } else { reserve_mb })
	lim_b := checked_mib_to_bytes(if limit_mb < 0 { 0 } else { limit_mb })
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	g.reserve_headroom_bytes = res_b
	g.configured_limit_bytes = lim_b
}

pub fn host_ram_guard_stats() (u64, u64, u64) {
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	return g.denials_total, g.inflight_reserved_bytes, g.reserve_headroom_bytes
}

pub fn track_pinned_alloc(ptr voidptr, bytes u64) {
	if ptr == unsafe { nil } || bytes == 0 {
		return
	}
	key := u64(ptr)
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	if prev := g.pinned_allocs[key] {
		g.pinned_live_bytes = saturating_sub_u64(g.pinned_live_bytes, prev)
	}
	g.pinned_allocs[key] = bytes
	g.pinned_live_bytes = saturating_add_u64(g.pinned_live_bytes, bytes)
}

pub fn track_pinned_free(ptr voidptr) {
	if ptr == unsafe { nil } {
		return
	}
	key := u64(ptr)
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	if prev := g.pinned_allocs[key] {
		g.pinned_live_bytes = saturating_sub_u64(g.pinned_live_bytes, prev)
		g.pinned_allocs.delete(key)
	}
}

pub fn probe_hardware_resources(disk_path string) HardwareResourceSnapshot {
	return probe_hardware_resources_with_gpu(disk_path, []GpuDeviceMemInfo{})
}

pub fn probe_hardware_resources_cached(path string, ttl_ms u64) HardwareResourceSnapshot {
	if ttl_ms == 0 {
		return probe_hardware_resources(path)
	}
	max_i64_u64 := u64(0x7fffffffffffffff)
	ttl_ns := if ttl_ms > max_i64_u64 / u64(1_000_000) {
		i64(max_i64_u64)
	} else {
		i64(ttl_ms * u64(1_000_000))
	}
	now_ns := time.sys_mono_now()
	mut g := g_host_ram_guard
	g.mu.lock()
	if g.cached_hw_valid && g.cached_hw_disk_path == path && now_ns >= g.cached_hw_mono_ns
		&& (now_ns - g.cached_hw_mono_ns) < ttl_ns {
		cached := HardwareResourceSnapshot{
			...g.cached_hw_snap
			gpu_devices: g.cached_hw_snap.gpu_devices.clone()
		}
		g.mu.unlock()
		return cached
	}
	g.mu.unlock()

	snap := probe_hardware_resources(path)
	done_ns := time.sys_mono_now()
	g.mu.lock()
	g.cached_hw_snap = HardwareResourceSnapshot{
		...snap
		gpu_devices: snap.gpu_devices.clone()
	}
	g.cached_hw_disk_path = path
	g.cached_hw_mono_ns = done_ns
	g.cached_hw_valid = true
	g.mu.unlock()
	return snap
}

pub fn probe_hardware_resources_with_gpu(disk_path string, gpu_devices []GpuDeviceMemInfo) HardwareResourceSnapshot {
	mem_raw := os.read_file('/proc/meminfo') or {
		eprintln('[sys] WARN: probe_hardware_resources failed reading /proc/meminfo: ${err}')
		''
	}
	mem := parse_proc_meminfo(mem_raw)
	cg := read_live_cgroup_mem()
	rss_b := read_live_vm_rss_bytes()

	mut g := g_host_ram_guard
	g.mu.lock()
	reserve_b := g.reserve_headroom_bytes
	limit_b := g.configured_limit_bytes
	inflight_b := g.inflight_reserved_bytes
	pinned_b := g.pinned_live_bytes
	g.mu.unlock()

	eff_avail := if mem.ok {
		compute_effective_available(mem.available_bytes, cg, limit_b, rss_b, pinned_b)
	} else {
		u64(0)
	}
	allocatable := saturating_sub_u64(saturating_sub_u64(eff_avail, reserve_b), inflight_b)

	mut gpu_free_b := u64(0)
	mut gpu_total_b := u64(0)
	for dev in gpu_devices {
		gpu_free_b = saturating_add_u64(gpu_free_b, dev.free_bytes)
		gpu_total_b = saturating_add_u64(gpu_total_b, dev.total_bytes)
	}
	gpu_live_b := saturating_sub_u64(gpu_total_b, gpu_free_b)

	resolved_disk, disk_free_b, disk_total_b := probe_disk_space(disk_path)
	load_raw := os.read_file('/proc/loadavg') or {
		eprintln('[sys] WARN: probe_hardware_resources failed reading /proc/loadavg: ${err}')
		''
	}
	load_1m := parse_loadavg_1m(load_raw)
	cg_psi_mem := if cg.active && cg.leaf_dir.len > 0 {
		read_psi_file(os.join_path(cg.leaf_dir, 'memory.pressure'))
	} else {
		PsiPressure{}
	}
	psi_mem := if cg_psi_mem.available {
		cg_psi_mem
	} else {
		read_psi_file('/proc/pressure/memory')
	}
	psi_cpu := read_psi_file('/proc/pressure/cpu')
	psi_io := read_psi_file('/proc/pressure/io')

	host_ratio := if mem.ok && mem.total_bytes > 0 {
		f64(allocatable) / f64(mem.total_bytes)
	} else {
		0.0
	}
	gpu_ratio := if gpu_total_b > 0 {
		f64(gpu_free_b) / f64(gpu_total_b)
	} else {
		0.0
	}

	mut snap := HardwareResourceSnapshot{
		host_ram_total_bytes:      mem.total_bytes
		host_ram_available_bytes:  mem.available_bytes
		host_ram_free_bytes:       mem.free_bytes
		host_swap_total_bytes:     mem.swap_total_bytes
		host_swap_free_bytes:      mem.swap_free_bytes
		meminfo_ok:                mem.ok
		cgroup_limit_bytes:        cg.limit_bytes
		cgroup_high_bytes:         cg.high_bytes
		cgroup_max_bytes:          cg.max_bytes
		cgroup_level_high_bytes:   cg.level_high_bytes
		cgroup_level_max_bytes:    cg.level_max_bytes
		cgroup_swap_limit_bytes:   cg.swap_limit_bytes
		cgroup_current_bytes:      cg.current_bytes
		cgroup_available_bytes:    cg.available_bytes
		cgroup_active:             cg.active
		effective_available_bytes: eff_avail
		reserve_headroom_bytes:    reserve_b
		inflight_reserved_bytes:   inflight_b
		pinned_live_bytes:         pinned_b
		process_rss_bytes:         rss_b
		allocatable_bytes:         allocatable
		gpu_devices:               gpu_devices.clone()
		gpu_vram_free_bytes:       gpu_free_b
		gpu_vram_total_bytes:      gpu_total_b
		gpu_device_live_bytes:     gpu_live_b
		disk_path:                 resolved_disk
		disk_free_bytes:           disk_free_b
		disk_total_bytes:          disk_total_b
		cpu_cores:                 runtime.nr_cpus()
		load_avg_1m:               load_1m
		psi_memory:                psi_mem
		psi_cpu:                   psi_cpu
		psi_io:                    psi_io
		host_ram_headroom_ratio:   host_ratio
		gpu_vram_headroom_ratio:   gpu_ratio
	}
	return HardwareResourceSnapshot{
		...snap
		bottleneck: classify_hardware_bottleneck(&snap)
	}
}

fn check_host_ram_alloc_locked(mut g HostRamGuardState, mem ProcMemInfo, cg CgroupMemReading, rss_b u64, bytes u64, purpose string) !(u64, u64) {
	if !mem.ok {
		g.denials_total++
		return error('host RAM guard denied ${purpose} (requested=${bytes}): /proc/meminfo unreadable or MemAvailable=0')
	}
	// Hard admission enforces cgroup memory.max (not soft memory.high throttling).
	hard_cg := if cg.active {
		CgroupMemReading{
			...cg
			active:          cg.has_hard_limit
			available_bytes: cg.hard_available_bytes
		}
	} else {
		cg
	}
	eff_avail := compute_effective_available(mem.available_bytes, hard_cg, g.configured_limit_bytes,
		rss_b, g.pinned_live_bytes)
	allocatable := saturating_sub_u64(saturating_sub_u64(eff_avail, g.reserve_headroom_bytes),
		g.inflight_reserved_bytes)
	if bytes > allocatable {
		g.denials_total++
		return error('host RAM guard denied ${purpose}: requested=${bytes} > allocatable=${allocatable} (effective_avail=${eff_avail}, reserve_headroom=${g.reserve_headroom_bytes}, inflight_reserved=${g.inflight_reserved_bytes}, cgroup_hard_active=${hard_cg.active})')
	}
	return eff_avail, allocatable
}

pub fn guard_host_ram_alloc(bytes u64, purpose string) ! {
	if bytes == 0 {
		return
	}
	mem_raw := os.read_file('/proc/meminfo') or {
		eprintln('[sys] WARN: guard_host_ram_alloc failed reading /proc/meminfo: ${err}')
		''
	}
	mem := parse_proc_meminfo(mem_raw)
	cg := read_live_cgroup_mem()
	rss_b := read_live_vm_rss_bytes()
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	check_host_ram_alloc_locked(mut g, mem, cg, rss_b, bytes, purpose)!
}

pub fn reserve_host_ram(bytes u64, purpose string) !u64 {
	if bytes == 0 {
		return 0
	}
	mem_raw := os.read_file('/proc/meminfo') or {
		eprintln('[sys] WARN: reserve_host_ram failed reading /proc/meminfo: ${err}')
		''
	}
	mem := parse_proc_meminfo(mem_raw)
	cg := read_live_cgroup_mem()
	rss_b := read_live_vm_rss_bytes()
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	check_host_ram_alloc_locked(mut g, mem, cg, rss_b, bytes, purpose)!
	g.inflight_reserved_bytes = saturating_add_u64(g.inflight_reserved_bytes, bytes)
	return bytes
}

pub fn release_host_ram_reservation(bytes u64) {
	if bytes == 0 {
		return
	}
	mut g := g_host_ram_guard
	g.mu.lock()
	defer {
		g.mu.unlock()
	}
	g.inflight_reserved_bytes = saturating_sub_u64(g.inflight_reserved_bytes, bytes)
}

pub fn clamp_host_ram_budget_bytes(requested u64, purpose string) !u64 {
	mem_raw := os.read_file('/proc/meminfo') or {
		return error('host RAM budget clamp failed for ${purpose}: /proc/meminfo unreadable: ${err}')
	}
	mem := parse_proc_meminfo(mem_raw)
	if !mem.ok {
		return error('host RAM budget clamp failed for ${purpose}: /proc/meminfo unreadable or MemAvailable=0')
	}
	cg := read_live_cgroup_mem()
	rss_b := read_live_vm_rss_bytes()
	mut g := g_host_ram_guard
	g.mu.lock()
	eff_avail := compute_effective_available(mem.available_bytes, cg, g.configured_limit_bytes,
		rss_b, g.pinned_live_bytes)
	allocatable := saturating_sub_u64(saturating_sub_u64(eff_avail, g.reserve_headroom_bytes),
		g.inflight_reserved_bytes)
	g.mu.unlock()
	if allocatable == 0 {
		return error('host RAM budget clamp failed for ${purpose}: allocatable host RAM is 0 (effective_avail=${eff_avail}, cgroup_active=${cg.active})')
	}
	if requested < allocatable {
		return requested
	}
	return allocatable
}

pub struct SysStatVfs {
pub:
	bsize       u64
	frsize      u64
	blocks      u64
	bfree       u64
	bavail      u64
	free_bytes  u64
	total_bytes u64
}

pub fn statvfs_info(path string) !SysStatVfs {
	mut st := C.statvfs{}
	if C.statvfs(&char(path.str), &st) != 0 {
		return error('statvfs failed for ${path} (errno=${last_errno()})')
	}
	blk := if st.f_frsize > 0 { st.f_frsize } else { st.f_bsize }
	if blk == 0 {
		return error('statvfs returned zero block size for ${path}')
	}
	free_b := if st.f_bavail > max_u64_val / blk {
		max_u64_val
	} else {
		st.f_bavail * blk
	}
	total_b := if st.f_blocks > max_u64_val / blk {
		max_u64_val
	} else {
		st.f_blocks * blk
	}
	return SysStatVfs{
		bsize:       st.f_bsize
		frsize:      st.f_frsize
		blocks:      st.f_blocks
		bfree:       st.f_bfree
		bavail:      st.f_bavail
		free_bytes:  free_b
		total_bytes: total_b
	}
}

pub fn statvfs_free_bytes(path string) !u64 {
	return statvfs_info(path)!.free_bytes
}
