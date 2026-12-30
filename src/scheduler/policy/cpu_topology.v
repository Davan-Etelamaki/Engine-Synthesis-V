module policy

import os

const default_sysfs_cpu_root = '/sys/devices/system/cpu'
const max_cpulist_range_span = 4096
const max_cpulist_total_ids = 16384

struct RawSysfsCpu {
	cpu_id    int
	pkg_id    int
	core_id   int
	numa_node int
	l3_key    string
	capacity  int
	has_cap   bool
}

fn parse_strict_nonneg_int(raw string) ?int {
	s := raw.trim_space()
	if s.len == 0 {
		return none
	}
	mut val := 0
	for i := 0; i < s.len; i++ {
		ch := s[i]
		if ch < `0` || ch > `9` {
			return none
		}
		d := int(ch - `0`)
		if val > (max_int - d) / 10 {
			return none
		}
		val = val * 10 + d
	}
	return val
}

fn parse_prefixed_id(name string, prefix string) ?int {
	if !name.starts_with(prefix) || name.len <= prefix.len {
		return none
	}
	return parse_strict_nonneg_int(name[prefix.len..])
}

fn parse_cpulist(raw string) ?[]int {
	s := raw.trim_space()
	if s.len == 0 {
		return none
	}
	mut ids := []int{}
	parts := s.split(',')
	for part in parts {
		tok := part.trim_space()
		if tok.len == 0 {
			return none
		}
		if dash := tok.index('-') {
			if dash == 0 || dash == tok.len - 1 || tok.index_after('-', dash + 1) != none {
				return none
			}
			lo := parse_strict_nonneg_int(tok[..dash]) or { return none }
			hi := parse_strict_nonneg_int(tok[dash + 1..]) or { return none }
			if hi < lo || hi - lo > max_cpulist_range_span {
				return none
			}
			span := hi - lo
			if ids.len + span + 1 > max_cpulist_total_ids {
				return none
			}
			for off := 0; off <= span; off++ {
				ids << lo + off
			}
		} else {
			id := parse_strict_nonneg_int(tok) or { return none }
			if ids.len + 1 > max_cpulist_total_ids {
				return none
			}
			ids << id
		}
	}
	if ids.len == 0 {
		return none
	}
	ids.sort()
	mut dedup := []int{cap: ids.len}
	for id in ids {
		if dedup.len == 0 || dedup[dedup.len - 1] != id {
			dedup << id
		}
	}
	return dedup
}

struct CacheIndexDir {
	idx  int
	name string
}

fn read_l3_group_key(cpu_dir string) string {
	cache_dir := os.join_path(cpu_dir, 'cache')
	if !os.is_dir(cache_dir) {
		return ''
	}
	entries := os.ls(cache_dir) or {
		eprintln('[cpu_topology] WARN: failed to list ${cache_dir}: ${err}')
		return ''
	}
	mut indices := []CacheIndexDir{}
	for entry in entries {
		idx := parse_prefixed_id(entry, 'index') or { continue }
		indices << CacheIndexDir{
			idx:  idx
			name: entry
		}
	}
	indices.sort_with_compare(fn (a &CacheIndexDir, b &CacheIndexDir) int {
		return if a.idx < b.idx {
			-1
		} else if a.idx > b.idx {
			1
		} else {
			0
		}
	})
	for item in indices {
		idx_dir := os.join_path(cache_dir, item.name)
		level_path := os.join_path(idx_dir, 'level')
		if !os.is_file(level_path) {
			continue
		}
		level_raw := os.read_file(level_path) or {
			eprintln('[cpu_topology] WARN: failed to read ${level_path}: ${err}')
			continue
		}
		level := parse_strict_nonneg_int(level_raw) or { continue }
		if level != 3 {
			continue
		}
		list_path := os.join_path(idx_dir, 'shared_cpu_list')
		if !os.is_file(list_path) {
			continue
		}
		list_raw := os.read_file(list_path) or {
			eprintln('[cpu_topology] WARN: failed to read ${list_path}: ${err}')
			continue
		}
		ids := parse_cpulist(list_raw) or { continue }
		mut parts := []string{cap: ids.len}
		for id in ids {
			parts << id.str()
		}
		return parts.join(',')
	}
	return ''
}

fn read_cpu_numa_node(cpu_dir string, fallback_pkg int) int {
	entries := os.ls(cpu_dir) or {
		eprintln('[cpu_topology] WARN: failed to list ${cpu_dir}: ${err}')
		return fallback_pkg
	}
	mut best := -1
	for entry in entries {
		nid := parse_prefixed_id(entry, 'node') or { continue }
		if !os.is_dir(os.join_path(cpu_dir, entry)) {
			continue
		}
		if best < 0 || nid < best {
			best = nid
		}
	}
	return if best >= 0 { best } else { fallback_pkg }
}

// parse_cpu_topology_from_dir parses Linux sysfs CPU topology and L3 CCD
// groupings under root (typically /sys/devices/system/cpu). Missing,
// unreadable, offline, or malformed entries are skipped gracefully.
pub fn parse_cpu_topology_from_dir(root string) []CpuCoreInfo {
	if root.len == 0 || !os.is_dir(root) {
		return []CpuCoreInfo{}
	}
	entries := os.ls(root) or {
		eprintln('[cpu_topology] WARN: failed to list ${root}: ${err}')
		return []CpuCoreInfo{}
	}
	mut raw := []RawSysfsCpu{}
	for entry in entries {
		cpu_id := parse_prefixed_id(entry, 'cpu') or { continue }
		cpu_dir := os.join_path(root, entry)
		if !os.is_dir(cpu_dir) {
			continue
		}
		online_path := os.join_path(cpu_dir, 'online')
		if os.is_file(online_path) {
			online_raw := os.read_file(online_path) or {
				eprintln('[cpu_topology] WARN: failed to read ${online_path}: ${err}')
				continue
			}
			online_state := online_raw.trim_space()
			if online_state == '0' {
				continue
			}
			if online_state != '1' {
				eprintln('[cpu_topology] WARN: invalid online state in ${online_path}')
				continue
			}
		}
		topo_dir := os.join_path(cpu_dir, 'topology')
		pkg_path := os.join_path(topo_dir, 'physical_package_id')
		core_path := os.join_path(topo_dir, 'core_id')
		if !os.is_file(pkg_path) || !os.is_file(core_path) {
			continue
		}
		pkg_raw := os.read_file(pkg_path) or {
			eprintln('[cpu_topology] WARN: failed to read ${pkg_path}: ${err}')
			continue
		}
		core_raw := os.read_file(core_path) or {
			eprintln('[cpu_topology] WARN: failed to read ${core_path}: ${err}')
			continue
		}
		pkg_id := parse_strict_nonneg_int(pkg_raw) or { continue }
		core_id := parse_strict_nonneg_int(core_raw) or { continue }
		numa_node := read_cpu_numa_node(cpu_dir, pkg_id)
		l3_key := read_l3_group_key(cpu_dir)
		mut has_cap := false
		mut capacity := 0
		cap_path := os.join_path(cpu_dir, 'cpu_capacity')
		if os.is_file(cap_path) {
			cap_raw := os.read_file(cap_path) or {
				eprintln('[cpu_topology] WARN: failed to read ${cap_path}: ${err}')
				''
			}
			if cap_raw.len > 0 {
				if parsed_cap := parse_strict_nonneg_int(cap_raw) {
					has_cap = true
					capacity = parsed_cap
				} else {
					eprintln('[cpu_topology] WARN: invalid cpu_capacity in ${cap_path}')
				}
			}
		}
		raw << RawSysfsCpu{
			cpu_id:    cpu_id
			pkg_id:    pkg_id
			core_id:   core_id
			numa_node: numa_node
			l3_key:    l3_key
			capacity:  capacity
			has_cap:   has_cap
		}
	}
	if raw.len == 0 {
		return []CpuCoreInfo{}
	}
	raw.sort_with_compare(fn (a &RawSysfsCpu, b &RawSysfsCpu) int {
		if a.pkg_id != b.pkg_id {
			return if a.pkg_id < b.pkg_id { -1 } else { 1 }
		}
		if a.core_id != b.core_id {
			return if a.core_id < b.core_id { -1 } else { 1 }
		}
		return if a.cpu_id < b.cpu_id {
			-1
		} else if a.cpu_id > b.cpu_id {
			1
		} else {
			0
		}
	})

	mut multi_pkg := false
	mut all_have_cap := true
	mut min_cap := 0
	mut max_cap := 0
	for i, r in raw {
		if r.pkg_id != 0 {
			multi_pkg = true
		}
		if !r.has_cap {
			all_have_cap = false
		} else if i == 0 || r.capacity < min_cap {
			min_cap = r.capacity
		}
		if r.has_cap && (i == 0 || r.capacity > max_cap) {
			max_cap = r.capacity
		}
	}
	// Only classify P vs E cores when capacity spread is clearly hybrid (>= 30%),
	// avoiding demoting middle tiers on 3-tier ARM or standard cores on favored-core turbo CPUs.
	use_cap_for_p := all_have_cap && max_cap > min_cap
		&& (min_cap == 0 || f64(max_cap) >= f64(min_cap) * 1.3)

	// Map unique (pkg_id, L3 shared_cpu_list) groups ordered by smallest cpu_id to dense domains.
	mut l3_min_cpu := map[string]int{}
	for r in raw {
		key := if r.l3_key.len > 0 { 'pkg:${r.pkg_id}:l3:${r.l3_key}' } else { 'pkg:${r.pkg_id}' }
		if cur := l3_min_cpu[key] {
			if r.cpu_id < cur {
				l3_min_cpu[key] = r.cpu_id
			}
		} else {
			l3_min_cpu[key] = r.cpu_id
		}
	}
	mut l3_keys := l3_min_cpu.keys()
	l3_keys.sort_with_compare(fn [l3_min_cpu] (a &string, b &string) int {
		ma := l3_min_cpu[*a] or { 0 }
		mb := l3_min_cpu[*b] or { 0 }
		if ma != mb {
			return if ma < mb { -1 } else { 1 }
		}
		return if *a < *b {
			-1
		} else if *a > *b {
			1
		} else {
			0
		}
	})
	mut l3_domain_map := map[string]int{}
	for idx, key in l3_keys {
		l3_domain_map[key] = idx
	}

	// Lowest cpu_id sharing (pkg_id, core_id) is primary; higher siblings are SMT.
	mut core_phys_id := map[string]int{}
	mut next_phys_id := 0
	mut out := []CpuCoreInfo{cap: raw.len}
	for r in raw {
		core_key := '${r.pkg_id}:${r.core_id}'
		mut is_smt := false
		mut phys_id := r.core_id
		if existing_phys := core_phys_id[core_key] {
			is_smt = true
			phys_id = existing_phys
		} else {
			if multi_pkg {
				phys_id = next_phys_id
				next_phys_id++
			}
			core_phys_id[core_key] = phys_id
		}
		l3_key := if r.l3_key.len > 0 { 'pkg:${r.pkg_id}:l3:${r.l3_key}' } else { 'pkg:${r.pkg_id}' }
		is_p := if use_cap_for_p { r.capacity > min_cap } else { true }
		out << CpuCoreInfo{
			cpu_id:      r.cpu_id
			physical_id: phys_id
			l3_domain:   l3_domain_map[l3_key] or { r.pkg_id }
			numa_node:   r.numa_node
			is_p_core:   is_p
			is_smt:      is_smt
		}
	}
	out.sort_with_compare(fn (a &CpuCoreInfo, b &CpuCoreInfo) int {
		return if a.cpu_id < b.cpu_id {
			-1
		} else if a.cpu_id > b.cpu_id {
			1
		} else {
			0
		}
	})
	return out
}

// discover_cpu_topology reads the host Linux sysfs CPU/CCD topology from
// /sys/devices/system/cpu, returning an empty slice when unavailable.
pub fn discover_cpu_topology() []CpuCoreInfo {
	return parse_cpu_topology_from_dir(default_sysfs_cpu_root)
}
