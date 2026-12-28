// Stable TU-hash-independent symbol stem normalization (mangled_stem) and
// structured JSON spill baseline ratchet for es-cuda-inspect.
module main

import json2
import os

struct SpillBaselineEntry {
	stem        string
	arch        string
	regs        int
	stack_bytes int
	local_bytes int
	stl_count   int
	ldl_count   int
}

struct SpillBaselineFile {
	schema         string = 'esv-cuda-spill-baseline'
	schema_version int    = 1
	entries        []SpillBaselineEntry
}

fn is_lower_hex_str(s string) bool {
	if s.len == 0 {
		return false
	}
	for i := 0; i < s.len; i++ {
		c := s[i]
		if !((c >= `0` && c <= `9`) || (c >= `a` && c <= `f`)) {
			return false
		}
	}
	return true
}

// Strips nvcc anonymous-namespace TU hashes (_GLOBAL__N__<8hex>_<len>_<file>_<8hex>)
// so kernel baseline keys remain stable across harmless line/relink shifts.
fn mangled_stem(name string) string {
	marker := '_GLOBAL__N__'
	idx := name.index(marker) or { return name }
	after := name[idx + marker.len..]
	if after.len < 12 || !is_lower_hex_str(after[..8]) || after[8] != `_` {
		return name
	}
	// Parse decimal length token after the first 8-hex TU hash.
	mut pos := 9
	mut num_end := pos
	for num_end < after.len && after[num_end].is_digit() {
		num_end++
	}
	if num_end == pos || num_end >= after.len || after[num_end] != `_` {
		return name
	}
	fname_len := after[pos..num_end].int()
	fname_start := num_end + 1
	if fname_len <= 0 || fname_start + fname_len + 9 > after.len {
		return name
	}
	fname := after[fname_start..fname_start + fname_len]
	hash_sep := fname_start + fname_len
	if after[hash_sep] != `_` || !is_lower_hex_str(after[hash_sep + 1..hash_sep + 9]) {
		return name
	}
	tail := after[hash_sep + 9..]
	return '${name[..idx]}_GLOBAL__N__${fname}${tail}'
}

fn build_baseline_from_reports(kernels []KernelReport) SpillBaselineFile {
	mut entries := []SpillBaselineEntry{cap: kernels.len}
	for k in kernels {
		entries << SpillBaselineEntry{
			stem:        mangled_stem(k.name)
			arch:        canonical_arch_name(k.arch)
			regs:        k.regs
			stack_bytes: k.stack_bytes
			local_bytes: k.local_bytes
			stl_count:   k.stl_count
			ldl_count:   k.ldl_count
		}
	}
	entries.sort_with_compare(fn (a &SpillBaselineEntry, b &SpillBaselineEntry) int {
		if a.arch < b.arch {
			return -1
		}
		if a.arch > b.arch {
			return 1
		}
		if a.stem < b.stem {
			return -1
		}
		if a.stem > b.stem {
			return 1
		}
		return 0
	})
	return SpillBaselineFile{
		entries: entries
	}
}

fn compare_against_spill_baseline(kernels []KernelReport, base SpillBaselineFile, strict_ratchet bool) []string {
	mut bmap := map[string]SpillBaselineEntry{}
	for e in base.entries {
		bmap['${e.arch}\t${e.stem}'] = e
	}
	mut seen := map[string]bool{}
	mut violations := []string{}
	for k in kernels {
		arch := canonical_arch_name(k.arch)
		stem := mangled_stem(k.name)
		key := '${arch}\t${stem}'
		seen[key] = true
		if b := bmap[key] {
			if k.stack_bytes > b.stack_bytes {
				violations << 'REGRESSION [${arch}] ${stem}: stack_bytes ${b.stack_bytes} -> ${k.stack_bytes}'
			}
			if k.local_bytes > b.local_bytes {
				violations << 'REGRESSION [${arch}] ${stem}: local_bytes ${b.local_bytes} -> ${k.local_bytes}'
			}
			if k.stl_count > b.stl_count || k.ldl_count > b.ldl_count {
				violations << 'REGRESSION [${arch}] ${stem}: stl/ldl ${b.stl_count}/${b.ldl_count} -> ${k.stl_count}/${k.ldl_count}'
			}
			if strict_ratchet && (k.stack_bytes < b.stack_bytes || k.local_bytes < b.local_bytes) {
				violations << 'RATCHET [${arch}] ${stem}: improved below baseline (${b.stack_bytes}/${b.local_bytes} -> ${k.stack_bytes}/${k.local_bytes}); tighten baseline'
			}
		} else if k.stack_bytes > 0 || k.local_bytes > 0 || k.stl_count > 0 || k.ldl_count > 0 {
			violations << 'NEW_SPILL [${arch}] ${stem}: stack=${k.stack_bytes} local=${k.local_bytes} stl=${k.stl_count} ldl=${k.ldl_count}'
		}
	}
	if strict_ratchet {
		for e in base.entries {
			key := '${e.arch}\t${e.stem}'
			if !seen[key] {
				violations << 'STALE_BASELINE [${e.arch}] ${e.stem}: absent from scanned kernels'
			}
		}
	}
	return violations
}

fn write_baseline_json_file(path string, kernels []KernelReport) ! {
	base := build_baseline_from_reports(kernels)
	tmp_path := '${path}.tmp.${os.getpid()}'
	os.write_file(tmp_path, json2.encode(base) + '\n')!
	if C.rename(tmp_path.str, path.str) != 0 {
		os.rm(tmp_path) or {
			eprintln('[es-cuda-inspect] WARN: rm ${tmp_path} failed: ${err}')
		}
		return error('atomic rename failed for ${path}')
	}
}

fn check_baseline_json_file(path string, kernels []KernelReport, strict_ratchet bool) ![]string {
	raw := os.read_file(path)!
	base := json2.decode[SpillBaselineFile](raw)!
	return compare_against_spill_baseline(kernels, base, strict_ratchet)
}
