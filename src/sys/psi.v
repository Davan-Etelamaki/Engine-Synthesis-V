module sys

import os
import strconv

// PsiMemoryStats captures Linux /proc/pressure/memory stall averages and totals.
pub struct PsiMemoryStats {
pub:
	some_avg10  f32
	some_avg60  f32
	some_avg300 f32
	some_total  u64
	full_avg10  f32
	full_avg60  f32
	full_avg300 f32
	full_total  u64
	valid       bool
}

// parse_psi_memory parses Linux /proc/pressure/memory text into PsiMemoryStats.
pub fn parse_psi_memory(raw string) PsiMemoryStats {
	mut out := PsiMemoryStats{}
	mut saw_any := false
	for line_raw in raw.split_into_lines() {
		line := line_raw.trim_space()
		if line.len == 0 {
			continue
		}
		is_some := line.starts_with('some ')
		is_full := line.starts_with('full ')
		if !is_some && !is_full {
			continue
		}
		saw_any = true
		for tok in line.split(' ') {
			if tok.starts_with('avg10=') {
				v := f32(strconv.atof64(tok.all_after('avg10=')) or { 0.0 })
				if is_some {
					out = PsiMemoryStats{ ...out, some_avg10: v }
				} else {
					out = PsiMemoryStats{ ...out, full_avg10: v }
				}
			} else if tok.starts_with('avg60=') {
				v := f32(strconv.atof64(tok.all_after('avg60=')) or { 0.0 })
				if is_some {
					out = PsiMemoryStats{ ...out, some_avg60: v }
				} else {
					out = PsiMemoryStats{ ...out, full_avg60: v }
				}
			} else if tok.starts_with('avg300=') {
				v := f32(strconv.atof64(tok.all_after('avg300=')) or { 0.0 })
				if is_some {
					out = PsiMemoryStats{ ...out, some_avg300: v }
				} else {
					out = PsiMemoryStats{ ...out, full_avg300: v }
				}
			} else if tok.starts_with('total=') {
				v := strconv.parse_uint(tok.all_after('total='), 10, 64) or { u64(0) }
				if is_some {
					out = PsiMemoryStats{ ...out, some_total: v }
				} else {
					out = PsiMemoryStats{ ...out, full_total: v }
				}
			}
		}
	}
	return PsiMemoryStats{ ...out, valid: saw_any }
}

// read_host_psi_memory reads and parses /proc/pressure/memory; returns invalid stats if unavailable.
pub fn read_host_psi_memory() PsiMemoryStats {
	raw := os.read_file('/proc/pressure/memory') or { return PsiMemoryStats{} }
	return parse_psi_memory(raw)
}
