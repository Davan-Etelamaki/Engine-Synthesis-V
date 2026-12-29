module checks

import model
import os

pub const check_unused_param = 'unused-param'
pub const check_dead_store = 'dead-store'
pub const check_swallowed_error_or = 'swallowed-error-or'
pub const check_discarded_result = 'discarded-result'
pub const check_unreachable_code = 'unreachable-code'
pub const check_narrowing_ptr_cast = 'narrowing-ptr-cast'

pub const check_http_param_dead_end = 'http-param-dead-end'
pub const check_ui_server_mismatch = 'ui-server-key-mismatch'
pub const check_cuda_ffi_elf_mismatch = 'cuda-ffi-elf-mismatch'
pub const check_orphan_pub_fn = 'orphan-pub-fn'
pub const check_lock_in_readonly_route = 'lock-in-readonly-route'

pub const check_loop_heap_alloc = 'loop-heap-alloc'
pub const check_large_value_param = 'large-value-param'
pub const check_high_cc_untested = 'high-complexity-untested'

pub const check_unbounded_struct_collection = 'unbounded-struct-collection'
pub const check_goroutine_spawn_in_hot_path = 'goroutine-spawn-in-hot-path'
pub const check_unpaired_native_alloc = 'unpaired-native-alloc'
pub const check_unbounded_cache_zero_limit = 'unbounded-cache-zero-limit'

pub const check_cuda_bank_conflict = 'cuda-bank-conflict-pow2'
pub const check_cuda_sw_fp16_mask = 'cuda-sw-fp16-bitmask'

pub struct FlowCallbacks {
pub:
	orphans_fn   fn (&model.GraphIndex) []model.InvariantViolation = unsafe { nil }
	rev_tests_fn fn (&model.GraphIndex, []string) []string         = unsafe { nil }
}

pub struct LineRange {
pub mut:
	start int
	end   int
}

pub struct LineFilter {
pub mut:
	active bool
	ranges map[string][]LineRange
}

pub struct CachedGlobFilter {
mut:
	cache map[string]bool
}

pub fn (mut f CachedGlobFilter) match_glob(pattern string, text string) bool {
	if pattern == '*' || pattern == '**' {
		return true
	}
	key := '${pattern}\x00${text}'
	if hit := f.cache[key] {
		return hit
	}
	res := glob_match_impl(pattern, text)
	f.cache[key] = res
	return res
}

fn glob_match_impl(pat string, text string) bool {
	mut pi := 0
	mut ti := 0
	mut star_pi := -1
	mut star_ti := -1
	for ti < text.len {
		if pi < pat.len && (pat[pi] == `?` || pat[pi] == text[ti]) {
			pi++
			ti++
		} else if pi < pat.len && pat[pi] == `*` {
			for pi < pat.len && pat[pi] == `*` {
				pi++
			}
			star_pi = pi
			star_ti = ti
		} else if star_pi != -1 {
			star_ti++
			ti = star_ti
			pi = star_pi
		} else {
			return false
		}
	}
	for pi < pat.len && pat[pi] == `*` {
		pi++
	}
	return pi == pat.len
}

pub struct CheckMeta {
pub:
	id       string
	severity string
	category string
}

pub struct CheckRegistry {
pub mut:
	checks        []CheckMeta
	enabled_globs []string
	exclude_globs []string
	filter        CachedGlobFilter
	timings_us    map[string]i64
}

pub fn new_check_registry(checks_spec string, exclude_spec string) CheckRegistry {
	mut reg := CheckRegistry{
		checks:     [
			CheckMeta{ id: check_unused_param, severity: 'advisory', category: 'cfg' },
			CheckMeta{ id: check_dead_store, severity: 'advisory', category: 'cfg' },
			CheckMeta{ id: check_swallowed_error_or, severity: 'error', category: 'cfg' },
			CheckMeta{ id: check_discarded_result, severity: 'error', category: 'cfg' },
			CheckMeta{ id: check_unreachable_code, severity: 'error', category: 'cfg' },
			CheckMeta{ id: check_narrowing_ptr_cast, severity: 'error', category: 'cfg' },
			CheckMeta{ id: check_http_param_dead_end, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_ui_server_mismatch, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_cuda_ffi_elf_mismatch, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_orphan_pub_fn, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_orphan_private_fn, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_visibility_downgrade, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_lock_in_readonly_route, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_loop_heap_alloc, severity: 'advisory', category: 'perf' },
			CheckMeta{ id: check_large_value_param, severity: 'advisory', category: 'perf' },
			CheckMeta{ id: check_high_cc_untested, severity: 'advisory', category: 'perf' },
			CheckMeta{ id: check_cuda_bank_conflict, severity: 'advisory', category: 'perf' },
			CheckMeta{ id: check_cuda_sw_fp16_mask, severity: 'advisory', category: 'perf' },
			CheckMeta{ id: check_unbounded_struct_collection, severity: 'error', category: 'memory' },
			CheckMeta{ id: check_goroutine_spawn_in_hot_path, severity: 'error', category: 'memory' },
			CheckMeta{ id: check_unpaired_native_alloc, severity: 'error', category: 'memory' },
			CheckMeta{ id: check_unbounded_cache_zero_limit, severity: 'error', category: 'memory' },
			CheckMeta{ id: check_agent_tool_dispatch_parity, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_agent_skill_tool_ref, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_ui_dom_integrity, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_diffusion_arch_test_cov, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_asset_lookup_canonical, severity: 'error', category: 'flow' },
			CheckMeta{ id: check_ui_css_layout_stacking, severity: 'error', category: 'flow' },
		]
		timings_us: map[string]i64{}
	}
	for c in reg.checks {
		reg.timings_us[c.id] = 0
	}
	if checks_spec.len > 0 {
		for tok in checks_spec.split(',') {
			t := tok.trim_space()
			if t.len > 0 {
				reg.enabled_globs << t
			}
		}
	}
	if exclude_spec.len > 0 {
		for tok in exclude_spec.split(',') {
			t := tok.trim_space()
			if t.len > 0 {
				reg.exclude_globs << t
			}
		}
	}
	return reg
}

pub fn (mut reg CheckRegistry) is_path_excluded(rel_path string) bool {
	for pat in reg.exclude_globs {
		if reg.filter.match_glob(pat, rel_path) {
			return true
		}
	}
	return false
}

pub fn (mut reg CheckRegistry) is_check_enabled(check_id string) bool {
	if reg.enabled_globs.len == 0 {
		return true
	}
	mut matched := false
	for pat in reg.enabled_globs {
		if pat.starts_with('-') {
			if reg.filter.match_glob(pat[1..], check_id) {
				matched = false
			}
		} else if reg.filter.match_glob(pat, check_id) {
			matched = true
		}
	}
	return matched
}

pub fn (mut reg CheckRegistry) add_timing(check_id string, us i64) {
	reg.timings_us[check_id] = (reg.timings_us[check_id] or { i64(0) }) + us
}

pub fn parse_line_filter_spec(spec string) LineFilter {
	mut lf := LineFilter{
		active: false
		ranges: map[string][]LineRange{}
	}
	if spec.trim_space().len == 0 {
		return lf
	}
	lf.active = true
	for entry in spec.split(',') {
		t := entry.trim_space()
		if !t.contains(':') {
			continue
		}
		file := t.all_before(':')
		span := t.all_after(':')
		if span.contains('-') {
			s := span.all_before('-').int()
			e := span.all_after('-').int()
			if s > 0 && e >= s {
				lf.ranges[file] << LineRange{ start: s, end: e }
			}
		} else {
			ln := span.int()
			if ln > 0 {
				lf.ranges[file] << LineRange{ start: ln, end: ln }
			}
		}
	}
	return lf
}

pub fn git_diff_line_filter(repo_root string) LineFilter {
	mut lf := LineFilter{
		active: true
		ranges: map[string][]LineRange{}
	}
	res := os.exec(['git', '-C', repo_root, 'diff', '-U0', 'HEAD'])
	if res.exit_code == 0 {
		mut cur_file := ''
		for line in res.output.split_into_lines() {
			if line.starts_with('+++ b/') {
				cur_file = line[6..].trim_space()
			} else if line.starts_with('@@ ') && cur_file.len > 0 {
				plus_part := line.all_after('+').all_before(' @@').all_before(' ')
				mut start := 0
				mut count := 1
				if plus_part.contains(',') {
					start = plus_part.all_before(',').int()
					count = plus_part.all_after(',').int()
				} else {
					start = plus_part.int()
				}
				if start > 0 && count > 0 {
					lf.ranges[cur_file] << LineRange{
						start: start
						end:   start + count - 1
					}
				}
			}
		}
	}
	st := os.exec(['git', '-C', repo_root, 'status', '--porcelain'])
	if st.exit_code == 0 {
		for line in st.output.split_into_lines() {
			if line.starts_with('?? ') {
				p := line[3..].trim_space()
				if p.ends_with('.v') && p.starts_with('src/') {
					lf.ranges[p] << LineRange{ start: 1, end: 1000000 }
				}
			}
		}
	}
	return lf
}

pub fn (lf &LineFilter) matches(file string, line int) bool {
	if !lf.active {
		return true
	}
	ranges := lf.ranges[file] or { return false }
	for r in ranges {
		if line >= r.start && line <= r.end {
			return true
		}
	}
	return false
}

// collect_filtered_diagnostics gathers single-walk CFG/perf diagnostics + cross-boundary
// flow & perf checks, applying CheckRegistry glob filters and LineFilter.
pub fn collect_filtered_diagnostics(g model.SolutionGraph, idx &model.GraphIndex, mut reg CheckRegistry, lf &LineFilter, cbs FlowCallbacks) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	for path, fg in g.files {
		if reg.is_path_excluded(path) {
			continue
		}
		for cid, us in fg.check_timings {
			reg.add_timing(cid, us)
		}
		for d in fg.diagnostics {
			if !reg.is_check_enabled(d.check_id) {
				continue
			}
			if !lf.matches(d.file, d.line) {
				continue
			}
			out << d
		}
	}
	// Cross-boundary flow checks.
	for d in run_flow_checks(g, idx, mut reg, cbs.orphans_fn) {
		if !reg.is_path_excluded(d.file) && lf.matches(d.file, d.line) {
			out << d
		}
	}
	// Post-resolution Result vs Option swallowed-or check.
	for d in run_swallowed_or_checks(g, idx, mut reg) {
		if !reg.is_path_excluded(d.file) && lf.matches(d.file, d.line) {
			out << d
		}
	}
	// Cross-file perf checks (CUDA advisory checks merged by caller in analyzer.v).
	for d in run_perf_post_checks(g, idx, mut reg, cbs.rev_tests_fn) {
		if !reg.is_path_excluded(d.file) && lf.matches(d.file, d.line) {
			out << d
		}
	}
	// Cross-function memory allocation & leak graph checks.
	for d in run_memory_post_checks(g, idx, mut reg, lf) {
		if !reg.is_path_excluded(d.file) && lf.matches(d.file, d.line) {
			out << d
		}
	}
	// Visibility-downgrade blocker check (git HEAD vs working tree).
	if g.repo_root.len > 0 {
		for d in run_visibility_downgrade_check(g.repo_root, mut reg) {
			if !reg.is_path_excluded(d.file) && lf.matches(d.file, d.line) {
				out << d
			}
		}
	}
	// Deep cross-surface contract & layout/stacking graph checks.
	for d in run_surface_checks(g, idx, mut reg) {
		if !reg.is_path_excluded(d.file) && lf.matches(d.file, d.line) {
			out << d
		}
	}
	if g.repo_root.len > 0 {
		for d in scan_native_cuda_c_allocs(g.repo_root, mut reg) {
			if lf.matches(d.file, d.line) {
				out << d
			}
		}
	}
	out.sort_with_compare(fn (a &model.CheckDiagnostic, b &model.CheckDiagnostic) int {
		if a.file != b.file {
			return if a.file < b.file { -1 } else { 1 }
		}
		if a.line != b.line {
			return if a.line < b.line { -1 } else { 1 }
		}
		return if a.check_id < b.check_id { -1 } else { 1 }
	})
	return out
}
