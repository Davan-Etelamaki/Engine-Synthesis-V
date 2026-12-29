module main

import checks
import model
import json2
import math
import os
import strings
import time

// build_treemap_payload projects SolutionGraph into hierarchical module -> file -> symbol
// nodes matching GET /v1/admin/trace/treemap in src/server/live_trace.v.
pub fn build_treemap_payload(g model.SolutionGraph, idx &model.GraphIndex, mod_filter []string) model.TreemapPayload {
	mut filter_set := map[string]bool{}
	for m in mod_filter {
		t := m.trim_space()
		if t.len > 0 {
			filter_set[t] = true
		}
	}
	// Detect directories that contain both direct files and subdirectories -> group direct files under <self>.
	mut dir_has_files := map[string]bool{}
	mut dir_has_subdirs := map[string]bool{}
	for path, _ in g.files {
		d := os.dir(path)
		dir_has_files[d] = true
		parent := os.dir(d)
		if parent.len > 0 && parent != d {
			dir_has_subdirs[parent] = true
		}
	}

	mut nodes := []model.TreemapNode{}
	mut file_keys := g.files.keys()
	file_keys.sort()

	for path in file_keys {
		fg := g.files[path]
		if fg.is_test {
			continue
		}
		if filter_set.len > 0 && fg.module_name !in filter_set {
			continue
		}
		d := os.dir(path)
		mod_label := if dir_has_files[d] && dir_has_subdirs[d] {
			'${fg.module_name}/<self>'
		} else {
			fg.module_name
		}
		for n in fg.nodes {
			if n.kind !in [model.node_kind_fn, model.node_kind_method, model.node_kind_http_route,
				model.node_kind_cuda_kernel, model.node_kind_ui_handler] {
				continue
			}
			est_loc := if n.cc > 0 { n.cc * 4 + 4 } else { 4 }
			is_surf := n.kind in [model.node_kind_http_route, model.node_kind_ui_handler]
				|| (n.is_pub && n.module_name in ['server', 'main'])
			mut suites := n.covering_suites.clone()
			if suites.len == 0 {
				tests := reverse_reachable_tests(idx, [n.id])
				if tests.len > 0 {
					limit := if tests.len < 8 { tests.len } else { 8 }
					suites = tests[..limit].clone()
				}
			}
			nodes << model.TreemapNode{
				id:              n.id
				name:            n.name
				mod_name:        mod_label
				file:            n.file
				kind:            n.kind
				loc:             est_loc
				cc:              n.cc
				line_cov_pct:    n.line_cov_pct
				branch_cov_pct:  n.branch_cov_pct
				is_surface:      is_surf
				covering_suites: suites
				hits:            n.trace_hits
			}
		}
	}
	return model.TreemapPayload{
		available:       true
		generated_at_ms: time.now().unix_milli()
		nodes:           nodes
	}
}

pub fn write_treemap_json(out_path string, payload model.TreemapPayload) ! {
	encoded := json2.encode(payload)
	if out_path == '-' {
		println(encoded)
		return
	}
	dir := os.dir(out_path)
	if dir.len > 0 && !os.is_dir(dir) {
		os.mkdir_all(dir)!
	}
	tmp := '${out_path}.tmp.${os.getpid()}'
	os.write_file(tmp, encoded)!
	os.mv(tmp, out_path)!
}

pub fn load_trace_overlay(path string) !model.TraceOverlaySnapshot {
	raw := os.read_file(path)!
	return json2.decode[model.TraceOverlaySnapshot](raw)!
}

pub fn apply_trace_overlay(mut g model.SolutionGraph, snap model.TraceOverlaySnapshot) int {
	mut by_name := map[string]model.TraceOverlayEntry{}
	mut by_kind_name := map[string]model.TraceOverlayEntry{}
	for e in snap.entries {
		by_name[e.name] = e
		by_kind_name['${e.kind}:${e.name}'] = e
	}
	mut matched_count := 0
	for path, mut fg in g.files {
		for mut n in fg.nodes {
			mut hit_entry := model.TraceOverlayEntry{}
			mut ok := false
			if e := by_kind_name['${n.kind}:${n.name}'] {
				hit_entry = e
				ok = true
			} else if e := by_name[n.name] {
				hit_entry = e
				ok = true
			}
			if ok && hit_entry.hits > 0 {
				n.trace_hits = hit_entry.hits
				if hit_entry.last_hit_ms > n.last_traced_ms {
					n.last_traced_ms = hit_entry.last_hit_ms
				}
				n.runtime_verified = true
				matched_count++
			}
		}
		g.files[path] = fg
	}
	return matched_count
}

// sqrt_heat_hex maps sqrt(stat / max_stat) in [0, 1] to a cool-to-hot RGB hex color.
pub fn sqrt_heat_hex(stat i64, max_stat i64) string {
	if stat <= 0 || max_stat <= 0 {
		return '#e8eef5'
	}
	t := math.sqrt(math.min(1.0, f64(stat) / f64(max_stat)))
	mut r := 0
	mut g := 0
	mut b := 0
	if t < 0.5 {
		u := t * 2.0
		r = int(math.round(232.0 + (245.0 - 232.0) * u))
		g = int(math.round(238.0 + (158.0 - 238.0) * u))
		b = int(math.round(245.0 + (11.0 - 245.0) * u))
	} else {
		u := (t - 0.5) * 2.0
		r = int(math.round(245.0 + (239.0 - 245.0) * u))
		g = int(math.round(158.0 + (68.0 - 158.0) * u))
		b = int(math.round(11.0 + (68.0 - 11.0) * u))
	}
	return '#${r:02x}${g:02x}${b:02x}'
}

fn dot_escape(s string) string {
	return s.replace('\\', '\\\\').replace('"', '\\"')
}

// export_weighted_dot emits a Graphviz DOT call graph with sqrt-normalized heat coloring.
pub fn export_weighted_dot(out_path string, g model.SolutionGraph, idx &model.GraphIndex, mod_filter []string) ! {
	mut filter_set := map[string]bool{}
	for m in mod_filter {
		t := m.trim_space()
		if t.len > 0 {
			filter_set[t] = true
		}
	}
	mut max_hits := i64(0)
	mut included := map[string]model.GraphNode{}
	for id, n in idx.nodes {
		if n.is_test || n.kind !in [model.node_kind_fn, model.node_kind_method, model.node_kind_http_route,
			model.node_kind_cuda_kernel] {
			continue
		}
		if filter_set.len > 0 && n.module_name !in filter_set {
			continue
		}
		included[id] = n
		if n.trace_hits > max_hits {
			max_hits = n.trace_hits
		}
	}

	mut sb := strings.new_builder(4096)
	sb.write_string('digraph solution_graph {\n')
	sb.write_string('  rankdir=LR;\n')
	sb.write_string('  node [shape=box, style=filled, fontname="monospace", fontsize=10];\n')
	mut ids := included.keys()
	ids.sort()
	for id in ids {
		n := included[id]
		color := sqrt_heat_hex(n.trace_hits, max_hits)
		lbl := '${n.name}\\ncc=${n.cc} hits=${n.trace_hits} cov=${n.line_cov_pct:.0f}%'
		sb.write_string('  "${dot_escape(id)}" [label="${dot_escape(lbl)}", fillcolor="${color}"];\n')
	}
	mut seen_e := map[string]bool{}
	for id in ids {
		for e in idx.out_edges[id] {
			if e.kind !in [model.edge_kind_calls, model.edge_kind_ffi_binds, model.edge_kind_handles_route] {
				continue
			}
			if e.to !in included {
				continue
			}
			k := '${id}->${e.to}'
			if k in seen_e {
				continue
			}
			seen_e[k] = true
			sb.write_string('  "${dot_escape(id)}" -> "${dot_escape(e.to)}" [label="${e.kind}"];\n')
		}
	}
	sb.write_string('}\n')
	out := sb.str()
	if out_path == '-' {
		println(out)
		return
	}
	dir := os.dir(out_path)
	if dir.len > 0 && !os.is_dir(dir) {
		os.mkdir_all(dir)!
	}
	tmp := '${out_path}.tmp.${os.getpid()}'
	os.write_file(tmp, out)!
	os.mv(tmp, out_path)!
}

fn shared_elem_size_bytes(code string) int {
	// Parse element type immediately after `__shared__` (skipping optional `volatile`/`const`).
	after := code.all_after('__shared__').trim_space()
	for tok in after.split_any(' \t') {
		t := tok.trim_space()
		if t.len == 0 || t in ['volatile', 'const', '__restrict__', 'alignas'] {
			continue
		}
		match t {
			'double', 'int64_t', 'uint64_t', 'size_t', 'long' { return 8 }
			'float', 'int', 'unsigned', 'int32_t', 'uint32_t', '__half2', 'half2', '__nv_bfloat162' { return 4 }
			'__half', 'half', '__nv_bfloat16', 'bfloat16', 'int16_t', 'uint16_t', 'short' { return 2 }
			'char', 'int8_t', 'uint8_t', 'bool', '__nv_fp8_e4m3', '__nv_fp8_e5m2' { return 1 }
			else {
				if t.starts_with('__nv_fp8') {
					return 1
				}
				return 0
			}
		}
	}
	return 0
}

fn shared_array_name(code string) string {
	before := code.all_before('[').trim_space()
	parts := before.split_any(' \t')
	for i := parts.len - 1; i >= 0; i-- {
		t := parts[i].trim_space()
		if t.len > 0 {
			return t
		}
	}
	return ''
}

fn enclosing_block_range(lines []string, decl_idx int) (int, int) {
	mut depth := 0
	mut start := decl_idx
	for i := decl_idx; i >= 0; i-- {
		l := lines[i].all_before('//')
		if i < decl_idx {
			for ch in l {
				if ch == `}` {
					depth++
				} else if ch == `{` {
					if depth == 0 {
						start = i
						break
					}
					depth--
				}
			}
			if start != decl_idx {
				break
			}
		}
	}
	depth = 0
	mut end := lines.len - 1
	for i := decl_idx; i < lines.len; i++ {
		l := lines[i].all_before('//')
		for ch in l {
			if ch == `{` {
				depth++
			} else if ch == `}` {
				if depth == 0 {
					end = i
					break
				}
				depth--
			}
		}
		if end != lines.len - 1 {
			break
		}
	}
	return start, end
}

fn has_xor_swizzle_in_enclosing_kernel(lines []string, decl_idx int, arr_name string) bool {
	if arr_name.len == 0 {
		return false
	}
	start, end := enclosing_block_range(lines, decl_idx)
	needle := '${arr_name}['
	for i := start; i <= end && i < lines.len; i++ {
		if i == decl_idx {
			continue
		}
		c := lines[i].all_before('//')
		if !c.contains(needle) || !c.contains('^') {
			continue
		}
		mut pos := 0
		for {
			hit := c.index_after(needle, pos) or { break }
			mut bdepth := 0
			mut has_xor := false
			for j := hit + arr_name.len; j < c.len; j++ {
				ch := c[j]
				if ch == `[` {
					bdepth++
				} else if ch == `]` {
					bdepth--
					if bdepth == 0 {
						if j + 1 < c.len && c[j + 1] == `[` {
							continue
						}
						break
					}
				} else if ch == `^` && bdepth > 0 {
					has_xor = true
					break
				}
			}
			if has_xor {
				return true
			}
			pos = hit + needle.len
		}
	}
	return false
}

fn is_lane_index_expr(raw string) bool {
	mut s := raw.trim_space()
	for s.starts_with('(') && s.ends_with(')') && s.len >= 2 {
		s = s[1..s.len - 1].trim_space()
	}
	if s.starts_with('int(') && s.ends_with(')') {
		s = s[4..s.len - 1].trim_space()
		for s.starts_with('(') && s.ends_with(')') && s.len >= 2 {
			s = s[1..s.len - 1].trim_space()
		}
	}
	if s == 'lane' {
		return true
	}
	norm := s.replace(' ', '').replace('\t', '')
	return norm == 'threadIdx.x&31' || norm == 'tid&31'
}

fn is_warp_lane_scratch_access_only(lines []string, decl_idx int, arr_name string) bool {
	if arr_name.len == 0 {
		return false
	}
	start, end := enclosing_block_range(lines, decl_idx)
	needle := '${arr_name}['
	mut saw_access := false
	for i := start; i <= end && i < lines.len; i++ {
		if i == decl_idx {
			continue
		}
		c := lines[i].all_before('//')
		if !c.contains(needle) {
			continue
		}
		mut pos := 0
		for {
			hit := c.index_after(needle, pos) or { break }
			if hit > 0 {
				prev := c[hit - 1]
				if prev.is_letter() || prev.is_digit() || prev == `_` {
					pos = hit + needle.len
					continue
				}
			}
			mut bdepth := 0
			mut first_end := -1
			for j := hit + arr_name.len; j < c.len; j++ {
				if c[j] == `[` {
					bdepth++
				} else if c[j] == `]` {
					bdepth--
					if bdepth == 0 {
						first_end = j
						break
					}
				}
			}
			if first_end < 0 || first_end + 1 >= c.len || c[first_end + 1] != `[` {
				pos = hit + needle.len
				continue
			}
			mut s2 := first_end + 2
			mut d2 := 1
			mut second_end := -1
			for j := s2; j < c.len; j++ {
				if c[j] == `[` {
					d2++
				} else if c[j] == `]` {
					d2--
					if d2 == 0 {
						second_end = j
						break
					}
				}
			}
			if second_end < 0 {
				return false
			}
			saw_access = true
			if !is_lane_index_expr(c[s2..second_end]) {
				return false
			}
			pos = second_end + 1
		}
	}
	return saw_access
}

fn has_explicit_smem_padding(inner string) bool {
	return inner.contains('+1') || inner.contains('+ 1') || inner.contains('+4')
		|| inner.contains('+ 4') || inner.contains('+8') || inner.contains('+ 8')
}

// scan_cuda_advisory_checks scans kernels/cuda/**/*.{cu,cuh} for pow2 shared-memory bank
// conflicts and software FP16 bitmask emulation.
pub fn scan_cuda_advisory_checks(repo_root string, mut reg checks.CheckRegistry) []model.CheckDiagnostic {
	check_bank := reg.is_check_enabled(checks.check_cuda_bank_conflict)
	check_fp16 := reg.is_check_enabled(checks.check_cuda_sw_fp16_mask)
	if !check_bank && !check_fp16 {
		return []model.CheckDiagnostic{}
	}
	cuda_dir := os.join_path(repo_root, 'kernels/cuda')
	if !os.is_dir(cuda_dir) {
		return []model.CheckDiagnostic{}
	}
	mut files := os.walk_ext(cuda_dir, '.cu')
	files << os.walk_ext(cuda_dir, '.cuh')
	files.sort()

	mut out := []model.CheckDiagnostic{}
	for abs in files {
		rel := model.rel_path_from(repo_root, abs)
		if reg.is_path_excluded(rel) {
			continue
		}
		raw := os.read_file(abs) or { continue }
		lines := raw.split_into_lines()
		for idx, raw_line in lines {
			line_no := idx + 1
			line := raw_line.trim_space()
			if line.starts_with('//') || line.starts_with('*') || line.starts_with('/*') {
				continue
			}
			code := line.all_before('//').trim_space()
			if code.len == 0 {
				continue
			}
			if check_bank && code.contains('__shared__') && code.contains('][')
				&& !code.starts_with('extern ') && !code.starts_with('constexpr ') {
				t0 := time.sys_mono_now()
				elem_bytes := shared_elem_size_bytes(code)
				inner := code.all_after('][').all_before(']').trim_space()
				cols := inner.int()
				arr_name := shared_array_name(code)
				if elem_bytes > 0 && cols > 0 && (cols * elem_bytes) % 128 == 0
					&& inner == cols.str() && !has_explicit_smem_padding(inner)
					&& !line.to_lower().contains('swizzle') && !line.to_lower().contains('pad')
					&& !has_xor_swizzle_in_enclosing_kernel(lines, idx, arr_name)
					&& !(cols == 32 && elem_bytes in [4, 8]
					&& is_warp_lane_scratch_access_only(lines, idx, arr_name)) {
					out << model.CheckDiagnostic{
						check_id: checks.check_cuda_bank_conflict
						severity: 'advisory'
						category: 'perf'
						file:     rel
						line:     line_no
						fn_id:    'file:${rel}'
						message:  '2D __shared__ array with stride ${cols * elem_bytes}B (${cols} * ${elem_bytes}B % 128 == 0) without +1 padding/swizzle'
					}
				}
				reg.add_timing(checks.check_cuda_bank_conflict, (time.sys_mono_now() - t0) / 1000)
			}
			if check_fp16 {
				t0 := time.sys_mono_now()
				low := code.to_lower()
				is_fp16_emul := (low.contains('0x7c00')
					&& (low.contains('0x03ff') || low.contains('>> 10') || low.contains('<< 13')
					|| !low.contains('== 0x7c00')))
					|| (low.contains('0x03ff') && low.contains('fp16'))
				if is_fp16_emul {
					out << model.CheckDiagnostic{
						check_id: checks.check_cuda_sw_fp16_mask
						severity: 'advisory'
						category: 'perf'
						file:     rel
						line:     line_no
						fn_id:    'file:${rel}'
						message:  'software FP16 bitmask (${code}) instead of hardware __half/PTX'
					}
				}
				reg.add_timing(checks.check_cuda_sw_fp16_mask, (time.sys_mono_now() - t0) / 1000)
			}
		}
	}
	return out
}
