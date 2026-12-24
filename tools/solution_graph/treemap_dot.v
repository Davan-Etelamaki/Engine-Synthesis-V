module main

import json2
import math
import os
import strings
import time

pub const check_cuda_bank_conflict = 'cuda-bank-conflict-pow2'
pub const check_cuda_sw_fp16_mask = 'cuda-sw-fp16-bitmask'

// build_treemap_payload projects SolutionGraph into hierarchical module -> file -> symbol
// nodes matching GET /v1/admin/trace/treemap in src/server/live_trace.v.
pub fn build_treemap_payload(g SolutionGraph, idx &GraphIndex, mod_filter []string) TreemapPayload {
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

	mut nodes := []TreemapNode{}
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
			if n.kind !in [node_kind_fn, node_kind_method, node_kind_http_route,
				node_kind_cuda_kernel, node_kind_ui_handler] {
				continue
			}
			est_loc := if n.cc > 0 { n.cc * 4 + 4 } else { 4 }
			is_surf := n.kind in [node_kind_http_route, node_kind_ui_handler]
				|| (n.is_pub && n.module_name in ['server', 'main'])
			mut suites := n.covering_suites.clone()
			if suites.len == 0 {
				tests := reverse_reachable_tests(idx, [n.id])
				if tests.len > 0 {
					limit := if tests.len < 8 { tests.len } else { 8 }
					suites = tests[..limit].clone()
				}
			}
			nodes << TreemapNode{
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
	return TreemapPayload{
		available:       true
		generated_at_ms: time.now().unix_milli()
		nodes:           nodes
	}
}

pub fn write_treemap_json(out_path string, payload TreemapPayload) ! {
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

pub fn load_trace_overlay(path string) !TraceOverlaySnapshot {
	raw := os.read_file(path)!
	return json2.decode[TraceOverlaySnapshot](raw)!
}

pub fn apply_trace_overlay(mut g SolutionGraph, snap TraceOverlaySnapshot) int {
	mut by_name := map[string]TraceOverlayEntry{}
	mut by_kind_name := map[string]TraceOverlayEntry{}
	for e in snap.entries {
		by_name[e.name] = e
		by_kind_name['${e.kind}:${e.name}'] = e
	}
	mut matched_count := 0
	for path, mut fg in g.files {
		for mut n in fg.nodes {
			mut hit_entry := TraceOverlayEntry{}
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
pub fn export_weighted_dot(out_path string, g SolutionGraph, idx &GraphIndex, mod_filter []string) ! {
	mut filter_set := map[string]bool{}
	for m in mod_filter {
		t := m.trim_space()
		if t.len > 0 {
			filter_set[t] = true
		}
	}
	mut max_hits := i64(0)
	mut included := map[string]GraphNode{}
	for id, n in idx.nodes {
		if n.is_test || n.kind !in [node_kind_fn, node_kind_method, node_kind_http_route,
			node_kind_cuda_kernel] {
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
			if e.kind !in [edge_kind_calls, edge_kind_ffi_binds, edge_kind_handles_route] {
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

// scan_cuda_advisory_checks scans kernels/cuda/**/*.{cu,cuh} for pow2 shared-memory bank
// conflicts and software FP16 bitmask emulation.
pub fn scan_cuda_advisory_checks(repo_root string, mut reg CheckRegistry) []CheckDiagnostic {
	check_bank := reg.is_check_enabled(check_cuda_bank_conflict)
	check_fp16 := reg.is_check_enabled(check_cuda_sw_fp16_mask)
	if !check_bank && !check_fp16 {
		return []CheckDiagnostic{}
	}
	cuda_dir := os.join_path(repo_root, 'kernels/cuda')
	if !os.is_dir(cuda_dir) {
		return []CheckDiagnostic{}
	}
	mut files := os.walk_ext(cuda_dir, '.cu')
	files << os.walk_ext(cuda_dir, '.cuh')
	files.sort()

	mut out := []CheckDiagnostic{}
	for abs in files {
		rel := rel_path_from(repo_root, abs)
		if reg.is_path_excluded(rel) {
			continue
		}
		raw := os.read_file(abs) or { continue }
		for idx, raw_line in raw.split_into_lines() {
			line_no := idx + 1
			line := raw_line.trim_space()
			if line.starts_with('//') {
				continue
			}
			if check_bank && line.contains('__shared__') && line.contains('][') {
				t0 := time.sys_mono_now()
				inner := line.all_after('][').all_before(']').trim_space()
				if inner in ['32', '64', '128', '256'] && !line.contains('swizzle')
					&& !line.contains('pad') {
					out << CheckDiagnostic{
						check_id: check_cuda_bank_conflict
						severity: 'advisory'
						category: 'perf'
						file:     rel
						line:     line_no
						fn_id:    'file:${rel}'
						message:  '2D __shared__ array with pow2 inner dim [${inner}] without +1 padding/swizzle'
					}
				}
				reg.add_timing(check_cuda_bank_conflict, (time.sys_mono_now() - t0) / 1000)
			}
			if check_fp16 {
				t0 := time.sys_mono_now()
				low := line.to_lower()
				if low.contains('0x7c00') || (low.contains('0x03ff') && low.contains('fp16')) {
					out << CheckDiagnostic{
						check_id: check_cuda_sw_fp16_mask
						severity: 'advisory'
						category: 'perf'
						file:     rel
						line:     line_no
						fn_id:    'file:${rel}'
						message:  'software FP16 bitmask (${line.trim_space()}) instead of hardware __half/PTX'
					}
				}
				reg.add_timing(check_cuda_sw_fp16_mask, (time.sys_mono_now() - t0) / 1000)
			}
		}
	}
	return out
}
