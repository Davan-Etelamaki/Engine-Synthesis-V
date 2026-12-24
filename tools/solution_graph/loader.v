module main

import crypto.sha256
import json2
import os

pub fn discover_source_files(repo_root string) []string {
	mut out := []string{}
	src_dir := os.join_path(repo_root, 'src')
	if os.is_dir(src_dir) {
		for p in os.walk_ext(src_dir, '.v') {
			rel := rel_path_from(repo_root, p)
			if rel.len > 0 {
				out << rel
			}
		}
	}
	for ui_rel in ['web/admin.html', 'web/admin.js'] {
		if os.exists(os.join_path(repo_root, ui_rel)) {
			out << ui_rel
		}
	}
	out.sort()
	return out
}

pub fn rel_path_from(repo_root string, abs_path string) string {
	norm_root := repo_root.trim_right('/')
	if norm_root == '.' {
		if abs_path.starts_with('./') {
			return abs_path[2..]
		}
		return abs_path
	}
	if abs_path.starts_with(norm_root + '/') {
		return abs_path[norm_root.len + 1..]
	}
	return abs_path
}

pub fn file_sha256(abs_path string) string {
	data := os.read_bytes(abs_path) or { return '' }
	return sha256.hexhash(data.bytestr())
}

pub fn load_cached_graph(cache_path string) ?SolutionGraph {
	if !os.exists(cache_path) {
		return none
	}
	raw := os.read_file(cache_path) or { return none }
	g := json2.decode[SolutionGraph](raw) or { return none }
	if g.schema_version != graph_schema_version {
		return none
	}
	return g
}

pub fn save_cached_graph(cache_path string, g SolutionGraph) ! {
	dir := os.dir(cache_path)
	if dir.len > 0 && !os.is_dir(dir) {
		os.mkdir_all(dir)!
	}
	// Never persist failed parses as clean cached entries.
	mut clean := SolutionGraph{
		schema_version: g.schema_version
		repo_root:      g.repo_root
		elf_lib_sig:    g.elf_lib_sig
		elf_kernels:    g.elf_kernels
		cpu_c_symbols:  g.cpu_c_symbols
		receipts:       g.receipts
		files:          map[string]FileGraph{}
	}
	for k, fg in g.files {
		if fg.parse_ok {
			clean.files[k] = fg
		}
	}
	tmp_path := '${cache_path}.tmp.${os.getpid()}'
	encoded := json2.encode(clean)
	os.write_file(tmp_path, encoded)!
	os.mv(tmp_path, cache_path)!
}

pub fn elf_lib_signature(repo_root string) (string, string) {
	candidates := [
		os.join_path(repo_root, 'build/lib/sm_120/libes_kernels.so'),
		os.join_path(repo_root, 'bin/libes_kernels.so'),
	]
	for c in candidates {
		if os.exists(c) {
			sz := os.file_size(c)
			mt := os.file_last_mod_unix(c)
			return c, '${c}:${sz}:${mt}'
		}
	}
	return '', ''
}

pub fn load_elf_cuda_kernels(repo_root string) map[string]bool {
	mut out := map[string]bool{}
	lib_path, _ := elf_lib_signature(repo_root)
	if lib_path.len == 0 {
		return out
	}
	res := os.exec(['nm', '-D', '--defined-only', lib_path])
	if res.exit_code != 0 {
		return out
	}
	for line in res.output.split_into_lines() {
		parts := line.fields()
		if parts.len >= 3 {
			sym := parts[2]
			if sym.starts_with('es_') {
				out['C.${sym}'] = true
			}
		}
	}
	return out
}

// load_cpu_c_symbols indexes real C function definitions (including static inline helpers)
// from kernels/cpu/*.c, kernels/include/*.h, and src/loader/*.h so C.es_* FFI verification
// checks BOTH libes_kernels.so (nm -D) AND compiled CPU C definitions.
pub fn load_cpu_c_symbols(repo_root string) map[string]bool {
	mut out := map[string]bool{}
	dirs := [
		os.join_path(repo_root, 'kernels/cpu'),
		os.join_path(repo_root, 'kernels/include'),
		os.join_path(repo_root, 'src/loader'),
	]
	for d in dirs {
		if !os.is_dir(d) {
			continue
		}
		entries := os.ls(d) or { continue }
		for name in entries {
			if !name.ends_with('.c') && !name.ends_with('.h') {
				continue
			}
			full := os.join_path(d, name)
			raw := os.read_file(full) or { continue }
			is_c := name.ends_with('.c')
			lines := raw.split_into_lines()
			for idx, raw_line in lines {
				line := raw_line.trim_space()
				if line.len == 0 || line.starts_with('//') || line.starts_with('*')
					|| line.starts_with('#') {
					continue
				}
				if !line.contains('es_') || !line.contains('(') {
					continue
				}
				// In .h files, require static inline definition (not bare extern prototype).
				if !is_c && !line.contains('static') && !line.contains('inline') {
					continue
				}
				// Extract identifier `es_[a-zA-Z0-9_]+` immediately preceding `(`.
				pos := line.index('es_') or { continue }
				mut end := pos
				for end < line.len && (line[end].is_letter() || line[end].is_digit()
					|| line[end] == `_`) {
					end++
				}
				sym := line[pos..end]
				if sym.len <= 3 {
					continue
				}
				after := line[end..].trim_space()
				if !after.starts_with('(') {
					continue
				}
				// Confirm a function body `{` appears on this or following signature lines (not `;`).
				mut has_body := false
				for look := idx; look < lines.len && look <= idx + 8; look++ {
					l := lines[look]
					if l.contains('{') {
						has_body = true
						break
					}
					if l.contains(';') {
						break
					}
				}
				if has_body {
					out['C.${sym}'] = true
				}
			}
		}
	}
	return out
}

pub fn load_coverage_encounters(repo_root string) ?CoverageEncounters {
	path := os.join_path(repo_root, '.v3cache/coverage_encounters.json')
	if !os.exists(path) {
		return none
	}
	raw := os.read_file(path) or { return none }
	cov := json2.decode[CoverageEncounters](raw) or { return none }
	if cov.schema_version != 1 {
		return none
	}
	return cov
}

pub fn apply_coverage_encounters(mut g SolutionGraph, cov CoverageEncounters) {
	mut by_file := map[string]CoverageEncounterFile{}
	for cf in cov.files {
		norm := cf.file.trim_left('./')
		by_file[norm] = cf
	}
	for path, mut fg in g.files {
		cf := by_file[path] or { continue }
		for mut n in fg.nodes {
			n.covered_lines = cf.covered_lines
			n.executable_lines = cf.executable_lines
			n.line_cov_pct = cf.line_pct
			n.branch_cov_pct = cf.branch_pct
			n.covering_suites = cf.suites.clone()
			n.last_traced_ms = cf.last_hit_ms
		}
		g.files[path] = fg
	}
}

pub fn load_behavioral_receipts(receipt_dir string) []ReceiptEntry {
	mut out := []ReceiptEntry{}
	if receipt_dir.len == 0 || !os.is_dir(receipt_dir) {
		return out
	}
	entries := os.ls(receipt_dir) or { return out }
	for name in entries {
		if !name.ends_with('.receipt') {
			continue
		}
		raw := os.read_file(os.join_path(receipt_dir, name)) or { continue }
		for line in raw.split_into_lines() {
			trimmed := line.trim_space()
			if !trimmed.starts_with('PASS|') {
				continue
			}
			parts := trimmed.split('|')
			if parts.len >= 4 {
				out << ReceiptEntry{
					kind:      parts[1]
					target:    parts[2]
					test_name: parts[3]
				}
			}
		}
	}
	return out
}

pub fn apply_elf_and_receipts(mut g SolutionGraph) {
	mut verified_tests := map[string]bool{}
	mut verified_targets := map[string]bool{}
	for r in g.receipts {
		verified_tests[r.test_name] = true
		verified_targets[r.target] = true
	}
	for path, mut fg in g.files {
		for mut n in fg.nodes {
			if n.kind == node_kind_cuda_kernel {
				n.elf_verified = (n.name in g.elf_kernels) || (n.name in g.cpu_c_symbols)
			}
			if n.name in verified_tests || n.name in verified_targets {
				n.runtime_verified = true
			}
		}
		g.files[path] = fg
	}
}

pub fn git_dirty_source_files(repo_root string) []string {
	mut dirty := map[string]bool{}
	res := os.exec(['git', '-C', repo_root, 'status', '--porcelain'])
	if res.exit_code == 0 {
		for line in res.output.split_into_lines() {
			if line.len < 4 {
				continue
			}
			mut p := line[3..].trim_space()
			if p.contains(' -> ') {
				p = p.all_after(' -> ').trim_space()
			}
			if (p.ends_with('.v') && p.starts_with('src/')) || p == 'web/admin.html'
				|| p == 'web/admin.js' {
				dirty[p] = true
			}
		}
	}
	mut out := dirty.keys()
	out.sort()
	return out
}

// build_or_update_graph performs an incremental (or forced full) AST graph build.
pub fn build_or_update_graph(repo_root string, prev ?SolutionGraph, force_full bool, receipt_dir string) (SolutionGraph, GraphStats) {
	files := discover_source_files(repo_root)
	_, cur_sig := elf_lib_signature(repo_root)
	mut elf_map := map[string]bool{}
	if !force_full {
		if p := prev {
			if p.elf_lib_sig == cur_sig && cur_sig.len > 0 {
				elf_map = p.elf_kernels.clone()
			} else {
				elf_map = load_elf_cuda_kernels(repo_root)
			}
		} else {
			elf_map = load_elf_cuda_kernels(repo_root)
		}
	} else {
		elf_map = load_elf_cuda_kernels(repo_root)
	}
	mut g := SolutionGraph{
		schema_version: graph_schema_version
		repo_root:      repo_root
		elf_lib_sig:    cur_sig
		elf_kernels:    elf_map
		cpu_c_symbols:  load_cpu_c_symbols(repo_root)
		receipts:       load_behavioral_receipts(receipt_dir)
		files:          map[string]FileGraph{}
	}
	mut stats := GraphStats{
		total_files: files.len
	}
	prev_files := if p := prev { p.files } else { map[string]FileGraph{} }

	for rel in files {
		abs_path := os.join_path(repo_root, rel)
		sha := file_sha256(abs_path)
		if !force_full {
			if cached := prev_files[rel] {
				if cached.parse_ok && cached.sha256 == sha && sha.len > 0 {
					g.files[rel] = cached
					stats.cached_files++
					continue
				}
			}
		}
		fg := if rel.ends_with('.v') {
			extract_file_ast(abs_path, rel, sha)
		} else {
			extract_ui_file(abs_path, rel, sha)
		}
		if !fg.parse_ok {
			stats.failed_parses++
		}
		g.files[rel] = fg
		stats.parsed_files++
	}
	apply_elf_and_receipts(mut g)
	if cov := load_coverage_encounters(repo_root) {
		apply_coverage_encounters(mut g, cov)
	}
	collect_graph_stats(g, mut stats)
	return g, stats
}

pub fn collect_graph_stats(g SolutionGraph, mut stats GraphStats) {
	mut seen_nodes := map[string]bool{}
	for _, fg in g.files {
		for n in fg.nodes {
			if n.id in seen_nodes {
				continue
			}
			seen_nodes[n.id] = true
			stats.total_nodes++
			match n.kind {
				node_kind_file { stats.file_nodes++ }
				node_kind_fn { stats.fn_nodes++ }
				node_kind_method { stats.method_nodes++ }
				node_kind_struct { stats.struct_nodes++ }
				node_kind_field { stats.field_nodes++ }
				node_kind_http_route { stats.http_route_nodes++ }
				node_kind_ui_dom, node_kind_ui_handler { stats.ui_nodes++ }
				node_kind_test_fn { stats.test_nodes++ }
				node_kind_cuda_kernel {
					stats.cuda_kernel_nodes++
					if n.elf_verified {
						stats.elf_verified_kernels++
					}
				}
				else {}
			}
			if n.runtime_verified {
				stats.runtime_verified_nodes++
			}
		}
		for e in fg.edges {
			stats.total_edges++
			match e.kind {
				edge_kind_calls { stats.call_edges++ }
				edge_kind_ffi_binds { stats.ffi_binds_edges++ }
				edge_kind_reads_field { stats.reads_field_edges++ }
				edge_kind_writes_field { stats.writes_field_edges++ }
				edge_kind_knob_desc { stats.knob_desc_edges++ }
				edge_kind_handles_route { stats.handles_route_edges++ }
				edge_kind_covers_test { stats.covers_test_edges++ }
				else {}
			}
		}
	}
}
