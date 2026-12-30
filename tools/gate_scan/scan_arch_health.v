module main

import corpus
import os

struct ArchFileFacts {
	rel              string
	mod_name         string
	loc              int
	internal_imports []string
}

struct ArchLayerViolation {
	from_mod   string
	to_mod     string
	from_layer int
	to_layer   int
	reason     string
}

struct ArchGodFile {
	rel     string
	loc     int
	fan_out int
}

struct ArchTarjanState {
mut:
	idx      int
	index    map[string]int
	lowlink  map[string]int
	on_stack map[string]bool
	stack    []string
	cycles   [][]string
}

const arch_max_file_loc = 1500
const arch_max_fan_out = 12

fn arch_layer_map() map[string]int {
	return {
		'contracts':     0
		'cuda':          0
		'config':        1
		'substrate':     1
		'media':         1
		'tokenizer':     1
		'storage':       1
		'weight_reader': 2
		'recovery':      2
		'kv':            2
		'loader':        2
		'diffusion':     2
		'cognition':     2
		'draft':         2
		'planner':       2
		'multimodal':    2
		'scheduler':     3
		'model':         3
		'truth':         4
		'server':        4
		'integration':   4
		'main':          4
	}
}

fn arch_discover_internal_pkgs(src_dir string, layer_map map[string]int) map[string]bool {
	mut pkgs := map[string]bool{}
	for k, _ in layer_map {
		pkgs[k] = true
	}
	pkgs['main'] = true
	entries := os.ls(src_dir) or { return pkgs }
	for entry in entries {
		if entry.starts_with('.') {
			continue
		}
		if os.is_dir('${src_dir}/${entry}') {
			pkgs[entry] = true
		}
	}
	return pkgs
}

@[inline]
fn arch_is_decl_prefix(line []u8) bool {
	if line.len < 3 {
		return false
	}
	return arch_starts_with_kw(line, 'fn') || arch_starts_with_kw(line, 'pub')
		|| arch_starts_with_kw(line, 'struct') || arch_starts_with_kw(line, 'enum')
		|| arch_starts_with_kw(line, 'interface') || arch_starts_with_kw(line, 'type')
		|| arch_starts_with_kw(line, 'const')
}

@[inline]
fn arch_starts_with_kw(line []u8, kw string) bool {
	if line.len <= kw.len {
		return false
	}
	for i := 0; i < kw.len; i++ {
		if line[i] != kw[i] {
			return false
		}
	}
	return is_space(line[kw.len])
}

fn arch_scan_bytes(data []u8, rel string, internal_pkgs map[string]bool) ArchFileFacts {
	loc := corpus.count_newlines_fast(data)
	dir_mod := if slash := rel.index('/') { rel[..slash] } else { 'main' }

	mut mod_name := dir_mod
	mut seen_imp := map[string]bool{}
	mut imps := []string{cap: 8}

	n := data.len
	mut pos := 0
	mut blk_depth := 0
	for pos < n {
		mut lend := pos
		for lend < n && data[lend] != `\n` {
			lend++
		}
		mut i := pos
		pos = lend + 1

		// Strip leading spaces and handle block comments on the header lines.
		for i < lend {
			if blk_depth > 0 {
				if data[i] == `/` && i + 1 < lend && data[i + 1] == `*` {
					blk_depth++
					i += 2
				} else if data[i] == `*` && i + 1 < lend && data[i + 1] == `/` {
					blk_depth--
					i += 2
				} else {
					i++
				}
				continue
			}
			if is_space(data[i]) {
				i++
				continue
			}
			if data[i] == `/` && i + 1 < lend && data[i + 1] == `*` {
				blk_depth++
				i += 2
				continue
			}
			break
		}
		if blk_depth > 0 || i >= lend {
			continue
		}
		if data[i] == `/` && i + 1 < lend && data[i + 1] == `/` {
			continue
		}
		line := data[i..lend]
		if arch_starts_with_kw(line, 'module') {
			mut k := 6
			for k < line.len && is_space(line[k]) {
				k++
			}
			s := k
			for k < line.len && corpus.is_ident_char(line[k]) {
				k++
			}
			if k > s {
				mod_name = line[s..k].bytestr()
			}
			continue
		}
		if arch_starts_with_kw(line, 'import') {
			mut k := 6
			for k < line.len && is_space(line[k]) {
				k++
			}
			s := k
			for k < line.len && (corpus.is_ident_char(line[k]) || line[k] == `.`) {
				k++
			}
			if k > s {
				raw_imp := line[s..k].bytestr()
				root_pkg := if dot := raw_imp.index('.') { raw_imp[..dot] } else { raw_imp }
				if root_pkg in internal_pkgs && root_pkg != mod_name && root_pkg !in seen_imp {
					seen_imp[root_pkg] = true
					imps << root_pkg
				}
			}
			continue
		}
		if arch_is_decl_prefix(line) {
			break
		}
	}
	imps.sort()
	return ArchFileFacts{
		rel:              rel
		mod_name:         mod_name
		loc:              loc
		internal_imports: imps
	}
}

fn arch_scan_file(path string, src_prefix string, internal_pkgs map[string]bool) !ArchFileFacts {
	mut mf := corpus.open_mapped_file(path)!
	defer {
		mf.close()
	}
	rel := if path.starts_with(src_prefix) { path[src_prefix.len..] } else { path }
	return arch_scan_bytes(mf.bytes(), rel, internal_pkgs)
}

struct ArchTarjanFrame {
mut:
	v     string
	e_idx int
}

fn arch_detect_cycles(nodes []string, adj map[string][]string) [][]string {
	mut st := ArchTarjanState{}
	mut frames := []ArchTarjanFrame{}
	for start in nodes {
		if start in st.index {
			continue
		}
		st.index[start] = st.idx
		st.lowlink[start] = st.idx
		st.idx++
		st.stack << start
		st.on_stack[start] = true
		frames << ArchTarjanFrame{
			v:     start
			e_idx: 0
		}
		for frames.len > 0 {
			top_i := frames.len - 1
			v := frames[top_i].v
			ei := frames[top_i].e_idx
			nbrs := adj[v] or { []string{} }
			if ei < nbrs.len {
				frames[top_i].e_idx = ei + 1
				w := nbrs[ei]
				if w !in st.index {
					st.index[w] = st.idx
					st.lowlink[w] = st.idx
					st.idx++
					st.stack << w
					st.on_stack[w] = true
					frames << ArchTarjanFrame{
						v:     w
						e_idx: 0
					}
				} else if st.on_stack[w] {
					if st.index[w] < st.lowlink[v] {
						st.lowlink[v] = st.index[w]
					}
				}
			} else {
				frames.pop()
				if frames.len > 0 {
					parent := frames[frames.len - 1].v
					if st.lowlink[v] < st.lowlink[parent] {
						st.lowlink[parent] = st.lowlink[v]
					}
				}
				if st.lowlink[v] == st.index[v] {
					mut scc := []string{}
					for {
						w := st.stack.pop()
						st.on_stack[w] = false
						scc << w
						if w == v {
							break
						}
					}
					if scc.len > 1 {
						scc.sort()
						st.cycles << scc
					}
				}
			}
		}
	}
	st.cycles.sort(a.join(',') < b.join(','))
	return st.cycles
}

fn arch_depth_dfs(start string, adj map[string][]string, mut memo map[string]int, mut visiting map[string]bool) int {
	if start in memo {
		return memo[start]
	}
	mut frames := [ArchTarjanFrame{
		v:     start
		e_idx: 0
	}]
	visiting[start] = true
	for frames.len > 0 {
		top_i := frames.len - 1
		v := frames[top_i].v
		ei := frames[top_i].e_idx
		nbrs := adj[v] or { []string{} }
		if ei < nbrs.len {
			frames[top_i].e_idx = ei + 1
			w := nbrs[ei]
			if w !in memo && !visiting[w] {
				visiting[w] = true
				frames << ArchTarjanFrame{
					v:     w
					e_idx: 0
				}
			}
		} else {
			frames.pop()
			mut best := 0
			for w in nbrs {
				if w in memo {
					d := 1 + memo[w]
					if d > best {
						best = d
					}
				}
			}
			visiting[v] = false
			memo[v] = best
		}
	}
	return memo[start]
}

fn arch_compute_gini(locs []int) f64 {
	n := locs.len
	if n <= 1 {
		return 0.0
	}
	mut sorted := locs.clone()
	sorted.sort()
	mut total := i64(0)
	mut weighted := i64(0)
	for i, x in sorted {
		total += i64(x)
		weighted += i64(2 * (i + 1) - n - 1) * i64(x)
	}
	if total <= 0 {
		return 0.0
	}
	g := f64(weighted) / (f64(n) * f64(total))
	if g < 0.0 {
		return 0.0
	}
	if g > 1.0 {
		return 1.0
	}
	return g
}

fn arch_compute_health_score(cycle_cnt int, violation_cnt int, god_cnt int, max_depth int, gini f64, unassigned_cnt int) int {
	mut score := 10000
	score -= cycle_cnt * 3000
	score -= violation_cnt * 500
	score -= god_cnt * 250
	if max_depth > 5 {
		score -= (max_depth - 5) * 150
	}
	if gini > 0.45 {
		gini_pen := int(((gini - 0.45) / 0.55) * 1500.0 + 0.5)
		score -= gini_pen
	}
	score -= unassigned_cnt * 100
	if score < 0 {
		return 0
	}
	if score > 10000 {
		return 10000
	}
	return score
}

fn arch_json_escape(s string) string {
	hex := '0123456789abcdef'
	mut sb := []u8{cap: s.len + 16}
	for i := 0; i < s.len; i++ {
		c := s[i]
		match c {
			`\\` {
				sb << `\\`
				sb << `\\`
			}
			`"` {
				sb << `\\`
				sb << `"`
			}
			`\b` {
				sb << `\\`
				sb << `b`
			}
			`\f` {
				sb << `\\`
				sb << `f`
			}
			`\n` {
				sb << `\\`
				sb << `n`
			}
			`\r` {
				sb << `\\`
				sb << `r`
			}
			`\t` {
				sb << `\\`
				sb << `t`
			}
			else {
				if c < 0x20 {
					sb << `\\`
					sb << `u`
					sb << `0`
					sb << `0`
					sb << hex[(c >> 4) & 0x0f]
					sb << hex[c & 0x0f]
				} else {
					sb << c
				}
			}
		}
	}
	return sb.bytestr()
}

fn run_arch_health(repo_root string, json_out bool) int {
	clean_root := repo_root.trim_right('/')
	src_dir := '${clean_root}/src'
	if !os.is_dir(src_dir) {
		eprintln('FAIL [arch-health] missing src directory: ${src_dir}')
		return 2
	}

	layer_map := arch_layer_map()
	internal_pkgs := arch_discover_internal_pkgs(src_dir, layer_map)
	raw_files := corpus.walk_corpus(src_dir, corpus.default_skip_dirs())
	mut src_files := []string{cap: raw_files.len}
	for f in raw_files {
		if f.ends_with('.v') && !f.ends_with('_test.v') {
			src_files << f
		}
	}

	src_prefix := src_dir + '/'
	worker_out := corpus.parallel_map[[]ArchFileFacts](src_files, fn [src_prefix, internal_pkgs] (chunk []string) []ArchFileFacts {
		mut out := []ArchFileFacts{cap: chunk.len}
		for f in chunk {
			fact := arch_scan_file(f, src_prefix, internal_pkgs) or { continue }
			out << fact
		}
		return out
	})

	mut mod_set := map[string]bool{}
	mut edge_set := map[string]map[string]bool{}
	mut locs := []int{cap: src_files.len}
	mut total_loc := 0
	mut god_files := []ArchGodFile{}
	mut file_count := 0

	for batch in worker_out {
		for fact in batch {
			file_count++
			total_loc += fact.loc
			locs << fact.loc
			mod_set[fact.mod_name] = true
			if fact.loc > arch_max_file_loc || fact.internal_imports.len > arch_max_fan_out {
				god_files << ArchGodFile{
					rel:     'src/${fact.rel}'
					loc:     fact.loc
					fan_out: fact.internal_imports.len
				}
			}
			for imp in fact.internal_imports {
				mod_set[imp] = true
				if fact.mod_name !in edge_set {
					edge_set[fact.mod_name] = map[string]bool{}
				}
				edge_set[fact.mod_name][imp] = true
			}
		}
	}

	mut nodes := []string{cap: mod_set.len}
	for m, _ in mod_set {
		nodes << m
	}
	nodes.sort()

	mut adj := map[string][]string{}
	mut edge_count := 0
	mut peer_edges := 0
	mut violations := []ArchLayerViolation{}
	mut unassigned := []string{}

	for u in nodes {
		if u !in layer_map {
			unassigned << u
		}
		mut targets := []string{}
		if u in edge_set {
			for v, _ in edge_set[u] {
				targets << v
			}
		}
		targets.sort()
		adj[u] = targets
		edge_count += targets.len

		u_has := u in layer_map
		u_layer := if u_has { layer_map[u] } else { -1 }
		for v in targets {
			v_has := v in layer_map
			v_layer := if v_has { layer_map[v] } else { -1 }
			if u_has && u_layer == 0 {
				violations << ArchLayerViolation{
					from_mod:   u
					to_mod:     v
					from_layer: u_layer
					to_layer:   v_layer
					reason:     'layer 0 leaf must not import any internal package'
				}
			} else if u_has && v_has {
				if u_layer < v_layer {
					violations << ArchLayerViolation{
						from_mod:   u
						to_mod:     v
						from_layer: u_layer
						to_layer:   v_layer
						reason:     'upward layer import (L${u_layer} -> L${v_layer})'
					}
				} else if u_layer == v_layer {
					peer_edges++
				}
			}
		}
	}

	cycles := arch_detect_cycles(nodes, adj)

	mut depth_memo := map[string]int{}
	mut visiting := map[string]bool{}
	mut max_depth := 0
	for u in nodes {
		d := arch_depth_dfs(u, adj, mut depth_memo, mut visiting)
		if d > max_depth {
			max_depth = d
		}
	}

	god_files.sort(a.rel < b.rel)
	gini := arch_compute_gini(locs)
	score := arch_compute_health_score(cycles.len, violations.len, god_files.len, max_depth,
		gini, unassigned.len)
	failed := cycles.len > 0

	if json_out {
		mut cyc_parts := []string{cap: cycles.len}
		for c in cycles {
			mut items := []string{cap: c.len}
			for m in c {
				items << '"${arch_json_escape(m)}"'
			}
			cyc_parts << '[${items.join(',')}]'
		}
		mut viol_parts := []string{cap: violations.len}
		for v in violations {
			viol_parts << '{"from":"${arch_json_escape(v.from_mod)}","to":"${arch_json_escape(v.to_mod)}","from_layer":${v.from_layer},"to_layer":${v.to_layer},"reason":"${arch_json_escape(v.reason)}"}'
		}
		mut god_parts := []string{cap: god_files.len}
		for g in god_files {
			god_parts << '{"file":"${arch_json_escape(g.rel)}","loc":${g.loc},"fan_out":${g.fan_out}}'
		}
		mut un_parts := []string{cap: unassigned.len}
		for u in unassigned {
			un_parts << '"${arch_json_escape(u)}"'
		}
		status := if failed { 'fail' } else { 'pass' }
		println('{"status":"${status}","health_score":${score},"modules":${nodes.len},"files":${file_count},"total_loc":${total_loc},"edges":${edge_count},"peer_edges":${peer_edges},"max_depth":${max_depth},"gini":${gini:.4f},"cycles":[${cyc_parts.join(',')}],"layer_violations":[${viol_parts.join(',')}],"god_files":[${god_parts.join(',')}],"unassigned_modules":[${un_parts.join(',')}]}')
	} else {
		for c in cycles {
			eprintln('FAIL [arch-cycle] ${c.join(' -> ')} -> ${c[0]}')
		}
		for v in violations {
			println('WARN [arch-layer] ${v.from_mod} (L${v.from_layer}) -> ${v.to_mod} (L${v.to_layer}): ${v.reason}')
		}
		for g in god_files {
			println('WARN [arch-god-file] ${g.rel}: ${g.loc} LOC, fan-out=${g.fan_out}')
		}
		for u in unassigned {
			println('WARN [arch-unassigned] module ${u} has no assigned layer')
		}
		verdict := if failed { 'FAIL' } else { 'PASS' }
		println('[${verdict}] arch-health: score=${score}/10000 modules=${nodes.len} files=${file_count} loc=${total_loc} edges=${edge_count} (peer=${peer_edges}) cycles=${cycles.len} layer_violations=${violations.len} max_depth=${max_depth} gini=${gini:.4f} god_files=${god_files.len}')
	}

	return if failed { 1 } else { 0 }
}
