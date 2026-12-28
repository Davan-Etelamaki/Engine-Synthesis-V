// Scope: Per-target diff-graph dependency hashing and CPU concurrency clamping
// for es_test_runner: transitive C/header #include & #flag closure hashing,
// cached nm-backed symbol -> .o index for GPU tests/CUDA proofs, and <50% CPU cap.
module main

import crypto.sha256
import os
import strings
import time

struct DepFileMeta {
	includes      []string
	flag_files    []string
	flag_inc_dirs []string
	flag_globs    []string
	c_es_syms        []string
	es_syms          []string
	has_shared_decls bool
}

struct ObjSymCacheEntry {
	rel        string
	stat_sig   string
	sha256     string
	syms       []string
	undef_syms []string
}

struct ObjSymIndex {
mut:
	arch         string
	obj_dir      string
	so_path      string
	so_mtime     i64
	so_exists    bool
	loaded       bool
	sym_to_obj   map[string]string
	obj_sha256   map[string]string
	obj_mtime    map[string]i64
	obj_undef    map[string][]string
	common_objs  []string
	cache_hits   int
	cache_misses int
}

struct DepGraph {
	file_hash   map[string]string
	file_meta   map[string]DepFileMeta
	all_c_files map[string]bool
	dir_c_files map[string][]string
	declared_es map[string]bool
}

// clamp_jobs enforces the fail-closed <50% CPU ceiling across all modes.
// Defaults to clamp(nr_cpus/4, 2, 6), capped by (nr_cpus-1)/2 and ESV_MAX_TOTAL_JOBS.
fn clamp_jobs(requested int, explicit bool, nr_cpus int, env_max_str string) int {
	nr := if nr_cpus > 0 { nr_cpus } else { 1 }
	hard_cap := if nr > 2 { (nr - 1) / 2 } else { 1 }
	mut def_jobs := nr / 4
	if def_jobs < 2 {
		def_jobs = 2
	}
	if def_jobs > 6 {
		def_jobs = 6
	}
	mut jobs := if explicit { requested } else { def_jobs }
	if jobs < 1 {
		jobs = 1
	}
	if jobs > hard_cap {
		jobs = hard_cap
	}
	max_str := env_max_str.trim_space()
	if max_str.len > 0 {
		max_total := max_str.int()
		if max_total >= 1 && jobs > max_total {
			jobs = max_total
		}
	}
	if jobs < 1 {
		jobs = 1
	}
	return jobs
}

fn is_es_ident_char(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
		|| ch == `_`
}

fn norm_repo_path(p string) string {
	mut s := p.replace('@VMODROOT/', '').replace('@VMODROOT', '').replace('\\', '/')
	if s.starts_with('./') {
		s = s[2..]
	}
	mut parts := []string{}
	for tok in s.split('/') {
		if tok.len == 0 || tok == '.' {
			continue
		}
		if tok == '..' {
			if parts.len > 0 {
				parts.pop()
			}
			continue
		}
		parts << tok
	}
	return parts.join('/')
}

fn extract_v_dep_meta(data []u8) DepFileMeta {
	mut includes := []string{}
	mut flag_files := []string{}
	mut flag_inc_dirs := []string{}
	mut flag_globs := []string{}
	mut c_es_syms := []string{}
	mut inc_seen := map[string]bool{}
	mut ff_seen := map[string]bool{}
	mut fi_seen := map[string]bool{}
	mut fg_seen := map[string]bool{}
	mut sym_seen := map[string]bool{}

	n := data.len
	mut i := 0
	mut bc := 0
	for i < n {
		line_start := i
		for i < n && data[i] != `\n` {
			i++
		}
		line_end := i
		if i < n {
			i++
		}
		if line_end <= line_start {
			continue
		}
		raw_line := unsafe { tos(&data[line_start], line_end - line_start) }
		trimmed := raw_line.trim_space()
		if bc == 0 {
			if trimmed.starts_with('#include ') {
				rest := trimmed[9..].trim_space()
				if rest.len >= 3 && (rest[0] == `"` || rest[0] == `<`) {
					close_ch := if rest[0] == `"` { u8(`"`) } else { u8(`>`) }
					mut end_idx := 1
					for end_idx < rest.len && rest[end_idx] != close_ch {
						end_idx++
					}
					if end_idx > 1 {
						hdr := rest[1..end_idx].trim_space()
						if hdr.len > 0 && !inc_seen[hdr] {
							inc_seen[hdr] = true
							includes << hdr
						}
					}
				}
			} else if trimmed.starts_with('#flag ') {
				parse_v_flag_line(trimmed[6..].trim_space(), mut flag_files, mut ff_seen, mut
					flag_inc_dirs, mut fi_seen, mut flag_globs, mut fg_seen)
			}
		}
		// Scan line for C.es_<ident> outside comments and string literals.
		mut j := 0
		mut quote := u8(0)
		for j < raw_line.len {
			c := raw_line[j]
			if bc > 0 {
				if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `*` {
					bc++
					j += 2
				} else if c == `*` && j + 1 < raw_line.len && raw_line[j + 1] == `/` {
					bc--
					j += 2
				} else {
					j++
				}
				continue
			}
			if quote != 0 {
				if c == `\\` && quote != `\`` && j + 1 < raw_line.len {
					j += 2
					continue
				}
				if c == quote {
					quote = 0
				}
				j++
				continue
			}
			if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `/` {
				break
			}
			if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `*` {
				bc++
				j += 2
				continue
			}
			if c == `'` || c == `"` || c == `\`` {
				quote = c
				j++
				continue
			}
			if c == `C` && j + 5 < raw_line.len && raw_line[j + 1] == `.` && raw_line[j + 2] == `e`
				&& raw_line[j + 3] == `s` && raw_line[j + 4] == `_`
				&& (j == 0 || !is_es_ident_char(raw_line[j - 1])) {
				s_start := j + 2
				mut k := j + 5
				for k < raw_line.len && is_es_ident_char(raw_line[k]) {
					k++
				}
				if k > s_start + 3 {
					sym := raw_line[s_start..k].clone()
					if !sym_seen[sym] {
						sym_seen[sym] = true
						c_es_syms << sym
					}
				}
				j = k
				continue
			}
			j++
		}
	}
	return DepFileMeta{
		includes:      includes
		flag_files:    flag_files
		flag_inc_dirs: flag_inc_dirs
		flag_globs:    flag_globs
		c_es_syms:     c_es_syms
	}
}

fn parse_v_flag_line(rest string, mut flag_files []string, mut ff_seen map[string]bool, mut flag_inc_dirs []string, mut fi_seen map[string]bool, mut flag_globs []string, mut fg_seen map[string]bool) {
	// Split on all ASCII whitespace (including tabs) and strip surrounding quotes.
	toks := rest.fields()
	mut ti := 0
	for ti < toks.len {
		raw_tok := toks[ti].trim_space()
		ti++
		if raw_tok.len == 0 {
			continue
		}
		tok := raw_tok.trim('"\'')
		if tok.len == 0 {
			continue
		}
		// Unbalanced quotes mean we cannot safely resolve exact file path -> fail closed.
		if (raw_tok.starts_with('"') && !raw_tok.ends_with('"'))
			|| (raw_tok.starts_with("'") && !raw_tok.ends_with("'")) {
			fb := '@VMODROOT/kernels/cpu/*'
			if !fg_seen[fb] {
				fg_seen[fb] = true
				flag_globs << fb
			}
			continue
		}
		if tok == '-I' {
			if ti < toks.len {
				dir_tok := toks[ti].trim_space().trim('"\'')
				ti++
				if dir_tok.contains('@VMODROOT') || dir_tok.starts_with('kernels/')
					|| dir_tok.starts_with('src/') {
					nd := norm_repo_path(dir_tok)
					if nd.len > 0 && !fi_seen[nd] {
						fi_seen[nd] = true
						flag_inc_dirs << nd
					}
				}
			}
			continue
		}
		if tok.starts_with('-I') && tok.len > 2 {
			dir_tok := tok[2..].trim_space().trim('"\'')
			if dir_tok.contains('@VMODROOT') || dir_tok.starts_with('kernels/')
				|| dir_tok.starts_with('src/') {
				nd := norm_repo_path(dir_tok)
				if nd.len > 0 && !fi_seen[nd] {
					fi_seen[nd] = true
					flag_inc_dirs << nd
				}
			}
			continue
		}
		if tok.starts_with('-') {
			continue
		}
		// Skip linker tokens / flags like `darwin`, `linux`, `-l...`.
		if tok == 'linux' || tok == 'darwin' || tok == 'windows' || tok == 'freebsd'
			|| tok == 'openbsd' || tok == 'netbsd' || tok == 'solaris' || tok == 'android' {
			if ti == 1 {
				// Platform prefix; if it's non-linux skip the rest of the line.
				if tok != 'linux' {
					return
				}
				continue
			}
		}
		if tok.contains('*') || tok.contains('?') {
			if tok.contains('@VMODROOT') || tok.starts_with('kernels/') || tok.starts_with('src/') {
				ng := norm_repo_path(tok)
				if ng.len > 0 && !fg_seen[ng] {
					fg_seen[ng] = true
					flag_globs << ng
				}
			}
			continue
		}
		if tok.contains('@VMODROOT') || tok.starts_with('kernels/') || tok.starts_with('src/')
			|| tok.ends_with('.c') || tok.ends_with('.h') || tok.ends_with('.cuh')
			|| tok.ends_with('.o') {
			nf := norm_repo_path(tok)
			if nf.len > 0 && !ff_seen[nf] {
				ff_seen[nf] = true
				flag_files << nf
			}
		}
	}
}

fn extract_c_dep_meta(data []u8, collect_es bool) DepFileMeta {
	mut includes := []string{}
	mut es_syms := []string{}
	mut inc_seen := map[string]bool{}
	mut sym_seen := map[string]bool{}
	mut guard_name := ''
	mut has_shared_decls := false

	n := data.len
	mut i := 0
	mut bc := 0
	for i < n {
		line_start := i
		for i < n && data[i] != `\n` {
			i++
		}
		line_end := i
		if i < n {
			i++
		}
		if line_end <= line_start {
			continue
		}
		raw_line := unsafe { tos(&data[line_start], line_end - line_start) }
		trimmed := raw_line.trim_space()
		if bc == 0 && !has_shared_decls {
			if guard_name.len == 0 && trimmed.starts_with('#ifndef ') {
				guard_name = trimmed[8..].trim_space().split(' ')[0].clone()
			} else if trimmed.starts_with('typedef ') || trimmed.starts_with('struct ')
				|| trimmed.starts_with('enum ') {
				has_shared_decls = true
			} else if trimmed.starts_with('#define ') {
				def_name := trimmed[8..].trim_space().split(' ')[0].split('\t')[0].split('(')[0]
				if def_name.len > 0 && def_name != guard_name {
					has_shared_decls = true
				}
			}
		}
		if bc == 0 && trimmed.starts_with('#include') {
			mut p := 8
			for p < trimmed.len && (trimmed[p] == ` ` || trimmed[p] == `\t`) {
				p++
			}
			if p < trimmed.len && (trimmed[p] == `"` || trimmed[p] == `<`) {
				close_ch := if trimmed[p] == `"` { u8(`"`) } else { u8(`>`) }
				p++
				start_hdr := p
				for p < trimmed.len && trimmed[p] != close_ch {
					p++
				}
				if p > start_hdr {
					hdr := trimmed[start_hdr..p].trim_space().clone()
					if hdr.len > 0 && !inc_seen[hdr] {
						inc_seen[hdr] = true
						includes << hdr
					}
				}
			}
		}
		if collect_es {
			mut j := 0
			mut quote := u8(0)
			for j < raw_line.len {
				c := raw_line[j]
				if bc > 0 {
					if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `*` {
						bc++
						j += 2
					} else if c == `*` && j + 1 < raw_line.len && raw_line[j + 1] == `/` {
						bc--
						j += 2
					} else {
						j++
					}
					continue
				}
				if quote != 0 {
					if c == `\\` && j + 1 < raw_line.len {
						j += 2
						continue
					}
					if c == quote {
						quote = 0
					}
					j++
					continue
				}
				if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `/` {
					break
				}
				if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `*` {
					bc++
					j += 2
					continue
				}
				if c == `'` || c == `"` {
					quote = c
					j++
					continue
				}
				if c == `e` && j + 3 < raw_line.len && raw_line[j + 1] == `s`
					&& raw_line[j + 2] == `_` && (j == 0 || !is_es_ident_char(raw_line[j - 1])) {
					mut k := j + 3
					for k < raw_line.len && is_es_ident_char(raw_line[k]) {
						k++
					}
					if k > j + 3 {
						sym := raw_line[j..k].clone()
						if !sym.starts_with('es_proof_main_') && !sym_seen[sym] {
							sym_seen[sym] = true
							es_syms << sym
						}
					}
					j = k
					continue
				}
				j++
			}
		} else {
			// Still track block comment depth for accurate #include parsing.
			mut j := 0
			for j < raw_line.len {
				c := raw_line[j]
				if bc > 0 {
					if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `*` {
						bc++
						j += 2
					} else if c == `*` && j + 1 < raw_line.len && raw_line[j + 1] == `/` {
						bc--
						j += 2
					} else {
						j++
					}
					continue
				}
				if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `/` {
					break
				}
				if c == `/` && j + 1 < raw_line.len && raw_line[j + 1] == `*` {
					bc++
					j += 2
					continue
				}
				j++
			}
		}
	}
	return DepFileMeta{
		includes:         includes
		es_syms:          es_syms
		has_shared_decls: has_shared_decls
	}
}

fn new_dep_graph(file_hash map[string]string, file_meta map[string]DepFileMeta) DepGraph {
	mut all_c := map[string]bool{}
	mut dir_c := map[string][]string{}
	mut declared_es := map[string]bool{}
	for rel, _ in file_hash {
		if rel.ends_with('.c') || rel.ends_with('.h') || rel.ends_with('.cuh')
			|| rel.ends_with('.cu') {
			all_c[rel] = true
			if rel.ends_with('.c') || rel.ends_with('.h') || rel.ends_with('.cuh') {
				d := os.dir(rel)
				dir_c[d] << rel
			}
		}
		if rel.starts_with('kernels/include/') && rel.ends_with('.h') {
			if meta := file_meta[rel] {
				for sym in meta.es_syms {
					declared_es[sym] = true
				}
			}
		}
	}
	for d, mut list in dir_c {
		list.sort()
		dir_c[d] = list
	}
	return DepGraph{
		file_hash:   file_hash
		file_meta:   file_meta
		all_c_files: all_c
		dir_c_files: dir_c
		declared_es: declared_es
	}
}

fn (g &DepGraph) resolve_include(from_rel string, hdr string, inc_dirs []string) string {
	// 1. Relative to including file's directory.
	from_dir := os.dir(from_rel)
	cand0 := norm_repo_path(if from_dir.len > 0 && from_dir != '.' {
		'${from_dir}/${hdr}'
	} else {
		hdr
	})
	if cand0 in g.all_c_files {
		return cand0
	}
	// 2. Direct repo-relative path.
	cand_direct := norm_repo_path(hdr)
	if cand_direct in g.all_c_files {
		return cand_direct
	}
	// 3. Search #flag -I / default include dirs.
	for d in inc_dirs {
		cand := norm_repo_path('${d}/${hdr}')
		if cand in g.all_c_files {
			return cand
		}
	}
	return ''
}

fn (g &DepGraph) expand_includes(seeds []string, inc_dirs []string, mut visited map[string]bool) {
	mut q := []string{cap: seeds.len * 2}
	for s in seeds {
		if s.len > 0 && !visited[s] && s in g.file_hash {
			visited[s] = true
			q << s
		}
	}
	mut qi := 0
	for qi < q.len {
		cur := q[qi]
		qi++
		meta := g.file_meta[cur] or { continue }
		for hdr in meta.includes {
			res := g.resolve_include(cur, hdr, inc_dirs)
			if res.len > 0 && !visited[res] {
				visited[res] = true
				q << res
			}
		}
	}
}

// closure_c_dep_hash computes the exact SHA256 over v.mod plus all .c/.h files
// referenced by #flag/#include in the transitive V package closure and their
// transitive #include headers. Fails closed to full directory hashing on globs
// or unresolvable #flag paths.
fn (g &DepGraph) closure_c_dep_hash(mode string, member_files []string, queue []string, pkg_non_test_files map[string][]string) string {
	mut v_files := []string{cap: 64}
	for mf in member_files {
		v_files << mf
	}
	for p in queue {
		if flist := pkg_non_test_files[p] {
			for f in flist {
				if f.ends_with('.v') {
					v_files << f
				}
			}
		}
	}
	mut inc_dirs := []string{}
	mut inc_dir_seen := map[string]bool{}
	mut seeds := []string{}
	mut visited := map[string]bool{}

	if 'v.mod' in g.file_hash {
		visited['v.mod'] = true
	}

	for vf in v_files {
		meta := g.file_meta[vf] or { continue }
		for d in meta.flag_inc_dirs {
			if !inc_dir_seen[d] {
				inc_dir_seen[d] = true
				inc_dirs << d
			}
		}
		for ff in meta.flag_files {
			if mode == 'gpu' && ff.starts_with('kernels/cuda/') && os.dir(ff) == 'kernels/cuda'
				&& ff.ends_with('_stub.c') {
				continue
			}
			if ff in g.file_hash {
				seeds << ff
			} else {
				// Fail closed: unresolvable #flag path -> hash its parent directory's .c/.h files.
				fdir := os.dir(ff)
				if dfiles := g.dir_c_files[fdir] {
					for df in dfiles {
						if mode == 'gpu' && df.starts_with('kernels/cuda/')
							&& os.dir(df) == 'kernels/cuda' && df.ends_with('_stub.c') {
							continue
						}
						seeds << df
					}
				}
			}
		}
		for fg in meta.flag_globs {
			// Fail closed: glob #flag -> hash its directory's .c/.h files.
			mut gdir := os.dir(fg)
			if gdir.contains('*') || gdir.contains('?') {
				gdir = os.dir(gdir)
			}
			if dfiles := g.dir_c_files[gdir] {
				for df in dfiles {
					if mode == 'gpu' && df.starts_with('kernels/cuda/')
						&& os.dir(df) == 'kernels/cuda' && df.ends_with('_stub.c') {
						continue
					}
					seeds << df
				}
			}
		}
	}
	// Resolve includes after all #flag -I dirs across the closure are collected.
	for vf in v_files {
		meta := g.file_meta[vf] or { continue }
		for hdr in meta.includes {
			res := g.resolve_include(vf, hdr, inc_dirs)
			if res.len > 0 {
				seeds << res
			}
		}
	}
	g.expand_includes(seeds, inc_dirs, mut visited)

	mut keys := visited.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 80)
	for k in keys {
		if h := g.file_hash[k] {
			sb.write_string(k)
			sb.write_u8(`:`)
			sb.write_string(h)
			sb.write_u8(`\n`)
		}
	}
	return sha256.sum(sb.str().bytes()).hex()
}

// closure_c_es_syms collects all C.es_* symbols referenced across member test files
// and every non-test .v file in the transitive package closure.
fn (g &DepGraph) closure_c_es_syms(member_files []string, queue []string, pkg_non_test_files map[string][]string) []string {
	mut seen := map[string]bool{}
	mut out := []string{}
	for mf in member_files {
		if meta := g.file_meta[mf] {
			for sym in meta.c_es_syms {
				if !seen[sym] {
					seen[sym] = true
					out << sym
				}
			}
		}
	}
	for p in queue {
		if flist := pkg_non_test_files[p] {
			for f in flist {
				if !f.ends_with('.v') {
					continue
				}
				if meta := g.file_meta[f] {
					for sym in meta.c_es_syms {
						if !seen[sym] {
							seen[sym] = true
							out << sym
						}
					}
				}
			}
		}
	}
	out.sort()
	return out
}

// cuda_proof_deps returns the transitive #include header hash (excluding the .cu itself
// unless desired by the caller) and the referenced header paths for symbol extraction.
fn (g &DepGraph) cuda_proof_headers(cu_rel string) []string {
	inc_dirs := [os.dir(cu_rel), 'kernels/include', 'kernels/cuda', 'tests/cuda/common']
	mut visited := map[string]bool{}
	g.expand_includes([cu_rel], inc_dirs, mut visited)
	visited.delete(cu_rel)
	mut hdrs := visited.keys()
	hdrs.sort()
	return hdrs
}

fn (g &DepGraph) cuda_proof_legacy_header_hash(cu_rel string) string {
	hdrs := g.cuda_proof_headers(cu_rel)
	mut sb := strings.new_builder(hdrs.len * 80)
	for hrel in hdrs {
		if h := g.file_hash[hrel] {
			sb.write_string(hrel)
			sb.write_u8(`:`)
			sb.write_string(h)
			sb.write_u8(`\n`)
		}
	}
	return sha256.sum(sb.str().bytes()).hex()
}

fn (g &DepGraph) cuda_proof_header_hash(cu_rel string) (string, []string) {
	hdrs := g.cuda_proof_headers(cu_rel)
	inc_dirs := [os.dir(cu_rel), 'kernels/include', 'kernels/cuda', 'tests/cuda/common']
	mut direct_hdrs := map[string]bool{}
	mut queue := [cu_rel]
	direct_hdrs[cu_rel] = true
	mut qi := 0
	for qi < queue.len {
		cur := queue[qi]
		qi++
		if cur == 'kernels/include/es_kernels.h' {
			continue
		}
		if meta := g.file_meta[cur] {
			for inc in meta.includes {
				resolved := g.resolve_include(cur, inc, inc_dirs)
				if resolved.len > 0 && resolved !in direct_hdrs
					&& resolved != 'kernels/include/es_kernels.h' {
					direct_hdrs[resolved] = true
					queue << resolved
				}
			}
		}
	}
	direct_hdrs.delete(cu_rel)
	used_es := g.cuda_proof_es_syms(cu_rel, hdrs)
	mut used_map := map[string]bool{}
	for sym in used_es {
		used_map[sym] = true
	}
	mut sb := strings.new_builder(hdrs.len * 80)
	for hrel in hdrs {
		if hrel.starts_with('kernels/include/es_kernels/')
			&& hrel !in ['kernels/include/es_kernels/types.h',
				'kernels/include/es_kernels/common.h'] && hrel !in direct_hdrs {
			meta := g.file_meta[hrel] or { DepFileMeta{} }
			if !meta.has_shared_decls {
				mut matched := false
				for sym in meta.es_syms {
					if sym in used_map {
						matched = true
						break
					}
				}
				if !matched {
					continue
				}
			}
		}
		if h := g.file_hash[hrel] {
			sb.write_string(hrel)
			sb.write_u8(`:`)
			sb.write_string(h)
			sb.write_u8(`\n`)
		}
	}
	return sha256.sum(sb.str().bytes()).hex(), hdrs
}

fn (g &DepGraph) cuda_proof_es_syms(cu_rel string, hdrs []string) []string {
	mut seen := map[string]bool{}
	mut out := []string{}
	if meta := g.file_meta[cu_rel] {
		for sym in meta.es_syms {
			if !seen[sym] {
				seen[sym] = true
				out << sym
			}
		}
	}
	for hrel in hdrs {
		// Never treat declarations inside kernels/include/ as proof call sites.
		if hrel.starts_with('kernels/include/') {
			continue
		}
		if meta := g.file_meta[hrel] {
			for sym in meta.es_syms {
				if !seen[sym] {
					seen[sym] = true
					out << sym
				}
			}
		}
	}
	out.sort()
	return out
}

fn walk_collect_objs(base_dir string, prefix string, mut out []string) {
	if !os.is_dir(base_dir) {
		return
	}
	entries := os.ls(base_dir) or { return }
	for name in entries {
		if name.starts_with('.') {
			continue
		}
		full := os.join_path(base_dir, name)
		rel := if prefix.len > 0 { '${prefix}/${name}' } else { name }
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			walk_collect_objs(full, rel, mut out)
		} else if os.is_file(full) && name.ends_with('.o') {
			out << rel
		}
	}
}

struct LegacyV1Hashes {
	hdr_and_stub_hash  string
	cpu_kernels_c_hash string
}

fn compute_legacy_v1_hashes(mode string, hashed []FileHashEntry) LegacyV1Hashes {
	mut hdr_stub_sb := strings.new_builder(4096)
	mut cpu_kc_sb := strings.new_builder(1024)
	for e in hashed {
		if e.rel == 'web/admin.html' || e.rel == 'web/admin.js' {
			continue
		} else if e.rel.ends_with('.v') {
			continue
		} else if e.rel.starts_with('src/') && e.rel.contains('vectors') {
			continue
		} else if is_cpu_kernel_c_file(e.rel) {
			cpu_kc_sb.write_string(e.rel)
			cpu_kc_sb.write_u8(`:`)
			cpu_kc_sb.write_string(e.hash)
			cpu_kc_sb.write_u8(`\n`)
		} else if is_relevant_c_file(mode, e.rel) {
			hdr_stub_sb.write_string(e.rel)
			hdr_stub_sb.write_u8(`:`)
			hdr_stub_sb.write_string(e.hash)
			hdr_stub_sb.write_u8(`\n`)
		}
	}
	return LegacyV1Hashes{
		hdr_and_stub_hash:  sha256.sum(hdr_stub_sb.str().bytes()).hex()
		cpu_kernels_c_hash: sha256.sum(cpu_kc_sb.str().bytes()).hex()
	}
}

fn compute_legacy_v1_test_key(mode string, is_bundle bool, v_bin string, compiler_ver string, job_cc_tier string, local_cuda_dir string, local_cuda_sha string, v1 LegacyV1Hashes, web_admin_hash string, files []string, file_hash map[string]string, queue []string, pkg_hash map[string]string) string {
	mut key_sb := strings.new_builder(1024)
	prefix := if mode == 'gpu' {
		if is_bundle { 'es_gpu_bundle_v1\n' } else { 'es_test_runner_v1\n' }
	} else {
		if is_bundle { 'es_cpu_bundle_v1\n' } else { 'es_test_runner_v1\n' }
	}
	key_sb.write_string(prefix)
	key_sb.write_string(v_bin)
	key_sb.write_u8(`:`)
	key_sb.write_string(compiler_ver)
	key_sb.write_u8(`\n`)
	key_sb.write_string(mode)
	key_sb.write_u8(`:`)
	key_sb.write_string(job_cc_tier)
	key_sb.write_u8(`\n`)
	if mode == 'gpu' {
		key_sb.write_string(local_cuda_dir)
		key_sb.write_u8(`:`)
		key_sb.write_string(local_cuda_sha)
		key_sb.write_u8(`\n`)
	}
	key_sb.write_string(v1.hdr_and_stub_hash)
	key_sb.write_u8(`\n`)
	if closure_uses_cpu_kernels(queue) {
		key_sb.write_string('kc:')
		key_sb.write_string(v1.cpu_kernels_c_hash)
		key_sb.write_u8(`\n`)
	}
	if web_admin_hash.len > 0 && 'src/server' in queue {
		key_sb.write_string('web:')
		key_sb.write_string(web_admin_hash)
		key_sb.write_u8(`\n`)
	}
	for mf in files {
		key_sb.write_string(mf)
		key_sb.write_u8(`:`)
		key_sb.write_string(file_hash[mf])
		key_sb.write_u8(`\n`)
	}
	for p in queue {
		if ph := pkg_hash[p] {
			key_sb.write_string(p)
			key_sb.write_u8(`:`)
			key_sb.write_string(ph)
			key_sb.write_u8(`\n`)
		}
	}
	return sha256.sum(key_sb.str().bytes()).hex()
}

fn compute_legacy_v1_vcov_key(is_bundle bool, v_bin string, compiler_ver string, v1 LegacyV1Hashes, web_admin_hash string, files []string, file_hash map[string]string, queue []string, pkg_hash map[string]string) string {
	mut key_sb := strings.new_builder(1024)
	key_sb.write_string(if is_bundle { 'es_vcov_bundle_v1\n' } else { 'es_vcov_unit_v1\n' })
	key_sb.write_string(v_bin)
	key_sb.write_u8(`:`)
	key_sb.write_string(compiler_ver)
	key_sb.write_u8(`\n`)
	key_sb.write_string(v1.hdr_and_stub_hash)
	key_sb.write_u8(`\n`)
	if closure_uses_cpu_kernels(queue) {
		key_sb.write_string('kc:')
		key_sb.write_string(v1.cpu_kernels_c_hash)
		key_sb.write_u8(`\n`)
	}
	if web_admin_hash.len > 0 && 'src/server' in queue {
		key_sb.write_string('web:')
		key_sb.write_string(web_admin_hash)
		key_sb.write_u8(`\n`)
	}
	for mf in files {
		key_sb.write_string(mf)
		key_sb.write_u8(`:`)
		key_sb.write_string(file_hash[mf])
		key_sb.write_u8(`\n`)
	}
	for p in queue {
		if ph := pkg_hash[p] {
			key_sb.write_string(p)
			key_sb.write_u8(`:`)
			key_sb.write_string(ph)
			key_sb.write_u8(`\n`)
		}
	}
	return sha256.sum(key_sb.str().bytes()).hex()
}

fn promote_file_atomic(src_path string, dst_path string) bool {
	if src_path == dst_path || !os.is_file(src_path) || os.file_size(src_path) <= 0 {
		return false
	}
	if os.is_file(dst_path) && os.file_size(dst_path) > 0 {
		return true
	}
	dir := os.dir(dst_path)
	os.mkdir_all(dir) or { return false }
	tmp := '${dst_path}.tmp.${os.getpid()}'
	os.rm(tmp) or {}
	if C.link(&char(src_path.str), &char(tmp.str)) != 0 {
		os.cp(src_path, tmp) or {
			os.rm(tmp) or {}
			return false
		}
	}
	if C.rename(&char(tmp.str), &char(dst_path.str)) != 0 {
		os.rm(tmp) or {}
		return os.is_file(dst_path) && os.file_size(dst_path) > 0
	}
	return os.is_file(dst_path) && os.file_size(dst_path) > 0
}

fn promote_pass_receipt_v1_to_v2(v1_path string, v1_key string, v2_path string, v2_key string) bool {
	if v1_key.len != 64 || v2_key.len != 64 || !pass_receipt_read_ok(v1_path, v1_key) {
		return false
	}
	content := os.read_file(v1_path) or { return false }
	lines := content.split_into_lines()
	run_ms := if lines.len >= 2 { lines[1].trim_space().i64() } else { i64(0) }
	pass_receipt_write_ok(v2_path, v2_key, run_ms)
	return pass_receipt_read_ok(v2_path, v2_key)
}

fn file_mtime_ns(abs_path string) i64 {
	mut st := C.stat{}
	if unsafe { C.stat(&char(abs_path.str), &st) } != 0 {
		return os.file_last_mod_unix(abs_path) * i64(1000000000)
	}
	return i64(st.st_mtim.tv_sec) * i64(1000000000) + i64(st.st_mtim.tv_nsec)
}

fn load_obj_sym_index(repo string, local_cuda_dir string, arch string, env map[string]string) ObjSymIndex {
	return load_obj_sym_index_at(repo, local_cuda_dir, arch, env, time.now().unix_nano())
}

fn load_obj_sym_index_at(repo string, local_cuda_dir string, arch string, env map[string]string, now_ns i64) ObjSymIndex {
	mut idx := ObjSymIndex{
		arch:       arch
		obj_dir:    os.join_path(repo, 'build', 'obj', arch)
		so_path:    os.join_path(local_cuda_dir, 'libes_kernels.so')
		sym_to_obj: map[string]string{}
		obj_sha256: map[string]string{}
		obj_mtime:  map[string]i64{}
		obj_undef:  map[string][]string{}
	}
	if arch.len == 0 || local_cuda_dir.len == 0 || !os.is_dir(idx.obj_dir) {
		return idx
	}
	so_key := compute_dep_record_key(idx.so_path, now_ns)
	if so_key.starts_with('R:') || so_key.starts_with('H:') {
		idx.so_exists = true
		idx.so_mtime = file_mtime_ns(idx.so_path)
	}
	obj_dir_sig := dir_entry_kind_digest(idx.obj_dir) or {
		eprintln('[test_runner] WARN: failed to digest obj_dir ${idx.obj_dir}: ${err}')
		'-'
	}
	if obj_dir_sig == '-' {
		return idx
	}
	mut obj_rels := []string{}
	walk_collect_objs(idx.obj_dir, '', mut obj_rels)
	if obj_rels.len == 0 {
		return idx
	}
	obj_rels.sort()

	cache_dir := os.join_path(repo, '.v3cache')
	cache_path := os.join_path(cache_dir, 'obj_sym_index_${arch}.tsv')
	mut cached := map[string]ObjSymCacheEntry{}
	if lines := os.read_lines(cache_path) {
		for ln in lines {
			parts := ln.split('\t')
			if parts.len < 6 || parts[0] != 'OBJ3' {
				continue
			}
			syms := if parts[4].len > 0 { parts[4].split(',') } else { []string{} }
			usyms := if parts[5].len > 0 { parts[5].split(',') } else { []string{} }
			cached[parts[1]] = ObjSymCacheEntry{
				rel:        parts[1]
				stat_sig:   parts[2]
				sha256:     parts[3]
				syms:       syms
				undef_syms: usyms
			}
		}
	}

	mut updated := map[string]ObjSymCacheEntry{}
	mut stale_rels := []string{}
	mut stale_abs := []string{}
	mut obj_sig := map[string]string{}
	for rel in obj_rels {
		abs := os.join_path(idx.obj_dir, rel)
		mt := file_mtime_ns(abs)
		sig := settled_stat_sig_2s(abs, now_ns)
		obj_sig[rel] = sig
		idx.obj_mtime[rel] = mt
		if rel in ['common/es_host_mem.o', 'common/es_l2_persist.o', 'common/es_green_ctx.o'] {
			idx.common_objs << rel
		}
		if sig.len > 0 {
			if prev := cached[rel] {
				if prev.stat_sig == sig && prev.sha256.len == 64 {
					updated[rel] = prev
					idx.cache_hits++
					continue
				}
			}
		}
		stale_rels << rel
		stale_abs << abs
	}

	if stale_rels.len > 0 {
		nm_bin := os.find_abs_path_of_executable('nm') or { '' }
		if nm_bin.len == 0 {
			return idx
		}
		mut nm_args := ['-g', '--defined-only', '-A']
		nm_args << stale_abs
		rc, out := run_proc_capture(nm_bin, nm_args, repo, env)
		if rc != 0 {
			return idx
		}
		mut syms_by_abs := map[string][]string{}
		for ln in out.split_into_lines() {
			colon := ln.index(':') or { continue }
			obj_abs := ln[..colon]
			rest := ln[colon + 1..].trim_space()
			toks := rest.split(' ')
			if toks.len < 3 {
				continue
			}
			sym_type := toks[toks.len - 2]
			sym_name := toks[toks.len - 1]
			if sym_type == 'U' || sym_type == 'u' {
				continue
			}
			if sym_name.starts_with('DW.ref.') || sym_name.starts_with('__cudaRegister') {
				continue
			}
			syms_by_abs[obj_abs] << sym_name
		}
		mut u_args := ['-u', '-A']
		u_args << stale_abs
		urc, uout := run_proc_capture(nm_bin, u_args, repo, env)
		if urc != 0 {
			return idx
		}
		mut usyms_by_abs := map[string][]string{}
		for ln in uout.split_into_lines() {
			colon := ln.index(':') or { continue }
			obj_abs := ln[..colon]
			rest := ln[colon + 1..].trim_space()
			toks := rest.split(' ')
			if toks.len < 2 {
				continue
			}
			sym_name := toks[toks.len - 1]
			if sym_name.starts_with('es_') || sym_name.starts_with('_Z')
				|| sym_name.contains('es_diff') || sym_name.contains('es_internal') {
				usyms_by_abs[obj_abs] << sym_name
			}
		}
		for i, rel in stale_rels {
			abs := stale_abs[i]
			h, _, _ := hash_file_fast(abs) or { return idx }
			mut slist := syms_by_abs[abs] or { []string{} }
			slist.sort()
			mut uniq := []string{cap: slist.len}
			for s in slist {
				if uniq.len == 0 || uniq[uniq.len - 1] != s {
					uniq << s
				}
			}
			mut ulist := usyms_by_abs[abs] or { []string{} }
			ulist.sort()
			mut uuniq := []string{cap: ulist.len}
			for s in ulist {
				if uuniq.len == 0 || uuniq[uuniq.len - 1] != s {
					uuniq << s
				}
			}
			updated[rel] = ObjSymCacheEntry{
				rel:        rel
				stat_sig:   obj_sig[rel]
				sha256:     h
				syms:       uniq
				undef_syms: uuniq
			}
			idx.cache_misses++
		}
		os.mkdir_all(cache_dir) or {}
		mut sb := strings.new_builder(updated.len * 192)
		mut ukeys := updated.keys()
		ukeys.sort()
		for k in ukeys {
			e := updated[k]
			sb.write_string('OBJ3\t${e.rel}\t${e.stat_sig}\t${e.sha256}\t${e.syms.join(',')}\t${e.undef_syms.join(',')}\n')
		}
		tmp := '${cache_path}.tmp.${os.getpid()}'
		if _ := os.write_file(tmp, sb.str()) {
			if C.rename(&char(tmp.str), &char(cache_path.str)) != 0 {
				os.rm(tmp) or {}
			}
		}
	}

	idx.common_objs.sort()
	mut ukeys := updated.keys()
	ukeys.sort()
	for rel in ukeys {
		e := updated[rel]
		idx.obj_sha256[rel] = e.sha256
		idx.obj_undef[rel] = e.undef_syms
		for sym in e.syms {
			if sym !in idx.sym_to_obj {
				idx.sym_to_obj[sym] = rel
			}
		}
	}
	idx.loaded = true
	return idx
}

// resolve_gpu_dep_hash returns a deterministic per-target hash for the given referenced
// es_* symbols plus all transitively reachable intra-library .o dependencies via
// undefined->defined symbol edges (and common/*.o). Fails closed to local_cuda_sha if
// any required symbol is unmapped or any reachable .o is newer than libes_kernels.so.
fn (idx &ObjSymIndex) resolve_gpu_dep_hash(syms []string, declared_es map[string]bool, strict_all bool, local_cuda_sha string) (string, bool) {
	if !idx.loaded || !idx.so_exists || idx.obj_sha256.len == 0 {
		return 'full:${local_cuda_sha}', false
	}
	mut needed := map[string]bool{}
	mut q := []string{cap: 16}
	for c_obj in idx.common_objs {
		mt := idx.obj_mtime[c_obj] or { return 'full:${local_cuda_sha}', false }
		if mt > idx.so_mtime {
			return 'full:${local_cuda_sha}', false
		}
		if c_obj !in idx.obj_sha256 {
			return 'full:${local_cuda_sha}', false
		}
		if !needed[c_obj] {
			needed[c_obj] = true
			q << c_obj
		}
	}
	for sym in syms {
		if obj_rel := idx.sym_to_obj[sym] {
			mt := idx.obj_mtime[obj_rel] or { return 'full:${local_cuda_sha}', false }
			if mt > idx.so_mtime {
				return 'full:${local_cuda_sha}', false
			}
			if obj_rel !in idx.obj_sha256 {
				return 'full:${local_cuda_sha}', false
			}
			if !needed[obj_rel] {
				needed[obj_rel] = true
				q << obj_rel
			}
		} else if strict_all || sym in declared_es {
			// Fail closed: referenced external es_* symbol is unmapped in obj_sym_index.
			return 'full:${local_cuda_sha}', false
		}
	}
	// BFS transitive closure across intra-library .o -> .o undefined->defined symbol edges.
	mut qi := 0
	for qi < q.len {
		cur := q[qi]
		qi++
		for usym in idx.obj_undef[cur] or { continue } {
			if target := idx.sym_to_obj[usym] {
				if !needed[target] {
					mt := idx.obj_mtime[target] or { return 'full:${local_cuda_sha}', false }
					if mt > idx.so_mtime {
						return 'full:${local_cuda_sha}', false
					}
					if target !in idx.obj_sha256 {
						return 'full:${local_cuda_sha}', false
					}
					needed[target] = true
					q << target
				}
			}
		}
	}
	mut keys := needed.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 80)
	sb.write_string('objs2:${idx.arch}\n')
	for k in keys {
		sb.write_string(k)
		sb.write_u8(`:`)
		sb.write_string(idx.obj_sha256[k])
		sb.write_u8(`\n`)
	}
	return sha256.sum(sb.str().bytes()).hex(), true
}

// resolve_gpu_dep_hash_v1_objs reproduces the legacy non-BFS `objs:<arch>` hash
// strictly for promoting already-compiled legacy v2 GPU/CUDA proof binaries.
fn (idx &ObjSymIndex) resolve_gpu_dep_hash_v1_objs(syms []string, declared_es map[string]bool, strict_all bool, local_cuda_sha string) (string, bool) {
	if !idx.loaded || !idx.so_exists || idx.obj_sha256.len == 0 {
		return 'full:${local_cuda_sha}', false
	}
	mut needed := map[string]bool{}
	for c_obj in idx.common_objs {
		mt := idx.obj_mtime[c_obj] or { return 'full:${local_cuda_sha}', false }
		if mt > idx.so_mtime || c_obj !in idx.obj_sha256 {
			return 'full:${local_cuda_sha}', false
		}
		needed[c_obj] = true
	}
	for sym in syms {
		if obj_rel := idx.sym_to_obj[sym] {
			mt := idx.obj_mtime[obj_rel] or { return 'full:${local_cuda_sha}', false }
			if mt > idx.so_mtime || obj_rel !in idx.obj_sha256 {
				return 'full:${local_cuda_sha}', false
			}
			needed[obj_rel] = true
		} else if strict_all || sym in declared_es {
			return 'full:${local_cuda_sha}', false
		}
	}
	mut keys := needed.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 80)
	sb.write_string('objs:${idx.arch}\n')
	for k in keys {
		sb.write_string(k)
		sb.write_u8(`:`)
		sb.write_string(idx.obj_sha256[k])
		sb.write_u8(`\n`)
	}
	return sha256.sum(sb.str().bytes()).hex(), true
}

fn resolve_scoped_c_inc(repo string, from_dir string, inc string, extra_inc_dirs []string) string {
	norm_inc := norm_repo_path(inc)
	if norm_inc.len == 0 {
		return ''
	}
	mut search_dirs := [from_dir]
	for d in extra_inc_dirs {
		if d !in search_dirs {
			search_dirs << d
		}
	}
	for d in ['kernels/include', 'kernels/cpu', ''] {
		if d !in search_dirs {
			search_dirs << d
		}
	}
	for d in search_dirs {
		cand := if d.len > 0 { norm_repo_path('${d}/${norm_inc}') } else { norm_inc }
		if cand.len == 0 || cand.starts_with('/') {
			continue
		}
		full := os.join_path(repo, cand)
		if !os.is_link(full) && os.is_file(full) {
			return cand
		}
	}
	return ''
}

// hash_scoped_cpu_closure hashes only the transitive V package, vector, web,
// and C/header #include/#flag closure of a small CPU test list.
// Returns (entries, true) on complete closure resolution, or ([], false) to
// fail closed to the full repo walk whenever any glob or flag path is uncertain.
fn hash_scoped_cpu_closure(repo string, test_files []string, jobs int) !([]FileHashEntry, bool) {
	if test_files.len == 0 || test_files.len > 24 {
		return []FileHashEntry{}, false
	}
	mut seen_rels := map[string]bool{}
	mut pending := []string{}
	mut visited_pkgs := map[string]bool{}
	mut pkg_queue := []string{}

	for tf in test_files {
		if !tf.starts_with('src/') {
			return []FileHashEntry{}, false
		}
		full := os.join_path(repo, tf)
		if os.is_link(full) || !os.is_file(full) {
			return []FileHashEntry{}, false
		}
		if !seen_rels[tf] {
			seen_rels[tf] = true
			pending << tf
		}
		d := os.dir(tf)
		if !visited_pkgs[d] {
			visited_pkgs[d] = true
			pkg_queue << d
		}
	}
	if os.is_file(os.join_path(repo, 'v.mod')) && !seen_rels['v.mod'] {
		seen_rels['v.mod'] = true
		pending << 'v.mod'
	}

	mut entries := []FileHashEntry{}
	mut extra_inc_dirs := []string{}
	mut inc_refs := [][]string{} // [from_dir, inc_token]
	mut pkg_idx := 0
	mut inc_dir_dirty := false

	for {
		for pkg_idx < pkg_queue.len {
			pkg := pkg_queue[pkg_idx]
			pkg_idx++
			pkg_abs := os.join_path(repo, pkg)
			if !os.is_dir(pkg_abs) {
				continue
			}
			names := os.ls(pkg_abs) or { return []FileHashEntry{}, false }
			for name in names {
				if name.starts_with('.') || name.starts_with('_es_') {
					continue
				}
				if name.ends_with('_test.v') {
					continue
				}
				if !name.ends_with('.v') && !name.ends_with('.c') && !name.ends_with('.h') {
					continue
				}
				full := os.join_path(pkg_abs, name)
				if !os.is_link(full) && os.is_file(full) {
					rel := '${pkg}/${name}'
					if !seen_rels[rel] {
						seen_rels[rel] = true
						pending << rel
					}
				}
			}
			mut vecs := []string{}
			walk_collect_vectors(pkg_abs, pkg, mut vecs)
			for vrel in vecs {
				if !seen_rels[vrel] {
					seen_rels[vrel] = true
					pending << vrel
				}
			}
			if pkg == 'src/server' {
				for wf in ['web/admin.html', 'web/admin.js'] {
					if os.is_file(os.join_path(repo, wf)) && !seen_rels[wf] {
						seen_rels[wf] = true
						pending << wf
					}
				}
			}
		}

		if inc_dir_dirty {
			inc_dir_dirty = false
			for pair in inc_refs {
				resolved := resolve_scoped_c_inc(repo, pair[0], pair[1], extra_inc_dirs)
				if resolved.len > 0 && !seen_rels[resolved] {
					seen_rels[resolved] = true
					pending << resolved
				}
			}
		}

		if pending.len == 0 {
			break
		}
		batch := pending.clone()
		pending.clear()
		batch_entries := hash_files_parallel(repo, batch, jobs)!
		for e in batch_entries {
			entries << e
			if e.rel.ends_with('.v') {
				for imp in e.imports {
					cand := 'src/' + imp.replace('.', '/')
					if !visited_pkgs[cand] && os.is_dir(os.join_path(repo, cand)) {
						visited_pkgs[cand] = true
						pkg_queue << cand
					}
				}
				if e.dep_meta.flag_globs.len > 0 {
					return []FileHashEntry{}, false
				}
				for fdir in e.dep_meta.flag_inc_dirs {
					nd := norm_repo_path(fdir)
					if nd.len > 0 && nd !in extra_inc_dirs {
						extra_inc_dirs << nd
						inc_dir_dirty = true
					}
				}
				for ffile in e.dep_meta.flag_files {
					nf := norm_repo_path(ffile)
					if nf.len == 0 || nf.starts_with('/') {
						return []FileHashEntry{}, false
					}
					full := os.join_path(repo, nf)
					if os.is_link(full) || !os.is_file(full) {
						return []FileHashEntry{}, false
					}
					if !seen_rels[nf] {
						seen_rels[nf] = true
						pending << nf
					}
				}
			}
			if e.rel.ends_with('.v') || e.rel.ends_with('.c') || e.rel.ends_with('.h') {
				from_dir := os.dir(e.rel)
				for inc in e.dep_meta.includes {
					inc_refs << [from_dir, inc]
					resolved := resolve_scoped_c_inc(repo, from_dir, inc, extra_inc_dirs)
					if resolved.len > 0 && !seen_rels[resolved] {
						seen_rels[resolved] = true
						pending << resolved
					}
				}
			}
		}
	}
	entries.sort_with_compare(fn (a &FileHashEntry, b &FileHashEntry) int {
		return if a.rel < b.rel { -1 } else if a.rel > b.rel { 1 } else { 0 }
	})
	return entries, true
}
