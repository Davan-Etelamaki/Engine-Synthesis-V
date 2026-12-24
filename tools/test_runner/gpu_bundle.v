// Scope: Per-package consolidated GPU test bundler for es_test_runner.
// Groups *_gpu*_test.v files by (package, module, exclusive_gpu) into conflict-free
// LPT-balanced bundle binaries so cuInit + libes_kernels.so load is paid once per
// bundle instead of once per test file, while executing every test_* function.
module main

import os
import strings

struct GpuBundleUnit {
	rel         string
	pkg         string
	mod_name    string
	excl_gpu    bool
	bundleable  bool
	est_ms      i64
	directives  []string
	imports     []string
	import_syms []string
	local_decls map[string]bool
	c_decls     map[string]string
	symbols     []string
}

struct GpuBundleSpec {
	label         string
	pkg           string
	mod_name      string
	excl_gpu      bool
	files         []string
	est_ms        i64
}

fn is_ident_char(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
		|| ch == `_`
}

fn read_ident(s string, start int) string {
	mut i := start
	for i < s.len && is_ident_char(s[i]) {
		i++
	}
	if i > start {
		return s[start..i]
	}
	return ''
}

fn skip_ws(s string, start int) int {
	mut i := start
	for i < s.len && (s[i] == ` ` || s[i] == `\t`) {
		i++
	}
	return i
}

// update_brace_depth updates brace and block-comment depth across a single line,
// ignoring braces and comment tokens inside single/double/backtick string literals.
fn update_brace_depth(line string, start_depth int, start_bc int) (int, int) {
	mut depth := start_depth
	mut bc := start_bc
	mut i := 0
	n := line.len
	mut quote := u8(0)
	for i < n {
		c := line[i]
		if quote != 0 {
			if c == `\\` && quote != `\`` && i + 1 < n {
				i += 2
				continue
			}
			if c == quote {
				quote = 0
			}
			i++
			continue
		}
		if bc > 0 {
			if c == `/` && i + 1 < n && line[i + 1] == `*` {
				bc++
				i += 2
				continue
			}
			if c == `*` && i + 1 < n && line[i + 1] == `/` {
				bc--
				i += 2
				continue
			}
			i++
			continue
		}
		if c == `/` && i + 1 < n && line[i + 1] == `/` {
			break
		}
		if c == `/` && i + 1 < n && line[i + 1] == `*` {
			bc++
			i += 2
			continue
		}
		if c == `'` || c == `"` || c == `\`` {
			quote = c
			i++
			continue
		}
		if c == `{` {
			depth++
		} else if c == `}` && depth > 0 {
			depth--
		}
		i++
	}
	return depth, bc
}

fn extract_line_local_decls(trimmed string, mut decls map[string]bool) {
	if trimmed.len == 0 || trimmed.starts_with('//') || trimmed.starts_with('/*')
		|| trimmed.starts_with('import ') || trimmed.starts_with('module ') {
		return
	}
	// Check for `:=` short variable declarations (including `mut a, mut b :=` and `for k, v in`).
	if assign_idx := trimmed.index(':=') {
		lhs := trimmed[..assign_idx]
		for part in lhs.split(',') {
			mut p := part.trim_space()
			if p.starts_with('mut ') {
				p = p[4..].trim_space()
			}
			if p.starts_with('if ') {
				p = p[3..].trim_space()
			}
			if p.starts_with('for ') {
				p = p[4..].trim_space()
			}
			id := read_ident(p, 0)
			if id.len > 0 && id == p {
				decls[id] = true
			}
		}
	}
	// Check for `for <ident> in ` or `for <k>, <v> in `.
	if trimmed.starts_with('for ') {
		if in_idx := trimmed.index(' in ') {
			lhs := trimmed[4..in_idx]
			for part in lhs.split(',') {
				p := part.trim_space()
				id := read_ident(p, 0)
				if id.len > 0 && id == p && id != '_' {
					decls[id] = true
				}
			}
		}
	}
	// Check for function parameters: `fn foo(a Type, mut b Type)`.
	if trimmed.starts_with('fn ') || trimmed.starts_with('pub fn ') {
		if lp := trimmed.index('(') {
			if rp := trimmed.index_after(')', lp) {
				params := trimmed[lp + 1..rp]
				for part in params.split(',') {
					mut p := part.trim_space()
					if p.starts_with('mut ') {
						p = p[4..].trim_space()
					}
					id := read_ident(p, 0)
					if id.len > 0 {
						decls[id] = true
					}
				}
			}
		}
	}
}

fn parse_gpu_bundle_unit(repo string, rel string, excl_gpu bool, est_ms i64, want_body bool) !(GpuBundleUnit, string) {
	abs_path := os.join_path(repo, rel)
	content := os.read_file(abs_path)!
	lines := content.split_into_lines()
	mut mod_name := ''
	mut bundleable := true
	mut directives := []string{}
	mut imports := []string{}
	mut import_syms := []string{}
	mut local_decls := map[string]bool{}
	mut c_decls := map[string]string{}
	mut symbols := []string{}
	mut body_sb := strings.new_builder(if want_body { content.len } else { 0 })

	mut depth := 0
	mut bc := 0
	mut in_const_block := false

	for line in lines {
		trimmed := line.trim_space()
		at_top := depth == 0 && bc == 0
		mut strip_line := false

		if bc == 0 {
			if (trimmed.contains('os.setenv(') || trimmed.contains('os.unsetenv('))
				&& !trimmed.contains('DEBUG') && !trimmed.contains('PROFILE') {
				if '__es_env_mutator' !in symbols {
					symbols << '__es_env_mutator'
				}
			}
			extract_line_local_decls(trimmed, mut local_decls)
		}

		if at_top && trimmed.len > 0 && !trimmed.starts_with('//') && !trimmed.starts_with('/*') {
			if in_const_block {
				if trimmed.starts_with(')') {
					in_const_block = false
				} else {
					cname := read_ident(trimmed, 0)
					if cname.len > 0 {
						symbols << 'const:${cname}'
					}
				}
			} else if trimmed.starts_with('module ') {
				m := read_ident(trimmed, skip_ws(trimmed, 7))
				if m.len > 0 {
					mod_name = m
					strip_line = true
				}
			} else if trimmed.starts_with('#flag ') || trimmed.starts_with('#include ')
				|| trimmed.starts_with('#pkgconfig ') {
				directives << trimmed
				strip_line = true
			} else if trimmed.starts_with('import ') {
				if trimmed.contains(' as ') || trimmed.contains('{') {
					bundleable = false
				} else {
					imports << trimmed
					mod_path := trimmed[7..].trim_space().split(' ')[0]
					dot_parts := mod_path.split('.')
					if dot_parts.len > 0 && dot_parts[dot_parts.len - 1].len > 0 {
						import_syms << dot_parts[dot_parts.len - 1]
					}
					strip_line = true
				}
			} else if trimmed.starts_with('__global') {
				bundleable = false
			} else if trimmed.starts_with('fn C.') {
				cname := read_ident(trimmed, 5)
				if cname.len > 0 {
					c_decls[cname] = trimmed
					strip_line = true
				} else {
					bundleable = false
				}
			} else if trimmed.starts_with('struct C.') {
				bundleable = false
			} else if trimmed.starts_with('fn ') || trimmed.starts_with('pub fn ') {
				mut pos := if trimmed.starts_with('pub fn ') { 7 } else { 3 }
				pos = skip_ws(trimmed, pos)
				if pos < trimmed.len && trimmed[pos] == `(` {
					// Method receiver: fn (r Type) method_name(
					close_idx := trimmed.index_after(')', pos) or { -1 }
					if close_idx > pos {
						recv_part := trimmed[pos + 1..close_idx].trim_space()
						mpos := skip_ws(trimmed, close_idx + 1)
						mname := read_ident(trimmed, mpos)
						if mname.len > 0 {
							recv_tokens := recv_part.split(' ')
							recv_type := if recv_tokens.len > 0 {
								recv_tokens[recv_tokens.len - 1].trim_left('&')
							} else {
								''
							}
							symbols << 'method:${recv_type}.${mname}'
						}
					}
				} else {
					fname := read_ident(trimmed, pos)
					if fname.len > 0 {
						if fname == 'init' || fname == 'main' || fname.starts_with('testsuite_') {
							bundleable = false
						}
						symbols << 'fn:${fname}'
					}
				}
			} else if trimmed.starts_with('struct ') || trimmed.starts_with('pub struct ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 11 } else { 7 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('enum ') || trimmed.starts_with('pub enum ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 9 } else { 5 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('type ') || trimmed.starts_with('pub type ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 9 } else { 5 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('interface ') || trimmed.starts_with('pub interface ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 14 } else { 10 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('const ') || trimmed.starts_with('pub const ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 10 } else { 6 })
				if pos < trimmed.len && trimmed[pos] == `(` {
					in_const_block = true
				} else {
					cname := read_ident(trimmed, pos)
					if cname.len > 0 {
						symbols << 'const:${cname}'
					}
				}
			}
		}

		if want_body && !strip_line {
			body_sb.write_string(line)
			body_sb.write_u8(`\n`)
		}
		depth, bc = update_brace_depth(line, depth, bc)
	}

	if mod_name.len == 0 {
		bundleable = false
	}
	unit := GpuBundleUnit{
		rel:         rel
		pkg:         os.dir(rel)
		mod_name:    mod_name
		excl_gpu:    excl_gpu
		bundleable:  bundleable
		est_ms:      est_ms
		directives:  directives
		imports:     imports
		import_syms: import_syms
		local_decls: local_decls
		c_decls:     c_decls
		symbols:     symbols
	}
	return unit, if want_body { body_sb.str() } else { '' }
}

struct ShardAccum {
mut:
	units       []GpuBundleUnit
	symbols     map[string]bool
	import_syms map[string]bool
	local_decls map[string]bool
	c_decls     map[string]string
	est_ms      i64
}

fn (s &ShardAccum) conflicts_with(u &GpuBundleUnit) bool {
	for sym in u.symbols {
		if sym in s.symbols {
			return true
		}
	}
	for imp in u.import_syms {
		if imp in s.local_decls {
			return true
		}
	}
	for imp, _ in s.import_syms {
		if imp in u.local_decls {
			return true
		}
	}
	for cname, decl in u.c_decls {
		if existing := s.c_decls[cname] {
			if existing != decl {
				return true
			}
		}
	}
	return false
}

fn (mut s ShardAccum) add(u GpuBundleUnit) {
	s.units << u
	for sym in u.symbols {
		s.symbols[sym] = true
	}
	for imp in u.import_syms {
		s.import_syms[imp] = true
	}
	for ld, _ in u.local_decls {
		s.local_decls[ld] = true
	}
	for cname, decl in u.c_decls {
		s.c_decls[cname] = decl
	}
	s.est_ms += u.est_ms
}

fn plan_gpu_bundles(repo string, test_files []string, excl_map map[string]bool, timings map[string]TimingRecord) []GpuBundleSpec {
	mut groups := map[string][]GpuBundleUnit{}
	mut standalone := []GpuBundleSpec{}

	for rel in test_files {
		excl := excl_map[rel] or { false }
		tkey := 'gpu:${rel}'
		raw_est := if rec := timings[tkey] { rec.run_ms } else { i64(600) }
		// Subtract ~200ms per-process startup estimate (measured ~154ms solo, ~265ms 8-way)
		// to approximate true in-bundle compute cost for balanced LPT sharding.
		est_ms := if raw_est > 225 { raw_est - 200 } else { i64(25) }
		// Keep full-model *_gpu_integration_test.v files standalone for VRAM/CUDA isolation.
		if rel.ends_with('_gpu_integration_test.v') {
			standalone << GpuBundleSpec{
				label:    rel
				pkg:      os.dir(rel)
				mod_name: ''
				excl_gpu: excl
				files:    [rel]
				est_ms:   est_ms
			}
			continue
		}
		unit, _ := parse_gpu_bundle_unit(repo, rel, excl, est_ms, false) or {
			standalone << GpuBundleSpec{
				label:    rel
				pkg:      os.dir(rel)
				mod_name: ''
				excl_gpu: excl
				files:    [rel]
				est_ms:   est_ms
			}
			continue
		}
		if !unit.bundleable {
			standalone << GpuBundleSpec{
				label:    rel
				pkg:      unit.pkg
				mod_name: unit.mod_name
				excl_gpu: excl
				files:    [rel]
				est_ms:   est_ms
			}
			continue
		}
		gkey := '${unit.pkg}|${unit.mod_name}|${if excl { 'excl' } else { 'par' }}'
		groups[gkey] << unit
	}

	mut specs := []GpuBundleSpec{cap: standalone.len + groups.len * 2}
	for s in standalone {
		specs << s
	}

	mut gkeys := groups.keys()
	gkeys.sort()
	for gk in gkeys {
		mut units := groups[gk].clone()
		if units.len <= 1 {
			u := units[0]
			specs << GpuBundleSpec{
				label:    u.rel
				pkg:      u.pkg
				mod_name: u.mod_name
				excl_gpu: u.excl_gpu
				files:    [u.rel]
				est_ms:   u.est_ms
			}
			continue
		}
		// Compute pairwise conflict degree so constrained files (e.g. import-shadowing or
		// env-mutating tests) are placed first across shards instead of forcing an extra shard.
		mut deg := []int{len: units.len}
		for i := 0; i < units.len; i++ {
			for j := i + 1; j < units.len; j++ {
				mut c := false
				for sym in units[i].symbols {
					if sym in units[j].symbols {
						c = true
						break
					}
				}
				if !c {
					for imp in units[i].import_syms {
						if imp in units[j].local_decls {
							c = true
							break
						}
					}
				}
				if !c {
					for imp in units[j].import_syms {
						if imp in units[i].local_decls {
							c = true
							break
						}
					}
				}
				if c {
					deg[i]++
					deg[j]++
				}
			}
		}
		mut order := []int{len: units.len, init: index}
		order.sort_with_compare(fn [units, deg] (a &int, b &int) int {
			ai := *a
			bi := *b
			ac := deg[ai] > 0
			bc := deg[bi] > 0
			if ac != bc {
				return if ac { -1 } else { 1 }
			}
			if units[ai].est_ms != units[bi].est_ms {
				return if units[ai].est_ms > units[bi].est_ms { -1 } else { 1 }
			}
			if units[ai].rel < units[bi].rel {
				return -1
			}
			if units[ai].rel > units[bi].rel {
				return 1
			}
			return 0
		})
		mut sorted_units := []GpuBundleUnit{cap: units.len}
		for idx in order {
			sorted_units << units[idx]
		}
		units = sorted_units.clone()

		excl := units[0].excl_gpu
		// Exclusive bundles run serially, so pack into 1 shard (unless symbol collision forces 2).
		// Parallel bundles target ~9-11 files per shard (capped at 4):
		//   src/cuda (45) -> 4 shards, src/model (16) -> 3 shards, src/diffusion:par (8) -> 1 shard,
		//   plus model_gpu_integration_test.v = 9 Wave-1 workers with zero Wave-2 overflow.
		mut target_shards := 1
		if !excl {
			target_shards = (units.len + 10) / 11
			if target_shards > 4 {
				target_shards = 4
			}
			if target_shards < 1 {
				target_shards = 1
			}
		}

		mut shards := []ShardAccum{len: target_shards}
		for u in units {
			mut best_idx := -1
			for si := 0; si < shards.len; si++ {
				if shards[si].conflicts_with(&u) {
					continue
				}
				if best_idx < 0 || shards[si].est_ms < shards[best_idx].est_ms
					|| (shards[si].est_ms == shards[best_idx].est_ms
					&& shards[si].units.len < shards[best_idx].units.len) {
					best_idx = si
				}
			}
			if best_idx < 0 {
				shards << ShardAccum{}
				best_idx = shards.len - 1
			}
			shards[best_idx].add(u)
		}

		mut non_empty := []ShardAccum{}
		for sh in shards {
			if sh.units.len > 0 {
				non_empty << sh
			}
		}

		pkg := units[0].pkg
		mod_name := units[0].mod_name
		tag := if excl { 'excl' } else { 'par' }
		for si, sh in non_empty {
			mut files := []string{cap: sh.units.len}
			for u in sh.units {
				files << u.rel
			}
			files.sort()
			label := if files.len == 1 {
				files[0]
			} else {
				'bundle:${pkg}:${tag}:s${si}(${files.len})'
			}
			specs << GpuBundleSpec{
				label:    label
				pkg:      pkg
				mod_name: mod_name
				excl_gpu: excl
				files:    files
				est_ms:   sh.est_ms
			}
		}
	}

	// Order specs: parallel bundles first (heaviest est_ms first), exclusive bundles last.
	specs.sort_with_compare(fn (a &GpuBundleSpec, b &GpuBundleSpec) int {
		if a.excl_gpu != b.excl_gpu {
			return if a.excl_gpu { 1 } else { -1 }
		}
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		if a.label < b.label {
			return -1
		}
		if a.label > b.label {
			return 1
		}
		return 0
	})
	return specs
}

fn assemble_gpu_bundle_source(repo string, mod_name string, files []string) !string {
	mut seen_dir := map[string]bool{}
	mut all_dirs := []string{}
	mut seen_imp := map[string]bool{}
	mut all_imps := []string{}
	mut seen_c := map[string]bool{}
	mut all_c := []string{}
	mut bodies := []string{cap: files.len}

	for rel in files {
		unit, body := parse_gpu_bundle_unit(repo, rel, false, 0, true)!
		for d in unit.directives {
			if !seen_dir[d] {
				seen_dir[d] = true
				all_dirs << d
			}
		}
		for imp in unit.imports {
			if !seen_imp[imp] {
				seen_imp[imp] = true
				all_imps << imp
			}
		}
		mut ckeys := unit.c_decls.keys()
		ckeys.sort()
		for ck in ckeys {
			decl := unit.c_decls[ck]
			if !seen_c[ck] {
				seen_c[ck] = true
				all_c << decl
			}
		}
		bodies << '// === SOURCE: ${rel} ===\n${body}'
	}

	mut sb := strings.new_builder(65536)
	sb.write_string('// Auto-generated consolidated GPU test bundle (temporary compile unit).\n')
	sb.write_string('module ${mod_name}\n\n')
	for imp in all_imps {
		sb.write_string(imp)
		sb.write_u8(`\n`)
	}
	if all_imps.len > 0 {
		sb.write_u8(`\n`)
	}
	for d in all_dirs {
		sb.write_string(d)
		sb.write_u8(`\n`)
	}
	if all_dirs.len > 0 {
		sb.write_u8(`\n`)
	}
	for cd in all_c {
		sb.write_string(cd)
		sb.write_u8(`\n`)
	}
	if all_c.len > 0 {
		sb.write_u8(`\n`)
	}
	for b in bodies {
		sb.write_string(b)
		sb.write_u8(`\n`)
	}
	return sb.str()
}
