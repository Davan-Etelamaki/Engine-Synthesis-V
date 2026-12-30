module main

import corpus
import os

struct FfiFnEntry {
	name string
	loc  string
}

struct CuInternalWorkerOut {
mut:
	es_calls     map[string]bool
	managed_hits []string
}

fn extract_calls_from_stripped(path string, stripped []u8, is_cuda_dir bool, is_cfg_excluded bool, mut out RepoScanFacts) {
	n := stripped.len
	mut pos := 0
	mut lno := 0
	base := os.base(path)
	for pos < n {
		lno++
		mut lend := pos
		for lend < n && stripped[lend] != `\n` {
			lend++
		}
		slice := stripped[pos..lend]
		pos = lend + 1
		if slice.len == 0 {
			continue
		}
		mut i := 0
		for i < slice.len {
			c := slice[i]
			if !is_cuda_dir && is_ident_start(c) {
				s := i
				i++
				for i < slice.len && corpus.is_ident_char(slice[i]) {
					i++
				}
				if i - s == 1 && slice[s] == `C` && i + 1 < slice.len && slice[i] == `.` {
					id2_s := i + 1
					mut id2_e := id2_s
					for id2_e < slice.len && corpus.is_ident_char(slice[id2_e]) {
						id2_e++
					}
					sub := unsafe { tos(&slice[id2_s], id2_e - id2_s) }
					if sub.starts_with('es_') {
						if sub !in out.direct_c_es {
							out.direct_c_es[sub.clone()] = true
						}
					} else if sub == 'fork' {
						mut q := id2_e
						for q < slice.len && is_space(slice[q]) {
							q++
						}
						if q < slice.len && slice[q] == `(` {
							out.fork_hits << '${path}:${lno}'
						}
					}
				}
				mut q := i
				for q < slice.len && is_space(slice[q]) {
					q++
				}
				if q < slice.len && slice[q] == `(` {
					tok := unsafe { tos(&slice[s], i - s) }
					if tok !in out.prod_calls {
						out.prod_calls[tok.clone()] = true
					}
					if tok.starts_with('dispatch_') || tok.starts_with('ext_dispatch_')
						|| tok.ends_with('_step_dispatch') {
						mut a := q + 1
						for a < slice.len && is_space(slice[a]) {
							a++
						}
						if a < slice.len && slice[a] >= `A` && slice[a] <= `Z` {
							for a < slice.len && corpus.is_ident_char(slice[a]) {
								a++
							}
							if a + 1 < slice.len && slice[a] == `{` && slice[a + 1] == `}` {
								out.empty_disp << '${path}:${lno}'
							}
						}
					}
				}
				continue
			}
			if !is_cfg_excluded && c == `.` && i + 1 < slice.len && slice[i + 1] >= `a`
				&& slice[i + 1] <= `z` {
				fs := i + 1
				mut fe := fs + 1
				for fe < slice.len && corpus.is_ident_char(slice[fe]) {
					fe++
				}
				mut q := fe
				for q < slice.len && is_space(slice[q]) {
					q++
				}
				is_assign := q < slice.len && slice[q] == `=`
					&& (q + 1 >= slice.len || slice[q + 1] != `=`)
				if !is_assign {
					fld := unsafe { tos(&slice[fs], fe - fs) }
					if fld !in out.cfg_reads {
						out.cfg_reads[fld.clone()] = true
					}
				}
				i++
				continue
			}
			i++
		}
		if base != 'host_kv_stream.v' {
			lstr := slice.bytestr()
			if lstr.contains('host_kv_pool.put_page(') {
				out.kv_puts << '${path}:${lno}'
			}
			if lstr.contains('host_kv_pool.get_page(')
				|| lstr.contains('host_kv_pool.get_page_tracked(')
				|| lstr.contains('host_kv_pool.get_page_h2d_async_sync_info(') {
				out.kv_gets = true
			}
		}
	}
}

fn scan_ffi_files(src_dir string) ([]FfiFnEntry, map[string][]string) {
	cuda_dir := '${src_dir}/cuda'
	all_cuda := corpus.walk_corpus(cuda_dir, corpus.default_skip_dirs())
	mut ffi_files := []string{}
	for f in all_cuda {
		base := os.base(f)
		if base.starts_with('ffi') && base.ends_with('.v') && !base.ends_with('_test.v') {
			ffi_files << f
		}
	}
	ffi_files.sort()

	mut ffi_fns := []FfiFnEntry{}
	mut es_to_ffi := map[string][]string{}
	for fpath in ffi_files {
		mut mf := corpus.open_mapped_file(fpath) or { continue }
		content := mf.bytes().bytestr()
		mf.close()
		mut cur_fn := ''
		mut lno := 0
		for line in content.split_into_lines() {
			lno++
			if line.starts_with('pub fn ') {
				mut rest := line[7..]
				if rest.starts_with('(') {
					if rp := rest.index(')') {
						rest = rest[rp + 1..].trim_left(' \t')
					}
				}
				mut id_e := 0
				for id_e < rest.len && corpus.is_ident_char(rest[id_e]) {
					id_e++
				}
				if id_e > 0 {
					cur_fn = rest[..id_e]
					ffi_fns << FfiFnEntry{
						name: cur_fn
						loc:  '${fpath}:${lno}'
					}
				}
				continue
			}
			if line.starts_with('}') {
				cur_fn = ''
				continue
			}
			if cur_fn.len > 0 && line.contains('C.es_') {
				mut pos := 0
				for {
					idx := line.index_after_('C.es_', pos)
					if idx < 0 {
						break
					}
					mut e := idx + 5
					for e < line.len && corpus.is_ident_char(line[e]) {
						e++
					}
					sym := line[idx + 2..e]
					es_to_ffi[sym] << cur_fn
					pos = e
				}
			}
		}
	}
	return ffi_fns, es_to_ffi
}

fn scan_runtime_config(cfg_file string, prod_calls map[string]bool) ([]string, map[string]bool) {
	mut fields := []string{}
	mut helper_reads := map[string]bool{}
	mut mf := corpus.open_mapped_file(cfg_file) or { return fields, helper_reads }
	content := mf.bytes().bytestr()
	mf.close()

	skip_fns := {
		'new_config_store':  true
		'knob_json_value':   true
		'knobs_json':        true
		'validate_config':   true
		'apply_knob_locked': true
		'update_knobs':      true
	}
	mut in_struct := false
	mut cur_fn := ''
	for line in content.split_into_lines() {
		if line == 'pub struct RuntimeConfig {' {
			in_struct = true
			continue
		}
		if in_struct {
			if line.starts_with('}') {
				in_struct = false
				continue
			}
			t := line.trim_space()
			if t.len > 0 && !t.starts_with('//') && !t.starts_with('pub') && !t.starts_with('mut:') {
				toks := t.fields()
				if toks.len >= 2 && is_lower_ident(toks[0]) {
					fields << toks[0]
				}
			}
		}
		if line.starts_with('pub fn ') {
			mut rest := line[7..]
			if rest.starts_with('(') {
				if rp := rest.index(')') {
					rest = rest[rp + 1..].trim_left(' \t')
				}
			}
			mut id_e := 0
			for id_e < rest.len && corpus.is_ident_char(rest[id_e]) {
				id_e++
			}
			cur_fn = if id_e > 0 { rest[..id_e] } else { '' }
			continue
		}
		if line.starts_with('}') {
			cur_fn = ''
			continue
		}
		if cur_fn.len > 0 && cur_fn !in skip_fns && cur_fn in prod_calls {
			mut code := line
			if cc := code.index('//') {
				code = code[..cc]
			}
			for i := 0; i < code.len; i++ {
				if code[i] == `.` && i + 1 < code.len && code[i + 1] >= `a` && code[i + 1] <= `z` {
					mut fe := i + 2
					for fe < code.len && corpus.is_ident_char(code[fe]) {
						fe++
					}
					mut q := fe
					for q < code.len && is_space(code[q]) {
						q++
					}
					is_assign := q < code.len && code[q] == `=`
						&& (q + 1 >= code.len || code[q + 1] != `=`)
					if !is_assign {
						helper_reads[code[i + 1..fe]] = true
					}
				}
			}
		}
	}
	return fields, helper_reads
}

fn run_zero_unwired(repo_root string, report_only bool, json_out bool) int {
	clean_root := repo_root.trim_right('/')
	header_file := '${clean_root}/kernels/include/es_kernels.h'
	header_dir := '${clean_root}/kernels/include/es_kernels'
	cfg_file := '${clean_root}/src/config/runtime_config.v'
	cuda_dir := '${clean_root}/kernels/cuda'
	src_dir := '${clean_root}/src'

	for req in [cfg_file, cuda_dir, src_dir] {
		if !os.exists(req) {
			eprintln('FATAL: required path missing: ${req}')
			return 2
		}
	}
	if !os.is_file(header_file) && !os.is_dir(header_dir) {
		eprintln('FATAL: required header path missing: ${header_dir} (or ${header_file})')
		return 2
	}

	all_src := corpus.walk_corpus(src_dir, corpus.default_skip_dirs())
	mut prod_v_files := []string{cap: 512}
	mut mod_has_test := map[string]bool{}
	mut mod_has_prod := map[string]bool{}
	src_prefix := src_dir + '/'
	for f in all_src {
		if !f.ends_with('.v') {
			continue
		}
		rel := if f.starts_with(src_prefix) { f[src_prefix.len..] } else { f }
		rel_dir := if idx := rel.last_index('/') { rel[..idx] } else { '' }
		if f.ends_with('_test.v') {
			if rel_dir.len > 0 {
				mod_has_test[rel_dir] = true
			}
		} else {
			prod_v_files << f
			if rel_dir.len > 0 {
				mod_has_prod[rel_dir] = true
			}
		}
	}

	// Single-pass parallel mmap scan of all production src/**/*.v
	mut worker_facts := corpus.parallel_map[RepoScanFacts](prod_v_files, fn [src_prefix] (chunk []string) RepoScanFacts {
		mut f := RepoScanFacts{}
		for path in chunk {
			scan_single_v_file_facts(path, src_prefix, mut f)
		}
		return f
	})
	// Also scan tools/es_cli/*.v and tools/conformance/*.v as live production callers.
	for tool_name in ['es_cli', 'conformance'] {
		tool_dir := '${clean_root}/tools/${tool_name}'
		if !os.is_dir(tool_dir) {
			continue
		}
		mut tool_files := []string{}
		for f in corpus.walk_corpus(tool_dir, corpus.default_skip_dirs()) {
			if f.ends_with('.v') && !f.ends_with('_test.v') {
				tool_files << f
			}
		}
		if tool_files.len > 0 {
			tool_prefix := tool_dir + '/'
			mod_tag := tool_name
			caller_facts := corpus.parallel_map[RepoScanFacts](tool_files, fn [tool_prefix, mod_tag] (chunk []string) RepoScanFacts {
				mut f := RepoScanFacts{}
				for path in chunk {
					scan_single_v_file_facts_as_caller(path, tool_prefix, mod_tag, mut f)
				}
				return f
			})
			for cf in caller_facts {
				worker_facts << cf
			}
		}
	}

	mut g := RepoScanFacts{}
	for wf in worker_facts {
		for k, _ in wf.mod_imports {
			g.mod_imports[k] = true
		}
		for k, v in wf.import_alias {
			g.import_alias[k] = v
		}
		for k, v in wf.short_import_alias {
			if k !in g.short_import_alias {
				g.short_import_alias[k] = v
			} else if g.short_import_alias[k] != v {
				g.short_import_alias[k] = '__AMBIG__'
			}
		}
		for ta in wf.type_aliases {
			g.type_aliases << ta
		}
		for iface in wf.ifaces {
			g.ifaces << iface
		}
		for k, v in wf.struct_field_type {
			if k !in g.struct_field_type {
				g.struct_field_type[k] = v
			} else if g.struct_field_type[k] != v {
				g.struct_field_type[k] = '__AMBIG__'
			}
		}
		for d in wf.defs {
			g.defs << d
		}
		for k, _ in wf.recv_has_m {
			g.recv_has_m[k] = true
		}
		for k, v in wf.fn_ret {
			g.fn_ret[k] = v
		}
		for k, v in wf.var_type {
			g.var_type[k] = v
		}
		for k, v in wf.var_ret_call {
			g.var_ret_call[k] = v
		}
		for k, v in wf.var_alias {
			g.var_alias[k] = v
		}
		for mc in wf.mcalls {
			g.mcalls << mc
		}
		for fc in wf.fcalls {
			g.fcalls << fc
		}
		for k, _ in wf.mod_refs {
			g.mod_refs[k] = true
		}
		for tok, mods in wf.struct_ref_mods {
			mut dst := g.struct_ref_mods[tok] or { []string{} }
			for m in mods {
				if m !in dst {
					dst << m
				}
			}
			g.struct_ref_mods[tok] = dst
		}
		for qr in wf.mod_qual_refs {
			g.mod_qual_refs << qr
		}
		for k, _ in wf.prod_calls {
			g.prod_calls[k] = true
		}
		for k, _ in wf.direct_c_es {
			g.direct_c_es[k] = true
		}
		for k, _ in wf.cfg_reads {
			g.cfg_reads[k] = true
		}
		for h in wf.fork_hits {
			g.fork_hits << h
		}
		for h in wf.empty_disp {
			g.empty_disp << h
		}
		for h in wf.kv_puts {
			g.kv_puts << h
		}
		if wf.kv_gets {
			g.kv_gets = true
		}
	}
	prod_calls := g.prod_calls
	prod_direct_c_es := g.direct_c_es
	cfg_src_reads := g.cfg_reads
	fork_hits := g.fork_hits
	empty_disp := g.empty_disp
	kv_puts := g.kv_puts
	kv_gets := g.kv_gets

	// 1. FFI pub fn wrappers
	ffi_fns, es_to_ffi := scan_ffi_files(src_dir)
	mut ffi_live := map[string]bool{}
	mut ffi_unwired := []FfiFnEntry{}
	for ff in ffi_fns {
		if ff.name in prod_calls {
			ffi_live[ff.name] = true
		} else {
			ffi_unwired << ff
		}
	}

	// 2. CUDA es_* exports
	cuda_exports := extract_cuda_exports_from_headers(header_file)
	cu_internal_calls, managed_hits := scan_cu_internal_and_managed(cuda_dir)
	mut cuda_unwired := []string{}
	for sym in cuda_exports {
		mut wired := sym in prod_direct_c_es || sym in cu_internal_calls
		if !wired && sym in es_to_ffi {
			for fn_name in es_to_ffi[sym] {
				if fn_name in ffi_live {
					wired = true
					break
				}
			}
		}
		if !wired {
			cuda_unwired << sym
		}
	}

	// 3. RuntimeConfig fields
	cfg_fields, cfg_helper_reads := scan_runtime_config(cfg_file, prod_calls)
	mut cfg_unwired := []string{}
	for fld in cfg_fields {
		if fld !in cfg_helper_reads && fld !in cfg_src_reads {
			cfg_unwired << fld
		}
	}

	// 4. Model entrypoints
	model_eps := extract_model_entrypoints_fast(src_dir)
	mut model_unwired := []FfiFnEntry{}
	for ep in model_eps {
		if ep.name !in prod_calls {
			model_unwired << ep
		}
	}

	// 5. Whole-repo pub fn zero-unwired compliance + watchdogs (hard 0, no ratchet baseline)
	repo_unwired := resolve_repo_pub_fn_unwired(&g)
	mut mod_counts := map[string]int{}
	for row in repo_unwired {
		if t := row.index('\t') {
			m := row[..t]
			mod_counts[m] = mod_counts[m] + 1
		}
	}

	mut watchdogs := []string{}
	if fork_hits.len > 0 {
		watchdogs << 'raw C.fork() in production src/: ${fork_hits.join(', ')}'
	}
	if managed_hits.len > 0 {
		watchdogs << 'cudaMallocManaged found in kernels/cuda/: ${managed_hits.join(', ')}'
	}
	if empty_disp.len > 0 {
		watchdogs << 'empty-struct no-op dispatcher call in production src/: ${empty_disp.join(', ')}'
	}
	if kv_puts.len > 0 && !kv_gets {
		watchdogs << 'HostKvStreamPool.put_page called without get_page* reader in production src/'
	}
	l2_hint := '${cuda_dir}/common/es_l2_hint.cuh'
	if os.is_file(l2_hint) {
		txt := os.read_file(l2_hint) or { '' }
		if !txt.contains('__CUDA_ARCH__') {
			watchdogs << 'ISA guard missing __CUDA_ARCH__ in ${l2_hint}'
		}
	}
	// Check all src/ modules and nested subpackages: zero-unwired (hard 0) and test coverage
	mut unwired_mods := mod_counts.keys()
	unwired_mods.sort()
	for m in unwired_mods {
		if m == '__root__' {
			continue
		}
		cur_cnt := mod_counts[m]
		if cur_cnt > 0 {
			watchdogs << 'module src/${m} unwired pub fn=${cur_cnt} (must be 0)'
		}
	}
	mut prod_mods := mod_has_prod.keys()
	prod_mods.sort()
	for m in prod_mods {
		if m !in mod_has_test {
			watchdogs << 'module src/${m} has 0 *_test.v files'
		}
	}

	total_unwired := cuda_unwired.len + ffi_unwired.len + cfg_unwired.len + model_unwired.len
	if json_out {
		println('{"cuda_unwired":${cuda_unwired.len},"cuda_total":${cuda_exports.len},"ffi_unwired":${ffi_unwired.len},"ffi_total":${ffi_fns.len},"cfg_unwired":${cfg_unwired.len},"cfg_total":${cfg_fields.len},"model_unwired":${model_unwired.len},"model_total":${model_eps.len},"repo_unwired":${repo_unwired.len},"watchdog_fails":${watchdogs.len},"total_unwired":${total_unwired}}')
	} else {
		println('=== zero-unwired ===')
		println('Repo: ${clean_root}')
		println('CUDA es_* exports (kernels/include/es_kernels/*.h): ${cuda_unwired.len} unwired / ${cuda_exports.len} total')
		println('FFI pub fn wrappers (src/cuda/ffi*.v):            ${ffi_unwired.len} unwired / ${ffi_fns.len} total')
		println('RuntimeConfig fields (src/config/runtime_config): ${cfg_unwired.len} unwired / ${cfg_fields.len} total')
		println('Model entrypoints (src/model/*.v):                ${model_unwired.len} unwired / ${model_eps.len} total')
		println('Whole-repo pub fn ratchet (all src/* modules):    ${repo_unwired.len} unwired (ratchet enforced)')
		println('Static watchdogs (no-fork/no-managed/ISA/gates):  ${watchdogs.len} failures')
		println('TOTAL UNWIRED: ${total_unwired}')
		for w in watchdogs {
			println('  [FAIL] ${w}')
		}
		for s in cuda_unwired {
			println('  [UNWIRED CUDA] ${s}')
		}
		for ff in ffi_unwired {
			println('  [UNWIRED FFI] ${ff.name}\t${ff.loc}')
		}
		for cf in cfg_unwired {
			println('  [UNWIRED CFG] ${cf}')
		}
		for ep in model_unwired {
			println('  [UNWIRED MODEL] ${ep.name}\t${ep.loc}')
		}
		if report_only {
			for row in repo_unwired {
				parts := row.split('\t')
				if parts.len >= 3 {
					println('  [UNWIRED REPO] ${parts[0]} ${parts[1]} ${parts[2]}')
				} else {
					println('  [UNWIRED REPO] ${row}')
				}
			}
		}
	}

	if report_only {
		return 0
	}
	if total_unwired > 0 || watchdogs.len > 0 {
		if !json_out {
			eprintln('VERDICT: RED (${total_unwired} unwired items, ${watchdogs.len} watchdog failures)')
		}
		return 1
	}
	if !json_out {
		println('VERDICT: GREEN (0 unwired items, 0 watchdog failures)')
	}
	return 0
}
