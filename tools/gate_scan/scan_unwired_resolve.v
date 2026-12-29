module main

import corpus
import os

fn extract_model_entrypoints_fast(src_dir string) []FfiFnEntry {
	model_dir := '${src_dir}/model'
	if !os.is_dir(model_dir) {
		return []FfiFnEntry{}
	}
	files := corpus.walk_corpus(model_dir, corpus.default_skip_dirs())
	mut out := []FfiFnEntry{}
	prefixes := ['propose_', 'append_', 'capture_', 'forward_', 'verify_']
	for f in files {
		if !f.ends_with('.v') || f.ends_with('_test.v') {
			continue
		}
		mut mf := corpus.open_mapped_file(f) or { continue }
		content := mf.bytes().bytestr()
		mf.close()
		mut lno := 0
		for line in content.split_into_lines() {
			lno++
			is_qwen := line.starts_with('pub fn (mut m Qwen4ExpModel) ')
			is_dflash := line.starts_with('pub fn (mut d DFlashDrafter) ')
			if !is_qwen && !is_dflash {
				continue
			}
			rp := line.index(')') or { continue }
			rest := line[rp + 1..].trim_left(' \t')
			mut id_e := 0
			for id_e < rest.len && corpus.is_ident_char(rest[id_e]) {
				id_e++
			}
			fn_name := rest[..id_e]
			if is_dflash && fn_name.starts_with('verify_') {
				continue
			}
			mut matched := false
			for p in prefixes {
				if fn_name.starts_with(p) {
					matched = true
					break
				}
			}
			if matched {
				out << FfiFnEntry{
					name: fn_name
					loc:  '${f}:${lno}'
				}
			}
		}
	}
	return out
}

fn scan_cu_internal_and_managed(cuda_dir string) (map[string]bool, []string) {
	all_cu := corpus.walk_corpus(cuda_dir, corpus.default_skip_dirs())
	mut cu_files := []string{cap: 256}
	for f in all_cu {
		if f.ends_with('.cu') || f.ends_with('.cuh') {
			cu_files << f
		}
	}
	outs := corpus.parallel_map[CuInternalWorkerOut](cu_files, fn (chunk []string) CuInternalWorkerOut {
		mut out := CuInternalWorkerOut{}
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			stripped := strip_to_code_bytes(mf.bytes(), .lang_c)
			mf.close()
			mut i := 0
			n := stripped.len
			for i < n {
				if is_ident_start(stripped[i]) {
					s := i
					i++
					for i < n && corpus.is_ident_char(stripped[i]) {
						i++
					}
					tok := unsafe { tos(&stripped[s], i - s) }
					if tok == 'cudaMallocManaged' {
						mut q := i
						for q < n && (is_space(stripped[q]) || stripped[q] == `\n`) {
							q++
						}
						if q < n && stripped[q] == `(` {
							out.managed_hits << f
						}
					}
				} else {
					i++
				}
			}
			mut pos := 0
			for pos < n {
				mut lend := pos
				for lend < n && stripped[lend] != `\n` {
					lend++
				}
				lstr := stripped[pos..lend].bytestr().trim_space()
				pos = lend + 1
				if lstr.len == 0 || lstr.starts_with('extern ') || lstr.starts_with('es_status_t ')
					|| lstr.starts_with('void es_') || lstr.starts_with('int es_')
					|| lstr.starts_with('static ') || lstr.starts_with('inline ') {
					continue
				}
				if lstr.contains('es_') {
					mut dummy := []string{}
					extract_es_calls_in_slice(lstr.bytes(), mut out.es_calls, mut dummy)
				}
			}
		}
		return out
	})
	mut es_calls := map[string]bool{}
	mut managed := []string{}
	for o in outs {
		for k, _ in o.es_calls {
			es_calls[k] = true
		}
		for m in o.managed_hits {
			managed << m
		}
	}
	return es_calls, managed
}

fn resolve_mod_token(g &RepoScanFacts, caller_mod string, tok string) string {
	if al := g.import_alias['${caller_mod}${sep_ch}${tok}'] {
		return al
	}
	if sa := g.short_import_alias['${caller_mod}${sep_ch}${tok}'] {
		if sa != '__AMBIG__' {
			return sa
		}
	}
	return tok.replace('.', '/')
}

fn resolve_ret_call_type(g &RepoScanFacts, mod_name string, rhs string) string {
	if d := rhs.index('.') {
		cmod := rhs[..d]
		cfn := rhs[d + 1..]
		if rt := g.fn_ret['${cmod}${sep_ch}${cfn}'] {
			return rt
		}
		rmod := resolve_mod_token(g, mod_name, cmod)
		if rmod.len > 0 {
			if rt := g.fn_ret['${rmod}${sep_ch}${cfn}'] {
				return rt
			}
		}
	} else {
		if rt := g.fn_ret['${mod_name}${sep_ch}${rhs}'] {
			return rt
		}
	}
	return ''
}

fn resolve_var_type(g &RepoScanFacts, mod_name string, fn_name string, vname string, rdepth int) string {
	if rdepth > 10 || vname.len == 0 {
		return ''
	}
	key := '${mod_name}${sep_ch}${fn_name}${sep_ch}${vname}'
	if t := g.var_type[key] {
		return t
	}
	if rhs := g.var_ret_call[key] {
		rt := resolve_ret_call_type(g, mod_name, rhs)
		if rt.len > 0 {
			return rt
		}
	}
	if al_chain := g.var_alias[key] {
		return resolve_chain_type(g, mod_name, fn_name, al_chain, rdepth + 1)
	}
	return ''
}

fn resolve_chain_type(g &RepoScanFacts, mod_name string, fn_name string, chain string, rdepth int) string {
	if rdepth > 10 || chain.len == 0 {
		return ''
	}
	parts := chain.split('.')
	if parts.len == 0 {
		return ''
	}
	mut cur_t := resolve_var_type(g, mod_name, fn_name, parts[0], rdepth + 1)
	if cur_t.len == 0 {
		return ''
	}
	for i := 1; i < parts.len; i++ {
		ft := g.struct_field_type['${cur_t}${sep_ch}${parts[i]}'] or { return '' }
		cur_t = ft
	}
	return cur_t
}

fn mod_is_imported(mod_imports map[string]bool, caller_mod string, target_mod string) bool {
	if '${caller_mod}${sep_ch}${target_mod}' in mod_imports {
		return true
	}
	if target_mod.contains('/') {
		target_dot := target_mod.replace('/', '.')
		if '${caller_mod}${sep_ch}${target_dot}' in mod_imports {
			return true
		}
	}
	return false
}

fn resolve_repo_pub_fn_unwired(g &RepoScanFacts) []string {
	mut free_mod_hit := map[string]bool{}
	mut free_fn_mods := map[string][]string{}
	for fc in g.fcalls {
		free_mod_hit['${fc.mod_name}${sep_ch}${fc.fn_name}'] = true
		free_fn_mods[fc.fn_name] << fc.mod_name
	}

	// Build resolved pub type alias graph: (alias_mod, alias_name) -> (target_mod, target_type)
	// and reverse facade map: (target_mod, target_type) -> []alias_mod (transitive, bounded).
	mut alias_targets := map[string]string{}
	mut rev_facades := map[string][]string{}
	for ta in g.type_aliases {
		if !ta.is_pub {
			continue
		}
		tmod := resolve_mod_token(g, ta.alias_mod, ta.target_mod)
		tkey := '${tmod}${sep_ch}${ta.target_type}'
		akey := '${ta.alias_mod}${sep_ch}${ta.alias_name}'
		alias_targets[akey] = tkey
		rev_facades[tkey] << ta.alias_mod
	}
	// Expand transitive type re-exports (e.g. facade_A -> facade_B -> impl).
	mut facade_mods_for := map[string][]string{}
	for tkey, mods in rev_facades {
		mut queue := mods.clone()
		mut seen := map[string]bool{}
		for m in queue {
			seen[m] = true
		}
		mut qi := 0
		for qi < queue.len && qi < 32 {
			cur_m := queue[qi]
			qi++
			// Check if any pub type alias re-exports (cur_m, any alias pointing to tkey).
			for ta in g.type_aliases {
				if !ta.is_pub || ta.alias_mod in seen {
					continue
				}
				rmod := resolve_mod_token(g, ta.alias_mod, ta.target_mod)
				if rmod != cur_m {
					continue
				}
				if alias_targets['${cur_m}${sep_ch}${ta.target_type}'] or { '' } == tkey {
					seen[ta.alias_mod] = true
					queue << ta.alias_mod
				}
			}
		}
		facade_mods_for[tkey] = queue
	}

	mut typed_m_hit := map[string]bool{}
	mut typed_m_mod_hit := map[string]bool{}
	mut untyped_m_mod_hit := map[string]bool{}
	mut untyped_m_qual_hit := map[string]bool{}
	mut untyped_m_fn_mods := map[string][]string{}
	for mc in g.mcalls {
		mut qt := mc.qtype
		if qt.len == 0 && mc.qret.len > 0 {
			qt = resolve_ret_call_type(g, mc.mod_name, mc.qret)
		}
		if qt.len == 0 && mc.qalias.len > 0 {
			qt = resolve_chain_type(g, mc.mod_name, mc.cur_fn, mc.qalias, 0)
			if qt == '__AMBIG__' {
				qt = ''
			}
		}
		if qt.len == 0 && mc.chain.len > 0 {
			qt = resolve_chain_type(g, mc.mod_name, mc.cur_fn, mc.chain, 0)
			if qt == '__AMBIG__' {
				qt = ''
			}
		}
		if qt.len > 0 {
			typed_m_hit['${qt}${sep_ch}${mc.fn_name}'] = true
			typed_m_mod_hit['${mc.mod_name}${sep_ch}${qt}${sep_ch}${mc.fn_name}'] = true
			// Also resolve renamed pub type aliases imported into mc.mod_name.
			for ta in g.type_aliases {
				if ta.alias_name == qt && ta.target_type != qt
					&& (ta.alias_mod == mc.mod_name
						|| (ta.is_pub && mod_is_imported(g.mod_imports, mc.mod_name, ta.alias_mod))) {
					typed_m_hit['${ta.target_type}${sep_ch}${mc.fn_name}'] = true
				}
			}
		} else {
			untyped_m_mod_hit['${mc.mod_name}${sep_ch}${mc.fn_name}'] = true
			if mc.qual.len > 0 {
				untyped_m_qual_hit['${mc.mod_name}${sep_ch}${mc.qual}${sep_ch}${mc.fn_name}'] = true
			}
			untyped_m_fn_mods[mc.fn_name] << mc.mod_name
		}
	}

	mut qual_ref_hit := map[string]bool{}
	for qr in g.mod_qual_refs {
		rmod := resolve_mod_token(g, qr.mod_name, qr.qual)
		if rmod.len > 0 && mod_is_imported(g.mod_imports, qr.mod_name, rmod) {
			qual_ref_hit['${rmod}${sep_ch}${qr.fn_name}'] = true
		}
		if qr.chain != qr.qual {
			rmod2 := resolve_mod_token(g, qr.mod_name, qr.chain)
			if rmod2.len > 0 && mod_is_imported(g.mod_imports, qr.mod_name, rmod2) {
				qual_ref_hit['${rmod2}${sep_ch}${qr.fn_name}'] = true
			}
		}
	}

	mut iface_has_m := map[string]bool{}
	mut iface_has_live_call := map[string]bool{}
	for iface in g.ifaces {
		mut any_live := false
		for m in iface.methods {
			iface_has_m['${iface.key}${sep_ch}${m}'] = true
			if !any_live {
				if '${iface.name}${sep_ch}${m}' in typed_m_hit
					|| '${iface.mod_name}${sep_ch}${m}' in untyped_m_mod_hit {
					any_live = true
				} else if iface.is_pub && m in untyped_m_fn_mods {
					for cm in untyped_m_fn_mods[m] {
						if mod_is_imported(g.mod_imports, cm, iface.mod_name) {
							any_live = true
							break
						}
					}
				}
			}
		}
		if any_live {
			iface_has_live_call[iface.key] = true
		}
	}

	mut results := []string{}
	mut seen_res := map[string]bool{}
	for d in g.defs {
		mut live := false
		if d.recv_type.len > 0 {
			if '${d.mod_name}${sep_ch}${d.recv_type}${sep_ch}${d.fn_name}' in typed_m_mod_hit {
				live = true
			} else if d.is_pub && '${d.recv_type}${sep_ch}${d.fn_name}' in typed_m_hit {
				live = true
			} else if '${d.mod_name}${sep_ch}${d.fn_name}' in untyped_m_mod_hit {
				live = true
			} else if d.is_pub && d.fn_name in untyped_m_fn_mods {
				fac_mods := facade_mods_for['${d.mod_name}${sep_ch}${d.recv_type}'] or { []string{} }
				for cm in untyped_m_fn_mods[d.fn_name] {
					if cm != d.mod_name && mod_is_imported(g.mod_imports, cm, d.mod_name) {
						live = true
						break
					}
					for fm in fac_mods {
						if cm == fm || mod_is_imported(g.mod_imports, cm, fm) {
							live = true
							break
						}
					}
					if live {
						break
					}
				}
			}
			if !live && '${d.mod_name}${sep_ch}${d.fn_name}' in g.mod_refs {
				live = true
			}
			if !live {
				for iface in g.ifaces {
					if '${iface.key}${sep_ch}${d.fn_name}' !in iface_has_m {
						continue
					}
					if d.mod_name != iface.mod_name
						&& (!iface.is_pub || !mod_is_imported(g.mod_imports, d.mod_name, iface.mod_name)) {
						continue
					}
					if iface.methods.len == 0 {
						continue
					}
					mut sat := true
					for im in iface.methods {
						if '${d.mod_name}${sep_ch}${d.recv_type}${sep_ch}${im}' !in g.recv_has_m {
							sat = false
							break
						}
					}
					if !sat {
						continue
					}
					if '${iface.name}${sep_ch}${d.fn_name}' in typed_m_hit
						|| '${iface.mod_name}${sep_ch}${d.fn_name}' in untyped_m_mod_hit {
						live = true
						break
					}
					if iface.is_pub && d.fn_name in untyped_m_fn_mods {
						for cm in untyped_m_fn_mods[d.fn_name] {
							if mod_is_imported(g.mod_imports, cm, iface.mod_name) {
								live = true
								break
							}
						}
						if live {
							break
						}
					}
					// In V, a referenced concrete struct satisfying a live interface must implement
					// all required methods of that interface even when callers only invoke a subset.
					if iface_has_live_call[iface.key] or { false } {
						if ref_mods := g.struct_ref_mods[d.recv_type] {
							for rm in ref_mods {
								if rm == d.mod_name
									|| mod_is_imported(g.mod_imports, rm, d.mod_name) {
									live = true
									break
								}
							}
							if live {
								break
							}
						}
					}
				}
			}
		} else {
			if '${d.mod_name}${sep_ch}${d.fn_name}' in free_mod_hit
				|| '${d.mod_name}${sep_ch}${d.fn_name}' in untyped_m_qual_hit
				|| '${d.mod_name}${sep_ch}${d.fn_name}' in g.mod_refs
				|| '${d.mod_name}${sep_ch}${d.fn_name}' in qual_ref_hit {
				live = true
			} else if d.is_pub {
				if d.fn_name in free_fn_mods {
					for cm in free_fn_mods[d.fn_name] {
						if mod_is_imported(g.mod_imports, cm, d.mod_name) {
							live = true
							break
						}
					}
				}
				if !live && d.fn_name in untyped_m_fn_mods {
					for cm in untyped_m_fn_mods[d.fn_name] {
						if mod_is_imported(g.mod_imports, cm, d.mod_name)
							|| '${cm}${sep_ch}${d.mod_name}${sep_ch}${d.fn_name}' in untyped_m_qual_hit {
							live = true
							break
						}
					}
				}
			}
		}
		if !live {
			entry := '${d.mod_name}\t${d.fn_name}\t${d.loc}'
			if entry !in seen_res {
				seen_res[entry] = true
				results << entry
			}
		}
	}
	results.sort()
	return results
}
