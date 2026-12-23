module main

import os

fn extract_model_entrypoints_fast(src_dir string) []FfiFnEntry {
	model_dir := '${src_dir}/model'
	if !os.is_dir(model_dir) {
		return []FfiFnEntry{}
	}
	files := walk_corpus(model_dir, default_skip_dirs())
	mut out := []FfiFnEntry{}
	prefixes := ['propose_', 'append_', 'capture_', 'forward_', 'verify_']
	for f in files {
		if !f.ends_with('.v') || f.ends_with('_test.v') {
			continue
		}
		mut mf := open_mapped_file(f) or { continue }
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
			for id_e < rest.len && is_ident_char(rest[id_e]) {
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
	all_cu := walk_corpus(cuda_dir, default_skip_dirs())
	mut cu_files := []string{cap: 256}
	for f in all_cu {
		if f.ends_with('.cu') || f.ends_with('.cuh') {
			cu_files << f
		}
	}
	outs := parallel_map[CuInternalWorkerOut](cu_files, fn (chunk []string) CuInternalWorkerOut {
		mut out := CuInternalWorkerOut{}
		for f in chunk {
			mut mf := open_mapped_file(f) or { continue }
			stripped := strip_to_code_bytes(mf.bytes(), .lang_c)
			mf.close()
			mut i := 0
			n := stripped.len
			for i < n {
				if is_ident_start(stripped[i]) {
					s := i
					i++
					for i < n && is_ident_char(stripped[i]) {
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

fn resolve_var_type(g &RepoScanFacts, mod_name string, fn_name string, vname string, rdepth int) string {
	if rdepth > 6 || vname.len == 0 {
		return ''
	}
	key := '${mod_name}${sep_ch}${fn_name}${sep_ch}${vname}'
	if t := g.var_type[key] {
		return t
	}
	if rhs := g.var_ret_call[key] {
		if d := rhs.index('.') {
			cmod := rhs[..d]
			cfn := rhs[d + 1..]
			if rt := g.fn_ret['${cmod}${sep_ch}${cfn}'] {
				return rt
			}
			if al := g.import_alias['${mod_name}${sep_ch}${cmod}'] {
				if rt := g.fn_ret['${al}${sep_ch}${cfn}'] {
					return rt
				}
			}
		} else {
			if rt := g.fn_ret['${mod_name}${sep_ch}${rhs}'] {
				return rt
			}
		}
	}
	if al_chain := g.var_alias[key] {
		return resolve_chain_type(g, mod_name, fn_name, al_chain, rdepth + 1)
	}
	return ''
}

fn resolve_chain_type(g &RepoScanFacts, mod_name string, fn_name string, chain string, rdepth int) string {
	if rdepth > 6 || chain.len == 0 {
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

fn resolve_repo_pub_fn_unwired(g &RepoScanFacts) []string {
	mut free_mod_hit := map[string]bool{}
	mut free_fn_mods := map[string][]string{}
	for fc in g.fcalls {
		free_mod_hit['${fc.mod_name}${sep_ch}${fc.fn_name}'] = true
		free_fn_mods[fc.fn_name] << fc.mod_name
	}

	mut typed_m_hit := map[string]bool{}
	mut typed_m_mod_hit := map[string]bool{}
	mut untyped_m_mod_hit := map[string]bool{}
	mut untyped_m_qual_hit := map[string]bool{}
	mut untyped_m_fn_mods := map[string][]string{}
	for mc in g.mcalls {
		mut qt := mc.qtype
		if qt.len == 0 && mc.chain.len > 0 {
			qt = resolve_chain_type(g, mc.mod_name, mc.cur_fn, mc.chain, 0)
			if qt == '__AMBIG__' {
				qt = ''
			}
		}
		if qt.len > 0 {
			typed_m_hit['${qt}${sep_ch}${mc.fn_name}'] = true
			typed_m_mod_hit['${mc.mod_name}${sep_ch}${qt}${sep_ch}${mc.fn_name}'] = true
		} else {
			untyped_m_mod_hit['${mc.mod_name}${sep_ch}${mc.fn_name}'] = true
			if mc.qual.len > 0 {
				untyped_m_qual_hit['${mc.mod_name}${sep_ch}${mc.qual}${sep_ch}${mc.fn_name}'] = true
			}
			untyped_m_fn_mods[mc.fn_name] << mc.mod_name
		}
	}

	mut iface_has_m := map[string]bool{}
	for iface in g.ifaces {
		for m in iface.methods {
			iface_has_m['${iface.key}${sep_ch}${m}'] = true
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
				for cm in untyped_m_fn_mods[d.fn_name] {
					if cm != d.mod_name && '${cm}${sep_ch}${d.mod_name}' in g.mod_imports {
						live = true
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
						&& (!iface.is_pub || '${d.mod_name}${sep_ch}${iface.mod_name}' !in g.mod_imports) {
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
							if '${cm}${sep_ch}${iface.mod_name}' in g.mod_imports {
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
		} else {
			if '${d.mod_name}${sep_ch}${d.fn_name}' in free_mod_hit
				|| '${d.mod_name}${sep_ch}${d.fn_name}' in untyped_m_qual_hit
				|| '${d.mod_name}${sep_ch}${d.fn_name}' in g.mod_refs {
				live = true
			} else if d.is_pub {
				if d.fn_name in free_fn_mods {
					for cm in free_fn_mods[d.fn_name] {
						if '${cm}${sep_ch}${d.mod_name}' in g.mod_imports {
							live = true
							break
						}
					}
				}
				if !live && d.fn_name in untyped_m_fn_mods {
					for cm in untyped_m_fn_mods[d.fn_name] {
						if '${cm}${sep_ch}${d.mod_name}' in g.mod_imports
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
