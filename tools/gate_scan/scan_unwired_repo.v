module main

import corpus
struct UnwiredDef {
	fn_name   string
	mod_name  string
	recv_type string
	is_pub    bool
	loc       string
}

struct UnwiredMCall {
	mod_name string
	fn_name  string
	qual     string
	chain    string
	cur_fn   string
	qtype    string
	qret     string
	qalias   string
}

struct LocalVarScope {
	depth    int
	name     string
	vtype    string
	ret_call string
	alias    string
}

struct UnwiredFCall {
	mod_name string
	fn_name  string
}

struct UnwiredIface {
	key      string
	mod_name string
	name     string
	is_pub   bool
mut:
	methods  []string
}

struct TypeAliasEntry {
	alias_mod   string
	alias_name  string
	target_mod  string
	target_type string
	is_pub      bool
}

struct RepoScanFacts {
pub mut:
	mod_imports        map[string]bool
	import_alias       map[string]string
	short_import_alias map[string]string
	type_aliases       []TypeAliasEntry
	ifaces             []UnwiredIface
	struct_field_type map[string]string
	defs              []UnwiredDef
	recv_has_m        map[string]bool
	fn_ret            map[string]string
	var_type          map[string]string
	var_ret_call      map[string]string
	var_alias         map[string]string
	mcalls            []UnwiredMCall
	fcalls            []UnwiredFCall
	mod_refs          map[string]bool
	struct_ref_mods   map[string][]string
	mod_qual_refs     []UnwiredMCall
	// Combined prod_src facts collected in the same single mmap + strip pass:
	prod_calls        map[string]bool
	direct_c_es       map[string]bool
	cfg_reads         map[string]bool
	fork_hits         []string
	empty_disp        []string
	kv_puts           []string
	kv_gets           bool
}

const sep_ch = '\x1f'

fn is_upper_ident(s string) bool {
	if s.len == 0 || !(s[0] >= `A` && s[0] <= `Z`) {
		return false
	}
	for i := 1; i < s.len; i++ {
		if !corpus.is_ident_char(s[i]) {
			return false
		}
	}
	return true
}

fn is_lower_ident(s string) bool {
	if s.len == 0 || !((s[0] >= `a` && s[0] <= `z`) || s[0] == `_`) {
		return false
	}
	for i := 1; i < s.len; i++ {
		if !corpus.is_ident_char(s[i]) {
			return false
		}
	}
	return true
}

fn strip_type_prefix(t string) string {
	mut s := t
	for s.starts_with('&') || s.starts_with('*') || s.starts_with('?') {
		s = s[1..]
	}
	if idx := s.last_index('.') {
		s = s[idx + 1..]
	}
	return s
}

fn record_typed_var(mut f RepoScanFacts, mod_name string, fn_name string, vname string, tname string) {
	t := strip_type_prefix(tname)
	if vname.len > 0 && is_upper_ident(t) {
		f.var_type['${mod_name}${sep_ch}${fn_name}${sep_ch}${vname}'] = t
	}
}

fn record_fn_ret(mut f RepoScanFacts, mod_name string, fname string, line string) {
	mut tail := line
	if idx := tail.index('{') {
		tail = tail[..idx]
	}
	tail = tail.trim_space()
	rp := tail.last_index(')') or { return }
	mut ret := tail[rp + 1..].trim_space()
	for ret.starts_with('!') {
		ret = ret[1..].trim_space()
	}
	if ret.len == 0 || ret.starts_with('(') || ret.starts_with('[]') {
		return
	}
	ret = strip_type_prefix(ret)
	sp := ret.index_any(' \t')
	if sp >= 0 {
		ret = ret[..sp]
	}
	if fname.len > 0 && is_upper_ident(ret) {
		f.fn_ret['${mod_name}${sep_ch}${fname}'] = ret
	}
}

fn scan_single_v_file_facts(path string, src_prefix string, mut f RepoScanFacts) {
	mut mf := corpus.open_mapped_file(path) or { return }
	data := mf.bytes()
	stripped := strip_to_code_bytes(data, .lang_v)
	mf.close()
	scan_v_bytes_facts(path, stripped, src_prefix, mut f)
}

fn scan_single_v_file_facts_as_caller(path string, mod_prefix string, mod_name string, mut f RepoScanFacts) {
	mut mf := corpus.open_mapped_file(path) or { return }
	data := mf.bytes()
	stripped := strip_to_code_bytes(data, .lang_v)
	mf.close()
	scan_v_bytes_facts_ex(path, stripped, mod_prefix, mod_name, true, mut f)
}

fn scan_v_bytes_facts(path string, stripped []u8, src_prefix string, mut f RepoScanFacts) {
	scan_v_bytes_facts_ex(path, stripped, src_prefix, '', false, mut f)
}

fn scan_v_bytes_facts_ex(path string, stripped []u8, src_prefix string, mod_override string, skip_defs bool, mut f RepoScanFacts) {
	rel := if path.starts_with(src_prefix) { path[src_prefix.len..] } else { path }
	cur_mod := if mod_override.len > 0 {
		mod_override
	} else if idx := rel.last_index('/') {
		rel[..idx]
	} else {
		'__root__'
	}
	is_cuda_dir := rel.starts_with('cuda/')
	is_cfg_excluded := rel.ends_with('/runtime_config.v') || rel == 'runtime_config.v'
		|| rel.ends_with('/knob_descriptors.v') || rel == 'knob_descriptors.v'
	extract_calls_from_stripped(path, stripped, is_cuda_dir, is_cfg_excluded, mut f)

	mut depth := 0
	mut cur_fn := ''
	mut cur_recv := ''
	mut cur_struct := ''
	mut cur_iface_idx := -1
	mut var_scope := []LocalVarScope{}
	mut lno := 0

	mut pos := 0
	n := stripped.len
	for pos < n {
		lno++
		mut lend := pos
		for lend < n && stripped[lend] != `\n` {
			lend++
		}
		line := stripped[pos..lend].bytestr()
		pos = lend + 1
		trimmed := line.trim_space()
		if trimmed.len == 0 {
			continue
		}

		// Imports
		if trimmed.starts_with('import ') || trimmed.starts_with('import\t') {
			mut imp := trimmed[6..].trim_space()
			mut imp_alias := ''
			if as_idx := imp.index(' as ') {
				imp_alias = imp[as_idx + 4..].trim_space()
				sp := imp_alias.index_any(' \t{')
				if sp >= 0 {
					imp_alias = imp_alias[..sp]
				}
				imp = imp[..as_idx].trim_space()
			}
			if lb := imp.index('{') {
				imp = imp[..lb].trim_space()
			}
			imp_base := if d := imp.last_index('.') { imp[d + 1..] } else { imp }
			imp_path := imp.replace('.', '/')
			if imp_base.len > 0 {
				f.mod_imports['${cur_mod}${sep_ch}${imp}'] = true
				f.mod_imports['${cur_mod}${sep_ch}${imp_path}'] = true
				if imp_path.starts_with('src/') {
					f.mod_imports['${cur_mod}${sep_ch}${imp_path[4..]}'] = true
				}
				if !imp.contains('.') {
					f.mod_imports['${cur_mod}${sep_ch}${imp_base}'] = true
				}
				alias_target := if imp_path.starts_with('src/') {
					imp_path[4..]
				} else {
					imp_path
				}
				if imp_alias.len > 0 {
					f.import_alias['${cur_mod}${sep_ch}${imp_alias}'] = alias_target
				} else {
					skey := '${cur_mod}${sep_ch}${imp_base}'
					if skey !in f.short_import_alias {
						f.short_import_alias[skey] = alias_target
					} else if f.short_import_alias[skey] != alias_target {
						f.short_import_alias[skey] = '__AMBIG__'
					}
				}
			}
		}

		// Top-level interface / struct
		if depth == 0 {
			if (line.starts_with('pub interface ') || line.starts_with('interface '))
				&& line.contains('{') {
				is_pub := line.starts_with('pub ')
				mut rest := if is_pub { line[14..] } else { line[10..] }
				if lb := rest.index('{') {
					rest = rest[..lb]
				}
				iname := rest.trim_space()
				if is_upper_ident(iname) {
					cur_iface_idx = f.ifaces.len
					f.ifaces << UnwiredIface{
						key:      '${cur_mod}${sep_ch}${iname}'
						mod_name: cur_mod
						name:     iname
						is_pub:   is_pub
					}
				}
			} else if (line.starts_with('pub struct ') || line.starts_with('struct '))
				&& line.contains('{') {
				is_pub := line.starts_with('pub ')
				mut rest := if is_pub { line[11..] } else { line[7..] }
				if lb := rest.index('{') {
					rest = rest[..lb]
				}
				sname := rest.trim_space()
				if is_upper_ident(sname) {
					cur_struct = sname
				}
			} else if (line.starts_with('pub type ') || line.starts_with('type '))
				&& line.contains('=') && !line.contains('|') {
				is_pub := line.starts_with('pub ')
				rest := if is_pub { line[9..] } else { line[5..] }
				if eq := rest.index('=') {
					alias_name := rest[..eq].trim_space()
					mut rhs_t := rest[eq + 1..].trim_space()
					if is_upper_ident(alias_name) && !rhs_t.starts_with('fn ')
						&& !rhs_t.starts_with('fn(') && !rhs_t.contains(' ') {
						for rhs_t.starts_with('&') || rhs_t.starts_with('*') || rhs_t.starts_with('?') {
							rhs_t = rhs_t[1..]
						}
						if ld := rhs_t.last_index('.') {
							mod_tok := rhs_t[..ld]
							tgt_type := strip_type_prefix(rhs_t[ld + 1..])
							if is_upper_ident(tgt_type) && mod_tok.len > 0 {
								f.type_aliases << TypeAliasEntry{
									alias_mod:   cur_mod
									alias_name:  alias_name
									target_mod:  mod_tok
									target_type: tgt_type
									is_pub:      is_pub
								}
							}
						}
					}
				}
			}
		} else if depth == 1 {
			if cur_iface_idx >= 0 {
				if lp := trimmed.index('(') {
					imeth := trimmed[..lp].trim_space()
					if is_lower_ident(imeth) {
						f.ifaces[cur_iface_idx].methods << imeth
					}
				}
			} else if cur_struct.len > 0 && !trimmed.starts_with('pub:')
				&& !trimmed.starts_with('mut:') && !trimmed.starts_with('pub mut:')
				&& !trimmed.starts_with('__global:') && !trimmed.starts_with('}') {
				sline := if eq := trimmed.index('=') { trimmed[..eq].trim_space() } else { trimmed }
				toks := sline.fields()
				if toks.len >= 2 && is_lower_ident(toks[0]) {
					sft := strip_type_prefix(toks[1])
					if is_upper_ident(sft) {
						fkey := '${cur_struct}${sep_ch}${toks[0]}'
						if fkey !in f.struct_field_type {
							f.struct_field_type[fkey] = sft
						} else if f.struct_field_type[fkey] != sft {
							f.struct_field_type[fkey] = '__AMBIG__'
						}
					}
				}
			}
		}

		// Top-level fn / pub fn
		mut is_def_line := false
		if depth == 0 && (line.starts_with('pub fn ') || line.starts_with('fn ')) {
			is_pub := line.starts_with('pub ')
			mut rest := if is_pub { line[7..].trim_left(' \t') } else { line[3..].trim_left(' \t') }
			mut recv_type := ''
			mut recv_var := ''
			if rest.starts_with('(') {
				if rp := rest.index(')') {
					rinner := rest[1..rp].trim_space()
					rtoks := rinner.fields()
					if rtoks.len >= 2 {
						recv_type = strip_type_prefix(rtoks[rtoks.len - 1])
						rv := rtoks[rtoks.len - 2]
						if rv != 'mut' {
							recv_var = rv
						}
					}
					rest = rest[rp + 1..].trim_left(' \t')
				}
			}
			mut id_end := 0
			for id_end < rest.len && corpus.is_ident_char(rest[id_end]) {
				id_end++
			}
			if id_end > 0 {
				after := rest[id_end..].trim_left(' \t')
				if after.starts_with('(') {
					is_def_line = true
					fname := rest[..id_end]
					cur_fn = fname
					cur_recv = recv_type
					if recv_var.len > 0 && recv_type.len > 0 {
						record_typed_var(mut f, cur_mod, cur_fn, recv_var, recv_type)
					}
					if recv_type.len == 0 {
						record_fn_ret(mut f, cur_mod, cur_fn, line)
					}
					// Parameter list types
					if rp := after.index(')') {
						plist := after[1..rp]
						for pitem in plist.split(',') {
							mut ps := pitem.trim_space()
							if ps.starts_with('mut ') {
								ps = ps[4..].trim_space()
							}
							ptoks := ps.fields()
							if ptoks.len == 2 {
								record_typed_var(mut f, cur_mod, cur_fn, ptoks[0], ptoks[1])
							}
						}
					}
					if recv_type.len > 0 {
						f.recv_has_m['${cur_mod}${sep_ch}${recv_type}${sep_ch}${fname}'] = true
					}
					if !skip_defs && !fname.starts_with('C.') && fname != 'main' && fname != 'str'
						&& fname != 'free' && fname != 'clone' && fname != 'init' {
						f.defs << UnwiredDef{
							fn_name:   fname
							mod_name:  cur_mod
							recv_type: recv_type
							is_pub:    is_pub
							loc:       '${rel}:${lno}'
						}
					}
				}
			}
		}

		// Local variable typing inside functions
		if depth > 0 && cur_fn.len > 0 {
			mut tline := trimmed
			if tline.starts_with('if ') {
				tline = tline[3..].trim_left(' \t')
			}
			if tline.starts_with('mut ') {
				tline = tline[4..].trim_left(' \t')
			}
			if decl := tline.index(':=') {
				lv := tline[..decl].trim_space()
				if is_lower_ident(lv) {
					rhs := tline[decl + 2..].trim_space()
					if lb := rhs.index('{') {
						if rhs.starts_with('unsafe') {
							mut ra := rhs[lb + 1..].trim_space()
							ra = ra.trim_right('}').trim_space()
							for ra.starts_with('&') || ra.starts_with('*') {
								ra = ra[1..]
							}
							if ra.len > 0 && !ra.contains_any(' \t([') {
								f.var_alias['${cur_mod}${sep_ch}${cur_fn}${sep_ch}${lv}'] = ra
								var_scope << LocalVarScope{
									depth: depth
									name:  lv
									alias: ra
								}
							}
						} else {
							lt := rhs[..lb].trim_space().trim_left('&')
							if lt.len > 0 && !lt.contains_any(' \t(') {
								sft := strip_type_prefix(lt)
								if is_upper_ident(sft) {
									record_typed_var(mut f, cur_mod, cur_fn, lv, sft)
									var_scope << LocalVarScope{
										depth: depth
										name:  lv
										vtype: sft
									}
								}
							}
						}
					} else if lp := rhs.index('(') {
						rc := rhs[..lp].trim_space()
						if rc.len > 0 && !rc.contains_any(' \t') {
							f.var_ret_call['${cur_mod}${sep_ch}${cur_fn}${sep_ch}${lv}'] = rc
							var_scope << LocalVarScope{
								depth:    depth
								name:     lv
								ret_call: rc
							}
						}
					} else if rhs.len > 0 && !rhs.contains_any(' \t([') {
						mut ra := rhs
						for ra.starts_with('&') || ra.starts_with('*') {
							ra = ra[1..]
						}
						if ra.len > 0 {
							f.var_alias['${cur_mod}${sep_ch}${cur_fn}${sep_ch}${lv}'] = ra
							var_scope << LocalVarScope{
								depth: depth
								name:  lv
								alias: ra
							}
						}
					}
				}
			}
		}

		// Calls & identifier references on non-def lines (plus inline body of single-line fn defs).
		is_struct_decl_hdr := depth == 0 && (trimmed.starts_with('pub struct ')
			|| trimmed.starts_with('struct ') || trimmed.starts_with('pub interface ')
			|| trimmed.starts_with('interface '))
		if !is_def_line {
			if line.contains('(') {
				extract_line_calls(line, cur_mod, cur_fn, cur_recv, var_scope, mut f)
			}
			// Identifier refs and qualified non-call refs (e.g. `mod.fn_name` callbacks).
			mut ri := 0
			for ri < line.len {
				if is_ident_start(line[ri]) {
					rs := ri
					ri++
					for ri < line.len && corpus.is_ident_char(line[ri]) {
						ri++
					}
					tok := line[rs..ri]
					if tok != cur_fn {
						f.mod_refs['${cur_mod}${sep_ch}${tok}'] = true
					}
					if !is_struct_decl_hdr && is_upper_ident(tok) {
						mut smods := f.struct_ref_mods[tok] or { []string{} }
						if cur_mod !in smods {
							smods << cur_mod
							f.struct_ref_mods[tok] = smods
						}
					}
					if rs > 0 && line[rs - 1] == `.` {
						mut q_end := rs - 1
						mut q_s := q_end
						for q_s > 0 && (corpus.is_ident_char(line[q_s - 1]) || line[q_s - 1] == `.`) {
							q_s--
						}
						if q_s < q_end {
							qchain := line[q_s..q_end].trim_left('.')
							qual := if d := qchain.last_index('.') { qchain[d + 1..] } else { qchain }
							if qual.len > 0 && tok != cur_fn {
								mut rq := ri
								for rq < line.len && is_space(line[rq]) {
									rq++
								}
								if rq >= line.len || line[rq] != `(` {
									f.mod_qual_refs << UnwiredMCall{
										mod_name: cur_mod
										fn_name:  tok
										qual:     qual
										chain:    qchain
										cur_fn:   cur_fn
									}
								}
							}
						}
					}
				} else {
					ri++
				}
			}
		} else if lb := line.index('{') {
			body_slice := line[lb + 1..]
			if body_slice.contains('(') {
				extract_line_calls(body_slice, cur_mod, cur_fn, cur_recv, var_scope, mut f)
			}
		}

		// Brace depth tracking
		for bi := 0; bi < line.len; bi++ {
			if line[bi] == `{` {
				depth++
			} else if line[bi] == `}` {
				depth--
			}
		}
		for var_scope.len > 0 && depth < var_scope[var_scope.len - 1].depth {
			var_scope.pop()
		}
		if depth <= 0 {
			depth = 0
			cur_fn = ''
			cur_recv = ''
			cur_struct = ''
			cur_iface_idx = -1
			var_scope.clear()
		}
	}
}

fn extract_line_calls(line string, cur_mod string, cur_fn string, cur_recv string, var_scope []LocalVarScope, mut f RepoScanFacts) {
	mut idx := 0
	for idx < line.len {
		if line[idx] == `(` {
			// Scan backwards over whitespace
			mut end := idx
			for end > 0 && is_space(line[end - 1]) {
				end--
			}
			if end == 0 || !corpus.is_ident_char(line[end - 1]) {
				idx++
				continue
			}
			mut id_s := end
			for id_s > 0 && corpus.is_ident_char(line[id_s - 1]) {
				id_s--
			}
			cname := line[id_s..end]
			if id_s > 0 && line[id_s - 1] == `.` {
				// Check whether preceded by `]`, `)`, `}` or identifier chain
				dot_pos := id_s - 1
				if dot_pos > 0 && (line[dot_pos - 1] == `]` || line[dot_pos - 1] == `)`
					|| line[dot_pos - 1] == `}`) {
					if !(cname == cur_fn && cur_recv.len > 0) {
						f.mcalls << UnwiredMCall{
							mod_name: cur_mod
							fn_name:  cname
							cur_fn:   cur_fn
						}
					}
				} else {
					// Walk back over dotted chain `a.b.c`
					mut ch_s := dot_pos
					for ch_s > 0 && (corpus.is_ident_char(line[ch_s - 1]) || line[ch_s - 1] == `.`) {
						ch_s--
					}
					chain := line[ch_s..dot_pos].trim_left('.')
					qual := if d := chain.last_index('.') { chain[d + 1..] } else { chain }
					// When chain is dotted (`a.b.m()`), `qual` is a field name and must not be shadowed by locals/params.
					mut qtype := ''
					mut qret := ''
					mut qalias := ''
					if !chain.contains('.') {
						for si := var_scope.len - 1; si >= 0; si-- {
							if var_scope[si].name == qual {
								qtype = var_scope[si].vtype
								qret = var_scope[si].ret_call
								qalias = var_scope[si].alias
								break
							}
						}
						if qtype.len == 0 && qret.len == 0 && qalias.len == 0 {
							qtype = f.var_type['${cur_mod}${sep_ch}${cur_fn}${sep_ch}${qual}'] or {
								''
							}
						}
					}
					if !(cname == cur_fn && cur_recv.len > 0 && qtype == cur_recv) {
						f.mcalls << UnwiredMCall{
							mod_name: cur_mod
							fn_name:  cname
							qual:     qual
							chain:    chain
							cur_fn:   cur_fn
							qtype:    qtype
							qret:     qret
							qalias:   qalias
						}
					}
				}
			} else {
				if !(cname == cur_fn && cur_recv.len == 0) {
					f.fcalls << UnwiredFCall{
						mod_name: cur_mod
						fn_name:  cname
					}
				}
			}
		}
		idx++
	}
}
