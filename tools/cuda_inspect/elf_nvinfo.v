// Native CUDA ELF64 .nv.info attribute, .nv.local/.nv.shared section,
// SHT_CUDA_CALLGRAPH, SHT_CUDA_PROTOTYPE parser, and cycle-checked memoized
// stack depth analysis (dag_max_stack).
module main

const elf_sht_cuda_info = u32(0x70000000)
const elf_sht_cuda_callgraph = u32(0x70000001)
const elf_sht_cuda_prototype = u32(0x70000002)
const elf_st_type_func = u8(2)
const elf_st_other_entry_mask = u8(0x10)

const eifmt_nval = u8(0x01)
const eifmt_bval = u8(0x02)
const eifmt_hval = u8(0x03)
const eifmt_sval = u8(0x04)

const eiattr_max_threads = u8(0x05)
const eiattr_externs = u8(0x0f)
const eiattr_frame_size = u8(0x11)
const eiattr_min_stack_size = u8(0x12)
const eiattr_maxreg_count = u8(0x1b)
const eiattr_crs_stack_size = u8(0x1e)
const eiattr_max_stack_size = u8(0x23)
const eiattr_regcount = u8(0x2f)
const eiattr_num_barriers = u8(0x4c)

const cuda_unknown_stack_sentinel = u32(0xffffffff)
const cg_marker_direct = u32(0xffffffff)
const cg_marker_indirect = u32(0xfffffffe)
const cg_marker_addr_taken = u32(0xfffffffd)
const cg_marker_end = u32(0xfffffffc)

struct ElfNvSymbol {
mut:
	idx               u32
	name              string
	st_type           u8
	st_other          u8
	shndx             u16
	is_func           bool
	is_entry          bool
	is_undefined      bool
	regs              u32
	max_reg_count     u32
	has_frame         bool
	frame_size        u32
	frame_unknown     bool
	has_min_stack     bool
	min_stack_size    u32
	min_stack_unknown bool
	has_max_stack     bool
	max_stack_size    u32
	max_stack_unknown bool
	has_crs_stack     bool
	crs_stack_size    u32
	crs_unknown       bool
	has_externs       bool
	extern_syms       []u32
	local_bytes       u64
	shared_bytes      u64
	num_barriers      u32
	max_threads       u32
}

struct CallgraphEdge {
	caller   u32
	callee   u32
	indirect bool
}

struct StackDagResult {
	total_bytes        u64
	unknown            bool
	has_cycle          bool
	externs_only_undef bool
	unresolved_callees []string
	reason             string
}

struct CudaElfParsed {
mut:
	arch                  string
	e_flags               u32
	symbols               []ElfNvSymbol
	sym_by_idx            map[u32]int
	sym_by_name           map[string]int
	func_by_shndx         map[u32]int
	entry_indices         []u32
	callgraph             map[u32][]u32
	edges                 []CallgraphEdge
	has_callgraph_section bool
	has_prototype_section bool
	prototype_count       int
	section_count         int
	has_unknown_stack     bool
	global_has_externs    bool
}

fn extern_intrinsic_note(name string) string {
	match name {
		'__assertfail' { return 'fatal_trap_intrinsic' }
		'vprintf' { return 'dynamic_stack_diagnostic_intrinsic' }
		'cudaGraphSetConditional' { return 'cuda_graph_conditional_intrinsic' }
		else { return '' }
	}
}

fn (mut p CudaElfParsed) apply_nvinfo_attr(target_pos int, attr u8, fmt u8, arg16 u16, payload []u8) ! {
	match attr {
		eiattr_maxreg_count {
			if fmt == eifmt_hval || fmt == eifmt_bval {
				val := if fmt == eifmt_bval { u32(arg16 & 0xff) } else { u32(arg16) }
				if target_pos >= 0 {
					p.symbols[target_pos].max_reg_count = val
				}
			} else if fmt == eifmt_sval && payload.len == 4 {
				if target_pos >= 0 {
					p.symbols[target_pos].max_reg_count = read_u32_le(payload, 0)
				}
			} else if fmt == eifmt_sval && payload.len == 8 {
				sym_idx := read_u32_le(payload, 0)
				val := read_u32_le(payload, 4)
				if pos := p.sym_by_idx[sym_idx] {
					p.symbols[pos].max_reg_count = val
				}
			} else {
				return error('invalid EIATTR_MAXREG_COUNT record (fmt=${fmt}, len=${payload.len})')
			}
		}
		eiattr_regcount {
			if fmt != eifmt_sval || payload.len != 8 {
				return error('invalid EIATTR_REGCOUNT record (fmt=${fmt}, len=${payload.len})')
			}
			sym_idx := read_u32_le(payload, 0)
			regs := read_u32_le(payload, 4)
			if pos := p.sym_by_idx[sym_idx] {
				p.symbols[pos].regs = regs
			}
		}
		eiattr_frame_size, eiattr_min_stack_size, eiattr_max_stack_size {
			if fmt != eifmt_sval || payload.len != 8 {
				return error('invalid stack attribute 0x${attr:02x} (fmt=${fmt}, len=${payload.len})')
			}
			sym_idx := read_u32_le(payload, 0)
			val := read_u32_le(payload, 4)
			if pos := p.sym_by_idx[sym_idx] {
				is_unk := val == cuda_unknown_stack_sentinel
				if is_unk {
					p.has_unknown_stack = true
				}
				if attr == eiattr_frame_size {
					p.symbols[pos].has_frame = true
					p.symbols[pos].frame_size = if is_unk { u32(0) } else { val }
					p.symbols[pos].frame_unknown = p.symbols[pos].frame_unknown || is_unk
				} else if attr == eiattr_min_stack_size {
					p.symbols[pos].has_min_stack = true
					p.symbols[pos].min_stack_size = if is_unk { u32(0) } else { val }
					p.symbols[pos].min_stack_unknown = p.symbols[pos].min_stack_unknown || is_unk
				} else {
					p.symbols[pos].has_max_stack = true
					p.symbols[pos].max_stack_size = if is_unk { u32(0) } else { val }
					p.symbols[pos].max_stack_unknown = p.symbols[pos].max_stack_unknown || is_unk
				}
			}
		}
		eiattr_crs_stack_size {
			if fmt != eifmt_sval || (payload.len != 4 && payload.len != 8) {
				return error('invalid EIATTR_CRS_STACK_SIZE (fmt=${fmt}, len=${payload.len})')
			}
			mut pos := target_pos
			mut val := u32(0)
			if payload.len == 4 {
				val = read_u32_le(payload, 0)
			} else {
				sym_idx := read_u32_le(payload, 0)
				val = read_u32_le(payload, 4)
				pos = p.sym_by_idx[sym_idx] or { -1 }
			}
			if pos >= 0 {
				is_unk := val == cuda_unknown_stack_sentinel
				p.symbols[pos].has_crs_stack = true
				p.symbols[pos].crs_stack_size = if is_unk { u32(0) } else { val }
				p.symbols[pos].crs_unknown = p.symbols[pos].crs_unknown || is_unk
				if is_unk {
					p.has_unknown_stack = true
				}
			}
		}
		eiattr_externs {
			if fmt != eifmt_sval || (payload.len % 4) != 0 {
				return error('invalid EIATTR_EXTERNS (fmt=${fmt}, len=${payload.len})')
			}
			p.has_unknown_stack = true
			if target_pos >= 0 {
				p.symbols[target_pos].has_externs = true
				for off := 0; off + 4 <= payload.len; off += 4 {
					p.symbols[target_pos].extern_syms << read_u32_le(payload, off)
				}
			} else {
				p.global_has_externs = true
			}
		}
		eiattr_num_barriers {
			if fmt != eifmt_bval && fmt != eifmt_hval {
				return error('invalid EIATTR_NUM_BARRIERS (fmt=${fmt})')
			}
			val := if fmt == eifmt_bval { u32(arg16 & 0xff) } else { u32(arg16) }
			if target_pos >= 0 && val > p.symbols[target_pos].num_barriers {
				p.symbols[target_pos].num_barriers = val
			}
		}
		eiattr_max_threads {
			if fmt == eifmt_sval && payload.len == 12 && target_pos >= 0 {
				x := u64(read_u32_le(payload, 0))
				y := u64(read_u32_le(payload, 4))
				z := u64(read_u32_le(payload, 8))
				xy := checked_mul_u64(x, y) or { u64(0) }
				xyz := checked_mul_u64(xy, z) or { u64(0) }
				if xyz > 0 && xyz <= 1024 {
					p.symbols[target_pos].max_threads = u32(xyz)
				}
			}
		}
		else {}
	}
}

fn parse_cuda_elf64(buf []u8) !CudaElfParsed {
	secs, e_flags := read_elf64_sections(buf)!
	e_mach := elf_u16_at(buf, 18) or { return error('truncated e_machine') }
	if e_mach != elf_machine_cuda {
		return error('not a CUDA device ELF64 (e_machine=${e_mach})')
	}
	sm_num := (e_flags >> 8) & u32(0xff)
	mut p := CudaElfParsed{
		arch:          refine_cubin_arch_from_compat(buf, sm_num, e_flags)
		e_flags:       e_flags
		sym_by_idx:    map[u32]int{}
		sym_by_name:   map[string]int{}
		func_by_shndx: map[u32]int{}
		callgraph:     map[u32][]u32{}
		section_count: secs.len
	}
	for s in secs {
		if s.sh_type != elf_sht_symtab {
			continue
		}
		if s.sh_link >= u32(secs.len) || secs[s.sh_link].sh_type != elf_sht_strtab {
			return error('symtab sh_link ${s.sh_link} is not a valid strtab')
		}
		str_sec := secs[s.sh_link]
		ent_sz := if s.sh_ent == 0 { u64(24) } else { s.sh_ent }
		if ent_sz < 24 || (s.sh_size % ent_sz) != 0 {
			return error('invalid symtab entsize=${ent_sz} size=${s.sh_size}')
		}
		n_syms := s.sh_size / ent_sz
		for i := u64(0); i < n_syms; i++ {
			off := s.sh_off + i * ent_sz
			st_name := elf_u32_at(buf, off) or { return error('truncated symtab st_name') }
			st_info := buf[int(off + 4)]
			st_other := buf[int(off + 5)]
			st_shndx := elf_u16_at(buf, off + 6) or { return error('truncated symtab st_shndx') }
			st_type := st_info & u8(0x0f)
			name := if st_name == 0 {
				''
			} else {
				elf_cstr_bounded(buf, str_sec.sh_off, str_sec.sh_size, st_name)!
			}
			is_func := st_type == elf_st_type_func
			is_entry := is_func && (st_other & elf_st_other_entry_mask) != 0 && st_shndx != 0
			pos := p.symbols.len
			sym_idx := u32(i)
			p.symbols << ElfNvSymbol{
				idx:          sym_idx
				name:         name
				st_type:      st_type
				st_other:     st_other
				shndx:        st_shndx
				is_func:      is_func
				is_entry:     is_entry
				is_undefined: st_shndx == 0
			}
			p.sym_by_idx[sym_idx] = pos
			if name.len > 0 && is_func {
				p.sym_by_name[name] = pos
			}
			if is_func && st_shndx != 0 {
				p.func_by_shndx[u32(st_shndx)] = pos
			}
			if is_entry {
				p.entry_indices << sym_idx
			}
		}
	}
	for s in secs {
		if s.name.starts_with('.nv.local.') {
			fn_name := s.name[10..]
			if pos := p.sym_by_name[fn_name] {
				p.symbols[pos].local_bytes = checked_add_u64(p.symbols[pos].local_bytes, s.sh_size) or {
					return error('local memory size overflow for ${fn_name}')
				}
			}
		} else if s.name.starts_with('.nv.shared.') && s.name != '.nv.shared.reserved.0' {
			fn_name := s.name[11..]
			if pos := p.sym_by_name[fn_name] {
				p.symbols[pos].shared_bytes = checked_add_u64(p.symbols[pos].shared_bytes, s.sh_size) or {
					return error('shared memory size overflow for ${fn_name}')
				}
			}
		}
		if s.sh_type == elf_sht_cuda_info {
			mut target_pos := -1
			if s.name.starts_with('.nv.info.') {
				target_pos = p.sym_by_name[s.name[9..]] or { p.func_by_shndx[s.sh_info] or { -1 } }
			} else if s.sh_info != 0 {
				target_pos = p.func_by_shndx[s.sh_info] or { -1 }
			}
			mut off := s.sh_off
			sec_end := checked_add_u64(s.sh_off, s.sh_size) or {
				return error('nv.info section overflow')
			}
			for off < sec_end {
				if sec_end - off < 4 {
					return error('truncated .nv.info attribute header in ${s.name}')
				}
				fmt := buf[int(off)]
				attr := buf[int(off + 1)]
				arg16 := read_u16_le(buf, int(off + 2))
				off += 4
				if fmt == eifmt_sval {
					val_sz := u64(arg16)
					if sec_end - off < val_sz {
						return error('truncated .nv.info SVAL payload in ${s.name} (attr=0x${attr:02x}, len=${val_sz})')
					}
					payload := buf[int(off)..int(off + val_sz)]
					p.apply_nvinfo_attr(target_pos, attr, fmt, arg16, payload)!
					padded := (val_sz + 3) & ~u64(3)
					off += if sec_end - off < padded { val_sz } else { padded }
				} else if fmt == eifmt_nval || fmt == eifmt_bval || fmt == eifmt_hval {
					p.apply_nvinfo_attr(target_pos, attr, fmt, arg16, []u8{})!
				} else {
					return error('unknown .nv.info format ${fmt} in ${s.name}')
				}
			}
		} else if s.sh_type == elf_sht_cuda_callgraph {
			p.has_callgraph_section = true
			if (s.sh_ent != 0 && s.sh_ent != 8) || (s.sh_size % 8) != 0 {
				return error('invalid SHT_CUDA_CALLGRAPH layout (ent=${s.sh_ent}, size=${s.sh_size})')
			}
			mut cg_mode := cg_marker_direct
			for off := s.sh_off; off < s.sh_off + s.sh_size; off += 8 {
				caller := read_u32_le(buf, int(off))
				callee := read_u32_le(buf, int(off + 4))
				if caller == 0 && (callee == cg_marker_direct || callee == cg_marker_indirect
					|| callee == cg_marker_addr_taken || callee == cg_marker_end) {
					cg_mode = callee
					continue
				}
				if caller == 0 || callee == 0 {
					continue
				}
				if cg_mode == cg_marker_direct {
					p.callgraph[caller] << callee
					p.edges << CallgraphEdge{
						caller:   caller
						callee:   callee
						indirect: false
					}
				} else if cg_mode == cg_marker_indirect {
					p.edges << CallgraphEdge{
						caller:   caller
						callee:   callee
						indirect: true
					}
				}
			}
		} else if s.sh_type == elf_sht_cuda_prototype {
			p.has_prototype_section = true
			if s.sh_ent > 0 {
				if (s.sh_size % s.sh_ent) != 0 {
					return error('invalid SHT_CUDA_PROTOTYPE layout (ent=${s.sh_ent}, size=${s.sh_size})')
				}
				p.prototype_count += int(s.sh_size / s.sh_ent)
			} else if s.sh_size > 0 {
				p.prototype_count += int((s.sh_size + 7) / 8)
			}
		}
	}
	return p
}

fn dag_max_stack_dfs(p CudaElfParsed, sym_idx u32, mut state map[u32]u8, mut memo map[u32]StackDagResult) StackDagResult {
	st := state[sym_idx] or { u8(0) }
	if st == 2 {
		return memo[sym_idx] or { StackDagResult{} }
	}
	if st == 1 {
		return StackDagResult{
			unknown:   true
			has_cycle: true
			reason:    'callgraph cycle detected at symbol index ${sym_idx}'
		}
	}
	pos := p.sym_by_idx[sym_idx] or {
		return StackDagResult{
			unknown: true
			reason:  'missing symbol index ${sym_idx}'
		}
	}
	sym := p.symbols[pos]
	if sym.frame_unknown || sym.min_stack_unknown || sym.max_stack_unknown || sym.crs_unknown {
		res := StackDagResult{
			unknown: true
			reason:  'unknown stack sentinel (0xffffffff) on ${sym.name}'
		}
		memo[sym_idx] = res
		state[sym_idx] = 2
		return res
	}
	if sym.has_externs || p.global_has_externs {
		mut ext_names := []string{}
		mut notes := []string{}
		mut all_undef := !p.global_has_externs && sym.extern_syms.len > 0
		for eidx in sym.extern_syms {
			if epos := p.sym_by_idx[eidx] {
				esym := p.symbols[epos]
				ename := if esym.name != '' { esym.name } else { 'sym#${eidx}' }
				ext_names << ename
				note := extern_intrinsic_note(ename)
				if note != '' {
					notes << '${ename}:${note}'
				}
				if !esym.is_undefined {
					all_undef = false
				}
			} else {
				ext_names << 'sym#${eidx}'
				all_undef = false
			}
		}
		note_suf := if notes.len > 0 { ' [${notes.join(',')}]' } else { '' }
		res := StackDagResult{
			unknown:            true
			externs_only_undef: all_undef
			unresolved_callees: ext_names
			reason:             'unresolved EIATTR_EXTERNS on ${sym.name} (${ext_names.join(',')})${note_suf}'
		}
		memo[sym_idx] = res
		state[sym_idx] = 2
		return res
	}
	state[sym_idx] = 1
	mut max_callee := u64(0)
	mut unknown := false
	mut has_cycle := false
	mut externs_only_undef := true
	mut saw_unknown_non_extern := false
	mut reason := ''
	mut unresolved := []string{}
	for callee in p.callgraph[sym_idx] {
		cpos := p.sym_by_idx[callee] or {
			unknown = true
			saw_unknown_non_extern = true
			reason = 'callgraph edge references missing symbol ${callee}'
			continue
		}
		csym := p.symbols[cpos]
		if csym.is_undefined {
			unknown = true
			cname := if csym.name != '' { csym.name } else { 'sym#${callee}' }
			unresolved << cname
			cnote := extern_intrinsic_note(cname)
			note_suf := if cnote != '' { ' [${cname}:${cnote}]' } else { '' }
			reason = 'unresolved callgraph callee(s) on ${sym.name} (${unresolved.join(',')})${note_suf}'
			continue
		}
		sub := dag_max_stack_dfs(p, callee, mut state, mut memo)
		for u in sub.unresolved_callees {
			unresolved << u
		}
		if sub.has_cycle {
			has_cycle = true
			unknown = true
			saw_unknown_non_extern = true
			reason = sub.reason
		} else if sub.unknown {
			unknown = true
			if !sub.externs_only_undef {
				saw_unknown_non_extern = true
			}
			reason = sub.reason
		} else if sub.total_bytes > max_callee {
			max_callee = sub.total_bytes
		}
	}
	externs_only_undef = unknown && !has_cycle && !saw_unknown_non_extern
	state[sym_idx] = 2
	mut total := checked_add_u64(u64(sym.frame_size), u64(sym.crs_stack_size)) or {
		res := StackDagResult{
			unknown: true
			reason:  'stack size overflow on ${sym.name}'
		}
		memo[sym_idx] = res
		return res
	}
	total = checked_add_u64(total, max_callee) or {
		res := StackDagResult{
			unknown: true
			reason:  'callgraph stack size overflow on ${sym.name}'
		}
		memo[sym_idx] = res
		return res
	}
	if u64(sym.max_stack_size) > total {
		total = u64(sym.max_stack_size)
	}
	if u64(sym.min_stack_size) > total {
		total = u64(sym.min_stack_size)
	}
	res := StackDagResult{
		total_bytes:        total
		unknown:            unknown
		has_cycle:          has_cycle
		externs_only_undef: externs_only_undef
		unresolved_callees: unresolved
		reason:             reason
	}
	memo[sym_idx] = res
	return res
}

fn (p CudaElfParsed) dag_max_stack(sym_idx u32) StackDagResult {
	mut state := map[u32]u8{}
	mut memo := map[u32]StackDagResult{}
	return dag_max_stack_dfs(p, sym_idx, mut state, mut memo)
}
