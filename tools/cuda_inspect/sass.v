module main

import os
import runtime
import strconv

#include <stdio.h>
#include <stdlib.h>

fn C.mkdtemp(template &char) &char

fn C.popen(cmd &char, mode &char) voidptr
fn C.pclose(stream voidptr) int
fn C.fgets(buf &char, n int, stream voidptr) &char

struct ElfBinaryInfo {
mut:
	valid_elf64         bool
	has_fatbin_section  bool
	has_fatbin_magic    bool
	is_standalone_cubin bool
	fatbin_magic_count  int
	found_arches        []string
	target_arch_matched bool
	error_msg           string
}

struct MemWidthStats {
mut:
	w256 int
	w128 int
	w64  int
	w32  int
	w16  int
	w8   int
}

fn (m MemWidthStats) total() int {
	return m.w256 + m.w128 + m.w64 + m.w32 + m.w16 + m.w8
}

fn (m MemWidthStats) narrow_le64() int {
	return m.w64 + m.w32 + m.w16 + m.w8
}

struct KernelFinding {
	code     string
	severity string
	detail   string
}

struct KernelReport {
mut:
	name                  string
	arch                  string
	regs                  int
	max_reg_count         int
	stack_bytes           int
	stack_unknown         bool
	stack_cycle           bool
	stack_extern_warn     bool
	stack_unknown_reason  string
	raw_shared_bytes      int
	local_bytes           int
	stl_count             int
	ldl_count             int
	elf_barriers          int
	sass_bar_max_id       int = -1
	barriers_used         int
	barrier_source        string
	max_threads           int
	occ                   OccupancyReport
	ldg                   MemWidthStats
	stg                   MemWidthStats
	lds                   MemWidthStats
	sts                   MemWidthStats
	ldgsts_count          int
	utma_count            int
	hmma_count            int
	imma_count            int
	qmma_count            int
	omma_count            int
	omma_sf_count         int
	wgmma_count           int
	tcgen05_count         int
	dp4a_count            int
	fma_count             int
	hint_ef               int
	hint_el               int
	hint_na               int
	hint_cs               int
	sync_count              int
	has_fp16_exp_mask       bool
	has_fp16_mant_mask      bool
	native_fp16_cvt_count   int
	has_unguarded_smem_phase bool
	findings                []KernelFinding
}

struct InspectReport {
mut:
	path                 string
	target_arch          string
	elf                  ElfBinaryInfo
	kernels              []KernelReport
	total_kernels        int
	error_count          int
	warn_count           int
	info_count           int
	hidden_stack_count     int
	illegal_isa_count      int
	unguarded_smem_count   int
	narrow_load_count      int
	sw_fp16_count          int
	missing_ef_count       int
	extern_warn_count      int
	active_lmem_warn_count int
	barrier_capped_count   int
	reg_cliff_count        int
}

@[inline]
fn read_u16_le(buf []u8, off int) u16 {
	return u16(buf[off]) | (u16(buf[off + 1]) << 8)
}

@[inline]
fn read_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

@[inline]
fn read_u64_le(buf []u8, off int) u64 {
	return u64(read_u32_le(buf, off)) | (u64(read_u32_le(buf, off + 4)) << 32)
}

fn cstr_from_bytes(buf []u8, start int) string {
	if start < 0 || start >= buf.len {
		return ''
	}
	mut end := start
	for end < buf.len && buf[end] != 0 {
		end++
	}
	return buf[start..end].bytestr()
}

fn count_fatbin_magic_in_slice(buf []u8, start int, end int) int {
	mut count := 0
	limit := if end < buf.len { end } else { buf.len }
	if limit - start < 8 {
		return 0
	}
	mut i := start
	for i + 8 <= limit {
		if is_fatbin_v1_sig8(buf, i, limit) {
			count++
			i += 8
			continue
		}
		i++
	}
	return count
}

fn inspect_elf_bytes(buf []u8) ElfBinaryInfo {
	mut info := ElfBinaryInfo{}
	if buf.len < 64 {
		info.error_msg = 'file smaller than 64-byte ELF64 header'
		return info
	}
	// Check standalone fatbin v1 8-byte signature (0xBA55ED50, ver=1, hdr=16)
	if is_fatbin_v1_sig8(buf, 0, buf.len) {
		info.has_fatbin_magic = true
		info.fatbin_magic_count = count_fatbin_magic_in_slice(buf, 0, buf.len)
		return info
	}
	if is_ar_archive(buf) {
		info.valid_elf64 = true
		members := extract_ar_members(buf) or {
			info.error_msg = '${err}'
			return info
		}
		for m in members {
			cnt := count_fatbin_magic_in_slice(m.data, 0, m.data.len)
			if cnt > 0 {
				info.has_fatbin_section = true
				info.has_fatbin_magic = true
				info.fatbin_magic_count += cnt
			}
		}
		return info
	}
	if buf[0] != 0x7f || buf[1] != `E` || buf[2] != `L` || buf[3] != `F` {
		info.error_msg = 'invalid ELF magic'
		return info
	}
	if buf[4] != 2 {
		info.error_msg = 'not a 64-bit ELF binary (EI_CLASS=${buf[4]})'
		return info
	}
	if buf[5] != 1 {
		info.error_msg = 'not little-endian ELF64 (EI_DATA=${buf[5]})'
		return info
	}
	info.valid_elf64 = true
	e_machine := read_u16_le(buf, 18)
	if e_machine == 190 {
		info.is_standalone_cubin = true
	}
	e_shoff := read_u64_le(buf, 40)
	e_shentsize := int(read_u16_le(buf, 58))
	e_shnum := int(read_u16_le(buf, 60))
	e_shstrndx := int(read_u16_le(buf, 62))
	if e_shoff == 0 || e_shentsize < 64 || e_shnum <= 0 || e_shstrndx >= e_shnum {
		return info
	}
	shstr_hdr_off := int(e_shoff) + e_shstrndx * e_shentsize
	if shstr_hdr_off < 0 || shstr_hdr_off + 64 > buf.len {
		return info
	}
	shstr_off := int(read_u64_le(buf, shstr_hdr_off + 24))
	for idx := 0; idx < e_shnum; idx++ {
		hdr_off := int(e_shoff) + idx * e_shentsize
		if hdr_off < 0 || hdr_off + 64 > buf.len {
			break
		}
		sh_name := int(read_u32_le(buf, hdr_off))
		sec_name := cstr_from_bytes(buf, shstr_off + sh_name)
		if sec_name == '.nv_fatbin' || sec_name == '__nv_relfatbin' || sec_name.contains('nv_fatbin') {
			info.has_fatbin_section = true
			sec_off := int(read_u64_le(buf, hdr_off + 24))
			sec_sz := int(read_u64_le(buf, hdr_off + 32))
			if sec_off >= 0 && sec_sz > 0 && sec_off + sec_sz <= buf.len {
				cnt := count_fatbin_magic_in_slice(buf, sec_off, sec_off + sec_sz)
				if cnt > 0 {
					info.has_fatbin_magic = true
					info.fatbin_magic_count += cnt
				}
			}
		}
	}
	return info
}

fn inspect_elf_binary(path string) ElfBinaryInfo {
	mut info := ElfBinaryInfo{}
	if !os.is_file(path) {
		info.error_msg = 'file not found: ${path}'
		return info
	}
	data := os.read_bytes(path) or {
		info.error_msg = 'failed to read binary: ${err}'
		return info
	}
	return inspect_elf_bytes(data)
}

fn parse_int_auto(raw string) int {
	s := raw.trim_space().trim_right(';,')
	if s.len == 0 {
		return 0
	}
	if s.starts_with('0x') || s.starts_with('0X') {
		v := strconv.parse_int(s[2..], 16, 64) or { return 0 }
		return int(v)
	}
	return s.int()
}

struct ResParseState {
mut:
	cur_arch             string
	cur_fn               string
	arches               map[string]bool
	kernels              map[string]KernelReport
	order                []string
	stack_unknown        map[string]string
	stack_cycle          map[string]string
	stack_extern_warn    map[string]string
}

fn kernel_key(arch string, fn_name string) string {
	return '${arch}\t${fn_name}'
}

fn (mut st ResParseState) feed_line(raw_line string, default_arch string) {
	line := raw_line.trim_space()
	if line.len == 0 {
		return
	}
	if line.starts_with('arch = ') {
		st.cur_arch = canonical_arch_name(line[7..].trim_space())
		st.arches[st.cur_arch] = true
		return
	}
	if line.starts_with('Function ') {
		fn_name := line[9..].trim_space().trim_right(':')
		if fn_name.len > 0 {
			st.cur_fn = fn_name
			if st.cur_arch == '' {
				st.cur_arch = canonical_arch_name(default_arch)
				if st.cur_arch != '' {
					st.arches[st.cur_arch] = true
				}
			}
		}
		return
	}
	if st.cur_fn != '' && (line.contains('REG:') || line.contains('STACK:') || line.contains('LOCAL:')) {
		arch := if st.cur_arch != '' { st.cur_arch } else { canonical_arch_name(default_arch) }
		key := kernel_key(arch, st.cur_fn)
		mut kr := st.kernels[key] or {
			st.order << key
			KernelReport{
				name: st.cur_fn
				arch: arch
			}
		}
		parts := line.split_any(' \t')
		for p in parts {
			if p.starts_with('REG:') {
				kr.regs = p[4..].int()
			} else if p.starts_with('STACK:') {
				kr.stack_bytes = p[6..].int()
			} else if p.starts_with('SHARED:') {
				kr.raw_shared_bytes = p[7..].int()
			} else if p.starts_with('LOCAL:') {
				kr.local_bytes = p[6..].int()
			}
		}
		st.kernels[key] = kr
	}
}

struct ElfMetaState {
mut:
	cur_arch     string
	cur_fn       string
	cur_attr     string
	barriers     map[string]int
	max_threads  map[string]int
	arches       map[string]bool
}

fn (mut st ElfMetaState) feed_line(raw_line string, default_arch string) {
	line := raw_line.trim_space()
	if line.len == 0 {
		return
	}
	if line.starts_with('arch = ') {
		st.cur_arch = canonical_arch_name(line[7..].trim_space())
		st.arches[st.cur_arch] = true
		st.cur_fn = ''
		st.cur_attr = ''
		return
	}
	if line.starts_with('.nv.info.') {
		st.cur_fn = line[9..].trim_space()
		st.cur_attr = ''
		return
	}
	if line.starts_with('Attribute:') {
		st.cur_attr = line[10..].trim_space()
		return
	}
	if line.starts_with('Value:') && st.cur_fn != '' {
		val := line[6..].trim_space()
		arch := if st.cur_arch != '' { st.cur_arch } else { canonical_arch_name(default_arch) }
		key := kernel_key(arch, st.cur_fn)
		if st.cur_attr == 'EIATTR_NUM_BARRIERS' {
			b := parse_int_auto(val)
			if b > st.barriers[key] {
				st.barriers[key] = b
			}
		} else if st.cur_attr == 'EIATTR_MAX_THREADS' || st.cur_attr == 'EIATTR_REQNTID' {
			// Format can be e.g. "0x100 0x1 0x1" or "256, 1, 1"
			toks := val.replace(',', ' ').split_any(' \t')
			mut prod := 1
			mut seen := 0
			for tok in toks {
				if tok.len == 0 {
					continue
				}
				n := parse_int_auto(tok)
				if n > 0 {
					prod *= n
					seen++
				}
			}
			if seen > 0 && prod > 0 && prod <= 1024 {
				st.max_threads[key] = prod
			}
		}
	}
}

struct SassStats {
mut:
	ldg                   MemWidthStats
	stg                   MemWidthStats
	lds                   MemWidthStats
	sts                   MemWidthStats
	ldgsts_count          int
	utma_count            int
	hmma_count            int
	imma_count            int
	qmma_count            int
	omma_count            int
	omma_sf_count         int
	wgmma_count           int
	tcgen05_count         int
	dp4a_count            int
	fma_count             int
	hint_ef               int
	hint_el               int
	hint_na               int
	hint_cs               int
	sync_count               int
	sass_bar_max_id          int = -1
	cur_phase_sts            int
	cur_phase_lds            int
	has_unguarded_smem_phase bool
	has_fp16_exp_mask        bool
	has_fp16_mant_mask       bool
	native_fp16_cvt_count    int
	stl_count                int
	ldl_count                int
}

struct SassParseState {
mut:
	cur_arch  string
	cur_fn    string
	cur_key   string
	cur_stats SassStats
	has_cur   bool
	stats     map[string]SassStats
}

fn (mut st SassParseState) flush_current() {
	if st.has_cur && st.cur_key.len > 0 {
		st.stats[st.cur_key] = st.cur_stats
		st.has_cur = false
	}
}

fn record_mem_width(mut m MemWidthStats, op string) {
	if op.contains('.256') {
		m.w256++
	} else if op.contains('.128') {
		m.w128++
	} else if op.contains('.64') {
		m.w64++
	} else if op.contains('.U16') || op.contains('.S16') || op.contains('.16') {
		m.w16++
	} else if op.contains('.U8') || op.contains('.S8') || op.contains('.8') {
		m.w8++
	} else {
		m.w32++
	}
}

fn record_cache_hints(mut s SassStats, op string) {
	parts := op.split('.')
	for i := 1; i < parts.len; i++ {
		p := parts[i]
		match p {
			'EF' { s.hint_ef++ }
			'EL' { s.hint_el++ }
			'NA' { s.hint_na++ }
			'CS' { s.hint_cs++ }
			else {}
		}
	}
}

fn extract_sass_instruction(raw_line string) (string, string) {
	mut line := raw_line.trim_space()
	if line.len == 0 || line.starts_with('//') || line.starts_with('.') {
		return '', ''
	}
	// Strip leading /*0040*/ address comment
	if line.starts_with('/*') {
		end_c := line.index('*/') or { return '', '' }
		line = line[end_c + 2..].trim_space()
	}
	if line.len == 0 || line.starts_with('/*') {
		return '', ''
	}
	// Strip trailing instruction encoding comment /* 0x... */
	if trail := line.index('/*') {
		line = line[..trail].trim_space()
	}
	line = line.trim_right(';').trim_space()
	if line.len == 0 {
		return '', ''
	}
	// Strip leading predicate @P0 or @!PT
	if line.starts_with('@') {
		sp := line.index_any(' \t')
		if sp < 0 {
			return '', ''
		}
		line = line[sp + 1..].trim_space()
	}
	if line.len == 0 {
		return '', ''
	}
	sp2 := line.index_any(' \t')
	if sp2 >= 0 {
		return line[..sp2], line[sp2 + 1..].trim_space()
	}
	return line, ''
}

fn (mut st SassParseState) feed_line(raw_line string, default_arch string) {
	trimmed := raw_line.trim_space()
	if trimmed.len == 0 {
		return
	}
	if trimmed.starts_with('arch = ') {
		st.flush_current()
		st.cur_arch = canonical_arch_name(trimmed[7..].trim_space())
		st.cur_fn = ''
		st.cur_key = ''
		return
	}
	if trimmed.starts_with('Function :') {
		st.flush_current()
		st.cur_fn = trimmed[10..].trim_space()
		if st.cur_arch == '' {
			st.cur_arch = canonical_arch_name(default_arch)
		}
		st.cur_key = kernel_key(st.cur_arch, st.cur_fn)
		st.cur_stats = st.stats[st.cur_key] or { SassStats{} }
		st.has_cur = true
		return
	}
	if st.cur_fn == '' {
		return
	}
	op, operands := extract_sass_instruction(trimmed)
	if op.len == 0 {
		return
	}
	if !st.has_cur {
		st.cur_key = kernel_key(st.cur_arch, st.cur_fn)
		st.cur_stats = st.stats[st.cur_key] or { SassStats{} }
		st.has_cur = true
	}
	mut s := &st.cur_stats

	// Memory ops & cache hints
	if op.starts_with('LDGSTS') {
		s.ldgsts_count++
	} else if op == 'LDG' || op.starts_with('LDG.') {
		record_mem_width(mut s.ldg, op)
		record_cache_hints(mut s, op)
	} else if op == 'STG' || op.starts_with('STG.') {
		record_mem_width(mut s.stg, op)
		record_cache_hints(mut s, op)
	} else if op == 'LDS' || op.starts_with('LDS.') {
		record_mem_width(mut s.lds, op)
		s.cur_phase_lds++
		if s.cur_phase_sts > 0 {
			s.has_unguarded_smem_phase = true
		}
	} else if op == 'STS' || op.starts_with('STS.') {
		record_mem_width(mut s.sts, op)
		s.cur_phase_sts++
	} else if op == 'STL' || op.starts_with('STL.') {
		s.stl_count++
	} else if op == 'LDL' || op.starts_with('LDL.') {
		s.ldl_count++
	} else if op.starts_with('UTMA') {
		s.utma_count++
	}

	// Tensor Core & compute ISA classification
	if op.starts_with('WGMMA') || op.starts_with('GMMA') {
		s.wgmma_count++
	} else if op.starts_with('TCGEN05') || op.starts_with('UTCMMA') {
		s.tcgen05_count++
	} else if op.starts_with('OMMA') {
		s.omma_count++
		if op.contains('.SF') {
			s.omma_sf_count++
		}
	} else if op.starts_with('QMMA') {
		s.qmma_count++
	} else if op.starts_with('HMMA') {
		s.hmma_count++
	} else if op.starts_with('IMMA') {
		s.imma_count++
	} else if op.starts_with('IDP') {
		s.dp4a_count++
	} else if op.starts_with('FFMA') || op.starts_with('HFMA2') || op.starts_with('DFMA') {
		s.fma_count++
	}

	// Sync & barrier tracking
	if op.starts_with('BAR.SYNC') {
		s.sync_count++
		s.cur_phase_sts = 0
		s.cur_phase_lds = 0
		if operands.len > 0 {
			first_tok := operands.split_any(' ,\t')[0]
			if first_tok.len > 0 && (first_tok[0].is_digit() || first_tok.starts_with('0x') || first_tok.starts_with('0X')) {
				bid := parse_int_auto(first_tok)
				if bid >= 0 && bid < 64 && bid > s.sass_bar_max_id {
					s.sass_bar_max_id = bid
				}
			} else if s.sass_bar_max_id < 0 {
				s.sass_bar_max_id = 0
			}
		} else if s.sass_bar_max_id < 0 {
			s.sass_bar_max_id = 0
		}
	} else if op.starts_with('WARPSYNC') || op.starts_with('BSYNC') || op.starts_with('DEPBAR')
		|| op.starts_with('BAR.ARV') || op.starts_with('MBAR') || op.starts_with('ARRIVE')
		|| op.starts_with('SYNCS') || op.starts_with('ELECT') {
		s.sync_count++
		s.cur_phase_sts = 0
		s.cur_phase_lds = 0
	}

	// Native FP16/BF16 conversion vs software bitmask unpacking
	if op.starts_with('H2F') || op.starts_with('F2FP') || op.starts_with('I2FP')
		|| op.starts_with('F2F.F32.F16') || op.starts_with('F2F.F16') || op.starts_with('F2F.BF16') {
		s.native_fp16_cvt_count++
	}
	if operands.len > 0 && is_fp16_bitmask_op(op) {
		for tok in operands.to_lower().split_any(' ,\t;') {
			if tok == '0x7c00' {
				s.has_fp16_exp_mask = true
			} else if tok == '0x3ff' || tok == '0x03ff' {
				s.has_fp16_mant_mask = true
			}
		}
	}
}

@[inline]
fn is_fp16_bitmask_op(op string) bool {
	return op.starts_with('LOP3') || op == 'AND' || op.starts_with('AND.')
		|| op.starts_with('BFE') || op.starts_with('SHF') || op.starts_with('SHR')
		|| op.starts_with('SHL') || op.starts_with('IMAD')
}

fn is_kv_or_cache_kernel(name string) bool {
	low := name.to_lower()
	return low.contains('kv') || low.contains('attn') || low.contains('attention')
		|| low.contains('fa3') || low.contains('sage') || low.contains('cache')
		|| low.contains('flash') || low.contains('paged')
}

fn is_zero_stack_probe_kernel(name string) bool {
	return name.contains('es_zero_stack_spill_probe_kernel')
		&& (name.ends_with('es_zero_stack_spill_probe_kernel')
		|| name.contains('32es_zero_stack_spill_probe_kernelP'))
}

fn finalize_kernel_report(mut k KernelReport, prof ArchProfile) {
	if k.elf_barriers > 0 {
		k.barriers_used = k.elf_barriers
		k.barrier_source = 'eiattr'
	} else if k.sass_bar_max_id >= 0 {
		k.barriers_used = k.sass_bar_max_id + 1
		k.barrier_source = 'sass'
	} else {
		k.barriers_used = 0
		k.barrier_source = 'none'
	}

	tpb := if k.max_threads > 0 { k.max_threads } else { 256 }
	k.occ = compute_occupancy(prof, k.regs, k.raw_shared_bytes, k.barriers_used, tpb, 0)

	// 1. Hidden Stack-Frame LMEM Risk & Unknown/Cyclic Stack (hard ERROR for non-probe kernels)
	if k.stack_cycle {
		k.findings << KernelFinding{
			code:     'CALLGRAPH_STACK_CYCLE'
			severity: 'ERROR'
			detail:   k.stack_unknown_reason
		}
	} else if k.stack_unknown {
		k.findings << KernelFinding{
			code:     'UNKNOWN_STACK_FRAME'
			severity: 'ERROR'
			detail:   k.stack_unknown_reason
		}
	} else if k.stack_extern_warn {
		k.findings << KernelFinding{
			code:     'UNRESOLVED_EXTERN_STACK'
			severity: 'WARN'
			detail:   k.stack_unknown_reason
		}
	}
	if k.stack_bytes > 0 {
		sev := if is_zero_stack_probe_kernel(k.name) { 'INFO' } else { 'ERROR' }
		access_note := if k.stl_count > 0 || k.ldl_count > 0 {
			'STL=${k.stl_count} LDL=${k.ldl_count} active'
		} else {
			'STL=0 LDL=0 unused/reserved'
		}
		k.findings << KernelFinding{
			code:     'HIDDEN_STACK_FRAME_LMEM_RISK'
			severity: sev
			detail:   'STACK=${k.stack_bytes}B (LOCAL=${k.local_bytes}B, ${access_note}) allocates per-thread local-memory stack frame'
		}
	} else if k.stl_count > 0 || k.ldl_count > 0 {
		k.findings << KernelFinding{
			code:     'ACTIVE_LOCAL_MEM_SASS'
			severity: 'WARN'
			detail:   'STACK=0B but SASS emits STL=${k.stl_count} LDL=${k.ldl_count}'
		}
	}
	if k.local_bytes > 0 && !is_zero_stack_probe_kernel(k.name) {
		k.findings << KernelFinding{
			code:     'LOCAL_MEM_SPILL_RISK'
			severity: 'ERROR'
			detail:   'LOCAL=${k.local_bytes}B allocates per-thread local memory'
		}
	}

	// 2. Narrow Vector Load Warning
	ldg_tot := k.ldg.total()
	if ldg_tot >= 8 && k.ldg.w128 == 0 && k.ldg.w256 == 0 && k.ldgsts_count == 0 && k.utma_count == 0 {
		narrow := k.ldg.narrow_le64()
		if narrow * 100 >= ldg_tot * 60 {
			pct := narrow * 100 / ldg_tot
			k.findings << KernelFinding{
				code:     'NARROW_VECTOR_LOAD_WARNING'
				severity: 'WARN'
				detail:   '${narrow}/${ldg_tot} (${pct}%) global loads <=64b with 0 128b/256b/LDGSTS/UTMA ops'
			}
		}
	}

	// 3. ISA & Tensor Core Compliance (hard ERROR)
	if (k.wgmma_count > 0 && !prof.allow_wgmma) || (k.tcgen05_count > 0 && !prof.allow_tcgen05) {
		k.findings << KernelFinding{
			code:     'ILLEGAL_ARCH_ISA'
			severity: 'ERROR'
			detail:   'disallowed WGMMA(${k.wgmma_count})/TCGEN05(${k.tcgen05_count}) in ${prof.name}'
		}
	}
	if (k.qmma_count > 0 && !prof.allow_qmma) || (k.omma_count > 0 && !prof.allow_omma) {
		k.findings << KernelFinding{
			code:     'ILLEGAL_ARCH_ISA'
			severity: 'ERROR'
			detail:   'disallowed QMMA(${k.qmma_count})/OMMA(${k.omma_count}) in ${prof.name}'
		}
	}

	// 4. Cache-Policy Hint Audit (advisory on sm_120* streaming compute-heavy kernels)
	mma_tot := k.hmma_count + k.imma_count + k.qmma_count + k.omma_count
	compute_tot := mma_tot + k.dp4a_count + k.fma_count
	if prof.cc_major >= 12 && ldg_tot >= 12 && compute_tot > 0 && k.hint_ef == 0
		&& !is_kv_or_cache_kernel(k.name) {
		k.findings << KernelFinding{
			code:     'MISSING_L2_EVICT_FIRST'
			severity: 'INFO'
			detail:   '${ldg_tot} global loads with compute(${compute_tot}) and 0 .EF cache-policy hints on ${prof.name}'
		}
	}

	// 5. Phase-Ordered Unguarded SMEM Hazard
	if (k.sts.total() > 0 && k.lds.total() > 0 && k.sync_count == 0) || k.has_unguarded_smem_phase {
		k.findings << KernelFinding{
			code:     'UNGUARDED_SMEM_HAZARD'
			severity: 'WARN'
			detail:   'STS(${k.sts.total()}) followed by LDS(${k.lds.total()}) in same sync phase without BAR.SYNC/WARPSYNC/DEPBAR/mbarrier (total sync=${k.sync_count})'
		}
	}

	// 6. Software FP16/BF16 bitmask unpacking loop (hard ERROR)
	if k.has_fp16_exp_mask && k.has_fp16_mant_mask && k.native_fp16_cvt_count == 0 {
		k.findings << KernelFinding{
			code:     'SW_FP16_BIT_LOOP'
			severity: 'ERROR'
			detail:   '0x7c00+0x03ff bitmask unpacking with 0 native H2F/F2FP/I2FP conversions'
		}
	}
}

fn summarize_report(mut rep InspectReport) {
	rep.total_kernels = rep.kernels.len
	for k in rep.kernels {
		if k.occ.limiting_factor == 'barriers' {
			rep.barrier_capped_count++
		}
		if k.occ.limiting_factor == 'regs' && k.occ.next_reg_cliff > 0 {
			rep.reg_cliff_count++
		}
		for f in k.findings {
			match f.severity {
				'ERROR' { rep.error_count++ }
				'WARN' { rep.warn_count++ }
				else { rep.info_count++ }
			}
			match f.code {
				'HIDDEN_STACK_FRAME_LMEM_RISK' { rep.hidden_stack_count++ }
				'ILLEGAL_ARCH_ISA' { rep.illegal_isa_count++ }
				'UNGUARDED_SMEM_HAZARD' { rep.unguarded_smem_count++ }
				'NARROW_VECTOR_LOAD_WARNING' { rep.narrow_load_count++ }
				'SW_FP16_BIT_LOOP' { rep.sw_fp16_count++ }
				'MISSING_L2_EVICT_FIRST' { rep.missing_ef_count++ }
				'UNRESOLVED_EXTERN_STACK' { rep.extern_warn_count++ }
				'ACTIVE_LOCAL_MEM_SASS' { rep.active_lmem_warn_count++ }
				else {}
			}
		}
	}
}

fn shell_quote(s string) string {
	return "'" + s.replace("'", "'\"'\"'") + "'"
}

fn stream_cmd_lines(cmd string, on_line fn (string)) ! {
	fp := C.popen(cmd.str, c'r')
	if fp == unsafe { nil } {
		return error('failed to spawn command: ${cmd}')
	}
	mut buf := [4096]u8{}
	mut partial := ''
	for {
		res := C.fgets(&char(&buf[0]), 4096, fp)
		if res == unsafe { nil } {
			break
		}
		chunk := unsafe { cstring_to_vstring(&char(&buf[0])) }
		if chunk.ends_with('\n') {
			if partial.len > 0 {
				on_line(partial + chunk)
				partial = ''
			} else {
				on_line(chunk)
			}
		} else {
			partial += chunk
		}
	}
	if partial.len > 0 {
		on_line(partial)
	}
	rc := C.pclose(fp)
	if rc != 0 {
		return error('command exited non-zero (${rc}): ${cmd}')
	}
}

struct ResStreamOut {
	state   ResParseState
	err_msg string
}

struct MetaStreamOut {
	state   ElfMetaState
	err_msg string
}

struct SassStreamOut {
	state   SassParseState
	err_msg string
}

fn run_resource_stream(cuobjdump_bin string, path string, target_arch string) ResStreamOut {
	mut st := ResParseState{}
	arch_flag := if target_arch != '' { '-arch ${shell_quote(target_arch)} ' } else { '' }
	cmd := '${shell_quote(cuobjdump_bin)} --dump-resource-usage ${arch_flag}${shell_quote(path)} 2>/dev/null'
	mut st_ref := &st
	stream_cmd_lines(cmd, fn [mut st_ref, target_arch] (line string) {
		st_ref.feed_line(line, target_arch)
	}) or {
		return ResStreamOut{
			err_msg: 'cuobjdump --dump-resource-usage failed for ${path}: ${err}'
		}
	}
	return ResStreamOut{
		state: st
	}
}

fn run_elf_meta_stream(cuobjdump_bin string, path string, target_arch string) MetaStreamOut {
	mut st := ElfMetaState{}
	arch_flag := if target_arch != '' { '-arch ${shell_quote(target_arch)} ' } else { '' }
	cmd := '${shell_quote(cuobjdump_bin)} --dump-elf ${arch_flag}${shell_quote(path)} 2>/dev/null'
	mut st_ref := &st
	stream_cmd_lines(cmd, fn [mut st_ref, target_arch] (line string) {
		st_ref.feed_line(line, target_arch)
	}) or {
		return MetaStreamOut{
			err_msg: 'cuobjdump --dump-elf failed for ${path}: ${err}'
		}
	}
	return MetaStreamOut{
		state: st
	}
}

fn run_sass_stream(cuobjdump_bin string, path string, target_arch string) SassStreamOut {
	mut st := SassParseState{}
	arch_flag := if target_arch != '' { '-arch ${shell_quote(target_arch)} ' } else { '' }
	cmd := '${shell_quote(cuobjdump_bin)} --dump-sass ${arch_flag}${shell_quote(path)} 2>/dev/null'
	mut st_ref := &st
	stream_cmd_lines(cmd, fn [mut st_ref, target_arch] (line string) {
		st_ref.feed_line(line, target_arch)
	}) or {
		st.flush_current()
		return SassStreamOut{
			err_msg: 'cuobjdump --dump-sass failed for ${path}: ${err}'
		}
	}
	st.flush_current()
	return SassStreamOut{
		state: st
	}
}

fn analyze_streams(path string, target_arch string, elf_info ElfBinaryInfo, res ResParseState, meta ElfMetaState, sass SassParseState) !InspectReport {
	mut rep := InspectReport{
		path:        path
		target_arch: canonical_arch_name(target_arch)
		elf:         elf_info
	}
	mut arch_seen := map[string]bool{}
	for a, _ in res.arches {
		arch_seen[a] = true
	}
	for a, _ in meta.arches {
		arch_seen[a] = true
	}
	for a, _ in arch_seen {
		rep.elf.found_arches << a
		if arch_matches_target(a, rep.target_arch) {
			rep.elf.target_arch_matched = true
		}
	}
	rep.elf.found_arches.sort()
	if rep.target_arch == '' && rep.elf.found_arches.len > 0 {
		rep.elf.target_arch_matched = true
	}

	for key in res.order {
		mut kr := res.kernels[key] or { continue }
		if !arch_matches_target(kr.arch, rep.target_arch) {
			continue
		}
		if b := meta.barriers[key] {
			kr.elf_barriers = b
		}
		if mt := meta.max_threads[key] {
			kr.max_threads = mt
		}
		if reason := res.stack_cycle[key] {
			kr.stack_cycle = true
			kr.stack_unknown = true
			kr.stack_unknown_reason = reason
		} else if reason := res.stack_unknown[key] {
			kr.stack_unknown = true
			kr.stack_unknown_reason = reason
		} else if reason := res.stack_extern_warn[key] {
			kr.stack_extern_warn = true
			kr.stack_unknown_reason = reason
		}
		if ss := sass.stats[key] {
			kr.ldg = ss.ldg
			kr.stg = ss.stg
			kr.lds = ss.lds
			kr.sts = ss.sts
			kr.ldgsts_count = ss.ldgsts_count
			kr.utma_count = ss.utma_count
			kr.stl_count = ss.stl_count
			kr.ldl_count = ss.ldl_count
			kr.hmma_count = ss.hmma_count
			kr.imma_count = ss.imma_count
			kr.qmma_count = ss.qmma_count
			kr.omma_count = ss.omma_count
			kr.omma_sf_count = ss.omma_sf_count
			kr.wgmma_count = ss.wgmma_count
			kr.tcgen05_count = ss.tcgen05_count
			kr.dp4a_count = ss.dp4a_count
			kr.fma_count = ss.fma_count
			kr.hint_ef = ss.hint_ef
			kr.hint_el = ss.hint_el
			kr.hint_na = ss.hint_na
			kr.hint_cs = ss.hint_cs
			kr.sync_count = ss.sync_count
			kr.sass_bar_max_id = ss.sass_bar_max_id
			kr.has_unguarded_smem_phase = ss.has_unguarded_smem_phase
			kr.has_fp16_exp_mask = ss.has_fp16_exp_mask
			kr.has_fp16_mant_mask = ss.has_fp16_mant_mask
			kr.native_fp16_cvt_count = ss.native_fp16_cvt_count
		}
		prof := arch_profile(kr.arch) or { arch_profile(rep.target_arch) or { arch_profile('sm_120a')! } }
		finalize_kernel_report(mut kr, prof)
		rep.kernels << kr
	}
	summarize_report(mut rep)
	return rep
}

struct CubinWorkerOut {
mut:
	meta    ElfMetaState
	sass    SassParseState
	err_msg string
}

fn arch_from_cubin_filename(path string, fallback string) string {
	base := os.base(path)
	if base.ends_with('.cubin') {
		stem := base[..base.len - 6]
		if dot := stem.last_index('.') {
			cand := canonical_arch_name(stem[dot + 1..])
			if cand.starts_with('sm_') {
				return cand
			}
		}
	}
	return canonical_arch_name(fallback)
}

fn cubin_worker(cuobjdump_bin string, files []string, fallback_arch string) CubinWorkerOut {
	mut out := CubinWorkerOut{}
	for f in files {
		arch := arch_from_cubin_filename(f, fallback_arch)
		mut meta_ref := &out.meta
		meta_ref.cur_arch = arch
		meta_ref.cur_fn = ''
		meta_ref.cur_attr = ''
		if arch != '' {
			meta_ref.arches[arch] = true
		}
		cmd_meta := '${shell_quote(cuobjdump_bin)} --dump-elf ${shell_quote(f)} 2>/dev/null'
		stream_cmd_lines(cmd_meta, fn [mut meta_ref, arch] (line string) {
			meta_ref.feed_line(line, arch)
		}) or {
			out.err_msg = 'cuobjdump --dump-elf failed for ${f}: ${err}'
			return out
		}

		stream_cubin_sass(cuobjdump_bin, f, arch, mut out.sass) or {
			out.err_msg = '${err}'
			return out
		}
	}
	return out
}

struct CubinSized {
	path string
	size u64
}

struct NativeElfAttempt {
mut:
	handled          bool
	res              ResParseState
	meta             ElfMetaState
	extracted_cubins []string
	cleanup_dir      string
	err_msg          string
}

fn unique_inspect_tmp_dir(prefix string) string {
	tmpl := os.join_path(os.temp_dir(), '${prefix}_XXXXXX')
	mut buf := tmpl.bytes()
	buf << 0
	res := C.mkdtemp(unsafe { &char(&buf[0]) })
	if res == unsafe { nil } {
		return os.join_path(os.temp_dir(), '${prefix}_${os.getpid()}')
	}
	return buf[..buf.len - 1].bytestr()
}

fn append_parsed_cubin_to_states(parsed CudaElfParsed, fallback_arch string, target_arch string, mut res ResParseState, mut meta ElfMetaState) {
	arch := if parsed.arch != '' {
		canonical_arch_name(parsed.arch)
	} else if fallback_arch != '' {
		canonical_arch_name(fallback_arch)
	} else {
		canonical_arch_name(target_arch)
	}
	if arch != '' {
		res.arches[arch] = true
		meta.arches[arch] = true
	}
	for sym_idx in parsed.entry_indices {
		pos := parsed.sym_by_idx[sym_idx] or { continue }
		sym := parsed.symbols[pos]
		key := kernel_key(arch, sym.name)
		dag := parsed.dag_max_stack(sym_idx)
		stack_val := if dag.total_bytes > u64(0x7fffffff) { 0x7fffffff } else { int(dag.total_bytes) }
		loc_val := if sym.local_bytes > u64(0x7fffffff) { 0x7fffffff } else { int(sym.local_bytes) }
		sh_val := if sym.shared_bytes > u64(0x7fffffff) { 0x7fffffff } else { int(sym.shared_bytes) }
		if key !in res.kernels {
			res.order << key
		}
		res.kernels[key] = KernelReport{
			name:             sym.name
			arch:             arch
			regs:             int(sym.regs)
			max_reg_count:    int(sym.max_reg_count)
			stack_bytes:      stack_val
			raw_shared_bytes: sh_val
			local_bytes:      loc_val
		}
		if dag.has_cycle {
			res.stack_cycle[key] = dag.reason
		} else if dag.unknown && dag.externs_only_undef {
			res.stack_extern_warn[key] = dag.reason
		} else if dag.unknown {
			res.stack_unknown[key] = dag.reason
		}
		if sym.num_barriers > 0 {
			meta.barriers[key] = int(sym.num_barriers)
		}
		if sym.max_threads > 0 {
			meta.max_threads[key] = int(sym.max_threads)
		}
	}
}

fn try_native_elf64_populate_with_cuobjdump(abs_path string, target_arch string, cuobjdump_bin string) NativeElfAttempt {
	data := os.read_bytes(abs_path) or {
		return NativeElfAttempt{
			err_msg: 'failed to read ${abs_path}: ${err}'
		}
	}
	mut res := ResParseState{
		arches:            map[string]bool{}
		kernels:           map[string]KernelReport{}
		stack_unknown:     map[string]string{}
		stack_cycle:       map[string]string{}
		stack_extern_warn: map[string]string{}
	}
	mut meta := ElfMetaState{
		barriers:    map[string]int{}
		max_threads: map[string]int{}
		arches:      map[string]bool{}
	}
	if is_ar_archive(data) {
		members := extract_ar_members(data) or {
			return NativeElfAttempt{
				err_msg: 'malformed ar archive ${abs_path}: ${err}'
			}
		}
		mut saw_any := false
		for m in members {
			cubins := extract_fatbin_cubins_from_bytes(m.data) or { continue }
			for c in cubins {
				if c.compressed {
					return NativeElfAttempt{
						handled: false
					}
				}
				if target_arch != '' && c.arch != '' && !arch_matches_target(c.arch, target_arch) {
					continue
				}
				end := c.elf_offset + c.elf_len
				if c.elf_offset < 0 || c.elf_len < 64 || end > m.data.len {
					return NativeElfAttempt{
						err_msg: 'ar member ${m.name} cubin out of bounds'
					}
				}
				parsed := parse_cuda_elf64(m.data[c.elf_offset..end]) or {
					return NativeElfAttempt{
						err_msg: 'failed to parse CUDA ELF64 in ${abs_path}(${m.name}): ${err}'
					}
				}
				append_parsed_cubin_to_states(parsed, c.arch, target_arch, mut res, mut meta)
				saw_any = true
			}
		}
		return NativeElfAttempt{
			handled: saw_any
			res:     res
			meta:    meta
		}
	}
	cubins := extract_fatbin_cubins_from_bytes(data) or {
		return NativeElfAttempt{
			err_msg: 'malformed ELF64/fatbin in ${abs_path}: ${err}'
		}
	}
	if cubins.len == 0 {
		return NativeElfAttempt{
			handled: false
		}
	}
	mut needs_extract := false
	for c in cubins {
		if c.compressed {
			needs_extract = true
			break
		}
	}
	if needs_extract {
		if cuobjdump_bin == '' {
			return NativeElfAttempt{
				handled: false
			}
		}
		tmp_dir := unique_inspect_tmp_dir('es_ci_ext')
		os.mkdir_all(tmp_dir) or {
			return NativeElfAttempt{
				handled: false
			}
		}
		mut ext_args := ['--extract-elf', 'all']
		if target_arch != '' {
			ext_args << '-arch'
			ext_args << target_arch
		}
		ext_args << abs_path
		mut proc := os.new_process(cuobjdump_bin)
		proc.set_work_folder(tmp_dir)
		proc.set_args(ext_args)
		proc.set_redirect_stdio()
		proc.run()
		proc.wait()
		ext_code := proc.code
		proc.close()
		if ext_code != 0 {
			os.rmdir_all(tmp_dir) or {
				eprintln('[es-cuda-inspect] WARN: rmdir ${tmp_dir} failed: ${err}')
			}
			return NativeElfAttempt{
				err_msg: 'cuobjdump --extract-elf failed (rc=${ext_code}) for ${abs_path}'
			}
		}
		entries := os.ls(tmp_dir) or { []string{} }
		mut extracted_paths := []string{}
		for e in entries {
			if !e.ends_with('.cubin') {
				continue
			}
			full := os.join_path(tmp_dir, e)
			cbytes := os.read_bytes(full) or {
				os.rmdir_all(tmp_dir) or {
					eprintln('[es-cuda-inspect] WARN: rmdir ${tmp_dir} failed: ${err}')
				}
				return NativeElfAttempt{
					err_msg: 'failed to read extracted cubin ${e}: ${err}'
				}
			}
			parsed := parse_cuda_elf64(cbytes) or {
				os.rmdir_all(tmp_dir) or {
					eprintln('[es-cuda-inspect] WARN: rmdir ${tmp_dir} failed: ${err}')
				}
				return NativeElfAttempt{
					err_msg: 'failed to parse extracted cubin ${e}: ${err}'
				}
			}
			fb_arch := arch_from_cubin_filename(e, target_arch)
			append_parsed_cubin_to_states(parsed, fb_arch, target_arch, mut res, mut meta)
			extracted_paths << full
		}
		if extracted_paths.len == 0 {
			os.rmdir_all(tmp_dir) or {
				eprintln('[es-cuda-inspect] WARN: rmdir ${tmp_dir} failed: ${err}')
			}
			return NativeElfAttempt{
				handled: false
			}
		}
		return NativeElfAttempt{
			handled:          true
			res:              res
			meta:             meta
			extracted_cubins: extracted_paths
			cleanup_dir:      tmp_dir
		}
	}
	mut matched_any := false
	for c in cubins {
		if target_arch != '' && c.arch != '' && !arch_matches_target(c.arch, target_arch) {
			continue
		}
		end := c.elf_offset + c.elf_len
		if c.elf_offset < 0 || c.elf_len < 64 || end > data.len {
			return NativeElfAttempt{
				err_msg: 'embedded cubin slice out of bounds in ${abs_path}'
			}
		}
		parsed := parse_cuda_elf64(data[c.elf_offset..end]) or {
			return NativeElfAttempt{
				err_msg: 'failed to parse CUDA ELF64 metadata in ${abs_path}: ${err}'
			}
		}
		append_parsed_cubin_to_states(parsed, c.arch, target_arch, mut res, mut meta)
		matched_any = true
	}
	if !matched_any {
		return NativeElfAttempt{
			handled: false
		}
	}
	return NativeElfAttempt{
		handled: true
		res:     res
		meta:    meta
	}
}

fn run_cuobjdump_inspect(path string, target_arch string, cuobjdump_bin string) !InspectReport {
	elf_info := inspect_elf_binary(path)
	if elf_info.error_msg != '' {
		return error(elf_info.error_msg)
	}
	abs_path := os.real_path(path)
	native := try_native_elf64_populate_with_cuobjdump(abs_path, target_arch, cuobjdump_bin)
	if native.err_msg != '' {
		return error(native.err_msg)
	}
	if native.handled {
		mut res_state := native.res
		mut sass := SassParseState{}
		mut inspect_err := ''
		if native.res.order.len > 0 && !abs_path.ends_with('.a') {
			if native.extracted_cubins.len > 0 {
				for cubin_p in native.extracted_cubins {
					c_arch := arch_from_cubin_filename(cubin_p, target_arch)
					inspect_extracted_cubin_sass(cuobjdump_bin, cubin_p, c_arch, mut res_state, mut sass) or {
						inspect_err = '${err}'
						break
					}
				}
			} else {
				run_combined_res_sass_stream(cuobjdump_bin, abs_path, target_arch, false, mut res_state, mut sass) or {
					inspect_err = '${err}'
				}
			}
		}
		if native.cleanup_dir != '' {
			os.rmdir_all(native.cleanup_dir) or {
				eprintln('[es-cuda-inspect] WARN: rmdir ${native.cleanup_dir} failed: ${err}')
			}
		}
		if inspect_err != '' {
			return error(inspect_err)
		}
		sass.flush_current()
		return analyze_streams(path, target_arch, elf_info, res_state, native.meta, sass)
	}
	t_res := spawn run_resource_stream(cuobjdump_bin, abs_path, target_arch)

	// Extract cubins and inspect ELF metadata + SASS in parallel across CPU cores.
	mut meta := ElfMetaState{}
	mut sass := SassParseState{}
	mut used_parallel_cubins := false

	if elf_info.has_fatbin_magic && !elf_info.is_standalone_cubin {
		tmp_dir := unique_inspect_tmp_dir('es_cuda_inspect')
		os.mkdir_all(tmp_dir) or {
			_ = t_res.wait()
			return error('failed to create temp dir ${tmp_dir}: ${err}')
		}
		defer {
			os.rmdir_all(tmp_dir) or {
				eprintln('[es-cuda-inspect] WARN: rmdir ${tmp_dir} failed: ${err}')
			}
		}
		mut ext_args := ['--extract-elf', 'all']
		if target_arch != '' {
			ext_args << '-arch'
			ext_args << target_arch
		}
		ext_args << abs_path
		mut proc := os.new_process(cuobjdump_bin)
		proc.set_work_folder(tmp_dir)
		proc.set_args(ext_args)
		proc.set_redirect_stdio()
		proc.run()
		proc.wait()
		ext_code := proc.code
		proc.close()
		if ext_code != 0 {
			_ = t_res.wait()
			return error('cuobjdump --extract-elf failed (rc=${ext_code}) for ${abs_path}')
		}
		if ext_code == 0 {
			entries := os.ls(tmp_dir) or { []string{} }
			mut sized := []CubinSized{cap: entries.len}
			for e in entries {
				if e.ends_with('.cubin') {
					full := os.join_path(tmp_dir, e)
					sized << CubinSized{
						path: full
						size: os.file_size(full)
					}
				}
			}
			if sized.len > 0 {
				// LPT scheduling: sort largest cubins first and assign to lightest worker bucket.
				sized.sort(a.size > b.size)
				used_parallel_cubins = true
				n_cpus := runtime.nr_cpus()
				hard_cap := if n_cpus > 2 { (n_cpus - 1) / 2 } else { 1 }
				mut max_w := 2
				if max_w > hard_cap {
					max_w = hard_cap
				}
				env_raw := os.getenv('ESV_CUDA_INSPECT_JOBS').trim_space()
				if env_raw.len > 0 {
					env_j := env_raw.int()
					if env_j > 0 && env_j.str() == env_raw {
						max_w = if env_j < hard_cap { env_j } else { hard_cap }
					}
				}
				if max_w < 1 {
					max_w = 1
				}
				n_workers := if sized.len < max_w { sized.len } else { max_w }
				mut buckets := [][]string{len: n_workers}
				mut loads := []u64{len: n_workers}
				for item in sized {
					mut min_w := 0
					for w := 1; w < n_workers; w++ {
						if loads[w] < loads[min_w] {
							min_w = w
						}
					}
					buckets[min_w] << item.path
					loads[min_w] += item.size
				}
				mut handles := []thread CubinWorkerOut{cap: n_workers}
				for w := 0; w < n_workers; w++ {
					handles << spawn cubin_worker(cuobjdump_bin, buckets[w], target_arch)
				}
				for h in handles {
					wout := h.wait()
					if wout.err_msg != '' {
						_ = t_res.wait()
						return error(wout.err_msg)
					}
					for a, _ in wout.meta.arches {
						meta.arches[a] = true
					}
					for k, v in wout.meta.barriers {
						if v > meta.barriers[k] {
							meta.barriers[k] = v
						}
					}
					for k, v in wout.meta.max_threads {
						if v > 0 {
							meta.max_threads[k] = v
						}
					}
					for k, v in wout.sass.stats {
						sass.stats[k] = v
					}
				}
			}
		}
	}

	if !used_parallel_cubins {
		t_meta := spawn run_elf_meta_stream(cuobjdump_bin, abs_path, target_arch)
		t_sass := spawn run_sass_stream(cuobjdump_bin, abs_path, target_arch)
		meta_out := t_meta.wait()
		sass_out := t_sass.wait()
		if meta_out.err_msg != '' {
			_ = t_res.wait()
			return error(meta_out.err_msg)
		}
		if sass_out.err_msg != '' {
			_ = t_res.wait()
			return error(sass_out.err_msg)
		}
		meta = meta_out.state
		sass = sass_out.state
	}

	res_out := t_res.wait()
	if res_out.err_msg != '' {
		return error(res_out.err_msg)
	}
	return analyze_streams(path, target_arch, elf_info, res_out.state, meta, sass)
}
