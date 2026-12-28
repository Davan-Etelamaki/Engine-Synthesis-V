// Unit tests for tools/cuda_inspect/elf_nvinfo.v: verifies pure in-process
// ELF64 .nv.info, .nv.local, .nv.shared, callgraph, prototype, fatbin v1
// overlap scanning, 0xffffffff sentinel & cycle rejection, malformed/overflow
// bounds guards, batch receipt parity, and real sm_120 object parity vs cuobjdump.
module main

import os

fn push_u16_le(mut out []u8, v u16) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
}

fn push_u32_le(mut out []u8, v u32) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
}

fn push_u64_le(mut out []u8, v u64) {
	push_u32_le(mut out, u32(v & 0xffffffff))
	push_u32_le(mut out, u32(v >> 32))
}

fn append_attr_sval(mut sec []u8, attr u8, payload []u8) {
	sec << eifmt_sval
	sec << attr
	push_u16_le(mut sec, u16(payload.len))
	sec << payload
	for (sec.len % 4) != 0 {
		sec << 0
	}
}

fn append_attr_sym_u32(mut sec []u8, attr u8, sym_idx u32, val u32) {
	mut p := []u8{}
	push_u32_le(mut p, sym_idx)
	push_u32_le(mut p, val)
	append_attr_sval(mut sec, attr, p)
}

fn append_attr_u32(mut sec []u8, attr u8, val u32) {
	mut p := []u8{}
	push_u32_le(mut p, val)
	append_attr_sval(mut sec, attr, p)
}

struct SyntheticSec {
	name    string
	sh_type u32
	sh_link u32
	sh_info u32
	sh_ent  u64
	data    []u8
}

struct SyntheticSym {
	name     string
	st_info  u8
	st_other u8
	st_shndx u16
}

fn build_strtab(items []string) ([]u8, map[string]u32) {
	mut tbl := [u8(0)]
	mut offs := map[string]u32{}
	for s in items {
		offs[s] = u32(tbl.len)
		tbl << s.bytes()
		tbl << 0
	}
	return tbl, offs
}

fn build_cuda_elf64_fixture(e_flags u32, syms []SyntheticSym, extra_secs []SyntheticSec) []u8 {
	mut sym_names := []string{}
	for sym in syms {
		if sym.name.len > 0 {
			sym_names << sym.name
		}
	}
	strtab, sym_offs := build_strtab(sym_names)
	mut symtab := []u8{}
	// Symbol 0: null symbol
	for _ in 0 .. 24 {
		symtab << 0
	}
	for sym in syms {
		no := if sym.name.len > 0 { sym_offs[sym.name] or { u32(0) } } else { u32(0) }
		push_u32_le(mut symtab, no)
		symtab << sym.st_info
		symtab << sym.st_other
		push_u16_le(mut symtab, sym.st_shndx)
		push_u64_le(mut symtab, 0) // st_value
		push_u64_le(mut symtab, 0) // st_size
	}
	mut sec_names := ['.shstrtab', '.strtab', '.symtab']
	for s in extra_secs {
		sec_names << s.name
	}
	shstrtab, sh_offs := build_strtab(sec_names)
	mut secs := [
		SyntheticSec{
			name:    ''
			sh_type: 0
		},
		SyntheticSec{
			name:    '.shstrtab'
			sh_type: elf_sht_strtab
			data:    shstrtab
		},
		SyntheticSec{
			name:    '.strtab'
			sh_type: elf_sht_strtab
			data:    strtab
		},
		SyntheticSec{
			name:    '.symtab'
			sh_type: elf_sht_symtab
			sh_link: 2
			sh_ent:  24
			data:    symtab
		},
	]
	secs << extra_secs
	mut buf := []u8{len: 64, init: 0}
	mut sec_file_offs := []u64{len: secs.len}
	for i, s in secs {
		if s.sh_type == 0 || s.sh_type == 8 || s.data.len == 0 {
			sec_file_offs[i] = 0
			continue
		}
		for (buf.len % 8) != 0 {
			buf << 0
		}
		sec_file_offs[i] = u64(buf.len)
		buf << s.data
	}
	for (buf.len % 8) != 0 {
		buf << 0
	}
	shoff := u64(buf.len)
	for i, s in secs {
		no := if s.name.len > 0 { sh_offs[s.name] or { u32(0) } } else { u32(0) }
		push_u32_le(mut buf, no)
		push_u32_le(mut buf, s.sh_type)
		push_u64_le(mut buf, 0)
		push_u64_le(mut buf, 0)
		push_u64_le(mut buf, sec_file_offs[i])
		push_u64_le(mut buf, u64(s.data.len))
		push_u32_le(mut buf, s.sh_link)
		push_u32_le(mut buf, s.sh_info)
		push_u64_le(mut buf, 8)
		push_u64_le(mut buf, s.sh_ent)
	}
	buf[0] = 0x7f
	buf[1] = `E`
	buf[2] = `L`
	buf[3] = `F`
	buf[4] = 2
	buf[5] = 1
	buf[6] = 1
	buf[16] = 2 // ET_EXEC
	buf[18] = 190 // EM_CUDA
	buf[40] = u8(shoff & 0xff)
	buf[41] = u8((shoff >> 8) & 0xff)
	buf[42] = u8((shoff >> 16) & 0xff)
	buf[43] = u8((shoff >> 24) & 0xff)
	buf[48] = u8(e_flags & 0xff)
	buf[49] = u8((e_flags >> 8) & 0xff)
	buf[50] = u8((e_flags >> 16) & 0xff)
	buf[51] = u8((e_flags >> 24) & 0xff)
	buf[58] = 64
	buf[60] = u8(secs.len & 0xff)
	buf[61] = u8((secs.len >> 8) & 0xff)
	buf[62] = 1 // .shstrtab
	return buf
}

fn wrap_fatbin_v1_uncompressed(cubin []u8, arch_num u32, prefix_pad int, ent_hdr_sz u32) []u8 {
	mut out := []u8{len: prefix_pad, init: 0xaa}
	out << [u8(0x50), 0xed, 0x55, 0xba, 0x01, 0x00, 0x10, 0x00]
	fat_sz := u64(ent_hdr_sz) + u64(cubin.len)
	push_u64_le(mut out, fat_sz)
	mut ent := []u8{len: int(ent_hdr_sz), init: 0}
	ent[0] = 2 // kind = ELF
	ent[2] = 1
	ent[3] = 1
	ent[4] = u8(ent_hdr_sz & 0xff)
	ent[5] = u8((ent_hdr_sz >> 8) & 0xff)
	pl := u64(cubin.len)
	for i := 0; i < 8; i++ {
		ent[8 + i] = u8((pl >> (8 * i)) & 0xff)
	}
	ent[28] = u8(arch_num & 0xff)
	ent[29] = u8((arch_num >> 8) & 0xff)
	out << ent
	out << cubin
	return out
}

fn test_bounded_nvinfo_local_callgraph_and_prototype() {
	mut nvinfo := []u8{}
	append_attr_sym_u32(mut nvinfo, eiattr_regcount, 1, 48)
	append_attr_sym_u32(mut nvinfo, eiattr_frame_size, 1, 32)
	append_attr_sym_u32(mut nvinfo, eiattr_min_stack_size, 1, 96)
	append_attr_sym_u32(mut nvinfo, eiattr_max_stack_size, 1, 144)
	append_attr_sym_u32(mut nvinfo, eiattr_frame_size, 2, 64)

	mut nvinfo_fn := []u8{}
	append_attr_u32(mut nvinfo_fn, eiattr_crs_stack_size, 16)
	nvinfo_fn << [eifmt_bval, eiattr_num_barriers, 4, 0]
	mut th_p := []u8{}
	push_u32_le(mut th_p, 128)
	push_u32_le(mut th_p, 2)
	push_u32_le(mut th_p, 1)
	append_attr_sval(mut nvinfo_fn, eiattr_max_threads, th_p)

	mut cg := []u8{}
	push_u32_le(mut cg, 0)
	push_u32_le(mut cg, cg_marker_direct)
	push_u32_le(mut cg, 1)
	push_u32_le(mut cg, 2)
	push_u32_le(mut cg, 0)
	push_u32_le(mut cg, cg_marker_end)

	mut proto := []u8{}
	push_u32_le(mut proto, 1)
	push_u32_le(mut proto, 100)

	elf := build_cuda_elf64_fixture(0x6007802, [
		SyntheticSym{ name: 'entry_k', st_info: 2, st_other: 0x10, st_shndx: 4 },
		SyntheticSym{ name: 'helper_d', st_info: 2, st_other: 0x00, st_shndx: 4 },
	], [
		SyntheticSec{ name: '.nv.info', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvinfo },
		SyntheticSec{ name: '.nv.info.entry_k', sh_type: elf_sht_cuda_info, sh_link: 3, sh_info: 4, data: nvinfo_fn },
		SyntheticSec{ name: '.nv.local.entry_k', sh_type: 8, data: []u8{len: 24} },
		SyntheticSec{ name: '.nv.shared.entry_k', sh_type: 8, data: []u8{len: 1024} },
		SyntheticSec{ name: '.nv.callgraph', sh_type: elf_sht_cuda_callgraph, sh_link: 3, sh_ent: 8, data: cg },
		SyntheticSec{ name: '.nv.prototype', sh_type: elf_sht_cuda_prototype, sh_link: 3, sh_ent: 8, data: proto },
	])
	// NOBITS section size is read from data.len in our fixture helper; verify exact parsing!
	parsed := parse_cuda_elf64(elf) or { panic(err.msg()) }
	assert parsed.arch == 'sm_120a'
	assert parsed.entry_indices == [u32(1)]
	assert parsed.has_callgraph_section
	assert parsed.has_prototype_section
	assert parsed.prototype_count == 1
	sym := parsed.symbols[parsed.sym_by_idx[1]]
	assert sym.is_entry
	assert sym.regs == 48
	assert sym.frame_size == 32
	assert sym.min_stack_size == 96
	assert sym.max_stack_size == 144
	assert sym.crs_stack_size == 16
	assert sym.num_barriers == 4
	assert sym.max_threads == 256
	assert sym.local_bytes == 24
	assert sym.shared_bytes == 1024
	dag := parsed.dag_max_stack(1)
	assert !dag.unknown
	assert !dag.has_cycle
	assert dag.total_bytes == 144 // max(32+16+64=112, 144, 96)

	// Verify local memory triggers hard ERROR in finalize_kernel_report.
	mut kr := KernelReport{
		name:        sym.name
		arch:        'sm_120a'
		regs:        int(sym.regs)
		local_bytes: int(sym.local_bytes)
	}
	prof := arch_profile('sm_120a') or { panic(err.msg()) }
	finalize_kernel_report(mut kr, prof)
	assert has_finding(kr, 'LOCAL_MEM_SPILL_RISK')
}

fn test_unknown_sentinel_externs_and_callgraph_cycle_rejected_loudly() {
	// 0xffffffff sentinel on frame/min/max/crs + EIATTR_EXTERNS must never read as 0.
	sentinels := [eiattr_frame_size, eiattr_min_stack_size, eiattr_max_stack_size]
	for attr in sentinels {
		mut nvi := []u8{}
		append_attr_sym_u32(mut nvi, attr, 1, cuda_unknown_stack_sentinel)
		elf := build_cuda_elf64_fixture(0x6007802, [
			SyntheticSym{ name: 'k_unk', st_info: 2, st_other: 0x10, st_shndx: 4 },
		], [
			SyntheticSec{ name: '.nv.info', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvi },
		])
		p := parse_cuda_elf64(elf) or { panic(err.msg()) }
		assert p.has_unknown_stack
		dag := p.dag_max_stack(1)
		assert dag.unknown
		assert dag.reason.contains('0xffffffff')
	}
	mut nvi_crs := []u8{}
	append_attr_u32(mut nvi_crs, eiattr_crs_stack_size, cuda_unknown_stack_sentinel)
	elf_crs := build_cuda_elf64_fixture(0x6007802, [
		SyntheticSym{ name: 'k_crs', st_info: 2, st_other: 0x10, st_shndx: 4 },
	], [
		SyntheticSec{ name: '.nv.info.k_crs', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvi_crs },
	])
	p_crs := parse_cuda_elf64(elf_crs) or { panic(err.msg()) }
	assert p_crs.dag_max_stack(1).unknown

	mut nvi_ext := []u8{}
	mut ext_p := []u8{}
	push_u32_le(mut ext_p, 7)
	append_attr_sval(mut nvi_ext, eiattr_externs, ext_p)
	elf_ext := build_cuda_elf64_fixture(0x6007802, [
		SyntheticSym{ name: 'k_ext', st_info: 2, st_other: 0x10, st_shndx: 4 },
	], [
		SyntheticSec{ name: '.nv.info.k_ext', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvi_ext },
	])
	p_ext := parse_cuda_elf64(elf_ext) or { panic(err.msg()) }
	dag_ext := p_ext.dag_max_stack(1)
	assert dag_ext.unknown && !dag_ext.externs_only_undef
	assert dag_ext.reason.contains('EIATTR_EXTERNS')

	// Relocatable SHN_UNDEF extern still reports unknown=true in dag_max_stack and emits WARN loudly.
	mut nvi_undef := []u8{}
	mut undef_p := []u8{}
	push_u32_le(mut undef_p, 2)
	append_attr_sval(mut nvi_undef, eiattr_externs, undef_p)
	elf_undef := build_cuda_elf64_fixture(0x6007802, [
		SyntheticSym{ name: 'k_ext_u', st_info: 2, st_other: 0x10, st_shndx: 4 },
		SyntheticSym{ name: 'ext_intrinsic', st_info: 2, st_other: 0x00, st_shndx: 0 },
	], [
		SyntheticSec{ name: '.nv.info.k_ext_u', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvi_undef },
	])
	p_undef := parse_cuda_elf64(elf_undef) or { panic(err.msg()) }
	dag_undef := p_undef.dag_max_stack(1)
	assert dag_undef.unknown && dag_undef.externs_only_undef
	assert dag_undef.unresolved_callees == ['ext_intrinsic']

	// Two-node callgraph cycle (1 -> 2 -> 1) must terminate and flag has_cycle=true.
	mut cg := []u8{}
	push_u32_le(mut cg, 0)
	push_u32_le(mut cg, cg_marker_direct)
	push_u32_le(mut cg, 1)
	push_u32_le(mut cg, 2)
	push_u32_le(mut cg, 2)
	push_u32_le(mut cg, 1)
	elf_cyc := build_cuda_elf64_fixture(0x6007802, [
		SyntheticSym{ name: 'k_a', st_info: 2, st_other: 0x10, st_shndx: 4 },
		SyntheticSym{ name: 'k_b', st_info: 2, st_other: 0x00, st_shndx: 4 },
	], [
		SyntheticSec{ name: '.nv.callgraph', sh_type: elf_sht_cuda_callgraph, sh_link: 3, sh_ent: 8, data: cg },
	])
	p_cyc := parse_cuda_elf64(elf_cyc) or { panic(err.msg()) }
	dag_cyc := p_cyc.dag_max_stack(1)
	assert dag_cyc.has_cycle && dag_cyc.unknown
	mut kr := KernelReport{
		name:                 'k_a'
		arch:                 'sm_120a'
		stack_cycle:          true
		stack_unknown:        true
		stack_unknown_reason: dag_cyc.reason
	}
	prof := arch_profile('sm_120a') or { panic(err.msg()) }
	finalize_kernel_report(mut kr, prof)
	assert has_finding(kr, 'CALLGRAPH_STACK_CYCLE')
}

fn test_fatbin_v1_overlap_window_and_malformed_inputs_no_panic() {
	inner := build_cuda_elf64_fixture(0x6007802, [
		SyntheticSym{ name: 'k_fb', st_info: 2, st_other: 0x10, st_shndx: 4 },
	], [])
	// Place fatbin headers straddling the 4096-byte scan window boundary (4093 and 4095).
	for off in [13, 4093, 4095] {
		wrapped_i := wrap_fatbin_v1_uncompressed(inner, 120, off, 0x78)
		offs_i := scan_fatbin_v1_offsets(wrapped_i, 0, wrapped_i.len)
		assert offs_i == [off]
		ents_i := parse_fatbin_container_entries(wrapped_i, off, wrapped_i.len) or { panic(err.msg()) }
		assert ents_i.len == 1 && !ents_i[0].compressed && ents_i[0].arch == 'sm_120a'
		parsed_i := parse_cuda_elf64(wrapped_i[ents_i[0].elf_offset..ents_i[0].elf_offset + ents_i[0].elf_len]) or {
			panic(err.msg())
		}
		assert parsed_i.entry_indices == [u32(1)]
	}
	wrapped := wrap_fatbin_v1_uncompressed(inner, 120, 4093, 0x78)

	// 4-byte-only magic without fatbin v1 version/header_size must NOT match.
	mut fake_magic := []u8{len: 256, init: 0}
	fake_magic[13] = 0x50
	fake_magic[14] = 0xed
	fake_magic[15] = 0x55
	fake_magic[16] = 0xba
	fake_magic[17] = 0x02
	assert scan_fatbin_v1_offsets(fake_magic, 0, fake_magic.len).len == 0

	// Truncated and integer-overflow inputs must fail cleanly without panicking.
	for bad in [
		[]u8{},
		[u8(0x7f), `E`, `L`, `F`],
		wrapped[..4115],
		build_cuda_elf64_fixture(0x6007802, [], [
			SyntheticSec{ name: '.nv.info', sh_type: elf_sht_cuda_info, data: [eifmt_sval, eiattr_frame_size, 0xff, 0xff, 1, 2] },
		]),
	] {
		mut rejected := false
		if bad.len >= 16 && is_fatbin_v1_sig8(bad, 0, bad.len) {
			parse_fatbin_container_entries(bad, 0, bad.len) or { rejected = true }
		} else {
			parse_cuda_elf64(bad) or { rejected = true }
		}
		assert rejected
	}
	// Checked arithmetic overflow guard.
	assert checked_add_u64(u64_max_val, 1) == none
	assert checked_mul_u64(u64_max_val, 2) == none
}

fn test_real_sm120_objects_parity_vs_cuobjdump() {
	cuobjdump_bin := find_cuobjdump_bin() or { panic(err.msg()) }
	repo_root := os.dir(os.dir(os.dir(@FILE)))
	targets := [
		'build/obj/sm_120/common/es_cast.o',
		'build/obj/sm_120/common/es_lmhead_fused_nvfp4.o',
		'build/obj/sm_120/common/es_graph_switch_dma.o',
		'build/obj/sm_120/gdn/gdn_kv_lossless_codec_wave6.o',
	]
	for rel in targets {
		path := os.join_path(repo_root, rel)
		assert os.is_file(path)
		native := try_native_elf64_populate_with_cuobjdump(path, 'sm_120a', cuobjdump_bin)
		if native.cleanup_dir != '' {
			os.rmdir_all(native.cleanup_dir) or {
				eprintln('[elf_nvinfo_test] WARN: rmdir ${native.cleanup_dir} failed: ${err}')
			}
		}
		assert native.err_msg == ''
		assert native.handled
		ref := run_resource_stream(cuobjdump_bin, path, 'sm_120a')
		assert ref.err_msg == ''
		ref_meta := run_elf_meta_stream(cuobjdump_bin, path, 'sm_120a')
		assert ref_meta.err_msg == ''
		assert native.res.order.len == ref.state.order.len
		for key in ref.state.order {
			r := ref.state.kernels[key] or { panic('missing ref ${key}') }
			n := native.res.kernels[key] or { panic('missing native ${key} in ${rel}') }
			assert n.regs == r.regs
			assert n.stack_bytes == r.stack_bytes
			assert n.raw_shared_bytes == r.raw_shared_bytes
			assert n.local_bytes == r.local_bytes
			if rb := ref_meta.state.barriers[key] {
				assert native.meta.barriers[key] == rb
			}
			if rmt := ref_meta.state.max_threads[key] {
				assert native.meta.max_threads[key] == rmt
			}
		}
	}
	// Receipt v3 parser and domain-separated fatbin cache-key round-trip parity.
	v3_sample := 'v=3 kernels=48 err=0 warn=54 bc=0 arch=sm_120a max_reg=96 max_stack=0 max_local=0 w_isa=0 w_stack=0 w_smem=2 w_narrow=52 w_fp16=0 w_ef=0 w_extern=0 w_lmem=0\n'
	r3 := parse_batch_receipt_v3(v3_sample) or { panic('v3 receipt parse failed') }
	assert r3.kernels == 48 && r3.err == 0 && r3.warn == 54 && r3.bc == 0 && r3.w_narrow == 52 && r3.w_smem == 2
	assert parse_batch_receipt_v3('v=3 kernels=1 err=-1 warn=0 bc=0 arch=sm_120a max_reg=0 max_stack=0 max_local=0 w_isa=0 w_stack=0 w_smem=0 w_narrow=0 w_fp16=0 w_ef=0 w_extern=0 w_lmem=0') == none
	assert parse_batch_receipt_v3('v=2 kernels=48 err=0 warn=54 bc=0 arch=sm_120a max_reg=96 max_stack=0 max_local=0 w_isa=0 w_stack=0 w_smem=2 w_narrow=52 w_fp16=0 w_ef=0 w_extern=0 w_lmem=0\n') == none
	assert parse_batch_receipt_v3('kernels=48 err=0 warn=54 bc=0\n') == none
	assert batch_receipt_key_v3('fatbin', 'a', 'b', 'sm_120a') == sha256_bytes_hex('v3:fatbin:a:b:sm_120a'.bytes())
	assert batch_receipt_key_v3('fatbin', 'a', 'b', 'sm_120a') != batch_receipt_key_v3('full', 'a', 'b', 'sm_120a')
	assert batch_receipt_key_v3('fatbin', 'a', 'b', 'sm_120a') != batch_receipt_key_v3('fatbin', 'a', 'b', 'sm_89')
	assert batch_receipt_key_v3('fatbin', 'a', 'b', 'sm_120a') != batch_receipt_key_v3('fatbin', 'a', 'c', 'sm_120a')
}

fn build_host_elf_with_fatbin_fixture(host_text []u8, fatbin_bytes []u8, seg_bytes []u8) []u8 {
	// Minimal x86_64 ELF64 (e_machine=62) containing host .text, .nv_fatbin,
	// optional .nvFatBinSegment, and .shstrtab.
	mut secs := []SyntheticSec{}
	secs << SyntheticSec{
		name:    '.text'
		sh_type: 1
		data:    host_text
	}
	secs << SyntheticSec{
		name:    '.nv_fatbin'
		sh_type: 1
		data:    fatbin_bytes
	}
	if seg_bytes.len > 0 {
		secs << SyntheticSec{
			name:    '.nvFatBinSegment'
			sh_type: 1
			data:    seg_bytes
		}
	}
	mut elf := build_cuda_elf64_fixture(0, [], secs)
	// Patch e_machine from CUDA (190) to x86_64 (62).
	elf[18] = 62
	elf[19] = 0
	return elf
}

fn test_fatbin_v3_receipt_key_host_invariant_and_device_sensitive() {
	inner := build_cuda_elf64_fixture(0x6007802, [], [
		SyntheticSec{ name: '.nv.info', sh_type: elf_sht_cuda_info, data: []u8{} },
	])
	fb := wrap_fatbin_v1_uncompressed(inner, 120, 0, 0x78)
	seg := [u8(0xb1), 0x43, 0x62, 0x46, 0x01, 0x00, 0x00, 0x00]

	base := build_host_elf_with_fatbin_fixture([u8(0x90), 0x90, 0xc3], fb, seg)
	host_mut_1b := build_host_elf_with_fatbin_fixture([u8(0x90), 0xcc, 0xc3], fb, seg)
	host_grown := build_host_elf_with_fatbin_fixture([u8(0x90), 0x90, 0x90, 0x90, 0x90, 0xc3], fb, seg)

	mut fb_mut := fb.clone()
	fb_mut[fb_mut.len - 1] ^= 0x01
	dev_mut_1b := build_host_elf_with_fatbin_fixture([u8(0x90), 0x90, 0xc3], fb_mut, seg)

	mut seg_mut := seg.clone()
	seg_mut[0] ^= 0x01
	seg_mut_1b := build_host_elf_with_fatbin_fixture([u8(0x90), 0x90, 0xc3], fb, seg_mut)

	m_base, s_base := object_cache_content_sha256(base)
	m_h1, s_h1 := object_cache_content_sha256(host_mut_1b)
	m_hg, s_hg := object_cache_content_sha256(host_grown)
	m_d1, s_d1 := object_cache_content_sha256(dev_mut_1b)
	m_sg, s_sg := object_cache_content_sha256(seg_mut_1b)
	assert m_base == 'fatbin' && m_h1 == 'fatbin' && m_hg == 'fatbin' && m_d1 == 'fatbin' && m_sg == 'fatbin'

	k_base := batch_receipt_key_v3(m_base, s_base, 'bin1', 'sm_120a')
	// (a) Host-only 1-byte edit and host growth shifting .nv_fatbin sh_off preserve exact key.
	assert batch_receipt_key_v3(m_h1, s_h1, 'bin1', 'sm_120a') == k_base
	assert batch_receipt_key_v3(m_hg, s_hg, 'bin1', 'sm_120a') == k_base
	// (b) 1-byte mutation inside .nv_fatbin or .nvFatBinSegment MUST change the key.
	assert batch_receipt_key_v3(m_d1, s_d1, 'bin1', 'sm_120a') != k_base
	assert batch_receipt_key_v3(m_sg, s_sg, 'bin1', 'sm_120a') != k_base

	// End-to-end cache hit/miss via hash_and_lookup_worker on real temp files.
	tmp_dir := os.join_path(os.temp_dir(), 'es_ci_v3_fb_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err.msg()) }
	defer {
		os.rmdir_all(tmp_dir) or {
			eprintln('[elf_nvinfo_test] WARN: rmdir ${tmp_dir} failed: ${err}')
		}
	}
	obj_path := os.join_path(tmp_dir, 'fixture.o')
	os.write_file_array(obj_path, base) or { panic(err.msg()) }
	cache_path := os.join_path(tmp_dir, 'spills_ci_v3_obj_${k_base}.ok')
	os.write_file(cache_path, 'v=3 kernels=1 err=0 warn=0 bc=0 arch=sm_120a max_reg=32 max_stack=0 max_local=0 w_isa=0 w_stack=0 w_smem=0 w_narrow=0 w_fp16=0 w_ef=0 w_extern=0 w_lmem=0\n') or {
		panic(err.msg())
	}
	// Host-mutated object hits cached v3 receipt.
	os.write_file_array(obj_path, host_grown) or { panic(err.msg()) }
	hit_res := hash_and_lookup_worker([HashLookupItem{ idx: 0, obj_path: obj_path }], 'bin1', 'sm_120a', tmp_dir)
	assert hit_res.len == 1 && hit_res[0].hit && hit_res[0].cache_path == cache_path
	// Device-mutated object misses cached v3 receipt and forces rescan.
	os.write_file_array(obj_path, dev_mut_1b) or { panic(err.msg()) }
	miss_res := hash_and_lookup_worker([HashLookupItem{ idx: 0, obj_path: obj_path }], 'bin1', 'sm_120a', tmp_dir)
	assert miss_res.len == 1 && !miss_res[0].hit && miss_res[0].cache_path != cache_path

	// Standalone cubin (no .nv_fatbin wrapper) and host-only .o fall back to full-file hash.
	m_cubin, s_cubin := object_cache_content_sha256(inner)
	assert m_cubin == 'full' && s_cubin == sha256_bytes_hex(inner)
	host_only := build_host_elf_with_fatbin_fixture([u8(0xc3)], []u8{}, []u8{})
	m_ho, s_ho := object_cache_content_sha256(host_only)
	assert m_ho == 'full' && s_ho == sha256_bytes_hex(host_only)
}
