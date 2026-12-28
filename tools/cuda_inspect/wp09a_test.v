// Unit tests for WP-09a tools/cuda_inspect upgrades: sm_120f distinction,
// .nv.compat sm_120 vs sm_120a, ar archive parsing, multi-arch & compressed
// cubin native ELF64 parsing, EIATTR_MAXREG_COUNT, STL/LDL vs unused STACK,
// mangled_stem(), spill baseline ratchet, and CUDA perf_lint checks.
module main

import os

fn w9_u16_le(mut out []u8, v u16) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
}

fn w9_u32_le(mut out []u8, v u32) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
}

fn w9_u64_le(mut out []u8, v u64) {
	w9_u32_le(mut out, u32(v & 0xffffffff))
	w9_u32_le(mut out, u32(v >> 32))
}

fn w9_append_sval(mut sec []u8, attr u8, payload []u8) {
	sec << eifmt_sval
	sec << attr
	w9_u16_le(mut sec, u16(payload.len))
	sec << payload
	for (sec.len % 4) != 0 {
		sec << 0
	}
}

struct W9Sec {
	name    string
	sh_type u32
	sh_link u32
	sh_info u32
	sh_ent  u64
	data    []u8
}

struct W9Sym {
	name     string
	st_info  u8
	st_other u8
	st_shndx u16
}

fn w9_strtab(items []string) ([]u8, map[string]u32) {
	mut tbl := [u8(0)]
	mut offs := map[string]u32{}
	for s in items {
		offs[s] = u32(tbl.len)
		tbl << s.bytes()
		tbl << 0
	}
	return tbl, offs
}

fn w9_build_elf(e_flags u32, syms []W9Sym, extra_secs []W9Sec) []u8 {
	mut sn := []string{}
	for sym in syms {
		if sym.name.len > 0 {
			sn << sym.name
		}
	}
	strtab, sym_offs := w9_strtab(sn)
	mut symtab := []u8{len: 24, init: 0}
	for sym in syms {
		w9_u32_le(mut symtab, if sym.name.len > 0 { sym_offs[sym.name] or { u32(0) } } else { u32(0) })
		symtab << sym.st_info
		symtab << sym.st_other
		w9_u16_le(mut symtab, sym.st_shndx)
		w9_u64_le(mut symtab, 0)
		w9_u64_le(mut symtab, 0)
	}
	mut scn := ['.shstrtab', '.strtab', '.symtab']
	for s in extra_secs {
		scn << s.name
	}
	shstrtab, sh_offs := w9_strtab(scn)
	mut secs := [
		W9Sec{ name: '', sh_type: 0 },
		W9Sec{ name: '.shstrtab', sh_type: elf_sht_strtab, data: shstrtab },
		W9Sec{ name: '.strtab', sh_type: elf_sht_strtab, data: strtab },
		W9Sec{ name: '.symtab', sh_type: elf_sht_symtab, sh_link: 2, sh_ent: 24, data: symtab },
	]
	secs << extra_secs
	mut buf := []u8{len: 64, init: 0}
	mut offs := []u64{len: secs.len}
	for i, s in secs {
		if s.sh_type == 0 || s.sh_type == 8 || s.data.len == 0 {
			continue
		}
		for (buf.len % 8) != 0 {
			buf << 0
		}
		offs[i] = u64(buf.len)
		buf << s.data
	}
	for (buf.len % 8) != 0 {
		buf << 0
	}
	shoff := u64(buf.len)
	for i, s in secs {
		w9_u32_le(mut buf, if s.name.len > 0 { sh_offs[s.name] or { u32(0) } } else { u32(0) })
		w9_u32_le(mut buf, s.sh_type)
		w9_u64_le(mut buf, 0)
		w9_u64_le(mut buf, 0)
		w9_u64_le(mut buf, offs[i])
		w9_u64_le(mut buf, u64(s.data.len))
		w9_u32_le(mut buf, s.sh_link)
		w9_u32_le(mut buf, s.sh_info)
		w9_u64_le(mut buf, 8)
		w9_u64_le(mut buf, s.sh_ent)
	}
	buf[0] = 0x7f
	buf[1] = `E`
	buf[2] = `L`
	buf[3] = `F`
	buf[4] = 2
	buf[5] = 1
	buf[6] = 1
	buf[16] = 2
	buf[18] = 190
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
	buf[62] = 1
	return buf
}

fn build_ar_archive(members map[string][]u8) []u8 {
	mut out := '!<arch>\n'.bytes()
	for name, data in members {
		hdr_name := name + '/'
		mut hdr := []u8{len: 60, init: ` `}
		for i := 0; i < hdr_name.len && i < 16; i++ {
			hdr[i] = hdr_name[i]
		}
		sz_s := data.len.str()
		for i := 0; i < sz_s.len && i < 10; i++ {
			hdr[48 + i] = sz_s[i]
		}
		hdr[58] = 0x60
		hdr[59] = 0x0a
		out << hdr
		out << data
		if (data.len & 1) == 1 {
			out << `\n`
		}
	}
	return out
}

fn test_sm120f_distinct_and_nv_compat_sm120_vs_sm120a() {
	assert canonical_arch_name('sm_120f') == 'sm_120f'
	assert canonical_arch_name('120f') == 'sm_120f'
	assert arch_matches_target('sm_120f', 'sm_120f')
	assert !arch_matches_target('sm_120f', 'sm_120a')
	assert !arch_matches_target('sm_120a', 'sm_120f')
	assert !arch_matches_target('sm_120f', 'sm_120')
	assert arch_matches_target('sm_120', 'sm_120a')
	p120f := arch_profile('sm_120f') or { panic(err.msg()) }
	assert p120f.name == 'sm_120f' && p120f.allow_qmma && p120f.allow_omma && !p120f.allow_wgmma

	// .nv.compat attr 0x09 BVAL=0 -> sm_120; BVAL=1 -> sm_120a (even with identical e_flags=0x6007802).
	elf_base := w9_build_elf(0x6007802, []W9Sym{}, [
		W9Sec{ name: '.nv.compat', sh_type: elf_sht_cuda_compat, data: [u8(0x02), 0x09, 0x00, 0x00] },
	])
	elf_arch := w9_build_elf(0x6007802, []W9Sym{}, [
		W9Sec{ name: '.nv.compat', sh_type: elf_sht_cuda_compat, data: [u8(0x02), 0x09, 0x01, 0x00] },
	])
	assert (parse_cuda_elf64(elf_base) or { panic(err.msg()) }).arch == 'sm_120'
	assert (parse_cuda_elf64(elf_arch) or { panic(err.msg()) }).arch == 'sm_120a'
}

fn test_ar_archive_and_multi_arch_and_compressed_native_parse() {
	inner := w9_build_elf(0x6007802, [
		W9Sym{ name: 'ar_k', st_info: 2, st_other: 0x10, st_shndx: 4 },
	], [
		W9Sec{ name: '.nv.compat', sh_type: elf_sht_cuda_compat, data: [u8(0x02), 0x09, 0x01, 0x00] },
	])
	ar_bytes := build_ar_archive({
		'obj1.o': inner
	})
	members := extract_ar_members(ar_bytes) or { panic(err.msg()) }
	assert members.len == 1 && members[0].name == 'obj1.o'
	// Malformed ar magic rejected loudly.
	mut bad_ar := ar_bytes.clone()
	bad_ar[8 + 58] = 0x00
	mut ar_err := false
	extract_ar_members(bad_ar) or { ar_err = true }
	assert ar_err

	// Real multi-arch uncompressed fatbin + real compressed fatbin parsed natively.
	repo_root := os.dir(os.dir(os.dir(@FILE)))
	cuobjdump_bin := find_cuobjdump_bin() or { panic(err.msg()) }
	multi_p := os.join_path(repo_root, 'build/obj/sm_87_sm_89_sm_120/diffusion/attn_fa3_sage2.o')
	assert os.is_file(multi_p)
	nat_m := try_native_elf64_populate_with_cuobjdump(multi_p, 'sm_120a', cuobjdump_bin)
	if nat_m.cleanup_dir != '' {
		os.rmdir_all(nat_m.cleanup_dir) or {
			eprintln('[wp09a_test] WARN: rmdir ${nat_m.cleanup_dir} failed: ${err}')
		}
	}
	assert nat_m.err_msg == '' && nat_m.handled && nat_m.res.order.len > 0
	assert nat_m.res.arches['sm_120a'] && !nat_m.res.arches['sm_87']
	comp_p := os.join_path(repo_root, 'build/obj/sm_120/gemv/gemv_exl3_wide.o')
	assert os.is_file(comp_p)
	nat_c := try_native_elf64_populate_with_cuobjdump(comp_p, 'sm_120a', cuobjdump_bin)
	if nat_c.cleanup_dir != '' {
		os.rmdir_all(nat_c.cleanup_dir) or {
			eprintln('[wp09a_test] WARN: rmdir ${nat_c.cleanup_dir} failed: ${err}')
		}
	}
	assert nat_c.err_msg == '' && nat_c.handled && nat_c.res.order.len > 0
}

fn test_maxreg_count_stl_ldl_mangled_stem_and_baseline_ratchet() {
	mut nvi_fn := []u8{}
	nvi_fn << [eifmt_hval, eiattr_maxreg_count, 0x80, 0x00] // 128
	mut nvi_ext := []u8{}
	mut ext_p := []u8{}
	w9_u32_le(mut ext_p, 2)
	w9_append_sval(mut nvi_ext, eiattr_externs, ext_p)
	elf := w9_build_elf(0x6007802, [
		W9Sym{ name: 'k_mr', st_info: 2, st_other: 0x10, st_shndx: 4 },
		W9Sym{ name: '__assertfail', st_info: 2, st_other: 0x00, st_shndx: 0 },
	], [
		W9Sec{ name: '.nv.info.k_mr', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvi_fn },
		W9Sec{ name: '.nv.info.k_mr', sh_type: elf_sht_cuda_info, sh_link: 3, data: nvi_ext },
	])
	p := parse_cuda_elf64(elf) or { panic(err.msg()) }
	assert p.symbols[p.sym_by_idx[1]].max_reg_count == 128
	dag := p.dag_max_stack(1)
	assert dag.unknown && dag.externs_only_undef && dag.reason.contains('fatal_trap_intrinsic')

	// SASS STL/LDL vs unused STACK distinction.
	res := 'arch = sm_120a\nFunction k_unused:\n  REG:32 STACK:16 SHARED:0 LOCAL:0\nFunction k_stl:\n  REG:32 STACK:0 SHARED:0 LOCAL:0\n'
	sass := 'arch = sm_120a\nFunction : k_stl\n/*0010*/ STL [R0], R4 ;\n/*0020*/ LDL R8, [R0] ;\n'
	rep := analyze_streams('t', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass, 'sm_120a')) or {
		panic(err.msg())
	}
	assert rep.kernels[0].findings[0].detail.contains('unused/reserved')
	assert rep.kernels[1].stl_count == 1 && rep.kernels[1].ldl_count == 1
	assert has_finding(rep.kernels[1], 'ACTIVE_LOCAL_MEM_SASS')

	// mangled_stem strips TU hash cleanly and leaves non-anonymous names unchanged.
	s1 := mangled_stem('_ZN50_GLOBAL__N__d7dd6896_17_gemv_exl3_wide_cu_ab24cd5e24exl3_gemv_mma_nt8_kernelEv')
	s2 := mangled_stem('_ZN50_GLOBAL__N__11223344_17_gemv_exl3_wide_cu_deadbeef24exl3_gemv_mma_nt8_kernelEv')
	assert s1 == s2 && s1.contains('gemv_exl3_wide_cu') && !s1.contains('d7dd6896')
	assert mangled_stem('plain_kernel') == 'plain_kernel'

	// Baseline ratchet detects regression + new spill + stale entry when strict.
	base := build_baseline_from_reports([
		KernelReport{ name: s1, arch: 'sm_120a', regs: 64, stack_bytes: 16 },
	])
	assert compare_against_spill_baseline([
		KernelReport{ name: s2, arch: 'sm_120a', regs: 64, stack_bytes: 16 },
	], base, true).len == 0
	viols := compare_against_spill_baseline([
		KernelReport{ name: s2, arch: 'sm_120a', regs: 64, stack_bytes: 32 },
		KernelReport{ name: 'brand_new_k', arch: 'sm_120a', regs: 32, local_bytes: 8 },
	], base, false)
	assert viols.len == 2
}

fn test_cuda_perf_lint_positive_and_sabotage() {
	clean_src := '
// cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, 0);
/* cudaGraphLaunch(g, s); */
const char *msg = "graphs_enabled_ = false";
cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, stream);
cudaError_t err = cudaGraphLaunch(g, stream);
if (fail) {
    graphs_enabled_ = false;
    log_warn("graph_disabled");
}
my_kernel<<<1, 32, 0, stream>>>(ptr);
'
	assert scan_cuda_perf_lint_source('clean.cu', clean_src).len == 0

	bad_src := '
cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, 0);
my_kernel<<<1, 32, 0, nullptr>>>(ptr);
cudaGraphLaunch(g, stream);
if (fail) {
    graphs_enabled_ = false;
}
cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, d, pref, 1, &alg, &nres);
'
	findings := scan_cuda_perf_lint_source('bad.cu', bad_src)
	mut codes := map[string]bool{}
	for f in findings {
		codes[f.code] = true
	}
	assert codes['PERF_LINT_NULL_STREAM']
	assert codes['PERF_LINT_UNCHECKED_GRAPH_LAUNCH']
	assert codes['PERF_LINT_SILENT_GRAPH_DISABLE']
	assert codes['PERF_LINT_CUBLASLT_HEURISTIC']
}
