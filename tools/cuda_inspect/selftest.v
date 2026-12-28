module main

fn build_synthetic_elf64_fatbin(valid_elf bool, include_magic bool) []u8 {
	// Minimal 64-bit ELF with 3 sections: null, .shstrtab, .nv_fatbin
	mut buf := []u8{len: 512, init: 0}
	if valid_elf {
		buf[0] = 0x7f
		buf[1] = `E`
		buf[2] = `L`
		buf[3] = `F`
		buf[4] = 2 // ELFCLASS64
		buf[5] = 1 // ELFDATA2LSB
		buf[6] = 1 // EV_CURRENT
	}
	// e_shoff = 256 (0x100)
	buf[40] = 0x00
	buf[41] = 0x01
	// e_shentsize = 64
	buf[58] = 64
	// e_shnum = 3
	buf[60] = 3
	// e_shstrndx = 1
	buf[62] = 1

	// .shstrtab at offset 128: "\0.shstrtab\0.nv_fatbin\0"
	shstr := '\x00.shstrtab\x00.nv_fatbin\x00'
	for i := 0; i < shstr.len; i++ {
		buf[128 + i] = shstr[i]
	}

	// .nv_fatbin payload at offset 192 (full 8-byte fatbin v1 signature)
	if include_magic {
		buf[192] = 0x50
		buf[193] = 0xed
		buf[194] = 0x55
		buf[195] = 0xba
		buf[196] = 0x01
		buf[197] = 0x00
		buf[198] = 0x10
		buf[199] = 0x00
	}

	// Section header 1 (.shstrtab) at 256 + 64 = 320
	buf[320] = 1 // sh_name = 1 (".shstrtab")
	buf[320 + 24] = 128 // sh_offset = 128
	buf[320 + 32] = u8(shstr.len) // sh_size

	// Section header 2 (.nv_fatbin) at 256 + 128 = 384
	buf[384] = 11 // sh_name = 11 (".nv_fatbin")
	buf[384 + 24] = 192 // sh_offset = 192
	buf[384 + 32] = 16 // sh_size = 16
	return buf
}

fn has_finding(k KernelReport, code string) bool {
	for f in k.findings {
		if f.code == code {
			return true
		}
	}
	return false
}

fn feed_all_res(text string, default_arch string) ResParseState {
	mut st := ResParseState{}
	for line in text.split_into_lines() {
		st.feed_line(line, default_arch)
	}
	return st
}

fn feed_all_meta(text string, default_arch string) ElfMetaState {
	mut st := ElfMetaState{}
	for line in text.split_into_lines() {
		st.feed_line(line, default_arch)
	}
	return st
}

fn feed_all_sass(text string, default_arch string) SassParseState {
	mut st := SassParseState{}
	for line in text.split_into_lines() {
		st.feed_line(line, default_arch)
	}
	st.flush_current()
	return st
}

fn run_self_test() int {
	mut passed := 0
	mut failed := 0

	// 1. sm_120a Hardware Barrier Cap (GREEN + RED) + EIATTR_NUM_BARRIERS parsing
	p120 := arch_profile('sm_120a') or {
		eprintln('FAIL [selftest]: arch_profile sm_120a: ${err}')
		return 1
	}
	p89 := arch_profile('sm_89') or {
		eprintln('FAIL [selftest]: arch_profile sm_89: ${err}')
		return 1
	}
	occ_bar_cap := compute_occupancy(p120, 32, 1024, 8, 128, 0)
	if occ_bar_cap.blocks_by_barriers == 3 && occ_bar_cap.active_blocks_per_sm == 3
		&& occ_bar_cap.limiting_factor == 'barriers' {
		passed++
	} else {
		eprintln('FAIL [selftest] sm_120a barrier cap: expected blocks=3 limiter=barriers, got blocks=${occ_bar_cap.active_blocks_per_sm} limiter=${occ_bar_cap.limiting_factor}')
		failed++
	}
	occ_bar_ada := compute_occupancy(p89, 32, 0, 8, 128, 0)
	if occ_bar_ada.limiting_factor != 'barriers' && occ_bar_ada.active_blocks_per_sm == 12 {
		passed++
	} else {
		eprintln('FAIL [selftest] sm_89 should not apply CC>=12.0 barrier cap: got blocks=${occ_bar_ada.active_blocks_per_sm} limiter=${occ_bar_ada.limiting_factor}')
		failed++
	}
	meta_bar := 'arch = sm_120a\n.nv.info.k_bar\n\tAttribute:\tEIATTR_NUM_BARRIERS\n\tValue:\t0x6\n'
	res_bar := 'arch = sm_120a\nFunction k_bar:\n  REG:32 STACK:0 SHARED:1024 LOCAL:0\n'
	rep_bar := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_bar, 'sm_120a'), feed_all_meta(meta_bar, 'sm_120a'), SassParseState{}) or {
		return 1
	}
	if rep_bar.kernels[0].barriers_used == 6 && rep_bar.kernels[0].barrier_source == 'eiattr'
		&& rep_bar.kernels[0].occ.blocks_by_barriers == 4 {
		passed++
	} else {
		eprintln('FAIL [selftest] EIATTR_NUM_BARRIERS parse mismatch')
		failed++
	}

	// 2. sm_120a 1,024 B Reserved SMEM Normalization (GREEN + RED)
	// raw_shared=51200 -> user=50176, alloc=round_up(50176+1024, 128)=51200 -> 2 blocks (102400/51200=2).
	// Sabotage: raw_shared=51328 -> user=50304, alloc=51328 -> 1 block (102400/51328=1).
	occ_smem_ok := compute_occupancy(p120, 32, 51200, 1, 256, 0)
	occ_smem_drop := compute_occupancy(p120, 32, 51328, 1, 256, 0)
	if occ_smem_ok.user_smem_bytes == 50176 && occ_smem_ok.alloc_smem_bytes == 51200
		&& occ_smem_ok.blocks_by_smem == 2 && occ_smem_drop.blocks_by_smem == 1 {
		passed++
	} else {
		eprintln('FAIL [selftest] sm_120a SMEM normalization: ok=(user=${occ_smem_ok.user_smem_bytes},alloc=${occ_smem_ok.alloc_smem_bytes},blk=${occ_smem_ok.blocks_by_smem}) drop_blk=${occ_smem_drop.blocks_by_smem}')
		failed++
	}

	// 3. HIDDEN_STACK_FRAME_LMEM_RISK (GREEN + RED)
	res_clean := 'arch = sm_120a\nFunction k_clean:\n  REG:48 STACK:0 SHARED:1024 LOCAL:0\n'
	res_stack := 'arch = sm_120a\nFunction k_stack:\n  REG:48 STACK:16 SHARED:1024 LOCAL:0\n'
	rep_clean := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, SassParseState{}) or {
		eprintln('FAIL [selftest] analyze clean: ${err}')
		return 1
	}
	rep_stack := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_stack, 'sm_120a'), ElfMetaState{}, SassParseState{}) or {
		eprintln('FAIL [selftest] analyze stack: ${err}')
		return 1
	}
	if !has_finding(rep_clean.kernels[0], 'HIDDEN_STACK_FRAME_LMEM_RISK')
		&& has_finding(rep_stack.kernels[0], 'HIDDEN_STACK_FRAME_LMEM_RISK') {
		passed++
	} else {
		eprintln('FAIL [selftest] HIDDEN_STACK_FRAME_LMEM_RISK positive/sabotage mismatch')
		failed++
	}

	// 4. ILLEGAL_ARCH_ISA (GREEN + RED on sm_120a WGMMA/TCGEN05 and sm_87 QMMA/OMMA)
	sass_ok_120 := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ OMMA.SF.16864.F32.E2M1.E2M1 R0, R2, R4, R0 ;\n/*0020*/ QMMA.16832.F32.E4M3.E4M3 R0, R2, R4, R0 ;\n'
	sass_bad_120 := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ WGMMA.MMA_ASYNC.64x128x16 R0, R2 ;\n/*0020*/ TCGEN05.MMA R0, R2 ;\n'
	sass_bad_87 := 'arch = sm_87\nFunction : k_orin\n/*0010*/ QMMA.16832.F32.E4M3.E4M3 R0, R2, R4, R0 ;\n'
	res_orin := 'arch = sm_87\nFunction k_orin:\n  REG:64 STACK:0 SHARED:0 LOCAL:0\n'
	r_isa_ok := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_ok_120, 'sm_120a')) or { return 1 }
	r_isa_bad120 := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_bad_120, 'sm_120a')) or { return 1 }
	r_isa_bad87 := analyze_streams('selftest', 'sm_87', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_orin, 'sm_87'), ElfMetaState{}, feed_all_sass(sass_bad_87, 'sm_87')) or { return 1 }
	if !has_finding(r_isa_ok.kernels[0], 'ILLEGAL_ARCH_ISA')
		&& r_isa_ok.kernels[0].omma_sf_count == 1 && r_isa_ok.kernels[0].qmma_count == 1
		&& has_finding(r_isa_bad120.kernels[0], 'ILLEGAL_ARCH_ISA')
		&& has_finding(r_isa_bad87.kernels[0], 'ILLEGAL_ARCH_ISA') {
		passed++
	} else {
		eprintln('FAIL [selftest] ILLEGAL_ARCH_ISA positive/sabotage mismatch')
		failed++
	}

	// 5. UNGUARDED_SMEM_HAZARD (GREEN incl. BSYNC.RECONVERGENT + RED)
	sass_smem_ok := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ STS.128 [R0], R4 ;\n/*0020*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;\n/*0030*/ LDS.128 R8, [R0] ;\n'
	sass_smem_bsync := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ STS.128 [R0], R4 ;\n/*0020*/ BSYNC.RECONVERGENT B0 ;\n/*0030*/ LDS.128 R8, [R0] ;\n'
	sass_smem_bad := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ STS.128 [R0], R4 ;\n/*0020*/ LDS.128 R8, [R0] ;\n'
	r_smem_ok := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_smem_ok, 'sm_120a')) or { return 1 }
	r_smem_bsync := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_smem_bsync, 'sm_120a')) or { return 1 }
	r_smem_bad := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_smem_bad, 'sm_120a')) or { return 1 }
	if !has_finding(r_smem_ok.kernels[0], 'UNGUARDED_SMEM_HAZARD')
		&& !has_finding(r_smem_bsync.kernels[0], 'UNGUARDED_SMEM_HAZARD')
		&& has_finding(r_smem_bad.kernels[0], 'UNGUARDED_SMEM_HAZARD') {
		passed++
	} else {
		eprintln('FAIL [selftest] UNGUARDED_SMEM_HAZARD positive/sabotage mismatch')
		failed++
	}

	// 6. NARROW_VECTOR_LOAD_WARNING (GREEN + RED)
	mut narrow_lines := 'arch = sm_120a\nFunction : k_clean\n'
	mut wide_lines := 'arch = sm_120a\nFunction : k_clean\n'
	for i := 0; i < 8; i++ {
		narrow_lines += '/*00${i}0*/ LDG.E R${i}, [R2] ;\n'
		wide_lines += '/*00${i}0*/ LDG.E.EF.128 R${i}, [R2] ;\n'
	}
	r_wide := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(wide_lines, 'sm_120a')) or { return 1 }
	r_narrow := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(narrow_lines, 'sm_120a')) or { return 1 }
	if !has_finding(r_wide.kernels[0], 'NARROW_VECTOR_LOAD_WARNING')
		&& has_finding(r_narrow.kernels[0], 'NARROW_VECTOR_LOAD_WARNING') {
		passed++
	} else {
		eprintln('FAIL [selftest] NARROW_VECTOR_LOAD_WARNING positive/sabotage mismatch')
		failed++
	}

	// 7. SW_FP16_BIT_LOOP (GREEN incl. BRA/offset false-positive immunity + RED)
	sass_fp16_ok := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ LOP3.LUT R2, R1, 0x7c00, RZ, 0xc0 ;\n/*0020*/ LOP3.LUT R3, R1, 0x03ff, RZ, 0xc0 ;\n/*0030*/ F2FP.F16.F32.PACK_AB R4, R2, R3 ;\n'
	sass_fp16_no_fp := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ BRA 0x7c00 ;\n/*0020*/ LDS R0, [R29+-0x3ff0] ;\n/*0030*/ LOP3.LUT R3, R1, 0x3fffffc, RZ, 0xc0 ;\n'
	sass_fp16_bad := 'arch = sm_120a\nFunction : k_clean\n/*0010*/ LOP3.LUT R2, R1, 0x7c00, RZ, 0xc0 ;\n/*0020*/ LOP3.LUT R3, R1, 0x03ff, RZ, 0xc0 ;\n'
	r_fp16_ok := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_fp16_ok, 'sm_120a')) or { return 1 }
	r_fp16_no_fp := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_fp16_no_fp, 'sm_120a')) or { return 1 }
	r_fp16_bad := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_fp16_bad, 'sm_120a')) or { return 1 }
	if !has_finding(r_fp16_ok.kernels[0], 'SW_FP16_BIT_LOOP')
		&& !has_finding(r_fp16_no_fp.kernels[0], 'SW_FP16_BIT_LOOP')
		&& has_finding(r_fp16_bad.kernels[0], 'SW_FP16_BIT_LOOP') {
		passed++
	} else {
		eprintln('FAIL [selftest] SW_FP16_BIT_LOOP positive/sabotage mismatch')
		failed++
	}

	// 8. MISSING_L2_EVICT_FIRST (GREEN + RED)
	mut ef_ok := 'arch = sm_120a\nFunction : k_clean\n'
	mut ef_bad := 'arch = sm_120a\nFunction : k_clean\n'
	for i := 0; i < 12; i++ {
		ef_ok += '/*00${i}0*/ LDG.E.EF.128 R${i}, [R2] ;\n'
		ef_bad += '/*00${i}0*/ LDG.E.128 R${i}, [R2] ;\n'
	}
	ef_ok += '/*0100*/ FFMA R0, R1, R2, R3 ;\n'
	ef_bad += '/*0100*/ FFMA R0, R1, R2, R3 ;\n'
	r_ef_ok := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(ef_ok, 'sm_120a')) or { return 1 }
	r_ef_bad := analyze_streams('selftest', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_clean, 'sm_120a'), ElfMetaState{}, feed_all_sass(ef_bad, 'sm_120a')) or { return 1 }
	if !has_finding(r_ef_ok.kernels[0], 'MISSING_L2_EVICT_FIRST')
		&& has_finding(r_ef_bad.kernels[0], 'MISSING_L2_EVICT_FIRST') {
		passed++
	} else {
		eprintln('FAIL [selftest] MISSING_L2_EVICT_FIRST positive/sabotage mismatch')
		failed++
	}

	// 9. Pure Binary ELF64 Fatbin v1 8-byte Signature Check (GREEN + 4-byte-only RED)
	elf_ok := inspect_elf_bytes(build_synthetic_elf64_fatbin(true, true))
	elf_bad := inspect_elf_bytes(build_synthetic_elf64_fatbin(false, false))
	mut elf_4b := build_synthetic_elf64_fatbin(true, true)
	elf_4b[196] = 0x02 // corrupt version byte -> must NOT match 8-byte fatbin v1 signature
	elf_4b_res := inspect_elf_bytes(elf_4b)
	if elf_ok.valid_elf64 && elf_ok.has_fatbin_section && elf_ok.has_fatbin_magic
		&& !elf_bad.valid_elf64 && !elf_4b_res.has_fatbin_magic {
		passed++
	} else {
		eprintln('FAIL [selftest] ELF64 fatbin check mismatch')
		failed++
	}

	if failed > 0 {
		eprintln('[FAIL] es-cuda-inspect --self-test: ${passed} passed, ${failed} failed')
		return 1
	}
	println('[PASS] es-cuda-inspect --self-test: ${passed}/${passed} positive+sabotage arms GREEN')
	return 0
}
