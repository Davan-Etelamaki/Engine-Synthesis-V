// Unit tests for tools/cuda_inspect: verifies hardware occupancy profiles
// (sm_86/87/89/120a), 1,024 B reserved SMEM normalization, CC>=12.0 barrier
// occupancy caps, SASS width/ISA/cache/sync/FP16 detectors, and ELF64 fatbin
// magic parsing with positive GREEN and sabotage RED assertions.
module main

fn test_arch_profiles_and_occupancy_cliffs() {
	p86 := arch_profile('sm_86') or { panic(err.msg()) }
	p87 := arch_profile('sm_87') or { panic(err.msg()) }
	p89 := arch_profile('sm_89') or { panic(err.msg()) }
	p120 := arch_profile('sm_120a') or { panic(err.msg()) }

	assert p86.max_blocks_per_sm == 16
	assert p87.max_blocks_per_sm == 16
	assert p87.max_smem_per_sm == 167936
	assert p89.max_blocks_per_sm == 24
	assert p120.max_blocks_per_sm == 24
	assert p120.reserved_smem_per_cta == 1024
	assert p120.barrier_pool_per_sm == 24

	// Register occupancy with 256-reg/warp 4-SMSP granularity:
	// 64 regs/thread -> 2048 regs/warp -> 16384/2048 = 8 warps/SMSP -> 32 warps/SM.
	// With 256 threads/block (8 warps/block) -> 4 active blocks, 32 warps/SM (66.7%).
	// Next reg cliff for 5 blocks (40 warps -> 10 warps/SMSP -> <=1536 regs/warp -> <=48 regs/thread) is 48.
	occ64 := compute_occupancy(p120, 64, 1024, 1, 256, 0)
	assert occ64.active_blocks_per_sm == 4
	assert occ64.active_warps_per_sm == 32
	assert occ64.limiting_factor == 'regs'
	assert occ64.next_reg_cliff == 48
}

fn test_sm120_smem_normalization_and_barrier_cap() {
	p120 := arch_profile('sm_120a') or { panic(err.msg()) }

	// cuobjdump SHARED=51200 includes 1024B reserved -> user=50176, alloc=51200 -> 2 blocks/SM.
	occ2 := compute_occupancy(p120, 32, 51200, 1, 256, 0)
	assert occ2.user_smem_bytes == 50176
	assert occ2.alloc_smem_bytes == 51200
	assert occ2.blocks_by_smem == 2

	// 128B over 51200 drops to 1 block/SM, with next_smem_cliff pointing back to 50176.
	occ1 := compute_occupancy(p120, 32, 51328, 1, 256, 0)
	assert occ1.blocks_by_smem == 1
	assert occ1.limiting_factor == 'smem'
	assert occ1.next_smem_cliff == 50176

	// CC >= 12.0 barrier cap: 6 barriers -> floor(24/6) = 4 blocks/SM (vs 12 blocks by warps at 128t).
	occ_bar := compute_occupancy(p120, 32, 1024, 6, 128, 0)
	assert occ_bar.blocks_by_barriers == 4
	assert occ_bar.active_blocks_per_sm == 4
	assert occ_bar.limiting_factor == 'barriers'
}

fn test_barrier_fallback_from_sass_and_eiattr() {
	res := 'arch = sm_120a\nFunction k_bar:\n  REG:32 STACK:0 SHARED:1024 LOCAL:0\n'
	meta := 'arch = sm_120a\n.nv.info.k_bar\n\tAttribute:\tEIATTR_NUM_BARRIERS\n\tValue:\t0x4\n'
	sass := 'arch = sm_120a\nFunction : k_bar\n/*0010*/ BAR.SYNC 0x2 ;\n'

	// EIATTR_NUM_BARRIERS takes priority over SASS max id + 1.
	rep_meta := analyze_streams('test', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res, 'sm_120a'), feed_all_meta(meta, 'sm_120a'), feed_all_sass(sass, 'sm_120a')) or {
		panic(err.msg())
	}
	assert rep_meta.kernels[0].barriers_used == 4
	assert rep_meta.kernels[0].barrier_source == 'eiattr'

	// Fallback to SASS max(BAR.SYNC id) + 1 when EIATTR_NUM_BARRIERS absent.
	rep_sass := analyze_streams('test', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass, 'sm_120a')) or {
		panic(err.msg())
	}
	assert rep_sass.kernels[0].barriers_used == 3
	assert rep_sass.kernels[0].barrier_source == 'sass'
}

fn test_sass_detectors_and_selftest() {
	assert run_self_test() == 0
}

fn test_stack_and_sw_fp16_are_errors_and_phase_smem_hazard() {
	res_stack := 'arch = sm_120a\nFunction k_hot_spill:\n  REG:64 STACK:16 SHARED:0 LOCAL:0\n'
	rep_stack := analyze_streams('test', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_stack, 'sm_120a'), ElfMetaState{}, SassParseState{}) or {
		panic(err.msg())
	}
	assert rep_stack.error_count == 1
	assert rep_stack.kernels[0].findings[0].severity == 'ERROR'

	res_probe := 'arch = sm_120a\nFunction _Z32es_zero_stack_spill_probe_kernelPii:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\n'
	rep_probe := analyze_streams('test', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_probe, 'sm_120a'), ElfMetaState{}, SassParseState{}) or {
		panic(err.msg())
	}
	assert rep_probe.error_count == 0

	res_fp16 := 'arch = sm_120a\nFunction k_sw_fp16:\n  REG:32 STACK:0 SHARED:0 LOCAL:0\n'
	sass_fp16 := 'arch = sm_120a\nFunction : k_sw_fp16\n/*0010*/ LOP3.LUT R2, R1, 0x7c00, RZ, 0xc0 ;\n/*0020*/ LOP3.LUT R3, R1, 0x03ff, RZ, 0xc0 ;\n'
	rep_fp16 := analyze_streams('test', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_fp16, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_fp16, 'sm_120a')) or {
		panic(err.msg())
	}
	assert rep_fp16.error_count == 1
	assert rep_fp16.kernels[0].findings[0].code == 'SW_FP16_BIT_LOOP'
	assert rep_fp16.kernels[0].findings[0].severity == 'ERROR'

	// Phase-ordered SMEM hazard: barrier in phase 1 must NOT hide unguarded STS->LDS in phase 2.
	res_ph := 'arch = sm_120a\nFunction k_phase:\n  REG:32 STACK:0 SHARED:1024 LOCAL:0\n'
	sass_ph := 'arch = sm_120a\nFunction : k_phase\n/*0010*/ STS.128 [R0], R4 ;\n/*0020*/ BAR.SYNC 0x0 ;\n/*0030*/ LDS.128 R8, [R0] ;\n/*0040*/ STS.128 [R0], R8 ;\n/*0050*/ LDS.128 R12, [R0] ;\n'
	rep_ph := analyze_streams('test', 'sm_120a', ElfBinaryInfo{ valid_elf64: true },
		feed_all_res(res_ph, 'sm_120a'), ElfMetaState{}, feed_all_sass(sass_ph, 'sm_120a')) or {
		panic(err.msg())
	}
	assert has_finding(rep_ph.kernels[0], 'UNGUARDED_SMEM_HAZARD')
}
