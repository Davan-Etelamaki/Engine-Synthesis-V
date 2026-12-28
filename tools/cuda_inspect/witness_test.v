// Scope: Unit tests for L5.2b es-cuda-inspect refusal witnesses, per-kernel
// effect graph summary, and symbolic resource bounds validation.
module main

fn test_refusal_witnesses_cover_all_rejection_reasons() {
	w_err := build_refusal_witnesses('/tmp/missing.so', 'sm_120', ElfBinaryInfo{}, 'file not found')
	assert w_err.len == 1 && w_err[0].code == 'ELF_INSPECT_REJECTED'

	bad_elf := ElfBinaryInfo{
		valid_elf64:         false
		has_fatbin_section:  false
		has_fatbin_magic:    false
		target_arch_matched: false
		found_arches:        ['sm_89']
	}
	w_all := build_refusal_witnesses('/tmp/bad.so', 'sm_120', bad_elf, '')
	mut codes := map[string]bool{}
	for w in w_all {
		codes[w.code] = true
	}
	assert codes['INVALID_ELF64']
	assert codes['MISSING_FATBIN']
	assert codes['ARCH_MISMATCH']

	ok_elf := ElfBinaryInfo{
		valid_elf64:         true
		has_fatbin_section:  true
		has_fatbin_magic:    true
		target_arch_matched: true
		found_arches:        ['sm_120a']
	}
	assert build_refusal_witnesses('/tmp/ok.so', 'sm_120', ok_elf, '').len == 0
}

fn test_kernel_effects_and_symbolic_bounds() {
	mut k_ok := KernelReport{
		name:             'good_k'
		arch:             'sm_120'
		regs:             64
		raw_shared_bytes: 16384
		ldg:              MemWidthStats{ w128: 4 }
		stg:              MemWidthStats{ w128: 2 }
		hmma_count:       8
		hint_ef:          2
		occ:              OccupancyReport{
			threads_per_block:    256
			active_blocks_per_sm: 2
			alloc_smem_bytes:     16384
			limiting_factor:      'regs'
		}
	}
	effs := build_kernel_effects([k_ok])
	assert effs.len == 1
	assert effs[0].reads_global && effs[0].writes_global && effs[0].uses_smem
	assert effs[0].uses_tensor_core && effs[0].uses_l2_hints && !effs[0].uses_local_mem
	assert check_symbolic_bounds(k_ok).len == 0

	// Sabotage: exceed SMEM, regs, and hit zero occupancy.
	k_bad := KernelReport{
		name: 'bad_k'
		arch: 'sm_120'
		regs: 300
		occ:  OccupancyReport{
			threads_per_block:    256
			active_blocks_per_sm: 0
			alloc_smem_bytes:     200000
			limiting_factor:      'smem'
		}
	}
	bf := check_symbolic_bounds(k_bad)
	mut bcodes := map[string]bool{}
	for f in bf {
		bcodes[f.code] = true
	}
	assert bcodes['BOUNDS_SMEM_EXCEEDED']
	assert bcodes['BOUNDS_REGS_EXCEEDED']
	assert bcodes['BOUNDS_ZERO_OCCUPANCY']
}
