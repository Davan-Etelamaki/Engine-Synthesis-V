// Scope: Structured refusal witnesses, per-kernel effect graph summaries, and
// symbolic resource bounds checks for es-cuda-inspect.
module main

import strings

struct RefusalWitness {
	code   string
	target string
	reason string
}

struct KernelEffect {
	name             string
	reads_global     bool
	writes_global    bool
	uses_smem        bool
	uses_barriers    bool
	uses_tensor_core bool
	uses_l2_hints    bool
	uses_local_mem   bool
}

fn build_refusal_witnesses(elf_path string, target_arch string, elf_info ElfBinaryInfo, load_err string) []RefusalWitness {
	mut out := []RefusalWitness{}
	if load_err.len > 0 {
		out << RefusalWitness{
			code:   'ELF_INSPECT_REJECTED'
			target: elf_path
			reason: load_err
		}
		return out
	}
	if !elf_info.valid_elf64 {
		out << RefusalWitness{
			code:   'INVALID_ELF64'
			target: elf_path
			reason: 'file header is not a valid 64-bit ELF object or shared library'
		}
	}
	if !elf_info.has_fatbin_section && !elf_info.has_fatbin_magic {
		out << RefusalWitness{
			code:   'MISSING_FATBIN'
			target: elf_path
			reason: 'no CUDA fatbin section or magic header found in ELF'
		}
	}
	if target_arch.len > 0 && !elf_info.target_arch_matched {
		out << RefusalWitness{
			code:   'ARCH_MISMATCH'
			target: '${elf_path}:${target_arch}'
			reason: 'target arch ${target_arch} absent; found arches: [${elf_info.found_arches.join(',')}]'
		}
	}
	return out
}

fn build_kernel_effects(kernels []KernelReport) []KernelEffect {
	mut out := []KernelEffect{cap: kernels.len}
	for k in kernels {
		out << KernelEffect{
			name:             k.name
			reads_global:     k.ldg.total() > 0 || k.ldgsts_count > 0 || k.utma_count > 0
			writes_global:    k.stg.total() > 0
			uses_smem:        k.raw_shared_bytes > 0 || k.lds.total() > 0 || k.sts.total() > 0
			uses_barriers:    k.barriers_used > 0 || k.sync_count > 0
			uses_tensor_core: k.hmma_count > 0 || k.imma_count > 0 || k.qmma_count > 0
				|| k.omma_count > 0 || k.omma_sf_count > 0 || k.wgmma_count > 0
				|| k.tcgen05_count > 0
			uses_l2_hints:    k.hint_ef > 0 || k.hint_el > 0 || k.hint_na > 0 || k.hint_cs > 0
			uses_local_mem:   k.stack_bytes > 0 || k.local_bytes > 0
		}
	}
	return out
}

fn check_symbolic_bounds(k KernelReport) []KernelFinding {
	mut out := []KernelFinding{}
	prof := arch_profile(k.arch) or {
		out << KernelFinding{
			code:     'BOUNDS_UNSUPPORTED_ARCH'
			severity: 'ERROR'
			detail:   'cannot validate symbolic bounds for unsupported arch ${k.arch}'
		}
		return out
	}
	if k.occ.alloc_smem_bytes > prof.max_smem_per_sm {
		out << KernelFinding{
			code:     'BOUNDS_SMEM_EXCEEDED'
			severity: 'ERROR'
			detail:   'alloc_smem=${k.occ.alloc_smem_bytes}B exceeds SM limit=${prof.max_smem_per_sm}B'
		}
	}
	if k.regs > prof.max_regs_per_thread {
		out << KernelFinding{
			code:     'BOUNDS_REGS_EXCEEDED'
			severity: 'ERROR'
			detail:   'regs=${k.regs} exceeds thread limit=${prof.max_regs_per_thread}'
		}
	}
	if k.occ.threads_per_block > 0 && k.occ.active_blocks_per_sm == 0 {
		out << KernelFinding{
			code:     'BOUNDS_ZERO_OCCUPANCY'
			severity: 'ERROR'
			detail:   'active_blocks_per_sm=0 (limiting_factor=${k.occ.limiting_factor})'
		}
	}
	return out
}

fn format_witnesses_and_effects_json(witnesses []RefusalWitness, effects []KernelEffect) string {
	mut sb := strings.new_builder(1024)
	sb.write_string('  "refusal_witnesses": [')
	for i, w in witnesses {
		if i > 0 {
			sb.write_string(', ')
		}
		sb.write_string('{"code": "${json_escape(w.code)}", "target": "${json_escape(w.target)}", "reason": "${json_escape(w.reason)}"}')
	}
	sb.write_string('],\n')
	sb.write_string('  "effect_summary": [')
	for i, ef in effects {
		if i > 0 {
			sb.write_string(', ')
		}
		sb.write_string('{"name": "${json_escape(ef.name)}", "reads_global": ${ef.reads_global}, "writes_global": ${ef.writes_global}, "uses_smem": ${ef.uses_smem}, "uses_barriers": ${ef.uses_barriers}, "uses_tensor_core": ${ef.uses_tensor_core}, "uses_l2_hints": ${ef.uses_l2_hints}, "uses_local_mem": ${ef.uses_local_mem}}')
	}
	sb.write_string('],\n')
	return sb.str()
}
