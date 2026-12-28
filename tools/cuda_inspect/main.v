module main

import os
import strings

#include <stdio.h>

fn find_cuobjdump_bin() !string {
	if p := os.find_abs_path_of_executable('cuobjdump') {
		return p
	}
	candidates := [
		'/usr/local/cuda-13.5/bin/cuobjdump',
		'/usr/local/cuda-13.4/bin/cuobjdump',
		'/usr/local/cuda-13.0/bin/cuobjdump',
		'/usr/local/cuda/bin/cuobjdump',
	]
	for c in candidates {
		if os.is_executable(c) {
			return c
		}
	}
	return error('cuobjdump not found in PATH or standard CUDA directories')
}

fn json_escape(s string) string {
	mut sb := strings.new_builder(s.len + 8)
	for i := 0; i < s.len; i++ {
		c := s[i]
		match c {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else { sb.write_u8(c) }
		}
	}
	return sb.str()
}

fn format_report_json(rep InspectReport) string {
	mut sb := strings.new_builder(4096)
	sb.write_string('{\n')
	sb.write_string('  "path": "${json_escape(rep.path)}",\n')
	sb.write_string('  "target_arch": "${json_escape(rep.target_arch)}",\n')
	sb.write_string('  "elf": {\n')
	sb.write_string('    "valid_elf64": ${rep.elf.valid_elf64},\n')
	sb.write_string('    "has_fatbin_section": ${rep.elf.has_fatbin_section},\n')
	sb.write_string('    "has_fatbin_magic": ${rep.elf.has_fatbin_magic},\n')
	sb.write_string('    "fatbin_magic_count": ${rep.elf.fatbin_magic_count},\n')
	sb.write_string('    "target_arch_matched": ${rep.elf.target_arch_matched},\n')
	sb.write_string('    "found_arches": [')
	for i, a in rep.elf.found_arches {
		if i > 0 {
			sb.write_string(', ')
		}
		sb.write_string('"${json_escape(a)}"')
	}
	sb.write_string(']\n  },\n')
	sb.write_string('  "summary": {\n')
	sb.write_string('    "total_kernels": ${rep.total_kernels},\n')
	sb.write_string('    "errors": ${rep.error_count},\n')
	sb.write_string('    "warnings": ${rep.warn_count},\n')
	sb.write_string('    "info": ${rep.info_count},\n')
	sb.write_string('    "hidden_stack_frame": ${rep.hidden_stack_count},\n')
	sb.write_string('    "illegal_arch_isa": ${rep.illegal_isa_count},\n')
	sb.write_string('    "unguarded_smem": ${rep.unguarded_smem_count},\n')
	sb.write_string('    "narrow_vector_load": ${rep.narrow_load_count},\n')
	sb.write_string('    "sw_fp16_bit_loop": ${rep.sw_fp16_count},\n')
	sb.write_string('    "missing_l2_evict_first": ${rep.missing_ef_count},\n')
	sb.write_string('    "barrier_capped": ${rep.barrier_capped_count},\n')
	sb.write_string('    "reg_cliff": ${rep.reg_cliff_count}\n')
	sb.write_string('  },\n')
	witnesses := build_refusal_witnesses(rep.path, rep.target_arch, rep.elf, '')
	effects := build_kernel_effects(rep.kernels)
	sb.write_string(format_witnesses_and_effects_json(witnesses, effects))
	sb.write_string('  "kernels": [\n')
	for idx, k in rep.kernels {
		if idx > 0 {
			sb.write_string(',\n')
		}
		sb.write_string('    {\n')
		sb.write_string('      "name": "${json_escape(k.name)}",\n')
		sb.write_string('      "mangled_stem": "${json_escape(mangled_stem(k.name))}",\n')
		sb.write_string('      "arch": "${json_escape(k.arch)}",\n')
		sb.write_string('      "regs": ${k.regs},\n')
		sb.write_string('      "max_reg_count": ${k.max_reg_count},\n')
		sb.write_string('      "stack_bytes": ${k.stack_bytes},\n')
		sb.write_string('      "stl_count": ${k.stl_count},\n')
		sb.write_string('      "ldl_count": ${k.ldl_count},\n')
		sb.write_string('      "raw_shared_bytes": ${k.raw_shared_bytes},\n')
		sb.write_string('      "user_smem_bytes": ${k.occ.user_smem_bytes},\n')
		sb.write_string('      "alloc_smem_bytes": ${k.occ.alloc_smem_bytes},\n')
		sb.write_string('      "local_bytes": ${k.local_bytes},\n')
		sb.write_string('      "barriers_used": ${k.barriers_used},\n')
		sb.write_string('      "barrier_source": "${json_escape(k.barrier_source)}",\n')
		sb.write_string('      "occupancy": {\n')
		sb.write_string('        "threads_per_block": ${k.occ.threads_per_block},\n')
		sb.write_string('        "active_blocks_per_sm": ${k.occ.active_blocks_per_sm},\n')
		sb.write_string('        "active_warps_per_sm": ${k.occ.active_warps_per_sm},\n')
		sb.write_string('        "occupancy_pct": ${k.occ.occupancy_pct:.1f},\n')
		sb.write_string('        "limiting_factor": "${json_escape(k.occ.limiting_factor)}",\n')
		sb.write_string('        "next_reg_cliff": ${k.occ.next_reg_cliff},\n')
		sb.write_string('        "next_smem_cliff": ${k.occ.next_smem_cliff}\n')
		sb.write_string('      },\n')
		sb.write_string('      "mem_widths": {\n')
		sb.write_string('        "ldg": {"256b": ${k.ldg.w256}, "128b": ${k.ldg.w128}, "64b": ${k.ldg.w64}, "32b": ${k.ldg.w32}, "16b": ${k.ldg.w16}, "8b": ${k.ldg.w8}},\n')
		sb.write_string('        "stg": {"256b": ${k.stg.w256}, "128b": ${k.stg.w128}, "64b": ${k.stg.w64}, "32b": ${k.stg.w32}, "16b": ${k.stg.w16}, "8b": ${k.stg.w8}},\n')
		sb.write_string('        "lds": {"256b": ${k.lds.w256}, "128b": ${k.lds.w128}, "64b": ${k.lds.w64}, "32b": ${k.lds.w32}, "16b": ${k.lds.w16}, "8b": ${k.lds.w8}},\n')
		sb.write_string('        "sts": {"256b": ${k.sts.w256}, "128b": ${k.sts.w128}, "64b": ${k.sts.w64}, "32b": ${k.sts.w32}, "16b": ${k.sts.w16}, "8b": ${k.sts.w8}},\n')
		sb.write_string('        "ldgsts": ${k.ldgsts_count}, "utma": ${k.utma_count}\n')
		sb.write_string('      },\n')
		sb.write_string('      "isa": {"hmma": ${k.hmma_count}, "imma": ${k.imma_count}, "qmma": ${k.qmma_count}, "omma": ${k.omma_count}, "omma_sf": ${k.omma_sf_count}, "wgmma": ${k.wgmma_count}, "tcgen05": ${k.tcgen05_count}},\n')
		sb.write_string('      "cache_hints": {"ef": ${k.hint_ef}, "el": ${k.hint_el}, "na": ${k.hint_na}, "cs": ${k.hint_cs}},\n')
		sb.write_string('      "findings": [')
		for fi, f in k.findings {
			if fi > 0 {
				sb.write_string(', ')
			}
			sb.write_string('{"code": "${json_escape(f.code)}", "severity": "${json_escape(f.severity)}", "detail": "${json_escape(f.detail)}"}')
		}
		sb.write_string(']\n    }')
	}
	sb.write_string('\n  ]\n}\n')
	return sb.str()
}

fn print_summary(rep InspectReport) {
	arches_str := rep.elf.found_arches.join(',')
	println('=== es-cuda-inspect summary ===')
	println('Binary: ${rep.path} (target=${rep.target_arch}, found_arches=[${arches_str}], elf64=${rep.elf.valid_elf64}, fatbin_sec=${rep.elf.has_fatbin_section}, fatbin_magic=${rep.elf.fatbin_magic_count})')
	println('Kernels: ${rep.total_kernels} | Errors: ${rep.error_count} | Warnings: ${rep.warn_count} | Info: ${rep.info_count}')
	println('Breakdown: ILLEGAL_ARCH_ISA=${rep.illegal_isa_count} HIDDEN_STACK_FRAME_LMEM_RISK=${rep.hidden_stack_count} UNGUARDED_SMEM_HAZARD=${rep.unguarded_smem_count} NARROW_VECTOR_LOAD_WARNING=${rep.narrow_load_count} SW_FP16_BIT_LOOP=${rep.sw_fp16_count} MISSING_L2_EVICT_FIRST=${rep.missing_ef_count}')
	println('Occupancy: barrier_capped=${rep.barrier_capped_count} reg_cliff_limited=${rep.reg_cliff_count}')

	// Print all ERROR findings and top WARN/barrier/reg-cliff kernels
	mut shown_err := 0
	for k in rep.kernels {
		for f in k.findings {
			if f.severity == 'ERROR' {
				println('  [ERROR] ${f.code} [${k.arch}] ${k.name}: ${f.detail}')
				shown_err++
			}
		}
	}
	if rep.hidden_stack_count > 0 {
		println('--- Hidden Stack-Frame LMEM Risk (${rep.hidden_stack_count}) ---')
		mut n := 0
		for k in rep.kernels {
			if k.stack_bytes > 0 {
				println('  [${k.arch}] ${k.name} STACK=${k.stack_bytes}B LOCAL=${k.local_bytes}B REG=${k.regs}')
				n++
				if n >= 20 {
					if rep.hidden_stack_count > n {
						println('  ... (${rep.hidden_stack_count - n} more)')
					}
					break
				}
			}
		}
	}
	if rep.unguarded_smem_count > 0 {
		println('--- Unguarded SMEM Hazards (${rep.unguarded_smem_count}) ---')
		mut n := 0
		for k in rep.kernels {
			if has_finding(k, 'UNGUARDED_SMEM_HAZARD') {
				println('  [${k.arch}] ${k.name} STS=${k.sts.total()} LDS=${k.lds.total()} sync=${k.sync_count}')
				n++
				if n >= 20 {
					if rep.unguarded_smem_count > n {
						println('  ... (${rep.unguarded_smem_count - n} more)')
					}
					break
				}
			}
		}
	}
	if rep.barrier_capped_count > 0 {
		println('--- Barrier-Capped Kernels (${rep.barrier_capped_count}) ---')
		mut n := 0
		for k in rep.kernels {
			if k.occ.limiting_factor == 'barriers' {
				println('  [${k.arch}] ${k.name} barriers=${k.barriers_used}(${k.barrier_source}) blocks=${k.occ.active_blocks_per_sm} occ=${k.occ.occupancy_pct:.1f}%')
				n++
				if n >= 20 {
					break
				}
			}
		}
	}
	if rep.narrow_load_count > 0 {
		println('--- Narrow Vector Load Warnings (${rep.narrow_load_count}, showing top 20) ---')
		mut n := 0
		for k in rep.kernels {
			if has_finding(k, 'NARROW_VECTOR_LOAD_WARNING') {
				println('  [${k.arch}] ${k.name} ldg_tot=${k.ldg.total()} (64b=${k.ldg.w64},32b=${k.ldg.w32},16b=${k.ldg.w16},8b=${k.ldg.w8})')
				n++
				if n >= 20 {
					if rep.narrow_load_count > n {
						println('  ... (${rep.narrow_load_count - n} more)')
					}
					break
				}
			}
		}
	}
	if rep.reg_cliff_count > 0 {
		println('--- Register-Cliff Kernels (${rep.reg_cliff_count}, showing top 20 lowest occupancy) ---')
		mut cliff_list := []KernelReport{}
		for k in rep.kernels {
			if k.occ.limiting_factor == 'regs' && k.occ.next_reg_cliff > 0 {
				cliff_list << k
			}
		}
		cliff_list.sort(a.occ.occupancy_pct < b.occ.occupancy_pct)
		for i, k in cliff_list {
			if i >= 20 {
				println('  ... (${cliff_list.len - 20} more)')
				break
			}
			println('  [${k.arch}] ${k.name} REG=${k.regs} occ=${k.occ.occupancy_pct:.1f}% (${k.occ.active_warps_per_sm}w/SM) next_reg_cliff=${k.occ.next_reg_cliff}')
		}
	}
}

fn print_usage() {
	println('Usage: es-cuda-inspect --elf <path.so|.o|.a|cubin> [--arch <sm_86|sm_87|sm_89|sm_120|sm_120a|sm_120f>] [--json] [--summary] [--self-test]')
	println('       es-cuda-inspect --batch --arch <arch> --cache-dir <dir> --jobs <1..6> [--label <name>] [--emit-resource-stream <path>] <obj1> [obj2 ...]')
	println('       es-cuda-inspect --perf-lint <file_or_dir> [...]')
	println('       es-cuda-inspect --elf <path> [--baseline-json <file> [--strict-ratchet]] [--emit-baseline-json <file>]')
}

fn main() {
	args := os.args[1..]
	mut elf_path := ''
	mut target_arch := ''
	mut as_json := false
	mut as_summary := false
	mut self_test := false
	mut batch_mode := false
	mut cache_dir := ''
	mut jobs_req := 0
	mut batch_label := ''
	mut emit_res_stream := ''
	mut batch_objs := []string{}
	mut perf_lint_mode := false
	mut lint_paths := []string{}
	mut baseline_path := ''
	mut emit_baseline_path := ''
	mut strict_ratchet := false

	mut i := 0
	for i < args.len {
		match args[i] {
			'--elf' {
				if i + 1 >= args.len {
					eprintln('FATAL: --elf requires a path')
					exit(2)
				}
				elf_path = args[i + 1]
				i += 2
			}
			'--arch' {
				if i + 1 >= args.len {
					eprintln('FATAL: --arch requires a value')
					exit(2)
				}
				target_arch = args[i + 1]
				i += 2
			}
			'--batch' {
				batch_mode = true
				i++
			}
			'--cache-dir' {
				if i + 1 >= args.len {
					eprintln('FATAL: --cache-dir requires a directory')
					exit(2)
				}
				cache_dir = args[i + 1]
				i += 2
			}
			'--jobs' {
				if i + 1 >= args.len {
					eprintln('FATAL: --jobs requires an integer in 1..6')
					exit(2)
				}
				raw_j := args[i + 1].trim_space()
				jv := raw_j.int()
				if jv < 1 || jv.str() != raw_j {
					eprintln('FATAL: invalid --jobs value: ${raw_j} (must be integer >= 1)')
					exit(2)
				}
				jobs_req = jv
				i += 2
			}
			'--label' {
				if i + 1 >= args.len {
					eprintln('FATAL: --label requires a value')
					exit(2)
				}
				batch_label = args[i + 1]
				i += 2
			}
			'--emit-resource-stream' {
				if i + 1 >= args.len {
					eprintln('FATAL: --emit-resource-stream requires a path')
					exit(2)
				}
				emit_res_stream = args[i + 1]
				i += 2
			}
			'--perf-lint' {
				perf_lint_mode = true
				i++
			}
			'--baseline-json' {
				if i + 1 >= args.len {
					eprintln('FATAL: --baseline-json requires a file path')
					exit(2)
				}
				baseline_path = args[i + 1]
				i += 2
			}
			'--emit-baseline-json' {
				if i + 1 >= args.len {
					eprintln('FATAL: --emit-baseline-json requires a file path')
					exit(2)
				}
				emit_baseline_path = args[i + 1]
				i += 2
			}
			'--strict-ratchet' {
				strict_ratchet = true
				i++
			}
			'--json' {
				as_json = true
				i++
			}
			'--summary' {
				as_summary = true
				i++
			}
			'--self-test' {
				self_test = true
				i++
			}
			'-h', '--help' {
				print_usage()
				exit(0)
			}
			else {
				if perf_lint_mode && !args[i].starts_with('-') {
					lint_paths << args[i]
					i++
				} else if batch_mode && !args[i].starts_with('-') {
					batch_objs << args[i]
					i++
				} else {
					eprintln('FATAL: unknown argument: ${args[i]}')
					print_usage()
					exit(2)
				}
			}
		}
	}

	if self_test {
		exit(run_self_test())
	}

	if perf_lint_mode {
		exit(run_perf_lint_paths(lint_paths))
	}

	if target_arch != '' {
		arch_profile(target_arch) or {
			w := RefusalWitness{
				code:   'UNSUPPORTED_ARCH'
				target: target_arch
				reason: '${err}'
			}
			eprintln('FATAL [refusal_witness:${w.code}] ${w.target}: ${w.reason}')
			exit(2)
		}
	}

	if batch_mode {
		cuobjdump_bin := find_cuobjdump_bin() or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		exit(run_batch_mode(batch_objs, target_arch, cache_dir, jobs_req, batch_label,
			emit_res_stream, cuobjdump_bin))
	}

	if elf_path == '' {
		eprintln('FATAL: --elf <path> is required (or pass --self-test / --batch)')
		print_usage()
		exit(2)
	}

	cuobjdump_bin := find_cuobjdump_bin() or {
		eprintln('FATAL: ${err}')
		exit(2)
	}

	rep := run_cuobjdump_inspect(elf_path, target_arch, cuobjdump_bin) or {
		w := build_refusal_witnesses(elf_path, target_arch, ElfBinaryInfo{}, '${err}')
		for rw in w {
			eprintln('FATAL [refusal_witness:${rw.code}] ${rw.target}: ${rw.reason}')
		}
		exit(1)
	}

	if target_arch != '' && !rep.elf.target_arch_matched {
		w := build_refusal_witnesses(elf_path, target_arch, rep.elf, '')
		for rw in w {
			eprintln('FAIL [refusal_witness:${rw.code}] ${rw.target}: ${rw.reason}')
		}
		exit(1)
	}

	mut bounds_errors := 0
	for k in rep.kernels {
		for bf in check_symbolic_bounds(k) {
			eprintln('ERROR [${bf.code}] [${k.arch}] ${k.name}: ${bf.detail}')
			bounds_errors++
		}
	}

	if emit_baseline_path != '' {
		write_baseline_json_file(emit_baseline_path, rep.kernels) or {
			eprintln('FATAL: failed to write baseline JSON: ${err}')
			exit(1)
		}
	}
	mut baseline_errors := 0
	if baseline_path != '' {
		viols := check_baseline_json_file(baseline_path, rep.kernels, strict_ratchet) or {
			eprintln('FATAL: failed to verify baseline JSON: ${err}')
			exit(1)
		}
		for v in viols {
			eprintln('FAIL [spill-baseline]: ${v}')
			baseline_errors++
		}
	}

	if as_json {
		print(format_report_json(rep))
	} else if as_summary || !as_json {
		print_summary(rep)
	}

	if rep.error_count > 0 || bounds_errors > 0 || baseline_errors > 0 {
		exit(1)
	}
}
