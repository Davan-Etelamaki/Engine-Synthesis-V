module main

// Minimal NVRTC compile helper CLI (A2-B10).
// Supports --probe (reports CUDA toolkit NVRTC PCH capability + -D_CCCL_META_UNROLL_LIMIT=10),
// --strip <in.ptx> <out.ptx> (runs fixed-point unused .global stripping), and --help.
import os

const default_cuda_home = '/usr/local/cuda-13.5'
const cccl_unroll_flag = '-D_CCCL_META_UNROLL_LIMIT=10'

fn nvrtc_lib_path() string {
	cuda_home := os.getenv_opt('CUDA_HOME') or { default_cuda_home }
	cand := os.join_path(cuda_home, 'lib64', 'libnvrtc.so')
	if os.exists(cand) {
		return cand
	}
	return ''
}

fn probe_nvrtc_pch() int {
	lib := nvrtc_lib_path()
	if lib.len == 0 {
		eprintln('[es-ptx-worker] ERROR: libnvrtc.so not found (set CUDA_HOME)')
		return 1
	}
	strings_bin := os.find_abs_path_of_executable('strings') or {
		eprintln('[es-ptx-worker] ERROR: strings utility not found on PATH')
		return 1
	}
	mut p := os.new_process(strings_bin)
	p.set_args([lib])
	p.set_redirect_stdio()
	p.run()
	out := p.stdout_slurp()
	p.wait()
	if p.code != 0 || !out.contains('--create-pch') || !out.contains('--use-pch') {
		eprintln('[es-ptx-worker] ERROR: libnvrtc.so at ${lib} lacks --create-pch/--use-pch support')
		return 1
	}
	println('NVRTC_LIB=${lib}')
	println('PCH_FLAGS=--create-pch,--use-pch')
	println('CCCL_FLAG=${cccl_unroll_flag}')
	return 0
}

fn run_strip_cmd(in_path string, out_path string) int {
	ptx := os.read_file(in_path) or {
		eprintln('[es-ptx-worker] ERROR: cannot read ${in_path}: ${err}')
		return 1
	}
	cleaned, stripped := strip_unused_ptx_globals(ptx) or {
		eprintln('[es-ptx-worker] ERROR: ${err}')
		return 1
	}
	tmp := '${out_path}.tmp.${os.getpid()}'
	os.write_file(tmp, cleaned) or {
		eprintln('[es-ptx-worker] ERROR: cannot write ${tmp}: ${err}')
		return 1
	}
	os.mv(tmp, out_path) or {
		os.rm(tmp) or {
			eprintln('[es-ptx-worker] WARN: failed to remove ${tmp}: ${err}')
		}
		eprintln('[es-ptx-worker] ERROR: atomic rename failed for ${out_path}: ${err}')
		return 1
	}
	println('STRIPPED_GLOBALS=${stripped}')
	return 0
}

fn main() {
	args := os.args[1..]
	if args.len == 0 || args[0] == '--help' || args[0] == '-h' {
		println('Usage: es-ptx-worker [--probe | --strip <in.ptx> <out.ptx>]')
		println('  --probe                  Verify installed libnvrtc.so PCH flags and CCCL unroll flag')
		println('  --strip <in.ptx> <out>   Strip unused module-scope PTX .global definitions')
		return
	}
	if args[0] == '--probe' {
		exit(probe_nvrtc_pch())
	}
	if args[0] == '--strip' {
		if args.len != 3 {
			eprintln('[es-ptx-worker] ERROR: --strip requires <in.ptx> <out.ptx>')
			exit(2)
		}
		exit(run_strip_cmd(args[1], args[2]))
	}
	eprintln('[es-ptx-worker] ERROR: unknown argument: ${args[0]}')
	exit(2)
}
