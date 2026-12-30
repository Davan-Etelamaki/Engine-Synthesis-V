// Scope: LPT-balanced consolidated CUDA proof bundler for es_test_runner (--mode cuda_proofs).
// Compiles each tests/cuda/**/*.cu to a content-hashed relocatable .o with -Dmain=es_proof_main_<id>
// cached in .v3cache/cuda_proof_objs/ and links conflict-free LPT-balanced bundles into
// .v3cache/cuda_proof_bins/ so 86 proofs execute in ~10 CUDA processes instead of 86.
module main

import crypto.sha256
import os
import strings
import time

struct CudaProofUnit {
	rel        string
	sym_id     string
	takes_args bool
	has_setenv bool
	est_ms     i64
	symbols    []string
}

struct CudaProofBundleSpec {
	label      string
	files      []string
	sym_ids    []string
	takes_args []bool
	est_ms     i64
}

fn cuda_proof_sym_id(rel string) string {
	h := sha256.sum(rel.bytes()).hex()
	return 'es_proof_main_${h[..12]}'
}

fn parse_cuda_proof_unit(repo string, rel string, est_ms i64) CudaProofUnit {
	abs_path := os.join_path(repo, rel)
	content := os.read_file(abs_path) or {
		return CudaProofUnit{
			rel:        rel
			sym_id:     cuda_proof_sym_id(rel)
			takes_args: true
			has_setenv: true
			est_ms:     est_ms
		}
	}
	lines := content.split_into_lines()
	mut takes_args := true
	mut has_setenv := false
	mut symbols := []string{}
	mut depth := 0
	mut bc := 0
	mut in_anon_ns := false
	mut anon_ns_depth := -1

	for line in lines {
		trimmed := line.trim_space()
		if bc == 0 && !trimmed.starts_with('//') {
			if trimmed.contains('setenv(') || trimmed.contains('unsetenv(') {
				has_setenv = true
			}
		}
		if depth == 0 && bc == 0 && trimmed.len > 0 && !trimmed.starts_with('//')
			&& !trimmed.starts_with('/*') && !trimmed.starts_with('#') {
			if trimmed.starts_with('namespace {') || trimmed == 'namespace' {
				in_anon_ns = true
				anon_ns_depth = 0
			} else if trimmed.starts_with('int main()') {
				takes_args = false
			} else if trimmed.starts_with('int main(') {
				takes_args = true
			} else if !in_anon_ns {
				// Record non-static __global__ kernels and top-level non-static functions
				// so proofs with identically-named external symbols are placed in separate shards.
				is_static := trimmed.starts_with('static ') || trimmed.contains(' static ')
					|| trimmed.starts_with('inline ') || trimmed.starts_with('extern ')
					|| trimmed.starts_with('constexpr ') || trimmed.starts_with('template')
					|| trimmed.starts_with('struct ') || trimmed.starts_with('class ')
					|| trimmed.starts_with('enum ') || trimmed.starts_with('using ')
					|| trimmed.starts_with('typedef ') || trimmed.starts_with('namespace ')
				if !is_static && !trimmed.ends_with(';') {
					if lp := trimmed.index('(') {
						before := trimmed[..lp].trim_space()
						// Extract last identifier token before '('.
						mut end := before.len
						mut start := end
						for start > 0 && is_ident_char(before[start - 1]) {
							start--
						}
						if end > start {
							fname := before[start..end]
							if fname != 'main' && fname != 'if' && fname != 'for'
								&& fname != 'while' && fname != 'switch' && fname != 'return' {
								if fname !in symbols {
									symbols << fname
								}
							}
						}
					}
				}
			}
		}
		depth, bc = update_brace_depth(line, depth, bc)
		if in_anon_ns && depth <= anon_ns_depth {
			in_anon_ns = false
			anon_ns_depth = -1
		}
	}

	return CudaProofUnit{
		rel:        rel
		sym_id:     cuda_proof_sym_id(rel)
		takes_args: takes_args
		has_setenv: has_setenv
		est_ms:     est_ms
		symbols:    symbols
	}
}

struct CudaProofShard {
mut:
	units   []CudaProofUnit
	symbols map[string]bool
	est_ms  i64
}

fn (s &CudaProofShard) conflicts_with(u &CudaProofUnit) bool {
	for sym in u.symbols {
		if sym in s.symbols {
			return true
		}
	}
	return false
}

fn (mut s CudaProofShard) add(u CudaProofUnit) {
	s.units << u
	for sym in u.symbols {
		s.symbols[sym] = true
	}
	s.est_ms += u.est_ms
}

fn plan_cuda_proof_bundles(repo string, test_files []string, timings map[string]TimingRecord) []CudaProofBundleSpec {
	mut bundleable := []CudaProofUnit{cap: test_files.len}
	mut standalone := []CudaProofBundleSpec{}

	for rel in test_files {
		tkey := 'cuda_proofs:${rel}'
		raw_est := if rec := timings[tkey] { rec.run_ms } else { i64(1000) }
		// Subtract ~350ms per-process startup to approximate true in-bundle compute cost.
		est_ms := if raw_est > 400 { raw_est - 350 } else { i64(50) }
		u := parse_cuda_proof_unit(repo, rel, est_ms)
		// Keep env-mutating proofs and proofs sensitive to prior process-level CUDA scratch
		// state standalone so they never interact with sibling proofs in a bundle.
		if u.has_setenv || rel.ends_with('/test_gdn_proj_replay.cu')
			|| rel.ends_with('/test_gr_mix_fused_prefill.cu') {
			standalone << CudaProofBundleSpec{
				label:      u.rel
				files:      [u.rel]
				sym_ids:    [u.sym_id]
				takes_args: [u.takes_args]
				est_ms:     u.est_ms
			}
			continue
		}
		bundleable << u
	}

	mut specs := []CudaProofBundleSpec{cap: standalone.len + 14}
	for s in standalone {
		specs << s
	}

	if bundleable.len == 1 {
		u := bundleable[0]
		specs << CudaProofBundleSpec{
			label:      u.rel
			files:      [u.rel]
			sym_ids:    [u.sym_id]
			takes_args: [u.takes_args]
			est_ms:     u.est_ms
		}
	} else if bundleable.len > 1 {
		bundleable.sort(a.rel < b.rel)

		// Deterministic hash-bucket sharding across 12 conflict-free sequential bundles:
		// adding 1 new .cu proof perturbs at most its own bucket instead of rebalancing all 12.
		mut target_shards := 12
		if target_shards > bundleable.len {
			target_shards = bundleable.len
		}

		mut shards := []CudaProofShard{len: target_shards}
		for u in bundleable {
			h := sha256.sum(u.rel.bytes())
			home := int(((u64(h[0]) << 8) | u64(h[1])) % u64(target_shards))
			mut placed := -1
			for off := 0; off < target_shards; off++ {
				si := (home + off) % target_shards
				if !shards[si].conflicts_with(&u) {
					placed = si
					break
				}
			}
			if placed < 0 {
				shards << CudaProofShard{}
				placed = shards.len - 1
			}
			shards[placed].add(u)
		}

		for si, sh in shards {
			if sh.units.len == 0 {
				continue
			}
			mut sorted_u := sh.units.clone()
			sorted_u.sort(a.rel < b.rel)
			mut files := []string{cap: sorted_u.len}
			mut sym_ids := []string{cap: sorted_u.len}
			mut targs := []bool{cap: sorted_u.len}
			for u in sorted_u {
				files << u.rel
				sym_ids << u.sym_id
				targs << u.takes_args
			}
			label := if files.len == 1 {
				files[0]
			} else {
				'bundle:cuda_proofs:s${si}(${files.len})'
			}
			specs << CudaProofBundleSpec{
				label:      label
				files:      files
				sym_ids:    sym_ids
				takes_args: targs
				est_ms:     sh.est_ms
			}
		}
	}

	specs.sort_with_compare(fn (a &CudaProofBundleSpec, b &CudaProofBundleSpec) int {
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		if a.label < b.label {
			return -1
		}
		if a.label > b.label {
			return 1
		}
		return 0
	})
	return specs
}

fn resolve_nvcc_bin() string {
	for cand in ['/usr/local/cuda-13.5/bin/nvcc', '/usr/local/cuda-13.4/bin/nvcc',
		'/usr/local/cuda/bin/nvcc'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return os.find_abs_path_of_executable('nvcc') or { '' }
}

fn resolve_nvcc_version(nvcc_bin string, repo string, base_env map[string]string) string {
	if nvcc_bin.len == 0 {
		return 'none'
	}
	rc, out := run_proc_capture(nvcc_bin, ['--version'], repo, base_env)
	if rc == 0 {
		ver := out.trim_space()
		if ver.len > 0 {
			return ver
		}
	}
	return 'unknown'
}

fn cuda_gencode_arg(cuda_arch string) string {
	arch := if cuda_arch == 'sm_120' { 'sm_120a' } else { cuda_arch }
	num := if arch.starts_with('sm_') { arch[3..] } else { arch }
	return 'arch=compute_${num},code=${arch}'
}

fn ptxas_sidecar_path(obj_path string) string {
	return if obj_path.ends_with('.o') {
		'${obj_path[..obj_path.len - 2]}.ptxas'
	} else {
		'${obj_path}.ptxas'
	}
}

fn write_ptxas_sidecar(obj_path string, compiler_out string) ! {
	mut sb := strings.new_builder(256)
	for ln in compiler_out.split_into_lines() {
		if ln.contains('ptxas info') || ln.contains('lmem') || ln.contains('stack frame') {
			sb.writeln(ln)
		}
	}
	if sb.len == 0 {
		return
	}
	atomic_write_durable(ptxas_sidecar_path(obj_path), sb.str())!
}

fn (mut st RunnerState) link_cuda_proof_nvcc(inputs []string, lib_dir string, gencode string, tmp_bin string, env map[string]string) (int, string) {
	mut l_args := []string{}
	if st.has_lld {
		l_args << '-Xcompiler'
		l_args << '-fuse-ld=lld'
	}
	l_args << ['-gencode', gencode]
	l_args << inputs
	l_args << ['-L', lib_dir, '-les_kernels', '-Xlinker', '-rpath,${lib_dir}', '-lcublas',
		'-lcublasLt', '-o', tmp_bin]
	return run_proc_capture_abortable(st.nvcc_bin, l_args, st.cfg.repo, env, fn [mut st] () bool {
		return st.is_failed()
	})
}

fn (mut st RunnerState) compile_cuda_proof(job TestJob, worker_id int) (bool, i64, string) {
	sw := time.new_stopwatch()
	if st.nvcc_bin.len == 0 {
		return false, sw.elapsed().milliseconds(), 'nvcc not found'
	}
	slug := job.tfile.replace('/', '__')
	tmp_obj := os.join_path(st.cfg.work_tmp, 'cp_${worker_id}_${job.idx}.o')
	tmp_bin := os.join_path(st.cfg.cache_dir, '.tmp.${slug}.${os.getpid()}.${job.idx}')
	mut env := st.base_env.clone()
	if os.is_writable('/dev/shm') {
		shm_tmp := '/dev/shm/es_nvcc_tmp_${os.getuid()}'
		os.mkdir_all(shm_tmp) or {}
		env['TMPDIR'] = shm_tmp
	}
	gencode := cuda_gencode_arg(st.cfg.cuda_arch)
	mut c_exe := st.nvcc_bin
	mut c_args := []string{}
	if st.ccache_bin.len > 0 {
		c_exe = st.ccache_bin
		c_args << st.nvcc_bin
	}
	c_args << ['-O3', '-std=c++20', '--threads', '1', '-Xcompiler', '-Wall,-Wextra,-Werror,-pipe',
		'-gencode', gencode, '-I', 'kernels/include', '-I', 'kernels/cuda', '-I', 'tests/cuda/common',
		'-c', job.tfile, '-o', tmp_obj]
	crc, cout := run_proc_capture_abortable(c_exe, c_args, st.cfg.repo, env, fn [mut st] () bool {
		return st.is_failed()
	})
	if crc != 0 || !os.is_file(tmp_obj) {
		os.rm(tmp_obj) or {}
		return false, sw.elapsed().milliseconds(), cout
	}
	lib_dir := if st.cfg.local_cuda_dir.len > 0 {
		st.cfg.local_cuda_dir
	} else {
		os.join_path(st.cfg.repo, 'bin')
	}
	lrc, lout := st.link_cuda_proof_nvcc([tmp_obj], lib_dir, gencode, tmp_bin, env)
	os.rm(tmp_obj) or {}
	if lrc != 0 || !os.is_file(tmp_bin) {
		os.rm(tmp_bin) or {}
		return false, sw.elapsed().milliseconds(), lout
	}
	os.chmod(tmp_bin, 0o755) or {}
	if C.rename(&char(tmp_bin.str), &char(job.bin_path.str)) != 0 {
		os.rm(tmp_bin) or {}
		if !os.is_executable(job.bin_path) {
			return false, sw.elapsed().milliseconds(), 'atomic rename failed for ${job.bin_path}'
		}
	}
	return true, sw.elapsed().milliseconds(), ''
}

fn (mut st RunnerState) compile_cuda_proof_bundle(job TestJob, worker_id int) (bool, i64, string) {
	sw := time.new_stopwatch()
	if st.nvcc_bin.len == 0 {
		return false, sw.elapsed().milliseconds(), 'nvcc not found'
	}
	obj_dir := os.join_path(st.cfg.repo, '.v3cache', 'cuda_proof_objs')
	os.mkdir_all(obj_dir) or {
		return false, sw.elapsed().milliseconds(), 'mkdir_all(${obj_dir}) failed: ${err}'
	}

	mut env := st.base_env.clone()
	if os.is_writable('/dev/shm') {
		shm_tmp := '/dev/shm/es_nvcc_tmp_${os.getuid()}'
		os.mkdir_all(shm_tmp) or {}
		env['TMPDIR'] = shm_tmp
	}
	gencode := cuda_gencode_arg(st.cfg.cuda_arch)

	// Compile any uncached member .cu -> .o (cached independently by content hash).
	mut obj_paths := []string{cap: job.bundle_files.len}
	for i, rel in job.bundle_files {
		if st.is_failed() {
			return false, sw.elapsed().milliseconds(), 'aborted'
		}
		sym_id := job.proof_sym_ids[i]
		obj_path := job.proof_obj_paths[i]
		if !os.is_file(obj_path) || os.file_size(obj_path) <= 0 {
			if i < job.proof_legacy_obj_paths.len {
				promote_file_atomic(job.proof_legacy_obj_paths[i], obj_path)
			}
		}
		if !os.is_file(obj_path) || os.file_size(obj_path) <= 0 {
			tmp_obj := os.join_path(obj_dir, '.tmp.${os.getpid()}.${worker_id}.${job.idx}.${i}.o')
			mut c_exe := st.nvcc_bin
			mut c_args := []string{}
			if st.ccache_bin.len > 0 {
				c_exe = st.ccache_bin
				c_args << st.nvcc_bin
			}
			c_args << ['-O3', '-std=c++20', '--threads', '1', '-Xcompiler',
				'-Wall,-Wextra,-Werror,-pipe', '-gencode', gencode, '-I', 'kernels/include', '-I',
				'kernels/cuda', '-I', 'tests/cuda/common', '-Dmain=${sym_id}', '-c', rel, '-o',
				tmp_obj]
			crc, cout := run_proc_capture_abortable(c_exe, c_args, st.cfg.repo, env, fn [mut st] () bool {
				return st.is_failed()
			})
			if crc != 0 || !os.is_file(tmp_obj) {
				os.rm(tmp_obj) or {}
				return false, sw.elapsed().milliseconds(), 'compile ${rel} failed:\n${cout}'
			}
			if C.rename(&char(tmp_obj.str), &char(obj_path.str)) != 0 {
				os.rm(tmp_obj) or {}
				if !os.is_file(obj_path) {
					return false, sw.elapsed().milliseconds(), 'atomic rename failed for ${obj_path}'
				}
			}
			write_ptxas_sidecar(obj_path, cout) or {
				eprintln('[test_runner] WARN: write_ptxas_sidecar(${obj_path}) failed: ${err}')
			}
		}
		obj_paths << obj_path
	}

	// Generate sequential wrapper .cpp calling each es_proof_main_<id> in order.
	mut wsb := strings.new_builder(4096)
	wsb.write_string('#include <cstdio>\n')
	wsb.write_string('#include <cstdlib>\n')
	wsb.write_string('#include <cuda_runtime.h>\n')
	for i, _ in job.bundle_files {
		sym_id := job.proof_sym_ids[i]
		if job.proof_takes_args[i] {
			wsb.write_string('int ${sym_id}(int, char**);\n')
		} else {
			wsb.write_string('int ${sym_id}();\n')
		}
	}
	wsb.write_string('int main(int argc, char** argv) {\n')
	wsb.write_string('    (void)argc; (void)argv;\n')
	wsb.write_string('    setenv("CUDA_MODULE_LOADING", "LAZY", 0);\n')
	for i, rel in job.bundle_files {
		sym_id := job.proof_sym_ids[i]
		call := if job.proof_takes_args[i] { '${sym_id}(argc, argv)' } else { '${sym_id}()' }
		wsb.write_string('    {\n')
		wsb.write_string('        cudaError_t pre_sync = cudaDeviceSynchronize();\n')
		wsb.write_string('        cudaError_t pre_err = cudaGetLastError();\n')
		wsb.write_string('        if (pre_sync != cudaSuccess || pre_err != cudaSuccess) {\n')
		wsb.write_string('            cudaError_t e = (pre_sync != cudaSuccess) ? pre_sync : pre_err;\n')
		wsb.write_string('            std::fprintf(stderr, "FAIL [cuda-proof] ${rel} (sticky pre-entry CUDA error=%d: %s)\\n", (int)e, cudaGetErrorString(e));\n')
		wsb.write_string('            std::fflush(stderr);\n')
		wsb.write_string('            return (int)e;\n')
		wsb.write_string('        }\n')
		wsb.write_string('    }\n')
		wsb.write_string('    if (int rc = ${call}) {\n')
		wsb.write_string('        std::fprintf(stderr, "FAIL [cuda-proof] ${rel} (rc=%d)\\n", rc);\n')
		wsb.write_string('        std::fflush(stderr);\n')
		wsb.write_string('        return rc;\n')
		wsb.write_string('    }\n')
		wsb.write_string('    {\n')
		wsb.write_string('        cudaError_t post_sync = cudaDeviceSynchronize();\n')
		wsb.write_string('        cudaError_t post_err = cudaGetLastError();\n')
		wsb.write_string('        if (post_sync != cudaSuccess || post_err != cudaSuccess) {\n')
		wsb.write_string('            cudaError_t e = (post_sync != cudaSuccess) ? post_sync : post_err;\n')
		wsb.write_string('            std::fprintf(stderr, "FAIL [cuda-proof] ${rel} (async CUDA error=%d: %s)\\n", (int)e, cudaGetErrorString(e));\n')
		wsb.write_string('            std::fflush(stderr);\n')
		wsb.write_string('            return (int)e;\n')
		wsb.write_string('        }\n')
		wsb.write_string('    }\n')
		wsb.write_string('    std::puts("PASS [cuda-proof] ${rel}");\n')
		wsb.write_string('    std::fflush(stdout);\n')
	}
	wsb.write_string('    return 0;\n')
	wsb.write_string('}\n')

	wrap_cpp := os.join_path(st.cfg.work_tmp, 'cp_wrap_${os.getpid()}_${worker_id}_${job.idx}.cpp')
	os.write_file(wrap_cpp, wsb.str()) or {
		return false, sw.elapsed().milliseconds(), 'write wrapper failed: ${err}'
	}
	defer {
		os.rm(wrap_cpp) or {}
	}

	slug := job.tfile.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
	tmp_bin := os.join_path(st.cfg.cache_dir, '.tmp.${slug}.${os.getpid()}.${job.idx}')
	lib_dir := if st.cfg.local_cuda_dir.len > 0 {
		st.cfg.local_cuda_dir
	} else {
		os.join_path(st.cfg.repo, 'bin')
	}
	mut inputs := [wrap_cpp]
	for op in obj_paths {
		inputs << op
	}
	lrc, lout := st.link_cuda_proof_nvcc(inputs, lib_dir, gencode, tmp_bin, env)
	if lrc != 0 || !os.is_file(tmp_bin) {
		os.rm(tmp_bin) or {}
		return false, sw.elapsed().milliseconds(), lout
	}
	os.chmod(tmp_bin, 0o755) or {}
	if C.rename(&char(tmp_bin.str), &char(job.bin_path.str)) != 0 {
		os.rm(tmp_bin) or {}
		if !os.is_executable(job.bin_path) {
			return false, sw.elapsed().milliseconds(), 'atomic rename failed for ${job.bin_path}'
		}
	}
	return true, sw.elapsed().milliseconds(), ''
}
