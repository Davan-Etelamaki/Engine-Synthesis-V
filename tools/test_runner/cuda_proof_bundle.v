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
		bundleable.sort_with_compare(fn (a &CudaProofUnit, b &CudaProofUnit) int {
			if a.est_ms != b.est_ms {
				return if a.est_ms > b.est_ms { -1 } else { 1 }
			}
			if a.rel < b.rel {
				return -1
			}
			if a.rel > b.rel {
				return 1
			}
			return 0
		})

		// Pack the ~82 bundleable proofs into 12 conflict-free LPT-balanced sequential bundles
		// (~6-7 proofs per bundle). With 4 standalone proofs = 16 total processes (5.4x fewer
		// than 86), running cleanly in one wave with zero inter-thread CUDA graph/alloc races.
		mut target_shards := 12
		if target_shards > bundleable.len {
			target_shards = bundleable.len
		}

		mut shards := []CudaProofShard{len: target_shards}
		for u in bundleable {
			mut best_idx := -1
			for si := 0; si < shards.len; si++ {
				if shards[si].conflicts_with(&u) {
					continue
				}
				if best_idx < 0 || shards[si].est_ms < shards[best_idx].est_ms
					|| (shards[si].est_ms == shards[best_idx].est_ms
					&& shards[si].units.len < shards[best_idx].units.len) {
					best_idx = si
				}
			}
			if best_idx < 0 {
				shards << CudaProofShard{}
				best_idx = shards.len - 1
			}
			shards[best_idx].add(u)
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
			tmp_obj := os.join_path(obj_dir, '.tmp.${os.getpid()}.${worker_id}.${job.idx}.${i}.o')
			mut c_exe := st.nvcc_bin
			mut c_args := []string{}
			if st.ccache_bin.len > 0 {
				c_exe = st.ccache_bin
				c_args << st.nvcc_bin
			}
			c_args << ['-O3', '-std=c++20', '--threads', '0', '-Xcompiler',
				'-Wall,-Wextra,-Werror,-pipe', '-gencode', gencode, '-I', 'kernels/include',
				'-I', 'tests/cuda/common', '-Dmain=${sym_id}', '-c', rel, '-o', tmp_obj]
			crc, cout := run_proc_capture(c_exe, c_args, st.cfg.repo, env)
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
		}
		obj_paths << obj_path
	}

	// Generate sequential wrapper .cpp calling each es_proof_main_<id> in order.
	mut wsb := strings.new_builder(4096)
	wsb.write_string('#include <cstdio>\n')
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
	for i, rel in job.bundle_files {
		sym_id := job.proof_sym_ids[i]
		call := if job.proof_takes_args[i] { '${sym_id}(argc, argv)' } else { '${sym_id}()' }
		wsb.write_string('    (void)cudaDeviceSynchronize();\n')
		wsb.write_string('    (void)cudaGetLastError();\n')
		wsb.write_string('    if (int rc = ${call}) {\n')
		wsb.write_string('        std::fprintf(stderr, "FAIL [cuda-proof] ${rel} (rc=%d)\\n", rc);\n')
		wsb.write_string('        std::fflush(stderr);\n')
		wsb.write_string('        return rc;\n')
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
	mut l_args := []string{}
	if st.has_lld {
		l_args << '-Xcompiler'
		l_args << '-fuse-ld=lld'
	}
	lib_dir := if st.cfg.local_cuda_dir.len > 0 {
		st.cfg.local_cuda_dir
	} else {
		os.join_path(st.cfg.repo, 'bin')
	}
	l_args << ['-gencode', gencode, wrap_cpp]
	for op in obj_paths {
		l_args << op
	}
	l_args << ['-L', lib_dir, '-les_kernels', '-Xlinker', '-rpath,${lib_dir}', '-lcublas',
		'-lcublasLt', '-o', tmp_bin]
	lrc, lout := run_proc_capture(st.nvcc_bin, l_args, st.cfg.repo, env)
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
