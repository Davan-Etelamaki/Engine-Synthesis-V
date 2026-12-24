// Scope: Parallel content-hashed test compiler & runner for fast_verify.sh.
// Caches ONLY compiled test binaries in <repo>/.v3cache/test_bins keyed by full
// transitive source/header/compiler/lib SHA256; executes EVERY test binary on EVERY run.
module main

import crypto.sha256
import os
import strings
import sync
import time

#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct C.stat {
	st_size i64
	st_mode u32
}

fn C.open(pathname &char, flags int) int
fn C.close(fd int) int
fn C.fstat(fd int, buf &C.stat) int
fn C.mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr
fn C.munmap(addr voidptr, length u64) int
fn C.rename(oldpath &char, newpath &char) int

const s_ifmt = u32(0o170000)
const s_ifreg = u32(0o100000)
const cache_max_files = 4000
const cache_target_files = 3000
const cache_max_bytes = i64(12884901888) // 12 GiB (378 tcc test bins ~4-6 GiB)
const cache_target_bytes = i64(9663676416) // 9 GiB
const auto_o2_threshold_ms = i64(2000)

struct TimingRecord {
mut:
	run_ms  i64
	cc_tier string
}

struct RunnerConfig {
mut:
	repo           string
	mode           string = 'cpu'
	list_file      string
	v_bin          string
	vcache         string
	cache_dir      string
	work_tmp       string
	fail_fast      string
	jobs           int = 8
	run_jobs       int
	cc_mode        string = 'tcc'
	local_cuda_dir string
	local_cuda_sha string
	cuda_arch      string
	timeout_sec    int = 30
	slow_ms        i64 = 500
}

struct FileHashEntry {
	rel           string
	hash          string
	imports       []string
	exclusive_gpu bool
}

struct TestJob {
	idx              int
	tfile            string
	bin_path         string
	cc_tier          string
	exclusive_gpu    bool
	bundle_pkg       string
	bundle_mod       string
	bundle_files     []string
	proof_sym_ids    []string
	proof_takes_args []bool
	proof_obj_paths  []string
}

struct TestResult {
mut:
	tfile      string
	cc_tier    string
	hit        bool
	compile_ms i64
	run_ms     i64
	ok         bool
}

struct CacheEntry {
	path  string
	size  i64
	mtime i64
}

struct RunnerState {
	cfg        RunnerConfig
	jobs_list  []TestJob
	base_env   map[string]string
	timeout_b  string
	nvcc_bin   string
	ccache_bin string
	has_lld    bool
mut:
	q_mu        &sync.Mutex = sync.new_mutex()
	out_mu           &sync.Mutex = sync.new_mutex()
	excl_mu          &sync.Mutex = sync.new_mutex()
	run_sem          &sync.Semaphore
	next_idx         int
	failed           bool
	active_tmp_files map[string]bool
	results          []TestResult
	hits        int
	misses      int
	sum_comp_ms i64
	sum_run_ms  i64
}

fn bytes_need_exclusive_gpu(data []u8) bool {
	if data.len == 0 {
		return false
	}
	s := unsafe { tos(data.data, data.len) }
	return s.contains('mem_get_info') || s.contains('free_vram') || s.contains('vram_free')
}

fn hash_file_fast(abs_path string) !(string, []string, bool) {
	is_v := abs_path.ends_with('.v')
	fd := C.open(&char(abs_path.str), C.O_RDONLY)
	if fd < 0 {
		return error('open failed: ${abs_path}')
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		C.close(fd)
		return error('fstat failed: ${abs_path}')
	}
	if (st.st_mode & s_ifmt) != s_ifreg || st.st_size <= 0 {
		C.close(fd)
		return sha256.sum([]u8{}).hex(), []string{}, false
	}
	sz := u64(st.st_size)
	raw := C.mmap(unsafe { nil }, sz, C.PROT_READ, C.MAP_PRIVATE, fd, 0)
	C.close(fd)
	if raw == unsafe { voidptr(i64(-1)) } {
		return error('mmap failed: ${abs_path}')
	}
	data := unsafe { (&u8(raw)).vbytes(int(st.st_size)) }
	digest := sha256.sum(data).hex()
	mut imports := []string{}
	mut excl_gpu := false
	if is_v {
		imports = extract_v_imports(data)
		if abs_path.ends_with('_gpu_test.v') || abs_path.ends_with('_gpu_integration_test.v') {
			excl_gpu = bytes_need_exclusive_gpu(data)
		}
	}
	C.munmap(raw, sz)
	return digest, imports, excl_gpu
}

fn extract_v_imports(data []u8) []string {
	mut out := []string{}
	mut i := 0
	n := data.len
	for i < n {
		// Skip leading spaces/tabs on line.
		for i < n && (data[i] == ` ` || data[i] == `\t`) {
			i++
		}
		if i + 7 < n && data[i] == `i` && data[i + 1] == `m` && data[i + 2] == `p`
			&& data[i + 3] == `o` && data[i + 4] == `r` && data[i + 5] == `t`
			&& (data[i + 6] == ` ` || data[i + 6] == `\t`) {
			mut j := i + 7
			for j < n && (data[j] == ` ` || data[j] == `\t`) {
				j++
			}
			start := j
			for j < n && ((data[j] >= `a` && data[j] <= `z`) || (data[j] >= `A` && data[j] <= `Z`)
				|| (data[j] >= `0` && data[j] <= `9`) || data[j] == `_` || data[j] == `.`) {
				j++
			}
			if j > start {
				mod_name := unsafe { tos(&data[start], j - start) }.clone()
				if mod_name !in out {
					out << mod_name
				}
			}
		}
		// Advance to next line.
		for i < n && data[i] != `\n` {
			i++
		}
		if i < n {
			i++
		}
	}
	return out
}

fn walk_collect(base_dir string, prefix string, exts []string, mut out []string) {
	if !os.is_dir(base_dir) {
		return
	}
	entries := os.ls(base_dir) or { return }
	for name in entries {
		if name.starts_with('.') || name.starts_with('_es_gpu_bundle_')
			|| name.starts_with('_es_bundle_') {
			continue
		}
		full := os.join_path(base_dir, name)
		rel := if prefix.len > 0 { '${prefix}/${name}' } else { name }
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			walk_collect(full, rel, exts, mut out)
		} else if os.is_file(full) {
			for ext in exts {
				if name.ends_with(ext) {
					out << rel
					break
				}
			}
		}
	}
}

fn hash_files_parallel(repo string, rels []string, workers int) ![]FileHashEntry {
	n := rels.len
	if n == 0 {
		return []FileHashEntry{}
	}
	mut entries := []FileHashEntry{len: n}
	mut w := workers
	if w < 1 {
		w = 1
	}
	if w > n {
		w = n
	}
	if w == 1 || n < 32 {
		for i, rel in rels {
			h, imps, eg := hash_file_fast(os.join_path(repo, rel))!
			entries[i] = FileHashEntry{
				rel:           rel
				hash:          h
				imports:       imps
				exclusive_gpu: eg
			}
		}
		return entries
	}
	mut threads := []thread !{}
	chunk := (n + w - 1) / w
	for t := 0; t < w; t++ {
		start := t * chunk
		if start >= n {
			break
		}
		mut end := start + chunk
		if end > n {
			end = n
		}
		threads << spawn fn [repo, rels, start, end] (mut entries []FileHashEntry) ! {
			for i := start; i < end; i++ {
				rel := rels[i]
				h, imps, eg := hash_file_fast(os.join_path(repo, rel))!
				entries[i] = FileHashEntry{
					rel:           rel
					hash:          h
					imports:       imps
					exclusive_gpu: eg
				}
			}
		}(mut entries)
	}
	for th in threads {
		th.wait()!
	}
	return entries
}

fn resolve_v_version(v_bin string, repo string, base_env map[string]string) string {
	rc, out := run_proc_capture(v_bin, ['-version'], repo, base_env)
	if rc == 0 {
		ver := out.trim_space()
		if ver.len > 0 {
			return ver
		}
	}
	// Fallback for mock v binaries in self-tests: bind to binary content hash.
	h, _, _ := hash_file_fast(v_bin) or { return 'unknown' }
	return 'bin:${h}'
}

fn lpt_priority(tfile string, mode string, excl_gpu bool) int {
	if mode == 'gpu' {
		// Start heaviest parallel GPU tests first (src/cuda/*, src/model/*) and run
		// exclusive-VRAM tests last so parallel workers stay saturated.
		if excl_gpu {
			return 3
		}
		if tfile.starts_with('src/cuda/') {
			return 0
		}
		if tfile.starts_with('src/model/') || tfile.starts_with('src/diffusion/') {
			return 1
		}
		return 2
	}
	// Root src/*_test.v and src/server/* import the broadest graph (longest compile/run).
	if tfile.starts_with('src/server/') || os.dir(tfile) == 'src' {
		return 0
	}
	if tfile.starts_with('src/diffusion/') || tfile.starts_with('src/model/')
		|| tfile.starts_with('src/scheduler/') {
		return 1
	}
	return 2
}

fn load_timings(cache_dir string) map[string]TimingRecord {
	mut m := map[string]TimingRecord{}
	path := os.join_path(cache_dir, '.timings.tsv')
	lines := os.read_lines(path) or { return m }
	for ln in lines {
		parts := ln.split('\t')
		if parts.len >= 3 {
			m[parts[0]] = TimingRecord{
				run_ms:  parts[1].i64()
				cc_tier: parts[2]
			}
		}
	}
	return m
}

fn save_timings(cache_dir string, mode string, prev map[string]TimingRecord, results []TestResult, has_gcc bool, allow_promote bool) {
	mut merged := prev.clone()
	for r in results {
		if !r.ok || r.tfile.len == 0 {
			continue
		}
		key := '${mode}:${r.tfile}'
		mut next_tier := r.cc_tier
		if allow_promote && has_gcc && r.run_ms >= auto_o2_threshold_ms && next_tier != 'gcc_o2' {
			next_tier = 'gcc_o2'
		}
		merged[key] = TimingRecord{
			run_ms:  r.run_ms
			cc_tier: next_tier
		}
	}
	mut keys := merged.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 64)
	for k in keys {
		rec := merged[k]
		sb.write_string('${k}\t${rec.run_ms}\t${rec.cc_tier}\n')
	}
	path := os.join_path(cache_dir, '.timings.tsv')
	tmp := '${path}.tmp.${os.getpid()}'
	os.write_file(tmp, sb.str()) or { return }
	if C.rename(&char(tmp.str), &char(path.str)) != 0 {
		os.rm(tmp) or {}
	}
}

struct SortItem {
	tfile  string
	prio   int
	est_ms i64
}

fn order_lpt(files []string, mode string, excl_map map[string]bool, timings map[string]TimingRecord) []string {
	mut items := []SortItem{cap: files.len}
	for f in files {
		key := '${mode}:${f}'
		est := if rec := timings[key] { rec.run_ms } else { i64(0) }
		items << SortItem{
			tfile:  f
			prio:   lpt_priority(f, mode, excl_map[f] or { false })
			est_ms: est
		}
	}
	// Exclusive GPU tests stay last (prio == 3); among all others, sort by known
	// run_ms descending (true LPT), breaking ties by static prio then path.
	items.sort_with_compare(fn (a &SortItem, b &SortItem) int {
		a_excl := a.prio == 3
		b_excl := b.prio == 3
		if a_excl != b_excl {
			return if a_excl { 1 } else { -1 }
		}
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		if a.prio != b.prio {
			return if a.prio < b.prio { -1 } else { 1 }
		}
		if a.tfile < b.tfile {
			return -1
		}
		if a.tfile > b.tfile {
			return 1
		}
		return 0
	})
	mut out := []string{cap: items.len}
	for it in items {
		out << it.tfile
	}
	return out
}

fn (mut st RunnerState) is_failed() bool {
	st.q_mu.lock()
	f := st.failed
	st.q_mu.unlock()
	if f {
		return true
	}
	if st.cfg.fail_fast.len > 0 && os.exists(st.cfg.fail_fast) {
		st.q_mu.lock()
		st.failed = true
		st.q_mu.unlock()
		return true
	}
	return false
}

fn (mut st RunnerState) record_failure(reason string, label string, out_text string) {
	st.q_mu.lock()
	already := st.failed
	st.failed = true
	st.q_mu.unlock()
	if already {
		return
	}
	if st.cfg.fail_fast.len > 0 && !os.exists(st.cfg.fail_fast) {
		os.write_file(st.cfg.fail_fast, '${reason}\n') or {}
	}
	st.out_mu.lock()
	eprintln(label)
	lines := out_text.split_into_lines()
	start := if lines.len > 30 { lines.len - 30 } else { 0 }
	for i := start; i < lines.len; i++ {
		eprintln(lines[i])
	}
	st.out_mu.unlock()
}

fn run_proc_capture(exe string, args []string, work_dir string, env_map map[string]string) (int, string) {
	mut p := os.new_process(exe)
	p.set_args(args)
	p.set_work_folder(work_dir)
	p.set_environment(env_map)
	p.set_redirect_stdio()
	p.run()
	mut sb := strings.new_builder(256)
	for {
		out_chunk := p.stdout_read()
		if out_chunk.len > 0 {
			sb.write_string(out_chunk)
		}
		err_chunk := p.stderr_read()
		if err_chunk.len > 0 {
			sb.write_string(err_chunk)
		}
		if !p.is_alive() {
			break
		}
		if out_chunk.len == 0 && err_chunk.len == 0 {
			time.sleep(1 * time.millisecond)
		}
	}
	p.wait()
	out_rem := p.stdout_slurp()
	if out_rem.len > 0 {
		sb.write_string(out_rem)
	}
	err_rem := p.stderr_slurp()
	if err_rem.len > 0 {
		sb.write_string(err_rem)
	}
	rc := p.code
	p.close()
	return rc, sb.str()
}

fn build_gpu_env(base_env map[string]string, local_cuda_dir string, vtmp string, vcache string) map[string]string {
	mut env := base_env.clone()
	if vtmp.len > 0 {
		env['VTMP'] = vtmp
	}
	if vcache.len > 0 {
		env['V3CACHE'] = vcache
	}
	if local_cuda_dir.len > 0 {
		so_path := '${local_cuda_dir}/libes_kernels.so'
		prev_ld := env['LD_LIBRARY_PATH'] or { '' }
		env['LD_LIBRARY_PATH'] = if prev_ld.len > 0 {
			'${local_cuda_dir}:${prev_ld}'
		} else {
			local_cuda_dir
		}
		prev_lib := env['LIBRARY_PATH'] or { '' }
		env['LIBRARY_PATH'] = if prev_lib.len > 0 {
			'${local_cuda_dir}:${prev_lib}'
		} else {
			local_cuda_dir
		}
		prev_pre := env['LD_PRELOAD'] or { '' }
		env['LD_PRELOAD'] = if prev_pre.len > 0 { '${so_path}:${prev_pre}' } else { so_path }
	}
	return env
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
	c_args << ['-O3', '-std=c++20', '--threads', '0', '-Xcompiler', '-Wall,-Wextra,-Werror,-pipe',
		'-gencode', gencode, '-I', 'kernels/include', '-I', 'tests/cuda/common', '-c', job.tfile,
		'-o', tmp_obj]
	crc, cout := run_proc_capture(c_exe, c_args, st.cfg.repo, env)
	if crc != 0 || !os.is_file(tmp_obj) {
		os.rm(tmp_obj) or {}
		return false, sw.elapsed().milliseconds(), cout
	}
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
	l_args << ['-gencode', gencode, tmp_obj, '-L', lib_dir, '-les_kernels', '-Xlinker',
		'-rpath,${lib_dir}', '-lcublas', '-lcublasLt', '-o', tmp_bin]
	lrc, lout := run_proc_capture(st.nvcc_bin, l_args, st.cfg.repo, env)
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

fn (mut st RunnerState) compile_test(job TestJob, worker_id int) (bool, i64, string) {
	if st.cfg.mode == 'cuda_proofs' {
		if job.bundle_files.len > 1 {
			return st.compile_cuda_proof_bundle(job, worker_id)
		}
		return st.compile_cuda_proof(job, worker_id)
	}
	sw := time.new_stopwatch()
	slug := job.tfile.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
	vtmp := os.join_path(st.cfg.work_tmp, 'vt_${st.cfg.mode}_${worker_id}_${job.idx}')
	os.mkdir_all(vtmp) or {}
	tmp_bin := os.join_path(st.cfg.cache_dir, '.tmp.${slug}.${os.getpid()}.${job.idx}')
	mut target_v_file := job.tfile
	mut temp_bundle_abs := ''
	if job.bundle_files.len > 1 {
		src_text := assemble_gpu_bundle_source(st.cfg.repo, job.bundle_mod, job.bundle_files) or {
			os.rmdir_all(vtmp) or {}
			return false, sw.elapsed().milliseconds(), 'bundle assemble failed: ${err}'
		}
		bundle_rel := os.join_path(job.bundle_pkg, '_es_bundle_${os.getpid()}_${worker_id}_${job.idx}_test.v')
		temp_bundle_abs = os.join_path(st.cfg.repo, bundle_rel)
		os.write_file(temp_bundle_abs, src_text) or {
			os.rmdir_all(vtmp) or {}
			return false, sw.elapsed().milliseconds(), 'bundle write failed: ${err}'
		}
		st.q_mu.lock()
		st.active_tmp_files[temp_bundle_abs] = true
		st.q_mu.unlock()
		target_v_file = bundle_rel
	}
	defer {
		if temp_bundle_abs.len > 0 {
			os.rm(temp_bundle_abs) or {}
			st.q_mu.lock()
			st.active_tmp_files.delete(temp_bundle_abs)
			st.q_mu.unlock()
		}
	}
	env := build_gpu_env(st.base_env, if st.cfg.mode == 'gpu' {
		st.cfg.local_cuda_dir
	} else {
		''
	}, vtmp, st.cfg.vcache)

	mut cc_modes := []string{}
	if job.cc_tier == 'gcc_o2' {
		cc_modes << 'gcc_o2'
	} else if job.cc_tier == 'tcc' {
		cc_modes << 'tcc'
		if st.cfg.mode == 'cpu' {
			cc_modes << 'gcc_o0'
		}
	} else {
		cc_modes << 'gcc_o0'
	}

	mut last_rc := 1
	mut last_out := ''
	for attempt_idx, ccm in cc_modes {
		if st.is_failed() {
			os.rmdir_all(vtmp) or {}
			os.rm(tmp_bin) or {}
			return false, sw.elapsed().milliseconds(), 'aborted'
		}
		mut args := []string{}
		if ccm == 'tcc' {
			args << '-cc'
			args << 'tcc'
		} else if ccm == 'gcc_o2' {
			args << '-cc'
			args << 'gcc'
			args << '-cflags'
			args << '-O2'
		} else {
			args << '-cc'
			args << 'gcc'
			args << '-cflags'
			args << '-O0'
		}
		args << '-enable-globals'
		if st.cfg.mode == 'gpu' && st.cfg.local_cuda_dir.len > 0 {
			args << '-d'
			args << 'cuda'
			args << '-ldflags'
			args << '-L${st.cfg.local_cuda_dir} -Wl,-rpath,${st.cfg.local_cuda_dir}'
		}
		args << '-path'
		args << 'src:@vlib:@vmodules'
		args << '-o'
		args << tmp_bin
		args << target_v_file

		rc, out := run_proc_capture(st.cfg.v_bin, args, st.cfg.repo, env)
		last_rc = rc
		last_out = out
		if rc == 0 && os.is_file(tmp_bin) {
			break
		}
		// Only retry with gcc if tcc failed at the C-compilation stage (not V frontend error).
		if attempt_idx == 0 && cc_modes.len > 1 {
			if !out.contains('tcc') && !out.contains('.c:') && !out.contains('C error') {
				break
			}
		}
	}
	os.rmdir_all(vtmp) or {}
	if last_rc != 0 || !os.is_file(tmp_bin) {
		os.rm(tmp_bin) or {}
		return false, sw.elapsed().milliseconds(), last_out
	}
	os.chmod(tmp_bin, 0o755) or {}
	if C.rename(&char(tmp_bin.str), &char(job.bin_path.str)) != 0 {
		// Another worker may have populated the exact same content-hashed path.
		os.rm(tmp_bin) or {}
		if !os.is_executable(job.bin_path) {
			return false, sw.elapsed().milliseconds(), 'atomic rename failed for ${job.bin_path}'
		}
	}
	return true, sw.elapsed().milliseconds(), ''
}

fn (mut st RunnerState) run_worker(worker_id int) {
	for {
		if st.is_failed() {
			return
		}
		st.q_mu.lock()
		if st.next_idx >= st.jobs_list.len {
			st.q_mu.unlock()
			return
		}
		idx := st.next_idx
		st.next_idx++
		st.q_mu.unlock()

		job := st.jobs_list[idx]
		mut hit := os.is_executable(job.bin_path) && os.file_size(job.bin_path) > 0
		mut comp_ms := i64(0)
		if !hit {
			ok_c, cms, cout := st.compile_test(job, worker_id)
			comp_ms = cms
			if !ok_c {
				st.record_failure('${st.cfg.mode}_compile:${job.tfile}', 'FAIL [test] ${job.tfile} (compile failed)',
					cout)
				return
			}
		}
		if st.is_failed() {
			return
		}
		// Execute compiled binary under bounded run semaphore.
		// GPU tests that measure global VRAM (cudaMemGetInfo) acquire exclusive access.
		if job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1 {
			st.excl_mu.lock()
			for _ in 0 .. st.cfg.run_jobs {
				st.run_sem.wait()
			}
		} else {
			st.run_sem.wait()
		}
		if st.is_failed() {
			if job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1 {
				for _ in 0 .. st.cfg.run_jobs {
					st.run_sem.post()
				}
				st.excl_mu.unlock()
			} else {
				st.run_sem.post()
			}
			return
		}
		run_sw := time.new_stopwatch()
		run_env := build_gpu_env(st.base_env, if st.cfg.mode == 'gpu' || st.cfg.mode == 'cuda_proofs' {
			st.cfg.local_cuda_dir
		} else {
			''
		}, '', '')
		mut rc := 0
		mut rout := ''
		mut exec_args := []string{}
		if st.cfg.mode == 'cuda_proofs' {
			exec_args << '--quick'
		}
		if st.timeout_b.len > 0 && st.cfg.timeout_sec > 0 {
			mut t_args := ['${st.cfg.timeout_sec}', job.bin_path]
			t_args << exec_args
			rc, rout = run_proc_capture(st.timeout_b, t_args, st.cfg.repo, run_env)
		} else {
			rc, rout = run_proc_capture(job.bin_path, exec_args, st.cfg.repo, run_env)
		}
		run_ms := run_sw.elapsed().milliseconds()
		if job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1 {
			for _ in 0 .. st.cfg.run_jobs {
				st.run_sem.post()
			}
			st.excl_mu.unlock()
		} else {
			st.run_sem.post()
		}

		if rc != 0 {
			st.record_failure('${st.cfg.mode}_run:${job.tfile}', 'FAIL [test] ${job.tfile} (rc=${rc})',
				rout)
			return
		}
		st.out_mu.lock()
		if job.bundle_files.len > 1 {
			for mf in job.bundle_files {
				println('PASS [test] ${mf}')
			}
		} else {
			println('PASS [test] ${job.tfile}')
		}
		st.results[idx] = TestResult{
			tfile:      job.tfile
			cc_tier:    job.cc_tier
			hit:        hit
			compile_ms: comp_ms
			run_ms:     run_ms
			ok:         true
		}
		if hit {
			st.hits++
		} else {
			st.misses++
		}
		st.sum_comp_ms += comp_ms
		st.sum_run_ms += run_ms
		st.out_mu.unlock()
	}
}

fn prune_cache(cache_dir string) {
	entries := os.ls(cache_dir) or { return }
	mut items := []CacheEntry{cap: entries.len}
	mut total_bytes := i64(0)
	for name in entries {
		if name.starts_with('.tmp.') || name.starts_with('.timings') {
			continue
		}
		full := os.join_path(cache_dir, name)
		sz := os.file_size(full)
		mt := os.file_last_mod_unix(full)
		items << CacheEntry{
			path:  full
			size:  sz
			mtime: mt
		}
		total_bytes += sz
	}
	if items.len <= cache_max_files && total_bytes <= cache_max_bytes {
		return
	}
	items.sort(a.mtime < b.mtime)
	mut rem_files := items.len
	mut rem_bytes := total_bytes
	for it in items {
		if rem_files <= cache_target_files && rem_bytes <= cache_target_bytes {
			break
		}
		os.rm(it.path) or { continue }
		rem_files--
		rem_bytes -= it.size
	}
}

fn parse_args(args []string) !RunnerConfig {
	mut cfg := RunnerConfig{}
	mut i := 1
	for i < args.len {
		arg := args[i]
		match arg {
			'--repo' {
				i++
				cfg.repo = args[i] or { return error('--repo requires value') }
			}
			'--mode' {
				i++
				cfg.mode = args[i] or { return error('--mode requires value') }
			}
			'--list' {
				i++
				cfg.list_file = args[i] or { return error('--list requires value') }
			}
			'--v-bin' {
				i++
				cfg.v_bin = args[i] or { return error('--v-bin requires value') }
			}
			'--vcache' {
				i++
				cfg.vcache = args[i] or { return error('--vcache requires value') }
			}
			'--cache-dir' {
				i++
				cfg.cache_dir = args[i] or { return error('--cache-dir requires value') }
			}
			'--work-tmp' {
				i++
				cfg.work_tmp = args[i] or { return error('--work-tmp requires value') }
			}
			'--fail-fast' {
				i++
				cfg.fail_fast = args[i] or { return error('--fail-fast requires value') }
			}
			'--jobs' {
				i++
				cfg.jobs = (args[i] or { return error('--jobs requires value') }).int()
			}
			'--run-jobs' {
				i++
				cfg.run_jobs = (args[i] or { return error('--run-jobs requires value') }).int()
			}
			'--cc-mode' {
				i++
				cfg.cc_mode = args[i] or { return error('--cc-mode requires value') }
			}
			'--local-cuda-dir' {
				i++
				cfg.local_cuda_dir = args[i] or { return error('--local-cuda-dir requires value') }
			}
			'--local-cuda-sha' {
				i++
				cfg.local_cuda_sha = args[i] or { return error('--local-cuda-sha requires value') }
			}
			'--cuda-arch' {
				i++
				cfg.cuda_arch = args[i] or { return error('--cuda-arch requires value') }
			}
			'--timeout' {
				i++
				cfg.timeout_sec = (args[i] or { return error('--timeout requires value') }).int()
			}
			'--slow-ms' {
				i++
				cfg.slow_ms = (args[i] or { return error('--slow-ms requires value') }).i64()
			}
			else {
				return error('unknown arg: ${arg}')
			}
		}
		i++
	}
	if cfg.repo.len == 0 || cfg.list_file.len == 0 || (cfg.mode != 'cuda_proofs' && cfg.v_bin.len == 0) {
		return error('--repo, --list, and --v-bin (unless --mode cuda_proofs) are required')
	}
	if cfg.cache_dir.len == 0 {
		sub := if cfg.mode == 'cuda_proofs' { 'cuda_proof_bins' } else { 'test_bins' }
		cfg.cache_dir = os.join_path(cfg.repo, '.v3cache', sub)
	}
	if cfg.work_tmp.len == 0 {
		cfg.work_tmp = os.temp_dir()
	}
	if cfg.jobs < 1 {
		cfg.jobs = 1
	}
	if cfg.run_jobs < 1 {
		cfg.run_jobs = if cfg.mode == 'gpu' {
			9
		} else if cfg.mode == 'cuda_proofs' {
			16
		} else {
			cfg.jobs
		}
	}
	return cfg
}

fn main() {
	wall_sw := time.new_stopwatch()
	cfg := parse_args(os.args) or {
		eprintln('FATAL [es_test_runner] ${err}')
		exit(2)
	}
	raw_lines := os.read_lines(cfg.list_file) or {
		eprintln('FATAL [es_test_runner] failed to read list ${cfg.list_file}: ${err}')
		exit(2)
	}
	mut test_files := []string{cap: raw_lines.len}
	for ln in raw_lines {
		t := ln.trim_space()
		if t.len > 0 && !t.starts_with('#') {
			test_files << t
		}
	}
	if test_files.len == 0 {
		exit(0)
	}
	os.mkdir_all(cfg.cache_dir) or {
		eprintln('FATAL [es_test_runner] mkdir_all(${cfg.cache_dir}) failed: ${err}')
		exit(2)
	}

	// Single-pass parallel file hashing for the relevant repo surface.
	hash_sw := time.new_stopwatch()
	mut all_rels := []string{cap: 1024}
	if cfg.mode == 'cuda_proofs' {
		walk_collect(os.join_path(cfg.repo, 'tests', 'cuda'), 'tests/cuda', ['.cu', '.cuh', '.h'], mut
			all_rels)
		walk_collect(os.join_path(cfg.repo, 'kernels', 'include'), 'kernels/include', ['.h'], mut
			all_rels)
	} else {
		walk_collect(os.join_path(cfg.repo, 'src'), 'src', ['.v', '.c', '.h'], mut all_rels)
		walk_collect(os.join_path(cfg.repo, 'kernels', 'cpu'), 'kernels/cpu', ['.c', '.h'], mut
			all_rels)
		walk_collect(os.join_path(cfg.repo, 'kernels', 'include'), 'kernels/include', ['.h'], mut
			all_rels)
		walk_collect(os.join_path(cfg.repo, 'kernels', 'cuda'), 'kernels/cuda', ['.c', '.h'], mut
			all_rels)
		if os.is_file(os.join_path(cfg.repo, 'v.mod')) {
			all_rels << 'v.mod'
		}
	}
	all_rels.sort()
	hashed := hash_files_parallel(cfg.repo, all_rels, cfg.jobs) or {
		eprintln('FATAL [es_test_runner] hashing failed: ${err}')
		exit(2)
	}

	mut file_hash := map[string]string{}
	mut file_imports := map[string][]string{}
	mut file_excl_gpu := map[string]bool{}
	mut pkg_non_test_files := map[string][]string{}
	mut pkg_imports := map[string][]string{}
	mut shared_c_sb := strings.new_builder(4096)

	for e in hashed {
		file_hash[e.rel] = e.hash
		if e.exclusive_gpu {
			file_excl_gpu[e.rel] = true
		}
		if e.rel.ends_with('.v') {
			file_imports[e.rel] = e.imports
			pkg := os.dir(e.rel)
			if !e.rel.ends_with('_test.v') {
				pkg_non_test_files[pkg] << e.rel
				for imp in e.imports {
					if imp !in pkg_imports[pkg] {
						pkg_imports[pkg] << imp
					}
				}
			}
		} else if !e.rel.ends_with('.cu') {
			shared_c_sb.write_string(e.rel)
			shared_c_sb.write_u8(`:`)
			shared_c_sb.write_string(e.hash)
			shared_c_sb.write_u8(`\n`)
		}
	}
	shared_c_hash := sha256.sum(shared_c_sb.str().bytes()).hex()

	// Precompute per-package non-test content hashes.
	mut pkg_hash := map[string]string{}
	for pkg, flist in pkg_non_test_files {
		mut sb := strings.new_builder(512)
		for f in flist {
			sb.write_string(f)
			sb.write_u8(`:`)
			sb.write_string(file_hash[f])
			sb.write_u8(`\n`)
		}
		pkg_hash[pkg] = sha256.sum(sb.str().bytes()).hex()
	}

	// Build local module name -> src/<dir> lookup table.
	mut mod_to_pkg := map[string]string{}
	for pkg, _ in pkg_non_test_files {
		if pkg.starts_with('src/') {
			mod_name := pkg[4..].replace('/', '.')
			mod_to_pkg[mod_name] = pkg
		}
	}

	base_env := os.environ()
	nvcc_bin := if cfg.mode == 'cuda_proofs' { resolve_nvcc_bin() } else { '' }
	ccache_bin := if cfg.mode == 'cuda_proofs' {
		os.find_abs_path_of_executable('ccache') or { '' }
	} else {
		''
	}
	has_lld := if cfg.mode == 'cuda_proofs' {
		(os.find_abs_path_of_executable('ld.lld') or { '' }).len > 0
	} else {
		false
	}
	compiler_ver := if cfg.mode == 'cuda_proofs' {
		resolve_nvcc_version(nvcc_bin, cfg.repo, base_env)
	} else {
		resolve_v_version(cfg.v_bin, cfg.repo, base_env)
	}
	has_gcc := if cfg.mode == 'cuda_proofs' {
		false
	} else {
		(os.find_abs_path_of_executable('gcc') or { '' }).len > 0
	}
	timings := load_timings(cfg.cache_dir)
	mut jobs_list := []TestJob{cap: test_files.len}
	if cfg.mode == 'gpu' {
		specs := plan_gpu_bundles(cfg.repo, test_files, file_excl_gpu, timings)
		for idx, spec in specs {
			is_bundle := spec.files.len > 1
			mut job_cc_tier := cfg.cc_mode
			if has_gcc {
				if cfg.local_cuda_dir.len > 0 {
					job_cc_tier = 'gcc_o2'
				} else if rec := timings['gpu:${spec.label}'] {
					if rec.cc_tier == 'gcc_o2' || rec.run_ms >= auto_o2_threshold_ms {
						job_cc_tier = 'gcc_o2'
					}
				}
			}
			// Transitive closure of local packages reachable from spec.pkg + all member imports.
			mut visited := map[string]bool{}
			mut queue := []string{cap: 16}
			visited[spec.pkg] = true
			queue << spec.pkg
			for mf in spec.files {
				for imp in file_imports[mf] {
					if target := mod_to_pkg[imp] {
						if !visited[target] {
							visited[target] = true
							queue << target
						}
					}
				}
			}
			mut qi := 0
			for qi < queue.len {
				cur := queue[qi]
				qi++
				for imp in pkg_imports[cur] {
					if target := mod_to_pkg[imp] {
						if !visited[target] {
							visited[target] = true
							queue << target
						}
					}
				}
			}
			queue.sort()
			mut key_sb := strings.new_builder(1024)
			key_sb.write_string(if is_bundle { 'es_gpu_bundle_v1\n' } else { 'es_test_runner_v1\n' })
			key_sb.write_string(cfg.v_bin)
			key_sb.write_u8(`:`)
			key_sb.write_string(compiler_ver)
			key_sb.write_u8(`\n`)
			key_sb.write_string(cfg.mode)
			key_sb.write_u8(`:`)
			key_sb.write_string(job_cc_tier)
			key_sb.write_u8(`\n`)
			key_sb.write_string(cfg.local_cuda_dir)
			key_sb.write_u8(`:`)
			key_sb.write_string(cfg.local_cuda_sha)
			key_sb.write_u8(`\n`)
			key_sb.write_string(shared_c_hash)
			key_sb.write_u8(`\n`)
			for mf in spec.files {
				key_sb.write_string(mf)
				key_sb.write_u8(`:`)
				key_sb.write_string(file_hash[mf])
				key_sb.write_u8(`\n`)
			}
			for p in queue {
				if ph := pkg_hash[p] {
					key_sb.write_string(p)
					key_sb.write_u8(`:`)
					key_sb.write_string(ph)
					key_sb.write_u8(`\n`)
				}
			}
			key_hex := sha256.sum(key_sb.str().bytes()).hex()
			slug := spec.label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
			bin_path := os.join_path(cfg.cache_dir, '${slug}.${key_hex[..32]}')
			jobs_list << TestJob{
				idx:           idx
				tfile:         spec.label
				bin_path:      bin_path
				cc_tier:       job_cc_tier
				exclusive_gpu: spec.excl_gpu
				bundle_pkg:    spec.pkg
				bundle_mod:    spec.mod_name
				bundle_files:  if is_bundle { spec.files } else { []string{} }
			}
		}
	} else if cfg.mode == 'cuda_proofs' {
		specs := plan_cuda_proof_bundles(cfg.repo, test_files, timings)
		obj_dir := os.join_path(cfg.repo, '.v3cache', 'cuda_proof_objs')
		for idx, spec in specs {
			is_bundle := spec.files.len > 1
			mut key_sb := strings.new_builder(1024)
			key_sb.write_string(if is_bundle { 'es_cuda_proof_bundle_v2\n' } else { 'es_cuda_proof_v1\n' })
			key_sb.write_string(nvcc_bin)
			key_sb.write_u8(`:`)
			key_sb.write_string(compiler_ver)
			key_sb.write_u8(`\n`)
			key_sb.write_string(cfg.cuda_arch)
			key_sb.write_u8(`:`)
			key_sb.write_string(cfg.local_cuda_dir)
			key_sb.write_u8(`:`)
			key_sb.write_string(cfg.local_cuda_sha)
			key_sb.write_u8(`\n`)
			key_sb.write_string(shared_c_hash)
			key_sb.write_u8(`\n`)
			mut obj_paths := []string{cap: if is_bundle { spec.files.len } else { 0 }}
			for mi, mf in spec.files {
				key_sb.write_string(mf)
				key_sb.write_u8(`:`)
				key_sb.write_string(file_hash[mf])
				key_sb.write_u8(`\n`)
				if is_bundle {
					mut ok_sb := strings.new_builder(256)
					ok_sb.write_string('es_cuda_proof_obj_v1\n')
					ok_sb.write_string(nvcc_bin)
					ok_sb.write_u8(`:`)
					ok_sb.write_string(compiler_ver)
					ok_sb.write_u8(`\n`)
					ok_sb.write_string(cfg.cuda_arch)
					ok_sb.write_u8(`\n`)
					ok_sb.write_string(shared_c_hash)
					ok_sb.write_u8(`\n`)
					ok_sb.write_string(spec.sym_ids[mi])
					ok_sb.write_u8(`:`)
					ok_sb.write_string(mf)
					ok_sb.write_u8(`:`)
					ok_sb.write_string(file_hash[mf])
					ok_sb.write_u8(`\n`)
					ok_hex := sha256.sum(ok_sb.str().bytes()).hex()
					mslug := mf.replace('/', '__')
					obj_paths << os.join_path(obj_dir, '${mslug}.${ok_hex[..32]}.o')
				}
			}
			key_hex := sha256.sum(key_sb.str().bytes()).hex()
			slug := spec.label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
			bin_path := os.join_path(cfg.cache_dir, '${slug}.${key_hex[..32]}')
			jobs_list << TestJob{
				idx:              idx
				tfile:            spec.label
				bin_path:         bin_path
				cc_tier:          'nvcc_o3'
				bundle_files:     if is_bundle { spec.files } else { []string{} }
				proof_sym_ids:    if is_bundle { spec.sym_ids } else { []string{} }
				proof_takes_args: if is_bundle { spec.takes_args } else { []bool{} }
				proof_obj_paths:  obj_paths
			}
		}
	} else {
		test_files = order_lpt(test_files, cfg.mode, file_excl_gpu, timings)
		for idx, tfile in test_files {
			tkey := '${cfg.mode}:${tfile}'
			mut job_cc_tier := cfg.cc_mode
			if has_gcc {
				if rec := timings[tkey] {
					if rec.cc_tier == 'gcc_o2' || rec.run_ms >= auto_o2_threshold_ms {
						job_cc_tier = 'gcc_o2'
					}
				}
			}
			mut key_sb := strings.new_builder(512)
			pkg := os.dir(tfile)
			// Transitive closure of local packages reachable from pkg + tfile imports.
			mut visited := map[string]bool{}
			mut queue := []string{cap: 16}
			visited[pkg] = true
			queue << pkg
			for imp in file_imports[tfile] {
				if target := mod_to_pkg[imp] {
					if !visited[target] {
						visited[target] = true
						queue << target
					}
				}
			}
			mut qi := 0
			for qi < queue.len {
				cur := queue[qi]
				qi++
				for imp in pkg_imports[cur] {
					if target := mod_to_pkg[imp] {
						if !visited[target] {
							visited[target] = true
							queue << target
						}
					}
				}
			}
			queue.sort()
			key_sb.write_string('es_test_runner_v1\n')
			key_sb.write_string(cfg.v_bin)
			key_sb.write_u8(`:`)
			key_sb.write_string(compiler_ver)
			key_sb.write_u8(`\n`)
			key_sb.write_string(cfg.mode)
			key_sb.write_u8(`:`)
			key_sb.write_string(job_cc_tier)
			key_sb.write_u8(`\n`)
			key_sb.write_string(shared_c_hash)
			key_sb.write_u8(`\n`)
			key_sb.write_string(tfile)
			key_sb.write_u8(`:`)
			key_sb.write_string(file_hash[tfile])
			key_sb.write_u8(`\n`)
			for p in queue {
				if ph := pkg_hash[p] {
					key_sb.write_string(p)
					key_sb.write_u8(`:`)
					key_sb.write_string(ph)
					key_sb.write_u8(`\n`)
				}
			}
			key_hex := sha256.sum(key_sb.str().bytes()).hex()
			slug := tfile.replace('/', '__')
			bin_path := os.join_path(cfg.cache_dir, '${slug}.${key_hex[..32]}')
			jobs_list << TestJob{
				idx:           idx
				tfile:         tfile
				bin_path:      bin_path
				cc_tier:       job_cc_tier
				exclusive_gpu: file_excl_gpu[tfile] or { false }
			}
		}
	}
	hash_ms := hash_sw.elapsed().milliseconds()

	timeout_b := os.find_abs_path_of_executable('timeout') or { '' }
	mut st := &RunnerState{
		cfg:        cfg
		jobs_list:  jobs_list
		base_env:   base_env
		timeout_b:  timeout_b
		nvcc_bin:   nvcc_bin
		ccache_bin: ccache_bin
		has_lld:    has_lld
		run_sem:    sync.new_semaphore_init(u32(cfg.run_jobs))
		results:    []TestResult{len: jobs_list.len}
	}

	mut worker_count := cfg.jobs
	if worker_count > jobs_list.len {
		worker_count = jobs_list.len
	}
	mut threads := []thread{cap: worker_count}
	for wid := 0; wid < worker_count; wid++ {
		threads << spawn st.run_worker(wid)
	}
	threads.wait()

	if st.is_failed() {
		st.q_mu.lock()
		for p, _ in st.active_tmp_files {
			os.rm(p) or {}
		}
		st.q_mu.unlock()
		exit(1)
	}
	save_timings(cfg.cache_dir, cfg.mode, timings, st.results, has_gcc, st.misses == 0)
	if st.misses > 0 {
		prune_cache(cfg.cache_dir)
	}
	wall_ms := wall_sw.elapsed().milliseconds()
	mut o2_count := 0
	for r in st.results {
		if r.ok && r.cc_tier == 'gcc_o2' {
			o2_count++
		}
	}
	println('[test_runner] mode=${cfg.mode} total=${test_files.len} procs=${jobs_list.len} hits=${st.hits} misses=${st.misses} o2=${o2_count} hash_ms=${hash_ms} compile_ms=${st.sum_comp_ms} run_ms=${st.sum_run_ms} wall_ms=${wall_ms}')
	mut slow := []TestResult{}
	for r in st.results {
		if r.ok && r.run_ms > cfg.slow_ms {
			slow << r
		}
	}
	if slow.len > 0 {
		slow.sort(a.run_ms > b.run_ms)
		mut sb := strings.new_builder(256)
		sb.write_string('[test_runner] slow_tests (>${cfg.slow_ms}ms):')
		for s in slow {
			sb.write_string(' ${s.tfile}=${s.run_ms}ms')
		}
		println(sb.str())
	}
}
