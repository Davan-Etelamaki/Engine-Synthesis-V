// Scope: Backed-cache minimal-shard V line coverage runner for es_test_runner (--mode vcov).
// Bundles tests into minimal conflict-free per-package shards, caches normalized HIT/PT
// records in .v3cache/vcov_bundles/, and merges exact (rel_file, line) hit/point unions.
module main

import crypto.sha256
import json2
import os
import runtime
import strings
import sync
import time

const vcov_cache_max_files = 512
const vcov_cache_target_files = 384
const pass_cache_max_files = 4000
const pass_cache_target_files = 3000

fn pass_receipt_dir(repo string, mode string) string {
	return os.join_path(repo, '.v3cache', 'test_pass_receipts', mode)
}

fn pass_receipt_path(pass_dir string, label string, full_key_hex string) string {
	slug := label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
	return os.join_path(pass_dir, '${slug}.${full_key_hex}.ok')
}

fn pass_cache_reads_disabled(cfg RunnerConfig) bool {
	if cfg.no_pass_cache || cfg.mode == 'ccov' {
		return true
	}
	if np := os.getenv_opt('ESV_NO_PASS_CACHE') {
		if np.trim_space() == '1' {
			return true
		}
	}
	if cov := os.getenv_opt('ES_COV_TRACE_FILE') {
		if cov.trim_space().len > 0 {
			return true
		}
	}
	if beh := os.getenv_opt('ESV_BEHAVIORAL_RECEIPT_DIR') {
		if beh.trim_space().len > 0 {
			return true
		}
	}
	return false
}

fn pass_receipt_read_ok(path string, full_key_hex string) bool {
	if full_key_hex.len != 64 || !os.is_file(path) {
		return false
	}
	content := os.read_file(path) or { return false }
	nl := content.index('\n') or { content.len }
	first := content[..nl].trim_space()
	return first == '# ES_TEST_PASS_V1 ${full_key_hex}'
}

fn pass_receipt_write_ok(path string, full_key_hex string, run_ms i64) {
	if full_key_hex.len != 64 {
		return
	}
	dir := os.dir(path)
	os.mkdir_all(dir) or { return }
	tmp := '${path}.tmp.${os.getpid()}'
	body := '# ES_TEST_PASS_V1 ${full_key_hex}\n${run_ms}\n'
	os.write_file(tmp, body) or { return }
	if C.rename(&char(tmp.str), &char(path.str)) != 0 {
		os.rm(tmp) or {}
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

fn prune_pass_receipts(pass_dir string) {
	entries := os.ls(pass_dir) or { return }
	mut items := []CacheEntry{cap: entries.len}
	for name in entries {
		if !name.ends_with('.ok') || name.contains('.tmp.') {
			continue
		}
		full := os.join_path(pass_dir, name)
		items << CacheEntry{
			path:  full
			size:  os.file_size(full)
			mtime: os.file_last_mod_unix(full)
		}
	}
	if items.len <= pass_cache_max_files {
		return
	}
	items.sort(a.mtime < b.mtime)
	mut rem := items.len
	for it in items {
		if rem <= pass_cache_target_files {
			break
		}
		os.rm(it.path) or { continue }
		rem--
	}
}

fn walk_collect_vectors(base_dir string, prefix string, mut out []string) {
	if !os.is_dir(base_dir) {
		return
	}
	entries := os.ls(base_dir) or { return }
	for name in entries {
		if name.starts_with('.') {
			continue
		}
		full := os.join_path(base_dir, name)
		rel := if prefix.len > 0 { '${prefix}/${name}' } else { name }
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			walk_collect_vectors(full, rel, mut out)
		} else if os.is_file(full) && !name.ends_with('.v') && rel.contains('vectors') {
			out << rel
		}
	}
}

fn print_job_pass_lines(mode string, job TestJob) {
	tag := if mode == 'cuda_proofs' { 'cuda-proof' } else { 'test' }
	if job.bundle_files.len > 1 {
		for mf in job.bundle_files {
			println('PASS [${tag}] ${mf}')
		}
	} else {
		println('PASS [${tag}] ${job.tfile}')
	}
}

struct VcovMetaJson {
	file   string
	fhash  string
	points []int
}

struct VcovJob {
	idx               int
	label             string
	cache_path        string
	legacy_cache_path string
	bundle_pkg        string
	bundle_mod        string
	bundle_files      []string
	target_file       string
}

struct VcovResult {
mut:
	label      string
	hit        bool
	compile_ms i64
	run_ms     i64
	ok         bool
	hits       []string
	points     []string
}

struct VcovState {
	cfg       RunnerConfig
	jobs_list []VcovJob
	base_env  map[string]string
	vcache    string
	timeout_b string
	repo_real string
mut:
	q_mu             &sync.Mutex = sync.new_mutex()
	out_mu           &sync.Mutex = sync.new_mutex()
	next_idx         int
	failed           bool
	active_tmp_files map[string]bool
	results          []VcovResult
	hits_count       int
	misses_count     int
	sum_comp_ms      i64
	sum_run_ms       i64
}

fn (mut st VcovState) is_failed() bool {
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

fn (mut st VcovState) record_failure(reason string, label string, out_text string) {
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
	redacted := redact_failure_output(out_text)
	lines := redacted.split_into_lines()
	start := if lines.len > 30 { lines.len - 30 } else { 0 }
	for i := start; i < lines.len; i++ {
		eprintln(lines[i])
	}
	sig := normalize_failure_signature(redacted)
	if sig.len > 0 {
		eprintln('[test_runner] failure_sig_lines=${sig.count('\n') + 1}')
	}
	st.out_mu.unlock()
}

fn parse_vcov_cache_tsv(path string) !([]string, []string) {
	lines := os.read_lines(path)!
	mut hits := []string{}
	mut pts := []string{}
	for ln in lines {
		parts := ln.split('\t')
		if parts.len < 3 {
			continue
		}
		if parts[0] == 'HIT' {
			hits << '${parts[1]}\t${parts[2]}'
		} else if parts[0] == 'PT' {
			pts << '${parts[1]}\t${parts[2]}'
		}
	}
	return hits, pts
}

fn parse_vcov_cov_dir(cov_dir string, repo_real string) !([]string, []string) {
	meta_dir := os.join_path(cov_dir, 'meta')
	if !os.is_dir(cov_dir) || !os.is_dir(meta_dir) {
		return error('missing coverage output directories in ${cov_dir}')
	}
	cov_entries := os.ls(cov_dir) or { return error('ls(${cov_dir}) failed: ${err}') }
	mut csv_files := []string{}
	for name in cov_entries {
		if name.starts_with('vcounters_') && name.ends_with('.csv') {
			csv_files << os.join_path(cov_dir, name)
		}
	}
	meta_entries := os.ls(meta_dir) or { return error('ls(${meta_dir}) failed: ${err}') }
	mut meta_files := []string{}
	for name in meta_entries {
		if name.ends_with('.json') {
			meta_files << os.join_path(meta_dir, name)
		}
	}
	if csv_files.len == 0 || meta_files.len == 0 {
		return error('zero vcounters_*.csv (${csv_files.len}) or meta/*.json (${meta_files.len}) emitted')
	}

	root_norm := repo_real.trim_right('/')
	src_prefix := '${root_norm}/src/'
	// Map fhash -> (rel_file, points[])
	mut meta_file_map := map[string]string{}
	mut meta_pts_map := map[string][]int{}
	mut pt_seen := map[string]bool{}
	mut pts_out := []string{}

	for mf in meta_files {
		raw := os.read_file(mf) or { continue }
		meta := json2.decode[VcovMetaJson](raw) or { continue }
		if !meta.file.starts_with(src_prefix) || meta.file.contains('/_es_vcov_bundle_') {
			continue
		}
		rel := meta.file[root_norm.len + 1..]
		meta_file_map[meta.fhash] = rel
		meta_pts_map[meta.fhash] = meta.points
		for lno in meta.points {
			if lno <= 0 {
				continue
			}
			k := '${rel}\t${lno}'
			if !pt_seen[k] {
				pt_seen[k] = true
				pts_out << k
			}
		}
	}

	mut hit_seen := map[string]bool{}
	mut hits_out := []string{}
	for cf in csv_files {
		lines := os.read_lines(cf) or { continue }
		for li, ln in lines {
			if li == 0 {
				continue
			}
			t := ln.trim_space()
			if t.len == 0 || t.starts_with('#') {
				continue
			}
			parts := t.split(',')
			if parts.len < 3 {
				continue
			}
			fhash := parts[0].trim_space()
			idx_s := parts[1].trim_space()
			hits_s := parts[2].trim_space()
			if idx_s.len == 0 || hits_s.len == 0 || !hits_s[0].is_digit() {
				continue
			}
			if hits_s.i64() <= 0 {
				continue
			}
			pidx := idx_s.int()
			rel := meta_file_map[fhash] or { continue }
			pts := meta_pts_map[fhash] or { continue }
			if pidx < 0 || pidx >= pts.len {
				continue
			}
			lno := pts[pidx]
			if lno <= 0 {
				continue
			}
			k := '${rel}\t${lno}'
			if !hit_seen[k] {
				hit_seen[k] = true
				hits_out << k
			}
		}
	}
	hits_out.sort()
	pts_out.sort()
	return hits_out, pts_out
}

fn write_vcov_cache_tsv(cache_path string, hits []string, pts []string) {
	mut sb := strings.new_builder((hits.len + pts.len) * 48)
	for h in hits {
		sb.write_string('HIT\t${h}\n')
	}
	for p in pts {
		sb.write_string('PT\t${p}\n')
	}
	tmp := '${cache_path}.tmp.${os.getpid()}'
	os.write_file(tmp, sb.str()) or { return }
	if C.rename(&char(tmp.str), &char(cache_path.str)) != 0 {
		os.rm(tmp) or {}
	}
}

fn prune_vcov_cache(cache_dir string) {
	entries := os.ls(cache_dir) or { return }
	mut items := []CacheEntry{cap: entries.len}
	for name in entries {
		if !name.ends_with('.tsv') || name.starts_with('.timings') || name.contains('.tmp.') {
			continue
		}
		full := os.join_path(cache_dir, name)
		items << CacheEntry{
			path:  full
			size:  os.file_size(full)
			mtime: os.file_last_mod_unix(full)
		}
	}
	if items.len <= vcov_cache_max_files {
		return
	}
	items.sort(a.mtime < b.mtime)
	mut rem := items.len
	for it in items {
		if rem <= vcov_cache_target_files {
			break
		}
		os.rm(it.path) or { continue }
		rem--
	}
}

fn (mut st VcovState) run_vcov_job(job VcovJob, worker_id int) (bool, bool, i64, i64, []string, []string, string) {
	if !os.is_file(job.cache_path) && job.legacy_cache_path.len > 0 {
		promote_file_atomic(job.legacy_cache_path, job.cache_path)
	}
	if os.is_file(job.cache_path) && os.file_size(job.cache_path) > 0 {
		hits, pts := parse_vcov_cache_tsv(job.cache_path) or {
			os.rm(job.cache_path) or {}
			[]string{}, []string{}
		}
		if pts.len > 0 {
			return true, true, 0, 0, hits, pts, ''
		}
	}

	run_dir := os.join_path(st.cfg.work_tmp, 'vcov_${os.getpid()}_${worker_id}_${job.idx}')
	cov_dir := os.join_path(run_dir, 'cov')
	vtmp := os.join_path(run_dir, 'vtmp')
	os.mkdir_all(cov_dir) or { return false, false, 0, 0, []string{}, []string{}, 'mkdir_all failed: ${err}' }
	os.mkdir_all(vtmp) or { return false, false, 0, 0, []string{}, []string{}, 'mkdir_all failed: ${err}' }
	tmp_bin := os.join_path(run_dir, 'vcov_test_bin')
	mut temp_bundle_abs := ''
	mut target_v_file := job.target_file
	defer {
		if temp_bundle_abs.len > 0 {
			os.rm(temp_bundle_abs) or {}
			st.q_mu.lock()
			st.active_tmp_files.delete(temp_bundle_abs)
			st.q_mu.unlock()
		}
		os.rmdir_all(run_dir) or {}
	}

	if job.bundle_files.len > 1 {
		src_text := assemble_v_bundle_source(st.cfg.repo, job.bundle_mod, job.bundle_files) or {
			return false, false, 0, 0, []string{}, []string{}, 'bundle assemble failed: ${err}'
		}
		bundle_rel := os.join_path(job.bundle_pkg, '_es_vcov_bundle_${os.getpid()}_${worker_id}_${job.idx}_test.v')
		temp_bundle_abs = os.join_path(st.cfg.repo, bundle_rel)
		os.write_file(temp_bundle_abs, src_text) or {
			return false, false, 0, 0, []string{}, []string{}, 'bundle write failed: ${err}'
		}
		st.q_mu.lock()
		st.active_tmp_files[temp_bundle_abs] = true
		st.q_mu.unlock()
		target_v_file = bundle_rel
	}

	env := build_gpu_env(st.base_env, '', vtmp, st.vcache)
	csw := time.new_stopwatch()
	mut comp_rc := 1
	mut comp_out := ''
	for attempt := 0; attempt < 2; attempt++ {
		if st.is_failed() {
			return false, false, csw.elapsed().milliseconds(), 0, []string{}, []string{}, 'aborted'
		}
		mut args := []string{}
		if attempt == 0 {
			args << ['-cc', 'tcc']
		} else {
			args << ['-cc', resolve_preferred_cc(), '-cflags', '-O0 -pipe']
		}
		args << ['-coverage', cov_dir, '-enable-globals', '-path', 'src:@vlib:@vmodules', '-o',
			tmp_bin, target_v_file]
		comp_rc, comp_out = run_proc_capture_abortable(st.cfg.v_bin, args, st.cfg.repo, env, fn [mut st] () bool {
			return st.is_failed()
		})
		if comp_rc == 0 && os.is_file(tmp_bin) {
			break
		}
		if attempt == 0 {
			if !comp_out.contains('tcc') && !comp_out.contains('.c:') && !comp_out.contains('C error') {
				break
			}
		}
	}
	comp_ms := csw.elapsed().milliseconds()
	if comp_rc != 0 || !os.is_file(tmp_bin) {
		return false, false, comp_ms, 0, []string{}, []string{}, comp_out
	}

	rsw := time.new_stopwatch()
	mut run_rc := 0
	mut run_out := ''
	mut run_env := st.base_env.clone()
	apply_hermetic_cpu_env(mut run_env)
	if st.timeout_b.len > 0 {
		run_rc, run_out = run_proc_capture_abortable(st.timeout_b, ['30', tmp_bin], st.cfg.repo, run_env, fn [mut st] () bool {
			return st.is_failed()
		})
	} else {
		run_rc, run_out = run_proc_capture_abortable(tmp_bin, []string{}, st.cfg.repo, run_env, fn [mut st] () bool {
			return st.is_failed()
		})
	}
	run_ms := rsw.elapsed().milliseconds()
	if run_rc != 0 {
		return false, false, comp_ms, run_ms, []string{}, []string{}, run_out
	}

	hits, pts := parse_vcov_cov_dir(cov_dir, st.repo_real) or {
		return false, false, comp_ms, run_ms, []string{}, []string{}, '${err}'
	}
	write_vcov_cache_tsv(job.cache_path, hits, pts)
	return true, false, comp_ms, run_ms, hits, pts, ''
}

fn (mut st VcovState) run_worker(worker_id int) {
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
		ok, hit, cms, rms, hits, pts, msg := st.run_vcov_job(job, worker_id)
		if !ok {
			st.record_failure('vcov:${job.label}', 'FAIL [vcov] ${job.label}', msg)
			return
		}
		st.out_mu.lock()
		if job.bundle_files.len > 1 {
			for mf in job.bundle_files {
				println('PASS [vcov] ${mf}')
				println('PASS [test] ${mf}')
			}
		} else {
			println('PASS [vcov] ${job.label}')
			println('PASS [test] ${job.label}')
		}
		st.results[idx] = VcovResult{
			label:      job.label
			hit:        hit
			compile_ms: cms
			run_ms:     rms
			ok:         true
			hits:       hits
			points:     pts
		}
		if hit {
			st.hits_count++
		} else {
			st.misses_count++
		}
		st.sum_comp_ms += cms
		st.sum_run_ms += rms
		st.out_mu.unlock()
	}
}

fn is_relevant_c_file(mode string, rel string) bool {
	if rel.ends_with('.cu') || rel.ends_with('.v') {
		return false
	}
	if mode == 'cuda_proofs' {
		return rel.ends_with('.cuh') || rel.ends_with('.h')
	}
	if rel == 'v.mod' {
		return true
	}
	if rel.starts_with('src/') && (rel.ends_with('.c') || rel.ends_with('.h')) {
		return true
	}
	if rel.starts_with('kernels/include/') && rel.ends_with('.h') {
		return true
	}
	if (mode == 'cpu' || mode == 'vcov' || mode == 'ccov') && rel.starts_with('kernels/cuda/')
		&& rel.ends_with('.c') && os.dir(rel) == 'kernels/cuda' {
		return true
	}
	return false
}

fn is_cpu_kernel_c_file(rel string) bool {
	return rel.starts_with('kernels/cpu/') && (rel.ends_with('.c') || rel.ends_with('.h'))
}

fn closure_uses_cpu_kernels(queue []string) bool {
	for p in queue {
		if p == 'src/model' || p == 'src/diffusion' || p == 'src/cuda' {
			return true
		}
	}
	return false
}

fn compute_pkg_closure(start_pkg string, member_files []string, file_imports map[string][]string, pkg_imports map[string][]string, mod_to_pkg map[string]string) []string {
	mut visited := map[string]bool{}
	mut queue := []string{cap: 16}
	visited[start_pkg] = true
	queue << start_pkg
	for mf in member_files {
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
	return queue
}

fn run_vcov_mode(cfg RunnerConfig, test_files []string, file_hash map[string]string, file_imports map[string][]string, file_excl_gpu map[string]bool, pkg_imports map[string][]string, pkg_hash map[string]string, pkg_non_test_files map[string][]string, mod_to_pkg map[string]string, dep_graph DepGraph, legacy_v1 LegacyV1Hashes, web_admin_hash string, compiler_ver string, base_env map[string]string, timings map[string]TimingRecord, hash_ms i64, wall_sw time.StopWatch) ! {
	vcov_cache_dir := os.join_path(cfg.repo, '.v3cache', 'vcov_bundles')
	os.mkdir_all(vcov_cache_dir) or {
		return error('mkdir_all(${vcov_cache_dir}) failed: ${err}')
	}
	vcache := if cfg.vcache.len > 0 {
		cfg.vcache
	} else {
		os.join_path(cfg.repo, '.v3cache', 'v3_vcov_modcache')
	}
	os.mkdir_all(vcache) or { return error('mkdir_all(${vcache}) failed: ${err}') }

	mut specs := plan_v_bundles(cfg.repo, test_files, 'vcov', file_excl_gpu, timings, true)
	specs.sort_with_compare(fn (a &GpuBundleSpec, b &GpuBundleSpec) int {
		ap := lpt_priority(if a.pkg.len > 0 { '${a.pkg}/x.v' } else { a.label }, 'vcov', false)
		bp := lpt_priority(if b.pkg.len > 0 { '${b.pkg}/x.v' } else { b.label }, 'vcov', false)
		if ap != bp {
			return if ap < bp { -1 } else { 1 }
		}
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

	mut jobs_list := []VcovJob{cap: specs.len}
	for idx, spec in specs {
		is_bundle := spec.files.len > 1
		queue := compute_pkg_closure(spec.pkg, spec.files, file_imports, pkg_imports, mod_to_pkg)
		c_dep_hash := dep_graph.closure_c_dep_hash('vcov', spec.files, queue, pkg_non_test_files)
		mut key_sb := strings.new_builder(1024)
		key_sb.write_string(if is_bundle { 'es_vcov_bundle_v2\n' } else { 'es_vcov_unit_v2\n' })
		key_sb.write_string(cfg.v_bin)
		key_sb.write_u8(`:`)
		key_sb.write_string(compiler_ver)
		key_sb.write_u8(`\n`)
		key_sb.write_string('cdep:')
		key_sb.write_string(c_dep_hash)
		key_sb.write_u8(`\n`)
		if web_admin_hash.len > 0 && 'src/server' in queue {
			key_sb.write_string('web:')
			key_sb.write_string(web_admin_hash)
			key_sb.write_u8(`\n`)
		}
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
		bkey := sha256.sum(key_sb.str().bytes()).hex()
		legacy_bkey := compute_legacy_v1_vcov_key(is_bundle, cfg.v_bin, compiler_ver, legacy_v1,
			web_admin_hash, spec.files, file_hash, queue, pkg_hash)
		slug := spec.label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
		cache_path := os.join_path(vcov_cache_dir, '${slug}.${bkey[..32]}.tsv')
		legacy_cache_path := os.join_path(vcov_cache_dir, '${slug}.${legacy_bkey[..32]}.tsv')
		jobs_list << VcovJob{
			idx:               idx
			label:             spec.label
			cache_path:        cache_path
			legacy_cache_path: legacy_cache_path
			bundle_pkg:        spec.pkg
			bundle_mod:        spec.mod_name
			bundle_files:      if is_bundle { spec.files } else { []string{} }
			target_file:       spec.files[0]
		}
	}

	timeout_b := os.find_abs_path_of_executable('timeout') or { '' }
	repo_real := os.real_path(cfg.repo).trim_right('/')
	mut st := &VcovState{
		cfg:       cfg
		jobs_list: jobs_list
		base_env:  base_env
		vcache:    vcache
		timeout_b: timeout_b
		repo_real: repo_real
		results:   []VcovResult{len: jobs_list.len}
	}

	mut worker_count := clamp_jobs(cfg.jobs, true, runtime.nr_cpus(), os.getenv_opt('ESV_MAX_TOTAL_JOBS') or {
		''
	})
	if worker_count > jobs_list.len {
		worker_count = jobs_list.len
	}
	if worker_count < 1 {
		worker_count = 1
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
		return error('one or more vcov bundles failed')
	}
	if st.misses_count > 0 {
		prune_vcov_cache(vcov_cache_dir)
	}

	mut merged_hits := map[string]bool{}
	mut merged_pts := map[string]bool{}
	for r in st.results {
		if !r.ok {
			continue
		}
		for h in r.hits {
			merged_hits[h] = true
		}
		for p in r.points {
			merged_pts[p] = true
		}
	}
	mut hit_keys := merged_hits.keys()
	hit_keys.sort()
	mut pt_keys := merged_pts.keys()
	pt_keys.sort()

	if cfg.vcov_out_hits.len > 0 {
		mut hsb := strings.new_builder(hit_keys.len * 40)
		for k in hit_keys {
			parts := k.split('\t')
			if parts.len >= 2 {
				hsb.write_string('${parts[0]}:${parts[1]}\n')
			}
		}
		os.write_file(cfg.vcov_out_hits, hsb.str())!
	}
	if cfg.vcov_out_points.len > 0 {
		mut psb := strings.new_builder(pt_keys.len * 96)
		for k in pt_keys {
			parts := k.split('\t')
			if parts.len >= 2 {
				abs_f := '${repo_real}/${parts[0]}'
				psb.write_string('${parts[0]}\t${parts[1]}\t${parts[1]}\t${abs_f}\n')
			}
		}
		os.write_file(cfg.vcov_out_points, psb.str())!
	}

	wall_ms := wall_sw.elapsed().milliseconds()
	println('[test_runner] mode=vcov total=${test_files.len} procs=${jobs_list.len} hits=${st.hits_count} misses=${st.misses_count} vcov_hits=${hit_keys.len} vcov_points=${pt_keys.len} hash_ms=${hash_ms} compile_ms=${st.sum_comp_ms} run_ms=${st.sum_run_ms} wall_ms=${wall_ms}')
}
