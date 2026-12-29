// Scope: Linker-emitted ELF undefined symbol extraction (.esyms sidecar) and
// compile_key vs pass_key separation for dynamically linked GPU tests and CUDA proofs.
module main

import crypto.sha256
import os
import strings

fn parse_nm_undef_es_syms(out string) []string {
	mut seen := map[string]bool{}
	mut syms := []string{}
	for ln in out.split_into_lines() {
		trimmed := ln.trim_space()
		if trimmed.len == 0 {
			continue
		}
		toks := trimmed.split(' ')
		if toks.len < 2 {
			continue
		}
		mut sym := toks[toks.len - 1].trim_space()
		if at := sym.index('@') {
			sym = sym[..at]
		}
		if sym.starts_with('es_') && !seen[sym] {
			seen[sym] = true
			syms << sym
		}
	}
	syms.sort()
	return syms
}

fn read_or_extract_bin_es_syms(bin_path string, work_dir string, env map[string]string) ![]string {
	if !os.is_file(bin_path) {
		return error('binary not found: ${bin_path}')
	}
	sidecar := '${bin_path}.esyms'
	bin_mt := file_mtime_ns(bin_path)
	if os.is_file(sidecar) && file_mtime_ns(sidecar) >= bin_mt {
		if raw := os.read_file(sidecar) {
			lines := raw.split_into_lines()
			if lines.len >= 1 && lines[0].trim_space() == '# ES_SYMS_V1' {
				mut syms := []string{cap: if lines.len > 1 { lines.len - 1 } else { 0 }}
				for i := 1; i < lines.len; i++ {
					s := lines[i].trim_space()
					if s.len > 0 {
						syms << s
					}
				}
				return syms
			}
		}
	}
	nm_bin := os.find_abs_path_of_executable('nm') or {
		return error('nm not found')
	}
	rc, out := run_proc_capture(nm_bin, ['-u', bin_path], work_dir, env)
	if rc != 0 {
		return error('nm -u failed for ${bin_path}: rc=${rc}')
	}
	syms := parse_nm_undef_es_syms(out)
	mut sb := strings.new_builder(syms.len * 32 + 16)
	sb.write_string('# ES_SYMS_V1\n')
	for s in syms {
		sb.write_string(s)
		sb.write_u8(`\n`)
	}
	tmp := '${sidecar}.tmp.${os.getpid()}'
	if _ := os.write_file(tmp, sb.str()) {
		if C.rename(&char(tmp.str), &char(sidecar.str)) != 0 {
			os.rm(tmp) or {}
		}
	}
	return syms
}

// compute_gpu_pass_key binds a compiled test/proof binary (compile_key) to the
// exact reachable .o closure hash inside libes_kernels.so. Editing an unrelated
// .cu/.o never changes compile_key or pass_key.
fn compute_gpu_pass_key(compile_key string, local_cuda_dir string, gpu_obj_h string) string {
	return sha256.sum('${compile_key}\n${local_cuda_dir}:${gpu_obj_h}'.bytes()).hex()
}

fn (st &RunnerState) compute_job_pass_key(job TestJob) (string, bool) {
	if st.cfg.mode != 'gpu' && st.cfg.mode != 'cuda_proofs' {
		return job.full_key_hex, true
	}
	bin_syms := read_or_extract_bin_es_syms(job.bin_path, st.cfg.repo, st.base_env) or {
		return compute_gpu_pass_key(job.full_key_hex, st.cfg.local_cuda_dir,
			'full:${st.cfg.local_cuda_sha}'), false
	}
	obj_h, exact := st.obj_idx.resolve_gpu_dep_hash(bin_syms, st.declared_es, true,
		st.cfg.local_cuda_sha)
	return compute_gpu_pass_key(job.full_key_hex, st.cfg.local_cuda_dir, obj_h), exact
}

// resolve_or_promote_job_bin checks job.bin_path and promotes a verified legacy
// v2 or v1 binary on disk in <1ms without recompiling.
fn resolve_or_promote_job_bin(job TestJob) bool {
	if os.is_executable(job.bin_path) && os.file_size(job.bin_path) > 0 {
		return true
	}
	for cand in [job.legacy_v2_bin_path, job.legacy_bin_path] {
		if cand.len == 0 {
			continue
		}
		if promote_file_atomic(cand, job.bin_path) {
			os.chmod(job.bin_path, 0o755) or {}
			if os.is_executable(job.bin_path) && os.file_size(job.bin_path) > 0 {
				return true
			}
		}
	}
	return false
}

fn lpt_priority(tfile string, mode string, excl_gpu bool) int {
	if mode == 'gpu' {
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
	if tfile.starts_with('src/server/') || tfile.starts_with('src/integration/')
		|| os.dir(tfile) == 'src' {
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

fn allow_o2_for_target(mode string, tfile string) bool {
	if os.getenv('ESV_FORCE_MEGA_O2') == '1' {
		return true
	}
	_ = mode
	return !(tfile.starts_with('mega:cpu:') || tfile.starts_with('mega:gpu:')
		|| tfile.starts_with('tools/test_runner/')
		|| tfile.starts_with('src/integration/')
		|| tfile.starts_with('src/server/')
		|| tfile.starts_with('src/main'))
}

fn save_timings(cache_dir string, mode string, prev map[string]TimingRecord, results []TestResult, has_gcc bool, allow_promote bool) {
	mut merged := prev.clone()
	for r in results {
		if !r.ok || r.tfile.len == 0 {
			continue
		}
		key := '${mode}:${r.tfile}'
		mut next_tier := r.cc_tier
		if allow_promote && has_gcc && allow_o2_for_target(mode, r.tfile)
			&& r.run_ms >= auto_o2_threshold_ms && next_tier != 'gcc_o2' {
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

// dynamic_runner_jobs mirrors tools/prod_pcc dynamic_pool_jobs to reclaim idle
// worker slots freed by finished/zombie sibling lanes inside [base_jobs, max_jobs].
fn dynamic_runner_jobs(base_jobs int, max_jobs int, work_tmp string, lane_pid int) int {
	if work_tmp == '' || max_jobs <= base_jobs
		|| !os.is_file(os.join_path(work_tmp, 'lanes_recorded')) {
		return base_jobs
	}
	raw := os.read_file(os.join_path(work_tmp, 'lane_slots')) or { return base_jobs }
	mut active_other := 0
	for line in raw.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed == '' {
			continue
		}
		parts := trimmed.fields()
		if parts.len < 2 {
			continue
		}
		lp := parts[0].int()
		ls := parts[1].int()
		if lp <= 0 || ls <= 0 || lp == lane_pid {
			continue
		}
		stat := os.read_file('/proc/${lp}/stat') or { '' }
		if stat.len > 0 && !stat.contains(') Z ') {
			active_other += ls
		}
	}
	mut avail := max_jobs - active_other
	if avail < base_jobs {
		avail = base_jobs
	}
	if avail > max_jobs {
		avail = max_jobs
	}
	if avail < 1 {
		avail = 1
	}
	return avail
}
