module main

// Parallel C-chunk compiler and content-hashed object cache for `-prod` builds.
// Consumes a `v -generate-c-project <dir>` output (`src.c` + `build_command.txt`),
// splits generated C function bodies into hash-bucketed translation units sharing
// a precompiled declaration header (PCH on clang), compiles chunks and support C
// files in parallel across all CPU cores with header-tracked caching, and links
// the final executable atomically.

import crypto.sha256
import os
import runtime
import strings
import sync
import time
import v.modulecache

#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

const pcc_stat_guard_ns = i64(2_000_000_000)
const pcc_tmpfs_magic = u64(0x01021994)

$if linux {
	#include <sys/statfs.h>

	struct C.statfs {
		f_type i64
	}

	fn C.fstatfs(fd i32, buf &C.statfs) i32
}

struct C.timespec {
	tv_sec  i64
	tv_nsec i64
}

struct C.stat {
	st_dev  u64
	st_ino  u64
	st_size i64
	st_mode u32
	st_mtim C.timespec
	st_ctim C.timespec
}

fn C.fstatat(dirfd i32, pathname &char, buf &C.stat, flags i32) int
fn C.flock(fd i32, operation i32) i32
fn C.fsync(fd i32) i32
fn C.write(fd i32, buf voidptr, count u64) i64

struct Config {
mut:
	cproj_dir string
	out_path  string
	cache_dir string
	ccache    string
	jobs      int = 4
	chunks    int = 32
	timings   bool
}

fn read_cgroup_cpu_quota_limit() int {
	cg_raw := os.read_file('/proc/self/cgroup') or { return 0 }
	mut rel := ''
	for ln in cg_raw.split_into_lines() {
		if ln.starts_with('0::') {
			rel = ln[3..].trim_space()
			break
		}
	}
	if rel.len == 0 {
		return 0
	}
	mut cur := rel
	mut best := 0
	for {
		max_file := if cur == '/' {
			'/sys/fs/cgroup/cpu.max'
		} else {
			'/sys/fs/cgroup${cur}/cpu.max'
		}
		if raw := os.read_file(max_file) {
			parts := raw.trim_space().fields()
			if parts.len >= 2 && parts[0] != 'max' {
				quota := parts[0].i64()
				period := parts[1].i64()
				if quota > 0 && period > 0 {
					mut cpus := int((quota + period - 1) / period)
					if cpus < 1 {
						cpus = 1
					}
					if best == 0 || cpus < best {
						best = cpus
					}
				}
			}
		}
		if cur == '/' || cur.len == 0 {
			break
		}
		slash := cur.last_index('/') or { break }
		cur = if slash == 0 { '/' } else { cur[..slash] }
	}
	return best
}

fn clamp_pcc_jobs(requested int, explicit bool) int {
	nr := runtime.nr_cpus()
	hard_cap := if nr > 2 { (nr - 1) / 2 } else { 1 }
	mut def_jobs := nr / 4
	if def_jobs < 2 {
		def_jobs = 2
	}
	if def_jobs > 6 {
		def_jobs = 6
	}
	mut jobs := if explicit { requested } else { def_jobs }
	if jobs < 1 {
		jobs = 1
	}
	if jobs > hard_cap {
		jobs = hard_cap
	}
	cg_cap := read_cgroup_cpu_quota_limit()
	if cg_cap > 0 {
		cg_half := if cg_cap > 2 { (cg_cap - 1) / 2 } else { 1 }
		if jobs > cg_half {
			jobs = cg_half
		}
	}
	env_max := os.getenv_opt('ESV_MAX_TOTAL_JOBS') or { '' }
	max_str := env_max.trim_space()
	if max_str.len > 0 {
		mt := max_str.int()
		if mt >= 1 && jobs > mt {
			jobs = mt
		}
	}
	if jobs < 1 {
		jobs = 1
	}
	return jobs
}

struct ParsedBuildCmd {
	cc              string
	gen_c_path      string
	support_c_files []string
	compile_flags   []string
	link_flags      []string
}

struct CompileTask {
	label     string
	cmd       string
	args      []string
	work_dir  string
	tmp_obj   string
	final_obj string
	dep_tmp   string
	dep_final string
	sig_path  string
}

struct TaskResult {
	label  string
	ok     bool
	output string
}

fn parse_args(args []string) !Config {
	mut cfg := Config{}
	mut jobs_explicit := false
	mut i := 1
	for i < args.len {
		a := args[i]
		match a {
			'--cproj' {
				i++
				if i >= args.len {
					return error('missing value for --cproj')
				}
				cfg.cproj_dir = args[i]
			}
			'--out' {
				i++
				if i >= args.len {
					return error('missing value for --out')
				}
				cfg.out_path = args[i]
			}
			'--cache-dir' {
				i++
				if i >= args.len {
					return error('missing value for --cache-dir')
				}
				cfg.cache_dir = args[i]
			}
			'--ccache' {
				i++
				if i >= args.len {
					return error('missing value for --ccache')
				}
				cfg.ccache = args[i]
			}
			'--jobs' {
				i++
				if i >= args.len {
					return error('missing value for --jobs')
				}
				cfg.jobs = args[i].int()
				jobs_explicit = true
			}
			'--chunks' {
				i++
				if i >= args.len {
					return error('missing value for --chunks')
				}
				cfg.chunks = args[i].int()
			}
			'--timings' {
				cfg.timings = true
			}
			else {
				return error('unknown argument: ${a}')
			}
		}
		i++
	}
	if cfg.cproj_dir == '' || cfg.out_path == '' || cfg.cache_dir == '' {
		return error('usage: prod-pcc --cproj <dir> --out <bin> --cache-dir <dir> [--jobs N] [--chunks M] [--ccache PATH] [--timings]')
	}
	cfg.jobs = clamp_pcc_jobs(cfg.jobs, jobs_explicit)
	if cfg.chunks < 1 {
		cfg.chunks = 1
	}
	return cfg
}

fn split_shell_tokens(line string) []string {
	mut tokens := []string{}
	mut cur := strings.new_builder(64)
	mut in_single := false
	mut in_double := false
	mut has_tok := false
	mut i := 0
	for i < line.len {
		ch := line[i]
		if in_single {
			if ch == `'` {
				in_single = false
			} else {
				cur.write_u8(ch)
			}
			i++
			continue
		}
		if in_double {
			if ch == `"` {
				in_double = false
			} else if ch == `\\` && i + 1 < line.len {
				i++
				cur.write_u8(line[i])
			} else {
				cur.write_u8(ch)
			}
			i++
			continue
		}
		if ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n` {
			if has_tok {
				tokens << cur.str()
				cur = strings.new_builder(64)
				has_tok = false
			}
			i++
			continue
		}
		has_tok = true
		if ch == `'` {
			in_single = true
		} else if ch == `"` {
			in_double = true
		} else if ch == `\\` && i + 1 < line.len {
			i++
			cur.write_u8(line[i])
		} else {
			cur.write_u8(ch)
		}
		i++
	}
	if has_tok {
		tokens << cur.str()
	}
	return tokens
}

fn parse_build_command(cproj_dir string) !ParsedBuildCmd {
	cmd_path := os.join_path(cproj_dir, 'build_command.txt')
	raw := os.read_file(cmd_path) or {
		return error('failed to read ${cmd_path}: ${err}')
	}
	tokens := split_shell_tokens(raw.trim_space())
	if tokens.len < 2 {
		return error('build_command.txt has too few tokens')
	}
	cc := tokens[0]
	abs_cproj := os.real_path(cproj_dir)
	mut gen_c_path := ''
	mut support_c := []string{}
	mut compile_flags := []string{}
	mut link_flags := []string{}
	mut i := 1
	for i < tokens.len {
		tok := tokens[i]
		if tok == '-o' {
			i += 2
			continue
		}
		if tok in ['-I', '-D', '-isystem', '-include', '-mllvm', '-x', '-U'] {
			if i + 1 < tokens.len {
				compile_flags << tok
				compile_flags << tokens[i + 1]
				i += 2
				continue
			}
		}
		if tok in ['-L', '-Xlinker', '-Wl'] {
			if i + 1 < tokens.len {
				link_flags << tok
				link_flags << tokens[i + 1]
				i += 2
				continue
			}
		}
		if tok.starts_with('-L') || tok.starts_with('-l') || tok.starts_with('-Wl,')
			|| tok.starts_with('-fuse-ld=') || tok in ['-pthread', '-shared', '-static', '-rdynamic'] {
			link_flags << tok
			i++
			continue
		}
		if tok.starts_with('-flto') {
			compile_flags << tok
			link_flags << tok
			i++
			continue
		}
		if !tok.starts_with('-') && tok.ends_with('.c') {
			real_tok := os.real_path(tok)
			if gen_c_path == '' && os.dir(real_tok) == abs_cproj {
				gen_c_path = tok
			} else {
				support_c << tok
			}
			i++
			continue
		}
		if !tok.starts_with('-') && (tok.ends_with('.o') || tok.ends_with('.a') || tok.ends_with('.so')) {
			link_flags << tok
			i++
			continue
		}
		compile_flags << tok
		i++
	}
	if gen_c_path == '' {
		return error('could not locate generated .c source inside ${cproj_dir}')
	}
	return ParsedBuildCmd{
		cc:              cc
		gen_c_path:      gen_c_path
		support_c_files: support_c
		compile_flags:   compile_flags
		link_flags:      link_flags
	}
}

fn fnv1a_64(s string) u64 {
	mut h := u64(14695981039346656037)
	for i in 0 .. s.len {
		h = (h ^ u64(s[i])) * u64(1099511628211)
	}
	return h
}

fn extract_fn_bucket_key(item string) string {
	mut pos := 0
	for pos < item.len {
		nl := item.index_after('\n', pos) or { item.len }
		line := item[pos..nl].trim_space()
		pos = if nl < item.len { nl + 1 } else { item.len }
		if line.len == 0 || line.starts_with('//') || line.starts_with('/*') || line.starts_with('#') {
			continue
		}
		lparen := line.index('(') or { return line }
		before := line[..lparen].trim_space()
		mut end := before.len
		for end > 0 && !(before[end - 1].is_alnum() || before[end - 1] == `_`) {
			end--
		}
		mut start := end
		for start > 0 && (before[start - 1].is_alnum() || before[start - 1] == `_`) {
			start--
		}
		if start < end {
			return before[start..end]
		}
		return before
	}
	return ''
}

fn parse_depfile_paths(dep_text string) []string {
	cleaned := dep_text.replace('\\\r\n', ' ').replace('\\\n', ' ')
	colon := cleaned.index(': ') or {
		cleaned.index(':\n') or { return []string{} }
	}
	rest := cleaned[colon + 1..]
	mut paths := []string{}
	mut cur := strings.new_builder(64)
	mut i := 0
	for i < rest.len {
		ch := rest[i]
		if ch == `\\` && i + 1 < rest.len && rest[i + 1] == ` ` {
			cur.write_u8(` `)
			i += 2
			continue
		}
		if ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n` {
			if cur.len > 0 {
				paths << cur.str()
				cur = strings.new_builder(64)
			}
			i++
			continue
		}
		cur.write_u8(ch)
		i++
	}
	if cur.len > 0 {
		paths << cur.str()
	}
	return paths
}

fn pcc_settled_stat_sig_2s(path string, now_ns i64) string {
	mut st := C.stat{}
	// Follow symlinks via fstatat(AT_FDCWD, path, &st, 0) so edits to symlink
	// targets always invalidate cached SHA-256 digests.
	if C.fstatat(C.AT_FDCWD, &char(path.str), &st, 0) != 0 {
		return ''
	}
	mt_ns := i64(st.st_mtim.tv_sec) * 1_000_000_000 + i64(st.st_mtim.tv_nsec)
	ct_ns := i64(st.st_ctim.tv_sec) * 1_000_000_000 + i64(st.st_ctim.tv_nsec)
	if now_ns - mt_ns <= pcc_stat_guard_ns || now_ns - ct_ns <= pcc_stat_guard_ns {
		return ''
	}
	return '${st.st_dev}:${st.st_ino}:${st.st_size}:${mt_ns}:${ct_ns}'
}

fn pcc_fd_is_tmpfs(fd i32) bool {
	if fd < 0 {
		return false
	}
	$if linux {
		mut st := C.statfs{}
		if C.fstatfs(fd, &st) == 0 {
			return u64(st.f_type) == pcc_tmpfs_magic
		}
	}
	return false
}

fn fsync_dir_pcc(dir string) ! {
	target := if dir.len > 0 { dir } else { '.' }
	fd := C.open(&char(target.str), C.O_RDONLY | C.O_CLOEXEC)
	if fd < 0 {
		return error('open dir for fsync failed: ${target}')
	}
	rc := if pcc_fd_is_tmpfs(fd) { 0 } else { C.fsync(fd) }
	C.close(fd)
	if rc != 0 {
		return error('fsync dir failed: ${target}')
	}
}

fn fsync_file_pcc(path string) ! {
	fd := C.open(&char(path.str), C.O_RDONLY | C.O_CLOEXEC)
	if fd < 0 {
		return error('open file for fsync failed: ${path}')
	}
	rc := if pcc_fd_is_tmpfs(fd) { 0 } else { C.fsync(fd) }
	C.close(fd)
	if rc != 0 {
		return error('fsync file failed: ${path}')
	}
}

fn atomic_write_file(path string, content string) ! {
	dir := os.dir(path)
	if dir.len > 0 {
		os.mkdir_all(dir)!
	}
	mut tmpl := '${path}.tmp.XXXXXX'.bytes()
	tmpl << u8(0)
	fd := C.mkstemp(tmpl.data)
	if fd < 0 {
		return error('mkstemp failed for ${path}')
	}
	tmp := unsafe { tos_clone(tmpl.data) }
	mut off := 0
	for off < content.len {
		n := C.write(fd, unsafe { content.str + off }, u64(content.len - off))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			C.close(fd)
			os.rm(tmp) or { eprintln('WARN [prod-pcc] rm ${tmp}: ${err}') }
			return error('write failed for ${tmp}')
		}
		if n == 0 {
			C.close(fd)
			os.rm(tmp) or { eprintln('WARN [prod-pcc] rm ${tmp}: ${err}') }
			return error('short zero write for ${tmp}')
		}
		off += int(n)
	}
	if !pcc_fd_is_tmpfs(fd) && C.fsync(fd) != 0 {
		C.close(fd)
		os.rm(tmp) or { eprintln('WARN [prod-pcc] rm ${tmp}: ${err}') }
		return error('fsync failed for ${tmp}')
	}
	if C.close(fd) != 0 {
		os.rm(tmp) or { eprintln('WARN [prod-pcc] rm ${tmp}: ${err}') }
		return error('close failed for ${tmp}')
	}
	os.mv(tmp, path) or {
		os.rm(tmp) or { eprintln('WARN [prod-pcc] rm ${tmp}: ${err}') }
		return err
	}
	fsync_dir_pcc(dir)!
}

fn with_pcc_lock(lock_path string, action fn () !) ! {
	dir := os.dir(lock_path)
	if dir.len > 0 {
		os.mkdir_all(dir)!
	}
	mut f := os.open_append(lock_path)!
	defer {
		C.flock(i32(f.fd), C.LOCK_UN)
		f.close()
	}
	if C.flock(i32(f.fd), C.LOCK_EX) != 0 {
		return error('flock LOCK_EX failed for ${lock_path}')
	}
	action()!
}

fn collect_behavior_env_sig() string {
	env := os.environ()
	mut keys := []string{}
	for k, _ in env {
		if !(k.starts_with('ESV_') || k.starts_with('CUDA_') || k.starts_with('V_')) {
			continue
		}
		if k.contains('_TIMINGS') || k.contains('_LOG') || k.contains('_TRACE')
			|| k.starts_with('ESV_FV_') || k.starts_with('ESV_PCC_')
			|| k.ends_with('_KEY') || k.ends_with('_SECRET') || k.ends_with('_TOKEN')
			|| k.ends_with('_URL') || k.ends_with('_JOBS') || k.ends_with('_WAIT_SEC')
			|| k.ends_with('_PID') || k.ends_with('_TMP') || k.ends_with('_FIFO')
			|| k.ends_with('_MAX_TOTAL')
			|| k in ['ESV_NO_PASS_CACHE', 'ESV_V_BIN', 'ESV_DISABLE_NVML', 'CUDA_VISIBLE_DEVICES',
				'V_CACHE_DIR'] {
			continue
		}
		keys << k
	}
	keys.sort()
	mut sb := strings.new_builder(keys.len * 32)
	for k in keys {
		sb.writeln('${k}=${env[k]}')
	}
	return sha256.hexhash(sb.str())
}

fn run_exec(cmd string, args []string) (int, string) {
	mut argv := []string{cap: args.len + 1}
	argv << cmd
	argv << args
	res := os.exec(argv)
	return res.exit_code, res.output
}

fn run_exec_in_dir(cmd string, args []string, work_dir string) (int, string) {
	if work_dir == '' {
		return run_exec(cmd, args)
	}
	// Use `env -C <work_dir>` via `os.exec` (single merged stdout+stderr pipe)
	// to avoid any two-pipe stdout/stderr deadlock on large compiler diagnostics.
	mut argv := []string{cap: args.len + 4}
	argv << 'env'
	argv << '-C'
	argv << work_dir
	argv << cmd
	argv << args
	res := os.exec(argv)
	return res.exit_code, res.output
}

fn all_include_flags_abs(flags []string) bool {
	two_tok := ['-I', '-isystem', '-include', '-iquote', '-idirafter', '-imacros', '-B', '--sysroot']
	glued := ['-I', '-isystem', '-include', '-iquote', '-idirafter', '-imacros', '-B', '--sysroot=']
	mut i := 0
	for i < flags.len {
		tok := flags[i]
		if tok in two_tok {
			if i + 1 < flags.len && !flags[i + 1].starts_with('/') {
				return false
			}
			i += 2
			continue
		}
		for pfx in glued {
			if tok.starts_with(pfx) && tok.len > pfx.len {
				if !tok[pfx.len..].starts_with('/') {
					return false
				}
				break
			}
		}
		i++
	}
	return true
}

fn resolve_compiler_path(cc string) string {
	if os.is_file(cc) {
		return os.real_path(cc)
	}
	if found := os.find_abs_path_of_executable(cc) {
		return os.real_path(found)
	}
	return cc
}

struct WorkCursor {
mut:
	idx            int
	last_slot_poll i64
	cached_slots   int
}

fn run_compile_pool_cached(tasks []CompileTask, jobs int, mut shc StatHashCache) ! {
	if tasks.len == 0 {
		return
	}
	work_tmp := os.getenv('ESV_FV_WORK_TMP')
	lane_pid := os.getenv('ESV_FV_LANE_PID').int()
	max_env := os.getenv('ESV_FV_MAX_TOTAL').int()
	// Enforce hard < 50% CPU cap unconditionally on both base_jobs and max_jobs.
	nr := runtime.nr_cpus()
	hard_cap := if nr > 2 { (nr - 1) / 2 } else { 1 }
	mut base_jobs := if jobs > hard_cap { hard_cap } else { jobs }
	if base_jobs < 1 {
		base_jobs = 1
	}
	mut max_jobs := if max_env > base_jobs { max_env } else { base_jobs }
	if max_jobs > hard_cap {
		max_jobs = hard_cap
	}
	defer {
		release_pool_slots(base_jobs, work_tmp, lane_pid)
	}
	worker_count := if max_jobs < tasks.len { max_jobs } else { tasks.len }
	mut cursor := &WorkCursor{
		cached_slots: base_jobs
	}
	mut idx_mu := sync.new_mutex()
	mut results := []TaskResult{len: tasks.len}
	shc_void := voidptr(&shc)
	mut threads := []thread{cap: worker_count}
	for w in 0 .. worker_count {
		threads << spawn fn [w, base_jobs, max_jobs, work_tmp, lane_pid, shc_void] (tasks []CompileTask, mut cursor &WorkCursor, mut idx_mu &sync.Mutex, mut results []TaskResult) {
			for {
				for {
					idx_mu.lock()
					now_ns := time.sys_mono_now()
					need_poll := cursor.last_slot_poll == 0
						|| now_ns - cursor.last_slot_poll >= 150_000_000
					if need_poll {
						cursor.last_slot_poll = now_ns
					}
					mut cur_slots := cursor.cached_slots
					done := cursor.idx >= tasks.len
					idx_mu.unlock()
					if need_poll {
						cur_slots = dynamic_pool_jobs(base_jobs, max_jobs, work_tmp, lane_pid)
						idx_mu.lock()
						cursor.cached_slots = cur_slots
						idx_mu.unlock()
					}
					if w < cur_slots {
						break
					}
					if done {
						return
					}
					time.sleep(50 * time.millisecond)
				}
				idx_mu.lock()
				i := cursor.idx
				cursor.idx = i + 1
				idx_mu.unlock()
				if i >= tasks.len {
					return
				}
				t := tasks[i]
				mut ok := true
				mut err_out := ''
				with_pcc_lock('${t.final_obj}.lock', fn [t, shc_void] () ! {
					mut local_shc := unsafe { &StatHashCache(shc_void) }
					// Re-check cache after acquiring single-flight lock so concurrent
					// builds/workers never duplicate compilation of the same object.
					if os.is_file(t.final_obj) && os.file_size(t.final_obj) > 0 {
						if t.sig_path == '' || t.dep_final == '' {
							return
						}
						if os.is_file(t.dep_final) && os.is_file(t.sig_path) {
							saved := (os.read_file(t.sig_path) or { '' }).trim_space()
							cur := compute_deps_sig_cached(t.dep_final, mut local_shc, '') or { '' }
							if saved != '' && saved == cur {
								return
							}
						}
					}
					rc, out := run_exec_in_dir(t.cmd, t.args, t.work_dir)
					if rc != 0 || !os.is_file(t.tmp_obj) || os.file_size(t.tmp_obj) <= 0 {
						if os.is_file(t.tmp_obj) {
							os.rm(t.tmp_obj) or { eprintln('WARN [prod-pcc] rm ${t.tmp_obj}: ${err}') }
						}
						if t.dep_tmp != '' && os.is_file(t.dep_tmp) {
							os.rm(t.dep_tmp) or { eprintln('WARN [prod-pcc] rm ${t.dep_tmp}: ${err}') }
						}
						msg := if out.len > 0 {
							out
						} else {
							'compile exited rc=${rc} with missing/empty ${t.tmp_obj}'
						}
						return error(msg)
					}
					if t.dep_tmp != '' && t.dep_final != '' {
						os.mv(t.dep_tmp, t.dep_final) or {
							eprintln('WARN [prod-pcc] mv ${t.dep_tmp} -> ${t.dep_final}: ${err}')
							return error('failed to move depfile ${t.dep_tmp} -> ${t.dep_final}: ${err}')
						}
						fsync_file_pcc(t.dep_final) or {
							eprintln('WARN [prod-pcc] fsync ${t.dep_final}: ${err}')
						}
						if t.sig_path != '' {
							sig := compute_deps_sig_cached(t.dep_final, mut local_shc, '') or {
								return error('compute_deps_sig failed for ${t.dep_final}: ${err}')
							}
							atomic_write_file(t.sig_path, sig) or {
								return error('write sig failed for ${t.sig_path}: ${err}')
							}
						}
					}
					fsync_file_pcc(t.tmp_obj) or {
						os.rm(t.tmp_obj) or { eprintln('WARN [prod-pcc] rm ${t.tmp_obj}: ${err}') }
						return error('fsync failed for ${t.tmp_obj}: ${err}')
					}
					os.mv(t.tmp_obj, t.final_obj) or {
						os.rm(t.tmp_obj) or { eprintln('WARN [prod-pcc] rm ${t.tmp_obj}: ${err}') }
						return error('failed to move ${t.tmp_obj} -> ${t.final_obj}: ${err}')
					}
					fsync_dir_pcc(os.dir(t.final_obj)) or {
						eprintln('WARN [prod-pcc] dir fsync ${os.dir(t.final_obj)}: ${err}')
					}
				}) or {
					ok = false
					err_out = '${err}'
				}
				results[i] = TaskResult{
					label:  t.label
					ok:     ok
					output: err_out
				}
			}
		}(tasks, mut cursor, mut idx_mu, mut results)
	}
	threads.wait()
	for r in results {
		if !r.ok {
			eprintln('FAIL [prod-pcc] ${r.label}:\n${r.output}')
			return error('compilation failed on ${r.label}')
		}
	}
}

const embed_blob_uchar_prefix = 'static const unsigned char _v_embed_blob_'
const embed_blob_chunk_prefix = 'static const embed_file__EmbedFileChunk _v_embed_blob_'
const embed_blob_prelude = '#include <stddef.h>
#include <stdint.h>
typedef uint8_t u8;
typedef int64_t i64;
typedef struct embed_file__EmbedFileChunk {
	u8* data;
	i64 len;
} embed_file__EmbedFileChunk;
'

// extract_embed_blobs moves top-level V embed blob definitions out of the
// declaration header / unit_0 prefix into a standalone external-linkage C unit,
// leaving single-line extern declarations behind so PCH and unit_0 stay small.
fn extract_embed_blobs(prefix string) (string, string) {
	mut clean_sb := strings.new_builder(prefix.len / 2 + 64)
	mut embeds_sb := strings.new_builder(1024)
	mut pos := 0
	n := prefix.len
	for pos < n {
		mut nl := prefix.index_after('\n', pos) or { -1 }
		line_end := if nl >= 0 { nl + 1 } else { n }
		raw_line := prefix[pos..line_end]
		eol := if nl >= 0 { '\n' } else { '' }
		line := if nl >= 0 { prefix[pos..nl] } else { raw_line }
		is_blob := (line.starts_with(embed_blob_uchar_prefix)
			|| line.starts_with(embed_blob_chunk_prefix)) && line.contains('[')
			&& line.contains('= {')
		if !is_blob {
			clean_sb.write_string(raw_line)
			pos = line_end
			continue
		}
		eq_idx := line.index('= {') or {
			clean_sb.write_string(raw_line)
			pos = line_end
			continue
		}
		decl := line['static '.len..eq_idx].trim_space()
		// Single-line initializer block (`... = { ... };`).
		if line.trim_space().ends_with('};') {
			clean_sb.write_string('extern ${decl};${eol}')
			embeds_sb.write_string(raw_line['static '.len..])
			pos = line_end
			continue
		}
		// Multi-line block: scan through closing `};` line; fail-safe on EOF.
		mut scan := line_end
		mut found_end := false
		mut block_end := line_end
		for scan < n {
			snl := prefix.index_after('\n', scan) or { -1 }
			s_end := if snl >= 0 { snl + 1 } else { n }
			s_line := if snl >= 0 { prefix[scan..snl] } else { prefix[scan..s_end] }
			if s_line.trim_space() == '};' {
				found_end = true
				block_end = s_end
				break
			}
			scan = s_end
		}
		if !found_end {
			clean_sb.write_string(prefix[pos..n])
			break
		}
		clean_sb.write_string('extern ${decl};${eol}')
		embeds_sb.write_string(prefix[pos + 'static '.len..block_end])
		pos = block_end
	}
	if embeds_sb.len == 0 {
		return clean_sb.str(), ''
	}
	return clean_sb.str(), embed_blob_prelude + embeds_sb.str()
}

fn main() {
	t_total := time.now()
	cfg := parse_args(os.args) or {
		eprintln(err.msg())
		exit(2)
	}
	abs_cproj := os.real_path(cfg.cproj_dir)
	abs_cache_dir := os.abs_path(cfg.cache_dir)
	abs_out_path := os.abs_path(cfg.out_path)
	os.mkdir_all(abs_cache_dir) or {
		eprintln('prod-pcc: mkdir ${abs_cache_dir}: ${err}')
		exit(1)
	}
	mut shc := load_stat_hash_cache(abs_cache_dir)
	defer {
		shc.save()
	}
	parsed := parse_build_command(abs_cproj) or {
		eprintln('prod-pcc: ${err}')
		exit(1)
	}
	cc_path := resolve_compiler_path(parsed.cc)
	cc_sig := component_compiler_signature_cached(cc_path, mut shc)
	env_sig := collect_behavior_env_sig()
	is_clang := os.base(parsed.cc).starts_with('clang')
	ccache_path := if cfg.ccache != '' { resolve_compiler_path(cfg.ccache) } else { '' }
	if ccache_path != '' {
		os.setenv('CCACHE_NOHASHDIR', '1', true)
		os.setenv('CCACHE_BASEDIR', abs_cproj, true)
	}
	flags_sig := sha256.hexhash('${cc_sig}\x00${env_sig}\x00${parsed.compile_flags.join('\x00')}')
	can_rel_cproj := all_include_flags_abs(parsed.compile_flags)
	mut cproj_compile_flags := parsed.compile_flags.clone()
	cproj_compile_flags << '-ffile-prefix-map=${abs_cproj}=.'

	pch_dir := os.join_path(abs_cache_dir, 'pch')
	units_dir := os.join_path(abs_cache_dir, 'units')
	support_dir := os.join_path(abs_cache_dir, 'support')
	os.mkdir_all(pch_dir) or {
		eprintln('prod-pcc: mkdir ${pch_dir}: ${err}')
		exit(1)
	}
	os.mkdir_all(units_dir) or {
		eprintln('prod-pcc: mkdir ${units_dir}: ${err}')
		exit(1)
	}
	os.mkdir_all(support_dir) or {
		eprintln('prod-pcc: mkdir ${support_dir}: ${err}')
		exit(1)
	}

	// Stage 1: Split generated C into prefix (unit_0), normalized declaration header,
	// and module-grouped function chunks with content-addressed `_SL` string literals.
	t_split := time.now()
	gen_c := os.read_file(parsed.gen_c_path) or {
		eprintln('prod-pcc: read ${parsed.gen_c_path}: ${err}')
		exit(1)
	}
	vinit_idx := gen_c.index('\nvoid _vinit() {\n') or {
		eprintln('prod-pcc: could not find _vinit boundary in ${parsed.gen_c_path}')
		exit(1)
	}
	prefix := gen_c[..vinit_idx + 1]
	body := gen_c[vinit_idx + 1..]
	clean_prefix_raw, embeds_src := extract_embed_blobs(prefix)
	mut clean_prefix_no_sl, sl_insert_pos, mut sl_tbl := extract_string_literals(clean_prefix_raw)
	preserved_colliding_sl := exclude_colliding_sl_names([clean_prefix_no_sl, body], mut sl_tbl)
	if preserved_colliding_sl.len > 0 {
		clean_prefix_no_sl = '${clean_prefix_no_sl[..sl_insert_pos]}${preserved_colliding_sl}${clean_prefix_no_sl[sl_insert_pos..]}'
	}
	raw_header := modulecache.declaration_header(clean_prefix_no_sl) +
		'\nvoid _vinit(void);\nvoid _vcleanup(void);\n'
	hdr_rw, hdr_used_sl := rewrite_sl_refs(raw_header, &sl_tbl)
	mut hdr_sl_set := map[string]bool{}
	for sid in hdr_used_sl {
		hdr_sl_set[sid] = true
	}
	header := if hdr_used_sl.len > 0 {
		insert_sl_block_in_header(hdr_rw, format_sl_block(hdr_used_sl, &sl_tbl))
	} else {
		hdr_rw
	}
	u0_before_rw, u0_sl_before := rewrite_sl_refs(clean_prefix_no_sl[..sl_insert_pos], &sl_tbl)
	u0_after_rw, u0_sl_after := rewrite_sl_refs(clean_prefix_no_sl[sl_insert_pos..], &sl_tbl)
	mut u0_used_map := map[string]bool{}
	for sid in u0_sl_before {
		u0_used_map[sid] = true
	}
	for sid in u0_sl_after {
		u0_used_map[sid] = true
	}
	mut u0_used_sl := u0_used_map.keys()
	u0_used_sl.sort()
	u0_src_text := if u0_used_sl.len > 0 {
		'${u0_before_rw}${format_sl_block(u0_used_sl, &sl_tbl)}${u0_after_rw}'
	} else {
		'${u0_before_rw}${u0_after_rw}'
	}
	raw_chunks := split_body_into_chunks_grouped(body, cfg.chunks)
	split_ms := time.since(t_split).milliseconds()

	// Stage 1b: Build sound declaration dependency index for per-chunk cache keys.
	t_decls := time.now()
	decl_idx := build_header_decl_index(header)
	decls_ms := time.since(t_decls).milliseconds()

	// Stage 2: Write declaration header and build/reuse PCH (on clang) under a
	// single-flight flock so concurrent builds never mix `.h.pch` and `.ext.sig`.
	t_pch := time.now()
	hdr_hash := sha256.hexhash(header)
	hdr_path := os.join_path(pch_dir, '${hdr_hash}.h')
	if !os.is_file(hdr_path) {
		atomic_write_file(hdr_path, header) or {
			eprintln('prod-pcc: write ${hdr_path}: ${err}')
			exit(1)
		}
	}
	pch_base := sha256.hexhash('${hdr_hash}\x00${flags_sig}')
	pch_path := os.join_path(pch_dir, '${pch_base}.h.pch')
	pch_dep := os.join_path(pch_dir, '${pch_base}.h.d')
	pch_sig_file := os.join_path(pch_dir, '${pch_base}.ext.sig')
	mut ext_deps_sig := ''
	mut pch_hit := false
	// Fast path check before acquiring PCH flock.
	if is_clang {
		if os.is_file(pch_path) && os.is_file(pch_dep) && os.is_file(pch_sig_file) {
			saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
			cur := compute_deps_sig_cached(pch_dep, mut shc, hdr_path) or { '' }
			if saved != '' && saved == cur {
				ext_deps_sig = cur
				pch_hit = true
			}
		}
	} else {
		if os.is_file(pch_dep) && os.is_file(pch_sig_file) {
			saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
			cur := compute_deps_sig_cached(pch_dep, mut shc, hdr_path) or { '' }
			if saved != '' && saved == cur {
				ext_deps_sig = cur
				pch_hit = true
			}
		}
	}
	if !pch_hit {
		shc_void_pch := voidptr(shc)
		mut pch_err := ''
		with_pcc_lock('${pch_path}.lock', fn [is_clang, pch_path, pch_dep, pch_sig_file, hdr_path, hdr_hash, cc_path, parsed, pch_dir, shc_void_pch] () ! {
			mut local_shc := unsafe { &StatHashCache(shc_void_pch) }
			if is_clang {
				if os.is_file(pch_path) && os.is_file(pch_dep) && os.is_file(pch_sig_file) {
					saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
					cur := compute_deps_sig_cached(pch_dep, mut local_shc, hdr_path) or { '' }
					if saved != '' && saved == cur {
						return
					}
				}
				pch_tmp := '${pch_path}.tmp.${os.getpid()}'
				dep_tmp := '${pch_dep}.tmp.${os.getpid()}'
				mut pch_args := parsed.compile_flags.clone()
				pch_args << ['-MD', '-MF', dep_tmp, '-x', 'c-header', hdr_path, '-o', pch_tmp]
				rc, out := run_exec(cc_path, pch_args)
				if rc != 0 {
					if os.is_file(pch_tmp) {
						os.rm(pch_tmp) or { eprintln('WARN [prod-pcc] rm ${pch_tmp}: ${err}') }
					}
					if os.is_file(dep_tmp) {
						os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
					}
					return error('PCH build:\n${out}')
				}
				fsync_file_pcc(dep_tmp) or {
					os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
					os.rm(pch_tmp) or { eprintln('WARN [prod-pcc] rm ${pch_tmp}: ${err}') }
					return error('fsync ${dep_tmp}: ${err}')
				}
				os.mv(dep_tmp, pch_dep) or {
					os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
					os.rm(pch_tmp) or { eprintln('WARN [prod-pcc] rm ${pch_tmp}: ${err}') }
					return error('mv ${dep_tmp} -> ${pch_dep}: ${err}')
				}
				fsync_file_pcc(pch_tmp) or {
					os.rm(pch_tmp) or { eprintln('WARN [prod-pcc] rm ${pch_tmp}: ${err}') }
					return error('fsync ${pch_tmp}: ${err}')
				}
				os.mv(pch_tmp, pch_path) or {
					os.rm(pch_tmp) or { eprintln('WARN [prod-pcc] rm ${pch_tmp}: ${err}') }
					return error('mv pch: ${err}')
				}
				fsync_dir_pcc(pch_dir) or {
					eprintln('WARN [prod-pcc] dir fsync ${pch_dir}: ${err}')
				}
				sig := compute_deps_sig_cached(pch_dep, mut local_shc, hdr_path) or { hdr_hash }
				atomic_write_file(pch_sig_file, sig)!
			} else {
				if os.is_file(pch_dep) && os.is_file(pch_sig_file) {
					saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
					cur := compute_deps_sig_cached(pch_dep, mut local_shc, hdr_path) or { '' }
					if saved != '' && saved == cur {
						return
					}
				}
				dep_tmp := '${pch_dep}.tmp.${os.getpid()}'
				mut dep_args := parsed.compile_flags.clone()
				dep_args << ['-M', '-MF', dep_tmp, '-x', 'c-header', hdr_path]
				rc, _ := run_exec(cc_path, dep_args)
				if rc == 0 && os.is_file(dep_tmp) {
					fsync_file_pcc(dep_tmp) or {
						os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
						return error('fsync ${dep_tmp}: ${err}')
					}
					os.mv(dep_tmp, pch_dep) or {
						os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
						return error('mv ${dep_tmp} -> ${pch_dep}: ${err}')
					}
					fsync_dir_pcc(pch_dir) or {
						eprintln('WARN [prod-pcc] dir fsync ${pch_dir}: ${err}')
					}
					sig := compute_deps_sig_cached(pch_dep, mut local_shc, hdr_path) or { hdr_hash }
					atomic_write_file(pch_sig_file, sig)!
				} else {
					if os.is_file(dep_tmp) {
						os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
					}
					atomic_write_file(pch_sig_file, hdr_hash)!
				}
			}
		}) or { pch_err = '${err}' }
		if pch_err.len > 0 {
			eprintln('FAIL [prod-pcc] ${pch_err}')
			exit(1)
		}
		ext_deps_sig = (os.read_file(pch_sig_file) or { hdr_hash }).trim_space()
	}
	pch_ms := time.since(t_pch).milliseconds()

	// Stage 3: Prepare compile tasks for unit_0, embeds, grouped chunks, and support C files.
	t_cc := time.now()
	mut tasks := []CompileTask{}
	mut link_objs := []string{}
	mut unit_hits := 0
	mut unit_misses := 0
	mut support_hits := 0
	mut support_misses := 0
	pid := os.getpid()

	// unit_0 (owner prefix with all globals & interface dispatchers; minimal `_SL`)
	u0_hash := sha256.hexhash('${flags_sig}\x00${ext_deps_sig}\x00${u0_src_text}')
	u0_obj := os.join_path(units_dir, 'u0_${u0_hash}.o')
	link_objs << u0_obj
	if os.is_file(u0_obj) {
		unit_hits++
	} else {
		unit_misses++
		u0_src := os.join_path(abs_cproj, 'unit_0.c')
		os.write_file(u0_src, u0_src_text) or {
			eprintln('prod-pcc: write ${u0_src}: ${err}')
			exit(1)
		}
		u0_tmp := '${u0_obj}.tmp.${pid}'
		mut args := []string{}
		mut cmd := cc_path
		if ccache_path != '' {
			cmd = ccache_path
			args << cc_path
		}
		// When running in work_dir=abs_cproj with relative `unit_0.c`, omit the
		// cproj-specific `-ffile-prefix-map` so ccache command lines stay 100%
		// path-independent across random `cproj.XXXXXX` directories.
		if can_rel_cproj {
			args << parsed.compile_flags
			args << ['-c', 'unit_0.c', '-o', u0_tmp]
		} else {
			args << cproj_compile_flags
			args << ['-c', u0_src, '-o', u0_tmp]
		}
		tasks << CompileTask{
			label:     'unit_0.c'
			cmd:       cmd
			args:      args
			work_dir:  if can_rel_cproj { abs_cproj } else { '' }
			tmp_obj:   u0_tmp
			final_obj: u0_obj
		}
	}

	// Standalone read-only embed blobs extracted out of PCH and unit_0.
	if embeds_src.len > 0 {
		emb_hash := sha256.hexhash('${flags_sig}\x00${ext_deps_sig}\x00${embeds_src}')
		emb_obj := os.join_path(units_dir, 'emb_${emb_hash}.o')
		link_objs << emb_obj
		if os.is_file(emb_obj) {
			unit_hits++
		} else {
			unit_misses++
			emb_src := os.join_path(abs_cproj, 'embeds.c')
			os.write_file(emb_src, embeds_src) or {
				eprintln('prod-pcc: write ${emb_src}: ${err}')
				exit(1)
			}
			emb_tmp := '${emb_obj}.tmp.${pid}'
			mut args := []string{}
			mut cmd := cc_path
			if ccache_path != '' {
				cmd = ccache_path
				args << cc_path
			}
			if can_rel_cproj {
				args << parsed.compile_flags
				args << ['-O0', '-c', 'embeds.c', '-o', emb_tmp]
			} else {
				args << cproj_compile_flags
				args << ['-O0', '-c', emb_src, '-o', emb_tmp]
			}
			tasks << CompileTask{
				label:     'embeds.c'
				cmd:       cmd
				args:      args
				work_dir:  if can_rel_cproj { abs_cproj } else { '' }
				tmp_obj:   emb_tmp
				final_obj: emb_obj
			}
		}
	}

	// Module-grouped function chunks with per-chunk `_SL` normalization and
	// transitive declaration dependency hashing (parallelized when chunks >= 4).
	chunk_base_key := '${flags_sig}\x00${ext_deps_sig}\x00${decl_idx.base_sig}'
	mut chunk_keys := []string{len: raw_chunks.len}
	mut chunk_miss := []bool{len: raw_chunks.len}
	if raw_chunks.len >= 4 && cfg.jobs > 1 {
		sl_tbl_ref := &sl_tbl
		decl_idx_ref := &decl_idx
		pw := if cfg.jobs < raw_chunks.len { cfg.jobs } else { raw_chunks.len }
		span := (raw_chunks.len + pw - 1) / pw
		mut pthreads := []thread !{}
		for wt := 0; wt < pw; wt++ {
			lo := wt * span
			if lo >= raw_chunks.len {
				break
			}
			hi := if lo + span < raw_chunks.len { lo + span } else { raw_chunks.len }
			pthreads << spawn fn [raw_chunks, sl_tbl_ref, hdr_sl_set, decl_idx_ref, chunk_base_key, units_dir, abs_cproj, lo, hi] (mut chunk_keys []string, mut chunk_miss []bool) ! {
				for k := lo; k < hi; k++ {
					gc := raw_chunks[k]
					uname := 'unit_b${gc.bucket_id}.c'
					rw_body, raw_used_sl := rewrite_sl_refs(gc.body, sl_tbl_ref)
					used_sl := filter_out_sl_ids(raw_used_sl, hdr_sl_set)
					chunk_src := if used_sl.len > 0 {
						'${format_sl_block(used_sl, sl_tbl_ref)}\n${rw_body}'
					} else {
						rw_body
					}
					decls_sig := chunk_decls_signature(rw_body, decl_idx_ref)
					ckey := sha256.hexhash('${chunk_base_key}\x00${uname}\x00${decls_sig}\x00${chunk_src}')
					cobj := os.join_path(units_dir, 'c_${ckey}.o')
					chunk_keys[k] = ckey
					if !os.is_file(cobj) {
						chunk_miss[k] = true
						csrc := os.join_path(abs_cproj, uname)
						os.write_file(csrc, chunk_src)!
					}
				}
			}(mut chunk_keys, mut chunk_miss)
		}
		for pt in pthreads {
			pt.wait() or {
				eprintln('prod-pcc: parallel chunk prepare failed: ${err}')
				exit(1)
			}
		}
	} else {
		for k, gc in raw_chunks {
			uname := 'unit_b${gc.bucket_id}.c'
			rw_body, raw_used_sl := rewrite_sl_refs(gc.body, &sl_tbl)
			used_sl := filter_out_sl_ids(raw_used_sl, hdr_sl_set)
			chunk_src := if used_sl.len > 0 {
				'${format_sl_block(used_sl, &sl_tbl)}\n${rw_body}'
			} else {
				rw_body
			}
			decls_sig := chunk_decls_signature(rw_body, &decl_idx)
			ckey := sha256.hexhash('${chunk_base_key}\x00${uname}\x00${decls_sig}\x00${chunk_src}')
			cobj := os.join_path(units_dir, 'c_${ckey}.o')
			chunk_keys[k] = ckey
			if !os.is_file(cobj) {
				chunk_miss[k] = true
				csrc := os.join_path(abs_cproj, uname)
				os.write_file(csrc, chunk_src) or {
					eprintln('prod-pcc: write ${csrc}: ${err}')
					exit(1)
				}
			}
		}
	}
	for k, ckey in chunk_keys {
		cobj := os.join_path(units_dir, 'c_${ckey}.o')
		link_objs << cobj
		if !chunk_miss[k] {
			unit_hits++
			continue
		}
		unit_misses++
		uname := 'unit_b${raw_chunks[k].bucket_id}.c'
		csrc := os.join_path(abs_cproj, uname)
		ctmp := '${cobj}.tmp.${pid}_${k}'
		mut args := cproj_compile_flags.clone()
		if is_clang {
			args << ['-include-pch', pch_path, '-c', csrc, '-o', ctmp]
		} else {
			args << ['-include', hdr_path, '-c', csrc, '-o', ctmp]
		}
		tasks << CompileTask{
			label:     uname
			cmd:       cc_path
			args:      args
			tmp_obj:   ctmp
			final_obj: cobj
		}
	}

	// Support C files (mbedtls, gc.c, stbi.c, es_*_kernels.c, etc.)
	for sidx, sfile in parsed.support_c_files {
		skey := sha256.hexhash('${flags_sig}\x00${sfile}')
		sobj := os.join_path(support_dir, '${skey}.o')
		sdep := os.join_path(support_dir, '${skey}.d')
		ssig := os.join_path(support_dir, '${skey}.sig')
		link_objs << sobj
		if os.is_file(sobj) && os.is_file(sdep) && os.is_file(ssig) {
			saved := (os.read_file(ssig) or { '' }).trim_space()
			cur := compute_deps_sig_cached(sdep, mut shc, '') or { '' }
			if saved != '' && saved == cur {
				support_hits++
				continue
			}
		}
		support_misses++
		stmp := '${sobj}.tmp.${pid}_${sidx}'
		dtmp := '${sdep}.tmp.${pid}_${sidx}'
		mut args := []string{}
		mut cmd := cc_path
		if ccache_path != '' {
			cmd = ccache_path
			args << cc_path
		}
		args << parsed.compile_flags
		args << ['-MD', '-MF', dtmp, '-c', sfile, '-o', stmp]
		tasks << CompileTask{
			label:     os.base(sfile)
			cmd:       cmd
			args:      args
			tmp_obj:   stmp
			final_obj: sobj
			dep_tmp:   dtmp
			dep_final: sdep
			sig_path:  ssig
		}
	}

	run_compile_pool_cached(tasks, cfg.jobs, mut shc) or { exit(1) }
	// TOCTOU double-fingerprint guard: reject build if compiler/toolchain mutated mid-compile.
	cc_sig_after := component_compiler_signature_cached(cc_path, mut shc)
	if cc_sig_after != cc_sig {
		eprintln('FAIL [prod-pcc] compiler toolchain changed during build (TOCTOU guard)')
		exit(1)
	}
	cc_ms := time.since(t_cc).milliseconds()

	// Stage 4: Link atomically using response file.
	t_link := time.now()
	rsp_path := os.join_path(abs_cproj, 'link_objs.rsp')
	os.write_file(rsp_path, link_objs.join('\n') + '\n') or {
		eprintln('prod-pcc: write ${rsp_path}: ${err}')
		exit(1)
	}
	out_dir := os.dir(abs_out_path)
	if out_dir != '' {
		os.mkdir_all(out_dir) or {
			eprintln('prod-pcc: mkdir ${out_dir}: ${err}')
			exit(1)
		}
	}
	out_tmp := '${abs_out_path}.tmp.${pid}'
	mut link_args := ['-o', out_tmp, '@${rsp_path}']
	mut using_lld := false
	for lf in parsed.link_flags {
		if lf == '-fuse-ld=lld' || lf.contains('ld.lld') {
			using_lld = true
			break
		}
	}
	if using_lld && '-Wl,--icf=safe' !in parsed.link_flags {
		link_args << '-Wl,--icf=safe'
	}
	link_args << parsed.link_flags
	rc, out := run_exec(cc_path, link_args)
	if rc != 0 || !os.is_file(out_tmp) || os.file_size(out_tmp) <= 0 {
		if os.is_file(out_tmp) {
			os.rm(out_tmp) or { eprintln('WARN [prod-pcc] rm ${out_tmp}: ${err}') }
		}
		eprintln('FAIL [prod-pcc] link:\n${out}')
		exit(1)
	}
	fsync_file_pcc(out_tmp) or {
		os.rm(out_tmp) or { eprintln('WARN [prod-pcc] rm ${out_tmp}: ${err}') }
		eprintln('prod-pcc: fsync ${out_tmp}: ${err}')
		exit(1)
	}
	os.mv(out_tmp, abs_out_path) or {
		os.rm(out_tmp) or { eprintln('WARN [prod-pcc] rm ${out_tmp}: ${err}') }
		eprintln('prod-pcc: mv ${out_tmp} -> ${abs_out_path}: ${err}')
		exit(1)
	}
	fsync_dir_pcc(out_dir) or {
		eprintln('prod-pcc: dir fsync ${out_dir}: ${err}')
		exit(1)
	}
	link_ms := time.since(t_link).milliseconds()
	total_ms := time.since(t_total).milliseconds()
	if cfg.timings {
		println('[prod-pcc] split=${split_ms}ms decls=${decls_ms}ms pch=${pch_ms}ms(hit=${pch_hit}) cc=${cc_ms}ms(units=${unit_hits}hit/${unit_misses}miss support=${support_hits}hit/${support_misses}miss) link=${link_ms}ms total=${total_ms}ms')
	}
}
