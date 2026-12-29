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

fn C.lstat(pathname &char, buf &C.stat) int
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

fn split_body_into_chunks(body string, num_chunks int) []string {
	mut buckets := []strings.Builder{len: num_chunks, init: strings.new_builder(body.len / num_chunks + 4096)}
	mut item_start := 0
	mut line_start := 0
	mut pp_depth := 0
	for line_start < body.len {
		line_end := body.index_after('\n', line_start) or { body.len }
		line := body[line_start..line_end]
		if line.starts_with('#if') {
			pp_depth++
		} else if line.starts_with('#endif') && pp_depth > 0 {
			pp_depth--
		}
		next_pos := if line_end < body.len { line_end + 1 } else { body.len }
		if line == '}' && pp_depth == 0 {
			item := body[item_start..next_pos]
			key := extract_fn_bucket_key(item)
			idx := int(fnv1a_64(key) % u64(num_chunks))
			buckets[idx].write_string(item)
			item_start = next_pos
		}
		line_start = next_pos
	}
	if item_start < body.len {
		tail := body[item_start..]
		if tail.trim_space().len > 0 {
			buckets[0].write_string(tail)
		}
	}
	mut chunks := []string{cap: num_chunks}
	for mut b in buckets {
		s := b.str()
		if s.len > 0 {
			chunks << s
		}
	}
	return chunks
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
	if C.lstat(&char(path.str), &st) != 0 {
		return ''
	}
	mt_ns := i64(st.st_mtim.tv_sec) * 1_000_000_000 + i64(st.st_mtim.tv_nsec)
	ct_ns := i64(st.st_ctim.tv_sec) * 1_000_000_000 + i64(st.st_ctim.tv_nsec)
	if now_ns - mt_ns <= pcc_stat_guard_ns || now_ns - ct_ns <= pcc_stat_guard_ns {
		return ''
	}
	return '${st.st_dev}:${st.st_ino}:${st.st_size}:${mt_ns}:${ct_ns}'
}

fn compute_deps_sig(dep_path string) !string {
	dep_text := os.read_file(dep_path) or { return error('missing depfile ${dep_path}') }
	paths := parse_depfile_paths(dep_text)
	if paths.len == 0 {
		return error('empty depfile ${dep_path}')
	}
	now_ns := time.now().unix_nano()
	mut sb := strings.new_builder(paths.len * 96)
	for p in paths {
		sig := pcc_settled_stat_sig_2s(p, now_ns)
		if sig.len > 0 {
			sb.writeln('R\t${p}\t${sig}')
			continue
		}
		data := os.read_bytes(p) or { return error('missing dep ${p}') }
		sb.writeln('H\t${p}\t${sha256.sum(data).hex()}')
	}
	return sha256.hexhash(sb.str())
}

fn fsync_dir_pcc(dir string) ! {
	target := if dir.len > 0 { dir } else { '.' }
	fd := C.open(&char(target.str), C.O_RDONLY | C.O_CLOEXEC)
	if fd < 0 {
		return error('open dir for fsync failed: ${target}')
	}
	rc := C.fsync(fd)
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
	rc := C.fsync(fd)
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
	if C.fsync(fd) != 0 {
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

fn component_compiler_signature(cc_path string) string {
	mut sb := strings.new_builder(256)
	sb.writeln('cc:${compiler_signature(cc_path)}')
	for prog in ['cc1', 'cc1plus', 'as', 'ld', 'ld.lld'] {
		rc, out := run_exec(cc_path, ['-print-prog-name=${prog}'])
		if rc == 0 {
			p := out.trim_space()
			if p.len > 0 && p != prog && os.is_file(p) {
				sb.writeln('${prog}:${compiler_signature(os.real_path(p))}')
			}
		}
	}
	rc_crt, out_crt := run_exec(cc_path, ['-print-file-name=crt1.o'])
	if rc_crt == 0 {
		p := out_crt.trim_space()
		if p.len > 0 && p != 'crt1.o' && os.is_file(p) {
			sb.writeln('crt1:${compiler_signature(os.real_path(p))}')
		}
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

fn resolve_compiler_path(cc string) string {
	if os.is_file(cc) {
		return os.real_path(cc)
	}
	if found := os.find_abs_path_of_executable(cc) {
		return os.real_path(found)
	}
	return cc
}

fn compiler_signature(cc_path string) string {
	now_ns := time.now().unix_nano()
	sig := pcc_settled_stat_sig_2s(cc_path, now_ns)
	if sig.len > 0 {
		return '${cc_path}:R:${sig}'
	}
	data := os.read_bytes(cc_path) or { return cc_path }
	return '${cc_path}:H:${sha256.sum(data).hex()}'
}

struct WorkCursor {
mut:
	idx int
}

fn dynamic_pool_jobs(base_jobs int, max_jobs int, work_tmp string, lane_pid int) int {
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

fn run_compile_pool(tasks []CompileTask, jobs int) ! {
	if tasks.len == 0 {
		return
	}
	work_tmp := os.getenv('ESV_FV_WORK_TMP')
	lane_pid := os.getenv('ESV_FV_LANE_PID').int()
	max_env := os.getenv('ESV_FV_MAX_TOTAL').int()
	max_jobs := if max_env > jobs { max_env } else { jobs }
	worker_count := if max_jobs < tasks.len { max_jobs } else { tasks.len }
	mut cursor := &WorkCursor{}
	mut idx_mu := sync.new_mutex()
	mut results := []TaskResult{len: tasks.len}
	mut threads := []thread{cap: worker_count}
	for w in 0 .. worker_count {
		threads << spawn fn [w, jobs, max_jobs, work_tmp, lane_pid] (tasks []CompileTask, mut cursor &WorkCursor, mut idx_mu &sync.Mutex, mut results []TaskResult) {
			for {
				for w >= dynamic_pool_jobs(jobs, max_jobs, work_tmp, lane_pid) {
					idx_mu.lock()
					done := cursor.idx >= tasks.len
					idx_mu.unlock()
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
				with_pcc_lock('${t.final_obj}.lock', fn [t] () ! {
					// Re-check cache after acquiring single-flight lock so concurrent
					// builds/workers never duplicate compilation of the same object.
					if os.is_file(t.final_obj) && os.file_size(t.final_obj) > 0 {
						if t.sig_path == '' || t.dep_final == '' {
							return
						}
						if os.is_file(t.dep_final) && os.is_file(t.sig_path) {
							saved := (os.read_file(t.sig_path) or { '' }).trim_space()
							cur := compute_deps_sig(t.dep_final) or { '' }
							if saved != '' && saved == cur {
								return
							}
						}
					}
					rc, out := run_exec(t.cmd, t.args)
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
							sig := compute_deps_sig(t.dep_final) or {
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
	parsed := parse_build_command(cfg.cproj_dir) or {
		eprintln('prod-pcc: ${err}')
		exit(1)
	}
	cc_path := resolve_compiler_path(parsed.cc)
	cc_sig := component_compiler_signature(cc_path)
	env_sig := collect_behavior_env_sig()
	is_clang := os.base(parsed.cc).starts_with('clang')
	ccache_path := if cfg.ccache != '' { resolve_compiler_path(cfg.ccache) } else { '' }
	flags_sig := sha256.hexhash('${cc_sig}\x00${env_sig}\x00${parsed.compile_flags.join('\x00')}')

	pch_dir := os.join_path(cfg.cache_dir, 'pch')
	units_dir := os.join_path(cfg.cache_dir, 'units')
	support_dir := os.join_path(cfg.cache_dir, 'support')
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

	// Stage 1: Split generated C into prefix (unit_0), declaration header, and hashed function buckets.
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
	clean_prefix, embeds_src := extract_embed_blobs(prefix)
	mut header := modulecache.declaration_header(clean_prefix)
	header += '\nvoid _vinit(void);\nvoid _vcleanup(void);\n'
	chunks := split_body_into_chunks(body, cfg.chunks)
	split_ms := time.since(t_split).milliseconds()

	// Stage 2: Write declaration header and build/reuse PCH (on clang).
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
	pch_sig_file := os.join_path(pch_dir, '${pch_base}.sig')
	mut pch_deps_sig := ''
	mut pch_hit := false
	if is_clang {
		if os.is_file(pch_path) && os.is_file(pch_dep) && os.is_file(pch_sig_file) {
			saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
			cur := compute_deps_sig(pch_dep) or { '' }
			if saved != '' && saved == cur {
				pch_deps_sig = cur
				pch_hit = true
			}
		}
		if !pch_hit {
			pch_tmp := '${pch_path}.tmp.${os.getpid()}'
			dep_tmp := '${pch_dep}.tmp.${os.getpid()}'
			mut pch_args := parsed.compile_flags.clone()
			pch_args << ['-MD', '-MF', dep_tmp, '-x', 'c-header', hdr_path, '-o', pch_tmp]
			rc, out := run_exec(cc_path, pch_args)
			if rc != 0 {
				os.rm(pch_tmp) or {
					eprintln('[prod_pcc] WARN: rm ${pch_tmp} failed: ${err}')
				}
				os.rm(dep_tmp) or {
					eprintln('[prod_pcc] WARN: rm ${dep_tmp} failed: ${err}')
				}
				eprintln('FAIL [prod-pcc] PCH build:\n${out}')
				exit(1)
			}
			os.mv(dep_tmp, pch_dep) or {
				eprintln('[prod_pcc] WARN: mv ${dep_tmp} -> ${pch_dep} failed: ${err}')
				os.rm(dep_tmp) or {
					eprintln('[prod_pcc] WARN: rm ${dep_tmp} failed: ${err}')
				}
				os.rm(pch_tmp) or {
					eprintln('[prod_pcc] WARN: rm ${pch_tmp} failed: ${err}')
				}
				exit(1)
			}
			os.mv(pch_tmp, pch_path) or {
				os.rm(pch_tmp) or {
					eprintln('[prod_pcc] WARN: rm ${pch_tmp} failed: ${err}')
				}
				eprintln('prod-pcc: mv pch: ${err}')
				exit(1)
			}
			pch_deps_sig = compute_deps_sig(pch_dep) or { hdr_hash }
			atomic_write_file(pch_sig_file, pch_deps_sig) or {
				eprintln('WARN [prod-pcc] write ${pch_sig_file}: ${err}')
			}
		}
	} else {
		if os.is_file(pch_dep) && os.is_file(pch_sig_file) {
			saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
			cur := compute_deps_sig(pch_dep) or { '' }
			if saved != '' && saved == cur {
				pch_deps_sig = cur
				pch_hit = true
			}
		}
		if !pch_hit {
			dep_tmp := '${pch_dep}.tmp.${os.getpid()}'
			mut dep_args := parsed.compile_flags.clone()
			dep_args << ['-M', '-MF', dep_tmp, '-x', 'c-header', hdr_path]
			rc, _ := run_exec(cc_path, dep_args)
			if rc == 0 && os.is_file(dep_tmp) {
				os.mv(dep_tmp, pch_dep) or {
					eprintln('WARN [prod-pcc] mv ${dep_tmp} -> ${pch_dep}: ${err}')
				}
				pch_deps_sig = compute_deps_sig(pch_dep) or { hdr_hash }
				atomic_write_file(pch_sig_file, pch_deps_sig) or {
					eprintln('WARN [prod-pcc] write ${pch_sig_file}: ${err}')
				}
			} else {
				if os.is_file(dep_tmp) {
					os.rm(dep_tmp) or { eprintln('WARN [prod-pcc] rm ${dep_tmp}: ${err}') }
				}
				pch_deps_sig = hdr_hash
			}
		}
	}
	pch_key := sha256.hexhash('${pch_base}\x00${pch_deps_sig}')
	pch_ms := time.since(t_pch).milliseconds()

	// Stage 3: Prepare compile tasks for unit_0, hashed chunks, and support C files.
	t_cc := time.now()
	mut tasks := []CompileTask{}
	mut link_objs := []string{}
	mut unit_hits := 0
	mut unit_misses := 0
	mut support_hits := 0
	mut support_misses := 0
	pid := os.getpid()

	// unit_0 (owner prefix with all globals & static literals)
	u0_hash := sha256.hexhash('${flags_sig}\x00${pch_deps_sig}\x00${clean_prefix}')
	u0_obj := os.join_path(units_dir, 'u0_${u0_hash}.o')
	link_objs << u0_obj
	if os.is_file(u0_obj) {
		unit_hits++
	} else {
		unit_misses++
		u0_src := os.join_path(cfg.cproj_dir, 'unit_0.c')
		os.write_file(u0_src, clean_prefix) or {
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
		args << parsed.compile_flags
		args << ['-c', u0_src, '-o', u0_tmp]
		tasks << CompileTask{
			label:     'unit_0.c'
			cmd:       cmd
			args:      args
			tmp_obj:   u0_tmp
			final_obj: u0_obj
		}
	}

	// Standalone read-only embed blobs extracted out of PCH and unit_0.
	if embeds_src.len > 0 {
		emb_hash := sha256.hexhash('${flags_sig}\x00${embeds_src}')
		emb_obj := os.join_path(units_dir, 'emb_${emb_hash}.o')
		link_objs << emb_obj
		if os.is_file(emb_obj) {
			unit_hits++
		} else {
			unit_misses++
			emb_src := os.join_path(cfg.cproj_dir, 'embeds.c')
			os.write_file(emb_src, embeds_src) or {
				eprintln('prod-pcc: write ${emb_src}: ${err}')
				exit(1)
			}
			emb_tmp := '${emb_obj}.tmp.${pid}'
			mut args := parsed.compile_flags.clone()
			args << ['-O0', '-c', emb_src, '-o', emb_tmp]
			tasks << CompileTask{
				label:     'embeds.c'
				cmd:       cc_path
				args:      args
				tmp_obj:   emb_tmp
				final_obj: emb_obj
			}
		}
	}

	// Hashed function chunks (parallelized hash + write when chunks >= 4)
	cproj_dir := cfg.cproj_dir
	mut chunk_keys := []string{len: chunks.len}
	mut chunk_miss := []bool{len: chunks.len}
	if chunks.len >= 4 && cfg.jobs > 1 {
		pw := if cfg.jobs < chunks.len { cfg.jobs } else { chunks.len }
		span := (chunks.len + pw - 1) / pw
		mut pthreads := []thread !{}
		for wt := 0; wt < pw; wt++ {
			lo := wt * span
			if lo >= chunks.len {
				break
			}
			hi := if lo + span < chunks.len { lo + span } else { chunks.len }
			pthreads << spawn fn [chunks, pch_key, units_dir, cproj_dir, lo, hi] (mut chunk_keys []string, mut chunk_miss []bool) ! {
				for k := lo; k < hi; k++ {
					ckey := sha256.hexhash('${pch_key}\x00${chunks[k]}')
					cobj := os.join_path(units_dir, 'c_${ckey}.o')
					chunk_keys[k] = ckey
					if !os.is_file(cobj) {
						chunk_miss[k] = true
						csrc := os.join_path(cproj_dir, 'unit_${k + 1}.c')
						os.write_file(csrc, chunks[k])!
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
		for k, chunk in chunks {
			ckey := sha256.hexhash('${pch_key}\x00${chunk}')
			cobj := os.join_path(units_dir, 'c_${ckey}.o')
			chunk_keys[k] = ckey
			if !os.is_file(cobj) {
				chunk_miss[k] = true
				csrc := os.join_path(cfg.cproj_dir, 'unit_${k + 1}.c')
				os.write_file(csrc, chunk) or {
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
		csrc := os.join_path(cfg.cproj_dir, 'unit_${k + 1}.c')
		ctmp := '${cobj}.tmp.${pid}_${k}'
		mut args := parsed.compile_flags.clone()
		if is_clang {
			args << ['-include-pch', pch_path, '-c', csrc, '-o', ctmp]
		} else {
			args << ['-include', hdr_path, '-c', csrc, '-o', ctmp]
		}
		tasks << CompileTask{
			label:     'unit_${k + 1}.c'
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
			cur := compute_deps_sig(sdep) or { '' }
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

	run_compile_pool(tasks, cfg.jobs) or { exit(1) }
	// TOCTOU double-fingerprint guard: reject build if compiler/toolchain mutated mid-compile.
	cc_sig_after := component_compiler_signature(cc_path)
	if cc_sig_after != cc_sig {
		eprintln('FAIL [prod-pcc] compiler toolchain changed during build (TOCTOU guard)')
		exit(1)
	}
	cc_ms := time.since(t_cc).milliseconds()

	// Stage 4: Link atomically using response file.
	t_link := time.now()
	rsp_path := os.join_path(cfg.cproj_dir, 'link_objs.rsp')
	os.write_file(rsp_path, link_objs.join('\n') + '\n') or {
		eprintln('prod-pcc: write ${rsp_path}: ${err}')
		exit(1)
	}
	out_dir := os.dir(cfg.out_path)
	if out_dir != '' {
		os.mkdir_all(out_dir) or {
			eprintln('prod-pcc: mkdir ${out_dir}: ${err}')
			exit(1)
		}
	}
	out_tmp := '${cfg.out_path}.tmp.${pid}'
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
	os.mv(out_tmp, cfg.out_path) or {
		os.rm(out_tmp) or { eprintln('WARN [prod-pcc] rm ${out_tmp}: ${err}') }
		eprintln('prod-pcc: mv ${out_tmp} -> ${cfg.out_path}: ${err}')
		exit(1)
	}
	fsync_dir_pcc(out_dir) or {
		eprintln('prod-pcc: dir fsync ${out_dir}: ${err}')
		exit(1)
	}
	link_ms := time.since(t_link).milliseconds()
	total_ms := time.since(t_total).milliseconds()
	if cfg.timings {
		println('[prod-pcc] split=${split_ms}ms pch=${pch_ms}ms(hit=${pch_hit}) cc=${cc_ms}ms(units=${unit_hits}hit/${unit_misses}miss support=${support_hits}hit/${support_misses}miss) link=${link_ms}ms total=${total_ms}ms')
	}
}
