// Scope: Cohesive durability, locking, process-group cleanup, persistent
// .v3cache/stat_index.tsv caching (2s racily-clean guard), zero-test guard,
// and *_test.v cross-import validation helpers for es_test_runner.
module main

import crypto.sha256
import os
import strings
import time

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

const stat_index_guard_ns = i64(2_000_000_000)

fn C.flock(fd i32, operation i32) i32
fn C.fsync(fd i32) i32
fn C.kill(pid i32, sig i32) i32
fn C.pipe(fds &i32) i32
fn C.fork() i32
fn C.setpgid(pid i32, pgid i32) i32
fn C.dup2(oldfd i32, newfd i32) i32
fn C.chdir(path &char) i32
fn C.execve(pathname &char, argv &&char, envp &&char) i32
fn C._exit(status i32)
fn C.waitpid(pid i32, status &i32, options i32) i32
fn C.fcntl(fd i32, cmd i32, arg i32) i32
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.write(fd i32, buf voidptr, count u64) i64

struct StatIndexEntry {
pub:
	canon_path string
	stat_sig   string
	sha256     string
}

// settled_stat_sig_2s returns dev:inode:size:mtime_ns:ctime_ns only when both
// mtime and ctime are strictly older than now_ns - 2s. Files modified within
// the 2-second racily-clean window return '' forcing content re-hash.
fn settled_stat_sig_2s(path string, now_ns i64) string {
	mut st := C.stat{}
	if C.lstat(&char(path.str), &st) != 0 {
		return ''
	}
	mt_ns := i64(st.st_mtim.tv_sec) * 1_000_000_000 + i64(st.st_mtim.tv_nsec)
	ct_ns := i64(st.st_ctim.tv_sec) * 1_000_000_000 + i64(st.st_ctim.tv_nsec)
	if now_ns - mt_ns <= stat_index_guard_ns || now_ns - ct_ns <= stat_index_guard_ns {
		return ''
	}
	return '${st.st_dev}:${st.st_ino}:${st.st_size}:${mt_ns}:${ct_ns}'
}

fn fsync_dir_path(dir string) ! {
	fd := C.open(&char(dir.str), C.O_RDONLY | C.O_CLOEXEC)
	if fd < 0 {
		return error('open dir for fsync failed: ${dir}')
	}
	rc := C.fsync(fd)
	C.close(fd)
	if rc != 0 {
		return error('fsync dir failed: ${dir}')
	}
}

// atomic_write_durable creates a unique temp file via mkstemp, writes all bytes,
// calls fsync on the file, atomically renames over path, and fsyncs the parent dir.
fn atomic_write_durable(path string, content string) ! {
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
		if n <= 0 {
			C.close(fd)
			os.rm(tmp) or { eprintln('[test_runner] WARN: rm ${tmp} failed: ${err}') }
			return error('write failed for ${tmp}')
		}
		off += int(n)
	}
	if C.fsync(fd) != 0 {
		C.close(fd)
		os.rm(tmp) or { eprintln('[test_runner] WARN: rm ${tmp} failed: ${err}') }
		return error('fsync failed for ${tmp}')
	}
	C.close(fd)
	os.mv(tmp, path) or {
		os.rm(tmp) or { eprintln('[test_runner] WARN: rm ${tmp} failed: ${err}') }
		return err
	}
	if dir.len > 0 {
		fsync_dir_path(dir)!
	}
}

// with_file_lock acquires an exclusive advisory flock(LOCK_EX) around action.
fn with_file_lock(lock_path string, action fn () !) ! {
	with_flock_mode(lock_path, C.LOCK_EX, action)!
}

// with_shared_file_lock acquires a shared advisory flock(LOCK_SH) around action.
fn with_shared_file_lock(lock_path string, action fn () !) ! {
	with_flock_mode(lock_path, C.LOCK_SH, action)!
}

fn with_flock_mode(lock_path string, mode int, action fn () !) ! {
	dir := os.dir(lock_path)
	if dir.len > 0 {
		os.mkdir_all(dir)!
	}
	mut f := os.open_append(lock_path)!
	defer {
		C.flock(f.fd, C.LOCK_UN)
		f.close()
	}
	if C.flock(f.fd, mode) != 0 {
		return error('flock failed (mode=${mode}) for ${lock_path}')
	}
	action()!
}

fn load_stat_index(repo string) map[string]StatIndexEntry {
	mut out := map[string]StatIndexEntry{}
	idx_path := os.join_path(repo, '.v3cache', 'stat_index.tsv')
	lines := os.read_lines(idx_path) or { return out }
	for ln in lines {
		parts := ln.split('\t')
		if parts.len < 4 || parts[0] != 'S1' {
			continue
		}
		if parts[3].len != 64 {
			continue
		}
		out[parts[1]] = StatIndexEntry{
			canon_path: parts[1]
			stat_sig:   parts[2]
			sha256:     parts[3]
		}
	}
	return out
}

fn write_stat_index_unlocked(idx_path string, entries map[string]StatIndexEntry) ! {
	mut keys := entries.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 128)
	for k in keys {
		e := entries[k]
		if e.stat_sig.len == 0 || e.sha256.len != 64 {
			continue
		}
		sb.write_string('S1\t${e.canon_path}\t${e.stat_sig}\t${e.sha256}\n')
	}
	atomic_write_durable(idx_path, sb.str())!
}

// lookup_or_hash_with_stat_index returns the SHA-256 of abs_path, reusing the
// cached entry only when the 2s-settled stat_sig matches verbatim.
fn lookup_or_hash_with_stat_index(abs_path string, now_ns i64, cached map[string]StatIndexEntry) !(string, StatIndexEntry, bool) {
	canon := os.real_path(abs_path)
	sig := settled_stat_sig_2s(canon, now_ns)
	if sig.len > 0 {
		if prev := cached[canon] {
			if prev.stat_sig == sig && prev.sha256.len == 64 {
				return prev.sha256, prev, true
			}
		}
	}
	data := os.read_bytes(canon)!
	dig := sha256.sum(data).hex()
	return dig, StatIndexEntry{
		canon_path: canon
		stat_sig:   sig
		sha256:     dig
	}, false
}

// hash_entry_with_stat_index uses the persistent 2s-settled stat index to skip
// re-reading unchanged non-source assets (HTML/JS/JSON/vector blobs), and still
// extracts import/dependency metadata for .v/.c/.h/.cu/.cuh sources.
fn hash_entry_with_stat_index(repo string, rel string, now_ns i64, cached map[string]StatIndexEntry) !(FileHashEntry, StatIndexEntry, bool) {
	abs_path := os.join_path(repo, rel)
	is_src := rel.ends_with('.v') || rel.ends_with('.c') || rel.ends_with('.h')
		|| rel.ends_with('.cu') || rel.ends_with('.cuh')
	if !is_src {
		dig, se, hit := lookup_or_hash_with_stat_index(abs_path, now_ns, cached)!
		return FileHashEntry{
			rel:  rel
			hash: dig
		}, se, hit
	}
	h, imps, eg, dm := hash_file_with_meta(abs_path)!
	return FileHashEntry{
		rel:           rel
		hash:          h
		imports:       imps
		exclusive_gpu: eg
		dep_meta:      dm
	}, StatIndexEntry{}, true
}

fn persist_stat_index_updates(repo string, updates []StatIndexEntry) {
	if updates.len == 0 {
		return
	}
	mut upd_map := map[string]StatIndexEntry{}
	for u in updates {
		if u.stat_sig.len > 0 && u.sha256.len == 64 {
			upd_map[u.canon_path] = u
		}
	}
	if upd_map.len == 0 {
		return
	}
	cache_dir := os.join_path(repo, '.v3cache')
	lock_path := os.join_path(cache_dir, 'stat_index.lock')
	idx_path := os.join_path(cache_dir, 'stat_index.tsv')
	with_file_lock(lock_path, fn [repo, idx_path, upd_map] () ! {
		mut merged := load_stat_index(repo)
		for k, v in upd_map {
			merged[k] = v
		}
		write_stat_index_unlocked(idx_path, merged)!
	}) or { eprintln('[test_runner] WARN: persist_stat_index_updates failed: ${err}') }
}

fn current_unix_ns() i64 {
	return time.now().unix_nano()
}

// run_proc_capture_pgroup spawns exe in its own POSIX process group (PGID == pid)
// with merged stdout+stderr capture so abort_fn kills the entire process tree.
fn run_proc_capture_pgroup(exe string, args []string, work_dir string, env_map map[string]string, abort_fn fn () bool) (int, string) {
	abs_exe := if exe.contains('/') {
		exe
	} else {
		os.find_abs_path_of_executable(exe) or { return -1, 'executable not found: ${exe}' }
	}
	mut pipe_fds := [2]i32{}
	if C.pipe(&pipe_fds[0]) != 0 {
		return -1, 'pipe() failed'
	}
	mut argv_strs := []string{cap: args.len + 1}
	argv_strs << abs_exe
	argv_strs << args
	mut argv := []&char{cap: argv_strs.len + 1}
	for s in argv_strs {
		argv << &char(s.str)
	}
	argv << unsafe { &char(nil) }
	mut env_strs := []string{cap: env_map.len}
	for k, v in env_map {
		env_strs << '${k}=${v}'
	}
	mut envp := []&char{cap: env_strs.len + 1}
	for s in env_strs {
		envp << &char(s.str)
	}
	envp << unsafe { &char(nil) }

	pid := C.fork()
	if pid < 0 {
		C.close(pipe_fds[0])
		C.close(pipe_fds[1])
		return -1, 'fork() failed'
	}
	if pid == 0 {
		C.setpgid(0, 0)
		C.close(pipe_fds[0])
		C.dup2(pipe_fds[1], 1)
		C.dup2(pipe_fds[1], 2)
		C.close(pipe_fds[1])
		devnull := C.open(&char('/dev/null'.str), C.O_RDONLY)
		if devnull >= 0 {
			C.dup2(devnull, 0)
			C.close(devnull)
		}
		if work_dir.len > 0 {
			C.chdir(&char(work_dir.str))
		}
		C.execve(&char(abs_exe.str), &argv[0], &envp[0])
		C._exit(127)
	}
	// Race-free parent-side setpgid matching child's setpgid(0, 0).
	C.setpgid(pid, pid)
	C.close(pipe_fds[1])
	fl := C.fcntl(pipe_fds[0], C.F_GETFL, 0)
	if fl >= 0 {
		C.fcntl(pipe_fds[0], C.F_SETFL, fl | C.O_NONBLOCK)
	}

	mut sb := strings.new_builder(256)
	mut buf := [4096]u8{}
	mut status := i32(0)
	mut exited := false
	abort_sw := time.new_stopwatch()
	mut last_abort_ms := i64(0)
	for {
		mut got_data := false
		for {
			n := C.read(pipe_fds[0], &buf[0], u64(buf.len))
			if n > 0 {
				sb.write_string(unsafe { tos(&buf[0], int(n)) })
				got_data = true
			} else {
				break
			}
		}
		if !exited {
			w := C.waitpid(pid, &status, C.WNOHANG)
			if w == pid {
				exited = true
			}
		}
		if exited && !got_data {
			break
		}
		if !exited {
			now_ms := abort_sw.elapsed().milliseconds()
			if now_ms - last_abort_ms >= 20 {
				last_abort_ms = now_ms
				if abort_fn() {
					kill_process_group(pid)
					C.waitpid(pid, &status, 0)
					C.close(pipe_fds[0])
					return -9, 'aborted'
				}
			}
			if !got_data {
				time.sleep(1 * time.millisecond)
			}
		}
	}
	C.close(pipe_fds[0])
	rc := if (status & 0x7f) == 0 {
		(status >> 8) & 0xff
	} else {
		-(status & 0x7f)
	}
	return rc, sb.str()
}

// kill_process_group terminates the child process group (-pid) with SIGTERM,
// waits up to 200ms for group exit without reaping the leader (leaving waitpid
// strictly to the caller), and escalates to SIGKILL if any group member remains.
fn kill_process_group(pid int) {
	if pid <= 1 {
		return
	}
	target := if C.kill(-pid, 15) == 0 { -pid } else { pid }
	for _ in 0 .. 20 {
		if C.kill(i32(target), 0) != 0 {
			return
		}
		time.sleep(10 * time.millisecond)
	}
	if C.kill(i32(target), 9) != 0 && target != pid {
		C.kill(i32(pid), 9)
	}
}

// apply_hermetic_cpu_env isolates non-GPU test runs from ambient CUDA devices,
// local timezones, and unbounded OpenMP thread oversubscription.
fn apply_hermetic_cpu_env(mut env map[string]string) {
	env['CUDA_VISIBLE_DEVICES'] = ''
	env['ESV_DISABLE_NVML'] = '1'
	env['TZ'] = 'UTC'
	env['OMP_NUM_THREADS'] = '1'
}

// shared_vtmp_dir returns a persistent per-mode VTMP directory inside vcache so
// V 0.5.3 reuses compiled v3_thirdparty_objs across bundles instead of rebuilding
// them on every compile job.
fn shared_vtmp_dir(vcache string, mode string, fallback string) string {
	if vcache.len == 0 {
		return fallback
	}
	dir := os.join_path(vcache, 'vtmp_${mode}')
	if os.is_dir(dir) {
		return dir
	}
	os.mkdir_all(dir) or {
		eprintln('[test_runner] WARN: mkdir_all(${dir}) failed: ${err}')
		return fallback
	}
	return dir
}

// assert_nonzero_tests_ran fails closed whenever zero tests were executed for a
// non-empty or empty discovery request (never report green on 0 tests).
fn assert_nonzero_tests_ran(expected int, ran int) ! {
	if expected <= 0 || ran <= 0 {
		return error('zero-test guard triggered: expected=${expected} ran=${ran}')
	}
}

// check_test_cross_imports forbids *_test.v files from importing other test modules
// or *_test.v pseudo-packages.
fn check_test_cross_imports(test_files []string, file_imports map[string][]string) ! {
	for tf in test_files {
		imps := file_imports[tf] or { continue }
		for imp in imps {
			parts := imp.split('.')
			if parts.len == 0 {
				continue
			}
			last := parts[parts.len - 1]
			if last.ends_with('_test') || last.ends_with('_gpu_test') {
				return error('forbidden *_test.v cross-import in ${tf}: import ${imp}')
			}
		}
	}
}
