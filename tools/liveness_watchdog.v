// Out-of-process stdin-heartbeat liveness watchdog with monotonic deadlines,
// disk-progress deferral, and process-group SIGTERM -> kill_grace_ms -> SIGKILL.
module main

import os
import time

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

struct C.pollfd {
mut:
	fd      i32
	events  i16
	revents i16
}

fn C.poll(fds &C.pollfd, nfds u64, timeout i32) i32
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.write(fd i32, buf voidptr, count u64) i64
fn C.pipe(fds &i32) i32
fn C.fork() i32
fn C.setpgid(pid i32, pgid i32) i32
fn C.kill(pid i32, sig i32) i32
fn C.waitpid(pid i32, status &i32, options i32) i32
fn C.fcntl(fd i32, cmd i32, arg i32) i32
fn C.signal(signum i32, handler voidptr) voidptr
fn C.close(fd i32) i32
fn C._exit(status i32)

const watchdog_s_ifmt = u32(0o170000)
const watchdog_s_ifreg = u32(0o100000)
const watchdog_pollin = i16(1)
const watchdog_pollhup = i16(16)
const watchdog_pollerr = i16(8)

struct WatchdogConfig {
	target_pid        int
	timeout_ms        i64 = 5000
	progress_path     string
	progress_grace_ms i64 = 5000
	kill_grace_ms     i64 = 200
	poll_ms           int = 50
	heartbeat_token   string
}

struct ProgressSnapshot {
	total_bytes  u64
	max_mtime_ns i64
}

fn wait_ms(ms i64) {
	if ms <= 0 {
		return
	}
	mut rem := ms
	for rem > 0 {
		step := if rem > 50 { i32(50) } else { i32(rem) }
		_ = C.poll(unsafe { nil }, 0, step)
		rem -= i64(step)
	}
}

fn parse_i64_pos(raw string) !i64 {
	if raw.len == 0 {
		return error('empty integer')
	}
	mut val := i64(0)
	for b in raw.bytes() {
		if b < `0` || b > `9` {
			return error('invalid integer "${raw}"')
		}
		if val > (i64(0x7fffffffffffffff) - i64(b - `0`)) / 10 {
			return error('integer overflow "${raw}"')
		}
		val = val * 10 + i64(b - `0`)
	}
	if val <= 0 {
		return error('expected positive integer, got "${raw}"')
	}
	return val
}

fn stat_progress(path string) ProgressSnapshot {
	if path.len == 0 {
		return ProgressSnapshot{}
	}
	mut st := C.stat{}
	if unsafe { C.stat(&char(path.str), &st) } != 0 {
		return ProgressSnapshot{}
	}
	mode := u32(st.st_mode) & watchdog_s_ifmt
	if mode == watchdog_s_ifreg {
		sz := if st.st_size > 0 { u64(st.st_size) } else { u64(0) }
		mt := i64(st.st_mtime) * 1_000_000_000
		return ProgressSnapshot{
			total_bytes:  sz
			max_mtime_ns: mt
		}
	}
	if !os.is_dir(path) {
		return ProgressSnapshot{}
	}
	entries := os.ls(path) or { return ProgressSnapshot{} }
	mut total := u64(0)
	mut max_mt := i64(0)
	mut scanned := 0
	for name in entries {
		if scanned >= 4096 {
			break
		}
		scanned++
		full := os.join_path(path, name)
		mut fst := C.stat{}
		if unsafe { C.stat(&char(full.str), &fst) } != 0 {
			continue
		}
		if (u32(fst.st_mode) & watchdog_s_ifmt) != watchdog_s_ifreg {
			continue
		}
		if fst.st_size > 0 {
			total += u64(fst.st_size)
		}
		mt := i64(fst.st_mtime) * 1_000_000_000
		if mt > max_mt {
			max_mt = mt
		}
	}
	return ProgressSnapshot{
		total_bytes:  total
		max_mtime_ns: max_mt
	}
}

fn is_pid_alive(pid int) bool {
	if pid <= 0 {
		return false
	}
	if C.kill(pid, 0) == 0 {
		return true
	}
	return C.errno == C.EPERM
}

fn terminate_process_group(target_pid int, kill_grace_ms i64) {
	if target_pid <= 1 {
		eprintln('[watchdog] ERROR: refusing to signal invalid target_pid=${target_pid}')
		return
	}
	pgid_rc := C.kill(-target_pid, C.SIGTERM)
	if pgid_rc != 0 && C.errno != C.ESRCH {
		eprintln('[watchdog] WARN: SIGTERM(-${target_pid}) failed errno=${C.errno}')
	}
	if pgid_rc != 0 && C.errno == C.ESRCH {
		_ = C.kill(target_pid, C.SIGTERM)
	}
	grace := if kill_grace_ms > 0 { kill_grace_ms } else { i64(200) }
	t0 := time.sys_mono_now()
	for {
		if !is_pid_alive(target_pid) {
			return
		}
		elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
		if elapsed_ms >= grace {
			break
		}
		step := if grace - elapsed_ms > 20 { i64(20) } else { grace - elapsed_ms }
		wait_ms(step)
	}
	kill_rc := C.kill(-target_pid, C.SIGKILL)
	if kill_rc != 0 && C.errno == C.ESRCH {
		_ = C.kill(target_pid, C.SIGKILL)
	} else if kill_rc != 0 {
		eprintln('[watchdog] WARN: SIGKILL(-${target_pid}) failed errno=${C.errno}')
	}
}

fn run_watchdog_fd(cfg WatchdogConfig, hb_fd int) int {
	if cfg.target_pid <= 1 {
		eprintln('[watchdog] ERROR: target_pid must be > 1')
		return 2
	}
	flags := C.fcntl(i32(hb_fd), C.F_GETFL, 0)
	if flags >= 0 {
		_ = C.fcntl(i32(hb_fd), C.F_SETFL, flags | C.O_NONBLOCK)
	}
	mut last_hb_ns := time.sys_mono_now()
	mut prev_prog := stat_progress(cfg.progress_path)
	mut last_prog_ns := last_hb_ns
	mut deferred_logged := false
	mut line_buf := ''
	mut read_buf := []u8{len: 1024}
	mut eof_seen := false
	poll_ms := if cfg.poll_ms > 0 && cfg.poll_ms <= 500 { cfg.poll_ms } else { 50 }

	for {
		if !eof_seen {
			mut pfd := C.pollfd{
				fd:     i32(hb_fd)
				events: watchdog_pollin
			}
			prc := C.poll(&pfd, 1, i32(poll_ms))
			if prc > 0 && ((pfd.revents & watchdog_pollin) != 0 || (pfd.revents & watchdog_pollhup) != 0
				|| (pfd.revents & watchdog_pollerr) != 0) {
				for {
					n := C.read(i32(hb_fd), read_buf.data, u64(read_buf.len))
					if n > 0 {
						line_buf += read_buf[..int(n)].bytestr()
						for {
							nl := line_buf.index('\n') or { break }
							line := line_buf[..nl].trim_space()
							line_buf = line_buf[nl + 1..]
							if line == 'DONE' || line == 'QUIT' {
								return 0
							}
							if line.len > 0 && (cfg.heartbeat_token.len == 0
								|| line.starts_with(cfg.heartbeat_token)) {
								last_hb_ns = time.sys_mono_now()
								deferred_logged = false
							}
						}
						if line_buf.len > 4096 {
							line_buf = line_buf[line_buf.len - 1024..]
						}
					} else if n == 0 {
						eof_seen = true
						break
					} else {
						if C.errno == C.EAGAIN || C.errno == C.EWOULDBLOCK || C.errno == C.EINTR {
							break
						}
						eof_seen = true
						break
					}
				}
			}
		} else {
			wait_ms(i64(poll_ms))
		}
		if !is_pid_alive(cfg.target_pid) {
			return 0
		}
		if eof_seen && line_buf.trim_space() == 'DONE' {
			return 0
		}
		now_ns := time.sys_mono_now()
		if cfg.progress_path.len > 0 {
			cur_prog := stat_progress(cfg.progress_path)
			if cur_prog.total_bytes > prev_prog.total_bytes
				|| cur_prog.max_mtime_ns > prev_prog.max_mtime_ns {
				prev_prog = cur_prog
				last_prog_ns = now_ns
			}
		}
		hb_elapsed_ms := (now_ns - last_hb_ns) / 1_000_000
		if hb_elapsed_ms >= cfg.timeout_ms {
			prog_elapsed_ms := (now_ns - last_prog_ns) / 1_000_000
			if cfg.progress_path.len > 0 && last_prog_ns > last_hb_ns
				&& prog_elapsed_ms < cfg.progress_grace_ms {
				if !deferred_logged {
					eprintln('[watchdog] defer_disk_progress pid=${cfg.target_pid} hb_elapsed_ms=${hb_elapsed_ms} prog_elapsed_ms=${prog_elapsed_ms}')
					deferred_logged = true
				}
				continue
			}
			eprintln('[watchdog] stalled pid=${cfg.target_pid} hb_elapsed_ms=${hb_elapsed_ms}; terminating process group')
			terminate_process_group(cfg.target_pid, cfg.kill_grace_ms)
			return 124
		}
	}
	return 0
}

fn spawn_pgroup_sleeper(ignore_sigterm bool, with_grandchild bool) int {
	pid := C.fork()
	if pid == 0 {
		_ = C.setpgid(0, 0)
		if ignore_sigterm {
			C.signal(C.SIGTERM, voidptr(u64(1))) // SIG_IGN
		}
		if with_grandchild {
			gcpid := C.fork()
			if gcpid == 0 {
				if ignore_sigterm {
					C.signal(C.SIGTERM, voidptr(u64(1)))
				}
				for {
					_ = C.poll(unsafe { nil }, 0, 500)
				}
				C._exit(0)
			}
		}
		for {
			_ = C.poll(unsafe { nil }, 0, 500)
		}
		C._exit(0)
	}
	if pid > 0 {
		_ = C.setpgid(pid, pid)
	}
	return pid
}

fn spawn_watchdog_child(cfg WatchdogConfig) (int, int) {
	mut fds := [2]i32{}
	if C.pipe(&fds[0]) != 0 {
		return -1, -1
	}
	wpid := C.fork()
	if wpid == 0 {
		_ = C.close(fds[1])
		rc := run_watchdog_fd(cfg, int(fds[0]))
		_ = C.close(fds[0])
		C._exit(i32(rc))
	}
	_ = C.close(fds[0])
	return int(wpid), int(fds[1])
}

fn write_all_fd(fd int, s string) {
	_ = C.write(i32(fd), s.str, u64(s.len))
}

fn run_self_test() int {
	tmp_dir := os.join_path(os.temp_dir(), 'es_liveness_wd_selftest_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or {
		eprintln('[watchdog] selftest mkdir failed: ${err}')
		return 2
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Case 1: healthy heartbeat passes and exits 0.
	c1 := spawn_pgroup_sleeper(false, false)
	if c1 <= 0 {
		return 2
	}
	w1, w1_fd := spawn_watchdog_child(WatchdogConfig{
		target_pid: c1
		timeout_ms: 250
		poll_ms:    25
	})
	for _ in 0 .. 5 {
		write_all_fd(w1_fd, 'hb\n')
		wait_ms(40)
	}
	write_all_fd(w1_fd, 'DONE\n')
	_ = C.close(i32(w1_fd))
	mut st1 := i32(0)
	_ = C.waitpid(i32(w1), &st1, 0)
	rc1 := (st1 >> 8) & 0xff
	c1_alive := is_pid_alive(c1)
	_ = C.kill(i32(-c1), C.SIGKILL)
	_ = C.waitpid(i32(c1), &st1, 0)
	if rc1 != 0 || !c1_alive {
		eprintln('[watchdog] FAIL case1 healthy_hb rc=${rc1} alive=${c1_alive}')
		return 1
	}
	println('[watchdog] PASS case1 healthy_heartbeat')

	// Case 2: stalled heartbeat WITH disk progress defers kill, then kills after progress stops.
	prog_file := os.join_path(tmp_dir, 'progress.bin')
	os.write_file(prog_file, '0') or { return 2 }
	c2 := spawn_pgroup_sleeper(false, false)
	w2, w2_fd := spawn_watchdog_child(WatchdogConfig{
		target_pid:        c2
		timeout_ms:        160
		progress_path:     prog_file
		progress_grace_ms: 220
		kill_grace_ms:     100
		poll_ms:           20
	})
	wait_ms(100)
	os.write_file(prog_file, '0123456789') or { return 2 }
	wait_ms(120) // 220ms elapsed (>160ms timeout), but disk progress advanced 120ms ago (<220ms grace).
	mut st2_mid := i32(0)
	reaped_mid := C.waitpid(i32(c2), &st2_mid, C.WNOHANG)
	alive_during_progress := reaped_mid == 0 && is_pid_alive(c2)
	os.write_file(prog_file, '0123456789abcdefghij') or { return 2 }
	wait_ms(100)
	alive_during_progress2 := is_pid_alive(c2)
	// Stop disk progress and wait for watchdog to terminate c2.
	mut st2 := i32(0)
	_ = C.waitpid(i32(w2), &st2, 0)
	_ = C.close(i32(w2_fd))
	rc2 := (st2 >> 8) & 0xff
	wait_ms(30)
	_ = C.waitpid(i32(c2), &st2, C.WNOHANG)
	c2_dead := !is_pid_alive(c2)
	if !alive_during_progress || !alive_during_progress2 || rc2 != 124 || !c2_dead {
		eprintln('[watchdog] FAIL case2 progress_defer mid1=${alive_during_progress} mid2=${alive_during_progress2} rc=${rc2} dead=${c2_dead}')
		_ = C.kill(i32(-c2), C.SIGKILL)
		_ = C.waitpid(i32(c2), &st2, 0)
		return 1
	}
	println('[watchdog] PASS case2 stalled_with_disk_progress_deferral')

	// Case 3: stalled heartbeat WITHOUT progress terminates SIGTERM-ignoring process group via SIGKILL.
	c3 := spawn_pgroup_sleeper(true, true)
	w3, w3_fd := spawn_watchdog_child(WatchdogConfig{
		target_pid:    c3
		timeout_ms:    120
		kill_grace_ms: 200
		poll_ms:       20
	})
	t0 := time.sys_mono_now()
	mut st3 := i32(0)
	_ = C.waitpid(i32(w3), &st3, 0)
	_ = C.close(i32(w3_fd))
	elapsed3_ms := (time.sys_mono_now() - t0) / 1_000_000
	rc3 := (st3 >> 8) & 0xff
	// Reap leader and poll briefly for PID 1 to reap any killed grandchild in -c3.
	mut pg_gone := false
	for _ in 0 .. 20 {
		_ = C.waitpid(i32(c3), &st3, C.WNOHANG)
		if C.kill(i32(-c3), 0) != 0 && C.errno == C.ESRCH {
			pg_gone = true
			break
		}
		wait_ms(15)
	}
	if rc3 != 124 || !pg_gone || elapsed3_ms < 250 {
		eprintln('[watchdog] FAIL case3 kill_pgroup rc=${rc3} pg_gone=${pg_gone} elapsed_ms=${elapsed3_ms}')
		_ = C.kill(i32(-c3), C.SIGKILL)
		_ = C.waitpid(i32(c3), &st3, 0)
		return 1
	}
	println('[watchdog] PASS case3 stalled_sigterm_to_sigkill_pgroup elapsed_ms=${elapsed3_ms}')
	println('LIVENESS_WATCHDOG_SELFTEST PASS 3/3')
	return 0
}

fn usage() {
	eprintln('usage: es-liveness-watchdog (--self-test | --target-pid PID [--timeout-ms MS] [--progress-path PATH] [--progress-grace-ms MS] [--kill-grace-ms MS] [--poll-ms MS] [--heartbeat-token STR])')
}

fn main() {
	args := os.args[1..]
	mut target_pid := 0
	mut timeout_ms := i64(5000)
	mut progress_path := ''
	mut progress_grace_ms := i64(0)
	mut kill_grace_ms := i64(200)
	mut poll_ms := 50
	mut hb_token := ''
	mut i := 0
	for i < args.len {
		a := args[i]
		match a {
			'--self-test' {
				exit(run_self_test())
			}
			'--target-pid' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				target_pid = int(parse_i64_pos(args[i]) or {
					eprintln('[watchdog] ERROR: ${err}')
					exit(2)
				})
			}
			'--timeout-ms' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				timeout_ms = parse_i64_pos(args[i]) or {
					eprintln('[watchdog] ERROR: ${err}')
					exit(2)
				}
			}
			'--progress-path' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				progress_path = args[i]
			}
			'--progress-grace-ms' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				progress_grace_ms = parse_i64_pos(args[i]) or {
					eprintln('[watchdog] ERROR: ${err}')
					exit(2)
				}
			}
			'--kill-grace-ms' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				kill_grace_ms = parse_i64_pos(args[i]) or {
					eprintln('[watchdog] ERROR: ${err}')
					exit(2)
				}
			}
			'--poll-ms' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				poll_ms = int(parse_i64_pos(args[i]) or {
					eprintln('[watchdog] ERROR: ${err}')
					exit(2)
				})
			}
			'--heartbeat-token' {
				i++
				if i >= args.len {
					usage()
					exit(2)
				}
				hb_token = args[i]
			}
			else {
				usage()
				exit(2)
			}
		}
		i++
	}
	if target_pid <= 1 {
		usage()
		exit(2)
	}
	eff_grace := if progress_grace_ms > 0 { progress_grace_ms } else { timeout_ms }
	exit(run_watchdog_fd(WatchdogConfig{
		target_pid:        target_pid
		timeout_ms:        timeout_ms
		progress_path:     progress_path
		progress_grace_ms: eff_grace
		kill_grace_ms:     kill_grace_ms
		poll_ms:           poll_ms
		heartbeat_token:   hb_token
	}, 0))
}
