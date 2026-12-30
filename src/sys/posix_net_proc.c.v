// Pure-V-typed POSIX poll, writev, socket options, pipe, fcntl, posix_spawn,
// waitpid, kill, signal, thread-id, and sched_yield boundary.
module sys

#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

struct C.pollfd {
mut:
	fd      int
	events  i16
	revents i16
}

struct C.iovec {
mut:
	iov_base voidptr = unsafe { nil }
	iov_len  u64
}

@[typedef]
struct C.posix_spawn_file_actions_t {}

@[typedef]
struct C.posix_spawnattr_t {}

fn C.poll(fds &C.pollfd, nfds u64, timeout int) int

@[nonnull: 'iov']
@[noescape: 'iov']
fn C.writev(fd int, iov &C.iovec, iovcnt int) i64

fn C.posix_spawn_file_actions_init(file_actions &C.posix_spawn_file_actions_t) i32
fn C.posix_spawn_file_actions_destroy(file_actions &C.posix_spawn_file_actions_t) i32
fn C.posix_spawn_file_actions_addopen(file_actions &C.posix_spawn_file_actions_t, fd i32, path &char, oflag i32, mode u32) i32
fn C.posix_spawn_file_actions_adddup2(file_actions &C.posix_spawn_file_actions_t, fd i32, newfd i32) i32
fn C.posix_spawn_file_actions_addclose(file_actions &C.posix_spawn_file_actions_t, fd i32) i32
fn C.posix_spawnattr_init(attr &C.posix_spawnattr_t) i32
fn C.posix_spawnattr_destroy(attr &C.posix_spawnattr_t) i32
fn C.posix_spawnattr_setflags(attr &C.posix_spawnattr_t, flags i16) i32
fn C.posix_spawnattr_setpgroup(attr &C.posix_spawnattr_t, pgroup i32) i32

struct C.rlimit {
mut:
	rlim_cur u64
	rlim_max u64
}

fn C.getrlimit(resource int, rlim &C.rlimit) int
fn C.setrlimit(resource int, rlim &C.rlimit) int
fn C.prctl(option int, arg2 u64, arg3 u64, arg4 u64, arg5 u64) int
fn C.sched_yield() int

fn os_pollrdhup() i16 {
	$if linux {
		return i16(C.POLLRDHUP)
	}
	return 0
}

pub const pollin = i16(C.POLLIN)
pub const pollerr = i16(C.POLLERR)
pub const pollhup = i16(C.POLLHUP)
pub const pollnval = i16(C.POLLNVAL)
pub const pollrdhup = os_pollrdhup()

pub const shut_wr = int(C.SHUT_WR)
pub const shut_rdwr = int(C.SHUT_RDWR)
pub const msg_dontwait = int(C.MSG_DONTWAIT)
pub const msg_peek = int(C.MSG_PEEK)
pub const ipproto_tcp = int(C.IPPROTO_TCP)
pub const tcp_nodelay = int(C.TCP_NODELAY)

pub const sigkill = int(C.SIGKILL)
pub const wnohang = int(C.WNOHANG)

pub struct SysPollFd {
pub mut:
	fd      int
	events  i16
	revents i16
}

pub struct SysIoVec {
pub mut:
	base voidptr
	len  u64
}

pub fn poll(mut fds []SysPollFd, timeout_ms int) int {
	if fds.len == 0 {
		return C.poll(unsafe { nil }, 0, timeout_ms)
	}
	if fds.len <= 16 {
		mut stack_fds := [16]C.pollfd{}
		for i := 0; i < fds.len; i++ {
			stack_fds[i] = C.pollfd{
				fd:     fds[i].fd
				events: fds[i].events
			}
		}
		rc := C.poll(&stack_fds[0], u64(fds.len), timeout_ms)
		for i := 0; i < fds.len; i++ {
			fds[i].revents = stack_fds[i].revents
		}
		return rc
	}
	mut heap_fds := []C.pollfd{len: fds.len}
	for i := 0; i < fds.len; i++ {
		heap_fds[i] = C.pollfd{
			fd:     fds[i].fd
			events: fds[i].events
		}
	}
	rc := unsafe { C.poll(&heap_fds[0], u64(fds.len), timeout_ms) }
	for i := 0; i < fds.len; i++ {
		fds[i].revents = heap_fds[i].revents
	}
	return rc
}

pub fn poll_single(fd int, events i16, timeout_ms int) (int, i16) {
	mut pfd := C.pollfd{
		fd:     fd
		events: events
	}
	rc := C.poll(&pfd, 1, timeout_ms)
	return rc, pfd.revents
}

pub fn poll_sleep_ms(timeout_ms int) int {
	return C.poll(unsafe { nil }, 0, timeout_ms)
}

pub fn writev(fd int, iovs []SysIoVec) i64 {
	if iovs.len == 0 {
		return 0
	}
	if iovs.len <= 64 {
		mut stack_iovs := [64]C.iovec{}
		for i := 0; i < iovs.len; i++ {
			stack_iovs[i] = C.iovec{
				iov_base: iovs[i].base
				iov_len:  iovs[i].len
			}
		}
		return C.writev(fd, &stack_iovs[0], iovs.len)
	}
	mut heap_iovs := []C.iovec{len: iovs.len}
	for i := 0; i < iovs.len; i++ {
		heap_iovs[i] = C.iovec{
			iov_base: iovs[i].base
			iov_len:  iovs[i].len
		}
	}
	return unsafe { C.writev(fd, &heap_iovs[0], iovs.len) }
}

pub fn recv(sockfd int, buf voidptr, length u64, flags int) i32 {
	return C.recv(i32(sockfd), buf, uint(length), i32(flags))
}

pub fn setsockopt_int(sockfd int, level int, optname int, val int) int {
	v := val
	return int(C.setsockopt(i32(sockfd), i32(level), i32(optname), &v, u32(sizeof(int))))
}

pub fn shutdown_fd(sockfd int, how int) int {
	return int(C.shutdown(i32(sockfd), i32(how)))
}

pub fn pipe() (int, int, int) {
	mut fds := [2]i32{}
	rc := int(C.pipe(&fds[0]))
	if rc != 0 {
		return rc, -1, -1
	}
	return 0, int(fds[0]), int(fds[1])
}

pub fn fcntl_getfl(fd int) int {
	return int(C.fcntl(i32(fd), i32(C.F_GETFL), 0))
}

pub fn fcntl_setfl(fd int, flags int) int {
	return int(C.fcntl(i32(fd), i32(C.F_SETFL), flags))
}

pub fn fcntl_getfd(fd int) int {
	return int(C.fcntl(i32(fd), i32(C.F_GETFD), 0))
}

pub fn fcntl_setfd(fd int, flags int) int {
	return int(C.fcntl(i32(fd), i32(C.F_SETFD), flags))
}

fn posix_spawn_argv_ex(bin string, args []string, env_pairs []string, stdin_path string, stdout_fd int, stderr_fd int, close_fds []int, new_pgroup bool) (int, int) {
	mut actions := C.posix_spawn_file_actions_t{}
	init_rc := int(C.posix_spawn_file_actions_init(&actions))
	if init_rc != 0 {
		return init_rc, -1
	}
	defer {
		_ = C.posix_spawn_file_actions_destroy(&actions)
	}
	mut fa_rc := i32(0)
	if stdin_path.len > 0 {
		fa_rc = C.posix_spawn_file_actions_addopen(&actions, 0, &char(stdin_path.str),
			i32(C.O_RDONLY), u32(0))
	}
	if fa_rc == 0 && stdout_fd >= 0 {
		fa_rc = C.posix_spawn_file_actions_adddup2(&actions, i32(stdout_fd), 1)
	}
	if fa_rc == 0 && stderr_fd >= 0 {
		fa_rc = C.posix_spawn_file_actions_adddup2(&actions, i32(stderr_fd), 2)
	}
	for cfd in close_fds {
		if fa_rc != 0 {
			break
		}
		if cfd >= 0 {
			fa_rc = C.posix_spawn_file_actions_addclose(&actions, i32(cfd))
		}
	}
	if fa_rc != 0 {
		return int(fa_rc), -1
	}
	mut argv_strs := []string{cap: args.len + 1}
	argv_strs << bin
	for a in args {
		argv_strs << a
	}
	mut c_argv := []&char{len: argv_strs.len + 1, init: unsafe { nil }}
	for i, s in argv_strs {
		c_argv[i] = &char(s.str)
	}
	mut c_envp := []&char{len: env_pairs.len + 1, init: unsafe { nil }}
	for i, s in env_pairs {
		c_envp[i] = &char(s.str)
	}
	mut pid := int(0)
	if new_pgroup {
		mut attr := C.posix_spawnattr_t{}
		attr_rc := int(C.posix_spawnattr_init(&attr))
		if attr_rc != 0 {
			return attr_rc, -1
		}
		defer {
			_ = C.posix_spawnattr_destroy(&attr)
		}
		flag_rc := int(C.posix_spawnattr_setflags(&attr, i16(C.POSIX_SPAWN_SETPGROUP)))
		if flag_rc != 0 {
			return flag_rc, -1
		}
		pg_rc := int(C.posix_spawnattr_setpgroup(&attr, i32(0)))
		if pg_rc != 0 {
			return pg_rc, -1
		}
		spawn_rc := int(C.posix_spawnp(&pid, &char(bin.str), &actions, &attr,
			c_argv.data, c_envp.data))
		return spawn_rc, pid
	}
	spawn_rc := int(C.posix_spawnp(&pid, &char(bin.str), &actions, unsafe { nil },
		c_argv.data, c_envp.data))
	return spawn_rc, pid
}

// posix_spawn_argv spawns `bin` via posix_spawnp with optional stdin redirection,
// stdout/stderr dup2 targets, and child-side close_fds. Returns (spawn_rc, pid).
pub fn posix_spawn_argv(bin string, args []string, env_pairs []string, stdin_path string, stdout_fd int, stderr_fd int, close_fds []int) (int, int) {
	return posix_spawn_argv_ex(bin, args, env_pairs, stdin_path, stdout_fd, stderr_fd,
		close_fds, false)
}

// posix_spawn_argv_pgroup spawns `bin` in its own new process group (pgroup = 0)
// so kill(-pid, SIGKILL) terminates the entire subprocess tree.
pub fn posix_spawn_argv_pgroup(bin string, args []string, env_pairs []string, stdin_path string, stdout_fd int, stderr_fd int, close_fds []int) (int, int) {
	return posix_spawn_argv_ex(bin, args, env_pairs, stdin_path, stdout_fd, stderr_fd,
		close_fds, true)
}

pub fn waitpid(pid int, options int) (int, int) {
	mut status := int(0)
	rc := int(C.waitpid(i32(pid), &status, i32(options)))
	return rc, status
}

pub fn kill_pid(pid int, sig int) int {
	return int(C.kill(i32(pid), i32(sig)))
}

// ignore_sigpipe installs SIG_IGN for SIGPIPE.
pub fn ignore_sigpipe() {
	unsafe {
		_ = C.signal(i32(C.SIGPIPE), voidptr(C.SIG_IGN))
	}
}

pub fn current_thread_id() u64 {
	return u64(C.pthread_self())
}

pub fn sched_yield() int {
	return C.sched_yield()
}

// harden_process_memory disables core dumps (RLIMIT_CORE={0,0}) by default so
// transient secrets never hit core files while keeping same-UID /proc/<pid>/{exe,maps}
// readable for atomic warm-swap rollback snapshots. PR_SET_DUMPABLE=0 is opt-in only
// because on Linux it changes /proc/<pid>/{exe,maps,environ} ownership to root.
pub fn harden_process_memory(allow_core_dumps bool, disable_dumpable bool) !(bool, bool) {
	mut core_disabled := false
	mut dumpable_disabled := false
	$if linux {
		if !allow_core_dumps {
			lim := C.rlimit{
				rlim_cur: 0
				rlim_max: 0
			}
			if C.setrlimit(int(C.RLIMIT_CORE), &lim) != 0 {
				return error('setrlimit(RLIMIT_CORE, {0,0}) failed (errno=${C.errno})')
			}
			core_disabled = true
		}
		if disable_dumpable {
			if C.prctl(int(C.PR_SET_DUMPABLE), 0, 0, 0, 0) != 0 {
				return error('prctl(PR_SET_DUMPABLE, 0) failed (errno=${C.errno})')
			}
			dumpable_disabled = true
		}
	}
	return core_disabled, dumpable_disabled
}
