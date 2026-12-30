// Pure-V-typed POSIX filesystem, descriptor, locking, fadvise, stat, and errno
// boundary so non-.c.v modules never reference C.* symbols or arch-specific flags.
module sys

#flag linux -ldl
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

struct C.flock {
mut:
	l_type   i16
	l_whence i16
	l_start  i64
	l_len    i64
	l_pid    i32
}

@[nonnull: 'pathname']
@[noescape: 'pathname']
fn C.openat(dirfd int, pathname &char, flags int, mode u32) int

@[nonnull: 'pathname']
@[noescape: 'pathname']
fn C.mkdirat(dirfd int, pathname &char, mode u32) int

fn C.fdatasync(fd int) int

@[nonnull: 'pathname']
@[noescape: 'pathname']
fn C.unlinkat(dirfd int, pathname &char, flags int) int

@[nonnull: 'oldpath, newpath']
@[noescape: 'oldpath, newpath']
fn C.renameat2(olddirfd int, oldpath &char, newdirfd int, newpath &char, flags u32) int

fn C.flock(fd int, operation int) int
fn C.posix_fadvise(fd int, offset i64, len i64, advice int) int

@[nonnull: 'pathname, buf']
@[noescape: 'pathname, buf']
fn C.fstatat(dirfd int, pathname &char, buf &C.stat, flags int) int

@[nonnull: 'filename']
@[noescape: 'filename']
fn C.dlopen(filename &char, flags int) voidptr

@[nonnull: 'symbol']
@[noescape: 'handle, symbol']
fn C.dlsym(handle voidptr, symbol &char) voidptr

fn C.dlclose(handle voidptr) int

@[nonnull: 'path']
@[noescape: 'path']
fn C.chmod(path &char, mode u32) int

fn C.fchmod(fd int, mode u32) int

fn dl_rtld_noload() int {
	$if linux {
		return int(C.RTLD_NOLOAD)
	}
	return 0
}

pub const rtld_lazy_flag = int(C.RTLD_LAZY)
pub const rtld_local_flag = int(C.RTLD_LOCAL)
pub const rtld_noload_flag = dl_rtld_noload()

const rtld_lazy = rtld_lazy_flag
const rtld_local = rtld_local_flag

fn os_o_direct() int {
	$if linux {
		return int(C.O_DIRECT)
	}
	return 0
}

fn os_f_ofd_setlk() int {
	$if linux {
		return int(C.F_OFD_SETLK)
	}
	return 0
}

fn os_rename_noreplace() u32 {
	$if linux {
		return u32(C.RENAME_NOREPLACE)
	}
	return 0
}

fn os_rename_exchange() u32 {
	$if linux {
		return u32(C.RENAME_EXCHANGE)
	}
	return 0
}

// Open flags read from platform headers (portable across x86_64 and aarch64 Linux).
pub const o_rdonly = int(C.O_RDONLY)
pub const o_wronly = int(C.O_WRONLY)
pub const o_rdwr = int(C.O_RDWR)
pub const o_creat = int(C.O_CREAT)
pub const o_excl = int(C.O_EXCL)
pub const o_append = int(C.O_APPEND)
pub const o_nonblock = int(C.O_NONBLOCK)
pub const o_nofollow = int(C.O_NOFOLLOW)
pub const o_cloexec = int(C.O_CLOEXEC)
pub const o_directory = int(C.O_DIRECTORY)
pub const o_direct = os_o_direct()

// File mode masks and *at / renameat2 flags.
pub const s_ifmt = u32(C.S_IFMT)
pub const s_ifreg = u32(C.S_IFREG)
pub const s_ifdir = u32(C.S_IFDIR)
pub const at_fdcwd = int(C.AT_FDCWD)
pub const at_symlink_nofollow = int(C.AT_SYMLINK_NOFOLLOW)
pub const rename_noreplace = os_rename_noreplace()
pub const rename_exchange = os_rename_exchange()

// Descriptor, flock, byte-range fcntl lock, seek, and fadvise constants.
pub const f_getfl = int(C.F_GETFL)
pub const f_setfl = int(C.F_SETFL)
pub const f_getfd = int(C.F_GETFD)
pub const f_setfd = int(C.F_SETFD)
pub const fd_cloexec = int(C.FD_CLOEXEC)
pub const f_setlk = int(C.F_SETLK)
pub const f_ofd_setlk = os_f_ofd_setlk()
pub const f_wrlck = i16(C.F_WRLCK)
pub const f_unlck = i16(C.F_UNLCK)
pub const seek_set = i16(C.SEEK_SET)
pub const lock_sh = int(C.LOCK_SH)
pub const lock_ex = int(C.LOCK_EX)
pub const lock_nb = int(C.LOCK_NB)
pub const lock_un = int(C.LOCK_UN)
pub const posix_fadv_random = int(C.POSIX_FADV_RANDOM)
pub const posix_fadv_willneed = int(C.POSIX_FADV_WILLNEED)
pub const posix_fadv_dontneed = int(C.POSIX_FADV_DONTNEED)

// POSIX errno values read from platform headers.
pub const eacces = int(C.EACCES)
pub const eagain = int(C.EAGAIN)
pub const ebadf = int(C.EBADF)
pub const eexist = int(C.EEXIST)
pub const eintr = int(C.EINTR)
pub const einval = int(C.EINVAL)
pub const eloop = int(C.ELOOP)
pub const emfile = int(C.EMFILE)
pub const enfile = int(C.ENFILE)
pub const enoent = int(C.ENOENT)
pub const enosys = int(C.ENOSYS)
pub const enotconn = int(C.ENOTCONN)
pub const eopnotsupp = int(C.EOPNOTSUPP)
pub const eperm = int(C.EPERM)
pub const espipe = int(C.ESPIPE)
pub const esrch = int(C.ESRCH)
pub const ewouldblock = int(C.EWOULDBLOCK)

pub struct SysStat {
pub:
	dev       u64
	ino       u64
	mode      u32
	uid       u32
	size      i64
	mtime_sec i64
	ctime_sec i64
}

pub fn (s SysStat) is_reg() bool {
	return (s.mode & s_ifmt) == s_ifreg
}

pub fn (s SysStat) is_dir() bool {
	return (s.mode & s_ifmt) == s_ifdir
}

fn stat_from_c(st &C.stat) SysStat {
	return SysStat{
		dev:       u64(st.st_dev)
		ino:       u64(st.st_ino)
		mode:      u32(st.st_mode)
		uid:       u32(st.st_uid)
		size:      i64(st.st_size)
		mtime_sec: i64(st.st_mtime)
		ctime_sec: i64(st.st_ctime)
	}
}

pub fn last_errno() int {
	return int(C.errno)
}

pub fn open(path string, flags int) int {
	return int(C.open(&char(path.str), i32(flags)))
}

pub fn open_mode(path string, flags int, mode u32) int {
	return int(C.open(&char(path.str), i32(flags), int(mode)))
}

pub fn openat(dirfd int, name string, flags int, mode u32) int {
	return C.openat(dirfd, &char(name.str), flags, mode)
}

pub fn close(fd int) int {
	return C.close(fd)
}

// read wraps POSIX read(2); caps a single call at 0x7ffff000 bytes to match
// Linux semantics and avoid 32-bit return truncation from V's builtin C.read.
pub fn read(fd int, buf voidptr, count u64) i64 {
	eff := if count > u64(0x7ffff000) { u64(0x7ffff000) } else { count }
	return i64(C.read(i32(fd), buf, uint(eff)))
}

pub fn write(fd int, buf voidptr, count u64) i64 {
	return i64(C.write(i32(fd), buf, uint(count)))
}

pub fn pread(fd int, buf voidptr, count u64, offset i64) i64 {
	return C.pread(fd, buf, count, offset)
}

pub fn pwrite(fd int, buf voidptr, count u64, offset i64) i64 {
	return C.pwrite(fd, buf, count, offset)
}

pub fn fsync(fd int) int {
	return C.fsync(fd)
}

pub fn fdatasync(fd int) int {
	return C.fdatasync(fd)
}

pub fn ftruncate(fd int, length i64) int {
	if length < 0 {
		C.errno = C.EINVAL
		return -1
	}
	return int(C.ftruncate(i32(fd), u64(length)))
}

pub fn unlink(path string) int {
	return int(C.unlink(&char(path.str)))
}

pub fn unlinkat(dirfd int, name string, flags int) int {
	return C.unlinkat(dirfd, &char(name.str), flags)
}

pub fn renameat2(olddirfd int, oldname string, newdirfd int, newname string, flags u32) int {
	return C.renameat2(olddirfd, &char(oldname.str), newdirfd, &char(newname.str), flags)
}

pub fn flock(fd int, operation int) int {
	return C.flock(fd, operation)
}

pub fn fcntl_set_lock(fd int, cmd int, l_type i16, l_whence i16, start i64, length i64, pid i32) i64 {
	mut fl := C.flock{
		l_type:   l_type
		l_whence: l_whence
		l_start:  start
		l_len:    length
		l_pid:    pid
	}
	$if linux && !x32 {
		return unsafe {
			C.syscall(i64(C.SYS_fcntl), voidptr(u64(i64(fd))), voidptr(u64(i64(cmd))),
				voidptr(&fl))
		}
	}
	return i64(C.fcntl(i32(fd), i32(cmd), voidptr(&fl)))
}

pub fn posix_fadvise(fd int, offset i64, length i64, advice int) int {
	return C.posix_fadvise(fd, offset, length, advice)
}

pub fn fstat(fd int) (int, SysStat) {
	mut st := C.stat{}
	rc := C.fstat(fd, &st)
	if rc != 0 {
		return rc, SysStat{}
	}
	return 0, stat_from_c(&st)
}

pub fn stat(path string) (int, SysStat) {
	mut st := C.stat{}
	rc := unsafe { C.stat(&char(path.str), &st) }
	if rc != 0 {
		return rc, SysStat{}
	}
	return 0, stat_from_c(&st)
}

pub fn fstatat(dirfd int, name string, flags int) (int, SysStat) {
	mut st := C.stat{}
	rc := C.fstatat(dirfd, &char(name.str), &st, flags)
	if rc != 0 {
		return rc, SysStat{}
	}
	return 0, stat_from_c(&st)
}

pub fn dlopen(filename string, flags int) voidptr {
	return C.dlopen(&char(filename.str), flags)
}

pub fn dlsym(handle voidptr, symbol string) voidptr {
	return C.dlsym(handle, &char(symbol.str))
}

pub fn dlclose(handle voidptr) int {
	return C.dlclose(handle)
}

pub fn chmod(path string, mode u32) int {
	return C.chmod(&char(path.str), mode)
}

pub fn geteuid() u32 {
	return u32(C.geteuid())
}

// ensure_private_dir_fd validates an absolute path (rejecting empty, relative,
// root, and '.'/'..'/'//' segments), trims trailing '/', walks and creates
// missing components via mkdirat + openat(O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)
// pinned from '/', enforces mode 0700 via fchmod(dfd), and verifies dir type,
// owner UID == geteuid(), and exact 0700 bits (mask 07777) via fstat(dfd).
pub fn ensure_private_dir_fd(path string) !string {
	if path.len == 0 {
		return error('empty private dir path')
	}
	if !path.starts_with('/') {
		return error('private dir path must be absolute: ${path}')
	}
	norm := path.trim_right('/')
	if norm.len == 0 {
		return error('refusing root directory as private dir: ${path}')
	}
	parts := norm[1..].split('/')
	for seg in parts {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('refusing invalid segment in private dir path: ${path}')
		}
	}
	mut cur_fd := open('/', o_rdonly | o_directory | o_cloexec)
	if cur_fd < 0 {
		return error('failed to open / for private dir walk (errno=${last_errno()})')
	}
	defer {
		if cur_fd >= 0 {
			_ = close(cur_fd)
		}
	}
	my_uid := geteuid()
	step_flags := o_rdonly | o_directory | o_nofollow | o_cloexec
	for i, seg in parts {
		is_leaf := i == parts.len - 1
		mut next_fd := openat(cur_fd, seg, step_flags, u32(0))
		if next_fd < 0 && last_errno() == enoent {
			if C.mkdirat(cur_fd, &char(seg.str), u32(0o700)) != 0 {
				mk_err := last_errno()
				if mk_err != eexist {
					return error('mkdirat failed for private dir component ${seg} in ${norm} (errno=${mk_err})')
				}
			}
			next_fd = openat(cur_fd, seg, step_flags, u32(0))
		}
		if next_fd < 0 {
			return error('refusing private dir component ${seg} in ${norm} (errno=${last_errno()})')
		}
		_ = close(cur_fd)
		cur_fd = next_fd
		st_rc, st := fstat(cur_fd)
		if !is_leaf {
			if st_rc != 0 || !st.is_dir() || (st.uid != my_uid && st.uid != 0) {
				return error('private dir ancestor check failed for ${seg} in ${norm} (rc=${st_rc}, is_dir=${st.is_dir()}, uid=${st.uid}, euid=${my_uid})')
			}
			continue
		}
		if st_rc != 0 || !st.is_dir() || st.uid != my_uid {
			return error('private dir pre-check failed for ${norm} (rc=${st_rc}, is_dir=${st.is_dir()}, uid=${st.uid}, euid=${my_uid})')
		}
	}
	if C.fchmod(cur_fd, u32(0o700)) != 0 {
		return error('fchmod(0700) failed for private dir ${norm} (errno=${last_errno()})')
	}
	fin_rc, fin_st := fstat(cur_fd)
	if fin_rc != 0 || !fin_st.is_dir() || fin_st.uid != my_uid
		|| (fin_st.mode & u32(0o7777)) != u32(0o700) {
		return error('private dir verification failed for ${norm} (rc=${fin_rc}, is_dir=${fin_st.is_dir()}, uid=${fin_st.uid}, euid=${my_uid}, mode=0o${fin_st.mode & u32(0o7777):o})')
	}
	return norm
}
