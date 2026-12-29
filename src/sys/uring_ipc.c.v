// Pure-V-typed hardware CRC32C, io_uring syscall/atomics, and Unix SCM_RIGHTS
// IPC boundary owning the single module-level includes for the guarded helpers.
module sys

// Single module owner of crc32c_hw_helper.h, uring_atomic_helper.h, and
// scm_rights_helper.h. Their bodies are guarded by
// `!defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)`:
// do NOT set `#flag -DV3CACHE_NATIVE_OWNER` globally (it would defeat
// V3CACHE_NATIVE_INTERFACE on non-owner TUs); pass -DV3CACHE_NATIVE_OWNER
// only when compiling the owning `module sys` TU separately.
#flag -I @VMODROOT/src/storage
#flag -I @VMODROOT/src/loader
#flag linux -Desv_uring_syscall=syscall
#include <sys/syscall.h>
#include <crc32c_hw_helper.h>
#include <uring_atomic_helper.h>
#include <scm_rights_helper.h>

@[nonnull: 'data']
@[noescape: 'data']
fn C.esv_crc32c_hw(data &u8, len u64) u32
@[nonnull: 'p']
@[noescape: 'p']
fn C.esv_atomic_load_acquire_u32(p &u32) u32
@[nonnull: 'p']
@[noescape: 'p']
fn C.esv_atomic_store_release_u32(p &u32, v u32)
fn C.esv_uring_syscall(number i64, a1 u64, a2 u64, a3 u64, a4 u64, a5 u64, a6 u64) i64
@[nonnull: 'path']
@[noescape: 'path']
fn C.es_unix_listen(path &char) int
@[nonnull: 'path']
@[noescape: 'path']
fn C.es_unix_connect(path &char) int
fn C.es_unix_accept(listen_fd int) int
fn C.es_set_recv_timeout_ms(fd int, timeout_ms int) int
fn C.es_check_peer_uid(fd int) int
@[nonnull: 'payload']
@[noescape: 'payload']
fn C.es_scm_send_fd(sock_fd int, payload &u8, payload_len int, pass_fd int) int
@[nonnull: 'out_payload, out_fd']
@[noescape: 'out_payload, out_fd']
fn C.es_scm_recv_fd(sock_fd int, out_payload &u8, max_payload int, out_fd &i32) int
@[nonnull: 'path']
@[noescape: 'path']
fn C.es_is_fuse_fs(path &char) int

pub fn crc32c_hw(data &u8, length u64) u32 {
	return C.esv_crc32c_hw(data, length)
}

pub fn atomic_load_acquire_u32(p &u32) u32 {
	return C.esv_atomic_load_acquire_u32(p)
}

pub fn atomic_store_release_u32(p &u32, v u32) {
	C.esv_atomic_store_release_u32(p, v)
}

pub fn uring_syscall(number i64, a1 u64, a2 u64, a3 u64, a4 u64, a5 u64, a6 u64) i64 {
	$if linux {
		return C.esv_uring_syscall(number, a1, a2, a3, a4, a5, a6)
	}
	return -1
}

pub fn unix_listen(path string) int {
	return C.es_unix_listen(&char(path.str))
}

pub fn unix_connect(path string) int {
	return C.es_unix_connect(&char(path.str))
}

pub fn unix_accept(listen_fd int) int {
	return C.es_unix_accept(listen_fd)
}

pub fn set_recv_timeout_ms(fd int, timeout_ms int) int {
	return C.es_set_recv_timeout_ms(fd, timeout_ms)
}

pub fn check_peer_uid(fd int) int {
	return C.es_check_peer_uid(fd)
}

pub fn scm_send_fd(sock_fd int, payload &u8, payload_len int, pass_fd int) int {
	return C.es_scm_send_fd(sock_fd, payload, payload_len, pass_fd)
}

// scm_recv_fd receives a datagram payload and optional ancillary SCM_RIGHTS fd.
// Returns (bytes_or_neg_errno, received_fd_or_neg1).
pub fn scm_recv_fd(sock_fd int, out_payload &u8, max_payload int) (int, int) {
	mut got_fd := i32(-1)
	rc := C.es_scm_recv_fd(sock_fd, out_payload, max_payload, &got_fd)
	return rc, int(got_fd)
}

pub fn is_fuse_fs(path string) bool {
	return C.es_is_fuse_fs(&char(path.str)) != 0
}
