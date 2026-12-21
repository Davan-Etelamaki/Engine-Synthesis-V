// Scope: Persistent io_uring ring reuse, batched page reads, and clean teardown in DiskTier.
// Targets: DiskTier put_page and read_pages_batch_uring across repeated batches.
// Invariants: byte-exact 4 KiB page payloads restored while reusing the persistent ring until close.
module storage

import os

fn test_persistent_io_uring_ring_reuse_and_close() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_uring_persist_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := new_disk_tier(tmp_dir, 16)
	p1 := []u8{len: 4096, init: u8((index * 7 + 3) & 0xff)}
	p2 := []u8{len: 4096, init: u8((index * 13 + 11) & 0xff)}
	dt.put_page(u64(101), p1) or { panic(err) }
	dt.put_page(u64(202), p2) or { panic(err) }

	pages1, used1 := dt.read_pages_batch_uring([u64(101), u64(202)])
	assert pages1.len == 2
	assert pages1[0] == p1
	assert pages1[1] == p2
	fd_after_first := dt.uring.fd
	if used1 {
		assert fd_after_first >= 0
	}

	pages2, used2 := dt.read_pages_batch_uring([u64(202), u64(101)])
	assert pages2.len == 2
	assert pages2[0] == p2
	assert pages2[1] == p1
	if used1 && used2 {
		assert dt.uring.fd == fd_after_first
	}

	dt.close_all()
	assert dt.uring.fd == -1
	assert dt.uring.sq_ptr == unsafe { nil }
	assert dt.uring.cq_ptr == unsafe { nil }
	assert dt.uring.sqes_ptr == unsafe { nil }
}
