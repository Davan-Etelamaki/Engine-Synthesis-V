// Test suite for PleHotRowCache (direct-mapped Knuth-hashed FP32 off-GC cache),
// deduplicated 4 KiB MADV_WILLNEED page prefetch, and EINTR-safe pread_all_eintr.
module ple

import os
import sys

#include <sys/mman.h>

fn test_ple_hot_row_cache_knuth_hash_and_hit_miss() {
	mut cache := new_ple_hot_row_cache(12, 4) or { panic('new_ple_hot_row_cache failed: ${err}') }
	defer {
		cache.free()
	}
	// Power-of-2 rounding: 12 -> 16 slots, shift = 32 - 4 = 28.
	assert cache.num_slots == 16
	assert cache.shift == 28
	assert cache.row_dim == 4

	// Exact Knuth hash formula check: ((row_id * 2654435761) & 0xFFFFFFFF) >> shift.
	for row_id in [u64(0), 1, 7, 42, 1024, 999999] {
		expected_slot := int(((row_id * u64(2654435761)) & u64(0xFFFFFFFF)) >> u32(28))
		assert cache.slot_index(row_id) == expected_slot
	}

	mut out := []f32{len: 4}
	// Cold miss increments miss counter.
	assert !cache.lookup(42, mut out)
	h0, m0 := cache.stats()
	assert h0 == 0 && m0 == 1

	// Insert and hit returns exact FP32 values and increments hit counter.
	row42 := [f32(1.5), f32(-2.25), f32(3.75), f32(0.125)]
	assert cache.insert(42, row42)
	assert cache.lookup(42, mut out)
	for i in 0 .. 4 {
		assert out[i] == row42[i]
	}
	h1, m1 := cache.stats()
	assert h1 == 1 && m1 == 1

	// Reject sentinel key and mismatched row dimension.
	assert !cache.insert(ple_hot_row_empty_key, row42)
	assert !cache.insert(99, [f32(1.0), f32(2.0)])
	assert !cache.lookup(ple_hot_row_empty_key, mut out)
	h2, m2 := cache.stats()
	assert h2 == 1 && m2 == 2
}

fn test_ple_hot_row_cache_rejects_invalid_params() {
	mut bad_slots := false
	_ = new_ple_hot_row_cache(0, 4) or {
		bad_slots = true
		&PleHotRowCache{}
	}
	assert bad_slots

	mut bad_dim := false
	_ = new_ple_hot_row_cache(8, 0) or {
		bad_dim = true
		&PleHotRowCache{}
	}
	assert bad_dim
}

fn test_prefetch_mmap_pages_dedup_and_pread_all_eintr() {
	tmp_path := '/tmp/es_ple_hot_row_test_${os.getpid()}.bin'
	defer {
		os.rm(tmp_path) or {}
	}
	// Create a 16 KiB test file with deterministic byte pattern.
	file_len := 16384
	mut payload := []u8{len: file_len}
	for i := 0; i < file_len; i++ {
		payload[i] = u8((i * 31 + 17) & 0xff)
	}
	os.write_file_array(tmp_path, payload) or { panic('write failed: ${err}') }

	mut f := os.open(tmp_path) or { panic('open failed: ${err}') }
	defer {
		f.close()
	}

	// Test pread_all_eintr exact read at non-zero offset.
	mut read_buf := []u8{len: 512}
	n := pread_all_eintr(f.fd, read_buf.data, u64(512), u64(4096 + 123)) or {
		panic('pread_all_eintr failed: ${err}')
	}
	assert n == 512
	for i := 0; i < 512; i++ {
		assert read_buf[i] == payload[4096 + 123 + i]
	}

	// Fail-closed on EOF truncation and invalid fd.
	mut eof_err := false
	_ = pread_all_eintr(f.fd, read_buf.data, u64(512), u64(file_len - 100)) or {
		eof_err = true
		u64(0)
	}
	assert eof_err
	mut fd_err := false
	_ = pread_all_eintr(-1, read_buf.data, u64(16), u64(0)) or {
		fd_err = true
		u64(0)
	}
	assert fd_err

	// Test prefetch_mmap_pages_dedup on mmap'd buffer with duplicate & overlapping offsets.
	ptr := unsafe { C.mmap(nil, u64(file_len), C.PROT_READ, C.MAP_PRIVATE, f.fd, 0) }
	assert ptr != unsafe { nil } && ptr != unsafe { voidptr(~u64(0)) }
	defer {
		unsafe { C.munmap(ptr, u64(file_len)) }
	}
	// Offsets 0, 128, 512 all fall in page 0; 8192 and 8500 fall in page 2 -> 2 unique pages.
	pages := prefetch_mmap_pages_dedup(ptr, u64(file_len), [u64(8500), 128, 0, 8192, 512], u64(256))
	assert pages == 2
	// Nil base or empty offsets returns 0.
	assert prefetch_mmap_pages_dedup(unsafe { nil }, u64(file_len), [u64(0)], u64(64)) == 0
	assert prefetch_mmap_pages_dedup(ptr, u64(file_len), []u64{}, u64(64)) == 0
}

fn test_ple_hot_row_cache_seqlock_concurrent_zero_tear() {
	mut cache := new_ple_hot_row_cache(16, 16) or { panic('new_ple_hot_row_cache failed: ${err}') }
	defer {
		cache.free()
	}
	// Seed row 7 with constant 1.0 pattern.
	row_init := []f32{len: 16, init: f32(1.0)}
	assert cache.insert(7, row_init)
	mut out := []f32{len: 16}

	// Simulate an active writer (odd seqlock): lookup must fail closed instead of returning torn data.
	slot := cache.slot_index(7)
	unsafe {
		cache.seqs[slot] = 1
	}
	assert !cache.lookup(7, mut out)
	unsafe {
		cache.seqs[slot] = 2
	}
	assert cache.lookup(7, mut out)
	for v in out {
		assert v == f32(1.0)
	}

	// Spawn a writer updating row 7 with uniform constant values while reader asserts zero tearing.
	w := spawn fn (mut c PleHotRowCache) {
		for k := 1; k <= 500; k++ {
			row := []f32{len: 16, init: f32(k)}
			_ = c.insert(7, row)
		}
	}(mut cache)
	mut ok_reads := 0
	for _ in 0 .. 1000 {
		if cache.lookup(7, mut out) {
			ok_reads++
			first := out[0]
			for i := 1; i < 16; i++ {
				assert out[i] == first, 'seqlock observed torn row: out[0]=${first} out[${i}]=${out[i]}'
			}
		}
	}
	w.wait()
	assert ok_reads > 0
}

fn test_ple_checked_madvise_and_trim_mmap_rss() {
	tmp_path := '/tmp/es_ple_madvise_test_${os.getpid()}.bin'
	defer {
		os.rm(tmp_path) or {}
	}
	file_len := 8192
	os.write_file_array(tmp_path, []u8{len: file_len, init: u8(0x5a)}) or {
		panic('write failed: ${err}')
	}
	mut f := os.open(tmp_path) or { panic('open failed: ${err}') }
	defer {
		f.close()
	}
	ptr := unsafe { C.mmap(nil, u64(file_len), C.PROT_READ, C.MAP_PRIVATE, f.fd, 0) }
	assert ptr != unsafe { nil } && ptr != unsafe { voidptr(~u64(0)) }
	defer {
		unsafe { C.munmap(ptr, u64(file_len)) }
	}
	// Success paths: page-aligned mmap region with MADV_WILLNEED and MADV_DONTNEED.
	assert ple_checked_madvise(ptr, u64(file_len), sys.madv_willneed, 'test_ok_willneed') == 0
	assert ple_checked_madvise(ptr, u64(file_len), sys.madv_dontneed, 'test_ok_dontneed') == 0
	// trim_mmap_rss_1gib dispatches through ple_checked_madvise and reports slice count.
	assert trim_mmap_rss_1gib(unsafe { nil }, u64(file_len)) == 0
	assert trim_mmap_rss_1gib(ptr, 0) == 0
	assert trim_mmap_rss_1gib(ptr, u64(file_len)) == 1
	// Error paths: unaligned address and invalid advice return non-zero (-1 / EINVAL).
	assert ple_checked_madvise(unsafe { voidptr(u64(ptr) + u64(1)) }, u64(4096), sys.madv_willneed,
		'test_unaligned') != 0
	assert ple_checked_madvise(ptr, u64(file_len), -9999, 'test_bad_advice') != 0
	// prefetch_mmap_pages_dedup exercises ple_checked_madvise error path cleanly on unaligned base
	// and ignores out-of-range offsets.
	assert prefetch_mmap_pages_dedup(unsafe { voidptr(u64(ptr) + u64(1)) }, u64(file_len),
		[u64(0)], u64(64)) == 1
	assert prefetch_mmap_pages_dedup(ptr, u64(file_len), [u64(file_len)], u64(64)) == 0
	// Boundary checks: exact page-aligned span (rem == 0), p_end + pad == map_len,
	// and unaligned map_len tail clamping (map_len - p_end < pad).
	assert prefetch_mmap_pages_dedup(ptr, u64(file_len), [u64(0)], u64(4096)) == 1
	assert prefetch_mmap_pages_dedup(ptr, u64(file_len), [u64(4096)], u64(1)) == 1
	assert prefetch_mmap_pages_dedup(ptr, u64(5000), [u64(4096)], u64(100)) == 1
	assert prefetch_mmap_pages_dedup(ptr, u64(5000), [u64(4900)], u64(500)) == 1
}
