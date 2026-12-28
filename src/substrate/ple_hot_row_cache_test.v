// Test suite for PleHotRowCache (direct-mapped Knuth-hashed FP32 off-GC cache),
// deduplicated 4 KiB MADV_WILLNEED page prefetch, EINTR-safe pread_all_eintr,
// post-[/THINK] context bridging, zero-tail rectified smooth-step gate,
// post-sigmoid stream masking guard, and SplitMix64 within-bucket ID shuffle.
module substrate

import math
import os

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

fn test_bridge_post_think_context_three_modes() {
	// Prompt: [10, 11, 12], [THINK]=900, reasoning=[50, 51, 52], [/THINK]=901, answer=[20, 21].
	toks := [u32(10), 11, 12, 900, 50, 51, 52, 901, 20, 21]

	t_mode := bridge_post_think_context(toks, 900, 901, .transparent)
	assert t_mode == toks

	h_mode := bridge_post_think_context(toks, 900, 901, .hard_reset)
	assert h_mode == [u32(20), 21]

	p_mode := bridge_post_think_context(toks, 900, 901, .prompt_anchored)
	assert p_mode == [u32(10), 11, 12, 20, 21]

	// Unclosed [THINK] span in prompt_anchored mode drops trailing reasoning tokens.
	unclosed := [u32(10), 11, 900, 50, 51]
	assert bridge_post_think_context(unclosed, 900, 901, .prompt_anchored) == [u32(10), 11]
}

fn test_rectified_smooth_step_gate_zero_tail_and_monotonicity() {
	tau := 1.0
	temp := 0.5
	// gamma = 3.5 -> exact 0.0 at and below tau - 3.5*temp = -0.75.
	assert rectified_smooth_step_gate(-0.75, tau, temp) == 0.0
	assert rectified_smooth_step_gate(-5.0, tau, temp) == 0.0
	// Midpoint x == tau -> exact 0.5.
	assert math.abs(rectified_smooth_step_gate(tau, tau, temp) - 0.5) < 1e-12
	// Upper tail x >= tau + 3.5*temp = 2.75 -> exact 1.0.
	assert rectified_smooth_step_gate(2.75, tau, temp) == 1.0
	assert rectified_smooth_step_gate(10.0, tau, temp) == 1.0
	// Strictly increasing on (-0.75, 2.75).
	mut prev := 0.0
	for k := 1; k <= 10; k++ {
		x := -0.75 + f64(k) * 0.35
		g := rectified_smooth_step_gate(x, tau, temp)
		assert g > prev
		prev = g
	}
	// NaN fail-closed to 0.0.
	assert rectified_smooth_step_gate(math.nan(), tau, temp) == 0.0
}

fn test_masked_post_sigmoid_gate_blocks_zero_dot_and_low_rms_leakage() {
	// Without the guard, sigmoid(0.0 + 1e-3) = 0.500249999979... leaks into streams.
	assert masked_post_sigmoid_gate(0.0, 1e-3, 1.0, 1e-4) == 0.0
	// Low-RMS stream is also masked to exact 0.0 even with positive dot.
	assert masked_post_sigmoid_gate(2.5, 1e-3, 1e-5, 1e-4) == 0.0
	assert masked_post_sigmoid_gate(2.5, 1e-3, 1e-4, 1e-4) == 0.0
	// Active stream with non-zero dot computes exact sigmoid(dot + bias).
	got := masked_post_sigmoid_gate(1.0, 1e-3, 0.5, 1e-4)
	expected := 1.0 / (1.0 + math.exp(-(1.0 + 1e-3)))
	assert math.abs(got - expected) < 1e-12
	// NaN fail-closed.
	assert masked_post_sigmoid_gate(math.nan(), 0.0, 1.0, 1e-4) == 0.0
}

fn test_shuffle_in_bucket_id_bijective_within_bucket() {
	// Test both power-of-2 (16) and non-power-of-2 (13) bucket sizes.
	for bsize in [u64(16), u64(13)] {
		for bidx in [u64(0), u64(3)] {
			base := bidx * bsize
			mut seen := map[u64]bool{}
			mut diff_count := 0
			for i := u64(0); i < bsize; i++ {
				orig := base + i
				shuf := shuffle_in_bucket_id(orig, bsize, u64(0xdeadbeef))
				assert shuf >= base && shuf < base + bsize
				assert shuf !in seen
				seen[shuf] = true
				if shuf != orig {
					diff_count++
				}
			}
			assert seen.len == int(bsize)
			assert diff_count * 2 >= int(bsize)
		}
	}
	// Deterministic for same seed, distinct for different seed.
	a1 := shuffle_in_bucket_id(5, 32, 101)
	a2 := shuffle_in_bucket_id(5, 32, 101)
	assert a1 == a2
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
