module runtime

// Scope: 64 MiB chunked weight arena allocation lifecycle, multi-chunk growth,
// oversized tensor chunks, utilization math, and weight_arena_stats accessor.
// Targets: weight_arena_stats, ChunkedWeightArena.alloc, ChunkedWeightArena.free_all.
// Invariants: stats equal live chunk/total_alloced/total_used/used/alloced;
// allocate/validate/reuse across growth boundaries then clean reset on free_all.

import cuda
import loader.runtime as loader_rt
import math
import model.qwen4.infra

fn wa_alloc_fails(mut wa ChunkedWeightArena) bool {
	_, _, _ := wa.alloc(0) or { return true }
	return false
}

fn wa_check_stats(m &Qwen4Arenas, want_chunks int, want_alloced u64, want_used u64) {
	chunks, alloced, used, util := m.weight_arena_stats()
	assert chunks == want_chunks
	assert alloced == want_alloced
	assert used == want_used
	if want_alloced == 0 {
		assert util == 0.0
	} else {
		assert math.abs(util - f64(want_used) / f64(want_alloced)) <= 1e-12
	}
}

fn test_weight_arena_stats_growth_boundaries_and_free_all() {
	mut m := Qwen4Arenas{}
	m.weight_arena = new_chunked_weight_arena(4096, true)
	assert m.weight_arena.chunk_bytes == 4096
	assert m.weight_arena.align_bytes == 256
	assert m.weight_arena.dry_run == true
	// Fresh arena: zero chunks/bytes/utilization.
	wa_check_stats(m, 0, 0, 0)

	// First allocation uses a fresh 4096-byte chunk.
	c0, o0, p0 := m.weight_arena.alloc(1000) or { panic(err) }
	assert c0 == 0
	assert o0 == 0
	assert p0 != unsafe { nil }
	wa_check_stats(m, 1, 4096, 1000)
	assert m.weight_arena.alloc_count == 1

	// Align 1000 -> 1024; 1024 + 2000 = 3024 <= 4096 reuses chunk 0.
	c1, o1, p1 := m.weight_arena.alloc(2000) or { panic(err) }
	assert c1 == 0
	assert o1 == 1024
	assert p1 == unsafe { voidptr(u64(p0) + 1024) }
	wa_check_stats(m, 1, 4096, 3000)
	assert m.weight_arena.alloc_count == 2

	// Align 3024 -> 3072; 3072 + 1500 = 4572 > 4096 triggers a second chunk.
	c2, o2, p2 := m.weight_arena.alloc(1500) or { panic(err) }
	assert c2 == 1
	assert o2 == 0
	assert p2 != unsafe { nil }
	assert p2 != p0
	wa_check_stats(m, 2, 8192, 4500)
	assert m.weight_arena.alloc_count == 3

	// Oversized (10000 > chunk_bytes) allocation gets its own aligned chunk capacity.
	c3, o3, p3 := m.weight_arena.alloc(10000) or { panic(err) }
	assert c3 == 2
	assert o3 == 0
	assert p3 != unsafe { nil }
	assert p3 != p2
	assert m.weight_arena.chunks[2].capacity == 10240
	assert m.weight_arena.chunks[2].used == 10000
	// total_alloced = 4096 + 4096 + 10240 = 18432; used = 1000 + 2000 + 1500 + 10000.
	wa_check_stats(m, 3, 18432, 14500)
	assert m.weight_arena.alloc_count == 4

	// Next-fit back into chunk 2: align 10000 -> 10240; 10240 + 1 > 10240 -> new chunk.
	c4, o4, _ := m.weight_arena.alloc(256) or { panic(err) }
	assert c4 == 3
	assert o4 == 0
	wa_check_stats(m, 4, 22528, 14756)

	// Zero-byte allocation fails closed and does not alter stats.
	assert wa_alloc_fails(mut m.weight_arena), 'zero-byte alloc must fail'
	wa_check_stats(m, 4, 22528, 14756)
	assert m.weight_arena.alloc_count == 5

	// free_all resets every counter and chunk; reuse afterwards starts from chunk 0.
	m.weight_arena.free_all()
	wa_check_stats(m, 0, 0, 0)
	assert m.weight_arena.alloc_count == 0
	assert m.weight_arena.chunks.len == 0
	c5, o5, p5 := m.weight_arena.alloc(512) or { panic(err) }
	assert c5 == 0
	assert o5 == 0
	assert p5 != unsafe { nil }
	wa_check_stats(m, 1, 4096, 512)
	assert m.weight_arena.alloc_count == 1

	// Repeated free_all is idempotent.
	m.weight_arena.free_all()
	m.weight_arena.free_all()
	wa_check_stats(m, 0, 0, 0)

	// Sub-4KiB requested chunk size falls back to the default 64MiB chunk size.
	tiny := new_chunked_weight_arena(1024, true)
	assert tiny.chunk_bytes == default_weight_arena_chunk_bytes
	// Boundary 4096 is honored as-is.
	assert new_chunked_weight_arena(4096, true).chunk_bytes == 4096
	assert new_chunked_weight_arena(8192, true).chunk_bytes == 8192
}

fn test_weight_arena_stats_utilization_exact_fraction() {
	mut m := Qwen4Arenas{}
	m.weight_arena = new_chunked_weight_arena(8192, true)
	// 2048 + 2048 in one 8192 chunk: utilization = 4096/8192 = 0.5 exactly.
	m.weight_arena.alloc(2048) or { panic(err) }
	m.weight_arena.alloc(2048) or { panic(err) }
	wa_check_stats(m, 1, 8192, 4096)
	_, _, _, util := m.weight_arena_stats()
	assert util == 0.5
	// utilization() helper agrees with the stats accessor.
	assert m.weight_arena.utilization() == 0.5
	// A zero-capacity/empty arena reports utilization 0.0 (no divide-by-zero).
	empty := new_chunked_weight_arena(4096, true)
	assert empty.utilization() == 0.0
}

fn test_runtime_arenas_buffers_mtp_and_state_dry_run_coverage() {
	assert align_up_256(0) == u64(0)
	assert align_up_256(1) == u64(256)
	assert align_up_256(256) == u64(256)
	assert align_up_256(257) == u64(512)

	mut a := &Qwen4Arenas{
		device_arena: loader_rt.DeviceArena{
			dry_run: true
		}
	}
	assert a.act_region_size() > u64(0)
	assert a.model_dims().hidden_dim > 0
	a.set_mtp_max_kv_slots(0, 64)
	assert a.mtp_max_kv_slots_for(0) == 64
	a.ensure_optional_host_uva_caches() or { panic(err) }
	a.ensure_verify_ring()
	a.ensure_proj_keep_arena(4)
	a.ensure_deltalog_buffers(4)
	assert !a.ensure_lm_head_screen(0, 0)
	assert !a.ensure_hydragen_scratch(0, 0, 0)
	assert !a.ensure_async_attn_state(0)
	assert a.async_attn_y_buf(0, 0, 0) == unsafe { nil }
	a.reset_async_attn_slot(0)
	a.mark_compute_stream_synced()
	assert !a.ensure_qsa_indexer_buffers(0, 0, 0)
	assert !a.ensure_specache_buffers(0, 0, 0)
	assert !a.ensure_photon_fine_ring(0, 0, 0)
	assert !a.ensure_pillar_buffers(0)
	assert !a.ensure_srh_scores_buffer(0)
	assert !a.ensure_screen_batch_buffers(0, 0)
	a.stage_aux_h2d_async(unsafe { nil }, unsafe { nil }, u64(0)) or { panic(err) }
	ptr_m, half_m := a.acquire_step_meta_pinned(u64(0)) or { panic(err) }
	assert ptr_m == unsafe { nil } && (half_m == 0 || half_m == 1)
	a.release_step_meta_pinned(-1)
	if !cuda.is_cuda_enabled() {
		if _ := a.malloc_device_reclaim(u64(16)) {
			assert false, 'malloc_device_reclaim must fail without CUDA'
		}
	}

	mut rt := &Qwen4MtpRuntime{
		arenas: a
	}
	_, _, ok_sl := unsafe { rt.ensure_mtp_dynamic_shortlist(0, 0) }
	assert !ok_sl
	assert !rt.ensure_draft_lm32k(0, 0)
	rt.mirror_mtp_sealkv_if_pending() or { panic(err) }
	rt.set_mtp_kv_len(0, 9)
	assert rt.mtp_kv_len(0) == 9
	rt.free_hot_cache()
	rt.free_pop_pinned()

	mut stager := &HostKvStager{
		arenas: a
	}
	stager.sync_sink_ring_rehydrate_hook(0) or { panic(err) }

	mut sb := &Qwen4SlotBank{
		arenas: a
		mtp_rt: rt
	}
	sb.sync_ple_slot_hist_to_gpu(0)

	mut wl := &Qwen4WeightLoader{
		arenas: a
	}
	mut sl := loader_rt.ShardLoader{
		dry_run: true
	}
	lin := wl.load_linear_first(mut sl, []string{})
	assert lin.w == unsafe { nil }
}

fn test_two_pass_vram_arena_measure_aligned_pass_guard() {
	mut arena := new_two_pass_vram_arena()
	off := arena.measure_aligned('slice0', 128, 256) or { panic(err) }
	assert off == 0
	total := arena.finalize_measure() or { panic(err) }
	assert total == 256
	// Switch into .bind pass so measure_aligned must fail closed.
	mut backing := []u8{len: int(total)}
	arena.begin_bind(backing.data) or { panic(err) }
	if _ := arena.measure_aligned('slice_bad', 128, 256) {
		assert false, 'measure_aligned must fail outside .measure pass'
	}
	arena.begin_measure()
	off2 := arena.measure_aligned('slice1', 64, 64) or { panic(err) }
	assert off2 == 0
}

fn test_mark_compute_stream_synced_only_disarms_matching_stream() {
	mut a := &Qwen4Arenas{
		device_arena: loader_rt.DeviceArena{
			dry_run: true
		}
	}
	s0 := cuda.Stream(unsafe { voidptr(u64(0x1001)) })
	s1 := cuda.Stream(unsafe { voidptr(u64(0x2002)) })
	a.pinned.step_meta_ev_armed[0] = true
	a.pinned.step_meta_ev_armed[1] = true
	// Slot 0 recorded on s0 (compute), slot 1 on s1 (e.g., nc_eng), slot 2 on nil/default.
	a.aux_ring.armed[0] = true
	a.aux_ring.armed_stream[0] = voidptr(s0)
	a.aux_ring.armed[1] = true
	a.aux_ring.armed_stream[1] = voidptr(s1)
	a.aux_ring.armed[2] = true
	a.aux_ring.armed_stream[2] = unsafe { nil }

	a.streams = cuda.StreamPair{
		compute: s0
	}
	a.mark_compute_stream_synced()
	assert !a.pinned.step_meta_ev_armed[0]
	assert !a.pinned.step_meta_ev_armed[1]
	assert !a.aux_ring.armed[0]
	assert a.aux_ring.armed_stream[0] == unsafe { nil }
	assert a.aux_ring.armed[1]
	assert a.aux_ring.armed_stream[1] == voidptr(s1)
	assert a.aux_ring.armed[2]

	// Syncing s1 disarms slot 1 only; nil/default slot 2 stays armed.
	a.streams = cuda.StreamPair{
		compute: s1
	}
	a.mark_compute_stream_synced()
	assert !a.aux_ring.armed[1]
	assert a.aux_ring.armed_stream[1] == unsafe { nil }
	assert a.aux_ring.armed[2]

	// Syncing default stream (nil) disarms slot 2.
	a.streams = cuda.StreamPair{
		compute: cuda.Stream(unsafe { nil })
	}
	a.mark_compute_stream_synced()
	assert !a.aux_ring.armed[2]
	assert a.aux_ring.armed_stream[2] == unsafe { nil }
}

fn test_checked_u64_math_boundaries() {
	max_u := ~u64(0)

	// mul_u64_checked: zeros, identity, exact boundary, and overflow cases.
	v_05, ok_05 := mul_u64_checked(0, 5)
	assert ok_05 && v_05 == 0
	v_50, ok_50 := mul_u64_checked(5, 0)
	assert ok_50 && v_50 == 0
	v_00, ok_00 := mul_u64_checked(0, 0)
	assert ok_00 && v_00 == 0
	v_norm, ok_norm := mul_u64_checked(7, 13)
	assert ok_norm && v_norm == 91
	v_id, ok_id := mul_u64_checked(max_u, 1)
	assert ok_id && v_id == max_u
	v_edge_ok, ok_edge_ok := mul_u64_checked(u64(1) << 32, (u64(1) << 32) - 1)
	assert ok_edge_ok && v_edge_ok == (u64(1) << 32) * ((u64(1) << 32) - 1)
	v_ov1, ok_ov1 := mul_u64_checked(max_u, 2)
	assert !ok_ov1 && v_ov1 == 0
	v_ov2, ok_ov2 := mul_u64_checked(u64(1) << 32, u64(1) << 32)
	assert !ok_ov2 && v_ov2 == 0

	// align_up_256_checked: 0/1/255/256/257 and overflow boundary near max_u64.
	a0, ok_a0 := align_up_256_checked(0)
	assert ok_a0 && a0 == 0
	a1, ok_a1 := align_up_256_checked(1)
	assert ok_a1 && a1 == 256
	a255, ok_a255 := align_up_256_checked(255)
	assert ok_a255 && a255 == 256
	a256, ok_a256 := align_up_256_checked(256)
	assert ok_a256 && a256 == 256
	a257, ok_a257 := align_up_256_checked(257)
	assert ok_a257 && a257 == 512
	a_max_ok, ok_a_max_ok := align_up_256_checked(max_u - 255)
	assert ok_a_max_ok && a_max_ok == max_u - 255
	a_max_ov1, ok_a_max_ov1 := align_up_256_checked(max_u - 254)
	assert !ok_a_max_ov1 && a_max_ov1 == 0
	a_max_ov2, ok_a_max_ov2 := align_up_256_checked(max_u)
	assert !ok_a_max_ov2 && a_max_ov2 == 0
}

fn test_photon_layout_helpers_boundaries_and_overflow() {
	max_i := int(0x7fffffff)

	// photon_fine_ring_layout: 0, -1, 1 for every arg.
	for bad in [
		[0, 1, 1, 1],
		[-1, 1, 1, 1],
		[1, 0, 1, 1],
		[1, -1, 1, 1],
		[1, 1, 0, 1],
		[1, 1, -1, 1],
		[1, 1, 1, 0],
		[1, 1, 1, -1],
	] {
		ls, pl, nd, ok := photon_fine_ring_layout(bad[0], bad[1], bad[2], bad[3])
		assert !ok && ls == 0 && pl == 0 && nd == 0
	}
	// Minimum valid (1, 1, 1, 1): raw=2 -> aligned=256, plane=256, need=512.
	ls1, pl1, nd1, ok1 := photon_fine_ring_layout(1, 1, 1, 1)
	assert ok1 && ls1 == 256 && pl1 == 256 && nd1 == 512
	// Non-256-aligned normal case: (3, 5, 2, 65): raw=5*2*65*2=1300 -> 1536, plane=4608, need=9216.
	ls2, pl2, nd2, ok2 := photon_fine_ring_layout(3, 5, 2, 65)
	assert ok2 && ls2 == 1536 && pl2 == 4608 && nd2 == 9216
	// Overflow cases.
	_, _, _, ok_fov1 := photon_fine_ring_layout(2, max_i, max_i, 4)
	assert !ok_fov1
	_, _, _, ok_fov2 := photon_fine_ring_layout(2, 0x40000000, 0x40000000, 8)
	assert !ok_fov2
	_, _, _, ok_fov3 := photon_fine_ring_layout(max_i, max_i, 0x10000, 1)
	assert !ok_fov3

	// photon_lse_total_layout: 0, -1, 1 for every arg.
	for bad in [
		[0, 1, 1],
		[-1, 1, 1],
		[1, 0, 1],
		[1, -1, 1],
		[1, 1, 0],
		[1, 1, -1],
	] {
		ls, nd, ok := photon_lse_total_layout(bad[0], bad[1], bad[2])
		assert !ok && ls == 0 && nd == 0
	}
	// Minimum valid (1, 1, 1): raw=4 -> aligned=256, need=256.
	els1, end1, eok1 := photon_lse_total_layout(1, 1, 1)
	assert eok1 && els1 == 256 && end1 == 256
	// Non-256-aligned normal case: (3, 2, 33): raw=264 -> 512, need=1536.
	els2, end2, eok2 := photon_lse_total_layout(3, 2, 33)
	assert eok2 && els2 == 512 && end2 == 1536
	// Overflow case.
	_, _, eok_ov := photon_lse_total_layout(max_i, max_i, max_i)
	assert !eok_ov

	// photon_log_m_eff_layout: 0, -1, 1 for every arg + preserve_chunks bounds.
	for bad in [
		[0, 1, 1, 0],
		[-1, 1, 1, 0],
		[1, 0, 1, 0],
		[1, -1, 1, 0],
		[1, 1, 0, 0],
		[1, 1, -1, 0],
		[1, 4, 2, -1],
		[1, 4, 2, 5],
	] {
		sb, nd, cb, ok := photon_log_m_eff_layout(bad[0], bad[1], bad[2], bad[3])
		assert !ok && sb == 0 && nd == 0 && cb == 0
	}
	// preserve_chunks == 0 -> copy_b == 0.
	sb0, nd0, cb0, ok0 := photon_log_m_eff_layout(1, 1, 1, 0)
	assert ok0 && sb0 == 4 && nd0 == 256 && cb0 == 0
	// preserve_chunks == num_chunks -> copy_b == stride_b.
	sbf, ndf, cbf, okf := photon_log_m_eff_layout(3, 5, 2, 5)
	assert okf && sbf == 40 && ndf == 256 && cbf == 40
	// Non-256-aligned total rounding up: (3, 17, 2, 4): stride=136, total=408 -> 512, copy=32.
	sbm, ndm, cbm, okm := photon_log_m_eff_layout(3, 17, 2, 4)
	assert okm && sbm == 136 && ndm == 512 && cbm == 32
	// Overflow case.
	_, _, _, ok_mov := photon_log_m_eff_layout(max_i, max_i, max_i, 0)
	assert !ok_mov
}

fn test_arena_buf_reusable_and_async_attn_y_buf_bounds() {
	base := unsafe { voidptr(u64(0x10000)) }
	// exact_dims == true: requires non-nil base, cur_bytes >= req_bytes, and exact dim1/dim2 match.
	assert !arena_buf_reusable(unsafe { nil }, 100, 100, 4, 4, 8, 8, true)
	assert !arena_buf_reusable(base, 99, 100, 4, 4, 8, 8, true)
	assert arena_buf_reusable(base, 100, 100, 4, 4, 8, 8, true)
	assert !arena_buf_reusable(base, 100, 100, 3, 4, 8, 8, true)
	assert !arena_buf_reusable(base, 100, 100, 5, 4, 8, 8, true)
	assert !arena_buf_reusable(base, 100, 100, 4, 4, 7, 8, true)
	assert !arena_buf_reusable(base, 100, 100, 4, 4, 9, 8, true)
	// exact_dims == false: allows >= for both dims, rejects < on either dim.
	assert arena_buf_reusable(base, 100, 100, 4, 4, 8, 8, false)
	assert arena_buf_reusable(base, 128, 100, 5, 4, 9, 8, false)
	assert !arena_buf_reusable(base, 100, 100, 3, 4, 8, 8, false)
	assert !arena_buf_reusable(base, 100, 100, 4, 4, 7, 8, false)
	assert !arena_buf_reusable(unsafe { nil }, 128, 100, 5, 4, 9, 8, false)
	assert !arena_buf_reusable(base, 99, 100, 5, 4, 9, 8, false)

	// async_attn_y_buf: valid 2x3x2 ping-pong buffer (hidden_dim=16 -> slot_bytes=32, total=384).
	slot_b := u64(16) * 2
	total_b := u64(2 * 3 * 2) * slot_b
	mut a := &Qwen4Arenas{
		async_attn: infra.AsyncAttnState{
			buf_base:   base
			buf_bytes:  total_b
			max_slots:  2
			num_qsa:    3
			hidden_dim: 16
		}
	}
	assert a.async_attn_y_buf(0, 0, 0) == base
	last_off := u64((1 * 3 + 2) * 2 + 1) * slot_b
	assert a.async_attn_y_buf(1, 2, 1) == unsafe { voidptr(u64(base) + last_off) }
	// Out-of-range indices and invalid state return nil.
	assert a.async_attn_y_buf(-1, 0, 0) == unsafe { nil }
	assert a.async_attn_y_buf(2, 0, 0) == unsafe { nil }
	assert a.async_attn_y_buf(0, -1, 0) == unsafe { nil }
	assert a.async_attn_y_buf(0, 3, 0) == unsafe { nil }
	// Truncated buf_bytes: 1 byte shorter than full last slot, and 1 byte shorter than 1 slot.
	a.async_attn.buf_bytes = last_off + slot_b - 1
	assert a.async_attn_y_buf(1, 2, 1) == unsafe { nil }
	assert a.async_attn_y_buf(0, 0, 0) == base
	a.async_attn.buf_bytes = slot_b - 1
	assert a.async_attn_y_buf(0, 0, 0) == unsafe { nil }
	a.async_attn.buf_bytes = slot_b
	assert a.async_attn_y_buf(0, 0, 0) == base
	// Zero hidden_dim and nil base return nil.
	a.async_attn.buf_bytes = total_b
	a.async_attn.hidden_dim = 0
	assert a.async_attn_y_buf(0, 0, 0) == unsafe { nil }
	a.async_attn.hidden_dim = 16
	a.async_attn.buf_base = unsafe { nil }
	assert a.async_attn_y_buf(0, 0, 0) == unsafe { nil }
}

fn test_two_pass_vram_arena_verified_base_ptr_guards() {
	base := unsafe { voidptr(u64(0x20000000)) }
	mut va := new_two_pass_vram_arena()
	va.begin_measure()
	_ = va.measure_aligned('act', 512, 256) or { panic(err) }
	_ = va.finalize_measure() or { panic(err) }
	va.begin_bind(base) or { panic(err) }
	_ = va.bind_aligned('act', 512, 256) or { panic(err) }

	// Before assert_exact_fill(): exact_verified == false, pass == .bind.
	mut err_unverified := ''
	if _ := va.verified_base_ptr() {
		assert false, 'verified_base_ptr must fail before assert_exact_fill'
	} else {
		err_unverified = err.msg()
	}
	assert err_unverified.contains('before assert_exact_fill'), 'got: ${err_unverified}'

	// Outside .bind pass: exact_verified == true, pass == .measure.
	va_wrong_pass := TwoPassVramArena{
		pass:           .measure
		base_ptr:       base
		exact_verified: true
	}
	mut err_pass := ''
	if _ := va_wrong_pass.verified_base_ptr() {
		assert false, 'verified_base_ptr must fail outside bind pass'
	} else {
		err_pass = err.msg()
	}
	assert err_pass.contains('outside bind pass'), 'got: ${err_pass}'

	// After assert_exact_fill(): returns the exact bound base_ptr.
	va.assert_exact_fill() or { panic(err) }
	got := va.verified_base_ptr() or { panic(err) }
	assert got == base
}
