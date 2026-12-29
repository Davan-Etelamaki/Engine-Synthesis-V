// Scope: Real `-d cuda` GPU proof for optional main-model S+W+delta sink+ring KV mode.
// Targets: kv.kv_sink_ring_phys_slot, validate_main_sink_ring_config,
//   Qwen4ExpModel.resolve_sink_ring_step, Qwen4ExpModel.rollback_sink_ring.
// Invariants: flat allocated KV bytes across L=4*(S+W), bit-identical sink slots [0,S),
//   phys_slot % 4 == logical_pos % 4, rollback k<=delta-1 preserves oldest window entry,
//   GDN no-op, NaN poison + 256 B canaries, SWA/verify-stride/delta=0/sink=0 checks.
// Roofline: metadata/DMA control-plane KV slot copy verification (O(L) H2D/D2H).
module qwen4

import cuda
import kv.core
import math
import model.qwen4.infra
import model.qwen4.runtime as q4rt

const sr_test_can_f32 = 64 // 256 B head & tail canary
const sr_test_can_val = f32(-123456.25)

fn sr_test_token_val(pos int, d int) f32 {
	return f32(pos + 1) * f32(0.5) + f32(d) * f32(0.125)
}

fn sr_test_alloc_kv_ring(cap int, dim int) (voidptr, []f32) {
	elems := cap * dim
	total := elems + 2 * sr_test_can_f32
	mut host_poison := []f32{len: total, init: f32(math.nan())}
	for c := 0; c < sr_test_can_f32; c++ {
		host_poison[c] = sr_test_can_val
		host_poison[sr_test_can_f32 + elems + c] = sr_test_can_val
	}
	d_buf := cuda.malloc_device(u64(total * 4)) or { panic(err) }
	assert cuda.memcpy_sync(d_buf, host_poison.data, u64(total * 4),
		cuda.cuda_memcpy_host_to_device) == 0
	return d_buf, host_poison
}

fn sr_test_check_canaries(buf []f32, elems int) {
	for c := 0; c < sr_test_can_f32; c++ {
		assert buf[c] == sr_test_can_val, 'head canary corrupted at ${c}'
		assert buf[sr_test_can_f32 + elems + c] == sr_test_can_val, 'tail canary corrupted at ${c}'
	}
}

fn test_main_sink_ring_flat_prefill_wrap_rollback_and_gdn_noop_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	sink_s := 8
	win_w := 16
	delta := 4
	cap := sink_s + win_w + delta // 28
	dim := 8
	bps := u64(dim * 4)
	elems := cap * dim

	mut m := Qwen4ExpModel{
		host_kv_stager: &q4rt.HostKvStager{
			main_sink_ring: infra.MainSinkRingConfig{
				enabled:           true
				sink_slots:        sink_s
				window_slots:      win_w
				rollback_slack:    delta
				model_swa_window:  cap
				max_verify_stride: delta - 1
			}
		}
	}
	d_kv, poison := sr_test_alloc_kv_ring(cap, dim)
	defer {
		cuda.free_device(d_kv)
	}

	// Chunked prefill L = 4 * (S + W) = 96 tokens in chunks of 8.
	total_len := 4 * (sink_s + win_w)
	chunk := 8
	mut expected_bytes := u64(0)
	mut prev_rope := -1
	mut row := []f32{len: dim}
	for base := 0; base < total_len; base += chunk {
		mut log_pos := []int{cap: chunk}
		for i := 0; i < chunk; i++ {
			log_pos << base + i
		}
		phys, rope := m.resolve_sink_ring_step(.qsa_full_attention, log_pos, bps) or {
			assert false, 'resolve_sink_ring_step failed at base=${base}: ${err}'
			return
		}
		if base == 0 {
			expected_bytes = u64(cap) * bps
		}
		// (a) Flat allocated KV bytes (delta_bytes == 0 across wrap).
		assert m.host_kv_stager.main_sink_ring_state.allocated_bytes == expected_bytes
		assert m.host_kv_stager.main_sink_ring_state.active_cap == cap
		assert phys.len == chunk && rope.len == chunk
		for i := 0; i < chunk; i++ {
			lp := log_pos[i]
			// (c) Page alignment invariant & strictly monotonic RoPE logical positions.
			assert phys[i] % 4 == lp % 4
			assert phys[i] >= 0 && phys[i] < cap
			assert rope[i] == lp && rope[i] > prev_rope
			prev_rope = rope[i]
			for d := 0; d < dim; d++ {
				row[d] = sr_test_token_val(lp, d)
			}
			dst := unsafe { voidptr(u64(d_kv) + u64((sr_test_can_f32 + phys[i] * dim) * 4)) }
			assert cuda.memcpy_sync(dst, row.data, bps, cuda.cuda_memcpy_host_to_device) == 0
		}
		// (e) Explicit GDN/SSM layer no-op leaves state and allocation untouched.
		gdn_phys, gdn_rope := m.resolve_sink_ring_step(.gated_delta_net, log_pos, bps) or {
			assert false, 'GDN no-op failed: ${err}'
			return
		}
		assert gdn_phys.len == 0 && gdn_rope == log_pos
		assert m.host_kv_stager.main_sink_ring_state.allocated_bytes == expected_bytes
		assert m.host_kv_stager.main_sink_ring_state.logical_cursor == base + chunk
	}

	// D2H readback: check canaries and (b) sink slots [0, S) bit-identical post-wrap.
	mut h_kv := []f32{len: poison.len}
	assert cuda.memcpy_sync(h_kv.data, d_kv, u64(h_kv.len * 4),
		cuda.cuda_memcpy_device_to_host) == 0
	sr_test_check_canaries(h_kv, elems)
	for s_idx := 0; s_idx < sink_s; s_idx++ {
		for d := 0; d < dim; d++ {
			got := h_kv[sr_test_can_f32 + s_idx * dim + d]
			want := sr_test_token_val(s_idx, d)
			assert math.f32_bits(got) == math.f32_bits(want), 'sink[${s_idx},${d}] mutated: got=${got} want=${want}'
		}
	}

	// (d) Rollback k = delta - 1 = 3 restores cursor and preserves oldest valid window entry.
	cursor_before := m.host_kv_stager.main_sink_ring_state.logical_cursor
	oldest_valid_pos := cursor_before - win_w
	oldest_phys := core.kv_sink_ring_phys_slot(oldest_valid_pos, sink_s, win_w, delta) or {
		assert false, 'oldest phys failed: ${err}'
		return
	}
	k := delta - 1
	restored := m.rollback_sink_ring(k) or {
		assert false, 'rollback_sink_ring(${k}) failed: ${err}'
		return
	}
	assert restored == cursor_before - k
	mut replay_pos := []int{cap: k}
	for i := 0; i < k; i++ {
		replay_pos << restored + i
	}
	replay_phys, _ := m.resolve_sink_ring_step(.qsa_full_attention, replay_pos, bps) or {
		assert false, 'post-rollback step failed: ${err}'
		return
	}
	for i := 0; i < k; i++ {
		assert replay_phys[i] != oldest_phys
		for d := 0; d < dim; d++ {
			row[d] = sr_test_token_val(replay_pos[i] + 1000, d)
		}
		dst := unsafe { voidptr(u64(d_kv) + u64((sr_test_can_f32 + replay_phys[i] * dim) * 4)) }
		assert cuda.memcpy_sync(dst, row.data, bps, cuda.cuda_memcpy_host_to_device) == 0
	}
	assert cuda.memcpy_sync(h_kv.data, d_kv, u64(h_kv.len * 4),
		cuda.cuda_memcpy_device_to_host) == 0
	sr_test_check_canaries(h_kv, elems)
	for d := 0; d < dim; d++ {
		got := h_kv[sr_test_can_f32 + oldest_phys * dim + d]
		want := sr_test_token_val(oldest_valid_pos, d)
		assert math.f32_bits(got) == math.f32_bits(want), 'oldest valid entry clobbered at d=${d}'
	}

	// Refuse rollback k == delta (must be <= delta - 1).
	if _ := m.rollback_sink_ring(delta) {
		assert false, 'rollback_sink_ring(delta) must fail closed'
	}
}

fn test_main_sink_ring_guards_and_sabotage_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// (f) Refuse S+W+delta > model_swa_window and max_verify_stride >= delta.
	if _ := infra.validate_main_sink_ring_config(infra.MainSinkRingConfig{
		enabled:          true
		sink_slots:       8
		window_slots:     16
		rollback_slack:   4
		model_swa_window: 24
	}) {
		assert false, 'must refuse S+W+delta > model_swa_window'
	}
	if _ := infra.validate_main_sink_ring_config(infra.MainSinkRingConfig{
		enabled:           true
		sink_slots:        8
		window_slots:      16
		rollback_slack:    4
		max_verify_stride: 4
	}) {
		assert false, 'must refuse max_verify_stride >= rollback_slack'
	}
	// Sabotage 1: delta = 0 must fail closed.
	if _ := infra.validate_main_sink_ring_config(infra.MainSinkRingConfig{
		enabled:        true
		sink_slots:     8
		window_slots:   16
		rollback_slack: 0
	}) {
		assert false, 'must refuse rollback_slack == 0'
	}
	if _ := core.kv_sink_ring_phys_slot(0, 8, 16, 0) {
		assert false, 'kv_sink_ring_phys_slot must refuse delta == 0'
	}
	// Sabotage 2: unpinned sink (sink_slots = 0) wraps onto slot 0 and breaks bit-identity.
	dim := 4
	win_w := 16
	delta := 4
	cap := win_w + delta // 20
	elems := cap * dim
	d_sab, poison := sr_test_alloc_kv_ring(cap, dim)
	defer {
		cuda.free_device(d_sab)
	}
	mut row := []f32{len: dim}
	for lp := 0; lp < 2 * cap; lp++ {
		p := core.kv_sink_ring_phys_slot(lp, 0, win_w, delta) or {
			assert false, 'unexpected unpinned slot err: ${err}'
			return
		}
		for d := 0; d < dim; d++ {
			row[d] = sr_test_token_val(lp, d)
		}
		dst := unsafe { voidptr(u64(d_sab) + u64((sr_test_can_f32 + p * dim) * 4)) }
		assert cuda.memcpy_sync(dst, row.data, u64(dim * 4), cuda.cuda_memcpy_host_to_device) == 0
	}
	mut h_sab := []f32{len: poison.len}
	assert cuda.memcpy_sync(h_sab.data, d_sab, u64(h_sab.len * 4),
		cuda.cuda_memcpy_device_to_host) == 0
	sr_test_check_canaries(h_sab, elems)
	assert math.f32_bits(h_sab[sr_test_can_f32]) != math.f32_bits(sr_test_token_val(0, 0)), 'unpinned sink must overwrite slot 0 (sabotage check)'
}
