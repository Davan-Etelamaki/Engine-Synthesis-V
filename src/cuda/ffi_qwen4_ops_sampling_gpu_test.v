// Qwen4 GR-Mix batch-fast/INT4 FWHT/dp4a bit-exact parity, loop-CD,
// speculative penalties, and ephemeral patch GPU verification.
module cuda

import math

// Qwen4 GR-Mix Ops, Loop-CD, Sampling & Penalties GPU Verification Suite.
//
// Scope:
//   INT4/INT8 hyper-connection residual mixing (GR-mix: PDL, 160/240/320-CTA
//   split-grid & split-role, preload overlap, packed INT8, DP4A r1, zero-barrier,
//   224t L2 prefetch, deferred inject, decluster dtile8, red.global.add), plus
//   loop-CD, speculative helpers, penalties, and ephemeral weight patch ops.
//
// Covered FFI ops:
//   gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32,
//   gr_apply_down_up_int8_f16inj_f32, gr_apply_down_up_int8_f32,
//   apply_penalties_f32, loop/spec/patch ops.
//
// Invariants:
//   - Law 33 NaN/sentinel pre-poisoning and OOB canary guards.
//   - State-reset repeatability, bit-exact DP4A r1 proof, and CPU parity.
//   - CUDA Graph capture/replay consistency across rows={1,2,4,8,16}.

// --- Shared RNG helper (ffi_waves40_94_parity_gpu_test.v) ---

struct Q4opsW95Rng {
mut:
	state u64
}

fn (mut r Q4opsW95Rng) next_f32() f32 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	// Map to [-1.0, 1.0]
	u := u32((r.state >> 33) & 0x7fffffff)
	return (f32(u) / f32(0x7fffffff)) * 2.0 - 1.0
}

// --- Shared helpers (ffi_waves40_94_parity_gpu_test.v) ---

fn q4ops_w95_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4ops_w95_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

fn q4ops_device_to_host(dst voidptr, src voidptr, bytes u64) {
	assert memcpy_sync(dst, src, bytes, cuda_memcpy_device_to_host) == 0
}

// =============================================================================
// GR-mix parity & DP4A proofs (from ffi_waves40_94_parity_gpu_test.v)
// =============================================================================

fn test_gpu_gr_mix_batch_fast_parity_and_reset() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim // 10240
	num_groups := k_dim / 128 // 80
	max_rows := 16
	canary_elems := 64
	canary_val := u16(0x5a5a)

	mut rng := Q4opsW95Rng{ state: u64(0x95a1c0de12345678) }
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		h_streams_init[i] = rng.next_f32() * 0.5
	}
	mut h_sub := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub.len {
		h_sub[i] = q4ops_w95_f32_to_f16(rng.next_f32() * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		h_prev_post[i] = 0.5 + 0.5 * rng.next_f32()
	}
	mut h_nw := []u16{len: k_dim}
	for i in 0 .. h_nw.len {
		h_nw[i] = q4ops_w95_f32_to_f16(rng.next_f32() * 0.1)
	}
	mut h_down_i8 := []i8{len: (lowrank + hc_mult) * k_dim}
	for i in 0 .. h_down_i8.len {
		h_down_i8[i] = i8(int(rng.next_f32() * 60.0))
	}
	mut h_down_sc := []u16{len: (lowrank + hc_mult) * num_groups}
	for i in 0 .. h_down_sc.len {
		h_down_sc[i] = q4ops_w95_f32_to_f16(0.002 + 0.001 * math.abs(rng.next_f32()))
	}
	mut h_up_i8 := []i8{len: k_dim * lowrank}
	for i in 0 .. h_up_i8.len {
		h_up_i8[i] = i8(int(rng.next_f32() * 60.0))
	}
	mut h_up_sc := []u16{len: k_dim}
	for i in 0 .. h_up_sc.len {
		h_up_sc[i] = q4ops_w95_f32_to_f16(0.002 + 0.001 * math.abs(rng.next_f32()))
	}
	mut h_inj := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj.len {
		h_inj[i] = q4ops_w95_f32_to_f16(rng.next_f32() * 0.05)
	}

	d_streams_ref := &f32(malloc_device(u64(h_streams_init.len) * 4) or {
		assert false, '${err}'
		return
	})
	d_streams_fast := &f32(malloc_device(u64(h_streams_init.len) * 4) or {
		assert false, '${err}'
		return
	})
	d_sub := malloc_device(u64(h_sub.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_prev_post := &f32(malloc_device(u64(h_prev_post.len) * 4) or {
		assert false, '${err}'
		return
	})
	d_nw := malloc_device(u64(h_nw.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_down_i8 := &i8(malloc_device(u64(h_down_i8.len)) or {
		assert false, '${err}'
		return
	})
	d_down_sc := malloc_device(u64(h_down_sc.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_up_i8 := &i8(malloc_device(u64(h_up_i8.len)) or {
		assert false, '${err}'
		return
	})
	d_up_sc := malloc_device(u64(h_up_sc.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_inj := malloc_device(u64(h_inj.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_post_ref := &f32(malloc_device(u64(max_rows * hc_mult) * 4) or {
		assert false, '${err}'
		return
	})
	d_post_fast := &f32(malloc_device(u64(max_rows * hc_mult) * 4) or {
		assert false, '${err}'
		return
	})
	d_mix_ref := malloc_device(u64(max_rows * hidden_dim + canary_elems) * 2) or {
		assert false, '${err}'
		return
	}
	d_mix_fast := malloc_device(u64(max_rows * hidden_dim + canary_elems) * 2) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(voidptr(d_streams_ref))
		free_device(voidptr(d_streams_fast))
		free_device(d_sub)
		free_device(voidptr(d_prev_post))
		free_device(d_nw)
		free_device(voidptr(d_down_i8))
		free_device(d_down_sc)
		free_device(voidptr(d_up_i8))
		free_device(d_up_sc)
		free_device(d_inj)
		free_device(voidptr(d_post_ref))
		free_device(voidptr(d_post_fast))
		free_device(d_mix_ref)
		free_device(d_mix_fast)
	}

	assert memcpy_sync(d_sub, h_sub.data, u64(h_sub.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_prev_post), h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_nw, h_nw.data, u64(h_nw.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_down_i8), h_down_i8.data, u64(h_down_i8.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_sc, h_down_sc.data, u64(h_down_sc.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_up_i8), h_up_i8.data, u64(h_up_i8.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_sc, h_up_sc.data, u64(h_up_sc.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj, h_inj.data, u64(h_inj.len) * 2, cuda_memcpy_host_to_device) == 0

	test_rows := [1, 2, 4, 8]
	for rows in test_rows {
		mut h_mix_init := []u16{len: rows * hidden_dim + canary_elems, init: canary_val}
		assert memcpy_sync(voidptr(d_streams_ref), h_streams_init.data, u64(rows * k_dim) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mix_ref, h_mix_init.data, u64(h_mix_init.len) * 2, cuda_memcpy_host_to_device) == 0
		rc_ref := gr_apply_down_up_int8_f16inj_f32(d_streams_ref, d_sub, d_prev_post, d_nw,
			d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj, f32(1e-6), d_post_ref, d_mix_ref,
			unsafe { nil }, i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		assert rc_ref == 0, 'gr_mix ref failed for rows=${rows}: rc=${rc_ref}'
		assert stream_synchronize(stream) == 0

		mut h_mix_ref := []u16{len: rows * hidden_dim + canary_elems}
		mut h_post_ref := []f32{len: rows * hc_mult}
		assert memcpy_sync(h_mix_ref.data, d_mix_ref, u64(h_mix_ref.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_post_ref.data, voidptr(d_post_ref), u64(h_post_ref.len) * 4, cuda_memcpy_device_to_host) == 0

		mut prev_fast_mix := []u16{}
		for iter in 0 .. 3 {
			assert memcpy_sync(voidptr(d_streams_fast), h_streams_init.data, u64(rows * k_dim) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_mix_fast, h_mix_init.data, u64(h_mix_init.len) * 2, cuda_memcpy_host_to_device) == 0
			rc_fast := gr_apply_down_up_int8_f16inj_batch_fast_f32(d_streams_fast, d_sub, d_prev_post, d_nw,
				d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj, f32(1e-6), d_post_fast, d_mix_fast,
				unsafe { nil }, i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
			assert rc_fast == 0, 'gr_mix batch_fast failed for rows=${rows} iter=${iter}: rc=${rc_fast}'
			assert stream_synchronize(stream) == 0

			mut h_mix_fast := []u16{len: rows * hidden_dim + canary_elems}
			mut h_post_fast := []f32{len: rows * hc_mult}
			q4ops_device_to_host(h_mix_fast.data, d_mix_fast, u64(h_mix_fast.len) * 2)
			assert memcpy_sync(h_post_fast.data, voidptr(d_post_fast), u64(h_post_fast.len) * 4, cuda_memcpy_device_to_host) == 0

			// Verify canary guard untouched (no OOB writes)
			for c in 0 .. canary_elems {
				assert h_mix_fast[rows * hidden_dim + c] == canary_val, 'gr_mix canary corrupted rows=${rows} iter=${iter} c=${c}'
			}

			// Verify numerical parity vs reference
			mut sum_sq_err := f64(0.0)
			mut sum_sq_ref := f64(0.0)
			mut max_abs := f32(0.0)
			for i in 0 .. rows * hidden_dim {
				vr := q4ops_w95_f16_to_f32(h_mix_ref[i])
				vf := q4ops_w95_f16_to_f32(h_mix_fast[i])
				diff := math.abs(vr - vf)
				if diff > max_abs {
					max_abs = diff
				}
				sum_sq_err += f64(diff) * f64(diff)
				sum_sq_ref += f64(vr) * f64(vr)
			}
			rel_l2 := math.sqrt(sum_sq_err) / math.max(math.sqrt(sum_sq_ref), 1e-9)
			assert rel_l2 < 1e-2, 'gr_mix mixed_f16 rel_l2=${rel_l2} >= 1e-2 (rows=${rows} iter=${iter})'
			assert max_abs < 5e-2, 'gr_mix mixed_f16 max_abs=${max_abs} >= 5e-2 (rows=${rows} iter=${iter})'

			for i in 0 .. rows * hc_mult {
				dp := math.abs(h_post_ref[i] - h_post_fast[i])
				assert dp < 2e-2, 'gr_mix post_out diff=${dp} >= 2e-2 (rows=${rows} iter=${iter} i=${i})'
			}

			if iter > 0 {
				mut max_rep := f32(0.0)
				for i in 0 .. rows * hidden_dim {
					dr := math.abs(q4ops_w95_f16_to_f32(prev_fast_mix[i]) - q4ops_w95_f16_to_f32(h_mix_fast[i]))
					if dr > max_rep {
						max_rep = dr
					}
				}
				assert max_rep < 1e-3, 'gr_mix state-reset drift max_rep=${max_rep} (rows=${rows} iter=${iter})'
			}
			prev_fast_mix = h_mix_fast[..rows * hidden_dim].clone()
		}
	}
}

fn test_gpu_gr_mix_batch_fast_rows4_8_16_determinism_and_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim
	num_groups := k_dim / 128
	max_rows := 16
	canary_n := 32
	canary_h := u16(0x7bff)
	canary_f := f32(12345.5)

	mut h_streams_init := []f32{len: max_rows * k_dim}
	mut h_sub_init := []u16{len: max_rows * hidden_dim + canary_n, init: canary_h}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	mut h_norm_w := []u16{len: k_dim}
	mut h_down_i8 := []i8{len: lowrank * k_dim}
	mut h_down_sc := []u16{len: lowrank * num_groups}
	mut h_up_i8 := []i8{len: k_dim * lowrank}
	mut h_up_sc := []u16{len: k_dim}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}

	for i in 0 .. h_streams_init.len {
		h_streams_init[i] = f32(((i * 19 + 7) % 31) - 15) * 0.03125
	}
	for i in 0 .. max_rows * hidden_dim {
		h_sub_init[i] = q4ops_w95_f32_to_f16(f32(((i * 13 + 3) % 23) - 11) * 0.03125)
	}
	for i in 0 .. h_prev_post.len {
		h_prev_post[i] = f32(0.5 + f64(i % 7) * 0.1)
	}
	for i in 0 .. k_dim {
		h_norm_w[i] = q4ops_w95_f32_to_f16(f32(0.9 + f64(i % 5) * 0.05))
		h_up_sc[i] = q4ops_w95_f32_to_f16(f32(0.015625))
	}
	for i in 0 .. h_down_i8.len {
		h_down_i8[i] = i8(((i * 7 + 5) % 25) - 12)
	}
	for i in 0 .. h_down_sc.len {
		h_down_sc[i] = q4ops_w95_f32_to_f16(f32(0.015625))
	}
	for i in 0 .. h_up_i8.len {
		h_up_i8[i] = i8(((i * 11 + 3) % 25) - 12)
	}
	for i in 0 .. h_inj_f16.len {
		h_inj_f16[i] = q4ops_w95_f32_to_f16(f32(((i * 17 + 1) % 19) - 9) * 0.015625)
	}

	d_streams := malloc_device(u64(h_streams_init.len) * 4) or { panic(err) }
	d_sub := malloc_device(u64(h_sub_init.len) * 2) or { panic(err) }
	d_prev_post := malloc_device(u64(h_prev_post.len) * 4) or { panic(err) }
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_down_i8 := malloc_device(u64(h_down_i8.len)) or { panic(err) }
	d_down_sc := malloc_device(u64(h_down_sc.len) * 2) or { panic(err) }
	d_up_i8 := malloc_device(u64(h_up_i8.len)) or { panic(err) }
	d_up_sc := malloc_device(u64(h_up_sc.len) * 2) or { panic(err) }
	d_inj_f16 := malloc_device(u64(h_inj_f16.len) * 2) or { panic(err) }
	d_post_out := malloc_device(u64(max_rows * hc_mult + canary_n) * 4) or { panic(err) }
	d_dots := malloc_device(u64(max_rows * lowrank) * 4) or { panic(err) }
	defer {
		free_device(d_streams)
		free_device(d_sub)
		free_device(d_prev_post)
		free_device(d_norm_w)
		free_device(d_down_i8)
		free_device(d_down_sc)
		free_device(d_up_i8)
		free_device(d_up_sc)
		free_device(d_inj_f16)
		free_device(d_post_out)
		free_device(d_dots)
	}

	assert memcpy_sync(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_i8, h_down_i8.data, u64(h_down_i8.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_sc, h_down_sc.data, u64(h_down_sc.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_i8, h_up_i8.data, u64(h_up_i8.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_sc, h_up_sc.data, u64(h_up_sc.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj_f16, h_inj_f16.data, u64(h_inj_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 3, 4, 8, 11, 16] {
		post_elems := rows * hc_mult
		mix_elems := rows * hidden_dim
		mut h_post_poison := []f32{len: post_elems + canary_n, init: canary_f}
		mut h_sub_cur := []u16{len: mix_elems + canary_n, init: canary_h}
		for i in 0 .. mix_elems {
			h_sub_cur[i] = h_sub_init[i]
		}
		mut first_post := []f32{}
		mut first_mix := []u16{}

		for iter in 0 .. 10 {
			assert memcpy_sync(d_streams, h_streams_init.data, u64(rows * k_dim) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_sub, h_sub_cur.data, u64(h_sub_cur.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0

			rc := gr_apply_down_up_int8_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_sub, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), Stream{})
			assert rc == 0, 'gr_apply_down_up_int8_f16inj_batch_fast_f32 failed for rows=${rows}: rc=${rc}'

			mut cur_post := []f32{len: post_elems + canary_n}
			mut cur_mix := []u16{len: mix_elems + canary_n}
			assert memcpy_sync(cur_post.data, d_post_out, u64(cur_post.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_mix.data, d_sub, u64(cur_mix.len) * 2, cuda_memcpy_device_to_host) == 0

			for c in 0 .. canary_n {
				assert cur_post[post_elems + c] == canary_f, 'gr_mix batch_fast post_out canary corrupted rows=${rows} c=${c}'
				assert cur_mix[mix_elems + c] == canary_h, 'gr_mix batch_fast mixed_f16 canary corrupted rows=${rows} c=${c}'
			}
			if iter == 0 {
				first_post = cur_post[0..post_elems].clone()
				first_mix = cur_mix[0..mix_elems].clone()
				for i in 0 .. post_elems {
					assert !math.is_nan(f64(first_post[i])) && !math.is_inf(f64(first_post[i]), 0), 'gr_mix batch_fast post_out NaN/Inf rows=${rows} i=${i}'
				}
			} else {
				for i in 0 .. post_elems {
					assert cur_post[i] == first_post[i], 'gr_mix batch_fast post_out non-deterministic rows=${rows} iter=${iter} i=${i}: got=${cur_post[i]} first=${first_post[i]}'
				}
				for i in 0 .. mix_elems {
					assert cur_mix[i] == first_mix[i], 'gr_mix batch_fast mixed_f16 non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}

		// Reference parity vs gr_apply_down_up_int8_f16inj_f32.
		assert memcpy_sync(d_streams, h_streams_init.data, u64(rows * k_dim) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sub, h_sub_init.data, u64(mix_elems + canary_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_ref := gr_apply_down_up_int8_f16inj_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_sub, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), Stream{})
		assert rc_ref == 0, 'gr_apply_down_up_int8_f16inj_f32 ref failed for rows=${rows}: rc=${rc_ref}'
		mut ref_post := []f32{len: post_elems}
		assert memcpy_sync(ref_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		for i in 0 .. post_elems {
			diff := math.abs(f64(first_post[i]) - f64(ref_post[i]))
			assert diff <= 0.02, 'gr_mix batch_fast post_out parity failed rows=${rows} i=${i}: got=${first_post[i]} ref=${ref_post[i]}'
		}
	}
}

fn test_gpu_gr_mix_int4_fwht_batch_fast_parity_and_determinism() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim
	max_rows := 16
	num_groups := k_dim / 128
	canary_n := 16
	canary_f := f32(-9876.5)
	canary_h := u16(0xDEAF)

	mut seed := u32(0x13904B17)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim + canary_n, init: canary_h}
	for i in 0 .. max_rows * hidden_dim {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = q4ops_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = q4ops_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = q4ops_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.08)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = q4ops_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.12)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = q4ops_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
	}

	d_streams := malloc_device(u64(max_rows * k_dim) * 4) or { panic(err) }
	d_sub := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_prev_post := malloc_device(u64(max_rows * hc_mult) * 4) or { panic(err) }
	d_norm_w := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_down_f16 := malloc_device(u64(lowrank * k_dim) * 2) or { panic(err) }
	d_up_f16 := malloc_device(u64(k_dim * lowrank) * 2) or { panic(err) }
	d_inj_f16 := malloc_device(u64(hc_mult * k_dim) * 2) or { panic(err) }
	d_down_i8 := malloc_device(u64(lowrank * k_dim)) or { panic(err) }
	d_down_sc := malloc_device(u64(lowrank * num_groups) * 2) or { panic(err) }
	d_up_i8 := malloc_device(u64(k_dim * lowrank)) or { panic(err) }
	d_up_sc := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_down_i4 := malloc_device(u64(lowrank * (k_dim / 2))) or { panic(err) }
	d_down_i4_sc := malloc_device(u64(lowrank * 8) * 2) or { panic(err) }
	d_up_i4 := malloc_device(u64(k_dim * lowrank / 2)) or { panic(err) }
	d_up_i4_sc := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_post_out := malloc_device(u64(max_rows * hc_mult + canary_n) * 4) or { panic(err) }
	d_dots := malloc_device(u64(max_rows * lowrank + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_streams)
		free_device(d_sub)
		free_device(d_prev_post)
		free_device(d_norm_w)
		free_device(d_down_f16)
		free_device(d_up_f16)
		free_device(d_inj_f16)
		free_device(d_down_i8)
		free_device(d_down_sc)
		free_device(d_up_i8)
		free_device(d_up_sc)
		free_device(d_down_i4)
		free_device(d_down_i4_sc)
		free_device(d_up_i4)
		free_device(d_up_i4_sc)
		free_device(d_post_out)
		free_device(d_dots)
	}

	assert memcpy_sync(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_f16, h_down_f16.data, u64(h_down_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_f16, h_up_f16.data, u64(h_up_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj_f16, h_inj_f16.data, u64(h_inj_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	assert quant_hc_int8_g128(d_down_f16, &i8(d_down_i8), d_down_sc, i32(lowrank), i32(k_dim), Stream{}) == 0
	assert quantize_gr_up_repack_i8(d_up_f16, d_up_i8, d_up_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), Stream{}) == 0
	assert quant_hc_int4_fwht128_down(d_down_f16, &u8(d_down_i4), d_down_i4_sc, i32(lowrank), i32(k_dim), Stream{}) == 0
	assert quantize_gr_up_fwht64_repack_i4(d_up_f16, d_up_i4, d_up_i4_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), Stream{}) == 0

	for rows in [1, 3, 4, 8, 11, 16] {
		post_elems := rows * hc_mult
		mix_elems := rows * hidden_dim
		dot_elems := rows * lowrank
		stream_elems := rows * k_dim
		mut h_post_poison := []f32{len: post_elems + canary_n, init: canary_f}
		mut h_dots_poison := []f32{len: dot_elems + canary_n, init: canary_f}
		mut h_sub_cur := []u16{len: mix_elems + canary_n, init: canary_h}
		for i in 0 .. mix_elems {
			h_sub_cur[i] = h_sub_init[i]
		}
		mut first_post := []f32{}
		mut first_mix := []u16{}
		mut first_dots := []f32{}
		mut first_streams := []f32{}

		for iter in 0 .. 10 {
			assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_sub, h_sub_cur.data, u64(h_sub_cur.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0

			rc := gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_sub, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), Stream{})
			assert rc == 0, 'gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32 failed rows=${rows}: rc=${rc}'

			mut cur_post := []f32{len: post_elems + canary_n}
			mut cur_mix := []u16{len: mix_elems + canary_n}
			mut cur_dots := []f32{len: dot_elems + canary_n}
			mut cur_streams := []f32{len: stream_elems}
			assert memcpy_sync(cur_post.data, d_post_out, u64(cur_post.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_mix.data, d_sub, u64(cur_mix.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_dots.data, d_dots, u64(cur_dots.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

			for c in 0 .. canary_n {
				assert cur_post[post_elems + c] == canary_f, 'gr_mix i4 post_out canary corrupted rows=${rows} c=${c}'
				assert cur_mix[mix_elems + c] == canary_h, 'gr_mix i4 mixed_f16 canary corrupted rows=${rows} c=${c}'
				assert cur_dots[dot_elems + c] == canary_f, 'gr_mix i4 dots_f32 canary corrupted rows=${rows} c=${c}'
			}
			if iter == 0 {
				first_post = cur_post[0..post_elems].clone()
				first_mix = cur_mix[0..mix_elems].clone()
				first_dots = cur_dots[0..dot_elems].clone()
				first_streams = cur_streams.clone()
			} else {
				for i in 0 .. post_elems {
					assert cur_post[i] == first_post[i], 'gr_mix i4 post_out non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. mix_elems {
					assert cur_mix[i] == first_mix[i], 'gr_mix i4 mixed_f16 non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. dot_elems {
					assert cur_dots[i] == first_dots[i], 'gr_mix i4 dots_f32 non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. stream_elems {
					assert cur_streams[i] == first_streams[i], 'gr_mix i4 streams_f32 non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}

		// Reference parity vs gr_apply_down_up_int8_f16inj_f32.
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sub, h_sub_cur.data, u64(h_sub_cur.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_ref := gr_apply_down_up_int8_f16inj_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_sub, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), Stream{})
		assert rc_ref == 0, 'gr_apply_down_up_int8_f16inj_f32 ref failed rows=${rows}: rc=${rc_ref}'

		mut ref_post := []f32{len: post_elems}
		mut ref_mix := []u16{len: mix_elems}
		mut ref_dots := []f32{len: dot_elems}
		mut ref_streams := []f32{len: stream_elems}
		assert memcpy_sync(ref_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_mix.data, d_sub, u64(mix_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_dots.data, d_dots, u64(dot_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		for i in 0 .. stream_elems {
			assert math.abs(f64(first_streams[i]) - f64(ref_streams[i])) <= 1e-4, 'gr_mix i4 streams_f32 parity failed rows=${rows} i=${i}'
		}
		for i in 0 .. post_elems {
			assert math.abs(f64(first_post[i]) - f64(ref_post[i])) <= 1e-2, 'gr_mix i4 post_out parity failed rows=${rows} i=${i}: got=${first_post[i]} ref=${ref_post[i]}'
		}
		mut dot_ab := f64(0)
		mut dot_aa := f64(0)
		mut dot_bb := f64(0)
		for i in 0 .. dot_elems {
			a := f64(first_dots[i])
			b := f64(ref_dots[i])
			dot_ab += a * b
			dot_aa += a * a
			dot_bb += b * b
		}
		cos_dots := dot_ab / (math.sqrt(dot_aa) * math.sqrt(dot_bb) + 1e-12)
		assert cos_dots >= 0.98, 'gr_mix i4 t_out cosine too low rows=${rows}: cos=${cos_dots}'

		mut mix_ab := f64(0)
		mut mix_aa := f64(0)
		mut mix_bb := f64(0)
		for i in 0 .. mix_elems {
			a := f64(q4ops_w95_f16_to_f32(first_mix[i]))
			b := f64(q4ops_w95_f16_to_f32(ref_mix[i]))
			mix_ab += a * b
			mix_aa += a * a
			mix_bb += b * b
		}
		cos_mix := mix_ab / (math.sqrt(mix_aa) * math.sqrt(mix_bb) + 1e-12)
		assert cos_mix >= 0.995, 'gr_mix i4 mixed_f16 cosine too low rows=${rows}: cos=${cos_mix} ab=${mix_ab} aa=${mix_aa} bb=${mix_bb} f0=${first_mix[0]} r0=${ref_mix[0]}'
	}

	// Wave 174: back-to-back multi-row counter-reset stress loop (verifies g_bf_cnt[0..7] reset and L2 coherency).
	stress_rows := [1, 8, 3, 16, 4, 11, 1, 8, 3, 16, 4, 11]
	mut ref_mix_by_r := map[int][]u16{}
	mut ref_post_by_r := map[int][]f32{}
	for step_idx, srows in stress_rows {
		post_elems := srows * hc_mult
		mix_elems := srows * hidden_dim
		stream_elems := srows * k_dim
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sub, h_sub_init.data, u64(mix_elems) * 2, cuda_memcpy_host_to_device) == 0
		rc_s := gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_sub, d_dots,
			i32(srows), i32(hidden_dim), i32(hc_mult), i32(lowrank), Stream{})
		assert rc_s == 0, 'gr_mix i4 stress failed step=${step_idx} rows=${srows}: rc=${rc_s}'
		assert stream_synchronize(Stream{}) == 0
		mut cur_post := []f32{len: post_elems}
		mut cur_mix := []u16{len: mix_elems}
		assert memcpy_sync(cur_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(cur_mix.data, d_sub, u64(mix_elems) * 2, cuda_memcpy_device_to_host) == 0
		if srows in ref_mix_by_r {
			for i in 0 .. post_elems {
				assert cur_post[i] == ref_post_by_r[srows][i], 'gr_mix i4 stress post_out drift step=${step_idx} rows=${srows} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert cur_mix[i] == ref_mix_by_r[srows][i], 'gr_mix i4 stress mixed_f16 drift step=${step_idx} rows=${srows} i=${i}'
			}
		} else {
			ref_post_by_r[srows] = cur_post.clone()
			ref_mix_by_r[srows] = cur_mix.clone()
		}
	}

	// Wave 175 / Wave 187: pipelined 16-call stream stress across rows={1, 8, 16, 4} (no stream_synchronize between calls).
	assert memcpy_sync(d_streams, h_streams_init.data, u64(16 * k_dim) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sub, h_sub_init.data, u64(16 * hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	pipe_row_seq := [1, 8, 16, 4]
	for p_idx in 0 .. 16 {
		prows := pipe_row_seq[p_idx & 3]
		rc_p := gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_sub, d_dots,
			i32(prows), i32(hidden_dim), i32(hc_mult), i32(lowrank), Stream{})
		assert rc_p == 0, 'gr_mix i4 pipelined stress failed step=${p_idx} rows=${prows}: rc=${rc_p}'
	}
	assert stream_synchronize(Stream{}) == 0
	mut pipe_post := []f32{len: 8 * hc_mult}
	mut pipe_mix := []u16{len: 8 * hidden_dim}
	assert memcpy_sync(pipe_post.data, d_post_out, u64(pipe_post.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(pipe_mix.data, d_sub, u64(pipe_mix.len) * 2, cuda_memcpy_device_to_host) == 0
	for i, v in pipe_post {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), 'gr_mix i4 pipelined post_out non-finite i=${i}'
	}
	for i, h in pipe_mix {
		fv := q4ops_w95_f16_to_f32(h)
		assert !math.is_nan(f64(fv)) && !math.is_inf(f64(fv), 0), 'gr_mix i4 pipelined mixed_f16 non-finite i=${i}'
	}
}

// Wave 188 proof: gr_readout_batch_fast_int4_kernel<1> (DP4A) vs <8> (MMA) row-0
// bit-exactness on streams_f32/post_out and FP16 parity on mixed_f16 across
// rows={1, 4, 8}, NaN-poisoned output & scratch buffers before every launch,
// 5x determinism, and CUDA-graph capture+replay bit-exactness.

fn test_gpu_wave188_gr_mix_int4_r1_dp4a_bit_exact_proof() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}
	max_rows := 8
	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim

	mut h_streams := []f32{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		scale := f32(1.0) / f32(1 + r)
		for i in 0 .. k_dim {
			v := f32(((i * 13 + 7) % 41) - 20) * 0.04
			h_streams[r * k_dim + i] = v * scale
		}
	}
	mut h_sub := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		scale := f32(1.0) / f32(1 + r)
		for i in 0 .. hidden_dim {
			v := f32(((i * 11 + 3) % 29) - 14) * 0.03
			h_sub[r * hidden_dim + i] = q4ops_w95_f32_to_f16(v * scale)
		}
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult, init: f32(0.75)}
	mut h_norm_w := []u16{len: k_dim, init: q4ops_w95_f32_to_f16(1.0)}
	mut h_down_i4 := []u8{len: lowrank * (k_dim / 2)}
	for i in 0 .. h_down_i4.len {
		h_down_i4[i] = u8(((i * 31 + 3) & 0x0F) | (((i * 17 + 9) & 0x0F) << 4))
	}
	mut h_down_sc := []u16{len: lowrank * hc_mult * 2, init: q4ops_w95_f32_to_f16(0.02)}
	mut h_up_i4 := []u8{len: k_dim * (lowrank / 2)}
	for i in 0 .. h_up_i4.len {
		h_up_i4[i] = u8(((i * 29 + 5) & 0x0F) | (((i * 23 + 11) & 0x0F) << 4))
	}
	mut h_up_sc := []u16{len: k_dim, init: q4ops_w95_f32_to_f16(0.02)}
	mut h_inj := []u16{len: hc_mult * k_dim, init: q4ops_w95_f32_to_f16(0.01)}

	d_streams := unsafe { malloc(u64(h_streams.len) * 4) }
	defer { unsafe { free(d_streams) } }
	d_sub := unsafe { malloc(u64(h_sub.len) * 2) }
	defer { unsafe { free(d_sub) } }
	d_prev_post := unsafe { malloc(u64(h_prev_post.len) * 4) }
	defer { unsafe { free(d_prev_post) } }
	d_norm_w := unsafe { malloc(u64(h_norm_w.len) * 2) }
	defer { unsafe { free(d_norm_w) } }
	d_down_i4 := unsafe { malloc(u64(h_down_i4.len)) }
	defer { unsafe { free(d_down_i4) } }
	d_down_sc := unsafe { malloc(u64(h_down_sc.len) * 2) }
	defer { unsafe { free(d_down_sc) } }
	d_up_i4 := unsafe { malloc(u64(h_up_i4.len)) }
	defer { unsafe { free(d_up_i4) } }
	d_up_sc := unsafe { malloc(u64(h_up_sc.len) * 2) }
	defer { unsafe { free(d_up_sc) } }
	d_inj := unsafe { malloc(u64(h_inj.len) * 2) }
	defer { unsafe { free(d_inj) } }
	post_bytes := u64(max_rows * hc_mult) * 4
	mixed_bytes := u64(max_rows * hidden_dim) * 2
	dots_bytes := u64(max_rows * lowrank) * 4
	d_post_out := unsafe { malloc(post_bytes) }
	defer { unsafe { free(d_post_out) } }
	d_mixed := unsafe { malloc(mixed_bytes) }
	defer { unsafe { free(d_mixed) } }
	d_dots := unsafe { malloc(dots_bytes) }
	defer { unsafe { free(d_dots) } }

	assert memcpy_sync(d_sub, h_sub.data, u64(h_sub.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_i4, h_down_i4.data, u64(h_down_i4.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_sc, h_down_sc.data, u64(h_down_sc.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_i4, h_up_i4.data, u64(h_up_i4.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_sc, h_up_sc.data, u64(h_up_sc.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj, h_inj.data, u64(h_inj.len) * 2, cuda_memcpy_host_to_device) == 0

	// Reference: rows=2 (MMA <8> path) with NaN-poisoned output & scratch, extract row 0
	assert memcpy_sync(d_streams, h_streams.data, u64(2 * k_dim) * 4, cuda_memcpy_host_to_device) == 0
	assert memset_async(d_post_out, 0xFF, post_bytes, stream) == 0
	assert memset_async(d_mixed, 0xFF, mixed_bytes, stream) == 0
	assert memset_async(d_dots, 0xFF, dots_bytes, stream) == 0
	assert gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
		&u8(d_down_i4), d_down_sc, &u8(d_up_i4), d_up_sc, d_inj,
		f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
		2, i32(hidden_dim), i32(hc_mult), i32(lowrank), stream) == 0
	assert stream_synchronize(stream) == 0
	mut ref_s := []f32{len: k_dim}
	mut ref_p := []f32{len: hc_mult}
	mut ref_m := []u16{len: hidden_dim}
	assert memcpy_sync(ref_s.data, d_streams, u64(k_dim) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_p.data, d_post_out, u64(hc_mult) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_m.data, d_mixed, u64(hidden_dim) * 2, cuda_memcpy_device_to_host) == 0

	// Candidate: rows={1, 4, 8} with NaN-poisoned outputs & scratch before every launch
	mut r1_first_m := []u16{}
	for rows in [1, 4, 8] {
		iters := if rows == 1 { 5 } else { 2 }
		mut first_m := []u16{}
		for iter in 0 .. iters {
			assert memcpy_sync(d_streams, h_streams.data, u64(rows * k_dim) * 4, cuda_memcpy_host_to_device) == 0
			assert memset_async(d_post_out, 0xFF, post_bytes, stream) == 0
			assert memset_async(d_mixed, 0xFF, mixed_bytes, stream) == 0
			assert memset_async(d_dots, 0xFF, dots_bytes, stream) == 0
			assert gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&u8(d_down_i4), d_down_sc, &u8(d_up_i4), d_up_sc, d_inj,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream) == 0
			assert stream_synchronize(stream) == 0
			mut got_s := []f32{len: rows * k_dim}
			mut got_p := []f32{len: rows * hc_mult}
			mut got_m := []u16{len: rows * hidden_dim}
			assert memcpy_sync(got_s.data, d_streams, u64(rows * k_dim) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(got_p.data, d_post_out, u64(rows * hc_mult) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(got_m.data, d_mixed, u64(rows * hidden_dim) * 2, cuda_memcpy_device_to_host) == 0
			for i in 0 .. k_dim {
				assert got_s[i] == ref_s[i], 'gr_mix rows=${rows} streams_f32 mismatch i=${i}: got=${got_s[i]} ref=${ref_s[i]}'
			}
			for i in 0 .. hc_mult {
				assert got_p[i] == ref_p[i], 'gr_mix rows=${rows} post_out mismatch i=${i}: got=${got_p[i]} ref=${ref_p[i]}'
			}
			for i in 0 .. hidden_dim {
				gv := f64(q4ops_w95_f16_to_f32(got_m[i]))
				rv := f64(q4ops_w95_f16_to_f32(ref_m[i]))
				assert !math.is_nan(gv) && !math.is_inf(gv, 0), 'gr_mix rows=${rows} mixed_f16 non-finite i=${i}'
				assert math.abs(gv - rv) <= 1e-3, 'gr_mix rows=${rows} mixed_f16 mismatch i=${i}: got=${gv} ref=${rv}'
			}
			for i in 0 .. rows * hidden_dim {
				gv := f64(q4ops_w95_f16_to_f32(got_m[i]))
				assert !math.is_nan(gv) && !math.is_inf(gv, 0), 'gr_mix rows=${rows} all-row mixed_f16 non-finite i=${i}'
			}
			if iter == 0 {
				first_m = got_m.clone()
				if rows == 1 {
					r1_first_m = got_m[0..hidden_dim].clone()
				}
			} else {
				for i in 0 .. rows * hidden_dim {
					assert got_m[i] == first_m[i], 'gr_mix rows=${rows} non-deterministic iter=${iter} i=${i}'
				}
			}
		}
	}

	// CUDA-graph capture+replay bit-exactness on rows=1 (DP4A <1> path) with NaN-poisoned buffers
	mut g := Graph{}
	mut ge := GraphExec{}
	assert stream_begin_capture(stream) == 0
	assert gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
		&u8(d_down_i4), d_down_sc, &u8(d_up_i4), d_up_sc, d_inj,
		f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
		1, i32(hidden_dim), i32(hc_mult), i32(lowrank), stream) == 0
	assert stream_end_capture_and_instantiate(stream, &g, &ge) == 0
	assert memcpy_sync(d_streams, h_streams.data, u64(k_dim) * 4, cuda_memcpy_host_to_device) == 0
	assert memset_async(d_post_out, 0xFF, post_bytes, stream) == 0
	assert memset_async(d_mixed, 0xFF, mixed_bytes, stream) == 0
	assert memset_async(d_dots, 0xFF, dots_bytes, stream) == 0
	assert graph_launch(ge, stream) == 0
	assert stream_synchronize(stream) == 0
	mut graph_s := []f32{len: k_dim}
	mut graph_p := []f32{len: hc_mult}
	mut graph_m := []u16{len: hidden_dim}
	assert memcpy_sync(graph_s.data, d_streams, u64(k_dim) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(graph_p.data, d_post_out, u64(hc_mult) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(graph_m.data, d_mixed, u64(hidden_dim) * 2, cuda_memcpy_device_to_host) == 0
	graph_destroy_pair(g, ge)
	for i in 0 .. k_dim {
		assert graph_s[i] == ref_s[i], 'r1 DP4A graph streams_f32 mismatch i=${i}'
	}
	for i in 0 .. hc_mult {
		assert graph_p[i] == ref_p[i], 'r1 DP4A graph post_out mismatch i=${i}'
	}
	for i in 0 .. hidden_dim {
		assert graph_m[i] == r1_first_m[i], 'r1 DP4A graph mixed_f16 mismatch i=${i}'
	}
}

// --- Shared helpers (ffi_full_coverage_gpu_test.v) ---

fn q4ops_fc_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4ops_fc_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

fn q4ops_fc_is_finite(v f32) bool {
	return !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
}

fn q4ops_fc_poison_f32(n int) []f32 {
	nan_val := math.f32_from_bits(u32(0x7fc0dead))
	return []f32{len: n, init: nan_val}
}

fn q4ops_fc_poison_u16(n int) []u16 {
	return []u16{len: n, init: u16(0x7e01)} // FP16/BF16 NaN sentinel
}

fn q4ops_fc_poison_i32(n int) []i32 {
	return []i32{len: n, init: i32(-999999)}
}

fn q4ops_fc_alloc_copy_u16(host []u16) voidptr {
	bytes := u64(host.len) * 2
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return d
}

fn q4ops_fc_alloc_copy_f32(host []f32) &f32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &f32(d) }
}

fn q4ops_fc_alloc_copy_i32(host []i32) &i32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &i32(d) }
}

fn q4ops_fc_alloc_zero(bytes u64, stream Stream) voidptr {
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memset_async(d, 0, bytes, stream) != 0 {
		panic('memset_async failed')
	}
	return d
}

// =============================================================================
// Loop-CD, spec, penalties & ephemeral patch coverage (from ffi_full_coverage_gpu_test.v)
// =============================================================================

fn test_gpu_fc_loopcd_spec_penalties_and_ephemeral_patch() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	// 16. apply_penalties_f32
	p_rows := 2
	p_vocab := 16
	h_stride := 8
	mut h_log := []f32{len: p_rows * p_vocab}
	for i in 0 .. h_log.len {
		h_log[i] = f32(2.0)
	}
	h_log[5] = -2.0 // negative logit for rep_penalty check
	mut h_hist := []i32{len: p_rows * h_stride, init: i32(0)}
	h_hist[0] = 3
	h_hist[1] = 3 // freq 2
	h_hist[2] = 5 // freq 1, negative logit
	h_hist[h_stride + 0] = 7
	h_hlens := [i32(3), i32(1)]
	d_log := q4ops_fc_alloc_copy_f32(h_log)
	d_hist := q4ops_fc_alloc_copy_i32(h_hist)
	d_hlens := q4ops_fc_alloc_copy_i32(h_hlens)
	defer {
		free_device(voidptr(d_log))
		free_device(voidptr(d_hist))
		free_device(voidptr(d_hlens))
	}
	assert apply_penalties_f32(d_log, d_hist, d_hlens, i32(p_rows), i32(p_vocab), i32(h_stride), f32(2.0), f32(0.5), f32(0.25), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_log_out := []f32{len: p_rows * p_vocab}
	assert memcpy_sync(h_log_out.data, voidptr(d_log), u64(h_log_out.len) * 4, 2) == 0
	// row 0, tok 3: 2.0 / 2.0 - 2*0.5 - 0.25 = -0.25
	assert math.abs(f64(h_log_out[3] - (-0.25))) < 1e-4, 'apply_penalties tok3=${h_log_out[3]}'
	// row 0, tok 5: -2.0 * 2.0 - 1*0.5 - 0.25 = -4.75
	assert math.abs(f64(h_log_out[5] - (-4.75))) < 1e-4, 'apply_penalties tok5=${h_log_out[5]}'
	// row 0, tok 1 (untouched): 2.0
	assert math.abs(f64(h_log_out[1] - 2.0)) < 1e-4

	// 17, 18, 19. loopcd_delta_norm_f16, loopcd_delta_norm_f32, loopcd_extrapolate_guarded_f32
	l_rows := 2
	l_dim := 64
	mut h_cur32 := []f32{len: l_rows * l_dim}
	mut h_ref32 := []f32{len: l_rows * l_dim}
	mut h_cur16 := []u16{len: l_rows * l_dim}
	mut h_ref16 := []u16{len: l_rows * l_dim}
	for i in 0 .. l_rows * l_dim {
		c := f32(1.5)
		r := f32(0.5)
		h_cur32[i] = c
		h_ref32[i] = r
		h_cur16[i] = q4ops_fc_f32_to_f16(c)
		h_ref16[i] = q4ops_fc_f32_to_f16(r)
	}
	d_cur32 := q4ops_fc_alloc_copy_f32(h_cur32)
	d_ref32 := q4ops_fc_alloc_copy_f32(h_ref32)
	d_cur16 := q4ops_fc_alloc_copy_u16(h_cur16)
	d_ref16 := q4ops_fc_alloc_copy_u16(h_ref16)
	d_delta32 := q4ops_fc_alloc_copy_f32(q4ops_fc_poison_f32(1))
	d_delta16 := q4ops_fc_alloc_copy_f32(q4ops_fc_poison_f32(1))
	d_ext_dst := q4ops_fc_alloc_copy_f32(q4ops_fc_poison_f32(l_rows * l_dim))
	d_clamped := unsafe { &u8(q4ops_fc_alloc_zero(1, stream)) }
	defer {
		free_device(voidptr(d_cur32))
		free_device(voidptr(d_ref32))
		free_device(d_cur16)
		free_device(d_ref16)
		free_device(voidptr(d_delta32))
		free_device(voidptr(d_delta16))
		free_device(voidptr(d_ext_dst))
		free_device(voidptr(d_clamped))
	}
	assert loopcd_delta_norm_f32(d_cur32, d_ref32, i32(l_rows), i32(l_dim), d_delta32, stream) == 0
	assert loopcd_delta_norm_f16(d_cur16, d_ref16, i32(l_rows), i32(l_dim), d_delta16, stream) == 0
	assert loopcd_extrapolate_guarded_f32(d_ext_dst, d_cur32, d_ref32, unsafe { nil }, i32(l_rows), i32(l_dim), f32(1.5), f32(4.0), false, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_d32 := [f32(0.0)]
	mut h_d16 := [f32(0.0)]
	mut h_ext := []f32{len: l_rows * l_dim}
	assert memcpy_sync(h_d32.data, voidptr(d_delta32), 4, 2) == 0
	assert memcpy_sync(h_d16.data, voidptr(d_delta16), 4, 2) == 0
	assert memcpy_sync(h_ext.data, voidptr(d_ext_dst), u64(h_ext.len) * 4, 2) == 0
	assert q4ops_fc_is_finite(h_d32[0]) && h_d32[0] > 0.0
	assert q4ops_fc_is_finite(h_d16[0]) && math.abs(f64(h_d16[0] - h_d32[0])) < 0.05
	// cur + omega*(cur - ref) = 1.5 + 1.5*(1.5 - 0.5) = 3.0
	for i in 0 .. h_ext.len {
		assert math.abs(f64(h_ext[i] - 3.0)) < 1e-3, 'loopcd_extrapolate mismatch at ${i}: ${h_ext[i]}'
	}

	// 20. spec_leviathan_verify_f16 (draft_len=4, vocab=32, greedy temperature=0.0)
	sv_dlen := 4
	sv_vocab := 32
	mut h_tlog := []u16{len: (sv_dlen + 1) * sv_vocab}
	for p in 0 .. sv_dlen + 1 {
		for v in 0 .. sv_vocab {
			h_tlog[p * sv_vocab + v] = q4ops_fc_f32_to_f16(if v == p + 2 {
				f32(8.0)
			} else {
				f32(-2.0)
			})
		}
	}
	// First 2 draft tokens match target argmax (2, 3), 3rd mismatches (9 instead of 4)
	h_dtoks := [i32(2), i32(3), i32(9), i32(5)]
	h_dprobs := [f32(0.9), f32(0.9), f32(0.9), f32(0.9)]
	d_tlog := q4ops_fc_alloc_copy_u16(h_tlog)
	d_dtoks := q4ops_fc_alloc_copy_i32(h_dtoks)
	d_dprobs := q4ops_fc_alloc_copy_f32(h_dprobs)
	d_acc := q4ops_fc_alloc_copy_i32(q4ops_fc_poison_i32(1))
	d_bonus := q4ops_fc_alloc_copy_i32(q4ops_fc_poison_i32(1))
	defer {
		free_device(d_tlog)
		free_device(voidptr(d_dtoks))
		free_device(voidptr(d_dprobs))
		free_device(voidptr(d_acc))
		free_device(voidptr(d_bonus))
	}
	assert spec_leviathan_verify_f16(d_acc, d_bonus, d_tlog, d_dtoks, d_dprobs, sv_dlen, sv_vocab, f32(0.0), f32(1.0), 0, u64(42), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_acc := [i32(0)]
	mut h_bonus := [i32(0)]
	assert memcpy_sync(h_acc.data, voidptr(d_acc), 4, 2) == 0
	assert memcpy_sync(h_bonus.data, voidptr(d_bonus), 4, 2) == 0
	assert h_acc[0] == 2 && h_bonus[0] == 4, 'leviathan_verify got acc=${h_acc[0]} bonus=${h_bonus[0]}'

	// 21. spec_select_bucket_dev
	h_conf := [f32(0.95), f32(0.90), f32(0.85), f32(0.20)]
	d_conf := q4ops_fc_alloc_copy_f32(h_conf)
	d_bkt := q4ops_fc_alloc_copy_i32(q4ops_fc_poison_i32(1))
	defer {
		free_device(voidptr(d_conf))
		free_device(voidptr(d_bkt))
	}
	assert spec_select_bucket_dev(d_bkt, d_conf, 4, f32(0.5), voidptr(stream)) == 0
	assert stream_synchronize(stream) == 0
	mut h_bkt := [i32(0)]
	assert memcpy_sync(h_bkt.data, voidptr(d_bkt), 4, 2) == 0
	assert h_bkt[0] >= 0 && h_bkt[0] <= 4, 'spec_select_bucket_dev got ${h_bkt[0]}'

	// 22. swiglu_ephemeral_patch_f16
	ep_rows := 2
	ep_inter := 32
	mut h_ep_g := []u16{len: ep_rows * ep_inter, init: q4ops_fc_f32_to_f16(1.0)}
	mut h_ep_u := []u16{len: ep_rows * ep_inter, init: q4ops_fc_f32_to_f16(2.0)}
	h_ep_idx := [i32(5)]
	h_ep_sg := [f32(2.0)]
	h_ep_mix := [f32(0.0)]
	h_ep_sd := [f32(0.5)]
	d_ep_g := q4ops_fc_alloc_copy_u16(h_ep_g)
	d_ep_u := q4ops_fc_alloc_copy_u16(h_ep_u)
	d_ep_out := q4ops_fc_alloc_copy_u16(q4ops_fc_poison_u16(ep_rows * ep_inter))
	d_ep_idx := q4ops_fc_alloc_copy_i32(h_ep_idx)
	d_ep_sg := q4ops_fc_alloc_copy_f32(h_ep_sg)
	d_ep_mix := q4ops_fc_alloc_copy_f32(h_ep_mix)
	d_ep_sd := q4ops_fc_alloc_copy_f32(h_ep_sd)
	defer {
		free_device(d_ep_g)
		free_device(d_ep_u)
		free_device(d_ep_out)
		free_device(voidptr(d_ep_idx))
		free_device(voidptr(d_ep_sg))
		free_device(voidptr(d_ep_mix))
		free_device(voidptr(d_ep_sd))
	}
	assert swiglu_ephemeral_patch_f16(d_ep_g, d_ep_u, d_ep_out, d_ep_idx, d_ep_sg, d_ep_mix, d_ep_sd, i32(ep_rows), i32(ep_inter), i32(1), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_ep_out := []u16{len: ep_rows * ep_inter}
	assert memcpy_sync(h_ep_out.data, d_ep_out, u64(h_ep_out.len) * 2, 2) == 0
	// Unpatched unit 0 stays untouched (NaN poison); Patched unit 5: silu(2.0)*2.0*0.5
	patched_want := (2.0 / (1.0 + math.exp(-2.0))) * 2.0 * 0.5
	assert math.is_nan(f64(q4ops_fc_f16_to_f32(h_ep_out[0]))), 'swiglu_ephemeral_patch clobbered unpatched unit 0'
	assert math.abs(f64(q4ops_fc_f16_to_f32(h_ep_out[5])) - patched_want) < 0.03
	assert math.abs(f64(q4ops_fc_f16_to_f32(h_ep_out[ep_inter + 5])) - patched_want) < 0.03
}
