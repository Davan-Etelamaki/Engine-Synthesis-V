// Qwen4 GR-Mix INT4 r1 dp4a up/inject offload, decode c1 graph replays,
// and fused p25 zero-barrier3 parity GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave206a_gpu_test.v
// =============================================================================

fn w206a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w206a_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut e := -14
		mut m := mant
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03FF
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7F800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn test_wave206a_gr_mix_int4_r1_dp4a_up_and_inj_offload() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim
	num_groups := k_dim / 128
	max_rows := 8
	canary_n := 64
	canary_f := f32(54321.125)
	canary_h := u16(0xCAFE)
	nan_f := f32(math.nan())
	nan_h := u16(0x7E00)

	mut seed := u32(0x206A0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w206a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w206a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w206a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w206a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w206a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
	}

	d_streams := malloc_device(u64(max_rows * k_dim) * 4) or { panic(err) }
	d_sub := malloc_device(u64(max_rows * hidden_dim) * 2) or { panic(err) }
	d_mixed := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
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
		free_device(d_mixed)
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

	assert memcpy_sync(d_sub, h_sub_init.data, u64(h_sub_init.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_f16, h_down_f16.data, u64(h_down_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_f16, h_up_f16.data, u64(h_up_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj_f16, h_inj_f16.data, u64(h_inj_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	assert unsafe { quant_hc_int8_g128(d_down_f16, &i8(d_down_i8), d_down_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_repack_i8(d_up_f16, d_up_i8, d_up_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert unsafe { quant_hc_int4_fwht128_down(d_down_f16, &u8(d_down_i4), d_down_i4_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_fwht64_repack_i4(d_up_f16, d_up_i4, d_up_i4_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert stream_synchronize(stream) == 0

	mut r1_mix := []u16{len: hidden_dim}
	mut r1_post := []f32{len: hc_mult}
	mut r1_streams := []f32{len: k_dim}

	for rows in [1, 2, 4, 8] {
		post_elems := rows * hc_mult
		mix_elems := rows * hidden_dim
		dot_elems := rows * lowrank
		stream_elems := rows * k_dim

		// Law 33 NaN-poisoned output buffers with trailing canaries.
		mut h_post_poison := []f32{len: post_elems + canary_n, init: nan_f}
		mut h_dots_poison := []f32{len: dot_elems + canary_n, init: nan_f}
		mut h_mix_poison := []u16{len: mix_elems + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_post_poison[post_elems + c] = canary_f
			h_dots_poison[dot_elems + c] = canary_f
			h_mix_poison[mix_elems + c] = canary_h
		}

		// Reference run (INT8 gr_apply_down_up_int8_f16inj_f32).
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_ref := unsafe {
			gr_apply_down_up_int8_f16inj_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
		assert rc_ref == 0, 'wave206a ref failed rows=${rows}: rc=${rc_ref}'
		assert stream_synchronize(stream) == 0

		mut ref_post := []f32{len: post_elems}
		mut ref_mix := []u16{len: mix_elems}
		mut ref_streams := []f32{len: stream_elems}
		assert memcpy_sync(ref_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_mix.data, d_mixed, u64(mix_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		// Eager run of INT4 gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32.
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_fast := unsafe {
			gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
		assert rc_fast == 0, 'wave206a fast failed rows=${rows}: rc=${rc_fast}'
		assert stream_synchronize(stream) == 0

		mut eager_post := []f32{len: post_elems + canary_n}
		mut eager_mix := []u16{len: mix_elems + canary_n}
		mut eager_dots := []f32{len: dot_elems + canary_n}
		mut eager_streams := []f32{len: stream_elems}
		assert memcpy_sync(eager_post.data, d_post_out, u64(eager_post.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_mix.data, d_mixed, u64(eager_mix.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_dots.data, d_dots, u64(eager_dots.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		for c in 0 .. canary_n {
			assert eager_post[post_elems + c] == canary_f, 'wave206a eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave206a eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave206a eager dots canary corrupted rows=${rows} c=${c}'
		}

		if rows == 1 {
			for i in 0 .. hidden_dim {
				r1_mix[i] = eager_mix[i]
			}
			for i in 0 .. hc_mult {
				r1_post[i] = eager_post[i]
			}
			for i in 0 .. k_dim {
				r1_streams[i] = eager_streams[i]
			}
		} else if rows == 8 {
			// R_MODE==1 vs R_MODE==8 row-0 parity (< 1e-4).
			mut err_sq_r0_m := f64(0)
			mut ref_sq_r0_m := f64(0)
			for i in 0 .. hidden_dim {
				a := f64(w206a_f16_to_f32(r1_mix[i]))
				b := f64(w206a_f16_to_f32(eager_mix[i]))
				diff := a - b
				err_sq_r0_m += diff * diff
				ref_sq_r0_m += b * b
			}
			rel_r0_m := math.sqrt(err_sq_r0_m) / (math.sqrt(ref_sq_r0_m) + 1e-12)
			assert rel_r0_m < 1e-4, 'wave206a R_MODE=1 vs R_MODE=8 row-0 mix rel_l2=${rel_r0_m} >= 1e-4'

			mut err_sq_r0_p := f64(0)
			mut ref_sq_r0_p := f64(0)
			for i in 0 .. hc_mult {
				diff := f64(r1_post[i]) - f64(eager_post[i])
				err_sq_r0_p += diff * diff
				ref_sq_r0_p += f64(eager_post[i]) * f64(eager_post[i])
			}
			rel_r0_p := math.sqrt(err_sq_r0_p) / (math.sqrt(ref_sq_r0_p) + 1e-12)
			assert rel_r0_p < 1e-4, 'wave206a R_MODE=1 vs R_MODE=8 row-0 post rel_l2=${rel_r0_p} >= 1e-4'

			mut err_sq_r0_s := f64(0)
			mut ref_sq_r0_s := f64(0)
			for i in 0 .. k_dim {
				diff := f64(r1_streams[i]) - f64(eager_streams[i])
				err_sq_r0_s += diff * diff
				ref_sq_r0_s += f64(eager_streams[i]) * f64(eager_streams[i])
			}
			rel_r0_s := math.sqrt(err_sq_r0_s) / (math.sqrt(ref_sq_r0_s) + 1e-12)
			assert rel_r0_s < 1e-4, 'wave206a R_MODE=1 vs R_MODE=8 row-0 streams rel_l2=${rel_r0_s} >= 1e-4'
		}

		// Parity checks against INT8 reference: rel_l2 < 5e-3.
		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave206a streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 5e-3, 'wave206a streams rel_l2=${rel_l2_s} >= 5e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave206a post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 5e-3, 'wave206a post rel_l2=${rel_l2_p} >= 5e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		mut nonzero_m := 0
		for i in 0 .. mix_elems {
			a := f64(w206a_f16_to_f32(eager_mix[i]))
			b := f64(w206a_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave206a mix non-finite rows=${rows} i=${i}'
			if math.abs(a) > 1e-6 {
				nonzero_m++
			}
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		assert nonzero_m > mix_elems / 2, 'wave206a mix mostly zero rows=${rows}: nonzero=${nonzero_m}'
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave206a mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		// 3x bit-exact CUDA graph replays.
		assert stream_begin_capture(stream) == 0
		rc_cap := unsafe {
			gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
		assert rc_cap == 0, 'wave206a graph capture failed rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		for rep in 0 .. 3 {
			assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0

			mut rep_post := []f32{len: post_elems + canary_n}
			mut rep_mix := []u16{len: mix_elems + canary_n}
			mut rep_dots := []f32{len: dot_elems + canary_n}
			mut rep_streams := []f32{len: stream_elems}
			assert memcpy_sync(rep_post.data, d_post_out, u64(rep_post.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_mix.data, d_mixed, u64(rep_mix.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_dots.data, d_dots, u64(rep_dots.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

			for c in 0 .. canary_n {
				assert rep_post[post_elems + c] == canary_f, 'wave206a replay=${rep} post canary corrupted rows=${rows} c=${c}'
				assert rep_mix[mix_elems + c] == canary_h, 'wave206a replay=${rep} mix canary corrupted rows=${rows} c=${c}'
				assert rep_dots[dot_elems + c] == canary_f, 'wave206a replay=${rep} dots canary corrupted rows=${rows} c=${c}'
			}
			for i in 0 .. post_elems {
				assert math.f32_bits(rep_post[i]) == math.f32_bits(eager_post[i]), 'wave206a replay=${rep} post mismatch rows=${rows} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert rep_mix[i] == eager_mix[i], 'wave206a replay=${rep} mix mismatch rows=${rows} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert math.f32_bits(rep_streams[i]) == math.f32_bits(eager_streams[i]), 'wave206a replay=${rep} streams mismatch rows=${rows} i=${i}'
			}
		}
		graph_destroy_pair(gr, ex)
	}
}

// =============================================================================
// Source section: ffi_wave207a_gpu_test.v
// =============================================================================

fn w207a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w207a_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut e := -14
		mut m := mant
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03FF
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7F800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn w207a_rel_l2_f16(a []u16, b []u16, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		fa := f64(w207a_f16_to_f32(a[i]))
		fb := f64(w207a_f16_to_f32(b[i]))
		d := fa - fb
		diff_sq += d * d
		ref_sq += fb * fb
	}
	return math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
}

fn w207a_rel_l2_f32(a []f32, b []f32, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		d := f64(a[i]) - f64(b[i])
		diff_sq += d * d
		ref_sq += f64(b[i]) * f64(b[i])
	}
	return math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
}

fn test_wave207a_gr_mix_int4_decode_c1_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	rows := 1
	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim
	num_groups := k_dim / 128
	eps := f32(1e-6)
	canary_n := 64
	canary_f := f32(54321.125)
	canary_h := u16(0xCAFE)
	nan_f := f32(math.nan())
	nan_h := u16(0x7E00)

	mut seed := u32(0x207A0001)
	mut h_streams_init := []f32{len: rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w207a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w207a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w207a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w207a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w207a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
	}

	d_streams := malloc_device(u64(rows * k_dim) * 4) or { panic(err) }
	d_sub := malloc_device(u64(rows * hidden_dim) * 2) or { panic(err) }
	d_mixed := malloc_device(u64(rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_prev_post := malloc_device(u64(rows * hc_mult) * 4) or { panic(err) }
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
	d_post_out := malloc_device(u64(rows * hc_mult + canary_n) * 4) or { panic(err) }
	d_dots := malloc_device(u64(rows * lowrank + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_streams)
		free_device(d_sub)
		free_device(d_mixed)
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

	assert memcpy_sync(d_sub, h_sub_init.data, u64(h_sub_init.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_f16, h_down_f16.data, u64(h_down_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_f16, h_up_f16.data, u64(h_up_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj_f16, h_inj_f16.data, u64(h_inj_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	assert unsafe { quant_hc_int8_g128(d_down_f16, &i8(d_down_i8), d_down_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_repack_i8(d_up_f16, d_up_i8, d_up_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert unsafe { quant_hc_int4_fwht128_down(d_down_f16, &u8(d_down_i4), d_down_i4_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_fwht64_repack_i4(d_up_f16, d_up_i4, d_up_i4_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert stream_synchronize(stream) == 0

	mut poison_mixed := []u16{len: rows * hidden_dim + canary_n, init: nan_h}
	for i in rows * hidden_dim .. poison_mixed.len {
		poison_mixed[i] = canary_h
	}
	mut poison_post := []f32{len: rows * hc_mult + canary_n, init: nan_f}
	for i in rows * hc_mult .. poison_post.len {
		poison_post[i] = canary_f
	}
	mut poison_dots := []f32{len: rows * lowrank + canary_n, init: nan_f}
	for i in rows * lowrank .. poison_dots.len {
		poison_dots[i] = canary_f
	}

	// 1. Reference INT8 run
	assert memcpy_sync(d_streams, h_streams_init.data, u64(h_streams_init.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_mixed, poison_mixed.data, u64(poison_mixed.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_post_out, poison_post.data, u64(poison_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dots, poison_dots.data, u64(poison_dots.len) * 4, cuda_memcpy_host_to_device) == 0
	assert unsafe {
		gr_apply_down_up_int8_f16inj_f32(&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16, eps, &f32(d_post_out),
			d_mixed, d_dots, i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
	} == 0
	assert stream_synchronize(stream) == 0
	mut ref_i8_mixed := []u16{len: rows * hidden_dim + canary_n}
	mut ref_i8_post := []f32{len: rows * hc_mult + canary_n}
	assert memcpy_sync(ref_i8_mixed.data, d_mixed, u64(ref_i8_mixed.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_i8_post.data, d_post_out, u64(ref_i8_post.len) * 4, cuda_memcpy_device_to_host) == 0

	// 2. Reference INT4 batch_fast run
	assert memcpy_sync(d_streams, h_streams_init.data, u64(h_streams_init.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_mixed, poison_mixed.data, u64(poison_mixed.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_post_out, poison_post.data, u64(poison_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dots, poison_dots.data, u64(poison_dots.len) * 4, cuda_memcpy_host_to_device) == 0
	assert unsafe {
		gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(&f32(d_streams), d_sub, &f32(d_prev_post),
			d_norm_w, &u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16, eps,
			&f32(d_post_out), d_mixed, d_dots, i32(rows), i32(hidden_dim), i32(hc_mult),
			i32(lowrank), stream)
	} == 0
	assert stream_synchronize(stream) == 0
	mut ref_bf_mixed := []u16{len: rows * hidden_dim + canary_n}
	mut ref_bf_post := []f32{len: rows * hc_mult + canary_n}
	mut ref_bf_streams := []f32{len: rows * k_dim}
	assert memcpy_sync(ref_bf_mixed.data, d_mixed, u64(ref_bf_mixed.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_bf_post.data, d_post_out, u64(ref_bf_post.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_bf_streams.data, d_streams, u64(ref_bf_streams.len) * 4, cuda_memcpy_device_to_host) == 0

	// 3. Wave 207A 2-kernel 0-spin INT4 decode run
	assert memcpy_sync(d_streams, h_streams_init.data, u64(h_streams_init.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_mixed, poison_mixed.data, u64(poison_mixed.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_post_out, poison_post.data, u64(poison_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dots, poison_dots.data, u64(poison_dots.len) * 4, cuda_memcpy_host_to_device) == 0
	assert unsafe {
		gr_apply_down_up_int4_fwht_f16inj_decode_f32(&f32(d_streams), d_sub, &f32(d_prev_post),
			d_norm_w, &u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16, eps,
			&f32(d_post_out), d_mixed, d_dots, i32(rows), i32(hidden_dim), i32(hc_mult),
			i32(lowrank), stream)
	} == 0
	assert stream_synchronize(stream) == 0
	mut got_mixed := []u16{len: rows * hidden_dim + canary_n}
	mut got_post := []f32{len: rows * hc_mult + canary_n}
	mut got_dots := []f32{len: rows * lowrank + canary_n}
	mut got_streams := []f32{len: rows * k_dim}
	assert memcpy_sync(got_mixed.data, d_mixed, u64(got_mixed.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_post.data, d_post_out, u64(got_post.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_dots.data, d_dots, u64(got_dots.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_streams.data, d_streams, u64(got_streams.len) * 4, cuda_memcpy_device_to_host) == 0

	// Verify no NaNs and trailing canaries intact
	for i in 0 .. rows * hidden_dim {
		assert !math.is_nan(f64(w207a_f16_to_f32(got_mixed[i])))
	}
	for i in rows * hidden_dim .. got_mixed.len {
		assert got_mixed[i] == canary_h
	}
	for i in 0 .. rows * hc_mult {
		assert !math.is_nan(f64(got_post[i]))
	}
	for i in rows * hc_mult .. got_post.len {
		assert got_post[i] == canary_f
	}
	for i in 0 .. rows * lowrank {
		assert !math.is_nan(f64(got_dots[i]))
	}
	for i in rows * lowrank .. got_dots.len {
		assert got_dots[i] == canary_f
	}

	// Parity vs INT4 batch_fast (rel_l2 < 1e-4) and INT8 reference (rel_l2 < 5e-3)
	assert w207a_rel_l2_f16(got_mixed, ref_bf_mixed, rows * hidden_dim) < 1e-4
	assert w207a_rel_l2_f32(got_post, ref_bf_post, rows * hc_mult) < 1e-4
	assert w207a_rel_l2_f32(got_streams, ref_bf_streams, rows * k_dim) < 1e-4
	assert w207a_rel_l2_f16(got_mixed, ref_i8_mixed, rows * hidden_dim) < 5e-3
	assert w207a_rel_l2_f32(got_post, ref_i8_post, rows * hc_mult) < 5e-3

	// 4. 3x bit-exact CUDA Graph replays
	assert stream_begin_capture(stream) == 0
	assert unsafe {
		gr_apply_down_up_int4_fwht_f16inj_decode_f32(&f32(d_streams), d_sub, &f32(d_prev_post),
			d_norm_w, &u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16, eps,
			&f32(d_post_out), d_mixed, d_dots, i32(rows), i32(hidden_dim), i32(hc_mult),
			i32(lowrank), stream)
	} == 0
	mut graph := Graph(unsafe { nil })
	mut graph_exec := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &graph, &graph_exec) == 0
	defer {
		graph_destroy_pair(graph, graph_exec)
	}

	mut replay_mixed := []u16{len: rows * hidden_dim + canary_n}
	mut replay_post := []f32{len: rows * hc_mult + canary_n}
	for _ in 0 .. 3 {
		assert memcpy_sync(d_streams, h_streams_init.data, u64(h_streams_init.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, poison_mixed.data, u64(poison_mixed.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, poison_post.data, u64(poison_post.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, poison_dots.data, u64(poison_dots.len) * 4, cuda_memcpy_host_to_device) == 0
		assert graph_launch(graph_exec, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(replay_mixed.data, d_mixed, u64(replay_mixed.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(replay_post.data, d_post_out, u64(replay_post.len) * 4, cuda_memcpy_device_to_host) == 0
		for i in 0 .. rows * hidden_dim {
			assert replay_mixed[i] == got_mixed[i]
		}
		for i in rows * hidden_dim .. replay_mixed.len {
			assert replay_mixed[i] == canary_h
		}
		for i in 0 .. rows * hc_mult {
			assert math.f32_bits(replay_post[i]) == math.f32_bits(got_post[i])
		}
		for i in rows * hc_mult .. replay_post.len {
			assert replay_post[i] == canary_f
		}
	}
}

// =============================================================================
// Source section: ffi_wave209b_gpu_test.v
// =============================================================================

fn w209b_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w209b_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut e := -14
		mut m := mant
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03FF
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7F800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn test_wave209b_gr_mix_int4_fused_p25_zero_barrier3() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim
	num_groups := k_dim / 128
	max_rows := 8
	canary_n := 64
	canary_f := f32(54321.125)
	canary_h := u16(0xCAFE)
	nan_f := f32(math.nan())
	nan_h := u16(0x7E00)

	mut seed := u32(0x209B0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w209b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w209b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w209b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w209b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w209b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
	}

	d_streams := malloc_device(u64(max_rows * k_dim) * 4) or { panic(err) }
	d_sub := malloc_device(u64(max_rows * hidden_dim) * 2) or { panic(err) }
	d_mixed := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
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
		free_device(d_mixed)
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

	assert memcpy_sync(d_sub, h_sub_init.data, u64(h_sub_init.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_down_f16, h_down_f16.data, u64(h_down_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_f16, h_up_f16.data, u64(h_up_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_inj_f16, h_inj_f16.data, u64(h_inj_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	assert unsafe { quant_hc_int8_g128(d_down_f16, &i8(d_down_i8), d_down_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_repack_i8(d_up_f16, d_up_i8, d_up_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert unsafe { quant_hc_int4_fwht128_down(d_down_f16, &u8(d_down_i4), d_down_i4_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_fwht64_repack_i4(d_up_f16, d_up_i4, d_up_i4_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert stream_synchronize(stream) == 0

	for rows in [1, 2, 4, 8] {
		post_elems := rows * hc_mult
		mix_elems := rows * hidden_dim
		dot_elems := rows * lowrank
		stream_elems := rows * k_dim

		// Law 33 NaN-poisoned output buffers with trailing canaries.
		mut h_post_poison := []f32{len: post_elems + canary_n, init: nan_f}
		mut h_dots_poison := []f32{len: dot_elems + canary_n, init: nan_f}
		mut h_mix_poison := []u16{len: mix_elems + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_post_poison[post_elems + c] = canary_f
			h_dots_poison[dot_elems + c] = canary_f
			h_mix_poison[mix_elems + c] = canary_h
		}

		// Reference run (INT8 gr_apply_down_up_int8_f16inj_f32).
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_ref := unsafe {
			gr_apply_down_up_int8_f16inj_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
		assert rc_ref == 0, 'wave209b ref failed rows=${rows}: rc=${rc_ref}'
		assert stream_synchronize(stream) == 0

		mut ref_post := []f32{len: post_elems}
		mut ref_mix := []u16{len: mix_elems}
		mut ref_streams := []f32{len: stream_elems}
		assert memcpy_sync(ref_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_mix.data, d_mixed, u64(mix_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		// Eager run of INT4 gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32.
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_fast := unsafe {
			gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
		assert rc_fast == 0, 'wave209b fast failed rows=${rows}: rc=${rc_fast}'
		assert stream_synchronize(stream) == 0

		mut eager_post := []f32{len: post_elems + canary_n}
		mut eager_mix := []u16{len: mix_elems + canary_n}
		mut eager_dots := []f32{len: dot_elems + canary_n}
		mut eager_streams := []f32{len: stream_elems}
		assert memcpy_sync(eager_post.data, d_post_out, u64(eager_post.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_mix.data, d_mixed, u64(eager_mix.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_dots.data, d_dots, u64(eager_dots.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		for c in 0 .. canary_n {
			assert eager_post[post_elems + c] == canary_f, 'wave209b eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave209b eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave209b eager dots canary corrupted rows=${rows} c=${c}'
		}

		// Parity checks against INT8 reference: rel_l2 < 5e-3.
		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave209b streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 5e-3, 'wave209b streams rel_l2=${rel_l2_s} >= 5e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave209b post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 5e-3, 'wave209b post rel_l2=${rel_l2_p} >= 5e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		for i in 0 .. mix_elems {
			a := f64(w209b_f16_to_f32(eager_mix[i]))
			b := f64(w209b_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave209b mix non-finite rows=${rows} i=${i}'
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave209b mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		for i in 0 .. dot_elems {
			assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave209b dots non-finite rows=${rows} i=${i}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
		assert stream_begin_capture(stream) == 0
		rc_cap := unsafe {
			gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
				f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
		assert rc_cap == 0, 'wave209b graph capture failed rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		defer {
			graph_destroy_pair(gr, ex)
		}

		for rep in 0 .. 3 {
			assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0

			mut g_post := []f32{len: post_elems + canary_n}
			mut g_mix := []u16{len: mix_elems + canary_n}
			mut g_dots := []f32{len: dot_elems + canary_n}
			mut g_streams := []f32{len: stream_elems}
			assert memcpy_sync(g_post.data, d_post_out, u64(g_post.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(g_mix.data, d_mixed, u64(g_mix.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(g_dots.data, d_dots, u64(g_dots.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(g_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

			for c in 0 .. canary_n {
				assert g_post[post_elems + c] == canary_f, 'wave209b graph post canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_mix[mix_elems + c] == canary_h, 'wave209b graph mix canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_dots[dot_elems + c] == canary_f, 'wave209b graph dots canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. post_elems {
				assert math.f32_bits(g_post[i]) == math.f32_bits(eager_post[i]), 'wave209b graph post mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert g_mix[i] == eager_mix[i], 'wave209b graph mix mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. dot_elems {
				assert math.f32_bits(g_dots[i]) == math.f32_bits(eager_dots[i]), 'wave209b graph dots mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert math.f32_bits(g_streams[i]) == math.f32_bits(eager_streams[i]), 'wave209b graph streams mismatch rows=${rows} rep=${rep} i=${i}'
			}
		}
	}
}
