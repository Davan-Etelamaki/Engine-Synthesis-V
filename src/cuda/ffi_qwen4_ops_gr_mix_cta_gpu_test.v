// Qwen4 GR-Mix INT4 PDL, 160-CTA, 240-CTA split, and preload-overlap
// packed-T-INT8 parity and CUDA graph replay GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave197a_gpu_test.v
// =============================================================================

fn w197a_f32_to_f16(v f32) u16 {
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

fn w197a_f16_to_f32(h u16) f32 {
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

fn test_wave197a_gr_mix_int4_pdl_parity_and_graph_replay() {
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
	canary_f := f32(12345.625)
	canary_h := u16(0xBEEF)
	nan_f := f32(math.nan())
	nan_h := u16(0x7E00)

	mut seed := u32(0x197A0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w197a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w197a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w197a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w197a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w197a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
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

	assert quant_hc_int8_g128(d_down_f16, &i8(d_down_i8), d_down_sc, i32(lowrank), i32(k_dim), stream) == 0
	assert quantize_gr_up_repack_i8(d_up_f16, d_up_i8, d_up_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert quant_hc_int4_fwht128_down(d_down_f16, &u8(d_down_i4), d_down_i4_sc, i32(lowrank), i32(k_dim), stream) == 0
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
		rc_ref := gr_apply_down_up_int8_f16inj_f32(
			&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		assert rc_ref == 0, 'wave197a ref failed rows=${rows}: rc=${rc_ref}'
		assert stream_synchronize(stream) == 0

		mut ref_post := []f32{len: post_elems}
		mut ref_mix := []u16{len: mix_elems}
		mut ref_streams := []f32{len: stream_elems}
		assert memcpy_sync(ref_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_mix.data, d_mixed, u64(mix_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		// Eager run of INT4 PDL split (gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32).
		assert memcpy_sync(d_streams, h_streams_init.data, u64(stream_elems) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc_fast := gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
			&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		assert rc_fast == 0, 'wave197a fast failed rows=${rows}: rc=${rc_fast}'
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
			assert eager_post[post_elems + c] == canary_f, 'wave197a eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave197a eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave197a eager dots canary corrupted rows=${rows} c=${c}'
		}

		// Parity checks: rel_l2 < 1e-3 against reference on streams_f32, post_out, and mixed_f16.
		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave197a streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 1e-3, 'wave197a streams rel_l2=${rel_l2_s} >= 1e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave197a post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 1e-3, 'wave197a post rel_l2=${rel_l2_p} >= 1e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		for i in 0 .. mix_elems {
			a := f64(w197a_f16_to_f32(eager_mix[i]))
			b := f64(w197a_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave197a mix non-finite rows=${rows} i=${i}'
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave197a mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		for i in 0 .. dot_elems {
			assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave197a dots non-finite rows=${rows} i=${i}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
		assert stream_begin_capture(stream) == 0
		rc_cap := gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
			&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&u8(d_down_i4), d_down_i4_sc, &u8(d_up_i4), d_up_i4_sc, d_inj_f16,
			f32(1e-6), &f32(d_post_out), d_mixed, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		assert rc_cap == 0, 'wave197a graph capture failed rows=${rows}: rc=${rc_cap}'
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
				assert g_post[post_elems + c] == canary_f, 'wave197a graph post canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_mix[mix_elems + c] == canary_h, 'wave197a graph mix canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_dots[dot_elems + c] == canary_f, 'wave197a graph dots canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. post_elems {
				assert g_post[i] == eager_post[i], 'wave197a graph post mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert g_mix[i] == eager_mix[i], 'wave197a graph mix mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. dot_elems {
				assert g_dots[i] == eager_dots[i], 'wave197a graph dots mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert g_streams[i] == eager_streams[i], 'wave197a graph streams mismatch rows=${rows} rep=${rep} i=${i}'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave201a_gpu_test.v
// =============================================================================

fn w201a_f32_to_f16(v f32) u16 {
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

fn w201a_f16_to_f32(h u16) f32 {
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

fn test_wave201a_gr_mix_int4_160cta_parity_and_graph_replays() {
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

	mut seed := u32(0x201A0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w201a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w201a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w201a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w201a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w201a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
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
		assert rc_ref == 0, 'wave201a ref failed rows=${rows}: rc=${rc_ref}'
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
		assert rc_fast == 0, 'wave201a fast failed rows=${rows}: rc=${rc_fast}'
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
			assert eager_post[post_elems + c] == canary_f, 'wave201a eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave201a eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave201a eager dots canary corrupted rows=${rows} c=${c}'
		}

		// Parity checks against INT8 reference: rel_l2 < 5e-3.
		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave201a streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 5e-3, 'wave201a streams rel_l2=${rel_l2_s} >= 5e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave201a post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 5e-3, 'wave201a post rel_l2=${rel_l2_p} >= 5e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		for i in 0 .. mix_elems {
			a := f64(w201a_f16_to_f32(eager_mix[i]))
			b := f64(w201a_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave201a mix non-finite rows=${rows} i=${i}'
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave201a mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		for i in 0 .. dot_elems {
			assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave201a dots non-finite rows=${rows} i=${i}'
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
		assert rc_cap == 0, 'wave201a graph capture failed rows=${rows}: rc=${rc_cap}'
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
				assert g_post[post_elems + c] == canary_f, 'wave201a graph post canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_mix[mix_elems + c] == canary_h, 'wave201a graph mix canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_dots[dot_elems + c] == canary_f, 'wave201a graph dots canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. post_elems {
				assert math.f32_bits(g_post[i]) == math.f32_bits(eager_post[i]), 'wave201a graph post mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert g_mix[i] == eager_mix[i], 'wave201a graph mix mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. dot_elems {
				assert math.f32_bits(g_dots[i]) == math.f32_bits(eager_dots[i]), 'wave201a graph dots mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert math.f32_bits(g_streams[i]) == math.f32_bits(eager_streams[i]), 'wave201a graph streams mismatch rows=${rows} rep=${rep} i=${i}'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave203a_gpu_test.v
// =============================================================================

fn w203a_f32_to_f16(v f32) u16 {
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

fn w203a_f16_to_f32(h u16) f32 {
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

fn test_wave203a_gr_mix_int4_240cta_split_parity_and_graph_replays() {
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

	mut seed := u32(0x203A0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w203a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w203a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w203a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w203a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w203a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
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
		assert rc_ref == 0, 'wave203a ref failed rows=${rows}: rc=${rc_ref}'
		assert stream_synchronize(stream) == 0

		mut ref_post := []f32{len: post_elems}
		mut ref_mix := []u16{len: mix_elems}
		mut ref_streams := []f32{len: stream_elems}
		assert memcpy_sync(ref_post.data, d_post_out, u64(post_elems) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_mix.data, d_mixed, u64(mix_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_streams.data, d_streams, u64(stream_elems) * 4, cuda_memcpy_device_to_host) == 0

		// Eager run of INT4 240-CTA split-grid gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32.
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
		assert rc_fast == 0, 'wave203a fast failed rows=${rows}: rc=${rc_fast}'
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
			assert eager_post[post_elems + c] == canary_f, 'wave203a eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave203a eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave203a eager dots canary corrupted rows=${rows} c=${c}'
		}

		// Parity checks against INT8 reference: rel_l2 < 5e-3.
		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave203a streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 5e-3, 'wave203a streams rel_l2=${rel_l2_s} >= 5e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave203a post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 5e-3, 'wave203a post rel_l2=${rel_l2_p} >= 5e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		for i in 0 .. mix_elems {
			a := f64(w203a_f16_to_f32(eager_mix[i]))
			b := f64(w203a_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave203a mix non-finite rows=${rows} i=${i}'
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave203a mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		for i in 0 .. dot_elems {
			assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave203a dots non-finite rows=${rows} i=${i}'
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
		assert rc_cap == 0, 'wave203a graph capture failed rows=${rows}: rc=${rc_cap}'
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
				assert g_post[post_elems + c] == canary_f, 'wave203a graph post canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_mix[mix_elems + c] == canary_h, 'wave203a graph mix canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_dots[dot_elems + c] == canary_f, 'wave203a graph dots canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. post_elems {
				assert math.f32_bits(g_post[i]) == math.f32_bits(eager_post[i]), 'wave203a graph post mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert g_mix[i] == eager_mix[i], 'wave203a graph mix mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. dot_elems {
				assert math.f32_bits(g_dots[i]) == math.f32_bits(eager_dots[i]), 'wave203a graph dots mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert math.f32_bits(g_streams[i]) == math.f32_bits(eager_streams[i]), 'wave203a graph streams mismatch rows=${rows} rep=${rep} i=${i}'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave205c_gpu_test.v
// =============================================================================

fn w205c_f32_to_f16(v f32) u16 {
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

fn w205c_f16_to_f32(h u16) f32 {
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

fn test_wave205c_gr_mix_int4_preload_overlap_and_packed_t_i8() {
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

	mut seed := u32(0x205C0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w205c_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w205c_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w205c_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w205c_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w205c_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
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
		assert rc_ref == 0, 'wave205c ref failed rows=${rows}: rc=${rc_ref}'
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
		assert rc_fast == 0, 'wave205c fast failed rows=${rows}: rc=${rc_fast}'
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
			assert eager_post[post_elems + c] == canary_f, 'wave205c eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave205c eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave205c eager dots canary corrupted rows=${rows} c=${c}'
		}

		// Parity checks against INT8 reference: rel_l2 < 5e-3.
		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave205c streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 5e-3, 'wave205c streams rel_l2=${rel_l2_s} >= 5e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave205c post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 5e-3, 'wave205c post rel_l2=${rel_l2_p} >= 5e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		for i in 0 .. mix_elems {
			a := f64(w205c_f16_to_f32(eager_mix[i]))
			b := f64(w205c_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave205c mix non-finite rows=${rows} i=${i}'
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave205c mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		for i in 0 .. dot_elems {
			assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave205c dots non-finite rows=${rows} i=${i}'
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
		assert rc_cap == 0, 'wave205c graph capture failed rows=${rows}: rc=${rc_cap}'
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
				assert g_post[post_elems + c] == canary_f, 'wave205c graph post canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_mix[mix_elems + c] == canary_h, 'wave205c graph mix canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_dots[dot_elems + c] == canary_f, 'wave205c graph dots canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. post_elems {
				assert math.f32_bits(g_post[i]) == math.f32_bits(eager_post[i]), 'wave205c graph post mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert g_mix[i] == eager_mix[i], 'wave205c graph mix mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. dot_elems {
				assert math.f32_bits(g_dots[i]) == math.f32_bits(eager_dots[i]), 'wave205c graph dots mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert math.f32_bits(g_streams[i]) == math.f32_bits(eager_streams[i]), 'wave205c graph streams mismatch rows=${rows} rep=${rep} i=${i}'
			}
		}
	}
}
