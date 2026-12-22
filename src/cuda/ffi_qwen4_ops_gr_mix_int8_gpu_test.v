// Qwen4 GR-Mix INT8 224-thread L2 prefetch, deferred inject c4/c8,
// and r1 decluster dtile8 parity GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave210b_gpu_test.v
// =============================================================================

fn w210b_f32_to_f16(v f32) u16 {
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

fn w210b_f16_to_f32(h u16) f32 {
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

fn w210b_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn test_wave210b_gr_mix_int8_224t_l2_prefetch() {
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
	rms_eps := f32(1e-6)
	canary_n := 64
	canary_f := f32(54321.125)
	canary_h := u16(0xCAFE)
	nan_f := f32(math.nan())
	nan_h := u16(0x7E00)

	mut seed := u32(0x210B0001)
	mut h_streams_init := []f32{len: rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w210b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w210b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w210b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w210b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w210b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
	}

	// CPU FP32 reference for rows=1.
	mut ref_streams := []f64{len: k_dim}
	mut ref_norm := []f64{len: k_dim}
	for h in 0 .. hc_mult {
		pw := f64(h_prev_post[h])
		mut sum_sq := f64(0)
		for d in 0 .. hidden_dim {
			idx := h * hidden_dim + d
			s_val := f64(h_streams_init[idx]) + pw * f64(w210b_f16_to_f32(h_sub_init[d]))
			ref_streams[idx] = s_val
			sum_sq += s_val * s_val
		}
		rmr := 1.0 / math.sqrt(sum_sq / f64(hidden_dim) + f64(rms_eps))
		for d in 0 .. hidden_dim {
			idx := h * hidden_dim + d
			nw := f64(w210b_f16_to_f32(h_norm_w[idx]))
			ref_norm[idx] = ref_streams[idx] * rmr * (1.0 + nw)
		}
	}
	inv_hc := 1.0 / f64(hc_mult)
	mut ref_dots := []f64{len: lowrank}
	for i in 0 .. lowrank {
		mut dot := f64(0)
		base := i * k_dim
		for k in 0 .. k_dim {
			dot += ref_norm[k] * f64(w210b_f16_to_f32(h_down_f16[base + k]))
		}
		scaled := dot * inv_hc
		ref_dots[i] = scaled * w210b_sigmoid(scaled)
	}
	mut ref_post := []f64{len: hc_mult}
	for h in 0 .. hc_mult {
		mut dot := f64(0)
		base := h * k_dim
		for k in 0 .. k_dim {
			dot += ref_norm[k] * f64(w210b_f16_to_f32(h_inj_f16[base + k]))
		}
		ref_post[h] = 2.0 * w210b_sigmoid(dot * inv_hc)
	}
	mut ref_mix := []f64{len: hidden_dim}
	for h in 0 .. hc_mult {
		for d in 0 .. hidden_dim {
			row_idx := h * hidden_dim + d
			base := row_idx * lowrank
			mut u_dot := f64(0)
			for i in 0 .. lowrank {
				u_dot += f64(w210b_f16_to_f32(h_up_f16[base + i])) * ref_dots[i]
			}
			ref_mix[d] += w210b_sigmoid(u_dot) * ref_norm[row_idx]
		}
	}
	for d in 0 .. hidden_dim {
		ref_mix[d] *= inv_hc
	}

	d_streams := malloc_device(u64(k_dim) * 4) or { panic(err) }
	d_sub := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_mixed := malloc_device(u64(hidden_dim + canary_n) * 2) or { panic(err) }
	d_prev_post := malloc_device(u64(hc_mult) * 4) or { panic(err) }
	d_norm_w := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_down_f16 := malloc_device(u64(lowrank * k_dim) * 2) or { panic(err) }
	d_up_f16 := malloc_device(u64(k_dim * lowrank) * 2) or { panic(err) }
	d_inj_f16 := malloc_device(u64(hc_mult * k_dim) * 2) or { panic(err) }
	d_down_i8 := malloc_device(u64(lowrank * k_dim)) or { panic(err) }
	d_down_sc := malloc_device(u64(lowrank * num_groups) * 2) or { panic(err) }
	d_up_i8 := malloc_device(u64(k_dim * lowrank)) or { panic(err) }
	d_up_sc := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_post_out := malloc_device(u64(hc_mult + canary_n) * 4) or { panic(err) }
	d_dots := malloc_device(u64(lowrank + canary_n) * 4) or { panic(err) }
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
	assert stream_synchronize(stream) == 0

	// Law 33 NaN-poisoned output buffers with trailing canaries.
	mut h_post_poison := []f32{len: hc_mult + canary_n, init: nan_f}
	mut h_dots_poison := []f32{len: lowrank + canary_n, init: nan_f}
	mut h_mix_poison := []u16{len: hidden_dim + canary_n, init: nan_h}
	for c in 0 .. canary_n {
		h_post_poison[hc_mult + c] = canary_f
		h_dots_poison[lowrank + c] = canary_f
		h_mix_poison[hidden_dim + c] = canary_h
	}

	// Eager run of gr_apply_down_up_int8_f16inj_f32 at rows=1.
	assert memcpy_sync(d_streams, h_streams_init.data, u64(k_dim) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
	rc_eager := unsafe {
		gr_apply_down_up_int8_f16inj_f32(
			&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
			rms_eps, &f32(d_post_out), d_mixed, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
	}
	assert rc_eager == 0, 'wave210b eager failed: rc=${rc_eager}'
	assert stream_synchronize(stream) == 0

	mut eager_post := []f32{len: hc_mult + canary_n}
	mut eager_mix := []u16{len: hidden_dim + canary_n}
	mut eager_dots := []f32{len: lowrank + canary_n}
	mut eager_streams := []f32{len: k_dim}
	assert memcpy_sync(eager_post.data, d_post_out, u64(eager_post.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(eager_mix.data, d_mixed, u64(eager_mix.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(eager_dots.data, d_dots, u64(eager_dots.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(eager_streams.data, d_streams, u64(k_dim) * 4, cuda_memcpy_device_to_host) == 0

	for c in 0 .. canary_n {
		assert eager_post[hc_mult + c] == canary_f, 'wave210b eager post canary corrupted c=${c}'
		assert eager_mix[hidden_dim + c] == canary_h, 'wave210b eager mix canary corrupted c=${c}'
		assert eager_dots[lowrank + c] == canary_f, 'wave210b eager dots canary corrupted c=${c}'
	}

	// Parity checks vs CPU FP32 reference (rel_l2 < 5e-3).
	mut err_sq_s := f64(0)
	mut ref_sq_s := f64(0)
	for i in 0 .. k_dim {
		assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave210b streams non-finite i=${i}'
		diff := f64(eager_streams[i]) - ref_streams[i]
		err_sq_s += diff * diff
		ref_sq_s += ref_streams[i] * ref_streams[i]
	}
	rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
	assert rel_l2_s < 5e-3, 'wave210b streams rel_l2=${rel_l2_s} >= 5e-3'

	mut err_sq_p := f64(0)
	mut ref_sq_p := f64(0)
	for i in 0 .. hc_mult {
		assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave210b post non-finite i=${i}'
		diff := f64(eager_post[i]) - ref_post[i]
		err_sq_p += diff * diff
		ref_sq_p += ref_post[i] * ref_post[i]
	}
	rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
	assert rel_l2_p < 5e-3, 'wave210b post rel_l2=${rel_l2_p} >= 5e-3'

	mut err_sq_d := f64(0)
	mut ref_sq_d := f64(0)
	for i in 0 .. lowrank {
		assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave210b dots non-finite i=${i}'
		diff := f64(eager_dots[i]) - ref_dots[i]
		err_sq_d += diff * diff
		ref_sq_d += ref_dots[i] * ref_dots[i]
	}
	rel_l2_d := math.sqrt(err_sq_d) / (math.sqrt(ref_sq_d) + 1e-12)
	assert rel_l2_d < 1.5e-2, 'wave210b dots rel_l2=${rel_l2_d} >= 1.5e-2'

	mut err_sq_m := f64(0)
	mut ref_sq_m := f64(0)
	for i in 0 .. hidden_dim {
		a := f64(w210b_f16_to_f32(eager_mix[i]))
		assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave210b mix non-finite i=${i}'
		diff := a - ref_mix[i]
		err_sq_m += diff * diff
		ref_sq_m += ref_mix[i] * ref_mix[i]
	}
	rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
	assert rel_l2_m < 1.5e-2, 'wave210b mix rel_l2=${rel_l2_m} >= 1.5e-2'

	// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
	assert stream_begin_capture(stream) == 0
	rc_cap := unsafe {
		gr_apply_down_up_int8_f16inj_f32(
			&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
			&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
			rms_eps, &f32(d_post_out), d_mixed, d_dots,
			i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
	}
	assert rc_cap == 0, 'wave210b graph capture failed: rc=${rc_cap}'
	mut gr := Graph(unsafe { nil })
	mut ex := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	for rep in 0 .. 3 {
		assert memcpy_sync(d_streams, h_streams_init.data, u64(k_dim) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0

		mut g_post := []f32{len: hc_mult + canary_n}
		mut g_mix := []u16{len: hidden_dim + canary_n}
		mut g_dots := []f32{len: lowrank + canary_n}
		mut g_streams := []f32{len: k_dim}
		assert memcpy_sync(g_post.data, d_post_out, u64(g_post.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(g_mix.data, d_mixed, u64(g_mix.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(g_dots.data, d_dots, u64(g_dots.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(g_streams.data, d_streams, u64(k_dim) * 4, cuda_memcpy_device_to_host) == 0

		for c in 0 .. canary_n {
			assert g_post[hc_mult + c] == canary_f, 'wave210b graph post canary corrupted rep=${rep} c=${c}'
			assert g_mix[hidden_dim + c] == canary_h, 'wave210b graph mix canary corrupted rep=${rep} c=${c}'
			assert g_dots[lowrank + c] == canary_f, 'wave210b graph dots canary corrupted rep=${rep} c=${c}'
		}
		for i in 0 .. hc_mult {
			assert math.f32_bits(g_post[i]) == math.f32_bits(eager_post[i]), 'wave210b graph post mismatch rep=${rep} i=${i}'
		}
		for i in 0 .. hidden_dim {
			assert g_mix[i] == eager_mix[i], 'wave210b graph mix mismatch rep=${rep} i=${i}'
		}
		for i in 0 .. lowrank {
			assert math.f32_bits(g_dots[i]) == math.f32_bits(eager_dots[i]), 'wave210b graph dots mismatch rep=${rep} i=${i}'
		}
		for i in 0 .. k_dim {
			assert math.f32_bits(g_streams[i]) == math.f32_bits(eager_streams[i]), 'wave210b graph streams mismatch rep=${rep} i=${i}'
		}
	}
}

// =============================================================================
// Source section: ffi_wave218b_gpu_test.v
// =============================================================================

fn w218b_f32_to_f16(v f32) u16 {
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

fn w218b_f16_to_f32(h u16) f32 {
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

fn test_wave218b_gr_mix_int4_deferred_inject_c4_c8() {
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

	mut seed := u32(0x218B0001)
	mut h_streams_init := []f32{len: max_rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w218b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: max_rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w218b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w218b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w218b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w218b_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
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

	for rows in [4, 8] {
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
		assert rc_ref == 0, 'wave218b ref failed rows=${rows}: rc=${rc_ref}'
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
		assert rc_fast == 0, 'wave218b fast failed rows=${rows}: rc=${rc_fast}'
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
			assert eager_post[post_elems + c] == canary_f, 'wave218b eager post canary corrupted rows=${rows} c=${c}'
			assert eager_mix[mix_elems + c] == canary_h, 'wave218b eager mix canary corrupted rows=${rows} c=${c}'
			assert eager_dots[dot_elems + c] == canary_f, 'wave218b eager dots canary corrupted rows=${rows} c=${c}'
		}

		mut err_sq_s := f64(0)
		mut ref_sq_s := f64(0)
		for i in 0 .. stream_elems {
			assert !math.is_nan(eager_streams[i]) && !math.is_inf(eager_streams[i], 0), 'wave218b streams non-finite rows=${rows} i=${i}'
			diff := f64(eager_streams[i]) - f64(ref_streams[i])
			err_sq_s += diff * diff
			ref_sq_s += f64(ref_streams[i]) * f64(ref_streams[i])
		}
		rel_l2_s := math.sqrt(err_sq_s) / (math.sqrt(ref_sq_s) + 1e-12)
		assert rel_l2_s < 5e-3, 'wave218b streams rel_l2=${rel_l2_s} >= 5e-3 rows=${rows}'

		mut err_sq_p := f64(0)
		mut ref_sq_p := f64(0)
		for i in 0 .. post_elems {
			assert !math.is_nan(eager_post[i]) && !math.is_inf(eager_post[i], 0), 'wave218b post non-finite rows=${rows} i=${i}'
			diff := f64(eager_post[i]) - f64(ref_post[i])
			err_sq_p += diff * diff
			ref_sq_p += f64(ref_post[i]) * f64(ref_post[i])
		}
		rel_l2_p := math.sqrt(err_sq_p) / (math.sqrt(ref_sq_p) + 1e-12)
		assert rel_l2_p < 5e-3, 'wave218b post rel_l2=${rel_l2_p} >= 5e-3 rows=${rows}'

		mut err_sq_m := f64(0)
		mut ref_sq_m := f64(0)
		for i in 0 .. mix_elems {
			a := f64(w218b_f16_to_f32(eager_mix[i]))
			b := f64(w218b_f16_to_f32(ref_mix[i]))
			assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave218b mix non-finite rows=${rows} i=${i}'
			diff := a - b
			err_sq_m += diff * diff
			ref_sq_m += b * b
		}
		rel_l2_m := math.sqrt(err_sq_m) / (math.sqrt(ref_sq_m) + 1e-12)
		assert rel_l2_m < 5e-3, 'wave218b mix rel_l2=${rel_l2_m} >= 5e-3 rows=${rows}'

		for i in 0 .. dot_elems {
			assert !math.is_nan(eager_dots[i]) && !math.is_inf(eager_dots[i], 0), 'wave218b dots non-finite rows=${rows} i=${i}'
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
		assert rc_cap == 0, 'wave218b graph capture failed rows=${rows}: rc=${rc_cap}'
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
				assert g_post[post_elems + c] == canary_f, 'wave218b graph post canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_mix[mix_elems + c] == canary_h, 'wave218b graph mix canary corrupted rows=${rows} rep=${rep} c=${c}'
				assert g_dots[dot_elems + c] == canary_f, 'wave218b graph dots canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. post_elems {
				assert math.f32_bits(g_post[i]) == math.f32_bits(eager_post[i]), 'wave218b graph post mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. mix_elems {
				assert g_mix[i] == eager_mix[i], 'wave218b graph mix mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. dot_elems {
				assert math.f32_bits(g_dots[i]) == math.f32_bits(eager_dots[i]), 'wave218b graph dots mismatch rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. stream_elems {
				assert math.f32_bits(g_streams[i]) == math.f32_bits(eager_streams[i]), 'wave218b graph streams mismatch rows=${rows} rep=${rep} i=${i}'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave221a_gpu_test.v
// =============================================================================

fn w221a_f32_to_f16(v f32) u16 {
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

fn w221a_f16_to_f32(h u16) f32 {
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

fn w221a_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn w221a_rel_l2_f32(got []f32, want []f64, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave221a ${label} non-finite at idx=${i}'
		d := g - want[i]
		diff_sq += d * d
		ref_sq += want[i] * want[i]
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w221a_rel_l2_f16(got []u16, want []f64, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w221a_f16_to_f32(got[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave221a ${label} non-finite at idx=${i}: bits=0x${got[i]:04x}'
		d := g - want[i]
		diff_sq += d * d
		ref_sq += want[i] * want[i]
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w221a_run_case(exact_f16_inj bool) {
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	rows := 1
	hidden_dim := 2560
	hc_mult := 4
	lowrank := 320
	k_dim := hc_mult * hidden_dim
	num_groups := k_dim / 128
	rms_eps := f32(1e-6)
	canary_n := 64
	canary_f := f32(54321.125)
	canary_h := u16(0xCAFE)
	nan_f := f32(math.nan())
	nan_h := u16(0x7E00)

	mut seed := if exact_f16_inj { u32(0x221A0001) } else { u32(0x221A0002) }
	mut h_streams_init := []f32{len: rows * k_dim}
	for i in 0 .. h_streams_init.len {
		seed = seed * 1664525 + 1013904223
		h_streams_init[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
	}
	mut h_sub_init := []u16{len: rows * hidden_dim}
	for i in 0 .. h_sub_init.len {
		seed = seed * 1664525 + 1013904223
		h_sub_init[i] = w221a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_prev_post := []f32{len: rows * hc_mult}
	for i in 0 .. h_prev_post.len {
		seed = seed * 1664525 + 1013904223
		h_prev_post[i] = 0.8 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
	}
	mut h_norm_w := []u16{len: k_dim}
	for i in 0 .. k_dim {
		seed = seed * 1664525 + 1013904223
		h_norm_w[i] = w221a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_down_f16 := []u16{len: lowrank * k_dim}
	for i in 0 .. h_down_f16.len {
		seed = seed * 1664525 + 1013904223
		h_down_f16[i] = w221a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_up_f16 := []u16{len: k_dim * lowrank}
	for i in 0 .. h_up_f16.len {
		seed = seed * 1664525 + 1013904223
		h_up_f16[i] = w221a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.02)
	}
	mut h_inj_f16 := []u16{len: hc_mult * k_dim}
	for i in 0 .. h_inj_f16.len {
		seed = seed * 1664525 + 1013904223
		h_inj_f16[i] = w221a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
	}

	// Exact CPU FP32/FP64 reference for rows = 1.
	mut ref_streams := []f64{len: k_dim}
	mut ref_norm := []f64{len: k_dim}
	for h in 0 .. hc_mult {
		pw := f64(h_prev_post[h])
		mut sum_sq := f64(0.0)
		for d in 0 .. hidden_dim {
			idx := h * hidden_dim + d
			s_val := f64(h_streams_init[idx]) + pw * f64(w221a_f16_to_f32(h_sub_init[d]))
			ref_streams[idx] = s_val
			sum_sq += s_val * s_val
		}
		rmr := 1.0 / math.sqrt(sum_sq / f64(hidden_dim) + f64(rms_eps))
		for d in 0 .. hidden_dim {
			idx := h * hidden_dim + d
			nw := f64(w221a_f16_to_f32(h_norm_w[idx]))
			ref_norm[idx] = ref_streams[idx] * rmr * (1.0 + nw)
		}
	}
	inv_hc := 1.0 / f64(hc_mult)
	mut ref_dots := []f64{len: lowrank}
	for i in 0 .. lowrank {
		mut dot := f64(0.0)
		base := i * k_dim
		for k in 0 .. k_dim {
			dot += ref_norm[k] * f64(w221a_f16_to_f32(h_down_f16[base + k]))
		}
		scaled := dot * inv_hc
		ref_dots[i] = scaled * w221a_sigmoid(scaled)
	}
	mut ref_post := []f64{len: hc_mult}
	for h in 0 .. hc_mult {
		mut dot := f64(0.0)
		base := h * k_dim
		for k in 0 .. k_dim {
			dot += ref_norm[k] * f64(w221a_f16_to_f32(h_inj_f16[base + k]))
		}
		ref_post[h] = 2.0 * w221a_sigmoid(dot * inv_hc)
	}
	mut ref_mix := []f64{len: hidden_dim}
	for h in 0 .. hc_mult {
		for d in 0 .. hidden_dim {
			row_idx := h * hidden_dim + d
			base := row_idx * lowrank
			mut u_dot := f64(0.0)
			for i in 0 .. lowrank {
				u_dot += f64(w221a_f16_to_f32(h_up_f16[base + i])) * ref_dots[i]
			}
			ref_mix[d] += w221a_sigmoid(u_dot) * ref_norm[row_idx]
		}
	}
	for d in 0 .. hidden_dim {
		ref_mix[d] *= inv_hc
	}

	d_streams := malloc_device(u64(k_dim) * 4) or { panic(err) }
	d_sub := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_mixed := malloc_device(u64(hidden_dim + canary_n) * 2) or { panic(err) }
	d_prev_post := malloc_device(u64(hc_mult) * 4) or { panic(err) }
	d_norm_w := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_down_f16 := malloc_device(u64(lowrank * k_dim) * 2) or { panic(err) }
	d_up_f16 := malloc_device(u64(k_dim * lowrank) * 2) or { panic(err) }
	d_inj_f16 := malloc_device(u64(hc_mult * k_dim) * 2) or { panic(err) }
	d_down_i8 := malloc_device(u64(lowrank * k_dim)) or { panic(err) }
	d_down_sc := malloc_device(u64(lowrank * num_groups) * 2) or { panic(err) }
	d_up_i8 := malloc_device(u64(k_dim * lowrank)) or { panic(err) }
	d_up_sc := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_inj_i8 := malloc_device(u64(hc_mult * k_dim)) or { panic(err) }
	d_inj_sc := malloc_device(u64(hc_mult * num_groups) * 2) or { panic(err) }
	d_post_out := malloc_device(u64(hc_mult + canary_n) * 4) or { panic(err) }
	d_dots := malloc_device(u64(lowrank + canary_n) * 4) or { panic(err) }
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
		free_device(d_inj_i8)
		free_device(d_inj_sc)
		free_device(d_post_out)
		free_device(d_dots)
	}

	assert memcpy_async(d_sub, h_sub_init.data, u64(h_sub_init.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_prev_post, h_prev_post.data, u64(h_prev_post.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_down_f16, h_down_f16.data, u64(h_down_f16.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_up_f16, h_up_f16.data, u64(h_up_f16.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_inj_f16, h_inj_f16.data, u64(h_inj_f16.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	assert unsafe { quant_hc_int8_g128(d_down_f16, &i8(d_down_i8), d_down_sc, i32(lowrank), i32(k_dim), stream) } == 0
	assert quantize_gr_up_repack_i8(d_up_f16, d_up_i8, d_up_sc, i32(hc_mult), i32(hidden_dim), i32(lowrank), stream) == 0
	assert unsafe { quant_hc_int8_g128(d_inj_f16, &i8(d_inj_i8), d_inj_sc, i32(hc_mult), i32(k_dim), stream) } == 0
	assert stream_synchronize(stream) == 0

	mut h_post_poison := []f32{len: hc_mult + canary_n, init: nan_f}
	mut h_dots_poison := []f32{len: lowrank + canary_n, init: nan_f}
	mut h_mix_poison := []u16{len: hidden_dim + canary_n, init: nan_h}
	for c in 0 .. canary_n {
		h_post_poison[hc_mult + c] = canary_f
		h_dots_poison[lowrank + c] = canary_f
		h_mix_poison[hidden_dim + c] = canary_h
	}

	// Poison + reset streams on the same non-blocking stream before eager run.
	assert memcpy_async(d_streams, h_streams_init.data, u64(k_dim) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	rc_eager := if exact_f16_inj {
		unsafe {
			gr_apply_down_up_int8_f16inj_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
				rms_eps, &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
	} else {
		unsafe {
			gr_apply_down_up_int8_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, &i8(d_inj_i8), d_inj_sc,
				rms_eps, &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
	}
	assert rc_eager == 0, 'wave221a eager failed: rc=${rc_eager}'
	assert stream_synchronize(stream) == 0

	mut eager_post := []f32{len: hc_mult + canary_n}
	mut eager_mix := []u16{len: hidden_dim + canary_n}
	mut eager_dots := []f32{len: lowrank + canary_n}
	mut eager_streams := []f32{len: k_dim}
	assert memcpy_async(eager_post.data, d_post_out, u64(eager_post.len) * 4, cuda_memcpy_device_to_host, stream) == 0
	assert memcpy_async(eager_mix.data, d_mixed, u64(eager_mix.len) * 2, cuda_memcpy_device_to_host, stream) == 0
	assert memcpy_async(eager_dots.data, d_dots, u64(eager_dots.len) * 4, cuda_memcpy_device_to_host, stream) == 0
	assert memcpy_async(eager_streams.data, d_streams, u64(k_dim) * 4, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0

	for c in 0 .. canary_n {
		assert eager_post[hc_mult + c] == canary_f, 'wave221a eager post canary clobbered at +${c}'
		assert eager_dots[lowrank + c] == canary_f, 'wave221a eager dots canary clobbered at +${c}'
		assert eager_mix[hidden_dim + c] == canary_h, 'wave221a eager mix canary clobbered at +${c}'
	}

	err_streams := w221a_rel_l2_f32(eager_streams, ref_streams, k_dim, 'streams')
	err_post := w221a_rel_l2_f32(eager_post, ref_post, hc_mult, 'post')
	err_dots := w221a_rel_l2_f32(eager_dots, ref_dots, lowrank, 'dots')
	err_mix := w221a_rel_l2_f16(eager_mix, ref_mix, hidden_dim, 'mixed')
	assert err_streams < 1e-4, 'wave221a streams rel_l2=${err_streams}'
	assert err_post < 1.5e-2, 'wave221a post rel_l2=${err_post}'
	assert err_dots < 1.5e-2, 'wave221a dots rel_l2=${err_dots}'
	assert err_mix < 1.5e-2, 'wave221a mixed rel_l2=${err_mix}'

	// Capture CUDA graph on the same stream and replay 10 times with Law 33 poisoning.
	assert stream_begin_capture(stream) == 0
	rc_cap := if exact_f16_inj {
		unsafe {
			gr_apply_down_up_int8_f16inj_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, d_inj_f16,
				rms_eps, &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
	} else {
		unsafe {
			gr_apply_down_up_int8_f32(
				&f32(d_streams), d_sub, &f32(d_prev_post), d_norm_w,
				&i8(d_down_i8), d_down_sc, &i8(d_up_i8), d_up_sc, &i8(d_inj_i8), d_inj_sc,
				rms_eps, &f32(d_post_out), d_mixed, d_dots,
				i32(rows), i32(hidden_dim), i32(hc_mult), i32(lowrank), stream)
		}
	}
	assert rc_cap == 0, 'wave221a graph capture failed: rc=${rc_cap}'
	mut graph := Graph(unsafe { nil })
	mut graph_exec := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &graph, &graph_exec) == 0
	defer {
		graph_destroy_pair(graph, graph_exec)
	}

	mut rep_post := []f32{len: hc_mult + canary_n}
	mut rep_mix := []u16{len: hidden_dim + canary_n}
	mut rep_dots := []f32{len: lowrank + canary_n}
	mut rep_streams := []f32{len: k_dim}
	for rep in 0 .. 10 {
		assert memcpy_async(d_streams, h_streams_init.data, u64(k_dim) * 4, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_mixed, h_mix_poison.data, u64(h_mix_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_post_out, h_post_poison.data, u64(h_post_poison.len) * 4, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_dots, h_dots_poison.data, u64(h_dots_poison.len) * 4, cuda_memcpy_host_to_device, stream) == 0
		assert stream_synchronize(stream) == 0

		assert graph_launch(graph_exec, stream) == 0
		assert stream_synchronize(stream) == 0

		assert memcpy_async(rep_post.data, d_post_out, u64(rep_post.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(rep_mix.data, d_mixed, u64(rep_mix.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(rep_dots.data, d_dots, u64(rep_dots.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(rep_streams.data, d_streams, u64(k_dim) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0

		for c in 0 .. canary_n {
			assert rep_post[hc_mult + c] == canary_f, 'wave221a rep=${rep} post canary clobbered at +${c}'
			assert rep_dots[lowrank + c] == canary_f, 'wave221a rep=${rep} dots canary clobbered at +${c}'
			assert rep_mix[hidden_dim + c] == canary_h, 'wave221a rep=${rep} mix canary clobbered at +${c}'
		}
		for i in 0 .. k_dim {
			assert math.f32_bits(rep_streams[i]) == math.f32_bits(eager_streams[i]), 'wave221a rep=${rep} streams mismatch at ${i}'
		}
		for i in 0 .. hc_mult {
			assert math.f32_bits(rep_post[i]) == math.f32_bits(eager_post[i]), 'wave221a rep=${rep} post mismatch at ${i}'
		}
		for i in 0 .. lowrank {
			assert math.f32_bits(rep_dots[i]) == math.f32_bits(eager_dots[i]), 'wave221a rep=${rep} dots mismatch at ${i}'
		}
		for i in 0 .. hidden_dim {
			assert rep_mix[i] == eager_mix[i], 'wave221a rep=${rep} mix mismatch at ${i}'
		}
	}
}

fn test_gpu_wave221a_gr_mix_r1_decluster_dtile8() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	w221a_run_case(true)
	w221a_run_case(false)
}
