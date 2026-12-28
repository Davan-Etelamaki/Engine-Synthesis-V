// Scope: GPU FFI verification for AQUA-KV prediction/quantization and SGF re-RoPE slot kernels.
// Targets: aqua_kv predict/quant/dequant, 4-bit anchor + fused predict/dequant, and sgf_rerope_slots_f16.
// Invariants: numerical parity vs host reference and CUDA error-free execution.
module cuda

import math

fn aqua_f32_to_f16_bits(x f32) u16 {
	if x == 0.0 {
		return u16(0)
	}
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff) - 127 + 15
	mant := u & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn aqua_f16_bits_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		return f32(mant) * math.powf(2.0, -24.0) * (if sign != 0 { f32(-1.0) } else { f32(1.0) })
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | (u32(exp - 15 + 127) << 23) | (mant << 13))
}

fn aqua_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn aqua_device_to_host(dst voidptr, src voidptr, bytes u64, s Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
}

fn test_aqua_kv_predict_quant_dequant_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := Stream(unsafe { nil })

	num_tokens := i32(4)
	d_in_a := i32(32)
	d_in_b := i32(0)
	d_out := i32(32)
	group_size := i32(32)
	n_elems := int(num_tokens * d_out)
	n_groups := int(num_tokens) * int((d_out + group_size - 1) / group_size)
	n_code_bytes := int(num_tokens) * int((d_out + 3) / 4)

	mut h_xa := []u16{len: n_elems}
	mut h_y := []u16{len: n_elems}
	mut h_w := []u16{len: int(d_in_a * d_out)}
	mut h_b := []u16{len: int(d_out)}

	for i in 0 .. int(d_out) {
		h_w[i * int(d_out) + i] = aqua_f32_to_f16_bits(1.0)
		h_b[i] = aqua_f32_to_f16_bits(0.5)
	}
	for t in 0 .. int(num_tokens) {
		for d in 0 .. int(d_out) {
			idx := t * int(d_out) + d
			x_val := f32(((t * 7 + d) % 9) - 4) * 0.25
			res_val := f32(((t + d) % 5) - 2) * 0.1
			h_xa[idx] = aqua_f32_to_f16_bits(x_val)
			h_y[idx] = aqua_f32_to_f16_bits(x_val + 0.5 + res_val)
		}
	}

	d_xa := aqua_alloc_zero(u64(n_elems * 2))
	d_y := aqua_alloc_zero(u64(n_elems * 2))
	d_w := aqua_alloc_zero(u64(int(d_in_a * d_out) * 2))
	d_b := aqua_alloc_zero(u64(int(d_out) * 2))
	d_pred := aqua_alloc_zero(u64(n_elems * 2))
	d_codes := aqua_alloc_zero(u64(n_code_bytes))
	d_scales := aqua_alloc_zero(u64(n_groups * 2 * 4))
	d_rec_q := aqua_alloc_zero(u64(n_elems * 2))
	d_rec_d := aqua_alloc_zero(u64(n_elems * 2))
	defer {
		free_device(d_xa)
		free_device(d_y)
		free_device(d_w)
		free_device(d_b)
		free_device(d_pred)
		free_device(d_codes)
		free_device(d_scales)
		free_device(d_rec_q)
		free_device(d_rec_d)
	}

	assert memcpy_async(d_xa, h_xa.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_y, h_y.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_w, h_w.data, u64(int(d_in_a * d_out) * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_b, h_b.data, u64(int(d_out) * 2), cuda_memcpy_host_to_device, s) == 0

	// 1. Predict: y_pred = x_a * I + 0.5
	assert aqua_kv_predict_f16(d_xa, unsafe { nil }, d_w, d_b, d_pred, num_tokens, d_in_a, d_in_b,
		d_out, s) == es_ok

	mut h_pred := []u16{len: n_elems}
	aqua_device_to_host(h_pred.data, d_pred, u64(n_elems * 2), s)
	for i in 0 .. n_elems {
		expected := aqua_f16_bits_to_f32(h_xa[i]) + 0.5
		assert math.abs(aqua_f16_bits_to_f32(h_pred[i]) - expected) < 0.05
	}

	// 2. Quantize 2-bit residual + 3. Dequantize & reconstruct (both Lloyd-Max and uniform modes)
	for use_lm in [true, false] {
		unsafe {
			assert aqua_kv_quant_residual_2bit(d_y, d_pred, &u8(d_codes), &f32(d_scales), d_rec_q,
				num_tokens, d_out, group_size, use_lm, s) == es_ok
			assert aqua_kv_dequant_reconstruct_f16(&u8(d_codes), &f32(d_scales), d_pred, d_rec_d,
				num_tokens, d_out, group_size, use_lm, s) == es_ok
		}
		mut h_rec_q := []u16{len: n_elems}
		mut h_rec_d := []u16{len: n_elems}
		assert memcpy_async(h_rec_q.data, d_rec_q, u64(n_elems * 2), cuda_memcpy_device_to_host,
			s) == 0
		assert memcpy_async(h_rec_d.data, d_rec_d, u64(n_elems * 2), cuda_memcpy_device_to_host,
			s) == 0
		assert stream_synchronize(s) == 0
		for i in 0 .. n_elems {
			rq := aqua_f16_bits_to_f32(h_rec_q[i])
			rd := aqua_f16_bits_to_f32(h_rec_d[i])
			yv := aqua_f16_bits_to_f32(h_y[i])
			assert !math.is_nan(rq) && !math.is_nan(rd)
			assert math.abs(rq - rd) < 0.02
			assert math.abs(rd - yv) < 0.35
		}
	}
}

fn test_aqua_kv_anchor_4bit_and_fused_predict_dequant_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := Stream(unsafe { nil })

	num_tokens := i32(4)
	d_in := i32(64)
	d_out := i32(64)
	group_size := i32(32)
	n_elems := int(num_tokens * d_out)
	n_groups := int(num_tokens) * int(d_out / group_size)
	n_anchor_bytes := (n_elems + 1) / 2
	n_res_bytes := (n_elems + 3) / 4

	mut h_x := []u16{len: n_elems}
	mut h_y := []u16{len: n_elems}
	mut h_w := []u16{len: int(d_in * d_out)}
	mut h_b := []u16{len: int(d_out)}

	for i in 0 .. int(d_out) {
		h_w[i * int(d_out) + i] = aqua_f32_to_f16_bits(1.0)
		h_b[i] = aqua_f32_to_f16_bits(0.25)
	}
	for t in 0 .. int(num_tokens) {
		for d in 0 .. int(d_out) {
			idx := t * int(d_out) + d
			xv := f32(math.sin(f64(t * 13 + d) * 0.31)) * 1.2
			rv := f32(math.cos(f64(t * 7 + d) * 0.53)) * 0.15
			h_x[idx] = aqua_f32_to_f16_bits(xv)
			h_y[idx] = aqua_f32_to_f16_bits(xv + 0.25 + rv)
		}
	}

	d_x := aqua_alloc_zero(u64(n_elems * 2))
	d_y := aqua_alloc_zero(u64(n_elems * 2))
	d_w := aqua_alloc_zero(u64(int(d_in * d_out) * 2))
	d_b := aqua_alloc_zero(u64(int(d_out) * 2))
	d_pred := aqua_alloc_zero(u64(n_elems * 2))
	d_a_codes := aqua_alloc_zero(u64(n_anchor_bytes))
	d_a_scales := aqua_alloc_zero(u64(n_groups * 4))
	d_a_mins := aqua_alloc_zero(u64(n_groups * 4))
	d_a_rec := aqua_alloc_zero(u64(n_elems * 2))
	d_r_codes := aqua_alloc_zero(u64(n_res_bytes))
	d_r_scales := aqua_alloc_zero(u64(n_groups * 2 * 4))
	d_rec_sep := aqua_alloc_zero(u64(n_elems * 2))
	d_rec_fused := aqua_alloc_zero(u64(n_elems * 2))
	defer {
		free_device(d_x)
		free_device(d_y)
		free_device(d_w)
		free_device(d_b)
		free_device(d_pred)
		free_device(d_a_codes)
		free_device(d_a_scales)
		free_device(d_a_mins)
		free_device(d_a_rec)
		free_device(d_r_codes)
		free_device(d_r_scales)
		free_device(d_rec_sep)
		free_device(d_rec_fused)
	}

	assert memcpy_async(d_x, h_x.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_y, h_y.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_w, h_w.data, u64(int(d_in * d_out) * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_b, h_b.data, u64(int(d_out) * 2), cuda_memcpy_host_to_device, s) == 0

	// 1. 4-bit GPU anchor quantize + dequantize round-trip (asymmetric with mins)
	unsafe {
		assert aqua_kv_anchor_4bit_quant_f16(d_y, &u8(d_a_codes), &f32(d_a_scales), &f32(d_a_mins),
			num_tokens, d_out, group_size, s) == es_ok
		assert aqua_kv_anchor_4bit_dequant_f16(&u8(d_a_codes), &f32(d_a_scales), &f32(d_a_mins),
			d_a_rec, num_tokens, d_out, group_size, s) == es_ok
	}
	mut h_a_rec := []u16{len: n_elems}
	assert memcpy_async(h_a_rec.data, d_a_rec, u64(n_elems * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for i in 0 .. n_elems {
		yv := aqua_f16_bits_to_f32(h_y[i])
		av := aqua_f16_bits_to_f32(h_a_rec[i])
		assert !math.is_nan(av)
		assert math.abs(av - yv) < 0.20
	}

	// 2. Fused predict + inverse-RHT 2-bit dequant vs separate predict + dequant
	assert aqua_kv_predict_f16(d_x, unsafe { nil }, d_w, d_b, d_pred, num_tokens, d_in, i32(0),
		d_out, s) == es_ok
	for mode in [i32(1), i32(0)] {
		use_lm := mode != 0
		unsafe {
			assert aqua_kv_quant_residual_2bit(d_y, d_pred, &u8(d_r_codes), &f32(d_r_scales),
				nil, num_tokens, d_out, group_size, use_lm, s) == es_ok
			assert aqua_kv_dequant_reconstruct_f16(&u8(d_r_codes), &f32(d_r_scales), d_pred,
				d_rec_sep, num_tokens, d_out, group_size, use_lm, s) == es_ok
			assert aqua_kv_fused_predict_dequant_f16(d_x, d_w, d_b, &u8(d_r_codes),
				&f32(d_r_scales), nil, d_rec_fused, num_tokens, d_in, d_out, group_size, mode, s) == es_ok
		}
		mut h_sep := []u16{len: n_elems}
		mut h_fused := []u16{len: n_elems}
		assert memcpy_async(h_sep.data, d_rec_sep, u64(n_elems * 2), cuda_memcpy_device_to_host,
			s) == 0
		assert memcpy_async(h_fused.data, d_rec_fused, u64(n_elems * 2),
			cuda_memcpy_device_to_host, s) == 0
		assert stream_synchronize(s) == 0
		for i in 0 .. n_elems {
			sv := aqua_f16_bits_to_f32(h_sep[i])
			fv := aqua_f16_bits_to_f32(h_fused[i])
			assert !math.is_nan(fv)
			assert math.abs(sv - fv) < 0.02
		}
	}
}

fn test_sgf_rerope_slots_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := Stream(unsafe { nil })

	n_slots := i32(3)
	n_kv_heads := i32(2)
	head_dim := i32(16)
	rot_dim := i32(8)
	rope_theta := f32(10000.0)
	yarn_factor := f32(1.0)
	n_elems := int(n_slots * n_kv_heads * head_dim)

	mut h_k := []u16{len: n_elems}
	for slot in 0 .. int(n_slots) {
		for h in 0 .. int(n_kv_heads) {
			for d in 0 .. int(head_dim) {
				idx := (slot * int(n_kv_heads) + h) * int(head_dim) + d
				val := f32(((slot + 1) * 3 + h * 5 + d) % 11 - 5) * 0.25
				h_k[idx] = aqua_f32_to_f16_bits(val)
			}
		}
	}
	h_pos_delta := [f32(0.0), 4.0, -3.0]
	h_neg_delta := [f32(0.0), -4.0, 3.0]

	d_k := aqua_alloc_zero(u64(n_elems * 2))
	d_pos := aqua_alloc_zero(u64(int(n_slots) * 4))
	d_neg := aqua_alloc_zero(u64(int(n_slots) * 4))
	defer {
		free_device(d_k)
		free_device(d_pos)
		free_device(d_neg)
	}

	assert memcpy_async(d_k, h_k.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_pos, h_pos_delta.data, u64(int(n_slots) * 4), cuda_memcpy_host_to_device,
		s) == 0
	assert memcpy_async(d_neg, h_neg_delta.data, u64(int(n_slots) * 4), cuda_memcpy_host_to_device,
		s) == 0

	// Forward per-slot delta-RoPE
	unsafe {
		assert sgf_rerope_slots_f16(d_k, &f32(d_pos), n_slots, n_kv_heads, head_dim, rot_dim,
			rope_theta, yarn_factor, s) == es_ok
	}
	mut h_rot := []u16{len: n_elems}
	assert memcpy_async(h_rot.data, d_k, u64(n_elems * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0

	// Verify untouched tail d >= rot_dim
	for slot in 0 .. int(n_slots) {
		for h in 0 .. int(n_kv_heads) {
			for d in int(rot_dim) .. int(head_dim) {
				idx := (slot * int(n_kv_heads) + h) * int(head_dim) + d
				assert h_rot[idx] == h_k[idx]
			}
		}
	}

	// Inverse per-slot delta-RoPE recovers original keys
	unsafe {
		assert sgf_rerope_slots_f16(d_k, &f32(d_neg), n_slots, n_kv_heads, head_dim, rot_dim,
			rope_theta, yarn_factor, s) == es_ok
	}
	mut h_rec := []u16{len: n_elems}
	assert memcpy_async(h_rec.data, d_k, u64(n_elems * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for i in 0 .. n_elems {
		orig := aqua_f16_bits_to_f32(h_k[i])
		rec := aqua_f16_bits_to_f32(h_rec[i])
		assert !math.is_nan(rec)
		assert math.abs(rec - orig) < 0.02
	}

	// High-position (393216) round-trip phase accuracy via Cody-Waite range reduction
	h_hi_pos := [f32(393216.0), 393216.0, 393216.0]
	h_hi_neg := [f32(-393216.0), -393216.0, -393216.0]
	assert memcpy_async(d_k, h_k.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_pos, h_hi_pos.data, u64(int(n_slots) * 4), cuda_memcpy_host_to_device,
		s) == 0
	assert memcpy_async(d_neg, h_hi_neg.data, u64(int(n_slots) * 4), cuda_memcpy_host_to_device,
		s) == 0
	unsafe {
		assert sgf_rerope_slots_f16(d_k, &f32(d_pos), n_slots, n_kv_heads, head_dim, rot_dim,
			rope_theta, yarn_factor, s) == es_ok
		assert sgf_rerope_slots_f16(d_k, &f32(d_neg), n_slots, n_kv_heads, head_dim, rot_dim,
			rope_theta, yarn_factor, s) == es_ok
	}
	mut h_hi_rec := []u16{len: n_elems}
	assert memcpy_async(h_hi_rec.data, d_k, u64(n_elems * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for i in 0 .. n_elems {
		orig := aqua_f16_bits_to_f32(h_k[i])
		rec := aqua_f16_bits_to_f32(h_hi_rec[i])
		assert !math.is_nan(rec)
		assert math.abs(rec - orig) <= 1e-2
	}
}
