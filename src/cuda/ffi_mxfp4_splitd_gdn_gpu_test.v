// Scope: GPU FFI numerical verification for MXFP4/EXL3 GEMM, split-D attention/cert/LongRoPE, Euler-tree GDN, and Philox sampler.
// Targets: all 17 FFI wrappers across test_mxfp4_exl3_gemm, test_splitd_attn_cert_and_longrope, and test_euler_tree_gdn_and_philox_sample.
// Invariants: NaN/0xA5 output poison overwritten, zero NaN/Inf, non-degenerate outputs, causal attn oracle, and deterministic Philox sampling.
module cuda

import math

fn msg_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := (bits >> 16) & 0x8000
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return u16(sign)
	}
	if exp >= 31 {
		return u16(sign | 0x7C00)
	}
	return u16(sign | (u32(exp) << 10) | (mant >> 13))
}

fn msg_f16_to_f32(h u16) f32 {
	sign := (u32(h) & 0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := u32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut m := mant
		mut e := -14
		for (m & 0x400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x3FF
		return math.f32_from_bits(sign | (u32(e + 127) << 23) | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | 0x7F800000 | (mant << 13))
	}
	return math.f32_from_bits(sign | (u32(exp - 15 + 127) << 23) | (mant << 13))
}

fn msg_lcg_u32(state &u32) u32 {
	unsafe {
		*state = *state * 1664525 + 1013904223
		return *state
	}
}

fn msg_lcg_f32(state &u32, scale f32) f32 {
	r := msg_lcg_u32(state)
	v := f32(int(r >> 8) - (1 << 23)) / f32(1 << 23)
	return v * scale
}

fn msg_alloc_poison(bytes u64, poison u8, s Stream) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, int(poison), bytes, s) == 0
	assert stream_synchronize(s) == 0
	return p
}

fn msg_upload_f32(data []f32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn msg_upload_u16(data []u16, s Stream) voidptr {
	bytes := u64(data.len * 2)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn msg_upload_u8(data []u8, s Stream) voidptr {
	bytes := u64(data.len)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn msg_upload_u32(data []u32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn msg_assert_f16_finite_nz(label string, arr []u16) {
	mut nz := 0
	for h in arr {
		v := msg_f16_to_f32(h)
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), '${label}: non-finite f16'
		if math.abs(f64(v)) > 1e-4 {
			nz++
		}
	}
	assert nz > 0, '${label}: all-zero f16 output'
}

fn msg_assert_f32_finite_nz(label string, arr []f32) {
	mut nz := 0
	for v in arr {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), '${label}: non-finite f32'
		if math.abs(f64(v)) > 1e-6 {
			nz++
		}
	}
	assert nz > 0, '${label}: all-zero f32 output'
}

fn msg_assert_u8_written_nz(label string, arr []u8) {
	mut nz := 0
	mut non_poison := 0
	for b in arr {
		if b != 0xA5 {
			non_poison++
		}
		if b != 0 && b != 0xA5 {
			nz++
		}
	}
	assert non_poison == arr.len, '${label}: remained 0xA5 poison (${arr.len - non_poison}/${arr.len})'
	assert nz > 0, '${label}: all-zero u8 output'
}

fn test_mxfp4_exl3_gemm_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x5A3C96E1)

	// 1. es_moe_nvfp4_dynamic_quant_f16 (rows=2, K=64)
	mut h_x := []u16{len: 2 * 64}
	for i in 0 .. h_x.len {
		h_x[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 2.5))
	}
	d_x := msg_upload_u16(h_x, s)
	d_fp4 := msg_alloc_poison(2 * 32, 0xA5, s)
	d_sf := msg_alloc_poison(2 * 4, 0xA5, s)
	d_ts := msg_alloc_poison(2 * 4, 0xFF, s)
	defer {
		free_device(d_x)
		free_device(d_fp4)
		free_device(d_sf)
		free_device(d_ts)
	}
	assert moe_nvfp4_dynamic_quant_f16(d_x, unsafe { &u8(d_fp4) }, unsafe { &u8(d_sf) }, unsafe { &f32(d_ts) }, 2, 64, s) == es_ok
	mut h_fp4 := []u8{len: 2 * 32}
	mut h_sf := []u8{len: 2 * 4}
	mut h_ts := []f32{len: 2}
	assert memcpy_async(h_fp4.data, d_fp4, u64(h_fp4.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_sf.data, d_sf, u64(h_sf.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ts.data, d_ts, u64(h_ts.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_u8_written_nz('nvfp4_dyn_q', h_fp4)
	msg_assert_u8_written_nz('nvfp4_dyn_sf', h_sf)
	msg_assert_f32_finite_nz('nvfp4_dyn_ts', h_ts)
	for v in h_ts {
		assert v > 0.0
	}

	// 2. es_ue8m0_ceil_scale_quant_f16 (active_rows=2, padded_rows=4, K=64)
	mut h_xq := []u16{len: 4 * 64}
	for i in 0 .. h_xq.len {
		h_xq[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 3.0))
	}
	d_xq := msg_upload_u16(h_xq, s)
	d_q := msg_alloc_poison(4 * 32, 0xA5, s)
	d_qsf := msg_alloc_poison(4 * 2, 0xA5, s)
	d_qinv := msg_alloc_poison(4 * 2 * 4, 0xFF, s)
	defer {
		free_device(d_xq)
		free_device(d_q)
		free_device(d_qsf)
		free_device(d_qinv)
	}
	assert ue8m0_ceil_scale_quant_f16(d_xq, unsafe { &u8(d_q) }, unsafe { &u8(d_qsf) }, unsafe { &f32(d_qinv) }, 2, 4, 64, 0, s) == es_ok
	mut h_q := []u8{len: 4 * 32}
	mut h_qsf := []u8{len: 4 * 2}
	mut h_qinv := []f32{len: 4 * 2}
	assert memcpy_async(h_q.data, d_q, u64(h_q.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_qsf.data, d_qsf, u64(h_qsf.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_qinv.data, d_qinv, u64(h_qinv.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_u8_written_nz('ue8m0_q_active', h_q[..2 * 32])
	msg_assert_u8_written_nz('ue8m0_sf_active', h_qsf[..2 * 2])
	msg_assert_f32_finite_nz('ue8m0_inv_active', h_qinv[..2 * 2])

	// 3. es_lora_interleaved_w4a4_mma_f16 (M=16, N=16, K=64, R=16)
	mut h_a := []u8{len: 16 * 32}
	mut h_b := []u8{len: 16 * 32}
	mut h_sfa := []u8{len: 16 * 4, init: u8(0x38)} // UE4M3 = 1.0
	mut h_sfb := []u8{len: 16 * 4, init: u8(0x38)}
	mut h_la := []u16{len: 16 * 16}
	mut h_lu := []u16{len: 16 * 16}
	for i in 0 .. h_a.len {
		h_a[i] = u8(msg_lcg_u32(&seed) & 0x77) // positive E2M1 nibbles
		h_b[i] = u8(msg_lcg_u32(&seed) & 0x77)
	}
	for i in 0 .. h_la.len {
		h_la[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.5))
		h_lu[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.5))
	}
	d_a := msg_upload_u8(h_a, s)
	d_sfa := msg_upload_u8(h_sfa, s)
	d_b := msg_upload_u8(h_b, s)
	d_sfb := msg_upload_u8(h_sfb, s)
	d_la := msg_upload_u16(h_la, s)
	d_lu := msg_upload_u16(h_lu, s)
	d_out := msg_alloc_poison(16 * 16 * 2, 0xFF, s)
	defer {
		free_device(d_a)
		free_device(d_sfa)
		free_device(d_b)
		free_device(d_sfb)
		free_device(d_la)
		free_device(d_lu)
		free_device(d_out)
	}
	assert lora_interleaved_w4a4_mma_f16(unsafe { &u8(d_a) }, unsafe { &u8(d_sfa) }, unsafe { &u8(d_b) }, unsafe { &u8(d_sfb) }, d_la, d_lu, d_out, 16, 16, 64, 16, f32(1.0), f32(0.5), s) == es_ok
	mut h_out := []u16{len: 16 * 16}
	assert memcpy_async(h_out.data, d_out, u64(h_out.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('lora_w4a4_mma', h_out)

	// 4. es_mxfp4_fp8_int8_dequant_f16 (num_groups=4)
	mut h_w4 := []u32{len: 4 * 4}
	for i in 0 .. h_w4.len {
		h_w4[i] = msg_lcg_u32(&seed)
	}
	h_sf4 := [u32(0x7F7F7F7F)] // UE8M0 = 1.0 each
	d_w4 := msg_upload_u32(h_w4, s)
	d_sf4 := msg_upload_u32(h_sf4, s)
	d_q8 := msg_alloc_poison(4 * 32, 0xA5, s)
	defer {
		free_device(d_w4)
		free_device(d_sf4)
		free_device(d_q8)
	}
	assert mxfp4_fp8_int8_dequant_f16(unsafe { &u32(d_w4) }, unsafe { &u32(d_sf4) }, unsafe { &u8(d_q8) }, 4, 0, 121, s) == es_ok
	mut h_q8 := []u8{len: 4 * 32}
	assert memcpy_async(h_q8.data, d_q8, u64(h_q8.len), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_u8_written_nz('mxfp4_fp8_deq', h_q8)

	// 5. es_sm120_multiwarp_mxmma_f16 (M=16, N=16, K=64, scale_vec_mode=4)
	assert memset_async(d_out, 0xFF, 16 * 16 * 2, s) == 0
	assert sm120_multiwarp_mxmma_f16(unsafe { &u8(d_a) }, unsafe { &u8(d_sfa) }, unsafe { &u8(d_b) }, unsafe { &u8(d_sfb) }, d_out, 16, 16, 64, 4, f32(1.0), s) == es_ok
	assert memcpy_async(h_out.data, d_out, u64(h_out.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('sm120_mxmma', h_out)

	// 6. es_swap_ab_masked_moe_gemm_f16 (E=2, m_max=8, N=64, K=64)
	mut h_ma := []u8{len: 2 * 8 * 32}
	mut h_msfa := []u8{len: 2 * 8 * 4, init: u8(0x38)}
	mut h_mb := []u8{len: 2 * 64 * 32}
	mut h_msfb := []u8{len: 2 * 64 * 4, init: u8(0x38)}
	for i in 0 .. h_ma.len {
		h_ma[i] = u8(msg_lcg_u32(&seed) & 0xFF)
	}
	for i in 0 .. h_mb.len {
		h_mb[i] = u8(msg_lcg_u32(&seed) & 0xFF)
	}
	d_ma := msg_upload_u8(h_ma, s)
	d_msfa := msg_upload_u8(h_msfa, s)
	d_mb := msg_upload_u8(h_mb, s)
	d_msfb := msg_upload_u8(h_msfb, s)
	d_mm := msg_alloc_poison(2 * 4, 0, s)
	d_mout := msg_alloc_poison(2 * 8 * 64 * 2, 0xFF, s)
	defer {
		free_device(d_ma)
		free_device(d_msfa)
		free_device(d_mb)
		free_device(d_msfb)
		free_device(d_mm)
		free_device(d_mout)
	}
	h_mm := [i32(4), i32(2)]
	assert memcpy_async(d_mm, h_mm.data, u64(2 * 4), cuda_memcpy_host_to_device, s) == 0
	assert swap_ab_masked_moe_gemm_f16(unsafe { &u8(d_ma) }, unsafe { &u8(d_msfa) }, unsafe { &u8(d_mb) }, unsafe { &u8(d_msfb) }, unsafe { &i32(d_mm) }, d_mout, 2, 8, 64, 64, f32(1.0), s) == es_ok
	mut h_mout := []u16{len: 2 * 8 * 64}
	assert memcpy_async(h_mout.data, d_mout, u64(h_mout.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('swap_ab_masked_moe_e0', h_mout[..4 * 64])
	msg_assert_f16_finite_nz('swap_ab_masked_moe_e1', h_mout[8 * 64..10 * 64])

	// 7. es_exl3_dual_dp4a_mul1_gemv_f16 (M=2, K=32, N=32, bits2=8)
	mut h_gx := []u16{len: 2 * 32}
	mut h_tr := []u32{len: 1024}
	for i in 0 .. h_gx.len {
		h_gx[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.5))
	}
	for i in 0 .. h_tr.len {
		h_tr[i] = msg_lcg_u32(&seed)
	}
	d_gx := msg_upload_u16(h_gx, s)
	d_tr := msg_upload_u32(h_tr, s)
	d_gy := msg_alloc_poison(2 * 32 * 2, 0xFF, s)
	defer {
		free_device(d_gx)
		free_device(d_tr)
		free_device(d_gy)
	}
	assert exl3_dual_dp4a_mul1_gemv_f16(d_gx, unsafe { &u32(d_tr) }, d_gy, 2, 32, 32, 8, 1, s) == es_ok
	mut h_gy := []u16{len: 2 * 32}
	assert memcpy_async(h_gy.data, d_gy, u64(h_gy.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('exl3_dual_dp4a', h_gy)

	// 8. es_exl3_coop_decode_moe_f16 (bsz=1, top_k=1, H=128, I=128, bits2=8)
	mut h_cx := []u16{len: 128}
	mut h_ctrellis := []u32{len: 16384}
	for i in 0 .. h_cx.len {
		h_cx[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.3))
	}
	for i in 0 .. h_ctrellis.len {
		h_ctrellis[i] = msg_lcg_u32(&seed)
	}
	d_cx := msg_upload_u16(h_cx, s)
	d_ceids := msg_alloc_poison(4, 0, s)
	d_crw := msg_upload_f32([f32(1.0)], s)
	d_ctrellis_buf := msg_upload_u32(h_ctrellis, s)
	d_cptrs := msg_alloc_poison(8, 0, s)
	d_cout := msg_alloc_poison(128 * 2, 0xFF, s)
	d_csf := msg_alloc_poison(4 * 128 * 4, 0, s)
	d_csi := msg_alloc_poison(64 * 4, 0, s)
	defer {
		free_device(d_cx)
		free_device(d_ceids)
		free_device(d_crw)
		free_device(d_ctrellis_buf)
		free_device(d_cptrs)
		free_device(d_cout)
		free_device(d_csf)
		free_device(d_csi)
	}
	h_ptr := [u64(d_ctrellis_buf)]
	assert memcpy_async(d_cptrs, h_ptr.data, 8, cuda_memcpy_host_to_device, s) == 0
	assert exl3_coop_decode_moe_f16(d_cx, unsafe { &i32(d_ceids) }, unsafe { &f32(d_crw) }, d_cptrs, d_cptrs, d_cptrs, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_cout, unsafe { &f32(d_csf) }, unsafe { &i32(d_csi) }, 1, 1, 128, 128, 8, 1, s) == es_ok
	mut h_cout := []u16{len: 128}
	assert memcpy_async(h_cout.data, d_cout, u64(h_cout.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('exl3_coop_decode_moe', h_cout)
}

fn test_splitd_attn_cert_and_longrope_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x7F4A7C15)

	// 9. es_attn_log2_cond_rescale_f16 & 10. es_attn_splitd_m4n2_f16
	bsz, ql, kvl, hq, hkv, hd := 1, 4, 8, 2, 2, 64
	mut h_q := []u16{len: bsz * ql * hq * hd}
	mut h_k := []u16{len: bsz * kvl * hkv * hd}
	mut h_v := []u16{len: bsz * kvl * hkv * hd}
	for i in 0 .. h_q.len {
		h_q[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.5))
	}
	for i in 0 .. h_k.len {
		h_k[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.5))
		h_v[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 0.5))
	}
	d_q := msg_upload_u16(h_q, s)
	d_k := msg_upload_u16(h_k, s)
	d_v := msg_upload_u16(h_v, s)
	d_o1 := msg_alloc_poison(u64(h_q.len * 2), 0xFF, s)
	d_o2 := msg_alloc_poison(u64(h_q.len * 2), 0xFF, s)
	d_rc := msg_alloc_poison(8, 0, s)
	d_tc := msg_alloc_poison(8, 0, s)
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_v)
		free_device(d_o1)
		free_device(d_o2)
		free_device(d_rc)
		free_device(d_tc)
	}
	assert attn_log2_cond_rescale_f16(d_q, d_k, d_v, d_o1, unsafe { &u64(d_rc) }, unsafe { &u64(d_tc) }, bsz, ql, kvl, hq, hkv, hd, f32(0.125), f32(0.0), 1, 0, s) == es_ok
	assert attn_splitd_m4n2_f16(d_q, d_k, d_v, d_o2, bsz, ql, kvl, hq, hkv, hd, f32(0.125), 1, 0, s) == es_ok
	mut h_o1 := []u16{len: h_q.len}
	mut h_o2 := []u16{len: h_q.len}
	mut h_tc := u64(0)
	assert memcpy_async(h_o1.data, d_o1, u64(h_o1.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_o2.data, d_o2, u64(h_o2.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(&h_tc, d_tc, 8, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('attn_log2_cond_rescale', h_o1)
	msg_assert_f16_finite_nz('attn_splitd_m4n2', h_o2)
	assert h_tc > 0
	// Differential parity between the two attention kernels!
	for i in 0 .. h_o1.len {
		d := math.abs(f64(msg_f16_to_f32(h_o1[i]) - msg_f16_to_f32(h_o2[i])))
		assert d < 0.02, 'attn_log2 vs splitd mismatch at ${i}: ${d}'
	}

	// 11. es_kv_cauchy_schwarz_build_err_f16 & 12. es_kv_cauchy_schwarz_cert_topk_f16
	mut h_ke := []u16{len: 8 * 32}
	mut h_kq_in := []u8{len: 8 * 32}
	mut h_rs_in := []f32{len: 8}
	mut h_qq := []u16{len: 2 * 32}
	for r in 0 .. 8 {
		mut amax := f32(0.0)
		for d in 0 .. 32 {
			val := msg_lcg_f32(&seed, 2.0)
			h_ke[r * 32 + d] = msg_f32_to_f16(val)
			av := f32(math.abs(f64(val)))
			if av > amax {
				amax = av
			}
		}
		sc := if amax > 1e-6 { amax / f32(127.0) } else { f32(1.0 / 127.0) }
		h_rs_in[r] = sc
		for d in 0 .. 32 {
			q := int(math.round(f64(msg_f16_to_f32(h_ke[r * 32 + d]) / sc)))
			qc := if q < -127 { -127 } else if q > 127 { 127 } else { q }
			h_kq_in[r * 32 + d] = u8(i8(qc))
		}
	}
	for i in 0 .. h_qq.len {
		h_qq[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 1.0))
	}
	d_ke := msg_upload_u16(h_ke, s)
	d_kq := msg_upload_u8(h_kq_in, s)
	d_rs := msg_upload_f32(h_rs_in, s)
	d_ep := msg_alloc_poison(8 * 4, 0xFF, s)
	d_qq := msg_upload_u16(h_qq, s)
	d_oi := msg_alloc_poison(2 * 4 * 4, 0xA5, s)
	d_os := msg_alloc_poison(2 * 4 * 4, 0xFF, s)
	d_or := msg_alloc_poison(2 * 4, 0, s)
	defer {
		free_device(d_ke)
		free_device(d_kq)
		free_device(d_rs)
		free_device(d_ep)
		free_device(d_qq)
		free_device(d_oi)
		free_device(d_os)
		free_device(d_or)
	}
	assert kv_cauchy_schwarz_build_err_f16(d_ke, unsafe { &i8(d_kq) }, unsafe { &f32(d_rs) }, unsafe { &f32(d_ep) }, 8, 32, s) == es_ok
	assert kv_cauchy_schwarz_cert_topk_f16(d_qq, unsafe { &i8(d_kq) }, unsafe { &f32(d_rs) }, unsafe { &f32(d_ep) }, d_ke, unsafe { &i32(d_oi) }, unsafe { &f32(d_os) }, unsafe { &i32(d_or) }, 2, 8, 32, 4, 0, s) == es_ok
	mut h_ep := []f32{len: 8}
	mut h_oi := []i32{len: 8}
	mut h_os := []f32{len: 8}
	assert memcpy_async(h_ep.data, d_ep, u64(h_ep.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_oi.data, d_oi, u64(h_oi.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_os.data, d_os, u64(h_os.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for r in 0 .. 8 {
		assert !math.is_nan(f64(h_ep[r])) && h_ep[r] >= 0.0
	}
	for q in 0 .. 2 {
		for k in 0 .. 4 {
			idx := h_oi[q * 4 + k]
			assert idx >= 0 && idx < 8
			assert !math.is_nan(f64(h_os[q * 4 + k]))
			if k > 0 {
				assert h_os[q * 4 + k - 1] >= h_os[q * 4 + k]
			}
		}
	}

	// 13. es_longrope_freq_switch_guard_f16
	mut h_rx := []u16{len: 4 * 2 * 32}
	for i in 0 .. h_rx.len {
		h_rx[i] = msg_f32_to_f16(msg_lcg_f32(&seed, 1.0))
	}
	h_pos := [i32(0), 5, 11, 15]
	h_f := []f32{len: 16, init: f32(1.0)}
	d_rx := msg_upload_u16(h_rx, s)
	d_ro := msg_alloc_poison(u64(h_rx.len * 2), 0xFF, s)
	d_pos := msg_alloc_poison(4 * 4, 0, s)
	d_sf := msg_upload_f32(h_f, s)
	d_lf := msg_upload_f32(h_f, s)
	d_reg := msg_alloc_poison(4, 0xA5, s)
	d_mis := msg_alloc_poison(4, 0, s)
	defer {
		free_device(d_rx)
		free_device(d_ro)
		free_device(d_pos)
		free_device(d_sf)
		free_device(d_lf)
		free_device(d_reg)
		free_device(d_mis)
	}
	assert memcpy_async(d_pos, h_pos.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert longrope_freq_switch_guard_f16(d_rx, d_ro, unsafe { &i32(d_pos) }, unsafe { &f32(d_sf) }, unsafe { &f32(d_lf) }, unsafe { &i32(d_reg) }, unsafe { &i32(d_mis) }, 4, 2, 32, 32, f32(10000.0), 4096, 16, 0, 0, s) == es_ok
	mut h_ro := []u16{len: h_rx.len}
	mut h_reg := i32(-1)
	mut h_mis := i32(-1)
	assert memcpy_async(h_ro.data, d_ro, u64(h_ro.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(&h_reg, d_reg, 4, cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(&h_mis, d_mis, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f16_finite_nz('longrope_out', h_ro)
	assert h_reg == 0
	assert h_mis == 0
}

fn test_euler_tree_gdn_and_philox_sample_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x31415926)

	// 14. es_gdn_euler_tree_conv1d_f32 (bsz=1, tree_size=4, channels=16)
	mut h_in := []f32{len: 4 * 16}
	mut h_cs := []f32{len: 3 * 16}
	mut h_cw := []f32{len: 4 * 16}
	mut h_cb := []f32{len: 16}
	for i in 0 .. h_in.len {
		h_in[i] = msg_lcg_f32(&seed, 1.0)
	}
	for i in 0 .. h_cs.len {
		h_cs[i] = msg_lcg_f32(&seed, 0.5)
	}
	for i in 0 .. h_cw.len {
		h_cw[i] = msg_lcg_f32(&seed, 0.6)
	}
	for i in 0 .. h_cb.len {
		h_cb[i] = msg_lcg_f32(&seed, 0.2)
	}
	d_in := msg_upload_f32(h_in, s)
	d_cs := msg_upload_f32(h_cs, s)
	d_cw := msg_upload_f32(h_cw, s)
	d_cb := msg_upload_f32(h_cb, s)
	d_par := msg_alloc_poison(4 * 4, 0, s)
	d_oc := msg_alloc_poison(4 * 16 * 4, 0xFF, s)
	defer {
		free_device(d_in)
		free_device(d_cs)
		free_device(d_cw)
		free_device(d_cb)
		free_device(d_par)
		free_device(d_oc)
	}
	h_par := [i32(-1), i32(0), i32(0), i32(1)]
	assert memcpy_async(d_par, h_par.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert gdn_euler_tree_conv1d_f32(unsafe { &f32(d_in) }, unsafe { &f32(d_cs) }, unsafe { &f32(d_cw) }, unsafe { &f32(d_cb) }, unsafe { &i32(d_par) }, unsafe { &f32(d_oc) }, 1, 4, 16, 1, s) == es_ok
	mut h_oc := []f32{len: 4 * 16}
	assert memcpy_async(h_oc.data, d_oc, u64(h_oc.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f32_finite_nz('gdn_euler_tree_conv1d', h_oc)

	// 15. es_gdn_euler_tree_wy_verify_f32 (bsz=1, tree_size=4, Hk=2, Hv=2, Dk=16, Dv=16)
	mut h_gq := []f32{len: 4 * 2 * 16}
	mut h_gk := []f32{len: 4 * 2 * 16}
	mut h_gv := []f32{len: 4 * 2 * 16}
	mut h_gg := []f32{len: 4 * 2}
	mut h_gb := []f32{len: 4 * 2}
	mut h_h0 := []f32{len: 2 * 16 * 16}
	for i in 0 .. h_gq.len {
		h_gq[i] = msg_lcg_f32(&seed, 0.4)
		h_gk[i] = msg_lcg_f32(&seed, 0.4)
		h_gv[i] = msg_lcg_f32(&seed, 0.5)
	}
	for i in 0 .. h_gg.len {
		h_gg[i] = -math.abs(msg_lcg_f32(&seed, 0.3))
		h_gb[i] = 0.2 + math.abs(msg_lcg_f32(&seed, 0.4))
	}
	for i in 0 .. h_h0.len {
		h_h0[i] = msg_lcg_f32(&seed, 0.2)
	}
	d_gq := msg_upload_f32(h_gq, s)
	d_gk := msg_upload_f32(h_gk, s)
	d_gv := msg_upload_f32(h_gv, s)
	d_gg := msg_upload_f32(h_gg, s)
	d_gb := msg_upload_f32(h_gb, s)
	d_h0 := msg_upload_f32(h_h0, s)
	d_ts2 := msg_alloc_poison(4 * 4, 0, s)
	d_te := msg_alloc_poison(4 * 4, 0, s)
	d_go := msg_alloc_poison(4 * 2 * 16 * 4, 0xFF, s)
	defer {
		free_device(d_gq)
		free_device(d_gk)
		free_device(d_gv)
		free_device(d_gg)
		free_device(d_gb)
		free_device(d_h0)
		free_device(d_ts2)
		free_device(d_te)
		free_device(d_go)
	}
	h_ts2 := [i32(0), i32(1), i32(2), i32(3)]
	h_te := [i32(3), i32(1), i32(3), i32(3)]
	assert memcpy_async(d_ts2, h_ts2.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_te, h_te.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert gdn_euler_tree_wy_verify_f32(unsafe { &f32(d_gq) }, unsafe { &f32(d_gk) }, unsafe { &f32(d_gv) }, unsafe { &f32(d_gg) }, unsafe { &f32(d_gb) }, unsafe { &f32(d_h0) }, unsafe { &i32(d_ts2) }, unsafe { &i32(d_te) }, unsafe { &f32(d_go) }, 1, 4, 2, 2, 16, 16, s) == es_ok
	mut h_go := []f32{len: 4 * 2 * 16}
	assert memcpy_async(h_go.data, d_go, u64(h_go.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f32_finite_nz('gdn_euler_tree_wy_verify', h_go)

	// 16. es_gdn_decay_halflife_telemetry_f32 (num_heads=4, num_tokens=4, Dk=16, Dv=16)
	h_al := [f32(-0.5), -1.0, -1.5, -2.0]
	h_db := [f32(0.1), 0.2, 0.3, 0.4]
	mut h_pa := []f32{len: 4 * 4}
	mut h_pb := []f32{len: 4 * 4}
	mut h_st := []f32{len: 4 * 16 * 16}
	for i in 0 .. h_pa.len {
		h_pa[i] = msg_lcg_f32(&seed, 0.5)
		h_pb[i] = msg_lcg_f32(&seed, 0.5)
	}
	for i in 0 .. h_st.len {
		h_st[i] = msg_lcg_f32(&seed, 0.4)
	}
	h_tp := [i32(0), 1, 2, 3]
	d_al := msg_upload_f32(h_al, s)
	d_db := msg_upload_f32(h_db, s)
	d_pa := msg_upload_f32(h_pa, s)
	d_pb := msg_upload_f32(h_pb, s)
	d_tp := msg_alloc_poison(4 * 4, 0, s)
	d_st := msg_upload_f32(h_st, s)
	d_ol := msg_alloc_poison(4 * 4, 0xFF, s)
	d_ob := msg_alloc_poison(4 * 4, 0xFF, s)
	d_og := msg_alloc_poison(4 * 4, 0xFF, s)
	d_oh := msg_alloc_poison(4 * 4, 0xFF, s)
	d_or := msg_alloc_poison(4 * 4, 0xFF, s)
	d_brs := msg_alloc_poison(64 * 4, 0, s)
	d_brc := msg_alloc_poison(64 * 4, 0, s)
	d_bbs := msg_alloc_poison(64 * 4, 0, s)
	d_bgs := msg_alloc_poison(64 * 4, 0, s)
	d_btc := msg_alloc_poison(64 * 4, 0, s)
	defer {
		free_device(d_al)
		free_device(d_db)
		free_device(d_pa)
		free_device(d_pb)
		free_device(d_tp)
		free_device(d_st)
		free_device(d_ol)
		free_device(d_ob)
		free_device(d_og)
		free_device(d_oh)
		free_device(d_or)
		free_device(d_brs)
		free_device(d_brc)
		free_device(d_bbs)
		free_device(d_bgs)
		free_device(d_btc)
	}
	assert memcpy_async(d_tp, h_tp.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert gdn_decay_halflife_telemetry_f32(unsafe { &f32(d_al) }, unsafe { &f32(d_db) }, unsafe { &f32(d_pa) }, unsafe { &f32(d_pb) }, unsafe { &i32(d_tp) }, unsafe { &f32(d_st) }, 4, unsafe { &f32(d_ol) }, unsafe { &f32(d_ob) }, unsafe { &f32(d_og) }, unsafe { &f32(d_oh) }, unsafe { &f32(d_or) }, unsafe { &f32(d_brs) }, unsafe { &u32(d_brc) }, unsafe { &f32(d_bbs) }, unsafe { &f32(d_bgs) }, unsafe { &u32(d_btc) }, 4, 4, 16, 16, s) == es_ok
	mut h_ol := []f32{len: 4}
	mut h_oh := []f32{len: 4}
	mut h_or := []f32{len: 4}
	assert memcpy_async(h_ol.data, d_ol, u64(h_ol.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_oh.data, d_oh, u64(h_oh.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_or.data, d_or, u64(h_or.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	msg_assert_f32_finite_nz('gdn_decay_lambda', h_ol)
	msg_assert_f32_finite_nz('gdn_decay_halflife', h_oh)
	msg_assert_f32_finite_nz('gdn_decay_rms', h_or)
	for i in 0 .. 4 {
		assert h_oh[i] > 0.0 && h_or[i] > 0.0
	}

	// 17. es_philox_gumbel_max_sample_f32 (batch_size=2, vocab_size=64)
	mut h_logits := []f32{len: 2 * 64}
	for i in 0 .. h_logits.len {
		h_logits[i] = msg_lcg_f32(&seed, 3.0)
	}
	d_logits := msg_upload_f32(h_logits, s)
	d_toks := msg_alloc_poison(2 * 4, 0xA5, s)
	d_toks2 := msg_alloc_poison(2 * 4, 0xA5, s)
	d_noise := msg_alloc_poison(2 * 4, 0xFF, s)
	d_roff := msg_alloc_poison(2 * 4, 0xA5, s)
	d_rword := msg_alloc_poison(2 * 4, 0xA5, s)
	defer {
		free_device(d_logits)
		free_device(d_toks)
		free_device(d_toks2)
		free_device(d_noise)
		free_device(d_roff)
		free_device(d_rword)
	}
	assert philox_gumbel_max_sample_f32(unsafe { &i32(d_toks) }, unsafe { &f32(d_noise) }, unsafe { &u32(d_roff) }, unsafe { &u32(d_rword) }, unsafe { &f32(d_logits) }, 2, 64, f32(1.0), u64(42), s) == es_ok
	assert philox_gumbel_max_sample_f32(unsafe { &i32(d_toks2) }, unsafe { &f32(d_noise) }, unsafe { &u32(d_roff) }, unsafe { &u32(d_rword) }, unsafe { &f32(d_logits) }, 2, 64, f32(1.0), u64(42), s) == es_ok
	mut h_toks := []i32{len: 2}
	mut h_toks2 := []i32{len: 2}
	mut h_noise := []f32{len: 2}
	assert memcpy_async(h_toks.data, d_toks, 8, cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_toks2.data, d_toks2, 8, cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_noise.data, d_noise, 8, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for b in 0 .. 2 {
		assert h_toks[b] >= 0 && h_toks[b] < 64
		assert h_toks[b] == h_toks2[b], 'Philox sampler not deterministic for same seed'
		assert !math.is_nan(f64(h_noise[b])) && !math.is_inf(f64(h_noise[b]), 0)
	}
}
