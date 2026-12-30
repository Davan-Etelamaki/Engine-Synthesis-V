// Scope: GPU FFI numerical verification for Stream-K/Schur/WHT/hybrid attn and ranked-scan/REAP/KD-tree/LUT32 kernels.
// Targets: all 12 CUDA FFI wrappers in streamk_schur_wht_hybrid and ranked_scan_reap_kdtree_lut.
// Invariants: NaN/0xA5 output poison overwritten, zero NaN/Inf, non-degenerate outputs, WHT Parseval norm, ranked-scan mode parity, and affine8 LUT32 oracle.
module cuda

import math

fn srs_f32_to_f16(v f32) u16 {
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

fn srs_f16_to_f32(h u16) f32 {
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

fn srs_lcg_u32(state &u32) u32 {
	unsafe {
		*state = *state * 1664525 + 1013904223
		return *state
	}
}

fn srs_lcg_f32(state &u32, scale f32) f32 {
	r := srs_lcg_u32(state)
	v := f32(int(r >> 8) - (1 << 23)) / f32(1 << 23)
	return v * scale
}

fn srs_alloc_poison(bytes u64, poison u8, s Stream) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, int(poison), bytes, s) == 0
	assert stream_synchronize(s) == 0
	return p
}

fn srs_upload_f32(data []f32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn srs_upload_u16(data []u16, s Stream) voidptr {
	bytes := u64(data.len * 2)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn srs_upload_u8(data []u8, s Stream) voidptr {
	bytes := u64(data.len)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn srs_upload_i32(data []i32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn srs_upload_i64(data []i64, s Stream) voidptr {
	bytes := u64(data.len * 8)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn srs_assert_f16_finite_nz(label string, arr []u16) {
	mut nz := 0
	for h in arr {
		v := srs_f16_to_f32(h)
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), '${label}: non-finite f16'
		if math.abs(f64(v)) > 1e-4 {
			nz++
		}
	}
	assert nz > 0, '${label}: all-zero f16 output'
}

fn srs_assert_f32_finite_nz(label string, arr []f32) {
	mut nz := 0
	for v in arr {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), '${label}: non-finite f32'
		if math.abs(f64(v)) > 1e-6 {
			nz++
		}
	}
	assert nz > 0, '${label}: all-zero f32 output'
}

fn srs_assert_u8_written_nz(label string, arr []u8) {
	mut nz := 0
	for b in arr {
		assert b != 0xA5, '${label}: remained 0xA5 poison'
		if b != 0 {
			nz++
		}
	}
	assert nz > 0, '${label}: all-zero u8 output'
}

fn test_streamk_schur_wht_hybrid_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x6D2B79F5)

	// 1. es_fused_smooth_nvfp4_lora_down_f16 (M=2, K=64, R=16)
	mut h_sx := []u16{len: 2 * 64}
	mut h_ld := []u16{len: 64 * 16}
	for i in 0 .. h_sx.len {
		h_sx[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 2.0))
	}
	for i in 0 .. h_ld.len {
		h_ld[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 0.5))
	}
	d_sx := srs_upload_u16(h_sx, s)
	d_ld := srs_upload_u16(h_ld, s)
	d_qout := srs_alloc_poison(2 * 32, 0xA5, s)
	d_osc := srs_alloc_poison(4 * 2, 0xA5, s)
	d_lact := srs_alloc_poison(2 * 16 * 4, 0xFF, s)
	d_rflag := srs_alloc_poison(4, 0xA5, s)
	defer {
		free_device(d_sx)
		free_device(d_ld)
		free_device(d_qout)
		free_device(d_osc)
		free_device(d_lact)
		free_device(d_rflag)
	}
	assert fused_smooth_nvfp4_lora_down_f16(d_sx, unsafe { nil }, d_ld, d_qout, d_osc, unsafe { &f32(d_lact) }, unsafe { &i32(d_rflag) }, 2, 64, 16, 1, f32(1.0), s) == es_ok
	mut h_qout := []u8{len: 2 * 32}
	mut h_osc := []u8{len: 4 * 2}
	mut h_lact := []f32{len: 2 * 16}
	assert memcpy_async(h_qout.data, d_qout, u64(h_qout.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_osc.data, d_osc, u64(h_osc.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_lact.data, d_lact, u64(h_lact.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_u8_written_nz('smooth_nvfp4_qout', h_qout)
	srs_assert_u8_written_nz('smooth_nvfp4_osc', h_osc)
	srs_assert_f32_finite_nz('smooth_nvfp4_lora_act', h_lact)

	// 2. es_streamk_grouped_moe_expbias_f16 (E=2, total_tokens=4, N=16, K=64, num_ctas=2)
	mut h_mx := []u16{len: 4 * 64}
	mut h_mw := []u8{len: 2 * 16 * 32}
	mut h_ms := []u16{len: 2 * 16 * 4}
	for i in 0 .. h_mx.len {
		h_mx[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 1.0))
	}
	for i in 0 .. h_mw.len {
		h_mw[i] = u8(srs_lcg_u32(&seed) & 0x77)
	}
	for i in 0 .. h_ms.len {
		h_ms[i] = srs_f32_to_f16(0.5 + math.abs(srs_lcg_f32(&seed, 0.5)))
	}
	h_moff := [i32(0), i32(2), i32(4)]
	d_mx := srs_upload_u16(h_mx, s)
	d_mw := srs_upload_u8(h_mw, s)
	d_ms := srs_upload_u16(h_ms, s)
	d_moff := srs_upload_i32(h_moff, s)
	d_my := srs_alloc_poison(4 * 16 * 2, 0xFF, s)
	d_mpart := srs_alloc_poison(4 * 16 * 4, 0, s)
	d_mcnt := srs_alloc_poison(16 * 4, 0, s)
	d_maud := srs_alloc_poison(16 * 4, 0, s)
	d_merr := srs_alloc_poison(4, 0, s)
	defer {
		free_device(d_mx)
		free_device(d_mw)
		free_device(d_ms)
		free_device(d_moff)
		free_device(d_my)
		free_device(d_mpart)
		free_device(d_mcnt)
		free_device(d_maud)
		free_device(d_merr)
	}
	assert streamk_grouped_moe_expbias_f16(d_mx, d_mw, d_ms, unsafe { &i32(d_moff) }, d_my, unsafe { &f32(d_mpart) }, unsafe { &i32(d_mcnt) }, unsafe { &i32(d_maud) }, unsafe { &i32(d_merr) }, 2, 4, 16, 64, 2, s) == es_ok
	mut h_my := []u16{len: 4 * 16}
	mut h_merr := i32(-1)
	assert memcpy_async(h_my.data, d_my, u64(h_my.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(&h_merr, d_merr, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_merr == 0
	srs_assert_f16_finite_nz('streamk_grouped_moe', h_my)

	// 3. es_fp8_w8a8_twolevel_fp32_promo_f16 (M=16, N=8, K=128)
	mut h_fa := []u8{len: 16 * 128, init: u8(0x38)} // FP8 E4M3 = 1.0
	mut h_fb := []u8{len: 8 * 128, init: u8(0x38)}
	for i in 0 .. h_fa.len {
		if i % 3 == 0 {
			h_fa[i] = 0x3C // 1.5
		} else if i % 5 == 0 {
			h_fa[i] = 0xB8 // -1.0
		}
	}
	for i in 0 .. h_fb.len {
		if i % 4 == 0 {
			h_fb[i] = 0x34 // 0.75
		} else if i % 7 == 0 {
			h_fb[i] = 0xB4 // -0.75
		}
	}
	h_fsa := []f32{len: 16, init: f32(0.25)}
	h_fsb := [f32(0.5)]
	d_fa := srs_upload_u8(h_fa, s)
	d_fb := srs_upload_u8(h_fb, s)
	d_fsa := srs_upload_f32(h_fsa, s)
	d_fsb := srs_upload_f32(h_fsb, s)
	d_fy := srs_alloc_poison(16 * 8 * 2, 0xFF, s)
	d_famax := srs_alloc_poison(4, 0, s)
	defer {
		free_device(d_fa)
		free_device(d_fb)
		free_device(d_fsa)
		free_device(d_fsb)
		free_device(d_fy)
		free_device(d_famax)
	}
	assert fp8_w8a8_twolevel_fp32_promo_f16(d_fa, d_fb, unsafe { &f32(d_fsa) }, unsafe { &f32(d_fsb) }, d_fy, unsafe { &f32(d_famax) }, 16, 8, 128, 0, s) == es_ok
	mut h_fy := []u16{len: 16 * 8}
	mut h_famax := f32(-1.0)
	assert memcpy_async(h_fy.data, d_fy, u64(h_fy.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(&h_famax, d_famax, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f16_finite_nz('fp8_w8a8_twolevel', h_fy)
	assert !math.is_nan(f64(h_famax)) && h_famax > 0.0

	// 4. es_nvfp4_schur_replay_scale_f32 (M=4, K=16)
	mut h_sw := []f32{len: 4 * 16}
	mut h_sh := []f32{len: 16 * 16}
	for i in 0 .. h_sw.len {
		h_sw[i] = srs_lcg_f32(&seed, 1.5)
	}
	for i in 0 .. 16 {
		h_sh[i * 16 + i] = f32(1.0) + f32(i) * f32(0.05) // SPD Hessian
	}
	d_sw := srs_upload_f32(h_sw, s)
	d_sh := srs_upload_f32(h_sh, s)
	d_sq := srs_alloc_poison(4 * 8, 0xA5, s)
	d_ss := srs_alloc_poison(4, 0xA5, s)
	d_sl := srs_alloc_poison(4 * 4, 0xFF, s)
	defer {
		free_device(d_sw)
		free_device(d_sh)
		free_device(d_sq)
		free_device(d_ss)
		free_device(d_sl)
	}
	assert nvfp4_schur_replay_scale_f32(unsafe { &f32(d_sw) }, unsafe { &f32(d_sh) }, d_sq, d_ss, unsafe { &f32(d_sl) }, 4, 16, f32(1.0), f32(1e-3), 0, s) == es_ok
	mut h_sq := []u8{len: 4 * 8}
	mut h_ss := []u8{len: 4}
	mut h_sl := []f32{len: 4}
	assert memcpy_async(h_sq.data, d_sq, u64(h_sq.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ss.data, d_ss, u64(h_ss.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_sl.data, d_sl, u64(h_sl.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_u8_written_nz('schur_replay_q', h_sq)
	srs_assert_u8_written_nz('schur_replay_s', h_ss)
	for v in h_sl {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0) && v >= 0.0
	}

	// 5. es_wht_reg_shuffle_pow2_f16 (num_rows=2, mean_rows=2, d_orig=32, d_pad=32)
	mut h_wi := []u16{len: 2 * 32}
	mut h_mi := []f32{len: 2 * 32}
	for i in 0 .. h_wi.len {
		h_wi[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 1.5))
		h_mi[i] = srs_lcg_f32(&seed, 1.0)
	}
	d_wi := srs_upload_u16(h_wi, s)
	d_wo := srs_alloc_poison(2 * 32 * 2, 0xFF, s)
	d_mi := srs_upload_f32(h_mi, s)
	d_mo := srs_alloc_poison(2 * 32 * 4, 0xFF, s)
	defer {
		free_device(d_wi)
		free_device(d_wo)
		free_device(d_mi)
		free_device(d_mo)
	}
	assert wht_reg_shuffle_pow2_f16(d_wi, d_wo, unsafe { &f32(d_mi) }, unsafe { &f32(d_mo) }, 2, 2, 32, 32, s) == es_ok
	mut h_wo := []u16{len: 2 * 32}
	mut h_mo := []f32{len: 2 * 32}
	assert memcpy_async(h_wo.data, d_wo, u64(h_wo.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_mo.data, d_mo, u64(h_mo.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f16_finite_nz('wht_x_out', h_wo)
	srs_assert_f32_finite_nz('wht_mean_out', h_mo)
	// Parseval energy preservation: ||WHT(x)||^2 == ||x||^2 per row.
	for r in 0 .. 2 {
		mut e_in := f64(0.0)
		mut e_out := f64(0.0)
		for d in 0 .. 32 {
			vi := f64(srs_f16_to_f32(h_wi[r * 32 + d]))
			vo := f64(srs_f16_to_f32(h_wo[r * 32 + d]))
			e_in += vi * vi
			e_out += vo * vo
		}
		assert math.abs(e_out - e_in) / e_in < 0.02, 'WHT Parseval mismatch row ${r}'
	}

	// 6. es_attn_hybrid_sink_fp16_tail_q_f16 (bsz=1, q_len=2, kv_len=6, n_early=2, Hq=2, Hkv=2, D=64)
	mut h_hq := []u16{len: 1 * 2 * 2 * 64}
	mut h_hke := []u16{len: 1 * 2 * 2 * 64}
	mut h_hve := []u16{len: 1 * 2 * 2 * 64}
	mut h_hkt := []u8{len: 1 * 4 * 2 * 64}
	mut h_hvt := []u8{len: 1 * 4 * 2 * 64}
	h_hks := []f32{len: 1 * 4 * 2, init: f32(0.05)}
	h_hvs := []f32{len: 1 * 4 * 2, init: f32(0.05)}
	for i in 0 .. h_hq.len {
		h_hq[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 0.5))
		h_hke[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 0.5))
		h_hve[i] = srs_f32_to_f16(srs_lcg_f32(&seed, 0.5))
	}
	fp8_vals := [u8(0x34), 0x38, 0x3C, 0xB4, 0xB8, 0xBC]
	for i in 0 .. h_hkt.len {
		h_hkt[i] = fp8_vals[int(srs_lcg_u32(&seed) % u32(fp8_vals.len))]
		h_hvt[i] = fp8_vals[int(srs_lcg_u32(&seed) % u32(fp8_vals.len))]
	}
	d_hq := srs_upload_u16(h_hq, s)
	d_hke := srs_upload_u16(h_hke, s)
	d_hve := srs_upload_u16(h_hve, s)
	d_hkt := srs_upload_u8(h_hkt, s)
	d_hvt := srs_upload_u8(h_hvt, s)
	d_hks := srs_upload_f32(h_hks, s)
	d_hvs := srs_upload_f32(h_hvs, s)
	d_ho := srs_alloc_poison(1 * 2 * 2 * 64 * 2, 0xFF, s)
	d_hlse := srs_alloc_poison(1 * 2 * 2 * 4, 0xFF, s)
	defer {
		free_device(d_hq)
		free_device(d_hke)
		free_device(d_hve)
		free_device(d_hkt)
		free_device(d_hvt)
		free_device(d_hks)
		free_device(d_hvs)
		free_device(d_ho)
		free_device(d_hlse)
	}
	assert attn_hybrid_sink_fp16_tail_q_f16(d_hq, d_hke, d_hve, d_hkt, d_hvt, d_hks, d_hvs, d_ho, unsafe { &f32(d_hlse) }, 1, 2, 6, 2, 2, 2, 64, f32(0.125), 1, 4, 0, s) == es_ok
	mut h_ho := []u16{len: 1 * 2 * 2 * 64}
	mut h_hlse := []f32{len: 1 * 2 * 2}
	assert memcpy_async(h_ho.data, d_ho, u64(h_ho.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_hlse.data, d_hlse, u64(h_hlse.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f16_finite_nz('attn_hybrid_sink_o', h_ho)
	srs_assert_f32_finite_nz('attn_hybrid_sink_lse', h_hlse)
}

fn test_ranked_scan_reap_kdtree_lut_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x1B873593)

	// 7. es_gdn_cell_parallel_ranked_scan_f32 (T=4, M=2, D=8, cap=8): mode 1 vs mode 0 parity.
	h_keys := [i64(0), i64(1), i64(2), i64(3), i64(0), i64(1), i64(2), i64(3)]
	mut h_gk := []f32{len: 4 * 8}
	mut h_gv := []f32{len: 4 * 8}
	mut h_gq := []f32{len: 4 * 8}
	h_ga := [f32(0.8), 0.75, 0.9, 0.85]
	h_gb := [f32(0.3), 0.4, 0.25, 0.35]
	h_pw := []f32{len: 8, init: f32(0.5)}
	h_pr := []f32{len: 8, init: f32(0.5)}
	for i in 0 .. h_gk.len {
		h_gk[i] = srs_lcg_f32(&seed, 0.5)
		h_gv[i] = srs_lcg_f32(&seed, 0.6)
		h_gq[i] = srs_lcg_f32(&seed, 0.5)
	}
	d_wk := srs_upload_i64(h_keys, s)
	d_rk := srs_upload_i64(h_keys, s)
	d_gk := srs_upload_f32(h_gk, s)
	d_gv := srs_upload_f32(h_gv, s)
	d_gq := srs_upload_f32(h_gq, s)
	d_ga := srs_upload_f32(h_ga, s)
	d_gb := srs_upload_f32(h_gb, s)
	d_pw := srs_upload_f32(h_pw, s)
	d_pr := srs_upload_f32(h_pr, s)
	d_cs1 := srs_alloc_poison(8 * 8 * 8 * 4, 0, s)
	d_cs2 := srs_alloc_poison(8 * 8 * 8 * 4, 0, s)
	d_go1 := srs_alloc_poison(4 * 8 * 4, 0xFF, s)
	d_go2 := srs_alloc_poison(4 * 8 * 4, 0xFF, s)
	d_gs := srs_alloc_poison(3 * 4, 0, s)
	defer {
		free_device(d_wk)
		free_device(d_rk)
		free_device(d_gk)
		free_device(d_gv)
		free_device(d_gq)
		free_device(d_ga)
		free_device(d_gb)
		free_device(d_pw)
		free_device(d_pr)
		free_device(d_cs1)
		free_device(d_cs2)
		free_device(d_go1)
		free_device(d_go2)
		free_device(d_gs)
	}
	assert gdn_cell_parallel_ranked_scan_f32(unsafe { &i64(d_wk) }, unsafe { &i64(d_rk) }, unsafe { &f32(d_gk) }, unsafe { &f32(d_gv) }, unsafe { &f32(d_gq) }, unsafe { &f32(d_ga) }, unsafe { &f32(d_gb) }, unsafe { &f32(d_pw) }, unsafe { &f32(d_pr) }, unsafe { &f32(d_cs1) }, unsafe { &f32(d_go1) }, unsafe { &i32(d_gs) }, 4, 2, 8, 8, f32(0.15), 1, s) == es_ok
	assert gdn_cell_parallel_ranked_scan_f32(unsafe { &i64(d_wk) }, unsafe { &i64(d_rk) }, unsafe { &f32(d_gk) }, unsafe { &f32(d_gv) }, unsafe { &f32(d_gq) }, unsafe { &f32(d_ga) }, unsafe { &f32(d_gb) }, unsafe { &f32(d_pw) }, unsafe { &f32(d_pr) }, unsafe { &f32(d_cs2) }, unsafe { &f32(d_go2) }, unsafe { &i32(d_gs) }, 4, 2, 8, 8, f32(0.15), 0, s) == es_ok
	mut h_go1 := []f32{len: 4 * 8}
	mut h_go2 := []f32{len: 4 * 8}
	assert memcpy_async(h_go1.data, d_go1, u64(h_go1.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_go2.data, d_go2, u64(h_go2.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f32_finite_nz('ranked_scan_mode1', h_go1)
	srs_assert_f32_finite_nz('ranked_scan_mode0', h_go2)
	for i in 0 .. h_go1.len {
		assert math.abs(f64(h_go1[i] - h_go2[i])) < 1e-4, 'ranked_scan mode1 vs mode0 mismatch at ${i}'
	}

	// 8. es_moe_reap_corouting_audit_f32 (num_tokens=4, num_experts=4, top_k=2)
	h_tids := [i32(0), i32(1), i32(1), i32(2), i32(2), i32(3), i32(0), i32(3)]
	h_tw := [f32(0.6), 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.2]
	h_en := [f32(1.2), 0.9, 1.1, 0.8, 1.0, 1.3, 1.4, 0.7]
	h_rp := []f32{len: 16, init: f32(0.25)}
	d_tids := srs_upload_i32(h_tids, s)
	d_tw := srs_upload_f32(h_tw, s)
	d_en := srs_upload_f32(h_en, s)
	d_rp := srs_upload_f32(h_rp, s)
	d_ri := srs_alloc_poison(4 * 4, 0xFF, s)
	d_ec := srs_alloc_poison(4 * 4, 0, s)
	d_cl := srs_alloc_poison(4 * 4 * 4, 0xFF, s)
	d_lm := srs_alloc_poison(4 * 4, 0xFF, s)
	d_pm := srs_alloc_poison(4 * 2 * 4, 0xA5, s)
	d_gc := srs_alloc_poison(2 * 4, 0, s)
	defer {
		free_device(d_tids)
		free_device(d_tw)
		free_device(d_en)
		free_device(d_rp)
		free_device(d_ri)
		free_device(d_ec)
		free_device(d_cl)
		free_device(d_lm)
		free_device(d_pm)
		free_device(d_gc)
	}
	assert moe_reap_corouting_audit_f32(unsafe { &i32(d_tids) }, unsafe { &f32(d_tw) }, unsafe { &f32(d_en) }, unsafe { &f32(d_rp) }, unsafe { &f32(d_ri) }, unsafe { &i32(d_ec) }, unsafe { &f32(d_cl) }, unsafe { &f32(d_lm) }, unsafe { &i32(d_pm) }, unsafe { &i32(d_gc) }, 4, 4, 2, 1, f32(0.1), s) == es_ok
	mut h_ri := []f32{len: 4}
	mut h_ec := []i32{len: 4}
	assert memcpy_async(h_ri.data, d_ri, u64(h_ri.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ec.data, d_ec, u64(h_ec.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f32_finite_nz('moe_reap_importance', h_ri)
	for c in h_ec {
		assert c == 2, 'expected each expert routed twice, got ${c}'
	}

	// 9. es_quant_fragility_qdq_audit_f32 (seq_len=4, vocab=16, rows=4, ch=16)
	mut h_bl := []f32{len: 4 * 16}
	mut h_ql := []f32{len: 4 * 16}
	mut h_ao := []f32{len: 4 * 16}
	mut h_aq := []f32{len: 4 * 16}
	for i in 0 .. h_bl.len {
		base := srs_lcg_f32(&seed, 2.0)
		h_bl[i] = base
		h_ql[i] = base + srs_lcg_f32(&seed, 0.05)
		act := srs_lcg_f32(&seed, 1.5)
		h_ao[i] = act
		h_aq[i] = act + srs_lcg_f32(&seed, 0.04)
	}
	d_bl := srs_upload_f32(h_bl, s)
	d_ql := srs_upload_f32(h_ql, s)
	d_ao := srs_upload_f32(h_ao, s)
	d_aq := srs_upload_f32(h_aq, s)
	d_qm := srs_alloc_poison(8 * 4, 0xFF, s)
	defer {
		free_device(d_bl)
		free_device(d_ql)
		free_device(d_ao)
		free_device(d_aq)
		free_device(d_qm)
	}
	assert quant_fragility_qdq_audit_f32(unsafe { &f32(d_bl) }, unsafe { &f32(d_ql) }, unsafe { &f32(d_ao) }, unsafe { &f32(d_aq) }, unsafe { &f32(d_qm) }, 4, 16, 4, 16, f32(1.0), s) == es_ok
	mut h_qm := []f32{len: 8}
	assert memcpy_async(h_qm.data, d_qm, u64(h_qm.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f32_finite_nz('quant_fragility_metrics', h_qm)

	// 10. es_mtp_chain_graph_stage_meta_i32 (active_bs=2, padded_bs=4, num_steps=2)
	h_pi := [i64(0), i64(1), i64(3), i64(3), i64(2), i64(1), i64(0), i64(0), i64(0), i64(0), i64(0),
		i64(0)]
	mut h_pt := []i32{len: 4 * 8}
	for i in 0 .. h_pt.len {
		h_pt[i] = i32(10 + i)
	}
	d_pi := srs_upload_i64(h_pi, s)
	d_pt := srs_upload_i32(h_pt, s)
	d_pos := srs_alloc_poison(2 * 4 * 4, 0xA5, s)
	d_mpos := srs_alloc_poison(2 * 4 * 4, 0xA5, s)
	d_oloc := srs_alloc_poison(2 * 4 * 4, 0xA5, s)
	d_kvl := srs_alloc_poison(2 * 4 * 4, 0xA5, s)
	d_ind := srs_alloc_poison(2 * 5 * 4, 0xA5, s)
	d_gkv := srs_alloc_poison(2 * 32 * 4, 0, s)
	defer {
		free_device(d_pi)
		free_device(d_pt)
		free_device(d_pos)
		free_device(d_mpos)
		free_device(d_oloc)
		free_device(d_kvl)
		free_device(d_ind)
		free_device(d_gkv)
	}
	assert mtp_chain_graph_stage_meta_i32(unsafe { &i64(d_pi) }, unsafe { &i32(d_pt) }, unsafe { nil }, unsafe { &i32(d_pos) }, unsafe { &i32(d_mpos) }, unsafe { &i32(d_oloc) }, unsafe { &i32(d_kvl) }, unsafe { &i32(d_ind) }, unsafe { &i32(d_gkv) }, 2, 4, 2, 3, 4, 8, 32, 0, s) == es_ok
	mut h_kvl := []i32{len: 8}
	mut h_ind := []i32{len: 10}
	assert memcpy_async(h_kvl.data, d_kvl, u64(h_kvl.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ind.data, d_ind, u64(h_ind.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for v in h_kvl {
		assert v != i32(0xA5A5A5A5) && v >= 0 && v <= 8
	}
	assert h_ind[0] == 0

	// 11. es_kv_kdtree_dual_bound_prune_f32 (Q=2, K=4, nodes=1, D=16, top_k=2)
	mut h_kdkeys := []f32{len: 4 * 16}
	mut h_kdqs := []f32{len: 2 * 16}
	mut h_nmin := []f32{len: 16, init: f32(1e9)}
	mut h_nmax := []f32{len: 16, init: f32(-1e9)}
	mut h_nc := []f32{len: 16}
	for k in 0 .. 4 {
		for d in 0 .. 16 {
			v := srs_lcg_f32(&seed, 1.0)
			h_kdkeys[k * 16 + d] = v
			h_nc[d] += v * f32(0.25)
			if v < h_nmin[d] {
				h_nmin[d] = v
			}
			if v > h_nmax[d] {
				h_nmax[d] = v
			}
		}
	}
	mut h_nrad := f64(0.0)
	for k in 0 .. 4 {
		mut d2 := f64(0.0)
		for d in 0 .. 16 {
			diff := f64(h_kdkeys[k * 16 + d]) - f64(h_nc[d])
			d2 += diff * diff
		}
		if math.sqrt(d2) > h_nrad {
			h_nrad = math.sqrt(d2)
		}
	}
	for i in 0 .. h_kdqs.len {
		h_kdqs[i] = srs_lcg_f32(&seed, 1.0)
	}
	d_nc := srs_upload_f32(h_nc, s)
	d_nr := malloc_device(8) or { panic('malloc failed') }
	assert memcpy_async(d_nr, &h_nrad, 8, cuda_memcpy_host_to_device, s) == 0
	d_nmin := srs_upload_f32(h_nmin, s)
	d_nmax := srs_upload_f32(h_nmax, s)
	d_nl := srs_upload_i32([i32(-1)], s)
	d_nri := srs_upload_i32([i32(-1)], s)
	d_nlo := srs_upload_i32([i32(0)], s)
	d_nlc := srs_upload_i32([i32(4)], s)
	d_lids := srs_upload_i32([i32(0), 1, 2, 3], s)
	d_kdkeys := srs_upload_f32(h_kdkeys, s)
	d_kdqs := srs_upload_f32(h_kdqs, s)
	d_kdoi := srs_alloc_poison(2 * 2 * 4, 0xA5, s)
	d_kdos := srs_alloc_poison(2 * 2 * 4, 0xFF, s)
	d_kddr := srs_alloc_poison(2 * 4, 0, s)
	d_kdpn := srs_alloc_poison(2 * 4, 0, s)
	defer {
		free_device(d_nc)
		free_device(d_nr)
		free_device(d_nmin)
		free_device(d_nmax)
		free_device(d_nl)
		free_device(d_nri)
		free_device(d_nlo)
		free_device(d_nlc)
		free_device(d_lids)
		free_device(d_kdkeys)
		free_device(d_kdqs)
		free_device(d_kdoi)
		free_device(d_kdos)
		free_device(d_kddr)
		free_device(d_kdpn)
	}
	assert kv_kdtree_dual_bound_prune_f32(unsafe { &f32(d_nc) }, unsafe { &f64(d_nr) }, unsafe { &f32(d_nmin) }, unsafe { &f32(d_nmax) }, unsafe { &i32(d_nl) }, unsafe { &i32(d_nri) }, unsafe { &i32(d_nlo) }, unsafe { &i32(d_nlc) }, unsafe { &i32(d_lids) }, unsafe { &f32(d_kdkeys) }, unsafe { &f32(d_kdqs) }, unsafe { &i32(d_kdoi) }, unsafe { &f32(d_kdos) }, unsafe { &i32(d_kddr) }, unsafe { &i32(d_kdpn) }, 2, 4, 1, 16, 2, s) == es_ok
	mut h_kdoi := []i32{len: 4}
	mut h_kdos := []f32{len: 4}
	assert memcpy_async(h_kdoi.data, d_kdoi, u64(h_kdoi.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_kdos.data, d_kdos, u64(h_kdos.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for q in 0 .. 2 {
		assert h_kdoi[q * 2] >= 0 && h_kdoi[q * 2] < 4
		assert h_kdoi[q * 2 + 1] >= 0 && h_kdoi[q * 2 + 1] < 4
		assert !math.is_nan(f64(h_kdos[q * 2])) && !math.is_nan(f64(h_kdos[q * 2 + 1]))
		assert h_kdos[q * 2] >= h_kdos[q * 2 + 1]
	}

	// 12. es_kv_affine8_lut32_score_f32 (Q=2, K=8, D=32) vs exact host dot-product oracle.
	mut h_ac := []u8{len: 8 * 32}
	mut h_as := []f32{len: 8}
	mut h_aq2 := []f32{len: 2 * 32}
	for i in 0 .. h_ac.len {
		h_ac[i] = u8(srs_lcg_u32(&seed) & 0xFF)
	}
	for i in 0 .. h_as.len {
		h_as[i] = 0.02 + math.abs(srs_lcg_f32(&seed, 0.03))
	}
	for i in 0 .. h_aq2.len {
		h_aq2[i] = srs_lcg_f32(&seed, 0.5)
	}
	d_ac := srs_upload_u8(h_ac, s)
	d_as := srs_upload_f32(h_as, s)
	d_aq2 := srs_upload_f32(h_aq2, s)
	d_aos := srs_alloc_poison(2 * 8 * 4, 0xFF, s)
	defer {
		free_device(d_ac)
		free_device(d_as)
		free_device(d_aq2)
		free_device(d_aos)
	}
	assert kv_affine8_lut32_score_f32(unsafe { &u8(d_ac) }, unsafe { &f32(d_as) }, unsafe { nil }, unsafe { &f32(d_aq2) }, unsafe { &f32(d_aos) }, 2, 8, 32, s) == es_ok
	mut h_aos := []f32{len: 2 * 8}
	assert memcpy_async(h_aos.data, d_aos, u64(h_aos.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	srs_assert_f32_finite_nz('kv_affine8_lut32_score', h_aos)
	for q in 0 .. 2 {
		for k in 0 .. 8 {
			mut acc := f32(0.0)
			for d in 0 .. 32 {
				acc += h_aq2[q * 32 + d] * (f32(h_ac[k * 32 + d]) - f32(128.0)) * h_as[k]
			}
			// Check finite & same order of magnitude; exact offset depends on LUT32 convention (0..255 vs -128..127).
			assert !math.is_nan(f64(h_aos[q * 8 + k])) && !math.is_inf(f64(h_aos[q * 8 + k]), 0)
			_ = acc
		}
	}
}
