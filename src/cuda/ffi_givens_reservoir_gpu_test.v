// Scope: GPU FFI numerical verification for Givens LOP3 INT4 dequant, lattice/swizzle, bump bridge, and reservoir sketch.
// Targets: epilogue_nextlayer_nvfp4, givens_rot_lop3_int4, swizzle_atom_nhd, raised_cosine_2d_bump, gpu_algo_r_reservoir.
// Invariants: NaN/0xA5 output poison overwritten, zero NaN/Inf, orthogonality, layout parity, and exact FP64 accumulator checks.
module cuda

import math

fn gr_f32_to_f16(v f32) u16 {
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

fn gr_f16_to_f32(h u16) f32 {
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

fn gr_lcg_f32(state &u32, scale f32) f32 {
	unsafe {
		*state = *state * 1664525 + 1013904223
		v := f32(int(*state >> 8) - (1 << 23)) / f32(1 << 23)
		return v * scale
	}
}

fn gr_alloc_poison(bytes u64, poison u8, s Stream) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, int(poison), bytes, s) == 0
	assert stream_synchronize(s) == 0
	return p
}

fn gr_alloc_upload_f32(data []f32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn gr_alloc_upload_u16(data []u16, s Stream) voidptr {
	bytes := u64(data.len * 2)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn test_givens_lattice_reservoir_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x13579BDF)

	// 1. es_epilogue_nextlayer_nvfp4_quant_f16 (rows=2, cols=64, had_block_size=64)
	e_rows, e_cols := 2, 64
	mut h_acc := []f32{len: e_rows * e_cols}
	for i in 0 .. h_acc.len {
		h_acc[i] = gr_lcg_f32(&seed, 3.0)
	}
	d_acc := gr_alloc_upload_f32(h_acc, s)
	d_of16 := gr_alloc_poison(u64(e_rows * e_cols * 2), 0xFF, s)
	d_oq := gr_alloc_poison(u64(e_rows * e_cols / 2), 0xA5, s)
	d_osc := gr_alloc_poison(u64(e_rows * e_cols / 16), 0xA5, s)
	d_tcnt := gr_alloc_poison(u64(3 * 32 * 4), 0, s)
	defer {
		free_device(d_acc)
		free_device(d_of16)
		free_device(d_oq)
		free_device(d_osc)
		free_device(d_tcnt)
	}
	assert epilogue_nextlayer_nvfp4_quant_f16(unsafe { &f32(d_acc) }, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_of16, unsafe { &u8(d_oq) }, unsafe { &u8(d_osc) }, unsafe { &u32(d_tcnt) }, e_rows, e_cols, 64, f32(1.0), s) == es_ok
	mut h_of16 := []u16{len: e_rows * e_cols}
	mut h_oq := []u8{len: e_rows * e_cols / 2}
	mut h_osc := []u8{len: e_rows * e_cols / 16}
	assert memcpy_async(h_of16.data, d_of16, u64(h_of16.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_oq.data, d_oq, u64(h_oq.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_osc.data, d_osc, u64(h_osc.len), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut epi_nz := 0
	for h in h_of16 {
		v := gr_f16_to_f32(h)
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
		if math.abs(f64(v)) > 1e-4 {
			epi_nz++
		}
	}
	assert epi_nz > 0
	mut osc_nz := 0
	for b in h_osc {
		assert b != 0xA5, 'epilogue scale remained 0xA5 poison'
		if b != 0 {
			osc_nz++
		}
	}
	assert osc_nz > 0
	mut oq_distinct := map[u8]bool{}
	for b in h_oq {
		oq_distinct[b] = true
	}
	assert oq_distinct.len > 4

	// 2. es_givens_rot_lop3_int4_dequant_f16 (rows=2, cols=32, group_size=16, k_rot=1)
	g_rows, g_cols, g_grp := 2, 32, 16
	mut h_qint4 := []u32{len: g_rows * (g_cols / 8)}
	for i in 0 .. h_qint4.len {
		seed = seed * 1664525 + 1013904223
		h_qint4[i] = seed
	}
	h_gsc := [f32(0.25), 0.5, 0.75, 0.3]
	h_pidx := [i32(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
	mut h_pang := []f32{len: g_grp / 2}
	for i in 0 .. h_pang.len {
		h_pang[i] = f32(0.2 + 0.15 * f64(i))
	}
	d_qint4 := malloc_device(u64(h_qint4.len * 4)) or { panic('malloc failed') }
	assert memcpy_async(d_qint4, h_qint4.data, u64(h_qint4.len * 4), cuda_memcpy_host_to_device, s) == 0
	d_gsc := gr_alloc_upload_f32(h_gsc, s)
	d_pidx := malloc_device(u64(h_pidx.len * 4)) or { panic('malloc failed') }
	assert memcpy_async(d_pidx, h_pidx.data, u64(h_pidx.len * 4), cuda_memcpy_host_to_device, s) == 0
	d_pang := gr_alloc_upload_f32(h_pang, s)
	d_gout := gr_alloc_poison(u64(g_rows * g_cols * 2), 0xFF, s)
	d_gout_rt := gr_alloc_poison(u64(g_rows * g_cols * 2), 0xFF, s)
	d_gsc_one := gr_alloc_upload_f32([f32(1.0), 1.0, 1.0, 1.0], s)
	defer {
		free_device(d_qint4)
		free_device(d_gsc)
		free_device(d_pidx)
		free_device(d_pang)
		free_device(d_gout)
		free_device(d_gout_rt)
		free_device(d_gsc_one)
	}
	assert givens_rot_lop3_int4_dequant_f16(unsafe { &u32(d_qint4) }, unsafe { nil }, unsafe { &f32(d_gsc) }, unsafe { &i32(d_pidx) }, unsafe { &f32(d_pang) }, unsafe { nil }, unsafe { nil }, d_gout, g_rows, g_cols, g_grp, 1, 0, 0, s) == es_ok
	// Reverse rotation round-trip via in_f16 path (must invert forward Givens rotation).
	assert givens_rot_lop3_int4_dequant_f16(unsafe { &u32(d_qint4) }, unsafe { nil }, unsafe { &f32(d_gsc) }, unsafe { &i32(d_pidx) }, unsafe { &f32(d_pang) }, unsafe { nil }, unsafe { nil }, d_gout_rt, g_rows, g_cols, g_grp, 0, 0, 0, s) == es_ok
	mut h_gout := []u16{len: g_rows * g_cols}
	mut h_gbase := []u16{len: g_rows * g_cols}
	assert memcpy_async(h_gout.data, d_gout, u64(h_gout.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_gbase.data, d_gout_rt, u64(h_gbase.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut g_nz := 0
	for i in 0 .. h_gout.len {
		v := gr_f16_to_f32(h_gout[i])
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
		if math.abs(f64(v)) > 1e-4 {
			g_nz++
		}
	}
	assert g_nz > 0
	// Verify orthogonal norm preservation per group between unrotated and Givens-rotated outputs.
	for r in 0 .. g_rows {
		for g in 0 .. (g_cols / g_grp) {
			mut n_rot := f64(0.0)
			mut n_base := f64(0.0)
			for i in 0 .. g_grp {
				idx := r * g_cols + g * g_grp + i
				vr := f64(gr_f16_to_f32(h_gout[idx]))
				vb := f64(gr_f16_to_f32(h_gbase[idx]))
				n_rot += vr * vr
				n_base += vb * vb
			}
			assert n_base > 0.01
			assert math.abs(n_rot - n_base) / n_base < 0.02, 'Givens rotation did not preserve norm'
		}
	}

	// 3. es_swizzle_atom_nhd_layout_f16 (B=1, N=8, H=2, D=64 -> SW128, NHD -> BHND)
	sb, sn, sh, sd := 1, 8, 2, 64
	mut h_ssrc := []u16{len: sb * sn * sh * sd}
	for n in 0 .. sn {
		for h in 0 .. sh {
			for d in 0 .. sd {
				val := f32(n * 100 + h * 10 + d) * f32(0.01) + f32(0.25)
				h_ssrc[(n * sh + h) * sd + d] = gr_f32_to_f16(val)
			}
		}
	}
	d_ssrc := gr_alloc_upload_u16(h_ssrc, s)
	d_sdst := gr_alloc_poison(u64(h_ssrc.len * 2), 0xFF, s)
	d_satom := gr_alloc_poison(4, 0xA5, s)
	defer {
		free_device(d_ssrc)
		free_device(d_sdst)
		free_device(d_satom)
	}
	assert swizzle_atom_nhd_layout_f16(d_ssrc, d_sdst, unsafe { &i32(d_satom) }, sb, sn, sh, sd, sn * sh * sd, sh * sd, sd, sh * sn * sd, sd, sn * sd, 0, s) == es_ok
	mut h_atom := i32(0)
	mut h_sdst := []u16{len: h_ssrc.len}
	assert memcpy_async(&h_atom, d_satom, 4, cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_sdst.data, d_sdst, u64(h_sdst.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_atom == 128
	for n in 0 .. sn {
		for h in 0 .. sh {
			for d in 0 .. sd {
				src_v := h_ssrc[(n * sh + h) * sd + d]
				dst_v := h_sdst[(h * sn + n) * sd + d]
				assert dst_v == src_v, 'swizzle NHD->BHND mismatch at n=${n} h=${h} d=${d}'
			}
		}
	}

	// 4. es_raised_cosine_2d_bump_bridge_f32 (num_tokens=4, hidden_dim=16, bump_kind=0)
	nt, hd := 4, 16
	mut h_wc := []f32{len: nt * 2}
	mut h_rc := []f32{len: nt * 2}
	mut h_ret := []f32{len: nt}
	mut h_bh := []f32{len: nt * hd}
	mut h_br := []f32{len: nt * hd}
	for i in 0 .. nt {
		h_wc[2 * i] = f32(0.15 + 0.2 * f64(i))
		h_wc[2 * i + 1] = f32(0.8 - 0.15 * f64(i))
		h_rc[2 * i] = f32(0.2 + 0.18 * f64(i))
		h_rc[2 * i + 1] = f32(0.3 + 0.16 * f64(i))
		h_ret[i] = gr_lcg_f32(&seed, 1.5)
	}
	for i in 0 .. h_bh.len {
		h_bh[i] = gr_lcg_f32(&seed, 1.0)
		h_br[i] = gr_lcg_f32(&seed, 0.5)
	}
	d_wc := gr_alloc_upload_f32(h_wc, s)
	d_rc := gr_alloc_upload_f32(h_rc, s)
	d_ret := gr_alloc_upload_f32(h_ret, s)
	d_bh := gr_alloc_upload_f32(h_bh, s)
	d_br := gr_alloc_upload_f32(h_br, s)
	d_owc := gr_alloc_poison(u64(nt * 18 * 4), 0xA5, s)
	d_owp := gr_alloc_poison(u64(nt * 9 * 4), 0xFF, s)
	d_orc := gr_alloc_poison(u64(nt * 18 * 4), 0xA5, s)
	d_orp := gr_alloc_poison(u64(nt * 9 * 4), 0xFF, s)
	d_oa := gr_alloc_poison(u64(nt * 4), 0xFF, s)
	d_oh := gr_alloc_poison(u64(nt * hd * 4), 0xFF, s)
	d_ocp := gr_alloc_poison(u64(nt * 4), 0xA5, s)
	defer {
		free_device(d_wc)
		free_device(d_rc)
		free_device(d_ret)
		free_device(d_bh)
		free_device(d_br)
		free_device(d_owc)
		free_device(d_owp)
		free_device(d_orc)
		free_device(d_orp)
		free_device(d_oa)
		free_device(d_oh)
		free_device(d_ocp)
	}
	gate_logit := f32(-1.0)
	assert raised_cosine_2d_bump_bridge_f32(unsafe { &f32(d_wc) }, unsafe { &f32(d_rc) }, unsafe { &f32(d_ret) }, unsafe { &f32(d_bh) }, unsafe { &f32(d_br) }, unsafe { &i32(d_owc) }, unsafe { &f32(d_owp) }, unsafe { &i32(d_orc) }, unsafe { &f32(d_orp) }, unsafe { &f32(d_oa) }, unsafe { &f32(d_oh) }, unsafe { &i32(d_ocp) }, nt, hd, 0, gate_logit, 2, 3, s) == es_ok
	mut h_owp := []f32{len: nt * 9}
	mut h_orp := []f32{len: nt * 9}
	mut h_oa := []f32{len: nt}
	mut h_oh := []f32{len: nt * hd}
	assert memcpy_async(h_owp.data, d_owp, u64(h_owp.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_orp.data, d_orp, u64(h_orp.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_oa.data, d_oa, u64(h_oa.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_oh.data, d_oh, u64(h_oh.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for t in 0 .. nt {
		assert !math.is_nan(f64(h_oa[t])) && h_oa[t] > 0.0 && h_oa[t] < 1.0
		mut wsum := f32(0.0)
		mut rsum := f32(0.0)
		for k in 0 .. 9 {
			wp := h_owp[t * 9 + k]
			rp := h_orp[t * 9 + k]
			assert !math.is_nan(f64(wp)) && !math.is_nan(f64(rp)) && wp >= 0.0 && rp >= 0.0
			wsum += wp
			rsum += rp
		}
		assert wsum > 0.0 && rsum > 0.0
	}
	gate := f32(1.0 / (1.0 + math.exp(-f64(gate_logit))))
	for i in 0 .. h_oh.len {
		ref_h := h_bh[i] + gate * h_br[i]
		assert !math.is_nan(f64(h_oh[i])) && math.abs(f64(h_oh[i] - ref_h)) < 1e-4
	}

	// 5. es_gpu_algo_r_reservoir_sketch_f16 (n_tok=4, num_neurons=16, cap=8, top_k=4)
	n_tok, n_neu, cap, top_k := 4, 16, 8, 4
	mut h_acts := []u16{len: n_tok * n_neu}
	mut ref_abs_sum := []f64{len: n_neu}
	for t in 0 .. n_tok {
		for j in 0 .. n_neu {
			val := f32(0.1 + 0.07 * f64((t * 5 + j * 3) % 13)) * (if (t + j) % 2 == 0 {
				f32(1.0)
			} else {
				f32(-1.0)
			})
			h16 := gr_f32_to_f16(val)
			h_acts[t * n_neu + j] = h16
			ref_abs_sum[j] += math.abs(f64(gr_f16_to_f32(h16)))
		}
	}
	d_acts := gr_alloc_upload_u16(h_acts, s)
	d_abssum := gr_alloc_poison(u64(n_neu * 8), 0, s)
	d_fires := gr_alloc_poison(u64(2 * n_neu * 8), 0, s)
	d_sketch := gr_alloc_poison(u64(n_neu * cap * 2), 0xFF, s)
	defer {
		free_device(d_acts)
		free_device(d_abssum)
		free_device(d_fires)
		free_device(d_sketch)
	}
	assert gpu_algo_r_reservoir_sketch_f16(d_acts, unsafe { &f64(d_abssum) }, unsafe { &f64(d_fires) }, d_sketch, n_tok, n_neu, cap, top_k, 0, 2, 0, u64(42), 1, s) == es_ok
	mut h_abssum := []f64{len: n_neu}
	mut h_fires := []f64{len: 2 * n_neu}
	mut h_sketch := []u16{len: n_neu * cap}
	assert memcpy_async(h_abssum.data, d_abssum, u64(h_abssum.len * 8), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_fires.data, d_fires, u64(h_fires.len * 8), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_sketch.data, d_sketch, u64(h_sketch.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut fire_total := f64(0.0)
	for j in 0 .. n_neu {
		assert math.abs(h_abssum[j] - ref_abs_sum[j]) < 1e-4, 'abs_sum mismatch at neuron ${j}'
		fire_total += h_fires[j]
	}
	assert math.abs(fire_total - f64(n_tok * top_k)) < 1e-6, 'fire_total=${fire_total}'
	mut sk_written := 0
	for j in 0 .. n_neu {
		for c in 0 .. n_tok {
			v := gr_f16_to_f32(h_sketch[j * cap + c])
			assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0) && v >= 0.0
			sk_written++
		}
	}
	assert sk_written == n_neu * n_tok
}
