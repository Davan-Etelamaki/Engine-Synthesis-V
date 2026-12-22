// Scope: GPU FFI numerical verification for binary XOR4 factored GEMV, Kronecker MoE/LSTM, QR Lloyd-Max, and dual attn.
// Targets: binary_xor4, moe_swiglu_kronecker, gdn_single_pass_kq, householder_qr_beta_lloydmax, kronecker_lstm, thin_m_apage_dual_attn.
// Invariants: NaN/0xA5 output poison overwritten, zero NaN/Inf, exact/bounded parity vs host reference oracles.
module cuda

import math

fn bf_f32_to_f16(v f32) u16 {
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

fn bf_f16_to_f32(h u16) f32 {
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

fn bf_lcg_next(state u32) u32 {
	return state * 1664525 + 1013904223
}

fn bf_lcg_f32(state &u32, scale f32) f32 {
	unsafe {
		*state = bf_lcg_next(*state)
		v := f32(int(*state >> 8) - (1 << 23)) / f32(1 << 23)
		return v * scale
	}
}

fn bf_alloc_poison_f32(n int, s Stream) voidptr {
	bytes := u64(n * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	// 0xFF bytes => signaling/quiet NaN for f32 (0xFFFFFFFF).
	assert memset_async(p, 0xFF, bytes, s) == 0
	assert stream_synchronize(s) == 0
	return p
}

fn bf_alloc_poison_u8(bytes u64, poison u8, s Stream) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, int(poison), bytes, s) == 0
	assert stream_synchronize(s) == 0
	return p
}

fn bf_alloc_upload_f32(data []f32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn bf_alloc_upload_u16(data []u16, s Stream) voidptr {
	bytes := u64(data.len * 2)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn bf_alloc_upload_u32(data []u32, s Stream) voidptr {
	bytes := u64(data.len * 4)
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memcpy_async(p, data.data, bytes, cuda_memcpy_host_to_device, s) == 0
	return p
}

fn bf_xor4_bit(word u32, elem_in_word int) f32 {
	// Even 2*i -> bit i, odd 2*i+1 -> bit 16+i; 1 => -1, 0 => +1.
	bit := if (elem_in_word & 1) == 0 {
		(word >> u32(elem_in_word >> 1)) & 1
	} else {
		(word >> u32(16 + (elem_in_word >> 1))) & 1
	}
	return if bit == 1 { f32(-1.0) } else { f32(1.0) }
}

fn bf_assert_finite_nonzero_f32(label string, arr []f32) {
	mut nonzero := 0
	for v in arr {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), '${label}: non-finite value'
		if math.abs(f64(v)) > 1e-12 {
			nonzero++
		}
	}
	assert nonzero > 0, '${label}: all-zero output'
}

fn test_binary_xor4_and_moe_swiglu_kronecker_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x2468ACE1)

	// 1. es_binary_xor4_factored_gemv_f16 (M=2, K=64, R=32, N=32)
	m_dim, k_dim, r_dim, n_dim := 2, 64, 32, 32
	mut h_x := []u16{len: m_dim * k_dim}
	mut h_sg := []u16{len: k_dim}
	mut h_u := []u32{len: r_dim * (k_dim / 32)}
	mut h_sl := []u16{len: r_dim}
	mut h_v := []u32{len: n_dim * (r_dim / 32)}
	mut h_sh := []u16{len: n_dim}
	for i in 0 .. h_x.len {
		h_x[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 0.5))
	}
	for i in 0 .. k_dim {
		h_sg[i] = bf_f32_to_f16(0.5 + math.abs(bf_lcg_f32(&seed, 0.5)))
	}
	for i in 0 .. h_u.len {
		seed = bf_lcg_next(seed)
		h_u[i] = seed
	}
	for i in 0 .. r_dim {
		h_sl[i] = bf_f32_to_f16(0.25 + math.abs(bf_lcg_f32(&seed, 0.25)))
	}
	for i in 0 .. h_v.len {
		seed = bf_lcg_next(seed)
		h_v[i] = seed
	}
	for i in 0 .. n_dim {
		h_sh[i] = bf_f32_to_f16(0.4 + math.abs(bf_lcg_f32(&seed, 0.3)))
	}
	d_x := bf_alloc_upload_u16(h_x, s)
	d_sg := bf_alloc_upload_u16(h_sg, s)
	d_u := bf_alloc_upload_u32(h_u, s)
	d_sl := bf_alloc_upload_u16(h_sl, s)
	d_v := bf_alloc_upload_u32(h_v, s)
	d_sh := bf_alloc_upload_u16(h_sh, s)
	d_z := bf_alloc_poison_u8(u64(m_dim * r_dim * 2), 0xFF, s)
	d_y := bf_alloc_poison_u8(u64(m_dim * n_dim * 2), 0xFF, s)
	defer {
		free_device(d_x)
		free_device(d_sg)
		free_device(d_u)
		free_device(d_sl)
		free_device(d_v)
		free_device(d_sh)
		free_device(d_z)
		free_device(d_y)
	}
	assert binary_xor4_factored_gemv_f16(d_x, d_sg, unsafe { &u32(d_u) }, d_sl, unsafe { &u32(d_v) }, d_sh, d_z, d_y, m_dim, k_dim, r_dim, n_dim, s) == es_ok
	mut h_y := []u16{len: m_dim * n_dim}
	assert memcpy_async(h_y.data, d_y, u64(h_y.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0

	// Host oracle for binary_xor4_factored_gemv_f16
	mut ref_z := []f32{len: m_dim * r_dim}
	for m in 0 .. m_dim {
		for r in 0 .. r_dim {
			mut acc := f32(0.0)
			for k in 0 .. k_dim {
				xv := bf_f16_to_f32(h_x[m * k_dim + k]) * bf_f16_to_f32(h_sg[k])
				acc += xv * bf_xor4_bit(h_u[r * (k_dim / 32) + (k / 32)], k & 31)
			}
			ref_z[m * r_dim + r] = bf_f16_to_f32(bf_f32_to_f16(acc * bf_f16_to_f32(h_sl[r])))
		}
	}
	mut y_max_err := f32(0.0)
	mut y_nonzero := 0
	for m in 0 .. m_dim {
		for n in 0 .. n_dim {
			mut acc := f32(0.0)
			for r in 0 .. r_dim {
				acc += ref_z[m * r_dim + r] * bf_xor4_bit(h_v[n * (r_dim / 32) + (r / 32)], r & 31)
			}
			ref_y := acc * bf_f16_to_f32(h_sh[n])
			got_y := bf_f16_to_f32(h_y[m * n_dim + n])
			assert !math.is_nan(f64(got_y)) && !math.is_inf(f64(got_y), 0)
			if math.abs(f64(got_y)) > 1e-4 {
				y_nonzero++
			}
			err := f32(math.abs(f64(got_y - ref_y)))
			if err > y_max_err {
				y_max_err = err
			}
		}
	}
	assert y_nonzero > 0
	assert y_max_err < 0.05, 'binary_xor4 max_err=${y_max_err}'

	// 2. es_moe_swiglu_kronecker_had_nvfp4_f16 (T=2, Q=12, N=16 -> D=192)
	t_dim, q_dim, h_n := 2, 12, 16
	d_dim := q_dim * h_n
	mut h_gate := []u16{len: t_dim * d_dim}
	mut h_up := []u16{len: t_dim * d_dim}
	for i in 0 .. h_gate.len {
		h_gate[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 2.0))
		h_up[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 1.5))
	}
	d_gate := bf_alloc_upload_u16(h_gate, s)
	d_up := bf_alloc_upload_u16(h_up, s)
	d_out_q := bf_alloc_poison_u8(u64(t_dim * d_dim / 2), 0xA5, s)
	d_out_sc := bf_alloc_poison_u8(u64(t_dim * d_dim / 16), 0xA5, s)
	defer {
		free_device(d_gate)
		free_device(d_up)
		free_device(d_out_q)
		free_device(d_out_sc)
	}
	assert moe_swiglu_kronecker_had_nvfp4_f16(d_gate, d_up, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { &u8(d_out_q) }, unsafe { &u8(d_out_sc) }, t_dim, q_dim, h_n, s) == es_ok
	mut h_oq := []u8{len: t_dim * d_dim / 2}
	mut h_osc := []u8{len: t_dim * d_dim / 16}
	assert memcpy_async(h_oq.data, d_out_q, u64(h_oq.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_osc.data, d_out_sc, u64(h_osc.len), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut sc_nonzero := 0
	mut sc_nonpoison := 0
	for b in h_osc {
		if b != 0xA5 {
			sc_nonpoison++
		}
		if b != 0 && b != 0xA5 {
			sc_nonzero++
		}
	}
	assert sc_nonpoison == h_osc.len, 'moe_swiglu_kronecker scales remained poisoned'
	assert sc_nonzero > 0, 'moe_swiglu_kronecker scales all zero'
	mut q_nonpoison := 0
	mut q_distinct := map[u8]bool{}
	for b in h_oq {
		if b != 0xA5 {
			q_nonpoison++
		}
		q_distinct[b] = true
	}
	assert q_nonpoison > h_oq.len / 2 && q_distinct.len > 4
}

fn test_gdn_qr_lloydmax_and_kronecker_lstm_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0x9E3779B9)

	// 3. es_gdn_single_pass_kq_step_f32 (BH=2, Dk=16, Dv=16, ring_cap=4)
	bh, dk, dv, ring_cap := 2, 16, 16, 4
	mut h_s0 := []f32{len: bh * dk * dv}
	mut h_k := []f32{len: bh * dk}
	mut h_q := []f32{len: bh * dk}
	mut h_v := []f32{len: bh * dv}
	mut h_gam := []f32{len: bh}
	mut h_bet := []f32{len: bh}
	for i in 0 .. h_s0.len {
		h_s0[i] = bf_lcg_f32(&seed, 0.25)
	}
	for i in 0 .. h_k.len {
		h_k[i] = bf_lcg_f32(&seed, 0.4)
		h_q[i] = bf_lcg_f32(&seed, 0.4)
	}
	for i in 0 .. h_v.len {
		h_v[i] = bf_lcg_f32(&seed, 0.5)
	}
	for i in 0 .. bh {
		h_gam[i] = f32(0.85) - f32(i) * f32(0.1)
		h_bet[i] = f32(0.3) + f32(i) * f32(0.15)
	}
	d_state := bf_alloc_upload_f32(h_s0, s)
	d_ring := bf_alloc_poison_f32(ring_cap * bh * dk * dv, s)
	d_k := bf_alloc_upload_f32(h_k, s)
	d_q := bf_alloc_upload_f32(h_q, s)
	d_v := bf_alloc_upload_f32(h_v, s)
	d_gam := bf_alloc_upload_f32(h_gam, s)
	d_bet := bf_alloc_upload_f32(h_bet, s)
	d_o := bf_alloc_poison_f32(bh * dv, s)
	defer {
		free_device(d_state)
		free_device(d_ring)
		free_device(d_k)
		free_device(d_q)
		free_device(d_v)
		free_device(d_gam)
		free_device(d_bet)
		free_device(d_o)
	}
	assert gdn_single_pass_kq_step_f32(unsafe { &f32(d_state) }, unsafe { &f32(d_ring) }, unsafe { &f32(d_k) }, unsafe { &f32(d_q) }, unsafe { &f32(d_v) }, unsafe { &f32(d_gam) }, unsafe { &f32(d_bet) }, unsafe { &f32(d_o) }, bh, dk, dv, 0, ring_cap, s) == es_ok
	mut h_o := []f32{len: bh * dv}
	mut h_s1 := []f32{len: bh * dk * dv}
	mut h_snap := []f32{len: bh * dk * dv}
	assert memcpy_async(h_o.data, d_o, u64(h_o.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_s1.data, d_state, u64(h_s1.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_snap.data, d_ring, u64(h_snap.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	bf_assert_finite_nonzero_f32('gdn_single_pass_o', h_o)
	for b in 0 .. bh {
		mut qk := f32(0.0)
		for i in 0 .. dk {
			qk += h_q[b * dk + i] * h_k[b * dk + i]
		}
		for j in 0 .. dv {
			mut rk := f32(0.0)
			mut rq := f32(0.0)
			for i in 0 .. dk {
				idx := b * dk * dv + i * dv + j
				assert math.abs(f64(h_snap[idx] - h_s0[idx])) < 1e-6
				rk += h_s0[idx] * h_k[b * dk + i]
				rq += h_s0[idx] * h_q[b * dk + i]
			}
			delta := (h_v[b * dv + j] - h_gam[b] * rk) * h_bet[b]
			ref_o := h_gam[b] * rq + qk * delta
			assert math.abs(f64(h_o[b * dv + j] - ref_o)) < 1e-4
			for i in 0 .. dk {
				idx := b * dk * dv + i * dv + j
				ref_s := h_gam[b] * h_s0[idx] + h_k[b * dk + i] * delta
				assert math.abs(f64(h_s1[idx] - ref_s)) < 1e-4
			}
		}
	}

	// 4. es_householder_qr_beta_lloydmax_f32 (qr_dim=8, num_levels=4, kv_rows=2, kv_dim=16)
	qr_d, num_lvl, kv_rows, kv_dim := 8, 4, 2, 16
	mut h_a := []f32{len: qr_d * qr_d}
	for i in 0 .. h_a.len {
		h_a[i] = bf_lcg_f32(&seed, 1.0)
	}
	for i in 0 .. qr_d {
		h_a[i * qr_d + i] += f32(2.0) // well-conditioned non-identity
	}
	mut h_kin := []f32{len: kv_rows * kv_dim}
	mut h_vin := []f32{len: kv_rows * kv_dim}
	for i in 0 .. h_kin.len {
		h_kin[i] = bf_lcg_f32(&seed, 3.0)
		h_vin[i] = bf_lcg_f32(&seed, 2.0)
	}
	d_ina := bf_alloc_upload_f32(h_a, s)
	d_outq := bf_alloc_poison_f32(qr_d * qr_d, s)
	d_workr := bf_alloc_poison_f32(qr_d * qr_d, s)
	d_cent := bf_alloc_poison_f32(num_lvl, s)
	d_kin := bf_alloc_upload_f32(h_kin, s)
	d_vin := bf_alloc_upload_f32(h_vin, s)
	d_kq := bf_alloc_poison_u8(u64(kv_rows * kv_dim), 0xA5, s)
	d_ks := bf_alloc_poison_u8(u64(kv_rows * 2), 0xFF, s)
	d_vq := bf_alloc_poison_u8(u64(kv_rows * kv_dim / 2), 0xA5, s)
	d_vs := bf_alloc_poison_u8(u64(kv_rows * 2), 0xFF, s)
	d_cerr := bf_alloc_poison_u8(4, 0, s)
	defer {
		free_device(d_ina)
		free_device(d_outq)
		free_device(d_workr)
		free_device(d_cent)
		free_device(d_kin)
		free_device(d_vin)
		free_device(d_kq)
		free_device(d_ks)
		free_device(d_vq)
		free_device(d_vs)
		free_device(d_cerr)
	}
	assert householder_qr_beta_lloydmax_f32(unsafe { &f32(d_ina) }, unsafe { &f32(d_outq) }, unsafe { &f32(d_workr) }, qr_d, unsafe { &f32(d_cent) }, num_lvl, 8, unsafe { &f32(d_kin) }, unsafe { &f32(d_vin) }, unsafe { &i8(d_kq) }, unsafe { &u16(d_ks) }, unsafe { &u8(d_vq) }, unsafe { &u16(d_vs) }, unsafe { &i32(d_cerr) }, kv_rows, kv_dim, s) == es_ok
	mut h_cerr := i32(-1)
	mut h_outq := []f32{len: qr_d * qr_d}
	mut h_cent := []f32{len: num_lvl}
	mut h_kq := []i8{len: kv_rows * kv_dim}
	mut h_ks := []u16{len: kv_rows}
	mut h_vq := []u8{len: kv_rows * kv_dim / 2}
	mut h_vs := []u16{len: kv_rows}
	assert memcpy_async(&h_cerr, d_cerr, 4, cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_outq.data, d_outq, u64(h_outq.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_cent.data, d_cent, u64(h_cent.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_kq.data, d_kq, u64(h_kq.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ks.data, d_ks, u64(h_ks.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_vq.data, d_vq, u64(h_vq.len), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_vs.data, d_vs, u64(h_vs.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_cerr == 0
	bf_assert_finite_nonzero_f32('householder_q', h_outq)
	// Orthogonality check: Q^T Q == I
	for i in 0 .. qr_d {
		for j in 0 .. qr_d {
			mut dot := f32(0.0)
			for r in 0 .. qr_d {
				dot += h_outq[r * qr_d + i] * h_outq[r * qr_d + j]
			}
			expected := if i == j { f32(1.0) } else { f32(0.0) }
			assert math.abs(f64(dot - expected)) < 1e-4, 'Q not orthogonal at (${i},${j}): ${dot}'
		}
	}
	// Lloyd-Max centroids strictly ascending & antisymmetric.
	bf_assert_finite_nonzero_f32('beta_lloydmax', h_cent)
	for i in 0 .. num_lvl - 1 {
		assert h_cent[i] < h_cent[i + 1]
	}
	for i in 0 .. num_lvl / 2 {
		assert math.abs(f64(h_cent[i] + h_cent[num_lvl - 1 - i])) < 1e-5
	}
	// k8v4 dequant parity vs inputs.
	for r in 0 .. kv_rows {
		ks := bf_f16_to_f32(h_ks[r])
		vs := bf_f16_to_f32(h_vs[r])
		assert ks > 0 && vs > 0 && !math.is_nan(f64(ks)) && !math.is_nan(f64(vs))
		for i in 0 .. kv_dim {
			k_deq := f32(h_kq[r * kv_dim + i]) * ks
			assert math.abs(f64(k_deq - h_kin[r * kv_dim + i])) <= f64(ks) + 0.05
		}
		for p in 0 .. kv_dim / 2 {
			packed := h_vq[r * (kv_dim / 2) + p]
			v0 := f32(int(packed & 0xF) - 8) * vs
			v1 := f32(int((packed >> 4) & 0xF) - 8) * vs
			assert math.abs(f64(v0 - h_vin[r * kv_dim + 2 * p])) <= f64(vs) + 0.05
			assert math.abs(f64(v1 - h_vin[r * kv_dim + 2 * p + 1])) <= f64(vs) + 0.05
		}
	}

	// 5. es_kronecker_lstm_chunk_f32 (BH=2, T=8, K=8, V=8, chunk_size=4 vs recurrent chunk_size=1)
	kbh, kt, kk, kv := 2, 8, 8, 8
	mut h_kq_in := []f32{len: kbh * kt * kk}
	mut h_kk_in := []f32{len: kbh * kt * kk}
	mut h_kv_in := []f32{len: kbh * kt * kv}
	mut h_kg_in := []f32{len: kbh * kt * kk}
	mut h_kb_in := []f32{len: kbh * kt}
	mut h_kc_in := []f32{len: kbh * kt}
	mut h_ks0 := []f32{len: kbh * kk * kv}
	for i in 0 .. h_kq_in.len {
		h_kq_in[i] = bf_lcg_f32(&seed, 0.35)
		h_kk_in[i] = bf_lcg_f32(&seed, 0.35)
		h_kg_in[i] = -math.abs(bf_lcg_f32(&seed, 0.25)) // natural-log decay <= 0
	}
	for i in 0 .. h_kv_in.len {
		h_kv_in[i] = bf_lcg_f32(&seed, 0.4)
	}
	for i in 0 .. h_kb_in.len {
		h_kb_in[i] = 0.2 + math.abs(bf_lcg_f32(&seed, 0.3))
		h_kc_in[i] = bf_lcg_f32(&seed, 0.5)
	}
	for i in 0 .. h_ks0.len {
		h_ks0[i] = bf_lcg_f32(&seed, 0.2)
	}
	d_kq_in := bf_alloc_upload_f32(h_kq_in, s)
	d_kk_in := bf_alloc_upload_f32(h_kk_in, s)
	d_kv_in := bf_alloc_upload_f32(h_kv_in, s)
	d_kg_in := bf_alloc_upload_f32(h_kg_in, s)
	d_kb_in := bf_alloc_upload_f32(h_kb_in, s)
	d_kc_in := bf_alloc_upload_f32(h_kc_in, s)
	d_ks_chunk := bf_alloc_upload_f32(h_ks0, s)
	d_ks_rec := bf_alloc_upload_f32(h_ks0, s)
	d_ko_chunk := bf_alloc_poison_f32(kbh * kt * kv, s)
	d_ko_rec := bf_alloc_poison_f32(kbh * kt * kv, s)
	defer {
		free_device(d_kq_in)
		free_device(d_kk_in)
		free_device(d_kv_in)
		free_device(d_kg_in)
		free_device(d_kb_in)
		free_device(d_kc_in)
		free_device(d_ks_chunk)
		free_device(d_ks_rec)
		free_device(d_ko_chunk)
		free_device(d_ko_rec)
	}
	assert kronecker_lstm_chunk_f32(unsafe { &f32(d_kq_in) }, unsafe { &f32(d_kk_in) }, unsafe { &f32(d_kv_in) }, unsafe { &f32(d_kg_in) }, unsafe { &f32(d_kb_in) }, unsafe { &f32(d_kc_in) }, unsafe { &f32(d_ks_chunk) }, unsafe { &f32(d_ko_chunk) }, kbh, kt, kk, kv, 4, 1, f32(2.0), s) == es_ok
	assert kronecker_lstm_chunk_f32(unsafe { &f32(d_kq_in) }, unsafe { &f32(d_kk_in) }, unsafe { &f32(d_kv_in) }, unsafe { &f32(d_kg_in) }, unsafe { &f32(d_kb_in) }, unsafe { &f32(d_kc_in) }, unsafe { &f32(d_ks_rec) }, unsafe { &f32(d_ko_rec) }, kbh, kt, kk, kv, 1, 1, f32(2.0), s) == es_ok
	mut h_ko_c := []f32{len: kbh * kt * kv}
	mut h_ko_r := []f32{len: kbh * kt * kv}
	mut h_ks_c := []f32{len: kbh * kk * kv}
	mut h_ks_r := []f32{len: kbh * kk * kv}
	assert memcpy_async(h_ko_c.data, d_ko_chunk, u64(h_ko_c.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ko_r.data, d_ko_rec, u64(h_ko_r.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ks_c.data, d_ks_chunk, u64(h_ks_c.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_ks_r.data, d_ks_rec, u64(h_ks_r.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	bf_assert_finite_nonzero_f32('kronecker_lstm_chunk_o', h_ko_c)
	bf_assert_finite_nonzero_f32('kronecker_lstm_rec_o', h_ko_r)
	for i in 0 .. h_ko_c.len {
		assert math.abs(f64(h_ko_c[i] - h_ko_r[i])) < 1e-4, 'kron_lstm o mismatch at ${i}'
	}
	for i in 0 .. h_ks_c.len {
		assert math.abs(f64(h_ks_c[i] - h_ks_r[i])) < 1e-4, 'kron_lstm state mismatch at ${i}'
	}
}

fn test_thin_m_apage_dual_attn_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })
	mut seed := u32(0xCAFEBABE)

	// 6. es_thin_m_apage_dual_attn_f16 (Thin-M GEMM + Split-KV decode attention)
	tm, tn, tk := 4, 32, 64
	b_dim, h_q, h_kv, seq_len, max_seq, hd := 1, 4, 2, 8, 16, 32
	mut h_ta := []u16{len: tm * tk}
	mut h_tb := []u16{len: tk * tn}
	mut h_q_buf := []u16{len: b_dim * h_q * hd}
	mut h_kc := []u16{len: b_dim * h_kv * max_seq * hd}
	mut h_vc := []u16{len: b_dim * h_kv * max_seq * hd}
	for i in 0 .. h_ta.len {
		h_ta[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 0.4))
	}
	for i in 0 .. h_tb.len {
		h_tb[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 0.4))
	}
	for i in 0 .. h_q_buf.len {
		h_q_buf[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 0.5))
	}
	for i in 0 .. h_kc.len {
		h_kc[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 0.5))
		h_vc[i] = bf_f32_to_f16(bf_lcg_f32(&seed, 0.5))
	}
	d_ta := bf_alloc_upload_u16(h_ta, s)
	d_tb := bf_alloc_upload_u16(h_tb, s)
	d_tc := bf_alloc_poison_u8(u64(tm * tn * 2), 0xFF, s)
	d_q := bf_alloc_upload_u16(h_q_buf, s)
	d_kc := bf_alloc_upload_u16(h_kc, s)
	d_vc := bf_alloc_upload_u16(h_vc, s)
	d_po := bf_alloc_poison_f32(b_dim * h_q * 4 * hd, s)
	d_pm := bf_alloc_poison_f32(b_dim * h_q * 4, s)
	d_pl := bf_alloc_poison_f32(b_dim * h_q * 4, s)
	d_out := bf_alloc_poison_u8(u64(b_dim * h_q * hd * 2), 0xFF, s)
	defer {
		free_device(d_ta)
		free_device(d_tb)
		free_device(d_tc)
		free_device(d_q)
		free_device(d_kc)
		free_device(d_vc)
		free_device(d_po)
		free_device(d_pm)
		free_device(d_pl)
		free_device(d_out)
	}
	mut sel_mode := i32(-1)
	mut sel_splits := i32(0)
	assert thin_m_apage_dual_attn_f16(d_ta, d_tb, d_tc, tm, tn, tk, d_q, d_kc, d_vc, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { &f32(d_po) }, unsafe { &f32(d_pm) }, unsafe { &f32(d_pl) }, d_out, b_dim, h_q, h_kv, seq_len, max_seq, hd, 16, 4, &sel_mode, &sel_splits, unsafe { nil }, unsafe { nil }, u32(0), u32(0), unsafe { nil }, 0, s) == es_ok
	mut h_tc := []u16{len: tm * tn}
	mut h_out := []u16{len: b_dim * h_q * hd}
	assert memcpy_async(h_tc.data, d_tc, u64(h_tc.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_out.data, d_out, u64(h_out.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert sel_mode == 0 || sel_mode == 1
	assert sel_splits >= 1

	mut tc_nonzero := 0
	for h in h_tc {
		v := bf_f16_to_f32(h)
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), 'thin_c non-finite'
		if math.abs(f64(v)) > 1e-4 {
			tc_nonzero++
		}
	}
	assert tc_nonzero > 0

	// Host attention oracle check for o_out.
	scale := f32(1.0 / math.sqrt(f64(hd)))
	g_size := h_q / h_kv
	mut max_attn_err := f32(0.0)
	mut out_nonzero := 0
	for qh in 0 .. h_q {
		kvh := qh / g_size
		mut scores := []f32{len: seq_len}
		mut mval := f32(-1e30)
		for t in 0 .. seq_len {
			mut dot := f32(0.0)
			for d in 0 .. hd {
				dot += bf_f16_to_f32(h_q_buf[qh * hd + d]) * bf_f16_to_f32(h_kc[(kvh * max_seq + t) * hd + d])
			}
			sc := dot * scale
			scores[t] = sc
			if sc > mval {
				mval = sc
			}
		}
		mut sum_exp := f32(0.0)
		for t in 0 .. seq_len {
			scores[t] = f32(math.exp(f64(scores[t] - mval)))
			sum_exp += scores[t]
		}
		for d in 0 .. hd {
			mut acc := f32(0.0)
			for t in 0 .. seq_len {
				acc += (scores[t] / sum_exp) * bf_f16_to_f32(h_vc[(kvh * max_seq + t) * hd + d])
			}
			got := bf_f16_to_f32(h_out[qh * hd + d])
			assert !math.is_nan(f64(got)) && !math.is_inf(f64(got), 0), 'dual_attn out non-finite'
			if math.abs(f64(got)) > 1e-4 {
				out_nonzero++
			}
			err := f32(math.abs(f64(got - acc)))
			if err > max_attn_err {
				max_attn_err = err
			}
		}
	}
	assert out_nonzero > 0
	assert max_attn_err < 0.02, 'dual_attn max_err=${max_attn_err}'
}
