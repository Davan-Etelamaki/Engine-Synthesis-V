// Scope: GPU FFI verification for synthesized KV, GDN/ops, GEMV/MoE, and TP/hash kernels.
// Targets: all 38 es_* wrappers in src/cuda/ffi_synth_kernels.v across all 5 synthesis headers.
// Invariants: fail-closed CUDA device check, non-zero inputs, D2H readback, and numerical parity.
module cuda

import math

fn synth_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	// Round-to-nearest-even to BF16.
	lsb := (u >> 16) & u32(1)
	return u16((u + u32(0x7fff) + lsb) >> 16)
}

fn synth_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn synth_f32_to_f16(x f32) u16 {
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

fn synth_f16_to_f32(h u16) f32 {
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

fn synth_alloc_zero(bytes u64) voidptr {
	sz := if bytes == 0 { u64(16) } else { bytes }
	p := malloc_device(sz) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, sz, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn synth_h2d(dst voidptr, src voidptr, bytes u64, s Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_host_to_device, s) == 0
}

fn synth_device_to_host(dst voidptr, src voidptr, bytes u64, s Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
}

fn pf32(p voidptr) &f32 {
	return unsafe { &f32(p) }
}

fn pi32(p voidptr) &i32 {
	return unsafe { &i32(p) }
}

fn pu8(p voidptr) &u8 {
	return unsafe { &u8(p) }
}

fn pi8(p voidptr) &i8 {
	return unsafe { &i8(p) }
}

fn pu16(p voidptr) &u16 {
	return unsafe { &u16(p) }
}

fn pu16p(p voidptr) &&u16 {
	return unsafe { &&u16(p) }
}

fn pu32(p voidptr) &u32 {
	return unsafe { &u32(p) }
}

fn pu64(p voidptr) &u64 {
	return unsafe { &u64(p) }
}

fn test_synth_kv_kernels_gpu() {
	assert is_cuda_enabled() && device_count() > 0
	s := Stream(unsafe { nil })

	// 1. Pre-RoPE KV compaction + Composed-RoPE shift
	num_heads := i32(2)
	seq_len := i32(16)
	target_len := i32(8)
	head_dim := i32(32)
	n_in := int(num_heads * seq_len * head_dim)
	n_out := int(num_heads * target_len * head_dim)
	sb := kv_compact_prerope_scratch_bytes(num_heads, seq_len, head_dim)
	assert sb > 0

	mut h_k := []f32{len: n_in}
	mut h_v := []f32{len: n_in}
	for i in 0 .. n_in {
		h_k[i] = math.sinf(f32(i) * 0.13 + 0.5)
		h_v[i] = math.cosf(f32(i) * 0.17 - 0.3)
	}
	d_k := synth_alloc_zero(u64(n_in * 4))
	d_v := synth_alloc_zero(u64(n_in * 4))
	d_k_out := synth_alloc_zero(u64(n_out * 4))
	d_v_out := synth_alloc_zero(u64(n_out * 4))
	d_bias := synth_alloc_zero(u64(int(num_heads * target_len) * 4))
	d_pos := synth_alloc_zero(u64(int(num_heads * target_len) * 4))
	d_scratch := synth_alloc_zero(sb)
	defer {
		free_device(d_k)
		free_device(d_v)
		free_device(d_k_out)
		free_device(d_v_out)
		free_device(d_bias)
		free_device(d_pos)
		free_device(d_scratch)
	}
	synth_h2d(d_k, h_k.data, u64(n_in * 4), s)
	synth_h2d(d_v, h_v.data, u64(n_in * 4), s)

	assert kv_compact_prerope_f32(pf32(d_k), pf32(d_v), unsafe { nil }, pf32(d_k_out),
		pf32(d_v_out), pf32(d_bias), pi32(d_pos), d_scratch, sb, num_heads, seq_len, target_len,
		head_dim, f32(10000.0), f32(1.0), f32(4.0), f32(0.5), s) == es_ok

	mut h_k_out := []f32{len: n_out}
	mut h_bias := []f32{len: int(num_heads * target_len)}
	synth_device_to_host(h_k_out.data, d_k_out, u64(n_out * 4), s)
	synth_device_to_host(h_bias.data, d_bias, u64(h_bias.len * 4), s)
	mut nonzero_k := 0
	for val in h_k_out {
		assert !math.is_nan(f64(val)) && !math.is_inf(f64(val), 0)
		if math.abs(val) > 1e-6 {
			nonzero_k++
		}
	}
	assert nonzero_k > 0
	for b in h_bias {
		assert b >= f32(0.0) && b <= f32(4.0001)
	}

	// Shift RoPE forward +5 then backward -5 -> round-trip parity.
	assert kv_shift_rope_f32(pf32(d_k), num_heads, seq_len, head_dim, 5, f32(10000.0), s) == es_ok
	assert kv_shift_rope_f32(pf32(d_k), num_heads, seq_len, head_dim, -5, f32(10000.0), s) == es_ok
	mut h_k_rt := []f32{len: n_in}
	synth_device_to_host(h_k_rt.data, d_k, u64(n_in * 4), s)
	for i in 0 .. n_in {
		assert math.abs(h_k_rt[i] - h_k[i]) < 1e-4
	}

	// 2. SWAR Trellis encode + decode round-trip
	t_rows := i32(4)
	t_dim := i32(64)
	mut h_tx := []f32{len: int(t_rows * t_dim)}
	for i in 0 .. h_tx.len {
		h_tx[i] = math.sinf(f32(i) * 0.21 + 0.1) * 1.5
	}
	d_tx := synth_alloc_zero(u64(h_tx.len * 4))
	d_tcodes := synth_alloc_zero(u64(int(t_rows * t_dim / 4)))
	d_tscales := synth_alloc_zero(u64(int(t_rows) * 4))
	d_tdec := synth_alloc_zero(u64(h_tx.len * 4))
	defer {
		free_device(d_tx)
		free_device(d_tcodes)
		free_device(d_tscales)
		free_device(d_tdec)
	}
	synth_h2d(d_tx, h_tx.data, u64(h_tx.len * 4), s)
	assert kv_trellis_encode_i8(pf32(d_tx), pi8(d_tcodes), pf32(d_tscales), t_rows, t_dim, s) == es_ok
	assert kv_trellis_decode_f32(pi8(d_tcodes), pf32(d_tscales), pf32(d_tdec), t_rows, t_dim, s) == es_ok
	mut h_tdec := []f32{len: h_tx.len}
	synth_device_to_host(h_tdec.data, d_tdec, u64(h_tdec.len * 4), s)
	mut dot_t := f64(0.0)
	mut nx_t := f64(0.0)
	mut ny_t := f64(0.0)
	for i in 0 .. h_tx.len {
		assert !math.is_nan(f64(h_tdec[i]))
		dot_t += f64(h_tx[i]) * f64(h_tdec[i])
		nx_t += f64(h_tx[i]) * f64(h_tx[i])
		ny_t += f64(h_tdec[i]) * f64(h_tdec[i])
	}
	cos_t := dot_t / (math.sqrt(nx_t) * math.sqrt(ny_t) + 1e-12)
	assert cos_t > 0.75

	// 3. Dual-axis variance-balanced KV quant + VQ_INDIRECT decode
	vb_sb := kv_varbal_quant_scratch_bytes(num_heads, seq_len, head_dim)
	assert vb_sb > 0
	d_k4 := synth_alloc_zero(u64(int(num_heads * seq_len * head_dim / 2)))
	d_ks := synth_alloc_zero(u64(int(num_heads * seq_len) * 4))
	d_kz := synth_alloc_zero(u64(int(num_heads * seq_len) * 4))
	d_v2 := synth_alloc_zero(u64(int(num_heads * seq_len * head_dim / 4)))
	d_vs := synth_alloc_zero(u64(int(num_heads * seq_len) * 4))
	d_vz := synth_alloc_zero(u64(int(num_heads * seq_len) * 4))
	d_cs := synth_alloc_zero(u64(int(num_heads * head_dim) * 4))
	d_vb_sb := synth_alloc_zero(vb_sb)
	d_q := synth_alloc_zero(u64(int(num_heads * head_dim) * 4))
	d_req_row := synth_alloc_zero(4)
	d_seq_len := synth_alloc_zero(4)
	d_attn_out := synth_alloc_zero(u64(int(num_heads * head_dim) * 4))
	defer {
		free_device(d_k4)
		free_device(d_ks)
		free_device(d_kz)
		free_device(d_v2)
		free_device(d_vs)
		free_device(d_vz)
		free_device(d_cs)
		free_device(d_vb_sb)
		free_device(d_q)
		free_device(d_req_row)
		free_device(d_seq_len)
		free_device(d_attn_out)
	}
	assert kv_varbal_quant_k4v2(pf32(d_k), pf32(d_v), pu8(d_k4), pf32(d_ks), pf32(d_kz),
		pu8(d_v2), pf32(d_vs), pf32(d_vz), pf32(d_cs), d_vb_sb, vb_sb, num_heads, seq_len,
		head_dim, s) == es_ok

	mut h_q := []f32{len: int(num_heads * head_dim)}
	for i in 0 .. h_q.len {
		h_q[i] = math.sinf(f32(i) * 0.31 + 0.2)
	}
	h_rr := [i32(0)]
	h_sl := [seq_len]
	synth_h2d(d_q, h_q.data, u64(h_q.len * 4), s)
	synth_h2d(d_req_row, h_rr.data, 4, s)
	synth_h2d(d_seq_len, h_sl.data, 4, s)
	assert kv_varbal_decode_indirect_f32(pf32(d_q), pu8(d_k4), pf32(d_ks), pf32(d_kz), pu8(d_v2),
		pf32(d_vs), pf32(d_vz), pf32(d_cs), pi32(d_req_row), pi32(d_seq_len), pf32(d_attn_out),
		1, 1, num_heads, seq_len, head_dim, f32(1.0 / math.sqrt(f64(head_dim))), s) == es_ok
	mut h_ao := []f32{len: h_q.len}
	synth_device_to_host(h_ao.data, d_attn_out, u64(h_ao.len * 4), s)
	mut ao_nz := 0
	for val in h_ao {
		assert !math.is_nan(f64(val)) && !math.is_inf(f64(val), 0)
		if math.abs(val) > 1e-6 {
			ao_nz++
		}
	}
	assert ao_nz > 0

	// 4. Race-free nibble-paired V^T writer
	vt_bytes := u64(int(num_heads * head_dim * seq_len / 2))
	d_vt := synth_alloc_zero(vt_bytes)
	defer {
		free_device(d_vt)
	}
	mut h_vs_one := []f32{len: int(num_heads * seq_len), init: f32(0.25)}
	mut h_vz_zero := []f32{len: int(num_heads * seq_len), init: f32(-1.0)}
	synth_h2d(d_vs, h_vs_one.data, u64(h_vs_one.len * 4), s)
	synth_h2d(d_vz, h_vz_zero.data, u64(h_vz_zero.len * 4), s)
	assert kv_write_vt_nibble_paired(pf32(d_v), pf32(d_vs), pf32(d_vz), pu8(d_vt), num_heads,
		head_dim, seq_len, 0, seq_len, s) == es_ok
	mut h_vt := []u8{len: int(vt_bytes)}
	synth_device_to_host(h_vt.data, d_vt, vt_bytes, s)
	mut vt_nz := 0
	for b in h_vt {
		if b != 0 {
			vt_nz++
		}
	}
	assert vt_nz > 0

	// 5. Order-independent XOR xxHash64 KV page hash (1-pass vs 2-pass bit-exact parity)
	pg_bytes := u64(256)
	mut h_pg := []u8{len: 256}
	for i in 0 .. 256 {
		h_pg[i] = u8((i * 37 + 11) & 0xff)
	}
	d_pg := synth_alloc_zero(pg_bytes)
	d_h1 := synth_alloc_zero(8)
	d_h2 := synth_alloc_zero(8)
	d_hp := synth_alloc_zero(32)
	defer {
		free_device(d_pg)
		free_device(d_h1)
		free_device(d_h2)
		free_device(d_hp)
	}
	synth_h2d(d_pg, h_pg.data, pg_bytes, s)
	assert kv_page_xor_xxhash64(pu8(d_pg), pu64(d_h1), unsafe { nil }, 1, pg_bytes, 3, 2, 7, 1,
		0, 1, s) == es_ok
	assert kv_page_xor_xxhash64(pu8(d_pg), pu64(d_h2), pu64(d_hp), 1, pg_bytes, 3, 2, 7, 1, 0,
		4, s) == es_ok
	mut h_hash1 := [u64(0)]
	mut h_hash2 := [u64(0)]
	synth_device_to_host(h_hash1.data, d_h1, 8, s)
	synth_device_to_host(h_hash2.data, d_h2, 8, s)
	assert h_hash1[0] != 0
	assert h_hash1[0] == h_hash2[0]
}

fn test_synth_gdn_and_ops_kernels_gpu() {
	assert is_cuda_enabled() && device_count() > 0
	s := Stream(unsafe { nil })

	// 1. GDN SMEM WY/WU prep
	bsz := i32(1)
	n_h := i32(2)
	seq := i32(8)
	kd := i32(16)
	vd := i32(16)
	n_kv := int(bsz * n_h * seq * kd)
	n_bg := int(bsz * n_h * seq)
	mut h_k := []f32{len: n_kv}
	mut h_v := []f32{len: n_kv}
	mut h_beta := []f32{len: n_bg, init: f32(0.15)}
	mut h_gcum := []f32{len: n_bg}
	for i in 0 .. n_kv {
		h_k[i] = math.sinf(f32(i) * 0.11) * 0.2
		h_v[i] = math.cosf(f32(i) * 0.13) * 0.5
	}
	for i in 0 .. n_bg {
		h_gcum[i] = -0.05 * f32(i % int(seq))
	}
	d_k := synth_alloc_zero(u64(n_kv * 4))
	d_v := synth_alloc_zero(u64(n_kv * 4))
	d_beta := synth_alloc_zero(u64(n_bg * 4))
	d_gcum := synth_alloc_zero(u64(n_bg * 4))
	d_w := synth_alloc_zero(u64(n_kv * 4))
	d_u := synth_alloc_zero(u64(n_kv * 4))
	defer {
		free_device(d_k)
		free_device(d_v)
		free_device(d_beta)
		free_device(d_gcum)
		free_device(d_w)
		free_device(d_u)
	}
	synth_h2d(d_k, h_k.data, u64(n_kv * 4), s)
	synth_h2d(d_v, h_v.data, u64(n_kv * 4), s)
	synth_h2d(d_beta, h_beta.data, u64(n_bg * 4), s)
	synth_h2d(d_gcum, h_gcum.data, u64(n_bg * 4), s)
	assert gdn_prepare_wy_wu_smem_f32(pf32(d_k), pf32(d_v), pf32(d_beta), pf32(d_gcum), pf32(d_w),
		pf32(d_u), bsz, n_h, seq, kd, vd, 8, s) == es_ok
	mut h_u := []f32{len: n_kv}
	synth_device_to_host(h_u.data, d_u, u64(n_kv * 4), s)
	// First row of chunk has T_inv[0,0]=1 => u[0] = beta[0]*v[0].
	for d in 0 .. int(vd) {
		assert math.abs(h_u[d] - h_beta[0] * h_v[d]) < 1e-4
	}

	// 2. Transposed GDN decode
	d_qd := synth_alloc_zero(u64(int(n_h * kd) * 4))
	d_kd := synth_alloc_zero(u64(int(n_h * kd) * 4))
	d_vd := synth_alloc_zero(u64(int(n_h * vd) * 4))
	d_gd := synth_alloc_zero(u64(int(n_h) * 4))
	d_bd := synth_alloc_zero(u64(int(n_h) * 4))
	d_st := synth_alloc_zero(u64(int(n_h * vd * kd) * 4))
	d_do := synth_alloc_zero(u64(int(n_h * vd) * 4))
	defer {
		free_device(d_qd)
		free_device(d_kd)
		free_device(d_vd)
		free_device(d_gd)
		free_device(d_bd)
		free_device(d_st)
		free_device(d_do)
	}
	mut h_qd := []f32{len: int(n_h * kd), init: f32(0.5)}
	mut h_kd := []f32{len: int(n_h * kd), init: f32(0.25)}
	mut h_vd := []f32{len: int(n_h * vd), init: f32(1.0)}
	h_gd := [f32(-0.1), f32(-0.1)]
	h_bd := [f32(0.5), f32(0.5)]
	synth_h2d(d_qd, h_qd.data, u64(h_qd.len * 4), s)
	synth_h2d(d_kd, h_kd.data, u64(h_kd.len * 4), s)
	synth_h2d(d_vd, h_vd.data, u64(h_vd.len * 4), s)
	synth_h2d(d_gd, h_gd.data, u64(h_gd.len * 4), s)
	synth_h2d(d_bd, h_bd.data, u64(h_bd.len * 4), s)
	assert gdn_decode_transposed_f32(pf32(d_qd), pf32(d_kd), pf32(d_vd), pf32(d_gd), pf32(d_bd),
		pf32(d_st), pf32(d_do), 1, n_h, n_h, kd, vd, s) == es_ok
	mut h_do := []f32{len: int(n_h * vd)}
	synth_device_to_host(h_do.data, d_do, u64(h_do.len * 4), s)
	// Starting from S=0: S_new = beta * v (x) k, out = S_new @ q = beta * v * <k, q> = 0.5 * 1.0 * (16 * 0.25 * 0.5) = 1.0.
	for val in h_do {
		assert math.abs(val - f32(1.0)) < 1e-4
	}

	// 3. Conv1D + piggyback RMSNorm
	ch := i32(32)
	mut h_cx := []f32{len: int(ch), init: f32(2.0)}
	mut h_cw := []f32{len: int(ch * 4), init: f32(0.0)}
	for c in 0 .. int(ch) {
		h_cw[c * 4 + 3] = f32(1.0)
	}
	d_cx := synth_alloc_zero(u64(int(ch) * 4))
	d_cw := synth_alloc_zero(u64(int(ch * 4) * 4))
	d_cs := synth_alloc_zero(u64(int(ch * 4) * 4))
	d_co := synth_alloc_zero(u64(int(ch) * 4))
	defer {
		free_device(d_cx)
		free_device(d_cw)
		free_device(d_cs)
		free_device(d_co)
	}
	synth_h2d(d_cx, h_cx.data, u64(int(ch) * 4), s)
	synth_h2d(d_cw, h_cw.data, u64(int(ch * 4) * 4), s)
	assert conv_rmsnorm_piggyback_f32(pf32(d_cx), pf32(d_cw), unsafe { nil }, pf32(d_cs),
		unsafe { nil }, pf32(d_co), unsafe { nil }, 0, 1, ch, 0, f32(1e-6), s) == es_ok
	mut h_co := []f32{len: int(ch)}
	synth_device_to_host(h_co.data, d_co, u64(int(ch) * 4), s)
	// Constant 2.0 vector RMS-normalized -> ~1.0.
	for val in h_co {
		assert math.abs(val - f32(1.0)) < 1e-3
	}

	// 4. Subspace projection + SwiGLU z-shave + Residual steer + Histogram Top-K
	mut h_sx := []f32{len: 32, init: f32(1.0)}
	mut h_sq := []f32{len: 32, init: f32(0.0)}
	h_sq[0] = f32(1.0)
	d_sx := synth_alloc_zero(32 * 4)
	d_sq := synth_alloc_zero(32 * 4)
	d_so := synth_alloc_zero(32 * 4)
	defer {
		free_device(d_sx)
		free_device(d_sq)
		free_device(d_so)
	}
	synth_h2d(d_sx, h_sx.data, 32 * 4, s)
	synth_h2d(d_sq, h_sq.data, 32 * 4, s)
	assert subspace_project_f32(pf32(d_sx), pf32(d_sq), unsafe { nil }, pf32(d_so), 1, 32, 1,
		f32(1.0), 0, f32(0.0), s) == es_ok
	mut h_so := []f32{len: 32}
	synth_device_to_host(h_so.data, d_so, 32 * 4, s)
	assert math.abs(h_so[0]) < 1e-5
	assert math.abs(h_so[1] - f32(1.0)) < 1e-5

	assert swiglu_zshave_f32(pf32(d_sx), pf32(d_sx), unsafe { nil }, pf32(d_so), 1, 32, f32(1.0),
		f32(4.0), s) == es_ok
	synth_device_to_host(h_so.data, d_so, 32 * 4, s)
	g_sm := f32(4.0 * math.tanh(1.0 / 4.0))
	exp_swiglu := g_sm / (f32(1.0) + f32(math.exp(f64(-g_sm))))
	assert math.abs(h_so[0] - exp_swiglu) < 1e-4

	assert residual_steer_add_f32(pf32(d_sx), pf32(d_sq), unsafe { nil }, pf32(d_so), 1, 32, 5,
		4, 8, f32(2.5), s) == es_ok
	synth_device_to_host(h_so.data, d_so, 32 * 4, s)
	assert math.abs(h_so[0] - f32(3.5)) < 1e-5
	assert math.abs(h_so[1] - f32(1.0)) < 1e-5

	// Histogram top-k (N <= 6144)
	tk_n := i32(128)
	tk_k := i32(4)
	tk_sb := hist_topk_scratch_bytes(1, tk_n, tk_k)
	mut h_sc := []f32{len: int(tk_n)}
	for i in 0 .. int(tk_n) {
		h_sc[i] = f32(i) * 0.1
	}
	h_sc[17] = f32(99.5)
	h_sc[42] = f32(88.25)
	h_sc[7] = f32(77.0)
	h_sc[100] = f32(66.0)
	d_sc := synth_alloc_zero(u64(int(tk_n) * 4))
	d_tv := synth_alloc_zero(u64(int(tk_k) * 4))
	d_ti := synth_alloc_zero(u64(int(tk_k) * 4))
	d_tsb := if tk_sb > 0 { synth_alloc_zero(tk_sb) } else { unsafe { nil } }
	defer {
		free_device(d_sc)
		free_device(d_tv)
		free_device(d_ti)
		if d_tsb != unsafe { nil } {
			free_device(d_tsb)
		}
	}
	synth_h2d(d_sc, h_sc.data, u64(int(tk_n) * 4), s)
	assert hist_topk_f32(pf32(d_sc), pf32(d_tv), pi32(d_ti), d_tsb, tk_sb, 1, tk_n, tk_k, s) == es_ok
	mut h_tv := []f32{len: int(tk_k)}
	mut h_ti := []i32{len: int(tk_k)}
	synth_device_to_host(h_tv.data, d_tv, u64(int(tk_k) * 4), s)
	synth_device_to_host(h_ti.data, d_ti, u64(int(tk_k) * 4), s)
	assert h_ti[0] == 17 && math.abs(h_tv[0] - f32(99.5)) < 1e-4
	assert h_ti[1] == 42 && math.abs(h_tv[1] - f32(88.25)) < 1e-4

	// 5. GDN Neumann Inv64 + Sparse State Snapshot
	mut h_amat := []f32{len: 64 * 64, init: f32(0.0)}
	h_amat[1 * 64 + 0] = f32(0.5)
	h_amat[2 * 64 + 1] = f32(0.25)
	d_am := synth_alloc_zero(64 * 64 * 4)
	d_tm := synth_alloc_zero(64 * 64 * 4)
	defer {
		free_device(d_am)
		free_device(d_tm)
	}
	synth_h2d(d_am, h_amat.data, 64 * 64 * 4, s)
	assert gdn_neumann_inv64_f32(pf32(d_am), pf32(d_tm), 1, 64, s) == es_ok
	mut h_tm := []f32{len: 64 * 64}
	synth_device_to_host(h_tm.data, d_tm, 64 * 64 * 4, s)
	// (I + A)^(-1): T[1,0] = -0.5, T[2,1] = -0.25, T[2,0] = +0.125.
	assert math.abs(h_tm[0] - f32(1.0)) < 1e-5
	assert math.abs(h_tm[1 * 64 + 0] - f32(-0.5)) < 1e-5
	assert math.abs(h_tm[2 * 64 + 0] - f32(0.125)) < 1e-5

	// Sparse snapshot (1 head, seqlen=4, chunk_size=4, snap at t=1)
	d_si := synth_alloc_zero(u64(int(kd * vd) * 4))
	d_or := synth_alloc_zero(4 * 4)
	d_sn := synth_alloc_zero(u64(int(kd * vd) * 4))
	defer {
		free_device(d_si)
		free_device(d_or)
		free_device(d_sn)
	}
	h_or := [i32(0), i32(1), i32(0), i32(0)]
	synth_h2d(d_or, h_or.data, 4 * 4, s)
	assert gdn_sparse_state_snap_f32(pf32(d_si), pf32(d_k), pf32(d_v), pf32(d_gcum), pi32(d_or),
		pf32(d_sn), 1, 1, 4, kd, vd, 4, 1, s) == es_ok
	mut h_sn := []f32{len: int(kd * vd)}
	synth_device_to_host(h_sn.data, d_sn, u64(h_sn.len * 4), s)
	mut sn_nz := 0
	for val in h_sn {
		assert !math.is_nan(f64(val))
		if math.abs(val) > 1e-6 {
			sn_nz++
		}
	}
	assert sn_nz > 0

	// 6. TP Lamport BF16 init + 1-rank allreduce + E4M3x4 -> FP32
	lp_n := i32(32)
	d_pbuf := synth_alloc_zero(u64(2 * int(lp_n) * 2))
	d_pbuf_arr := synth_alloc_zero(8)
	d_lin := synth_alloc_zero(u64(int(lp_n) * 2))
	d_lout := synth_alloc_zero(u64(int(lp_n) * 2))
	defer {
		free_device(d_pbuf)
		free_device(d_pbuf_arr)
		free_device(d_lin)
		free_device(d_lout)
	}
	assert tp_lamport_init_buf_bf16(pu16(d_pbuf), 1, lp_n, s) == es_ok
	mut h_lin := []u16{len: int(lp_n)}
	for i in 0 .. int(lp_n) {
		h_lin[i] = synth_f32_to_bf16(f32(i + 1) * 0.5)
	}
	h_parr := [u64(d_pbuf)]
	synth_h2d(d_lin, h_lin.data, u64(int(lp_n) * 2), s)
	synth_h2d(d_pbuf_arr, h_parr.data, 8, s)
	assert tp_lamport_allreduce_bf16(pu16(d_lin), pu16(d_lout), pu16p(d_pbuf_arr), unsafe { nil },
		unsafe { nil }, 0, 1, lp_n, 0, s) == es_ok
	mut h_lout := []u16{len: int(lp_n)}
	synth_device_to_host(h_lout.data, d_lout, u64(int(lp_n) * 2), s)
	for i in 0 .. int(lp_n) {
		assert math.abs(synth_bf16_to_f32(h_lout[i]) - f32(i + 1) * 0.5) < 1e-2
	}

	// E4M3FN -> FP32 (0x38 == 1.0, 0x40 == 2.0, 0xB8 == -1.0, 0x00 == 0.0)
	h_e4 := [u8(0x38), u8(0x40), u8(0xb8), u8(0x00)]
	d_e4 := synth_alloc_zero(4)
	d_e4o := synth_alloc_zero(16)
	defer {
		free_device(d_e4)
		free_device(d_e4o)
	}
	synth_h2d(d_e4, h_e4.data, 4, s)
	assert e4m3x4_to_f32(pu8(d_e4), pf32(d_e4o), 4, f32(2.0), s) == es_ok
	mut h_e4o := []f32{len: 4}
	synth_device_to_host(h_e4o.data, d_e4o, 16, s)
	assert math.abs(h_e4o[0] - f32(2.0)) < 1e-5
	assert math.abs(h_e4o[1] - f32(4.0)) < 1e-5
	assert math.abs(h_e4o[2] - f32(-2.0)) < 1e-5
	assert h_e4o[3] == f32(0.0)
}

fn test_synth_gemv_and_moe_kernels_gpu() {
	assert is_cuda_enabled() && device_count() > 0
	s := Stream(unsafe { nil })

	// 1. Short-K Sub-Warp BF16 GEMV + Ternary BF16 GEMV
	bsz := i32(2)
	n_out := i32(8)
	n_in := i32(32)
	mut h_w_bf := []u16{len: int(n_out * n_in), init: synth_f32_to_bf16(0.5)}
	mut h_x_bf := []u16{len: int(bsz * n_in), init: synth_f32_to_bf16(1.0)}
	d_wbf := synth_alloc_zero(u64(h_w_bf.len * 2))
	d_xbf := synth_alloc_zero(u64(h_x_bf.len * 2))
	d_out := synth_alloc_zero(u64(int(bsz * n_out) * 4))
	defer {
		free_device(d_wbf)
		free_device(d_xbf)
		free_device(d_out)
	}
	synth_h2d(d_wbf, h_w_bf.data, u64(h_w_bf.len * 2), s)
	synth_h2d(d_xbf, h_x_bf.data, u64(h_x_bf.len * 2), s)
	assert gemv_shortk_subwarp_f32(d_wbf, d_xbf, pf32(d_out), bsz, n_out, n_in, s) == es_ok
	mut h_out := []f32{len: int(bsz * n_out)}
	synth_device_to_host(h_out.data, d_out, u64(h_out.len * 4), s)
	for val in h_out {
		assert math.abs(val - f32(16.0)) < 1e-2
	}

	// Ternary BF16 GEMV: 0x55 = four 01 (+1.0) weights per byte -> sum = 32.0.
	mut h_wt := []u8{len: int(n_out * n_in / 4), init: u8(0x55)}
	d_wt := synth_alloc_zero(u64(h_wt.len))
	defer {
		free_device(d_wt)
	}
	synth_h2d(d_wt, h_wt.data, u64(h_wt.len), s)
	assert gemv_ternary_bf16_f32(pu8(d_wt), unsafe { nil }, d_xbf, pf32(d_out), bsz, n_out, n_in,
		s) == es_ok
	synth_device_to_host(h_out.data, d_out, u64(h_out.len * 4), s)
	for val in h_out {
		assert math.abs(val - f32(32.0)) < 1e-2
	}

	// 2. SoA Q4_0 dp4a GEMV + Padded-SMEM9 Q4_0 Prefill MMQ + SoA Q3 dp4a GEMV
	// Q4_0 nibble 9 => signed (9 - 8) = +1 -> byte 0x99.
	mut h_q4 := []u8{len: int(n_out * n_in / 2), init: u8(0x99)}
	mut h_wd := []u16{len: int(n_out * (n_in / 32)), init: synth_f32_to_f16(1.0)}
	mut h_xq8 := []i8{len: int(bsz * n_in), init: i8(2)}
	mut h_xd := []f32{len: int(bsz * (n_in / 32)), init: f32(0.5)}
	d_q4 := synth_alloc_zero(u64(h_q4.len))
	d_wd := synth_alloc_zero(u64(h_wd.len * 2))
	d_xq8 := synth_alloc_zero(u64(h_xq8.len))
	d_xd := synth_alloc_zero(u64(h_xd.len * 4))
	defer {
		free_device(d_q4)
		free_device(d_wd)
		free_device(d_xq8)
		free_device(d_xd)
	}
	synth_h2d(d_q4, h_q4.data, u64(h_q4.len), s)
	synth_h2d(d_wd, h_wd.data, u64(h_wd.len * 2), s)
	synth_h2d(d_xq8, h_xq8.data, u64(h_xq8.len), s)
	synth_h2d(d_xd, h_xd.data, u64(h_xd.len * 4), s)
	assert gemv_q4_soa_dp4a_f32(pu8(d_q4), d_wd, pi8(d_xq8), pf32(d_xd), pf32(d_out), bsz, n_out,
		n_in, s) == es_ok
	synth_device_to_host(h_out.data, d_out, u64(h_out.len * 4), s)
	// 32 * (+1) * 2 * 0.5 = 32.0.
	for val in h_out {
		assert math.abs(val - f32(32.0)) < 1e-2
	}

	assert mmq_q4_soa_smem9_f32(pu8(d_q4), d_wd, pi8(d_xq8), pf32(d_xd), pf32(d_out), bsz, n_out,
		n_in, s) == es_ok
	synth_device_to_host(h_out.data, d_out, u64(h_out.len * 4), s)
	for val in h_out {
		assert math.abs(val - f32(32.0)) < 1e-2
	}

	// Q3_0: all 0 words -> unsigned 0 -> signed -4 -> 32 * (-4) * 2 * 0.5 = -128.0.
	d_q3 := synth_alloc_zero(u64(int(n_out * (n_in / 32) * 3) * 4))
	defer {
		free_device(d_q3)
	}
	assert gemv_q3_soa_dp4a_f32(pu32(d_q3), d_wd, pi8(d_xq8), pf32(d_xd), pf32(d_out), bsz, n_out,
		n_in, s) == es_ok
	synth_device_to_host(h_out.data, d_out, u64(h_out.len * 4), s)
	for val in h_out {
		assert math.abs(val - f32(-128.0)) < 1e-2
	}

	// 3. MoE bucket sort + LRU heat step + Entropy router + Warp top-8
	num_exp := i32(16)
	h_eids := [i32(3), i32(1), i32(3), i32(7), i32(3), i32(1), i32(2), i32(7)]
	d_eids := synth_alloc_zero(u64(h_eids.len * 4))
	d_se := synth_alloc_zero(u64(int(num_exp) * 4))
	d_scnt := synth_alloc_zero(u64(int(num_exp) * 4))
	d_eoff := synth_alloc_zero(u64(int(num_exp + 1) * 4))
	d_bmax := synth_alloc_zero(4)
	d_nact := synth_alloc_zero(4)
	defer {
		free_device(d_eids)
		free_device(d_se)
		free_device(d_scnt)
		free_device(d_eoff)
		free_device(d_bmax)
		free_device(d_nact)
	}
	synth_h2d(d_eids, h_eids.data, u64(h_eids.len * 4), s)
	assert moe_bucket_sort_experts(pi32(d_eids), pi32(d_se), pi32(d_scnt), pi32(d_eoff),
		pi32(d_bmax), pi32(d_nact), 4, 2, num_exp, s) == es_ok
	mut h_se := []i32{len: int(num_exp)}
	mut h_scnt := []i32{len: int(num_exp)}
	mut h_nact := [i32(0)]
	synth_device_to_host(h_se.data, d_se, u64(h_se.len * 4), s)
	synth_device_to_host(h_scnt.data, d_scnt, u64(h_scnt.len * 4), s)
	synth_device_to_host(h_nact.data, d_nact, 4, s)
	assert h_nact[0] == 4
	assert h_se[0] == 3 && h_scnt[0] == 3

	// LRU heat step
	mut h_ec := []i32{len: int(num_exp), init: i32(0)}
	h_ec[0] = 1
	h_ec[8] = 20
	mut h_rm := []u8{len: int(num_exp), init: u8(0)}
	for i in 0 .. 8 {
		h_rm[i] = 1
	}
	d_ec := synth_alloc_zero(u64(int(num_exp) * 4))
	d_he := synth_alloc_zero(u64(int(num_exp) * 4))
	d_rm := synth_alloc_zero(u64(int(num_exp)))
	d_ls := synth_alloc_zero(u64(int(num_exp) * 4))
	d_ev := synth_alloc_zero(4)
	d_pr := synth_alloc_zero(4)
	d_sg := synth_alloc_zero(4)
	defer {
		free_device(d_ec)
		free_device(d_he)
		free_device(d_rm)
		free_device(d_ls)
		free_device(d_ev)
		free_device(d_pr)
		free_device(d_sg)
	}
	synth_h2d(d_ec, h_ec.data, u64(h_ec.len * 4), s)
	synth_h2d(d_rm, h_rm.data, u64(h_rm.len), s)
	assert moe_lru_heat_step(pi32(d_ec), pf32(d_he), pu8(d_rm), pi32(d_ls), pi32(d_ev),
		pi32(d_pr), pf32(d_sg), num_exp, 64, f32(0.5), f32(0.02), 32, 1, s) == es_ok
	mut h_pr := [i32(-1)]
	synth_device_to_host(h_pr.data, d_pr, 4, s)
	assert h_pr[0] == 8

	// Entropy-matched router + Warp top-8
	mut h_rl := []f32{len: int(num_exp)}
	for i in 0 .. int(num_exp) {
		h_rl[i] = f32(i) * 0.25
	}
	d_rl := synth_alloc_zero(u64(int(num_exp) * 4))
	d_rt := synth_alloc_zero(4)
	d_rk := synth_alloc_zero(4)
	d_rp := synth_alloc_zero(u64(int(num_exp) * 4))
	d_t8i := synth_alloc_zero(8 * 4)
	d_t8w := synth_alloc_zero(8 * 4)
	defer {
		free_device(d_rl)
		free_device(d_rt)
		free_device(d_rk)
		free_device(d_rp)
		free_device(d_t8i)
		free_device(d_t8w)
	}
	synth_h2d(d_rl, h_rl.data, u64(h_rl.len * 4), s)
	assert moe_entropy_temp_route_f32(pf32(d_rl), pf32(d_rt), pf32(d_rk), pf32(d_rp), 1, num_exp,
		f32(4.0), s) == es_ok
	mut h_rk := [f32(0.0)]
	synth_device_to_host(h_rk.data, d_rk, 4, s)
	assert math.abs(h_rk[0] - f32(4.0)) < 0.25

	assert moe_warp_top8_f32(pf32(d_rp), pi32(d_t8i), pf32(d_t8w), 1, num_exp, 1, s) == es_ok
	mut h_t8i := []i32{len: 8}
	mut h_t8w := []f32{len: 8}
	synth_device_to_host(h_t8i.data, d_t8i, 8 * 4, s)
	synth_device_to_host(h_t8w.data, d_t8w, 8 * 4, s)
	assert h_t8i[0] == 15
	mut wsum := f32(0.0)
	for w in h_t8w {
		wsum += w
	}
	assert math.abs(wsum - f32(1.0)) < 1e-4

	// 4. MXFP4 decode, NVFP4 decode16, MXFP8 decode BF16, div_cap_25, lattice16, quant_e2m1
	// Branchless E2M1 quantize + MXFP4 decode + NVFP4 decode16
	mut h_f4 := []f32{len: 32}
	for i in 0 .. 32 {
		h_f4[i] = f32((i % 7) - 3) * 0.5
	}
	d_f4 := synth_alloc_zero(32 * 4)
	d_p4 := synth_alloc_zero(16)
	d_s8 := synth_alloc_zero(1)
	d_d4 := synth_alloc_zero(32 * 4)
	d_n16 := synth_alloc_zero(32 * 2)
	defer {
		free_device(d_f4)
		free_device(d_p4)
		free_device(d_s8)
		free_device(d_d4)
		free_device(d_n16)
	}
	synth_h2d(d_f4, h_f4.data, 32 * 4, s)
	h_s8 := [u8(127)]
	synth_h2d(d_s8, h_s8.data, 1, s)
	assert quant_e2m1_branchless_u8(pf32(d_f4), pu8(d_p4), 32, s) == es_ok
	assert mxfp4_e2m1_e8m0_decode_f32(pu8(d_p4), pu8(d_s8), pf32(d_d4), 1, s) == es_ok
	assert nvfp4_decode16_f16(pu8(d_p4), unsafe { nil }, d_n16, 32, s) == es_ok
	mut h_d4 := []f32{len: 32}
	mut h_n16 := []u16{len: 32}
	synth_device_to_host(h_d4.data, d_d4, 32 * 4, s)
	synth_device_to_host(h_n16.data, d_n16, 32 * 2, s)
	for i in 0 .. 32 {
		assert math.abs(h_d4[i] - h_f4[i]) < 1e-4
		assert math.abs(synth_f16_to_f32(h_n16[i]) - h_f4[i]) < 1e-3
	}

	// MXFP8 decode BF16 (0x38 == 1.0, scale 127 == 1.0)
	mut h_m8 := []u8{len: 32, init: u8(0x38)}
	d_m8 := synth_alloc_zero(32)
	d_m8o := synth_alloc_zero(32 * 2)
	defer {
		free_device(d_m8)
		free_device(d_m8o)
	}
	synth_h2d(d_m8, h_m8.data, 32, s)
	assert mxfp8_decode_bf16(pu8(d_m8), pu8(d_s8), d_m8o, 1, s) == es_ok
	mut h_m8o := []u16{len: 32}
	synth_device_to_host(h_m8o.data, d_m8o, 32 * 2, s)
	for v in h_m8o {
		assert math.abs(synth_bf16_to_f32(v) - f32(1.0)) < 1e-3
	}

	// div_cap_25_f32
	assert div_cap_25_f32(pf32(d_f4), pf32(d_d4), 32, s) == es_ok
	synth_device_to_host(h_d4.data, d_d4, 32 * 4, s)
	for i in 0 .. 32 {
		assert math.f32_bits(h_d4[i]) == math.f32_bits(h_f4[i] / f32(25.0))
	}

	// lattice16_unrank_i8 (16-bit CDF keys across non-origin shells)
	h_ranks := [u64(0x40008000c000f000)]
	d_ranks := synth_alloc_zero(8)
	d_lat := synth_alloc_zero(16)
	defer {
		free_device(d_ranks)
		free_device(d_lat)
	}
	synth_h2d(d_ranks, h_ranks.data, 8, s)
	assert lattice16_unrank_i8(pu64(d_ranks), unsafe { nil }, pi8(d_lat), 1, s) == es_ok
	mut h_lat := []i8{len: 16}
	synth_device_to_host(h_lat.data, d_lat, 16, s)
	mut lat_nz := 0
	for v in h_lat {
		if v != 0 {
			lat_nz++
		}
	}
	assert lat_nz > 0
}
