// Scope: NemoChonk FP8 DSA (KV quant-append, TC indexer top-k, MQA sparse attention),
//   cb=5 4b/6b prefill GEMM, and fused 2-way dense FP16 GEMV GPU verification suite.
// Targets: nc_dsa_attn_mqa_prewarm_scratch, nc_dsa_sparse_attn_fp8, nc_dsa_sparse_attn_batched_dpos_fp8,
//   nc_dsa_kv_quant_append_fp8, nc_dsa_kv_append_batched_dpos_fp8, nc_dsa_indexer_fp8_prewarm_scratch,
//   nc_dsa_indexer_topk_fp8, nc_dsa_indexer_topk_batched_dpos_fp8, nc_gemm_4b6b_prefill_f16, nc_gemv_dense_pair_f16.
// Invariants & Bounds: Real NemoChonk shapes, cudaStreamNonBlocking async-only H2D/D2H, Law 33 NaN poison
//   (verified landed) + trailing canaries, invalid-arg guards, CPU reference parity, 3x bit-exact graph replays.
// Roofline: Memory-bound FP8 KV/indexer/dense-pair decode paths and TC-bound m16n8k16 indexer/GEMM prefill.
module cuda

import math

const nc_fg_canary_u16 = u16(0x5a5a)
const nc_fg_canary_u8 = u8(0x5a)
const nc_fg_canary_i32 = i32(0x5a5a5a5a)
const nc_fg_canary_f32_bits = u32(0x5a5a5a5a)
const nc_fg_poison_f16_val = u16(0x7e00)
const nc_fg_poison_f32_bits = u32(0x7fc00000)
const nc_fg_poison_i32_val = i32(-99999)
const nc_fg_fp8_min_scale = f32(1e-6)
const nc_fg_fp8_inv_max = f32(1.0 / 448.0)

fn nc_fg_det_f32(idx int, seed int, scale f32) f32 {
	return f32(math.sin(f64(idx * seed + 17) * 0.13)) * scale
}

fn nc_fg_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn nc_fg_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut m := mant
		mut e := -14
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03ff
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | 0x7f800000 | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn nc_fg_f32_to_e4m3fn(x f32) u8 {
	u := math.f32_bits(x)
	sign := u8((u >> 24) & 0x80)
	au := u & 0x7fffffff
	if au > 0x7f800000 {
		return sign | 0x7f
	}
	clamped := if au > 0x43e00000 { u32(0x43e00000) } else { au }
	abs_x := math.f32_from_bits(clamped)
	sub_mag := math.f32_bits(abs_x + f32(16384.0)) - 0x46800000
	round_bias := u32(0x7ffff) + ((clamped >> 20) & 1)
	norm_mag := (clamped - 0x3c000000 + round_bias) >> 20
	mag := if clamped < 0x3c800000 { sub_mag } else { norm_mag }
	return sign | u8(mag)
}

fn nc_fg_e4m3fn_to_f32(b u8) f32 {
	sign := u32(b & 0x80) << 24
	exp := u32((b >> 3) & 0x0f)
	man := u32(b & 0x07)
	if exp == 0x0f && man == 0x07 {
		return math.f32_from_bits(0x7fc00000 | sign)
	}
	if exp == 0 {
		if man == 0 {
			return math.f32_from_bits(sign)
		}
		mag := f32(man) * f32(1.0 / 512.0)
		return if sign != 0 { -mag } else { mag }
	}
	return math.f32_from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

fn nc_fg_compute_row_scale(amax f32) f32 {
	if math.is_nan(f64(amax)) || math.is_inf(f64(amax), 0) || amax <= 0.0 {
		return nc_fg_fp8_min_scale
	}
	s := amax * nc_fg_fp8_inv_max
	return if s > nc_fg_fp8_min_scale { s } else { nc_fg_fp8_min_scale }
}

fn nc_fg_quant_row_ref(src_f16 []u16, src_off int, dim int) ([]u8, f32) {
	mut amax := f32(0.0)
	for i in 0 .. dim {
		v := nc_fg_f16_to_f32(src_f16[src_off + i])
		if !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0) {
			av := f32(math.abs(f64(v)))
			if av > amax {
				amax = av
			}
		}
	}
	scale := nc_fg_compute_row_scale(amax)
	inv_s := f32(1.0) / scale
	mut out := []u8{len: dim}
	for i in 0 .. dim {
		v := nc_fg_f16_to_f32(src_f16[src_off + i])
		out[i] = nc_fg_f32_to_e4m3fn(if v == v { v * inv_s } else { f32(0.0) })
	}
	return out, scale
}

fn nc_fg_had128_cpu(mut x []f32, off int) {
	mut h := 1
	for h < 128 {
		for i := 0; i < 128; i += h * 2 {
			for j in 0 .. h {
				a := x[off + i + j]
				b := x[off + i + j + h]
				x[off + i + j] = a + b
				x[off + i + j + h] = a - b
			}
		}
		h <<= 1
	}
	inv_s := f32(1.0 / math.sqrt(128.0))
	for i in 0 .. 128 {
		x[off + i] *= inv_s
	}
}

fn nc_fg_rel_l2_f32(got []f32, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'nc_fg ${label} non-finite at idx=${i}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn nc_fg_h2d_async(dst voidptr, src voidptr, nbytes u64, stream Stream) {
	assert memcpy_async(dst, src, nbytes, cuda_memcpy_host_to_device, stream) == 0
}

fn nc_fg_d2h_async(dst voidptr, src voidptr, nbytes u64, stream Stream) {
	assert memcpy_async(dst, src, nbytes, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn nc_fg_upload_f16_async(vals []u16, stream Stream) !voidptr {
	nbytes := u64(vals.len) * 2
	p := malloc_device(nbytes)!
	nc_fg_h2d_async(p, vals.data, nbytes, stream)
	return p
}

fn nc_fg_upload_ptrs_async(ptrs []voidptr, stream Stream) !&voidptr {
	nbytes := u64(ptrs.len) * u64(sizeof(voidptr))
	p := malloc_device(nbytes)!
	nc_fg_h2d_async(p, ptrs.data, nbytes, stream)
	return unsafe { &voidptr(p) }
}

fn nc_fg_poison_f16(d_buf voidptr, n int, canary_n int, verify_landed bool, stream Stream) {
	mut buf := []u16{len: n + canary_n}
	for i in 0 .. n {
		buf[i] = nc_fg_poison_f16_val
	}
	for i in 0 .. canary_n {
		buf[n + i] = nc_fg_canary_u16
	}
	nc_fg_h2d_async(d_buf, buf.data, u64(buf.len) * 2, stream)
	if verify_landed && n > 0 {
		mut chk := []u16{len: 1}
		nc_fg_d2h_async(chk.data, d_buf, 2, stream)
		assert chk[0] == nc_fg_poison_f16_val, 'nc_fg f16 NaN poison failed to land'
	}
}

fn nc_fg_poison_u8(d_buf voidptr, n int, canary_n int, verify_landed bool, stream Stream) {
	mut buf := []u8{len: n + canary_n}
	for i in 0 .. n {
		buf[i] = u8(0x7f)
	}
	for i in 0 .. canary_n {
		buf[n + i] = nc_fg_canary_u8
	}
	nc_fg_h2d_async(d_buf, buf.data, u64(buf.len), stream)
	if verify_landed && n > 0 {
		mut chk := []u8{len: 1}
		nc_fg_d2h_async(chk.data, d_buf, 1, stream)
		assert chk[0] == u8(0x7f), 'nc_fg u8 FP8-NaN poison failed to land'
	}
}

fn nc_fg_poison_f32(d_buf voidptr, n int, canary_n int, verify_landed bool, stream Stream) {
	mut buf := []u32{len: n + canary_n}
	for i in 0 .. n {
		buf[i] = nc_fg_poison_f32_bits
	}
	for i in 0 .. canary_n {
		buf[n + i] = nc_fg_canary_f32_bits
	}
	nc_fg_h2d_async(d_buf, buf.data, u64(buf.len) * 4, stream)
	if verify_landed && n > 0 {
		mut chk := []u32{len: 1}
		nc_fg_d2h_async(chk.data, d_buf, 4, stream)
		assert chk[0] == nc_fg_poison_f32_bits, 'nc_fg f32 NaN poison failed to land'
	}
}

fn nc_fg_poison_i32(d_buf voidptr, n int, canary_n int, verify_landed bool, stream Stream) {
	mut buf := []i32{len: n + canary_n}
	for i in 0 .. n {
		buf[i] = nc_fg_poison_i32_val
	}
	for i in 0 .. canary_n {
		buf[n + i] = nc_fg_canary_i32
	}
	nc_fg_h2d_async(d_buf, buf.data, u64(buf.len) * 4, stream)
	if verify_landed && n > 0 {
		mut chk := []i32{len: 1}
		nc_fg_d2h_async(chk.data, d_buf, 4, stream)
		assert chk[0] == nc_fg_poison_i32_val, 'nc_fg i32 sentinel poison failed to land'
	}
}

fn nc_fg_check_canary_f16(buf []u16, n int, canary_n int, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == nc_fg_canary_u16, 'nc_fg ${label} f16 canary corrupted at ${i}'
	}
}

fn nc_fg_check_canary_u8(buf []u8, n int, canary_n int, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == nc_fg_canary_u8, 'nc_fg ${label} u8 canary corrupted at ${i}'
	}
}

fn nc_fg_check_canary_f32(buf []f32, n int, canary_n int, label string) {
	for i in 0 .. canary_n {
		assert math.f32_bits(buf[n + i]) == nc_fg_canary_f32_bits, 'nc_fg ${label} f32 canary corrupted at ${i}'
	}
}

fn nc_fg_check_canary_i32(buf []i32, n int, canary_n int, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == nc_fg_canary_i32, 'nc_fg ${label} i32 canary corrupted at ${i}'
	}
}

fn nc_fg_check_fp8_row_parity(
	got_q []u8,
	got_sc []f32,
	src_f16 []u16,
	src_off int,
	dst_row int,
	dim int,
	label string,
) {
	want_q, want_sc := nc_fg_quant_row_ref(src_f16, src_off, dim)
	sc_got := got_sc[dst_row]
	assert !math.is_nan(f64(sc_got)) && !math.is_inf(f64(sc_got), 0), 'nc_fg ${label} non-finite scale row=${dst_row}'
	sc_err := math.abs(f64(sc_got) - f64(want_sc)) / math.max(f64(want_sc), 1e-12)
	assert sc_err < 1e-5, 'nc_fg ${label} scale mismatch row=${dst_row} got=${sc_got} want=${want_sc}'
	mut got_dq := []f32{len: dim}
	mut want_dq := []f32{len: dim}
	for i in 0 .. dim {
		got_dq[i] = nc_fg_e4m3fn_to_f32(got_q[dst_row * dim + i]) * sc_got
		want_dq[i] = nc_fg_e4m3fn_to_f32(want_q[i]) * want_sc
	}
	assert nc_fg_rel_l2_f32(got_dq, want_dq, dim, '${label}_row${dst_row}') < 1e-5
}

fn nc_fg_indexer_score_row_ref(
	q_idx []u16,
	w_idx []u16,
	k_fp8 []u8,
	k_sc []f32,
	row int,
	vlen int,
	h_idx int,
	d_idx int,
) []f32 {
	w_scale := f32(1.0 / math.sqrt(f64(h_idx * d_idx)))
	mut scores := []f32{len: vlen}
	for j in 0 .. vlen {
		ks := k_sc[j]
		k_off := j * d_idx
		mut total := f32(0.0)
		for h in 0 .. h_idx {
			q_off := (row * h_idx + h) * d_idx
			mut dot := f32(0.0)
			for d in 0 .. d_idx {
				dot += nc_fg_f16_to_f32(q_idx[q_off + d]) * nc_fg_e4m3fn_to_f32(k_fp8[k_off + d])
			}
			if dot > 0.0 {
				w := nc_fg_f16_to_f32(w_idx[row * h_idx + h]) * w_scale
				total += w * dot
			}
		}
		scores[j] = total * ks
	}
	return scores
}

fn nc_fg_verify_topk_row(
	got_row []i32,
	got_off int,
	scores []f32,
	vlen int,
	topk int,
	label string,
) {
	if vlen <= topk {
		for i in 0 .. topk {
			want := if i < vlen { i32(i) } else { i32(-1) }
			assert got_row[got_off + i] == want, 'nc_fg ${label} prefix idx=${i} got=${got_row[got_off + i]} want=${want}'
		}
		return
	}
	mut seen := []bool{len: vlen}
	mut min_sel := f32(1e38)
	for i in 0 .. topk {
		idx := int(got_row[got_off + i])
		assert idx >= 0 && idx < vlen, 'nc_fg ${label} out-of-range idx=${idx} vlen=${vlen}'
		assert !seen[idx], 'nc_fg ${label} duplicate idx=${idx}'
		seen[idx] = true
		if scores[idx] < min_sel {
			min_sel = scores[idx]
		}
	}
	// Every unselected token must not strictly beat the minimum selected score beyond FP16/MMA rounding.
	mut max_unsel := f32(-1e38)
	for j in 0 .. vlen {
		if !seen[j] && scores[j] > max_unsel {
			max_unsel = scores[j]
		}
	}
	mut sorted_ref := scores.clone()
	sorted_ref.sort(a > b)
	kth := sorted_ref[topk - 1]
	assert max_unsel <= min_sel + f32(math.max(math.abs(f64(kth)) * 2e-2, 2e-3)), 'nc_fg ${label} topk threshold miss min_sel=${min_sel} max_unsel=${max_unsel} kth=${kth}'
}

fn nc_fg_attn_cpu_row_ref(
	q_f16 []u16,
	q_row int,
	k_fp8 []u8,
	k_sc []f32,
	v_fp8 []u8,
	v_sc []f32,
	idx_topk []i32,
	idx_row int,
	kv_len int,
	q_heads int,
	kv_heads int,
	head_dim int,
	topk int,
	sm_scale f32,
	causal_limit int,
) []f32 {
	mut out := []f32{len: q_heads * head_dim}
	if causal_limit < 0 {
		return out
	}
	end_t := if causal_limit + 1 < kv_len { causal_limit + 1 } else { kv_len }
	use_dense := kv_len <= topk
	tok_n := if use_dense { end_t } else { topk }
	group := q_heads / kv_heads
	for qh in 0 .. q_heads {
		kvh := qh / group
		q_off := (q_row * q_heads + qh) * head_dim
		mut m_val := f64(-1e300)
		mut l_val := f64(0.0)
		mut acc := []f64{len: head_dim}
		for j in 0 .. tok_n {
			t := if use_dense { j } else { int(idx_topk[idx_row * topk + j]) }
			if t < 0 || t >= kv_len || t > causal_limit {
				continue
			}
			sc_off := t * kv_heads + kvh
			kv_base := sc_off * head_dim
			k_s := f64(k_sc[sc_off])
			v_s := f64(v_sc[sc_off])
			mut dot := f64(0.0)
			for d in 0 .. head_dim {
				dot += f64(nc_fg_f16_to_f32(q_f16[q_off + d])) * f64(nc_fg_e4m3fn_to_f32(k_fp8[kv_base + d]))
			}
			score := dot * k_s * f64(sm_scale)
			new_m := if score > m_val { score } else { m_val }
			exp_old := if m_val <= -1e299 { f64(0.0) } else { math.exp(m_val - new_m) }
			exp_new := math.exp(score - new_m)
			l_val = l_val * exp_old + exp_new
			for d in 0 .. head_dim {
				acc[d] = acc[d] * exp_old + exp_new * f64(nc_fg_e4m3fn_to_f32(v_fp8[kv_base + d])) * v_s
			}
			m_val = new_m
		}
		if l_val > 0.0 {
			inv_l := 1.0 / l_val
			for d in 0 .. head_dim {
				out[qh * head_dim + d] = f32(acc[d] * inv_l)
			}
		}
	}
	return out
}

fn test_nc_fp8_prewarm_and_kv_quant_append_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	// Prewarm invalid-arg guards and valid real-shape calls.
	assert nc_dsa_attn_mqa_prewarm_scratch(0, 16, 256, stream) != 0
	assert nc_dsa_attn_mqa_prewarm_scratch(65, 16, 256, stream) != 0
	assert nc_dsa_attn_mqa_prewarm_scratch(8, 16, 64, stream) != 0
	assert nc_dsa_attn_mqa_prewarm_scratch(8, 16, 256, stream) == 0
	assert nc_dsa_attn_mqa_prewarm_scratch(8, 16, 128, stream) == 0

	assert nc_dsa_indexer_fp8_prewarm_scratch(0, stream) != 0
	assert nc_dsa_indexer_fp8_prewarm_scratch(65, stream) != 0
	assert nc_dsa_indexer_fp8_prewarm_scratch(8, stream) == 0

	kv_heads := 1
	head_dim := 256
	idx_dim := 128
	kv_cap := 64
	rows := 16
	canary_n := 16

	mut k_h := []u16{len: rows * kv_heads * head_dim}
	mut v_h := []u16{len: rows * kv_heads * head_dim}
	mut ik_h := []u16{len: rows * idx_dim}
	for i in 0 .. k_h.len {
		k_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 13, 1.5))
		v_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 29, 0.8))
	}
	// Inject a NaN in K row 0 to verify sanitizer maps it cleanly to 0 without poisoning scale.
	k_h[5] = nc_fg_poison_f16_val
	for i in 0 .. ik_h.len {
		ik_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 37, 1.2))
	}

	d_k_in := nc_fg_upload_f16_async(k_h, stream) or { panic(err) }
	d_v_in := nc_fg_upload_f16_async(v_h, stream) or { panic(err) }
	d_ik_in := nc_fg_upload_f16_async(ik_h, stream) or { panic(err) }
	d_k_q := malloc_device(u64(kv_cap * kv_heads * head_dim + canary_n)) or { panic(err) }
	d_v_q := malloc_device(u64(kv_cap * kv_heads * head_dim + canary_n)) or { panic(err) }
	d_ik_q := malloc_device(u64(kv_cap * idx_dim + canary_n)) or { panic(err) }
	d_k_s := malloc_device(u64(kv_cap * kv_heads + canary_n) * 4) or { panic(err) }
	d_v_s := malloc_device(u64(kv_cap * kv_heads + canary_n) * 4) or { panic(err) }
	d_ik_s := malloc_device(u64(kv_cap + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_k_in)
		free_device(d_v_in)
		free_device(d_ik_in)
		free_device(d_k_q)
		free_device(d_v_q)
		free_device(d_ik_q)
		free_device(d_k_s)
		free_device(d_v_s)
		free_device(d_ik_s)
	}

	// Invalid-arg guards on nc_dsa_kv_quant_append_fp8.
	assert unsafe {
		nc_dsa_kv_quant_append_fp8(nil, d_v_in, d_ik_in, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s),
			d_ik_q, &f32(d_ik_s), i32(rows), 0, i32(kv_heads), i32(head_dim), i32(idx_dim),
			i32(kv_cap), stream)
	} != 0
	assert unsafe {
		nc_dsa_kv_quant_append_fp8(d_k_in, d_v_in, d_ik_in, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s),
			d_ik_q, &f32(d_ik_s), i32(rows), i32(kv_cap - rows + 1), i32(kv_heads), i32(head_dim),
			i32(idx_dim), i32(kv_cap), stream)
	} != 0

	nc_fg_poison_u8(d_k_q, kv_cap * kv_heads * head_dim, canary_n, true, stream)
	nc_fg_poison_u8(d_v_q, kv_cap * kv_heads * head_dim, canary_n, false, stream)
	nc_fg_poison_u8(d_ik_q, kv_cap * idx_dim, canary_n, false, stream)
	nc_fg_poison_f32(d_k_s, kv_cap * kv_heads, canary_n, true, stream)
	nc_fg_poison_f32(d_v_s, kv_cap * kv_heads, canary_n, false, stream)
	nc_fg_poison_f32(d_ik_s, kv_cap, canary_n, false, stream)

	dst_pos := 8
	assert unsafe {
		nc_dsa_kv_quant_append_fp8(d_k_in, d_v_in, d_ik_in, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s),
			d_ik_q, &f32(d_ik_s), i32(rows), i32(dst_pos), i32(kv_heads), i32(head_dim),
			i32(idx_dim), i32(kv_cap), stream)
	} == 0

	mut got_kq := []u8{len: kv_cap * kv_heads * head_dim + canary_n}
	mut got_vq := []u8{len: kv_cap * kv_heads * head_dim + canary_n}
	mut got_ikq := []u8{len: kv_cap * idx_dim + canary_n}
	mut got_ks := []f32{len: kv_cap * kv_heads + canary_n}
	mut got_vs := []f32{len: kv_cap * kv_heads + canary_n}
	mut got_iks := []f32{len: kv_cap + canary_n}
	nc_fg_d2h_async(got_kq.data, d_k_q, u64(got_kq.len), stream)
	nc_fg_d2h_async(got_vq.data, d_v_q, u64(got_vq.len), stream)
	nc_fg_d2h_async(got_ikq.data, d_ik_q, u64(got_ikq.len), stream)
	nc_fg_d2h_async(got_ks.data, d_k_s, u64(got_ks.len) * 4, stream)
	nc_fg_d2h_async(got_vs.data, d_v_s, u64(got_vs.len) * 4, stream)
	nc_fg_d2h_async(got_iks.data, d_ik_s, u64(got_iks.len) * 4, stream)
	nc_fg_check_canary_u8(got_kq, kv_cap * kv_heads * head_dim, canary_n, 'kv_append_k')
	nc_fg_check_canary_u8(got_vq, kv_cap * kv_heads * head_dim, canary_n, 'kv_append_v')
	nc_fg_check_canary_u8(got_ikq, kv_cap * idx_dim, canary_n, 'kv_append_ik')
	nc_fg_check_canary_f32(got_ks, kv_cap * kv_heads, canary_n, 'kv_append_ks')
	nc_fg_check_canary_f32(got_vs, kv_cap * kv_heads, canary_n, 'kv_append_vs')
	nc_fg_check_canary_f32(got_iks, kv_cap, canary_n, 'kv_append_iks')
	for r in 0 .. rows {
		nc_fg_check_fp8_row_parity(got_kq, got_ks, k_h, r * head_dim, dst_pos + r, head_dim, 'k_quant')
		nc_fg_check_fp8_row_parity(got_vq, got_vs, v_h, r * head_dim, dst_pos + r, head_dim, 'v_quant')
		nc_fg_check_fp8_row_parity(got_ikq, got_iks, ik_h, r * idx_dim, dst_pos + r, idx_dim, 'ik_quant')
	}

	// Optional idx_k omitted path (has_idx == 0).
	assert unsafe {
		nc_dsa_kv_quant_append_fp8(d_k_in, d_v_in, nil, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s),
			nil, &f32(nil), 1, 0, i32(kv_heads), i32(head_dim), 0, i32(kv_cap), stream)
	} == 0
	assert stream_synchronize(stream) == 0

	// Batched dpos append: 2 slots, 3 batch rows (including negative slot skip).
	batch := 3
	d_k_q2 := malloc_device(u64(kv_cap * kv_heads * head_dim + canary_n)) or { panic(err) }
	d_v_q2 := malloc_device(u64(kv_cap * kv_heads * head_dim + canary_n)) or { panic(err) }
	d_ik_q2 := malloc_device(u64(kv_cap * idx_dim + canary_n)) or { panic(err) }
	d_k_s2 := malloc_device(u64(kv_cap * kv_heads + canary_n) * 4) or { panic(err) }
	d_v_s2 := malloc_device(u64(kv_cap * kv_heads + canary_n) * 4) or { panic(err) }
	d_ik_s2 := malloc_device(u64(kv_cap + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_k_q2)
		free_device(d_v_q2)
		free_device(d_ik_q2)
		free_device(d_k_s2)
		free_device(d_v_s2)
		free_device(d_ik_s2)
	}
	h_k_ptrs := [d_k_q, d_k_q2]
	h_ks_ptrs := [d_k_s, d_k_s2]
	h_v_ptrs := [d_v_q, d_v_q2]
	h_vs_ptrs := [d_v_s, d_v_s2]
	h_ik_ptrs := [d_ik_q, d_ik_q2]
	h_iks_ptrs := [d_ik_s, d_ik_s2]
	d_k_ptrs := nc_fg_upload_ptrs_async(h_k_ptrs, stream) or { panic(err) }
	d_ks_ptrs := nc_fg_upload_ptrs_async(h_ks_ptrs, stream) or { panic(err) }
	d_v_ptrs := nc_fg_upload_ptrs_async(h_v_ptrs, stream) or { panic(err) }
	d_vs_ptrs := nc_fg_upload_ptrs_async(h_vs_ptrs, stream) or { panic(err) }
	d_ik_ptrs := nc_fg_upload_ptrs_async(h_ik_ptrs, stream) or { panic(err) }
	d_iks_ptrs := nc_fg_upload_ptrs_async(h_iks_ptrs, stream) or { panic(err) }
	h_slots := [i32(1), i32(0), i32(-1)]
	h_pos := [i32(3), i32(63), i32(10)]
	d_slots := malloc_device(u64(batch) * 4) or { panic(err) }
	d_pos := malloc_device(u64(batch) * 4) or { panic(err) }
	defer {
		free_device(d_k_ptrs)
		free_device(d_ks_ptrs)
		free_device(d_v_ptrs)
		free_device(d_vs_ptrs)
		free_device(d_ik_ptrs)
		free_device(d_iks_ptrs)
		free_device(d_slots)
		free_device(d_pos)
	}
	nc_fg_h2d_async(d_slots, h_slots.data, u64(batch) * 4, stream)
	nc_fg_h2d_async(d_pos, h_pos.data, u64(batch) * 4, stream)

	assert unsafe {
		nc_dsa_kv_append_batched_dpos_fp8(d_k_in, d_v_in, d_ik_in, d_k_ptrs, d_ks_ptrs, d_v_ptrs,
			d_vs_ptrs, d_ik_ptrs, d_iks_ptrs, &i32(d_slots), &i32(d_pos), 0, i32(kv_heads),
			i32(head_dim), i32(idx_dim), i32(kv_cap), stream)
	} != 0

	nc_fg_poison_u8(d_k_q2, kv_cap * kv_heads * head_dim, canary_n, false, stream)
	nc_fg_poison_u8(d_v_q2, kv_cap * kv_heads * head_dim, canary_n, false, stream)
	nc_fg_poison_u8(d_ik_q2, kv_cap * idx_dim, canary_n, false, stream)
	nc_fg_poison_f32(d_k_s2, kv_cap * kv_heads, canary_n, false, stream)
	nc_fg_poison_f32(d_v_s2, kv_cap * kv_heads, canary_n, false, stream)
	nc_fg_poison_f32(d_ik_s2, kv_cap, canary_n, false, stream)

	assert stream_begin_capture(stream) == 0
	assert unsafe {
		nc_dsa_kv_append_batched_dpos_fp8(d_k_in, d_v_in, d_ik_in, d_k_ptrs, d_ks_ptrs, d_v_ptrs,
			d_vs_ptrs, d_ik_ptrs, d_iks_ptrs, &i32(d_slots), &i32(d_pos), i32(batch),
			i32(kv_heads), i32(head_dim), i32(idx_dim), i32(kv_cap), stream)
	} == 0
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}
	mut ref_q2 := []u8{}
	mut ref_s2 := []f32{}
	for rep in 0 .. 3 {
		nc_fg_poison_u8(d_k_q2, kv_cap * kv_heads * head_dim, canary_n, false, stream)
		nc_fg_poison_f32(d_k_s2, kv_cap * kv_heads, canary_n, false, stream)
		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0
		mut cur_q2 := []u8{len: kv_cap * kv_heads * head_dim + canary_n}
		mut cur_s2 := []f32{len: kv_cap * kv_heads + canary_n}
		nc_fg_d2h_async(cur_q2.data, d_k_q2, u64(cur_q2.len), stream)
		nc_fg_d2h_async(cur_s2.data, d_k_s2, u64(cur_s2.len) * 4, stream)
		nc_fg_check_canary_u8(cur_q2, kv_cap * kv_heads * head_dim, canary_n, 'dpos_k_rep${rep}')
		nc_fg_check_canary_f32(cur_s2, kv_cap * kv_heads, canary_n, 'dpos_ks_rep${rep}')
		if rep == 0 {
			nc_fg_check_fp8_row_parity(cur_q2, cur_s2, k_h, 0, 3, head_dim, 'dpos_k_slot1')
			ref_q2 = cur_q2.clone()
			ref_s2 = cur_s2.clone()
		} else {
			assert cur_q2 == ref_q2, 'nc_fg dpos kv append q replay mismatch rep=${rep}'
			for i in 0 .. cur_s2.len {
				assert math.f32_bits(cur_s2[i]) == math.f32_bits(ref_s2[i]), 'nc_fg dpos kv append scale replay mismatch'
			}
		}
	}
	nc_fg_d2h_async(got_kq.data, d_k_q, u64(got_kq.len), stream)
	nc_fg_d2h_async(got_ks.data, d_k_s, u64(got_ks.len) * 4, stream)
	nc_fg_check_fp8_row_parity(got_kq, got_ks, k_h, 1 * head_dim, 63, head_dim, 'dpos_k_slot0')
}

fn test_nc_fp8_indexer_topk_and_dpos_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	h_idx := 4
	d_idx := 128
	topk := 2048
	kv_len := 2112
	num_q := 18
	canary_n := 16

	mut k_in_h := []u16{len: kv_len * d_idx}
	mut q_h := []u16{len: num_q * h_idx * d_idx}
	mut w_h := []u16{len: num_q * h_idx}
	mut dummy_kv := []u16{len: kv_len * 256}
	for i in 0 .. k_in_h.len {
		k_in_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 19, 1.0))
	}
	for i in 0 .. q_h.len {
		q_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 23, 0.9))
	}
	for i in 0 .. w_h.len {
		w_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 41, 0.7) + f32(0.8))
	}

	d_dummy_kv := nc_fg_upload_f16_async(dummy_kv, stream) or { panic(err) }
	d_ik_in := nc_fg_upload_f16_async(k_in_h, stream) or { panic(err) }
	d_q := nc_fg_upload_f16_async(q_h, stream) or { panic(err) }
	d_w := nc_fg_upload_f16_async(w_h, stream) or { panic(err) }
	d_dk_q := malloc_device(u64(kv_len * 256)) or { panic(err) }
	d_dv_q := malloc_device(u64(kv_len * 256)) or { panic(err) }
	d_dk_s := malloc_device(u64(kv_len) * 4) or { panic(err) }
	d_dv_s := malloc_device(u64(kv_len) * 4) or { panic(err) }
	d_ik_q := malloc_device(u64(kv_len * d_idx)) or { panic(err) }
	d_ik_s := malloc_device(u64(kv_len) * 4) or { panic(err) }
	d_out := malloc_device(u64(num_q * topk + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_dummy_kv)
		free_device(d_ik_in)
		free_device(d_q)
		free_device(d_w)
		free_device(d_dk_q)
		free_device(d_dv_q)
		free_device(d_dk_s)
		free_device(d_dv_s)
		free_device(d_ik_q)
		free_device(d_ik_s)
		free_device(d_out)
	}
	assert unsafe {
		nc_dsa_kv_quant_append_fp8(d_dummy_kv, d_dummy_kv, d_ik_in, d_dk_q, &f32(d_dk_s), d_dv_q,
			&f32(d_dv_s), d_ik_q, &f32(d_ik_s), i32(kv_len), 0, 1, 256, i32(d_idx), i32(kv_len),
			stream)
	} == 0
	mut h_ik_q := []u8{len: kv_len * d_idx}
	mut h_ik_s := []f32{len: kv_len}
	nc_fg_d2h_async(h_ik_q.data, d_ik_q, u64(h_ik_q.len), stream)
	nc_fg_d2h_async(h_ik_s.data, d_ik_s, u64(h_ik_s.len) * 4, stream)

	// Invalid-arg guards.
	assert unsafe {
		nc_dsa_indexer_topk_fp8(d_q, d_ik_q, &f32(d_ik_s), d_w, &i32(d_out), i32(num_q),
			i32(kv_len), 2047, 17, i32(d_idx), i32(topk), stream)
	} != 0
	assert unsafe {
		nc_dsa_indexer_topk_fp8(d_q, d_ik_q, &f32(d_ik_s), d_w, &i32(d_out), 0, i32(kv_len), 2047,
			i32(h_idx), i32(d_idx), i32(topk), stream)
	} != 0
	assert unsafe {
		nc_dsa_indexer_topk_fp8(d_q, d_ik_q, &f32(d_ik_s), d_w, &i32(d_out), i32(num_q),
			i32(kv_len), 2047, i32(h_idx), i32(d_idx), 2049, stream)
	} != 0

	// 1. TC path (rows_hi = 17 >= 16) + 1 causal prefix row (r=0, vlen=2048).
	nc_fg_poison_i32(d_out, num_q * topk, canary_n, true, stream)
	q_off := 2047
	assert unsafe {
		nc_dsa_indexer_topk_fp8(d_q, d_ik_q, &f32(d_ik_s), d_w, &i32(d_out), i32(num_q),
			i32(kv_len), i32(q_off), i32(h_idx), i32(d_idx), i32(topk), stream)
	} == 0
	mut got_tc := []i32{len: num_q * topk + canary_n}
	nc_fg_d2h_async(got_tc.data, d_out, u64(got_tc.len) * 4, stream)
	nc_fg_check_canary_i32(got_tc, num_q * topk, canary_n, 'idx_topk_tc')
	for r in [0, 1, 17] {
		vlen := if q_off + r + 1 < kv_len { q_off + r + 1 } else { kv_len }
		sc := nc_fg_indexer_score_row_ref(q_h, w_h, h_ik_q, h_ik_s, r, vlen, h_idx, d_idx)
		nc_fg_verify_topk_row(got_tc, r * topk, sc, vlen, topk, 'idx_topk_tc_r${r}')
	}

	// 2. Vector scoring path (rows_hi = 4 < 16).
	nc_fg_poison_i32(d_out, 4 * topk, canary_n, false, stream)
	q_off_v := 2060
	assert unsafe {
		nc_dsa_indexer_topk_fp8(d_q, d_ik_q, &f32(d_ik_s), d_w, &i32(d_out), 4, i32(kv_len),
			i32(q_off_v), i32(h_idx), i32(d_idx), i32(topk), stream)
	} == 0
	mut got_vec := []i32{len: 4 * topk + canary_n}
	nc_fg_d2h_async(got_vec.data, d_out, u64(got_vec.len) * 4, stream)
	nc_fg_check_canary_i32(got_vec, 4 * topk, canary_n, 'idx_topk_vec')
	for r in [0, 3] {
		vlen := if q_off_v + r + 1 < kv_len { q_off_v + r + 1 } else { kv_len }
		sc := nc_fg_indexer_score_row_ref(q_h, w_h, h_ik_q, h_ik_s, r, vlen, h_idx, d_idx)
		nc_fg_verify_topk_row(got_vec, r * topk, sc, vlen, topk, 'idx_topk_vec_r${r}')
	}

	// 3. Batched dpos top-k (3 batch rows: >topk, <=topk, and pos=-1) + 3x CUDA graph replay.
	batch := 3
	h_kp := [d_ik_q, d_ik_q, d_ik_q]
	h_sp := [d_ik_s, d_ik_s, d_ik_s]
	d_kp := nc_fg_upload_ptrs_async(h_kp, stream) or { panic(err) }
	d_sp := nc_fg_upload_ptrs_async(h_sp, stream) or { panic(err) }
	h_slots := [i32(0), i32(1), i32(2)]
	h_pos := [i32(2090), i32(31), i32(-1)]
	d_slots := malloc_device(u64(batch) * 4) or { panic(err) }
	d_pos := malloc_device(u64(batch) * 4) or { panic(err) }
	defer {
		free_device(d_kp)
		free_device(d_sp)
		free_device(d_slots)
		free_device(d_pos)
	}
	nc_fg_h2d_async(d_slots, h_slots.data, u64(batch) * 4, stream)
	nc_fg_h2d_async(d_pos, h_pos.data, u64(batch) * 4, stream)

	assert unsafe {
		nc_dsa_indexer_topk_batched_dpos_fp8(d_q, d_kp, d_sp, d_w, &i32(d_out), &i32(d_slots),
			&i32(d_pos), 0, i32(h_idx), i32(d_idx), i32(topk), stream)
	} != 0

	assert stream_begin_capture(stream) == 0
	assert unsafe {
		nc_dsa_indexer_topk_batched_dpos_fp8(d_q, d_kp, d_sp, d_w, &i32(d_out), &i32(d_slots),
			&i32(d_pos), i32(batch), i32(h_idx), i32(d_idx), i32(topk), stream)
	} == 0
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}
	mut ref_dpos := []i32{}
	for rep in 0 .. 3 {
		nc_fg_poison_i32(d_out, batch * topk, canary_n, false, stream)
		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0
		mut cur := []i32{len: batch * topk + canary_n}
		nc_fg_d2h_async(cur.data, d_out, u64(cur.len) * 4, stream)
		nc_fg_check_canary_i32(cur, batch * topk, canary_n, 'idx_dpos_rep${rep}')
		if rep == 0 {
			sc0 := nc_fg_indexer_score_row_ref(q_h, w_h, h_ik_q, h_ik_s, 0, 2091, h_idx, d_idx)
			nc_fg_verify_topk_row(cur, 0, sc0, 2091, topk, 'idx_dpos_b0')
			nc_fg_verify_topk_row(cur, topk, []f32{}, 32, topk, 'idx_dpos_b1_prefix')
			for i in 0 .. topk {
				assert cur[2 * topk + i] == -1, 'nc_fg idx_dpos_b2 expected -1 at ${i}'
			}
			ref_dpos = cur.clone()
		} else {
			assert cur == ref_dpos, 'nc_fg idx_dpos replay mismatch rep=${rep}'
		}
	}
}

fn test_nc_fp8_sparse_attn_and_dpos_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	q_heads := 16
	kv_heads := 1
	head_dim := 256
	topk := 2048
	kv_len := 2112
	rows := 2
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	canary_n := 16

	mut k_in_h := []u16{len: kv_len * kv_heads * head_dim}
	mut v_in_h := []u16{len: kv_len * kv_heads * head_dim}
	mut q_h := []u16{len: rows * q_heads * head_dim}
	for i in 0 .. k_in_h.len {
		k_in_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 11, 0.7))
		v_in_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 17, 0.6))
	}
	for i in 0 .. q_h.len {
		q_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 31, 0.8))
	}
	mut h_idx := []i32{len: 3 * topk}
	for r in 0 .. 3 {
		for j in 0 .. topk {
			h_idx[r * topk + j] = i32((j + r * 37) % kv_len)
		}
	}

	d_k_in := nc_fg_upload_f16_async(k_in_h, stream) or { panic(err) }
	d_v_in := nc_fg_upload_f16_async(v_in_h, stream) or { panic(err) }
	d_q := nc_fg_upload_f16_async(q_h, stream) or { panic(err) }
	d_k_q := malloc_device(u64(kv_len * kv_heads * head_dim)) or { panic(err) }
	d_v_q := malloc_device(u64(kv_len * kv_heads * head_dim)) or { panic(err) }
	d_k_s := malloc_device(u64(kv_len * kv_heads) * 4) or { panic(err) }
	d_v_s := malloc_device(u64(kv_len * kv_heads) * 4) or { panic(err) }
	d_idx := malloc_device(u64(h_idx.len) * 4) or { panic(err) }
	d_out := malloc_device(u64(3 * q_heads * head_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_k_in)
		free_device(d_v_in)
		free_device(d_q)
		free_device(d_k_q)
		free_device(d_v_q)
		free_device(d_k_s)
		free_device(d_v_s)
		free_device(d_idx)
		free_device(d_out)
	}
	nc_fg_h2d_async(d_idx, h_idx.data, u64(h_idx.len) * 4, stream)
	assert unsafe {
		nc_dsa_kv_quant_append_fp8(d_k_in, d_v_in, nil, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s),
			nil, &f32(nil), i32(kv_len), 0, i32(kv_heads), i32(head_dim), 0, i32(kv_len), stream)
	} == 0
	mut h_kq := []u8{len: kv_len * kv_heads * head_dim}
	mut h_vq := []u8{len: kv_len * kv_heads * head_dim}
	mut h_ks := []f32{len: kv_len * kv_heads}
	mut h_vs := []f32{len: kv_len * kv_heads}
	nc_fg_d2h_async(h_kq.data, d_k_q, u64(h_kq.len), stream)
	nc_fg_d2h_async(h_vq.data, d_v_q, u64(h_vq.len), stream)
	nc_fg_d2h_async(h_ks.data, d_k_s, u64(h_ks.len) * 4, stream)
	nc_fg_d2h_async(h_vs.data, d_v_s, u64(h_vs.len) * 4, stream)

	// Invalid-arg guards.
	assert unsafe {
		nc_dsa_sparse_attn_fp8(d_q, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s), &i32(nil), d_out, 1,
			i32(kv_len), i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, 2111,
			stream)
	} != 0
	assert unsafe {
		nc_dsa_sparse_attn_fp8(d_q, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s), &i32(d_idx), d_out, 0,
			i32(kv_len), i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, 2111,
			stream)
	} != 0

	// 1. Sparse top-k path (kv_len=2112 > topk=2048).
	nc_fg_poison_f16(d_out, rows * q_heads * head_dim, canary_n, true, stream)
	q_off := 2110
	assert unsafe {
		nc_dsa_sparse_attn_fp8(d_q, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s), &i32(d_idx), d_out,
			i32(rows), i32(kv_len), i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk),
			sm_scale, i32(q_off), stream)
	} == 0
	mut got_out := []u16{len: rows * q_heads * head_dim + canary_n}
	nc_fg_d2h_async(got_out.data, d_out, u64(got_out.len) * 2, stream)
	nc_fg_check_canary_f16(got_out, rows * q_heads * head_dim, canary_n, 'attn_fp8_sparse')
	for r in 0 .. rows {
		want := nc_fg_attn_cpu_row_ref(q_h, r, h_kq, h_ks, h_vq, h_vs, h_idx, r, kv_len, q_heads,
			kv_heads, head_dim, topk, sm_scale, q_off + r)
		mut got_f := []f32{len: q_heads * head_dim}
		for i in 0 .. got_f.len {
			got_f[i] = nc_fg_f16_to_f32(got_out[r * q_heads * head_dim + i])
		}
		assert nc_fg_rel_l2_f32(got_f, want, got_f.len, 'attn_fp8_sparse_r${r}') < 5e-3
	}

	// 2. Dense prefix path (kv_len=64 <= topk=2048, idx_topk=nil).
	nc_fg_poison_f16(d_out, q_heads * head_dim, canary_n, false, stream)
	assert unsafe {
		nc_dsa_sparse_attn_fp8(d_q, d_k_q, &f32(d_k_s), d_v_q, &f32(d_v_s), &i32(nil), d_out, 1, 64,
			i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, 63, stream)
	} == 0
	mut got_den := []u16{len: q_heads * head_dim + canary_n}
	nc_fg_d2h_async(got_den.data, d_out, u64(got_den.len) * 2, stream)
	nc_fg_check_canary_f16(got_den, q_heads * head_dim, canary_n, 'attn_fp8_dense')
	want_d := nc_fg_attn_cpu_row_ref(q_h, 0, h_kq, h_ks, h_vq, h_vs, h_idx, 0, 64, q_heads,
		kv_heads, head_dim, topk, sm_scale, 63)
	mut got_df := []f32{len: q_heads * head_dim}
	for i in 0 .. got_df.len {
		got_df[i] = nc_fg_f16_to_f32(got_den[i])
	}
	assert nc_fg_rel_l2_f32(got_df, want_d, got_df.len, 'attn_fp8_dense') < 5e-3

	// 3. Batched dpos sparse attn (pos=2111 > topk, pos=31 < topk, pos=-1) + 3x graph replay.
	batch := 3
	mut q3_h := []u16{len: batch * q_heads * head_dim}
	for i in 0 .. q3_h.len {
		q3_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 43, 0.8))
	}
	d_q3 := nc_fg_upload_f16_async(q3_h, stream) or { panic(err) }
	h_kp := [d_k_q, d_k_q]
	h_ksp := [d_k_s, d_k_s]
	h_vp := [d_v_q, d_v_q]
	h_vsp := [d_v_s, d_v_s]
	d_kp := nc_fg_upload_ptrs_async(h_kp, stream) or { panic(err) }
	d_ksp := nc_fg_upload_ptrs_async(h_ksp, stream) or { panic(err) }
	d_vp := nc_fg_upload_ptrs_async(h_vp, stream) or { panic(err) }
	d_vsp := nc_fg_upload_ptrs_async(h_vsp, stream) or { panic(err) }
	h_slots := [i32(0), i32(1), i32(0)]
	h_pos := [i32(2111), i32(31), i32(-1)]
	d_slots := malloc_device(u64(batch) * 4) or { panic(err) }
	d_pos := malloc_device(u64(batch) * 4) or { panic(err) }
	defer {
		free_device(d_q3)
		free_device(d_kp)
		free_device(d_ksp)
		free_device(d_vp)
		free_device(d_vsp)
		free_device(d_slots)
		free_device(d_pos)
	}
	nc_fg_h2d_async(d_slots, h_slots.data, u64(batch) * 4, stream)
	nc_fg_h2d_async(d_pos, h_pos.data, u64(batch) * 4, stream)

	assert unsafe {
		nc_dsa_sparse_attn_batched_dpos_fp8(d_q3, d_kp, d_ksp, d_vp, d_vsp, &i32(d_idx), d_out,
			&i32(d_slots), &i32(d_pos), 0, i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk),
			sm_scale, stream)
	} != 0

	assert stream_begin_capture(stream) == 0
	assert unsafe {
		nc_dsa_sparse_attn_batched_dpos_fp8(d_q3, d_kp, d_ksp, d_vp, d_vsp, &i32(d_idx), d_out,
			&i32(d_slots), &i32(d_pos), i32(batch), i32(q_heads), i32(kv_heads), i32(head_dim),
			i32(topk), sm_scale, stream)
	} == 0
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}
	mut ref_b := []u16{}
	for rep in 0 .. 3 {
		nc_fg_poison_f16(d_out, batch * q_heads * head_dim, canary_n, false, stream)
		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0
		mut cur := []u16{len: batch * q_heads * head_dim + canary_n}
		nc_fg_d2h_async(cur.data, d_out, u64(cur.len) * 2, stream)
		nc_fg_check_canary_f16(cur, batch * q_heads * head_dim, canary_n, 'attn_dpos_rep${rep}')
		if rep == 0 {
			for b in 0 .. batch {
				pl := int(h_pos[b])
				eff_kv := if pl >= 0 && pl + 1 <= topk { pl + 1 } else { kv_len }
				want_b := nc_fg_attn_cpu_row_ref(q3_h, b, h_kq, h_ks, h_vq, h_vs, h_idx, b, eff_kv,
					q_heads, kv_heads, head_dim, topk, sm_scale, pl)
				mut got_bf := []f32{len: q_heads * head_dim}
				for i in 0 .. got_bf.len {
					got_bf[i] = nc_fg_f16_to_f32(cur[b * q_heads * head_dim + i])
				}
				assert nc_fg_rel_l2_f32(got_bf, want_b, got_bf.len, 'attn_dpos_b${b}') < 5e-3
			}
			ref_b = cur.clone()
		} else {
			assert cur == ref_b, 'nc_fg attn_dpos replay mismatch rep=${rep}'
		}
	}
}

fn test_nc_gemm_4b6b_prefill_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k_dim := 256
	n_dim := 128
	max_rows := 64
	ktiles := k_dim >> 4
	ntiles := n_dim >> 4
	canary_n := 16

	mut rng := u32(0x2b3c4d5e)
	mut t4 := []u32{len: ktiles * ntiles * 32}
	for i in 0 .. t4.len {
		rng = rng * u32(1664525) + u32(1013904223)
		t4[i] = rng
	}
	mut t6 := []u32{len: ktiles * ntiles * 48}
	for i in 0 .. t6.len {
		rng = rng * u32(1664525) + u32(1013904223)
		t6[i] = rng
	}
	mut x_h := []u16{len: max_rows * k_dim}
	for i in 0 .. x_h.len {
		x_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 17, 0.35))
	}
	mut suh_h := []u16{len: k_dim}
	mut suh_f := []f32{len: k_dim}
	for i in 0 .. k_dim {
		s := if ((i * 3 + 1) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
		suh_h[i] = nc_fg_f32_to_f16(s)
		suh_f[i] = s
	}
	mut svh_h := []u16{len: n_dim}
	for i in 0 .. n_dim {
		svh_h[i] = nc_fg_f32_to_f16(if ((i * 5 + 2) & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	mut x_pre_h := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		mut xh := []f32{len: k_dim}
		for k in 0 .. k_dim {
			xh[k] = nc_fg_f16_to_f32(x_h[r * k_dim + k]) * suh_f[k]
		}
		for kb := 0; kb < k_dim; kb += 128 {
			nc_fg_had128_cpu(mut xh, kb)
		}
		for k in 0 .. k_dim {
			x_pre_h[r * k_dim + k] = nc_fg_f32_to_f16(xh[k])
		}
	}

	d_x := nc_fg_upload_f16_async(x_h, stream) or { panic(err) }
	d_x_pre := nc_fg_upload_f16_async(x_pre_h, stream) or { panic(err) }
	d_t4 := malloc_device(u64(t4.len) * 4) or { panic(err) }
	d_t6 := malloc_device(u64(t6.len) * 4) or { panic(err) }
	d_suh := nc_fg_upload_f16_async(suh_h, stream) or { panic(err) }
	d_svh := nc_fg_upload_f16_async(svh_h, stream) or { panic(err) }
	d_wx := malloc_device(u64(max_rows * k_dim + canary_n) * 2) or { panic(err) }
	d_y := malloc_device(u64(max_rows * n_dim + canary_n) * 2) or { panic(err) }
	d_y_ref := malloc_device(u64(max_rows * n_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_x_pre)
		free_device(d_t4)
		free_device(d_t6)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_wx)
		free_device(d_y)
		free_device(d_y_ref)
	}
	nc_fg_h2d_async(d_t4, t4.data, u64(t4.len) * 4, stream)
	nc_fg_h2d_async(d_t6, t6.data, u64(t6.len) * 4, stream)

	// Invalid-arg guards & rows=0 no-op.
	assert nc_gemm_4b6b_prefill_f16(d_x, d_t4, d_suh, d_svh, d_wx, d_y, -1, i32(k_dim),
		i32(n_dim), 4, stream) != 0
	assert nc_gemm_4b6b_prefill_f16(d_x, d_t4, d_suh, d_svh, d_wx, d_y, 17, 100, i32(n_dim), 4,
		stream) != 0
	assert nc_gemm_4b6b_prefill_f16(d_x, d_t4, d_suh, d_svh, d_wx, d_y, 17, i32(k_dim), i32(n_dim),
		5, stream) != 0
	assert nc_gemm_4b6b_prefill_f16(d_x, d_t4, d_suh, d_svh, unsafe { nil }, d_y, 17, i32(k_dim),
		i32(n_dim), 4, stream) != 0
	assert nc_gemm_4b6b_prefill_f16(d_x, d_t4, d_suh, d_svh, d_wx, d_y, 0, i32(k_dim), i32(n_dim),
		4, stream) == 0

	for bpw in [4, 6] {
		d_t := if bpw == 4 { d_t4 } else { d_t6 }
		for rows in [17, 64] {
			nc_fg_poison_f16(d_y_ref, rows * n_dim, canary_n, false, stream)
			for r in 0 .. rows {
				xr := unsafe { voidptr(&u8(d_x) + u64(r * k_dim) * 2) }
				yr := unsafe { voidptr(&u8(d_y_ref) + u64(r * n_dim) * 2) }
				assert nc_gemv_exl3_mul24_decode_f16(xr, d_t, d_suh, d_svh, yr, i32(k_dim),
					i32(n_dim), i32(bpw), stream) == 0
			}
			nc_fg_poison_f16(d_wx, rows * k_dim, canary_n, false, stream)
			nc_fg_poison_f16(d_y, rows * n_dim, canary_n, true, stream)
			assert nc_gemm_4b6b_prefill_f16(d_x, d_t, d_suh, d_svh, d_wx, d_y, i32(rows),
				i32(k_dim), i32(n_dim), i32(bpw), stream) == 0

			mut got_wx := []u16{len: rows * k_dim + canary_n}
			mut got_y := []u16{len: rows * n_dim + canary_n}
			mut ref_y := []u16{len: rows * n_dim + canary_n}
			nc_fg_d2h_async(got_wx.data, d_wx, u64(got_wx.len) * 2, stream)
			nc_fg_d2h_async(got_y.data, d_y, u64(got_y.len) * 2, stream)
			nc_fg_d2h_async(ref_y.data, d_y_ref, u64(ref_y.len) * 2, stream)
			nc_fg_check_canary_f16(got_wx, rows * k_dim, canary_n, 'gemm_b${bpw}_r${rows}_wx')
			nc_fg_check_canary_f16(got_y, rows * n_dim, canary_n, 'gemm_b${bpw}_r${rows}')
			nc_fg_check_canary_f16(ref_y, rows * n_dim, canary_n, 'gemm_b${bpw}_r${rows}_ref')

			mut got_f := []f32{len: rows * n_dim}
			mut ref_f := []f32{len: rows * n_dim}
			for i in 0 .. got_f.len {
				got_f[i] = nc_fg_f16_to_f32(got_y[i])
				ref_f[i] = nc_fg_f16_to_f32(ref_y[i])
			}
			assert nc_fg_rel_l2_f32(got_f, ref_f, got_f.len, 'gemm_b${bpw}_r${rows}') < 5e-3

			// Pre-FWHT mode (suh == nil, work_x == nil).
			if rows == 17 {
				nc_fg_poison_f16(d_y, rows * n_dim, canary_n, false, stream)
				assert nc_gemm_4b6b_prefill_f16(d_x_pre, d_t, unsafe { nil }, d_svh,
					unsafe { nil }, d_y, i32(rows), i32(k_dim), i32(n_dim), i32(bpw), stream) == 0
				mut got_pre := []u16{len: rows * n_dim + canary_n}
				nc_fg_d2h_async(got_pre.data, d_y, u64(got_pre.len) * 2, stream)
				nc_fg_check_canary_f16(got_pre, rows * n_dim, canary_n, 'gemm_pre_b${bpw}')
				mut pre_f := []f32{len: rows * n_dim}
				for i in 0 .. pre_f.len {
					pre_f[i] = nc_fg_f16_to_f32(got_pre[i])
				}
				assert nc_fg_rel_l2_f32(pre_f, ref_f, pre_f.len, 'gemm_pre_b${bpw}') < 5e-3
			}
		}
	}
}

fn nc_fg_dense_pair_case(
	k_dim int,
	n_a int,
	n_b int,
	rows_list []int,
	label string,
	graph_rows int,
	stream Stream,
) {
	max_rows := 8
	canary_n := 16
	mut x_h := []u16{len: max_rows * k_dim}
	mut wa_h := []u16{len: n_a * k_dim}
	mut wb_h := []u16{len: n_b * k_dim}
	for i in 0 .. x_h.len {
		x_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 7, 0.25))
	}
	for i in 0 .. wa_h.len {
		wa_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 13, 0.2))
	}
	for i in 0 .. wb_h.len {
		wb_h[i] = nc_fg_f32_to_f16(nc_fg_det_f32(i, 23, 0.2))
	}
	d_x := nc_fg_upload_f16_async(x_h, stream) or { panic(err) }
	d_wa := nc_fg_upload_f16_async(wa_h, stream) or { panic(err) }
	d_wb := nc_fg_upload_f16_async(wb_h, stream) or { panic(err) }
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_wa)
		free_device(d_wb)
		free_device(d_ya)
		free_device(d_yb)
	}
	for rows in rows_list {
		nc_fg_poison_f16(d_ya, rows * n_a, canary_n, rows == rows_list[0], stream)
		nc_fg_poison_f16(d_yb, rows * n_b, canary_n, false, stream)
		assert nc_gemv_dense_pair_f16(d_x, d_wa, d_ya, i32(n_a), d_wb, d_yb, i32(n_b), i32(rows),
			i32(k_dim), stream) == 0
		mut got_ya := []u16{len: rows * n_a + canary_n}
		mut got_yb := []u16{len: rows * n_b + canary_n}
		nc_fg_d2h_async(got_ya.data, d_ya, u64(got_ya.len) * 2, stream)
		nc_fg_d2h_async(got_yb.data, d_yb, u64(got_yb.len) * 2, stream)
		nc_fg_check_canary_f16(got_ya, rows * n_a, canary_n, '${label}_r${rows}_ya')
		nc_fg_check_canary_f16(got_yb, rows * n_b, canary_n, '${label}_r${rows}_yb')

		mut ref_a := []f32{len: rows * n_a}
		mut got_af := []f32{len: rows * n_a}
		mut ref_b := []f32{len: rows * n_b}
		mut got_bf := []f32{len: rows * n_b}
		for r in 0 .. rows {
			for c in 0 .. n_a {
				mut sum := f64(0.0)
				for k in 0 .. k_dim {
					sum += f64(nc_fg_f16_to_f32(x_h[r * k_dim + k])) * f64(nc_fg_f16_to_f32(wa_h[c * k_dim + k]))
				}
				ref_a[r * n_a + c] = f32(sum)
				got_af[r * n_a + c] = nc_fg_f16_to_f32(got_ya[r * n_a + c])
			}
			for c in 0 .. n_b {
				mut sum := f64(0.0)
				for k in 0 .. k_dim {
					sum += f64(nc_fg_f16_to_f32(x_h[r * k_dim + k])) * f64(nc_fg_f16_to_f32(wb_h[c * k_dim + k]))
				}
				ref_b[r * n_b + c] = f32(sum)
				got_bf[r * n_b + c] = nc_fg_f16_to_f32(got_yb[r * n_b + c])
			}
		}
		assert nc_fg_rel_l2_f32(got_af, ref_a, ref_a.len, '${label}_r${rows}_ya') < 2e-3
		assert nc_fg_rel_l2_f32(got_bf, ref_b, ref_b.len, '${label}_r${rows}_yb') < 2e-3
	}
	if graph_rows > 0 {
		assert stream_begin_capture(stream) == 0
		assert nc_gemv_dense_pair_f16(d_x, d_wa, d_ya, i32(n_a), d_wb, d_yb, i32(n_b),
			i32(graph_rows), i32(k_dim), stream) == 0
		mut gr := voidptr(unsafe { nil })
		mut ex := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		defer {
			graph_destroy_pair(gr, ex)
		}
		mut ref_ga := []u16{}
		mut ref_gb := []u16{}
		for rep in 0 .. 3 {
			nc_fg_poison_f16(d_ya, graph_rows * n_a, canary_n, false, stream)
			nc_fg_poison_f16(d_yb, graph_rows * n_b, canary_n, false, stream)
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut cur_a := []u16{len: graph_rows * n_a + canary_n}
			mut cur_b := []u16{len: graph_rows * n_b + canary_n}
			nc_fg_d2h_async(cur_a.data, d_ya, u64(cur_a.len) * 2, stream)
			nc_fg_d2h_async(cur_b.data, d_yb, u64(cur_b.len) * 2, stream)
			nc_fg_check_canary_f16(cur_a, graph_rows * n_a, canary_n, '${label}_g${rep}_a')
			nc_fg_check_canary_f16(cur_b, graph_rows * n_b, canary_n, '${label}_g${rep}_b')
			if rep == 0 {
				ref_ga = cur_a.clone()
				ref_gb = cur_b.clone()
			} else {
				assert cur_a == ref_ga, 'nc_fg ${label} graph ya mismatch rep=${rep}'
				assert cur_b == ref_gb, 'nc_fg ${label} graph yb mismatch rep=${rep}'
			}
		}
	}
}

fn test_nc_gemv_dense_pair_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	d_tmp := malloc_device(64) or { panic(err) }
	defer {
		free_device(d_tmp)
	}
	// Invalid-arg guards & rows=0 no-op.
	assert nc_gemv_dense_pair_f16(d_tmp, d_tmp, d_tmp, 24, d_tmp, d_tmp, 72, -1, 3072, stream) != 0
	assert nc_gemv_dense_pair_f16(d_tmp, d_tmp, d_tmp, 24, d_tmp, d_tmp, 72, 9, 3072, stream) != 0
	assert nc_gemv_dense_pair_f16(d_tmp, d_tmp, d_tmp, 0, d_tmp, d_tmp, 72, 1, 3072, stream) != 0
	assert nc_gemv_dense_pair_f16(unsafe { nil }, d_tmp, d_tmp, 24, d_tmp, d_tmp, 72, 1, 3072,
		stream) != 0
	assert nc_gemv_dense_pair_f16(d_tmp, d_tmp, d_tmp, 24, d_tmp, d_tmp, 72, 0, 3072, stream) == 0

	// Real NemoChonk GDP beta/decay shape (k=3072, n_a=24, n_b=72) across all ROWS_TILE tiers.
	nc_fg_dense_pair_case(3072, 24, 72, [1, 2, 4, 6, 8], 'gdp_pair', 4, stream)
	// Real NemoChonk DSA indexer w_q_idx/w_idx shape (k=3072, n_a=128, n_b=4) incl. partial tile rows=5.
	nc_fg_dense_pair_case(3072, 128, 4, [1, 5], 'idx_pair', 0, stream)
}
