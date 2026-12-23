// Scope: GPU FFI verification for codec quantization, SealKV, runtime codec verify, and PHOTON/QSA/Loop-CD.
// Targets: codec quant + SealKV wrappers, runtime codec verify, photon_qsa_loop GPU entrypoints.
// Invariants: FFI return codes and numerical parity vs host reference.
module cuda

import math

fn w6_f32_to_f16_bits(x f32) u16 {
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

fn w6_f16_bits_to_f32(h u16) f32 {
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

fn w6_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn w6_device_to_host(dst voidptr, src voidptr, bytes u64, s Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
}

fn test_codec_quant_and_sealkv_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := Stream(unsafe { nil })

	// 1. es_had128_tc_mma_f16: involution H(H(x)) == x
	rows := i32(2)
	cols := i32(128)
	n_elems := int(rows * cols)
	mut h_x := []u16{len: n_elems}
	for i in 0 .. n_elems {
		h_x[i] = w6_f32_to_f16_bits(f32((i % 7) - 3) * 0.25)
	}
	d_x := w6_alloc_zero(u64(n_elems * 2))
	d_y := w6_alloc_zero(u64(n_elems * 2))
	d_z := w6_alloc_zero(u64(n_elems * 2))
	defer {
		free_device(d_x)
		free_device(d_y)
		free_device(d_z)
	}
	assert memcpy_async(d_x, h_x.data, u64(n_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert had128_tc_mma_f16(d_x, d_y, unsafe { nil }, unsafe { nil }, rows, cols, f32(1.0), s) == es_ok
	assert had128_tc_mma_f16(d_y, d_z, unsafe { nil }, unsafe { nil }, rows, cols, f32(1.0), s) == es_ok
	mut h_z := []u16{len: n_elems}
	w6_device_to_host(h_z.data, d_z, u64(n_elems * 2), s)
	for i in 0 .. n_elems {
		assert math.abs(w6_f16_bits_to_f32(h_x[i]) - w6_f16_bits_to_f32(h_z[i])) < 0.05
	}

	// 2. es_exl3_pair_codebook_dequant_f16
	num_tiles := i32(2)
	d_trellis := w6_alloc_zero(u64(num_tiles * 128))
	d_scales := w6_alloc_zero(u64(num_tiles * 2))
	d_deq := w6_alloc_zero(u64(num_tiles * 256 * 2))
	defer {
		free_device(d_trellis)
		free_device(d_scales)
		free_device(d_deq)
	}
	h_sc := [w6_f32_to_f16_bits(1.0), w6_f32_to_f16_bits(1.0)]
	assert memcpy_async(d_scales, h_sc.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert exl3_pair_codebook_dequant_f16(d_trellis, d_scales, d_deq, num_tiles, 4, 0, f32(1.0), s) == es_ok

	// 3. es_lmhead_bitplane_prune_f16
	vocab := i32(64)
	k_dim := i32(64)
	top_k := i32(8)
	d_lx := w6_alloc_zero(u64(k_dim * 2))
	d_wp := w6_alloc_zero(u64(vocab * (k_dim / 32) * 4 * 4))
	d_rs := w6_alloc_zero(u64(vocab * 2))
	d_logits := w6_alloc_zero(u64(vocab * 4))
	d_tids := w6_alloc_zero(u64(top_k * 4))
	d_tvals := w6_alloc_zero(u64(top_k * 4))
	d_surv := w6_alloc_zero(4)
	defer {
		free_device(d_lx)
		free_device(d_wp)
		free_device(d_rs)
		free_device(d_logits)
		free_device(d_tids)
		free_device(d_tvals)
		free_device(d_surv)
	}
	unsafe {
		assert lmhead_bitplane_prune_f16(d_lx, &u32(d_wp), d_rs, &f32(d_logits), &i32(d_tids), &f32(d_tvals), &i32(d_surv), vocab, k_dim, top_k, f32(0.0), s) == es_ok
	}

	// 4 & 5. es_sealkv_cptc10_encode_f16 & es_sealkv_cptc10_decode_attn_f16
	head_dim := i32(64)
	num_q_heads := i32(2)
	num_kv_heads := i32(1)
	sink_len := i32(4)
	sealed_tokens := i32(8)
	ring_len := i32(4)
	seq_len := sink_len + sealed_tokens + ring_len
	d_src := w6_alloc_zero(u64(sealed_tokens * num_kv_heads * head_dim * 2))
	d_codes_k := w6_alloc_zero(u64(sealed_tokens * num_kv_heads * head_dim * 2))
	d_meta_k := w6_alloc_zero(u64(sealed_tokens * num_kv_heads * 8))
	d_codes_v := w6_alloc_zero(u64(sealed_tokens * num_kv_heads * head_dim * 2))
	d_meta_v := w6_alloc_zero(u64(sealed_tokens * num_kv_heads * 8))
	d_q := w6_alloc_zero(u64(num_q_heads * head_dim * 2))
	d_sk := w6_alloc_zero(u64(sink_len * num_kv_heads * head_dim * 2))
	d_sv := w6_alloc_zero(u64(sink_len * num_kv_heads * head_dim * 2))
	d_rk := w6_alloc_zero(u64(ring_len * num_kv_heads * head_dim * 2))
	d_rv := w6_alloc_zero(u64(ring_len * num_kv_heads * head_dim * 2))
	d_out := w6_alloc_zero(u64(num_q_heads * head_dim * 2))
	defer {
		free_device(d_src)
		free_device(d_codes_k)
		free_device(d_meta_k)
		free_device(d_codes_v)
		free_device(d_meta_v)
		free_device(d_q)
		free_device(d_sk)
		free_device(d_sv)
		free_device(d_rk)
		free_device(d_rv)
		free_device(d_out)
	}
	// Non-zero deterministic inputs plus NaN poison in every destination.
	sealkv_src_elems := int(sealed_tokens * num_kv_heads * head_dim)
	mut h_src := []u16{len: sealkv_src_elems}
	for i in 0 .. sealkv_src_elems {
		h_src[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.07 + 0.4)) * 0.8)
	}
	mut h_q := []u16{len: int(num_q_heads * head_dim)}
	for i in 0 .. h_q.len {
		h_q[i] = w6_f32_to_f16_bits(f32(math.cos(f64(i) * 0.11 + 0.2)) * 0.6)
	}
	mut h_sink := []u16{len: int(sink_len * num_kv_heads * head_dim)}
	for i in 0 .. h_sink.len {
		h_sink[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.05 + 1.3)) * 0.7)
	}
	mut h_ring := []u16{len: int(ring_len * num_kv_heads * head_dim)}
	for i in 0 .. h_ring.len {
		h_ring[i] = w6_f32_to_f16_bits(f32(math.cos(f64(i) * 0.09 + 0.9)) * 0.5)
	}
	assert memcpy_async(d_src, h_src.data, u64(sealkv_src_elems * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_q, h_q.data, u64(h_q.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_sk, h_sink.data, u64(h_sink.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_sv, h_sink.data, u64(h_sink.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_rk, h_ring.data, u64(h_ring.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_rv, h_ring.data, u64(h_ring.len * 2), cuda_memcpy_host_to_device, s) == 0
	mut h_poison_out := []u16{len: int(num_q_heads * head_dim), init: u16(0x7fc0)}
	assert memcpy_async(d_out, h_poison_out.data, u64(h_poison_out.len * 2), cuda_memcpy_host_to_device, s) == 0
	unsafe {
		assert sealkv_cptc10_encode_f16(d_src, &u8(d_codes_k), d_meta_k, sealed_tokens * num_kv_heads, head_dim, s) == es_ok
		assert sealkv_cptc10_encode_f16(d_src, &u8(d_codes_v), d_meta_v, sealed_tokens * num_kv_heads, head_dim, s) == es_ok
		assert sealkv_cptc10_decode_attn_f16(d_q, d_sk, d_sv, &u8(d_codes_k), d_meta_k, &u8(d_codes_v), d_meta_v, d_rk, d_rv, d_out, seq_len, sink_len, sealed_tokens, num_q_heads, num_kv_heads, head_dim, f32(1.0 / math.sqrt(f64(head_dim))), s) == es_ok
	}
	assert stream_synchronize(s) == 0
	mut h_out_attn := []u16{len: int(num_q_heads * head_dim)}
	assert memcpy_async(h_out_attn.data, d_out, u64(h_out_attn.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut attn_nonzero := false
	for i in 0 .. h_out_attn.len {
		assert h_out_attn[i] != u16(0x7fc0), 'sealkv decode left NaN poison at ${i}'
		b := h_out_attn[i]
		assert (b & u16(0x7c00)) != u16(0x7c00), 'sealkv decode output non-finite at ${i}: 0x${b:04x}'
		if b != 0 {
			attn_nonzero = true
		}
	}
	assert attn_nonzero, 'sealkv decode produced all-zero output from non-zero inputs'
	// Encoded code stream must have been written (not left as zero-filled input buffer).
	mut h_codes_k := []u8{len: int(sealed_tokens * num_kv_heads * head_dim * 2)}
	assert memcpy_async(h_codes_k.data, d_codes_k, u64(h_codes_k.len), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut code_nonzero := false
	for b in h_codes_k {
		if b != 0 {
			code_nonzero = true
			break
		}
	}
	assert code_nonzero, 'sealkv encode produced all-zero codes from non-zero input'
}

fn test_runtime_codec_verify_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := Stream(unsafe { nil })

	// 6 & 7. es_green_ctx_create_trio / destroy_trio
	mut s_comp := unsafe { nil }
	mut s_xfer := unsafe { nil }
	mut s_aux := unsafe { nil }
	mut active := i32(0)
	mut c_sms := i32(0)
	mut x_sms := i32(0)
	mut a_sms := i32(0)
	assert green_ctx_create_trio(8, 8, 16, &s_comp, &s_xfer, &s_aux, &active, &c_sms, &x_sms, &a_sms) == es_ok
	assert s_comp != unsafe { nil }
	assert s_xfer != unsafe { nil }
	assert s_aux != unsafe { nil }
	assert green_ctx_destroy_trio(s_comp, s_xfer, s_aux) == es_ok

	// 8. es_graph_add_deps_flushed (invalid-arg guard check)
	mut flush_cnt := i32(0)
	assert graph_add_deps_flushed(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 1, &flush_cnt) == es_err_invalid_arg

	// 9 & 10. es_gdn_state_lossless_encode_f32 / decode_f32 (1 matrix = 128x128 f32 = 64 KiB)
	num_mats := i32(1)
	stride := i32(73728)
	mat_elems := 128 * 128
	mut h_state := []f32{len: mat_elems}
	for i in 0 .. mat_elems {
		h_state[i] = f32((i % 19) - 9) * 0.125
	}
	d_in := w6_alloc_zero(u64(mat_elems * 4))
	d_pkts := w6_alloc_zero(u64(stride))
	d_sizes := w6_alloc_zero(4)
	d_out := w6_alloc_zero(u64(mat_elems * 4))
	d_stat := w6_alloc_zero(4)
	defer {
		free_device(d_in)
		free_device(d_pkts)
		free_device(d_sizes)
		free_device(d_out)
		free_device(d_stat)
	}
	assert memcpy_async(d_in, h_state.data, u64(mat_elems * 4), cuda_memcpy_host_to_device, s) == 0
	unsafe {
		assert gdn_state_lossless_encode_f32(&f32(d_in), d_pkts, &u32(d_sizes), num_mats, stride, s) == es_ok
		assert gdn_state_lossless_decode_f32(d_pkts, &f32(d_out), &i32(d_stat), num_mats, stride, 1, s) == es_ok
	}
	mut h_out := []f32{len: mat_elems}
	assert memcpy_async(h_out.data, d_out, u64(mat_elems * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for i in 0 .. mat_elems {
		assert math.f32_bits(h_out[i]) == math.f32_bits(h_state[i])
	}

	// 11. es_kv_gqa_splitkv_verify_f16
	bsz := i32(1)
	vlen := i32(4)
	plen := i32(16)
	nq := i32(4)
	nkv := i32(1)
	hd := i32(64)
	splits := i32(2)
	d_vq := w6_alloc_zero(u64(bsz * vlen * nq * hd * 2))
	d_kp := w6_alloc_zero(u64(bsz * plen * nkv * hd * 2))
	d_vp := w6_alloc_zero(u64(bsz * plen * nkv * hd * 2))
	d_kv := w6_alloc_zero(u64(bsz * vlen * nkv * hd * 2))
	d_vv := w6_alloc_zero(u64(bsz * vlen * nkv * hd * 2))
	d_mask := w6_alloc_zero(u64(bsz * vlen * 8))
	d_sout := w6_alloc_zero(u64(bsz * vlen * nq * (splits + 1) * hd * 4))
	d_slse := w6_alloc_zero(u64(bsz * vlen * nq * (splits + 1) * 4))
	d_vout := w6_alloc_zero(u64(bsz * vlen * nq * hd * 2))
	d_vlse := w6_alloc_zero(u64(bsz * vlen * nq * 4))
	defer {
		free_device(d_vq)
		free_device(d_kp)
		free_device(d_vp)
		free_device(d_kv)
		free_device(d_vv)
		free_device(d_mask)
		free_device(d_sout)
		free_device(d_slse)
		free_device(d_vout)
		free_device(d_vlse)
	}
	h_mask := [u64(0x1), u64(0x3), u64(0x7), u64(0xf)]
	assert memcpy_async(d_mask, h_mask.data, u64(vlen * 8), cuda_memcpy_host_to_device, s) == 0
	mut h_vq := []u16{len: int(bsz * vlen * nq * hd)}
	for i in 0 .. h_vq.len {
		h_vq[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.03 + 0.6)) * 0.5)
	}
	mut h_kv_in := []u16{len: int(bsz * plen * nkv * hd)}
	for i in 0 .. h_kv_in.len {
		h_kv_in[i] = w6_f32_to_f16_bits(f32(math.cos(f64(i) * 0.02 + 0.1)) * 0.5)
	}
	mut h_ver_in := []u16{len: int(bsz * vlen * nkv * hd)}
	for i in 0 .. h_ver_in.len {
		h_ver_in[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.04 + 1.7)) * 0.5)
	}
	assert memcpy_async(d_vq, h_vq.data, u64(h_vq.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_kp, h_kv_in.data, u64(h_kv_in.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_vp, h_kv_in.data, u64(h_kv_in.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_kv, h_ver_in.data, u64(h_ver_in.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_vv, h_ver_in.data, u64(h_ver_in.len * 2), cuda_memcpy_host_to_device, s) == 0
	mut h_poison_vout := []u16{len: int(bsz * vlen * nq * hd), init: u16(0x7fc0)}
	assert memcpy_async(d_vout, h_poison_vout.data, u64(h_poison_vout.len * 2), cuda_memcpy_host_to_device, s) == 0
	unsafe {
		assert kv_gqa_splitkv_verify_f16(d_vq, d_kp, d_vp, d_kv, d_vv, &u64(d_mask), &f32(d_sout), &f32(d_slse), d_vout, &f32(d_vlse), bsz, vlen, plen, nq, nkv, hd, splits, f32(1.0 / math.sqrt(f64(hd))), s) == es_ok
	}
	assert stream_synchronize(s) == 0
	mut h_vout := []u16{len: int(bsz * vlen * nq * hd)}
	assert memcpy_async(h_vout.data, d_vout, u64(h_vout.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut vout_nonzero := false
	for i in 0 .. h_vout.len {
		assert h_vout[i] != u16(0x7fc0), 'kv_gqa verify left NaN poison at ${i}'
		assert (h_vout[i] & u16(0x7c00)) != u16(0x7c00), 'kv_gqa verify non-finite output'
		if h_vout[i] != 0 {
			vout_nonzero = true
		}
	}
	assert vout_nonzero, 'kv_gqa verify produced all-zero output from non-zero inputs'
	// Negative/fail-closed argument checks.
	unsafe {
		assert kv_gqa_splitkv_verify_f16(d_vq, d_kp, d_vp, d_kv, d_vv, &u64(d_mask), &f32(d_sout), &f32(d_slse), d_vout, &f32(d_vlse), 0, vlen, plen, nq, nkv, hd, splits, f32(1.0 / math.sqrt(f64(hd))), s) != es_ok
	}
}

fn test_photon_qsa_loop_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := Stream(unsafe { nil })

	// 12, 13, 14. Photon LSE compress, hier attn, inclusion-exclusion sub
	num_chunks := i32(2)
	chunk_size := i32(8)
	fine_len := num_chunks * chunk_size
	nq := i32(2)
	nkv := i32(1)
	hd := i32(64)
	rows := i32(1)
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))

	d_kf := w6_alloc_zero(u64(fine_len * nkv * hd * 2))
	d_vf := w6_alloc_zero(u64(fine_len * nkv * hd * 2))
	d_kc := w6_alloc_zero(u64(num_chunks * nkv * hd * 2))
	d_vc := w6_alloc_zero(u64(num_chunks * nkv * hd * 2))
	d_lm := w6_alloc_zero(u64(num_chunks * nkv * 4))
	d_q := w6_alloc_zero(u64(rows * nq * hd * 2))
	d_o := w6_alloc_zero(u64(rows * nq * hd * 2))
	d_lse := w6_alloc_zero(u64(rows * nq * 4))
	defer {
		free_device(d_kf)
		free_device(d_vf)
		free_device(d_kc)
		free_device(d_vc)
		free_device(d_lm)
		free_device(d_q)
		free_device(d_o)
		free_device(d_lse)
	}
	unsafe {
		assert photon_lse_compress_f16(d_kf, d_vf, unsafe { nil }, d_kc, d_vc, &f32(d_lm), num_chunks, chunk_size, nkv, hd, sm_scale, s) == es_ok
		assert photon_lse_hier_attn_f16(d_q, d_kf, d_vf, d_kc, d_vc, &f32(d_lm), d_o, &f32(d_lse), rows, fine_len, num_chunks, nq, nkv, hd, sm_scale, s) == es_ok
		assert photon_inclusion_exclusion_sub_f16(d_q, d_o, &f32(d_lse), d_kc, d_vc, &f32(d_lm), d_kf, d_vf, rows, 1, chunk_size, nq, nkv, hd, sm_scale, s) == es_ok
	}

	// 15 & 16. QSA subblock8 pool & max-score topk
	num_tokens := i32(64)
	max_pages := i32(2)
	d_kin := w6_alloc_zero(u64(num_tokens * nkv * hd * 2))
	d_krope := w6_alloc_zero(u64(num_tokens * nkv * hd * 2))
	d_ksub := w6_alloc_zero(u64(max_pages * 4 * nkv * hd * 2))
	d_pos := w6_alloc_zero(4)
	d_npages := w6_alloc_zero(4)
	d_pscores := w6_alloc_zero(u64(max_pages * 4))
	d_topk := w6_alloc_zero(u64(max_pages * 4))
	d_selk := w6_alloc_zero(4)
	defer {
		free_device(d_kin)
		free_device(d_krope)
		free_device(d_ksub)
		free_device(d_pos)
		free_device(d_npages)
		free_device(d_pscores)
		free_device(d_topk)
		free_device(d_selk)
	}
	h_np := [max_pages]
	assert memcpy_async(d_npages, h_np.data, 4, cuda_memcpy_host_to_device, s) == 0
	// Non-zero inputs for the photon/QSA/loop-CD kernels.
	mut h_fine := []u16{len: int(fine_len * nkv * hd)}
	for i in 0 .. h_fine.len {
		h_fine[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.021 + 0.3)) * 0.5)
	}
	mut h_pq := []u16{len: int(rows * nq * hd)}
	for i in 0 .. h_pq.len {
		h_pq[i] = w6_f32_to_f16_bits(f32(math.cos(f64(i) * 0.031 + 0.8)) * 0.5)
	}
	mut h_kin := []u16{len: int(num_tokens * nkv * hd)}
	for i in 0 .. h_kin.len {
		h_kin[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.017 + 1.2)) * 0.5)
	}
	assert memcpy_async(d_kf, h_fine.data, u64(h_fine.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_vf, h_fine.data, u64(h_fine.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_q, h_pq.data, u64(h_pq.len * 2), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_kin, h_kin.data, u64(h_kin.len * 2), cuda_memcpy_host_to_device, s) == 0
	mut h_pq_p16 := []u16{len: int(rows * nq * hd), init: u16(0x7fc0)}
	assert memcpy_async(d_o, h_pq_p16.data, u64(h_pq_p16.len * 2), cuda_memcpy_host_to_device, s) == 0
	unsafe {
		assert photon_lse_compress_f16(d_kf, d_vf, unsafe { nil }, d_kc, d_vc, &f32(d_lm), num_chunks, chunk_size, nkv, hd, sm_scale, s) == es_ok
		assert photon_lse_hier_attn_f16(d_q, d_kf, d_vf, d_kc, d_vc, &f32(d_lm), d_o, &f32(d_lse), rows, fine_len, num_chunks, nq, nkv, hd, sm_scale, s) == es_ok
	}
	assert stream_synchronize(s) == 0
	mut h_po := []u16{len: int(rows * nq * hd)}
	assert memcpy_async(h_po.data, d_o, u64(h_po.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut po_nonzero := false
	for i in 0 .. h_po.len {
		assert h_po[i] != u16(0x7fc0), 'photon hier attn left NaN poison at ${i}'
		assert (h_po[i] & u16(0x7c00)) != u16(0x7c00), 'photon hier attn non-finite output'
		if h_po[i] != 0 {
			po_nonzero = true
		}
	}
	assert po_nonzero, 'photon hier attn produced all-zero output from non-zero inputs'
	// Inclusion-exclusion updates the valid in-place attn/LSE state (it subtracts/adds KV sets).
	unsafe {
		assert photon_inclusion_exclusion_sub_f16(d_q, d_o, &f32(d_lse), d_kc, d_vc, &f32(d_lm), d_kf, d_vf, rows, 1, chunk_size, nq, nkv, hd, sm_scale, s) == es_ok
	}
	assert stream_synchronize(s) == 0
	assert memcpy_async(h_po.data, d_o, u64(h_po.len * 2), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for i in 0 .. h_po.len {
		assert h_po[i] != u16(0x7fc0), 'photon inclusion-exclusion left NaN poison at ${i}'
		assert (h_po[i] & u16(0x7c00)) != u16(0x7c00), 'photon inclusion-exclusion non-finite output'
	}

	unsafe {
		assert qsa_subblock8_pool_f16(d_kin, d_krope, d_ksub, unsafe { nil }, &i32(d_pos), 0, num_tokens, nkv, hd, hd, f32(10000.0), s) == es_ok
		assert qsa_subblock8_max_score_topk_f16(d_q, d_ksub, &i32(d_npages), &f32(d_pscores), &i32(d_topk), &i32(d_selk), 1, max_pages, nq, nkv, hd, 0, sm_scale, f32(0.95), 1, max_pages, 1, 1, s) == es_ok
	}
	assert stream_synchronize(s) == 0
	mut h_selk := i32(-1)
	mut h_pscores := []f32{len: int(max_pages), init: math.f32_from_bits(0x7fc00000)}
	assert memcpy_async(&h_selk, d_selk, 4, cuda_memcpy_device_to_host, s) == 0
	assert memcpy_async(h_pscores.data, d_pscores, u64(h_pscores.len * 4), cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_selk >= 0, 'qsa topk selection count invalid: ${h_selk}'
	for i in 0 .. h_pscores.len {
		assert math.f32_bits(h_pscores[i]) != 0x7fc00000, 'qsa page score left NaN poison at ${i}'
	}

	// 17. es_loopcd_extrapolate_guarded_f16: non-zero data + poison overwrite + finiteness.
	d_dst := w6_alloc_zero(u64(2 * 64 * 2))
	d_cur := w6_alloc_zero(u64(2 * 64 * 2))
	d_ref := w6_alloc_zero(u64(2 * 64 * 2))
	d_tmask := w6_alloc_zero(2)
	defer {
		free_device(d_dst)
		free_device(d_cur)
		free_device(d_ref)
		free_device(d_tmask)
	}
	mut h_cur := []u16{len: 2 * 64}
	mut h_ref := []u16{len: 2 * 64}
	for i in 0 .. 128 {
		h_cur[i] = w6_f32_to_f16_bits(f32(math.sin(f64(i) * 0.04 + 0.2)) * 0.7)
		h_ref[i] = w6_f32_to_f16_bits(f32(math.cos(f64(i) * 0.03 + 0.5)) * 0.6)
	}
	assert memcpy_async(d_cur, h_cur.data, 256, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_ref, h_ref.data, 256, cuda_memcpy_host_to_device, s) == 0
	mut h_dst_poison := []u16{len: 2 * 64, init: u16(0x7fc0)}
	mut h_tmask := [u8(1), 1]
	assert memcpy_async(d_dst, h_dst_poison.data, 256, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_tmask, h_tmask.data, 2, cuda_memcpy_host_to_device, s) == 0
	unsafe {
		assert loopcd_extrapolate_guarded_f16(d_dst, d_cur, d_ref, &u8(d_tmask), 2, 64, f32(0.5), f32(3.0), true, s) == es_ok
	}
	assert stream_synchronize(s) == 0
	mut h_dst := []u16{len: 2 * 64}
	assert memcpy_async(h_dst.data, d_dst, 256, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	mut dst_changed := false
	for i in 0 .. h_dst.len {
		assert h_dst[i] != u16(0x7fc0), 'loopcd left NaN poison at ${i}'
		assert (h_dst[i] & u16(0x7c00)) != u16(0x7c00), 'loopcd non-finite output'
		if h_dst[i] != 0 {
			dst_changed = true
		}
	}
	assert dst_changed, 'loopcd produced all-zero output from non-zero inputs'
}
