module cuda

import math

// Qwen4 KV, Attention, QSA & PLE GPU Verification Suite.
//
// Scope:
//   QSA QKV deinterleaved projection split-K paths, PLE n-gram gather and
//   small conv4 injection determinism, cluster/hybrid attention decode, QSA
//   top-k preparation, and GR-mix prefill cross-coverage.
//
// Covered FFI ops:
//   gemv_exl3_had_qkv_deinterleave, ple_ngram_gather_f16, ple_inject*,
//   attn_cluster_decode_f16, qsa_*, gr_apply_down_up_* prefill paths.
//
// Invariants:
//   - Law 33 NaN/sentinel pre-poisoning and OOB canary guards.
//   - Numerical parity against CPU reference and deterministic replay.
//   - CUDA Graph capture/replay consistency across batch rows.

// --- Shared helpers (ffi_waves40_94_parity_gpu_test.v) ---

fn q4kv_w95_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4kv_w95_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

fn q4kv_w95_rand_f32(mut seed []u64, scale f32) f32 {
	seed[0] = seed[0] * u64(6364136223846793005) + u64(1442695040888963407)
	u := f32((seed[0] >> 40) & 0xffffff) / f32(0x1000000)
	return (u * 2.0 - 1.0) * scale
}

fn q4kv_device_to_host(dst voidptr, src voidptr, bytes u64) {
	assert memcpy_sync(dst, src, bytes, cuda_memcpy_device_to_host) == 0
}

// =============================================================================
// PLE inject determinism and parity (from ffi_waves40_94_parity_gpu_test.v)
// =============================================================================

fn test_ple_inject_small_conv4_determinism_and_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	hc_mult := 4
	hc_hidden := hc_mult * hidden_dim
	conv_k := 4
	dilation := 3
	win := (conv_k - 1) * dilation
	max_slots := 2
	eps := f32(1e-6)
	canary_n := 64
	canary_val := f32(77.25)

	mut seed := [u64(0x96969696CAFEBABE)]
	mut h_streams_init := []f32{len: hc_hidden + canary_n}
	for i in 0 .. hc_hidden {
		h_streams_init[i] = q4kv_w95_rand_f32(mut seed, 0.5)
	}
	for i in 0 .. canary_n {
		h_streams_init[hc_hidden + i] = canary_val
	}
	mut h_key_h := []u16{len: hc_hidden}
	mut h_key_f := []f32{len: hc_hidden}
	for i in 0 .. hc_hidden {
		v := q4kv_w95_rand_f32(mut seed, 0.5)
		h_key_h[i] = q4kv_w95_f32_to_f16(v)
		h_key_f[i] = q4kv_w95_f16_to_f32(h_key_h[i])
	}
	mut h_val_h := []u16{len: hidden_dim}
	mut h_val_f := []f32{len: hidden_dim}
	for i in 0 .. hidden_dim {
		v := q4kv_w95_rand_f32(mut seed, 0.5)
		h_val_h[i] = q4kv_w95_f32_to_f16(v)
		h_val_f[i] = q4kv_w95_f16_to_f32(h_val_h[i])
	}
	mut h_conv_h := []u16{len: hc_hidden * conv_k}
	mut h_conv_f := []f32{len: hc_hidden * conv_k}
	for i in 0 .. hc_hidden * conv_k {
		v := q4kv_w95_rand_f32(mut seed, 0.25)
		h_conv_h[i] = q4kv_w95_f32_to_f16(v)
		h_conv_f[i] = q4kv_w95_f16_to_f32(h_conv_h[i])
	}

	// CPU FP32 reference for rows=1, zeroed conv_state, null norm weights
	mut ref_streams := h_streams_init[..hc_hidden].clone()
	inv_h := f64(1.0) / f64(hidden_dim)
	gate_scale := 1.0 / math.sqrt(f64(hidden_dim))
	for h in 0 .. hc_mult {
		base := h * hidden_dim
		mut sq_k := f64(0.0)
		mut sq_q := f64(0.0)
		for d in 0 .. hidden_dim {
			kv := f64(h_key_f[base + d])
			qv := f64(ref_streams[base + d])
			sq_k += kv * kv
			sq_q += qv * qv
		}
		inv_k := 1.0 / math.sqrt(sq_k * inv_h + f64(eps))
		inv_q := 1.0 / math.sqrt(sq_q * inv_h + f64(eps))
		mut dot := f64(0.0)
		for d in 0 .. hidden_dim {
			dot += f64(ref_streams[base + d]) * f64(h_key_f[base + d])
		}
		g := dot * inv_q * inv_k * gate_scale
		ag := math.max(math.abs(g), 1e-6)
		ss := if g > 0.0 {
			math.sqrt(ag)
		} else if g < 0.0 {
			-math.sqrt(ag)
		} else {
			0.0
		}
		sig := 1.0 / (1.0 + math.exp(-ss))
		mut sq_v := f64(0.0)
		for d in 0 .. hidden_dim {
			vv := f64(h_val_f[d])
			sq_v += vv * vv
		}
		inv_c := 1.0 / math.sqrt((sig * sig) * sq_v * inv_h + f64(eps))
		sc := sig * inv_c
		for d in 0 .. hidden_dim {
			vv := f64(h_val_f[d])
			gn := vv * sc
			w3 := f64(h_conv_f[(base + d) * conv_k + 3])
			cs := gn * w3
			silu := cs / (1.0 + math.exp(-cs))
			ref_streams[base + d] = f32(f64(ref_streams[base + d]) + sig * vv + silu)
		}
	}

	d_streams := malloc_device(u64(h_streams_init.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_key := malloc_device(u64(h_key_h.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_val := malloc_device(u64(h_val_h.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_conv := malloc_device(u64(h_conv_h.len) * 2) or {
		assert false, '${err}'
		return
	}
	conv_st_bytes := u64(max_slots) * u64(win) * u64(hc_hidden) * 4
	d_conv_st := malloc_device(conv_st_bytes) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_streams)
		free_device(d_key)
		free_device(d_val)
		free_device(d_conv)
		free_device(d_conv_st)
	}
	assert memcpy_sync(d_key, h_key_h.data, u64(h_key_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_val, h_val_h.data, u64(h_val_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_conv, h_conv_h.data, u64(h_conv_h.len) * 2, cuda_memcpy_host_to_device) == 0

	mut first_run := []f32{len: hc_hidden + canary_n}
	mut cur_run := []f32{len: hc_hidden + canary_n}
	for iter in 0 .. 20 {
		assert memcpy_sync(d_streams, h_streams_init.data, u64(h_streams_init.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memset_async(d_conv_st, 0, conv_st_bytes, stream) == 0
		rc := ple_inject_slot_f32(unsafe { &f32(d_streams) }, d_key, d_val, unsafe { nil }, unsafe { nil },
			unsafe { nil }, d_conv, unsafe { &f32(d_conv_st) }, 0, 1, i32(hidden_dim), i32(hc_mult),
			i32(conv_k), i32(dilation), i32(max_slots), eps, stream)
		assert rc == 0, 'ple_inject_slot_f32 failed iter=${iter}: rc=${rc}'
		assert stream_synchronize(stream) == 0
		q4kv_device_to_host(cur_run.data, d_streams, u64(cur_run.len) * 4)
		// Canary OOB check
		for c in 0 .. canary_n {
			assert cur_run[hc_hidden + c] == canary_val, 'ple_inject_slot_f32 canary corrupted at ${c}'
		}
		if iter == 0 {
			first_run = cur_run.clone()
			mut max_ref_err := f32(0.0)
			for i in 0 .. hc_hidden {
				err := f32(math.abs(cur_run[i] - ref_streams[i]))
				if err > max_ref_err {
					max_ref_err = err
				}
			}
			assert max_ref_err < 2e-3, 'ple_inject_slot_f32 CPU FP32 parity failed: max_err=${max_ref_err}'
		} else {
			for i in 0 .. hc_hidden {
				assert cur_run[i] == first_run[i], 'ple_inject_slot_f32 non-deterministic at iter=${iter} idx=${i}: ${cur_run[i]} vs ${first_run[i]}'
			}
		}
	}
}

// --- Shared helpers (ffi_full_coverage_gpu_test.v) ---

fn q4kv_fc_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4kv_fc_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

fn q4kv_fc_is_finite(v f32) bool {
	return !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
}

fn q4kv_fc_poison_f32(n int) []f32 {
	nan_val := math.f32_from_bits(u32(0x7fc0dead))
	return []f32{len: n, init: nan_val}
}

fn q4kv_fc_poison_u16(n int) []u16 {
	return []u16{len: n, init: u16(0x7e01)} // FP16/BF16 NaN sentinel
}

fn q4kv_fc_alloc_copy_u16(host []u16) voidptr {
	bytes := u64(host.len) * 2
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return d
}

fn q4kv_fc_alloc_copy_f32(host []f32) &f32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &f32(d) }
}

fn q4kv_fc_alloc_copy_i32(host []i32) &i32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &i32(d) }
}

fn q4kv_fc_alloc_zero(bytes u64, stream Stream) voidptr {
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memset_async(d, 0, bytes, stream) != 0 {
		panic('memset_async failed')
	}
	return d
}

// =============================================================================
// Attention, QSA, PLE & GR-mix prefill cross-coverage (from ffi_full_coverage_gpu_test.v)
// =============================================================================

fn test_gpu_fc_attn_qsa_ple_and_grmix_prefill() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	// 36. attn_cluster_decode_f16 (seq_len=4, nqh=4, nkvh=2, hd=64)
	seq_len := 4
	nqh := 4
	nkvh := 2
	hd := 64
	mut h_q := []u16{len: nqh * hd, init: q4kv_fc_f32_to_f16(0.2)}
	mut h_k := []u16{len: seq_len * nkvh * hd, init: q4kv_fc_f32_to_f16(0.1)}
	mut h_v := []u16{len: seq_len * nkvh * hd}
	for t in 0 .. seq_len {
		for hh in 0 .. nkvh {
			for d in 0 .. hd {
				h_v[(t * nkvh + hh) * hd + d] = q4kv_fc_f32_to_f16(f32(t + 1) * 0.25)
			}
		}
	}
	d_q := q4kv_fc_alloc_copy_u16(h_q)
	d_k := q4kv_fc_alloc_copy_u16(h_k)
	d_v := q4kv_fc_alloc_copy_u16(h_v)
	d_aout := q4kv_fc_alloc_copy_u16(q4kv_fc_poison_u16(nqh * hd))
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_v)
		free_device(d_aout)
	}
	assert attn_cluster_decode_f16(d_aout, d_q, d_k, d_v, unsafe { nil }, seq_len, nqh, nkvh, hd, f32(1.0 / math.sqrt(f64(hd))), voidptr(stream)) == 0
	assert stream_synchronize(stream) == 0
	mut h_aout := []u16{len: nqh * hd}
	assert memcpy_sync(h_aout.data, d_aout, u64(h_aout.len) * 2, 2) == 0
	// Uniform K => uniform softmax weights => output = mean(0.25, 0.5, 0.75, 1.0) = 0.625
	for i in 0 .. h_aout.len {
		got := q4kv_fc_f16_to_f32(h_aout[i])
		assert q4kv_fc_is_finite(got) && math.abs(f64(got - 0.625)) < 0.03, 'attn_cluster_decode mismatch at ${i}: got=${got}'
	}

	// 37. gr_apply_and_norm_inject_prefill_f32 (rows >= 16 to exercise MMA prefill path)
	gr_rows := 16
	gr_h := 64
	gr_m := 4
	gr_kh := gr_m * gr_h
	mut h_st := []f32{len: gr_rows * gr_kh, init: f32(0.5)}
	mut h_sub := []u16{len: gr_rows * gr_h, init: q4kv_fc_f32_to_f16(0.25)}
	mut h_pp := []f32{len: gr_rows * gr_m, init: f32(1.0)}
	mut h_nw := []u16{len: gr_kh, init: q4kv_fc_f32_to_f16(1.0)}
	mut h_iw := []u16{len: gr_m * gr_kh, init: q4kv_fc_f32_to_f16(0.05)}
	d_st := q4kv_fc_alloc_copy_f32(h_st)
	d_sub := q4kv_fc_alloc_copy_u16(h_sub)
	d_pp := q4kv_fc_alloc_copy_f32(h_pp)
	d_nw := q4kv_fc_alloc_copy_u16(h_nw)
	d_iw := q4kv_fc_alloc_copy_u16(h_iw)
	d_pout := q4kv_fc_alloc_copy_f32(q4kv_fc_poison_f32(gr_rows * gr_m))
	defer {
		free_device(voidptr(d_st))
		free_device(d_sub)
		free_device(voidptr(d_pp))
		free_device(d_nw)
		free_device(d_iw)
		free_device(voidptr(d_pout))
	}
	assert gr_apply_and_norm_inject_prefill_f32(d_st, d_sub, d_pp, d_nw, d_iw, 0, f32(1e-6), d_pout, i32(gr_rows), i32(gr_h), i32(gr_m), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_pout := []f32{len: gr_rows * gr_m}
	assert memcpy_sync(h_pout.data, voidptr(d_pout), u64(h_pout.len) * 4, 2) == 0
	for i in 0 .. h_pout.len {
		assert q4kv_fc_is_finite(h_pout[i]), 'gr_apply_and_norm_inject_prefill_f32 non-finite at ${i}'
	}

	// 38, 39: ple_inject_verify_batch_f32 followed by ple_commit_verify_offset_f32
	ple_bsz := 2
	ple_rps := 2
	ple_h := 64
	ple_m := 4
	ple_k := 4
	ple_dil := 1
	ple_mslots := 2
	ple_tot := ple_bsz * ple_rps
	hc_h := ple_m * ple_h
	conv_win := 4
	d_ple_st := q4kv_fc_alloc_copy_f32([]f32{len: ple_tot * hc_h, init: f32(0.5)})
	d_ple_key := q4kv_fc_alloc_copy_u16([]u16{len: ple_tot * hc_h, init: q4kv_fc_f32_to_f16(0.2)})
	d_ple_val := q4kv_fc_alloc_copy_u16([]u16{len: ple_tot * ple_h, init: q4kv_fc_f32_to_f16(0.3)})
	d_ple_nk := q4kv_fc_alloc_copy_u16([]u16{len: hc_h, init: q4kv_fc_f32_to_f16(1.0)})
	d_ple_nq := q4kv_fc_alloc_copy_u16([]u16{len: hc_h, init: q4kv_fc_f32_to_f16(1.0)})
	d_ple_nc := q4kv_fc_alloc_copy_u16([]u16{len: hc_h, init: q4kv_fc_f32_to_f16(1.0)})
	d_ple_cw := q4kv_fc_alloc_copy_u16([]u16{len: hc_h * ple_k, init: q4kv_fc_f32_to_f16(0.25)})
	d_ple_cs := q4kv_fc_alloc_zero(u64(ple_mslots * (ple_k * ple_dil + 1) * hc_h) * 4, stream)
	d_ple_sl := q4kv_fc_alloc_copy_i32([i32(0), i32(1)])
	d_pconv := q4kv_fc_alloc_copy_f32(q4kv_fc_poison_f32(conv_win * hc_h))
	mut h_pstage := []f32{len: conv_win * hc_h}
	for i in 0 .. h_pstage.len {
		h_pstage[i] = f32(i % 17) * 0.1 + 0.5
	}
	d_pstage := q4kv_fc_alloc_copy_f32(h_pstage)
	defer {
		free_device(voidptr(d_ple_st))
		free_device(d_ple_key)
		free_device(d_ple_val)
		free_device(d_ple_nk)
		free_device(d_ple_nq)
		free_device(d_ple_nc)
		free_device(d_ple_cw)
		free_device(d_ple_cs)
		free_device(voidptr(d_ple_sl))
		free_device(voidptr(d_pconv))
		free_device(voidptr(d_pstage))
	}
	// Cold unpopulated stream must fail closed.
	cold_s := stream_create_non_blocking()
	assert ple_commit_verify_offset_f32(voidptr(d_pconv), voidptr(d_pstage), 2, i32(conv_win), i32(hc_h), 1, cold_s) != 0
	stream_destroy(cold_s)

	assert ple_inject_verify_batch_f32(d_ple_st, d_ple_key, d_ple_val, d_ple_nk, d_ple_nq, d_ple_nc, d_ple_cw, unsafe { &f32(d_ple_cs) }, d_ple_sl, i32(ple_bsz), i32(ple_rps), i32(ple_h), i32(ple_m), i32(ple_k), i32(ple_dil), i32(ple_mslots), f32(1e-6), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_ple_st := []f32{len: ple_tot * hc_h}
	assert memcpy_sync(h_ple_st.data, voidptr(d_ple_st), u64(h_ple_st.len) * 4, 2) == 0
	mut ple_st_changed := false
	for i in 0 .. h_ple_st.len {
		assert q4kv_fc_is_finite(h_ple_st[i]), 'ple_inject_verify_batch_f32 non-finite at ${i}'
		if math.abs(h_ple_st[i] - 0.5) > 1e-4 {
			ple_st_changed = true
		}
	}
	assert ple_st_changed, 'ple_inject_verify_batch_f32 output remained unchanged'

	assert ple_commit_verify_offset_f32(voidptr(d_pconv), voidptr(d_pstage), 2, i32(conv_win), i32(hc_h), 1, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_pconv_out := []f32{len: conv_win * hc_h}
	assert memcpy_sync(h_pconv_out.data, voidptr(d_pconv), u64(h_pconv_out.len) * 4, 2) == 0
	mut gn_nonzero := 0
	for t in 0 .. conv_win {
		src := 2 + t
		for c in 0 .. hc_h {
			v := h_pconv_out[t * hc_h + c]
			assert q4kv_fc_is_finite(v), 'ple_commit_verify_offset_f32 non-finite at (${t},${c})'
			if src < conv_win {
				exp := h_pstage[src * hc_h + c]
				assert math.abs(v - exp) < 1e-6, 'ple_commit_verify_offset_f32 stage mismatch at (${t},${c}): ${v} vs ${exp}'
			} else if math.abs(v) > 1e-4 {
				gn_nonzero++
			}
		}
	}
	assert gn_nonzero > 0, 'ple_commit_verify_offset_f32 produced all-zero committed gn rows'

	// 40, 41, 42: qsa_repool_nvfp4_f16, nvfp4_paged_attn_wide_verify, nvfp4_paged_attn_wide_verify_gated
	page_sz := 16
	num_pages := 2
	max_blocks := 2
	wv_nqh := 4
	wv_nkvh := 2
	wv_hd := 128
	wv_rows := 2
	kv_packed_bytes := u64(num_pages * page_sz * wv_nkvh * (wv_hd / 2))
	kv_scale_bytes := u64(num_pages * page_sz * wv_nkvh * (wv_hd / 16))
	kv_mean_bytes := u64(num_pages * wv_nkvh * wv_hd * 2)
	d_knv := q4kv_fc_alloc_zero(kv_packed_bytes, stream)
	d_ksc := q4kv_fc_alloc_zero(kv_scale_bytes, stream)
	d_kmn := q4kv_fc_alloc_zero(kv_mean_bytes, stream)
	d_vnv := q4kv_fc_alloc_zero(kv_packed_bytes, stream)
	d_vsc := q4kv_fc_alloc_zero(kv_scale_bytes, stream)
	d_bt := q4kv_fc_alloc_copy_i32([i32(0), i32(1)])
	d_qsa_pool := q4kv_fc_alloc_copy_u16(q4kv_fc_poison_u16(max_blocks * wv_nkvh * wv_hd * 2))
	defer {
		free_device(d_knv)
		free_device(d_ksc)
		free_device(d_kmn)
		free_device(d_vnv)
		free_device(d_vsc)
		free_device(voidptr(d_bt))
		free_device(d_qsa_pool)
	}
	assert qsa_repool_nvfp4_f16(d_knv, d_ksc, d_kmn, unsafe { nil }, unsafe { nil }, d_bt, d_qsa_pool, 0, i32(page_sz), i32(max_blocks), i32(wv_nkvh), i32(wv_hd), i32(page_sz), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_qsa := []u16{len: max_blocks * wv_nkvh * wv_hd * 2}
	assert memcpy_sync(h_qsa.data, d_qsa_pool, u64(h_qsa.len) * 2, 2) == 0
	for i in 0 .. 128 {
		assert q4kv_fc_is_finite(q4kv_fc_f16_to_f32(h_qsa[i])), 'qsa_repool_nvfp4_f16 non-finite at ${i}'
	}

	// Build minimal EsGraphDesc on host for nvfp4_paged_attn_wide_verify & gated
	d_seq_lens := q4kv_fc_alloc_copy_i32([i32(page_sz)])
	d_wq := q4kv_fc_alloc_copy_u16([]u16{len: wv_rows * wv_nqh * wv_hd, init: q4kv_fc_f32_to_f16(0.2)})
	d_wout := q4kv_fc_alloc_copy_u16(q4kv_fc_poison_u16(wv_rows * wv_nqh * wv_hd))
	d_wgate := q4kv_fc_alloc_copy_u16([]u16{len: wv_rows * wv_nqh * wv_hd, init: q4kv_fc_f32_to_f16(0.5)})
	d_wsuh := q4kv_fc_alloc_copy_u16([]u16{len: wv_nqh * wv_hd, init: q4kv_fc_f32_to_f16(1.0)})
	d_whad := q4kv_fc_alloc_copy_u16(q4kv_fc_poison_u16(wv_rows * wv_nqh * wv_hd))
	h_desc := C.EsGraphDesc{
		active_rows:     i32(1)
		bucket_rows:     i32(1)
		max_seq_pages:   i32(max_blocks)
		extra_tokens:    i32(0)
		d_cache_seqlens: d_seq_lens
		d_block_table:   d_bt
		d_row_ids:       unsafe { nil }
	}
	defer {
		free_device(voidptr(d_seq_lens))
		free_device(d_wq)
		free_device(d_wout)
		free_device(d_wgate)
		free_device(d_wsuh)
		free_device(d_whad)
	}
	assert nvfp4_paged_attn_wide_verify(d_wq, d_knv, d_ksc, d_kmn, d_vnv, d_vsc, unsafe { nil }, unsafe { nil }, &h_desc, d_wout, i32(wv_nqh), i32(wv_nkvh), i32(wv_hd), i32(page_sz), f32(1.0 / math.sqrt(f64(wv_hd))), unsafe { nil }, 0, 0, i32(wv_rows), stream) == 0
	assert nvfp4_paged_attn_wide_verify_gated(d_wq, d_knv, d_ksc, d_kmn, d_vnv, d_vsc, unsafe { nil }, unsafe { nil }, &h_desc, d_wgate, d_wsuh, d_whad, i32(wv_nqh), i32(wv_nkvh), i32(wv_hd), i32(page_sz), f32(1.0 / math.sqrt(f64(wv_hd))), unsafe { nil }, 0, 0, i32(wv_rows), stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_wout := []u16{len: wv_rows * wv_nqh * wv_hd}
	mut h_whad := []u16{len: wv_rows * wv_nqh * wv_hd}
	assert memcpy_sync(h_wout.data, d_wout, u64(h_wout.len) * 2, 2) == 0
	assert memcpy_sync(h_whad.data, d_whad, u64(h_whad.len) * 2, 2) == 0
	for i in 0 .. h_wout.len {
		assert q4kv_fc_is_finite(q4kv_fc_f16_to_f32(h_wout[i])), 'nvfp4_paged_attn_wide_verify non-finite at ${i}'
		assert q4kv_fc_is_finite(q4kv_fc_f16_to_f32(h_whad[i])), 'nvfp4_paged_attn_wide_verify_gated non-finite at ${i}'
	}
}

// =============================================================================
// Source section: ffi_wave222a_gpu_test.v
// =============================================================================

fn w222a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w222a_f16_to_f32(h u16) f32 {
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

fn w222a_rel_l2(got []u16, want []u16, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w222a_f16_to_f32(got[i]))
		w := f64(w222a_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave222a ${label} non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w222a_poison_buf_async(d_ptr voidptr, n int, canary_n int, canary_h u16, stream voidptr) {
	f16_qnan := u16(0x7E00)
	mut p := []u16{len: n + canary_n, init: f16_qnan}
	for i in 0 .. canary_n {
		p[n + i] = canary_h
	}
	assert memcpy_async(d_ptr, p.data, u64(p.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn w222a_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave222a ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn w222a_run_case(rows int, q_n int, k_n int, v_n int, k int, head_dim int, bpw int, cb int, seed_init u32) {
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	canary_n := 64
	canary_h := u16(0xCAFE)
	half_q := q_n / 2
	num_heads := half_q / head_dim

	mut seed := seed_init
	mut h_x := []u16{len: rows * k}
	for i in 0 .. h_x.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_x[i] = w222a_f32_to_f16(val)
	}

	q_trellis_u32 := (k / 16) * (q_n / 16) * bpw * 8
	k_trellis_u32 := (k / 16) * (k_n / 16) * bpw * 8
	v_trellis_u32 := (k / 16) * (v_n / 16) * bpw * 8

	mut h_tq := []u32{len: q_trellis_u32}
	for i in 0 .. h_tq.len {
		seed = seed * 1664525 + 1013904223
		h_tq[i] = seed
	}
	mut h_tk := []u32{len: k_trellis_u32}
	for i in 0 .. h_tk.len {
		seed = seed * 1664525 + 1013904223
		h_tk[i] = seed
	}
	mut h_tv := []u32{len: v_trellis_u32}
	for i in 0 .. h_tv.len {
		seed = seed * 1664525 + 1013904223
		h_tv[i] = seed
	}

	pos_one := w222a_f32_to_f16(1.0)
	neg_one := w222a_f32_to_f16(-1.0)
	mut h_suh := []u16{len: k}
	for i in 0 .. k {
		seed = seed * 1664525 + 1013904223
		h_suh[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_q := []u16{len: q_n}
	for i in 0 .. q_n {
		seed = seed * 1664525 + 1013904223
		h_svh_q[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_k := []u16{len: k_n}
	for i in 0 .. k_n {
		seed = seed * 1664525 + 1013904223
		h_svh_k[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_v := []u16{len: v_n}
	for i in 0 .. v_n {
		seed = seed * 1664525 + 1013904223
		h_svh_v[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_tq := malloc_device(u64(h_tq.len) * 4) or { panic(err) }
	d_tk := malloc_device(u64(h_tk.len) * 4) or { panic(err) }
	d_tv := malloc_device(u64(h_tv.len) * 4) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_svh_q := malloc_device(u64(h_svh_q.len) * 2) or { panic(err) }
	d_svh_k := malloc_device(u64(h_svh_k.len) * 2) or { panic(err) }
	d_svh_v := malloc_device(u64(h_svh_v.len) * 2) or { panic(err) }
	d_work := malloc_device(u64(rows * k) * 2) or { panic(err) }
	d_ref_q := malloc_device(u64(rows * q_n) * 2) or { panic(err) }
	d_ref_k := malloc_device(u64(rows * k_n) * 2) or { panic(err) }
	d_ref_v := malloc_device(u64(rows * v_n) * 2) or { panic(err) }
	d_q_out := malloc_device(u64(rows * half_q + canary_n) * 2) or { panic(err) }
	d_g_out := malloc_device(u64(rows * half_q + canary_n) * 2) or { panic(err) }
	d_k_out := malloc_device(u64(rows * k_n + canary_n) * 2) or { panic(err) }
	d_v_out := malloc_device(u64(rows * v_n + canary_n) * 2) or { panic(err) }
	assert d_x != unsafe { nil } && d_tq != unsafe { nil } && d_tk != unsafe { nil }
		&& d_tv != unsafe { nil } && d_suh != unsafe { nil } && d_svh_q != unsafe { nil }
		&& d_svh_k != unsafe { nil } && d_svh_v != unsafe { nil } && d_work != unsafe { nil }
		&& d_ref_q != unsafe { nil } && d_ref_k != unsafe { nil } && d_ref_v != unsafe { nil }
		&& d_q_out != unsafe { nil } && d_g_out != unsafe { nil } && d_k_out != unsafe { nil }
		&& d_v_out != unsafe { nil }
	defer {
		free_device(d_x)
		free_device(d_tq)
		free_device(d_tk)
		free_device(d_tv)
		free_device(d_suh)
		free_device(d_svh_q)
		free_device(d_svh_k)
		free_device(d_svh_v)
		free_device(d_work)
		free_device(d_ref_q)
		free_device(d_ref_k)
		free_device(d_ref_v)
		free_device(d_q_out)
		free_device(d_g_out)
		free_device(d_k_out)
		free_device(d_v_out)
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_tq, h_tq.data, u64(h_tq.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_tk, h_tk.data, u64(h_tk.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_tv, h_tv.data, u64(h_tv.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device,
		stream) == 0
	assert memcpy_async(d_svh_q, h_svh_q.data, u64(h_svh_q.len) * 2, cuda_memcpy_host_to_device,
		stream) == 0
	assert memcpy_async(d_svh_k, h_svh_k.data, u64(h_svh_k.len) * 2, cuda_memcpy_host_to_device,
		stream) == 0
	assert memcpy_async(d_svh_v, h_svh_v.data, u64(h_svh_v.len) * 2, cuda_memcpy_host_to_device,
		stream) == 0
	assert stream_synchronize(stream) == 0

	// Reference outputs via standalone gemv_exl3_had
	assert gemv_exl3_had(d_x, d_tq, d_suh, d_svh_q, d_work, d_ref_q, i32(rows), i32(k), i32(q_n),
		i32(bpw), i32(cb), stream) == 0
	assert gemv_exl3_had(d_x, d_tk, d_suh, d_svh_k, d_work, d_ref_k, i32(rows), i32(k), i32(k_n),
		i32(bpw), i32(cb), stream) == 0
	assert gemv_exl3_had(d_x, d_tv, d_suh, d_svh_v, d_work, d_ref_v, i32(rows), i32(k), i32(v_n),
		i32(bpw), i32(cb), stream) == 0

	mut ref_qg := []u16{len: rows * q_n}
	mut ref_k := []u16{len: rows * k_n}
	mut ref_v := []u16{len: rows * v_n}
	assert memcpy_async(ref_qg.data, d_ref_q, u64(ref_qg.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(ref_k.data, d_ref_k, u64(ref_k.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(ref_v.data, d_ref_v, u64(ref_v.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert stream_synchronize(stream) == 0

	mut ref_q := []u16{len: rows * half_q}
	mut ref_g := []u16{len: rows * half_q}
	for r in 0 .. rows {
		for h in 0 .. num_heads {
			for d in 0 .. head_dim {
				ref_q[r * half_q + h * head_dim + d] = ref_qg[r * q_n + (2 * h) * head_dim + d]
				ref_g[r * half_q + h * head_dim + d] = ref_qg[r * q_n + (2 * h + 1) * head_dim + d]
			}
		}
	}

	// Eager run with Law 33 NaN poisoning + trailing canaries
	w222a_poison_buf_async(d_q_out, rows * half_q, canary_n, canary_h, stream)
	w222a_poison_buf_async(d_g_out, rows * half_q, canary_n, canary_h, stream)
	w222a_poison_buf_async(d_k_out, rows * k_n, canary_n, canary_h, stream)
	w222a_poison_buf_async(d_v_out, rows * v_n, canary_n, canary_h, stream)

	assert gemv_exl3_had_qkv_deinterleave(d_x, d_tq, d_suh, d_svh_q, d_q_out, d_g_out, i32(q_n),
		i32(bpw), i32(head_dim), d_tk, d_suh, d_svh_k, d_k_out, i32(k_n), i32(bpw), d_tv, d_suh,
		d_svh_v, d_v_out, i32(v_n), i32(bpw), i32(rows), i32(k), i32(cb), stream) == 0

	mut eager_q := []u16{len: rows * half_q + canary_n}
	mut eager_g := []u16{len: rows * half_q + canary_n}
	mut eager_k := []u16{len: rows * k_n + canary_n}
	mut eager_v := []u16{len: rows * v_n + canary_n}
	assert memcpy_async(eager_q.data, d_q_out, u64(eager_q.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_g.data, d_g_out, u64(eager_g.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_k.data, d_k_out, u64(eager_k.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_v.data, d_v_out, u64(eager_v.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert stream_synchronize(stream) == 0

	tag := 'r${rows}_bx${(q_n >> 7) + (k_n >> 7) + (v_n >> 7)}'
	w222a_check_canaries(eager_q, rows * half_q, canary_n, canary_h, '${tag}_q')
	w222a_check_canaries(eager_g, rows * half_q, canary_n, canary_h, '${tag}_g')
	w222a_check_canaries(eager_k, rows * k_n, canary_n, canary_h, '${tag}_k')
	w222a_check_canaries(eager_v, rows * v_n, canary_n, canary_h, '${tag}_v')

	assert w222a_rel_l2(eager_q, ref_q, rows * half_q, '${tag}_q') < 1e-3
	assert w222a_rel_l2(eager_g, ref_g, rows * half_q, '${tag}_g') < 1e-3
	assert w222a_rel_l2(eager_k, ref_k, rows * k_n, '${tag}_k') < 1e-3
	assert w222a_rel_l2(eager_v, ref_v, rows * v_n, '${tag}_v') < 1e-3

	// Same-stream CUDA graph capture + 10 replays
	assert stream_begin_capture(stream) == 0
	assert gemv_exl3_had_qkv_deinterleave(d_x, d_tq, d_suh, d_svh_q, d_q_out, d_g_out, i32(q_n),
		i32(bpw), i32(head_dim), d_tk, d_suh, d_svh_k, d_k_out, i32(k_n), i32(bpw), d_tv, d_suh,
		d_svh_v, d_v_out, i32(v_n), i32(bpw), i32(rows), i32(k), i32(cb), stream) == 0
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	mut rep_q := []u16{len: rows * half_q + canary_n}
	mut rep_g := []u16{len: rows * half_q + canary_n}
	mut rep_k := []u16{len: rows * k_n + canary_n}
	mut rep_v := []u16{len: rows * v_n + canary_n}
	for rep in 0 .. 10 {
		w222a_poison_buf_async(d_q_out, rows * half_q, canary_n, canary_h, stream)
		w222a_poison_buf_async(d_g_out, rows * half_q, canary_n, canary_h, stream)
		w222a_poison_buf_async(d_k_out, rows * k_n, canary_n, canary_h, stream)
		w222a_poison_buf_async(d_v_out, rows * v_n, canary_n, canary_h, stream)

		assert graph_launch(ex, stream) == 0
		assert memcpy_async(rep_q.data, d_q_out, u64(rep_q.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_g.data, d_g_out, u64(rep_g.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_k.data, d_k_out, u64(rep_k.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_v.data, d_v_out, u64(rep_v.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0

		w222a_check_canaries(rep_q, rows * half_q, canary_n, canary_h, '${tag}_rep${rep}_q')
		w222a_check_canaries(rep_g, rows * half_q, canary_n, canary_h, '${tag}_rep${rep}_g')
		w222a_check_canaries(rep_k, rows * k_n, canary_n, canary_h, '${tag}_rep${rep}_k')
		w222a_check_canaries(rep_v, rows * v_n, canary_n, canary_h, '${tag}_rep${rep}_v')

		for i in 0 .. rows * half_q {
			assert rep_q[i] == eager_q[i], 'wave222a ${tag} q replay bit drift rep=${rep} idx=${i}'
			assert rep_g[i] == eager_g[i], 'wave222a ${tag} g replay bit drift rep=${rep} idx=${i}'
		}
		for i in 0 .. rows * k_n {
			assert rep_k[i] == eager_k[i], 'wave222a ${tag} k replay bit drift rep=${rep} idx=${i}'
		}
		for i in 0 .. rows * v_n {
			assert rep_v[i] == eager_v[i], 'wave222a ${tag} v replay bit drift rep=${rep} idx=${i}'
		}
	}
}

fn test_gpu_wave222a_qsa_proj_sk_cap_lift_rows4_8_parity_and_graph() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// blocks_x = 64 (q_n=6144 -> 48, k_n=1024 -> 8, v_n=1024 -> 8)
	w222a_run_case(4, 6144, 1024, 1024, 4096, 128, 4, 1, u32(0x222A0001))
	w222a_run_case(8, 6144, 1024, 1024, 4096, 128, 4, 1, u32(0x222A0002))
	// blocks_x = 80 (q_n=8192 -> 64, k_n=1024 -> 8, v_n=1024 -> 8)
	w222a_run_case(4, 8192, 1024, 1024, 4096, 128, 4, 1, u32(0x222A0003))
	w222a_run_case(8, 8192, 1024, 1024, 4096, 128, 4, 1, u32(0x222A0004))
}

// =============================================================================
// Source section: ffi_wave228_gpu_test.v
// =============================================================================

fn w228_f32_to_bf16(v f32) u16 {
	bits := math.f32_bits(v)
	return u16(bits >> 16)
}

fn w228_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn w228_f16_to_f32(h u16) f32 {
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
		return math.f32_from_bits(sign | (u32(e + 127) << 23) | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | 0x7F800000 | (mant << 13))
	}
	return math.f32_from_bits(sign | (u32(exp - 15 + 127) << 23) | (mant << 13))
}

fn w228_compute_ngram_row_ids(token_history []i64, ngram_size int, heads_per_ngram int, num_heads int, eos_token_id i64, head_vocab_sizes []i64, head_offsets []i64, layer_multipliers []i64) []i64 {
	ctx := ngram_size - 1
	total_len := token_history.len
	out_len := total_len - ctx
	mut prev_eos := []i64{len: total_len, init: i64(-1)}
	mut last_eos := i64(-1)
	for pos := 0; pos < total_len; pos++ {
		prev_eos[pos] = last_eos
		if token_history[pos] == eos_token_id {
			last_eos = i64(pos)
		}
	}
	mut out := []i64{len: out_len * num_heads}
	for t := 0; t < out_len; t++ {
		pos := ctx + t
		pos_in_seg := i64(pos) - (prev_eos[pos] + 1)
		for ngram := 2; ngram <= ngram_size; ngram++ {
			lo := (ngram - 2) * heads_per_ngram
			hi := lo + heads_per_ngram
			mut mixed := token_history[pos] * layer_multipliers[0]
			for s := 1; s < ngram; s++ {
				src_tok := if pos_in_seg >= i64(s) && pos >= s {
					token_history[pos - s]
				} else {
					eos_token_id
				}
				mixed ^= src_tok * layer_multipliers[s]
			}
			for h := lo; h < hi && h < head_vocab_sizes.len && h < head_offsets.len; h++ {
				sz := head_vocab_sizes[h]
				mut rem := if sz > 0 { mixed % sz } else { i64(0) }
				if rem < 0 {
					rem += sz
				}
				out[t * num_heads + h] = rem + head_offsets[h]
			}
		}
	}
	return out
}

fn test_wave228_ple_ngram_gather_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	ngram_size := 3
	ctx := ngram_size - 1
	heads_per_ngram := 8
	num_heads := 16
	head_dim := 160
	eos_token_id := i64(248044)
	rows_per_head := i64(64)
	total_rows := rows_per_head * i64(num_heads)
	max_slots := 16

	mut head_vocab_sizes := []i64{len: num_heads, init: rows_per_head}
	mut head_offsets := []i64{len: num_heads}
	for h := 0; h < num_heads; h++ {
		head_offsets[h] = i64(h) * rows_per_head
	}
	layer_multipliers := [i64(1000003), i64(1000033), i64(1000037)]

	// Deterministic BF16 table with distinct values per (row, d).
	mut h_table := []u16{len: int(total_rows) * head_dim}
	for row := 0; row < int(total_rows); row++ {
		for d := 0; d < head_dim; d++ {
			val := f32(((row * 31 + d * 7) % 1024) - 512) * 0.015625
			h_table[row * head_dim + d] = w228_f32_to_bf16(val)
		}
	}

	d_table := malloc_device(u64(h_table.len) * 2) or { panic('malloc d_table failed') }
	d_ho := malloc_device(u64(head_offsets.len) * 8) or { panic('malloc d_ho failed') }
	d_hv := malloc_device(u64(head_vocab_sizes.len) * 8) or { panic('malloc d_hv failed') }
	d_lm := malloc_device(u64(layer_multipliers.len) * 8) or { panic('malloc d_lm failed') }
	d_hist := malloc_device(u64(max_slots * ctx) * 4) or { panic('malloc d_hist failed') }
	defer {
		free_device(d_table)
		free_device(d_ho)
		free_device(d_hv)
		free_device(d_lm)
		free_device(d_hist)
	}

	memcpy_async(d_table, h_table.data, u64(h_table.len) * 2, cuda_memcpy_host_to_device, stream)
	memcpy_async(d_ho, head_offsets.data, u64(head_offsets.len) * 8, cuda_memcpy_host_to_device, stream)
	memcpy_async(d_hv, head_vocab_sizes.data, u64(head_vocab_sizes.len) * 8, cuda_memcpy_host_to_device, stream)
	memcpy_async(d_lm, layer_multipliers.data, u64(layer_multipliers.len) * 8, cuda_memcpy_host_to_device, stream)
	assert stream_synchronize(stream) == 0

	canary_len := 64
	for rows in [1, 4, 8] {
		out_elems := rows * num_heads * head_dim
		total_out_u16 := out_elems + canary_len
		d_toks := malloc_device(u64(rows) * 4) or { panic('malloc d_toks failed') }
		d_slots := malloc_device(u64(rows) * 4) or { panic('malloc d_slots failed') }
		d_out := malloc_device(u64(total_out_u16) * 2) or { panic('malloc d_out failed') }

		// Initialize slot history (mix of EOS and non-EOS tokens across slots).
		mut host_hist := []i32{len: max_slots * ctx, init: i32(eos_token_id)}
		mut h_slots := []i32{len: rows}
		for r := 0; r < rows; r++ {
			slot := r * 2 // non-contiguous slots to test slot indexing
			h_slots[r] = i32(slot)
			if r % 2 == 1 {
				host_hist[slot * ctx + 0] = i32(eos_token_id)
				host_hist[slot * ctx + 1] = i32(100 + r)
			}
		}
		memcpy_async(d_slots, h_slots.data, u64(rows) * 4, cuda_memcpy_host_to_device, stream)
		memcpy_async(d_hist, host_hist.data, u64(host_hist.len) * 4, cuda_memcpy_host_to_device, stream)
		assert stream_synchronize(stream) == 0

		// 3 consecutive decode steps verifying in-place d_slot_tok_hist shifting.
		mut last_eager_out := []u16{len: total_out_u16}
		mut last_step_toks := []i32{len: rows}
		mut last_step_hist_before := host_hist.clone()

		for step := 0; step < 3; step++ {
			last_step_hist_before = host_hist.clone()
			mut h_toks := []i32{len: rows}
			for r := 0; r < rows; r++ {
				h_toks[r] = i32(500 + step * 37 + r * 13)
			}
			last_step_toks = h_toks.clone()
			memcpy_async(d_toks, h_toks.data, u64(rows) * 4, cuda_memcpy_host_to_device, stream)

			// Law 33: NaN poison + trailing canary on same stream.
			mut poison := []u16{len: total_out_u16, init: u16(0x7E00)}
			for c := 0; c < canary_len; c++ {
				poison[out_elems + c] = u16(0xCAFE)
			}
			memcpy_async(d_out, poison.data, u64(total_out_u16) * 2, cuda_memcpy_host_to_device, stream)

			rc := ple_ngram_gather_f16(unsafe { &i32(d_toks) }, unsafe { &i32(d_slots) },
				unsafe { &i32(d_hist) }, d_table, unsafe { &i64(d_ho) }, unsafe { &i64(d_hv) },
				unsafe { &i64(d_lm) }, d_out, i32(rows), i32(ngram_size), i32(heads_per_ngram),
				i32(num_heads), i32(head_dim), total_rows, eos_token_id, 1, stream)
			assert rc == 0

			mut h_out := []u16{len: total_out_u16}
			memcpy_async(h_out.data, d_out, u64(total_out_u16) * 2, cuda_memcpy_device_to_host, stream)
			assert stream_synchronize(stream) == 0

			// Verify trailing canaries intact.
			for c := 0; c < canary_len; c++ {
				assert h_out[out_elems + c] == u16(0xCAFE), 'canary corrupted at rows=${rows} step=${step} c=${c}'
			}

			// Verify bit-exact match against CPU reference & advance host_hist.
			for r := 0; r < rows; r++ {
				slot := int(h_slots[r])
				mut th := []i64{len: ctx + 1}
				for c := 0; c < ctx; c++ {
					th[c] = i64(host_hist[slot * ctx + c])
				}
				th[ctx] = i64(h_toks[r])
				ref_rids := w228_compute_ngram_row_ids(th, ngram_size, heads_per_ngram, num_heads,
					eos_token_id, head_vocab_sizes, head_offsets, layer_multipliers)
				for h := 0; h < num_heads; h++ {
					rid := int(ref_rids[h])
					for d := 0; d < head_dim; d++ {
						got := w228_f16_to_f32(h_out[(r * num_heads + h) * head_dim + d])
						exp := w228_bf16_to_f32(h_table[rid * head_dim + d])
						assert !math.is_nan(f64(got)), 'NaN output at rows=${rows} step=${step} r=${r} h=${h} d=${d}'
						assert math.abs(f64(got - exp)) < 1e-4, 'mismatch rows=${rows} step=${step} r=${r} h=${h} d=${d}: got=${got} exp=${exp}'
					}
				}
				// Shift host_hist identically to GPU kernel.
				for c := 0; c < ctx - 1; c++ {
					host_hist[slot * ctx + c] = host_hist[slot * ctx + c + 1]
				}
				host_hist[slot * ctx + ctx - 1] = h_toks[r]
			}
			last_eager_out = h_out.clone()
		}

		// Verify d_hist on GPU matches host_hist after 3 steps.
		mut gpu_hist_check := []i32{len: max_slots * ctx}
		memcpy_async(gpu_hist_check.data, d_hist, u64(gpu_hist_check.len) * 4, cuda_memcpy_device_to_host, stream)
		assert stream_synchronize(stream) == 0
		for i := 0; i < host_hist.len; i++ {
			assert gpu_hist_check[i] == host_hist[i], 'd_hist mismatch at rows=${rows} idx=${i}: got=${gpu_hist_check[i]} exp=${host_hist[i]}'
		}

		// 10 same-stream CUDA-graph replays asserting bit-exactness with last_eager_out.
		assert stream_begin_capture(stream) == 0
		rc_cap := ple_ngram_gather_f16(unsafe { &i32(d_toks) }, unsafe { &i32(d_slots) },
			unsafe { &i32(d_hist) }, d_table, unsafe { &i64(d_ho) }, unsafe { &i64(d_hv) },
			unsafe { &i64(d_lm) }, d_out, i32(rows), i32(ngram_size), i32(heads_per_ngram),
			i32(num_heads), i32(head_dim), total_rows, eos_token_id, 1, stream)
		assert rc_cap == 0
		mut graph := Graph(unsafe { nil })
		mut exec := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &graph, &exec) == 0

		for rep := 0; rep < 10; rep++ {
			// Restore pre-step inputs + poison output on the SAME stream.
			memcpy_async(d_toks, last_step_toks.data, u64(rows) * 4, cuda_memcpy_host_to_device, stream)
			memcpy_async(d_hist, last_step_hist_before.data, u64(last_step_hist_before.len) * 4, cuda_memcpy_host_to_device, stream)
			mut poison := []u16{len: total_out_u16, init: u16(0x7E00)}
			for c := 0; c < canary_len; c++ {
				poison[out_elems + c] = u16(0xCAFE)
			}
			memcpy_async(d_out, poison.data, u64(total_out_u16) * 2, cuda_memcpy_host_to_device, stream)
			assert graph_launch(exec, stream) == 0
			mut h_rep := []u16{len: total_out_u16}
			memcpy_async(h_rep.data, d_out, u64(total_out_u16) * 2, cuda_memcpy_device_to_host, stream)
			assert stream_synchronize(stream) == 0
			for i := 0; i < total_out_u16; i++ {
				assert h_rep[i] == last_eager_out[i], 'graph replay ${rep} mismatch at rows=${rows} i=${i}'
			}
		}

		graph_destroy_pair(graph, exec)
		free_device(d_toks)
		free_device(d_slots)
		free_device(d_out)
	}
}

fn test_gpu_ple_ngram_gather_needle_position_batch_invariance() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	ngram_size := 3
	ctx := ngram_size - 1
	heads_per_ngram := 8
	num_heads := 16
	head_dim := 160
	eos_token_id := i64(248044)
	rows_per_head := i64(64)
	total_rows := rows_per_head * i64(num_heads)
	max_slots := 16
	row_elems := num_heads * head_dim
	canary_len := 64

	mut head_vocab_sizes := []i64{len: num_heads, init: rows_per_head}
	mut head_offsets := []i64{len: num_heads}
	for h in 0 .. num_heads {
		head_offsets[h] = i64(h) * rows_per_head
	}
	layer_multipliers := [i64(1000003), i64(1000033), i64(1000037)]
	mut h_table := []u16{len: int(total_rows) * head_dim}
	for row := 0; row < int(total_rows); row++ {
		for d := 0; d < head_dim; d++ {
			val := f32(((row * 31 + d * 7) % 1024) - 512) * 0.015625
			h_table[row * head_dim + d] = w228_f32_to_bf16(val)
		}
	}

	d_table := malloc_device(u64(h_table.len) * 2) or { panic(err) }
	d_ho := malloc_device(u64(head_offsets.len) * 8) or { panic(err) }
	d_hv := malloc_device(u64(head_vocab_sizes.len) * 8) or { panic(err) }
	d_lm := malloc_device(u64(layer_multipliers.len) * 8) or { panic(err) }
	d_hist := malloc_device(u64(max_slots * ctx) * 4) or { panic(err) }
	d_toks := malloc_device(u64(8) * 4) or { panic(err) }
	d_slots := malloc_device(u64(8) * 4) or { panic(err) }
	d_out := malloc_device(u64(8 * row_elems + canary_len) * 2) or { panic(err) }
	defer {
		free_device(d_table)
		free_device(d_ho)
		free_device(d_hv)
		free_device(d_lm)
		free_device(d_hist)
		free_device(d_toks)
		free_device(d_slots)
		free_device(d_out)
	}

	assert memcpy_async(d_table, h_table.data, u64(h_table.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ho, head_offsets.data, u64(head_offsets.len) * 8, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_hv, head_vocab_sizes.data, u64(head_vocab_sizes.len) * 8, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_lm, layer_multipliers.data, u64(layer_multipliers.len) * 8, cuda_memcpy_host_to_device, stream) == 0

	needle_tok := i32(777)
	needle_hist0 := i32(42)
	needle_hist1 := i32(99)
	needle_slot := i32(15)

	mut solo_hist := []i32{len: max_slots * ctx, init: i32(eos_token_id)}
	solo_hist[int(needle_slot) * ctx + 0] = needle_hist0
	solo_hist[int(needle_slot) * ctx + 1] = needle_hist1
	mut solo_tok := [needle_tok]
	mut solo_slot := [needle_slot]
	mut solo_poison := []u16{len: row_elems + canary_len, init: u16(0x7E00)}
	for c in 0 .. canary_len {
		solo_poison[row_elems + c] = u16(0xCAFE)
	}
	assert memcpy_async(d_hist, solo_hist.data, u64(solo_hist.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_toks, solo_tok.data, 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_slots, solo_slot.data, 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_out, solo_poison.data, u64(solo_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert ple_ngram_gather_f16(unsafe { &i32(d_toks) }, unsafe { &i32(d_slots) },
		unsafe { &i32(d_hist) }, d_table, unsafe { &i64(d_ho) }, unsafe { &i64(d_hv) },
		unsafe { &i64(d_lm) }, d_out, 1, i32(ngram_size), i32(heads_per_ngram),
		i32(num_heads), i32(head_dim), total_rows, eos_token_id, 1, stream) == 0
	mut ref_out := []u16{len: row_elems + canary_len}
	assert memcpy_async(ref_out.data, d_out, u64(ref_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
	for c in 0 .. canary_len {
		assert ref_out[row_elems + c] == u16(0xCAFE)
	}
	mut solo_th := [i64(needle_hist0), i64(needle_hist1), i64(needle_tok)]
	solo_rids := w228_compute_ngram_row_ids(solo_th, ngram_size, heads_per_ngram, num_heads,
		eos_token_id, head_vocab_sizes, head_offsets, layer_multipliers)
	mut nonzero_cnt := 0
	for h in 0 .. num_heads {
		rid := int(solo_rids[h])
		for d in 0 .. head_dim {
			j := h * head_dim + d
			assert ref_out[j] != u16(0x7E00), 'poison qNaN not overwritten at j=${j}'
			got := w228_f16_to_f32(ref_out[j])
			exp := w228_bf16_to_f32(h_table[rid * head_dim + d])
			assert !math.is_nan(f64(got)) && !math.is_inf(f64(got), 0), 'non-finite solo PLE at j=${j}'
			assert math.abs(f64(got - exp)) < 1e-4, 'solo PLE CPU oracle mismatch j=${j}: got=${got} exp=${exp}'
			if math.abs(f64(got)) > 1e-6 {
				nonzero_cnt++
			}
		}
	}
	assert nonzero_cnt > row_elems / 2, 'unexpectedly sparse solo PLE output: ${nonzero_cnt}'

	for bsz in [2, 4, 8] {
		out_elems := bsz * row_elems
		mut poison := []u16{len: out_elems + canary_len, init: u16(0x7E00)}
		for c in 0 .. canary_len {
			poison[out_elems + c] = u16(0xCAFE)
		}
		mut got_out := []u16{len: out_elems + canary_len}
		for needle_pos in 0 .. bsz {
			mut b_hist := []i32{len: max_slots * ctx, init: i32(eos_token_id)}
			mut b_toks := []i32{len: bsz}
			mut b_slots := []i32{len: bsz}
			mut filler_slot := 0
			for r in 0 .. bsz {
				if r == needle_pos {
					b_toks[r] = needle_tok
					b_slots[r] = needle_slot
					b_hist[int(needle_slot) * ctx + 0] = needle_hist0
					b_hist[int(needle_slot) * ctx + 1] = needle_hist1
				} else {
					b_toks[r] = i32(1200 + bsz * 29 + r * 17)
					b_slots[r] = i32(filler_slot)
					b_hist[filler_slot * ctx + 0] = i32(200 + r)
					b_hist[filler_slot * ctx + 1] = i32(300 + r)
					filler_slot++
				}
			}
			assert memcpy_async(d_hist, b_hist.data, u64(b_hist.len) * 4, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(d_toks, b_toks.data, u64(bsz) * 4, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(d_slots, b_slots.data, u64(bsz) * 4, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(d_out, poison.data, u64(poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert ple_ngram_gather_f16(unsafe { &i32(d_toks) }, unsafe { &i32(d_slots) },
				unsafe { &i32(d_hist) }, d_table, unsafe { &i64(d_ho) }, unsafe { &i64(d_hv) },
				unsafe { &i64(d_lm) }, d_out, i32(bsz), i32(ngram_size), i32(heads_per_ngram),
				i32(num_heads), i32(head_dim), total_rows, eos_token_id, 1, stream) == 0
			assert memcpy_async(got_out.data, d_out, u64(got_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0
			for c in 0 .. canary_len {
				assert got_out[out_elems + c] == u16(0xCAFE)
			}
			for j in 0 .. row_elems {
				assert got_out[needle_pos * row_elems + j] == ref_out[j], 'bsz=${bsz} needle_pos=${needle_pos} j=${j} PLE mismatch'
			}
		}
	}
}
