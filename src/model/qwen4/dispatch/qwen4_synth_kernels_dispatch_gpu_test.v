// Scope: Live CUDA GPU verification for synthesized KV, GDN/ops, and GEMV/MoE dispatchers.
// Targets: dispatch_synth_kv, dispatch_synth_gdn_ops, dispatch_synth_gemv_moe, Qwen4ExpModel.synth_kernels_step_dispatch.
// Invariants: Fail-closed CUDA presence, non-zero inputs, poison+canary guards, device_to_host readbacks, and analytical numerical parity.
module dispatch

import cuda
import model.adapters
import model.qwen4.infra
import math

fn approx_eq_f32(a f32, b f32, tol f32) bool {
	diff := f32(math.abs(f64(a) - f64(b)))
	return diff <= tol
}

fn synth_gpu_alloc(bytes u64) voidptr {
	return cuda.malloc_device(bytes) or { panic('cuda.malloc_device(${bytes}) failed: ${err}') }
}

fn synth_gpu_h2d(dst voidptr, src voidptr, bytes u64, s cuda.Stream) {
	assert cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_host_to_device, s) == 0
	assert cuda.stream_synchronize(s) == 0
}

fn synth_device_to_host(dst voidptr, src voidptr, bytes u64, s cuda.Stream) {
	assert cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_device_to_host, s) == 0
	assert cuda.stream_synchronize(s) == 0
}

fn test_dispatch_synth_kv_live_gpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	s := cuda.Stream(unsafe { nil })

	// 1. Mode 2: kv_shift_rope_f32 exact analytical RoPE rotation parity + OOB canary.
	num_heads := 2
	seq_len := 4
	head_dim := 16
	half_dim := head_dim / 2
	delta_pos := 3
	rope_theta := f32(10000.0)
	n_elems := num_heads * seq_len * head_dim
	canary := f32(98765.25)

	mut h_k := []f32{len: n_elems + 4}
	for i in 0 .. n_elems {
		h_k[i] = f32(((i % 13) - 6)) * f32(0.25) + f32(0.1)
	}
	for c in 0 .. 4 {
		h_k[n_elems + c] = canary
	}
	mut expected_k := h_k.clone()
	for h in 0 .. num_heads {
		for t in 0 .. seq_len {
			base := (h * seq_len + t) * head_dim
			for p in 0 .. half_dim {
				inv_freq := math.pow(f64(rope_theta), -2.0 * f64(p) / f64(head_dim))
				angle := f64(delta_pos) * inv_freq
				c := f32(math.cos(angle))
				sn := f32(math.sin(angle))
				x0 := expected_k[base + p]
				x1 := expected_k[base + p + half_dim]
				expected_k[base + p] = x0 * c - x1 * sn
				expected_k[base + p + half_dim] = x0 * sn + x1 * c
			}
		}
	}

	d_k := synth_gpu_alloc(u64(h_k.len) * 4)
	defer {
		cuda.free_device(d_k)
	}
	synth_gpu_h2d(d_k, h_k.data, u64(h_k.len) * 4, s)

	rc_rope := dispatch_synth_kv(&SynthKvDispatchArgs{
		mode:       2
		k_inout:    unsafe { &f32(d_k) }
		num_heads:  i32(num_heads)
		seq_len:    i32(seq_len)
		head_dim:   i32(head_dim)
		delta_pos:  i32(delta_pos)
		rope_theta: rope_theta
	}, s)
	assert rc_rope == 0
	assert cuda.stream_synchronize(s) == 0

	mut h_k_out := []f32{len: h_k.len, init: f32(math.nan())}
	synth_device_to_host(h_k_out.data, d_k, u64(h_k.len) * 4, s)
	for i in 0 .. n_elems {
		assert !math.is_nan(f64(h_k_out[i]))
		assert approx_eq_f32(h_k_out[i], expected_k[i], f32(1e-4))
	}
	for c in 0 .. 4 {
		assert h_k_out[n_elems + c] == canary
	}

	// 2. Modes 3 + 4: kv_trellis_encode_i8 -> kv_trellis_decode_f32 round-trip parity.
	t_rows := 8
	t_dim := 32
	t_elems := t_rows * t_dim
	mut h_in := []f32{len: t_elems}
	for i in 0 .. t_elems {
		h_in[i] = f32(math.sin(f64(i) * 0.37)) * f32(2.5)
	}
	d_in := synth_gpu_alloc(u64(t_elems) * 4)
	d_codes := synth_gpu_alloc(u64(t_elems))
	d_scales := synth_gpu_alloc(u64(t_rows) * 4)
	d_dec := synth_gpu_alloc(u64(t_elems) * 4)
	defer {
		cuda.free_device(d_in)
		cuda.free_device(d_codes)
		cuda.free_device(d_scales)
		cuda.free_device(d_dec)
	}
	synth_gpu_h2d(d_in, h_in.data, u64(t_elems) * 4, s)
	mut poison_dec := []f32{len: t_elems, init: f32(math.nan())}
	synth_gpu_h2d(d_dec, poison_dec.data, u64(t_elems) * 4, s)

	assert dispatch_synth_kv(&SynthKvDispatchArgs{
		mode:       3
		k_in:       unsafe { &f32(d_in) }
		codes_i8:   unsafe { &i8(d_codes) }
		scales_f32: unsafe { &f32(d_scales) }
		num_rows:   i32(t_rows)
		dim:        i32(t_dim)
	}, s) == 0
	assert dispatch_synth_kv(&SynthKvDispatchArgs{
		mode:       4
		codes_i8:   unsafe { &i8(d_codes) }
		scales_f32: unsafe { &f32(d_scales) }
		out_f32:    unsafe { &f32(d_dec) }
		num_rows:   i32(t_rows)
		dim:        i32(t_dim)
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0

	mut h_dec := []f32{len: t_elems, init: f32(math.nan())}
	synth_device_to_host(h_dec.data, d_dec, u64(t_elems) * 4, s)
	mut err_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	mut dot := f64(0.0)
	mut dec_sq := f64(0.0)
	for i in 0 .. t_elems {
		assert !math.is_nan(f64(h_dec[i]))
		d := f64(h_dec[i]) - f64(h_in[i])
		err_sq += d * d
		ref_sq += f64(h_in[i]) * f64(h_in[i])
		dec_sq += f64(h_dec[i]) * f64(h_dec[i])
		dot += f64(h_dec[i]) * f64(h_in[i])
	}
	rel_l2 := math.sqrt(err_sq / ref_sq)
	cos_sim := dot / math.sqrt(ref_sq * dec_sq)
	// Measured on live CUDA (sm_120): rel_l2=0.184889, cos_sim=0.982924.
	assert rel_l2 < 0.19, 'kv_trellis rel_l2=${rel_l2}'
	assert cos_sim > 0.98, 'kv_trellis cos_sim=${cos_sim}'

	// 3. Mode 8: kv_page_xor_xxhash64 deterministic + avalanche on 1-byte flip.
	page_bytes := 256
	mut h_pg := []u8{len: page_bytes}
	for i in 0 .. page_bytes {
		h_pg[i] = u8((i * 37 + 11) & 0xFF)
	}
	d_pg := synth_gpu_alloc(u64(page_bytes))
	d_hash := synth_gpu_alloc(16)
	d_hscratch := synth_gpu_alloc(64)
	defer {
		cuda.free_device(d_pg)
		cuda.free_device(d_hash)
		cuda.free_device(d_hscratch)
	}
	synth_gpu_h2d(d_pg, h_pg.data, u64(page_bytes), s)
	assert dispatch_synth_kv(&SynthKvDispatchArgs{
		mode:          8
		page_data:     unsafe { &u8(d_pg) }
		out_hashes:    unsafe { &u64(d_hash) }
		scratch_u64:   unsafe { &u64(d_hscratch) }
		num_pages:     1
		page_bytes:    u64(page_bytes)
		blocks_per_pg: 1
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0
	mut h_out1 := []u64{len: 1}
	synth_device_to_host(h_out1.data, d_hash, 8, s)
	assert h_out1[0] != 0

	h_pg[17] ^= u8(0x01)
	synth_gpu_h2d(d_pg, h_pg.data, u64(page_bytes), s)
	assert dispatch_synth_kv(&SynthKvDispatchArgs{
		mode:          8
		page_data:     unsafe { &u8(d_pg) }
		out_hashes:    unsafe { &u64(d_hash) }
		scratch_u64:   unsafe { &u64(d_hscratch) }
		num_pages:     1
		page_bytes:    u64(page_bytes)
		blocks_per_pg: 1
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0
	mut h_out2 := []u64{len: 1}
	synth_device_to_host(h_out2.data, d_hash, 8, s)
	assert h_out2[0] != h_out1[0]
}

fn test_dispatch_synth_gdn_ops_live_gpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	s := cuda.Stream(unsafe { nil })

	// 1. Mode 6: residual_steer_add_f32 exact FMA parity inside band + exact copy outside band.
	rows := 4
	dim := 32
	total := rows * dim
	alpha := f32(0.75)
	mut h_res := []f32{len: total}
	mut h_steer := []f32{len: dim}
	mut h_gate := []f32{len: rows}
	for r in 0 .. rows {
		h_gate[r] = f32(0.5) + f32(r) * f32(0.25)
		for d in 0 .. dim {
			h_res[r * dim + d] = f32(r + 1) * f32(0.3) - f32(d) * f32(0.05)
		}
	}
	for d in 0 .. dim {
		h_steer[d] = f32(math.cos(f64(d) * 0.2))
	}

	d_res := synth_gpu_alloc(u64(total) * 4)
	d_steer := synth_gpu_alloc(u64(dim) * 4)
	d_gate := synth_gpu_alloc(u64(rows) * 4)
	d_out := synth_gpu_alloc(u64(total + 4) * 4)
	defer {
		cuda.free_device(d_res)
		cuda.free_device(d_steer)
		cuda.free_device(d_gate)
		cuda.free_device(d_out)
	}
	canary := f32(-4242.5)
	mut h_poison := []f32{len: total + 4, init: f32(math.nan())}
	for c in 0 .. 4 {
		h_poison[total + c] = canary
	}
	synth_gpu_h2d(d_res, h_res.data, u64(total) * 4, s)
	synth_gpu_h2d(d_steer, h_steer.data, u64(dim) * 4, s)
	synth_gpu_h2d(d_gate, h_gate.data, u64(rows) * 4, s)
	synth_gpu_h2d(d_out, h_poison.data, u64(total + 4) * 4, s)

	assert dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
		mode:       6
		residual:   unsafe { &f32(d_res) }
		steer_vec:  unsafe { &f32(d_steer) }
		row_gate:   unsafe { &f32(d_gate) }
		out_f32:    unsafe { &f32(d_out) }
		rows:       i32(rows)
		dim:        i32(dim)
		layer_idx:  5
		band_start: 2
		band_end:   8
		alpha:      alpha
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0

	mut h_out := []f32{len: total + 4, init: f32(math.nan())}
	synth_device_to_host(h_out.data, d_out, u64(total + 4) * 4, s)
	for r in 0 .. rows {
		for d in 0 .. dim {
			idx := r * dim + d
			expected := h_res[idx] + alpha * h_gate[r] * h_steer[d]
			assert approx_eq_f32(h_out[idx], expected, f32(1e-5))
		}
	}
	for c in 0 .. 4 {
		assert h_out[total + c] == canary
	}

	// Out-of-band layer_idx=12 must copy residual untouched.
	assert dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
		mode:       6
		residual:   unsafe { &f32(d_res) }
		steer_vec:  unsafe { &f32(d_steer) }
		row_gate:   unsafe { &f32(d_gate) }
		out_f32:    unsafe { &f32(d_out) }
		rows:       i32(rows)
		dim:        i32(dim)
		layer_idx:  12
		band_start: 2
		band_end:   8
		alpha:      alpha
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0
	synth_device_to_host(h_out.data, d_out, u64(total) * 4, s)
	for i in 0 .. total {
		assert approx_eq_f32(h_out[i], h_res[i], f32(1e-6))
	}

	// 2. Mode 7: hist_topk_f32 exact top-k values and indices.
	k_rows := 2
	n_scores := 64
	top_k := 4
	mut h_scores := []f32{len: k_rows * n_scores}
	for r in 0 .. k_rows {
		for j in 0 .. n_scores {
			h_scores[r * n_scores + j] = f32(-10.0) + f32(j) * f32(0.01)
		}
		h_scores[r * n_scores + 5 + r] = f32(9.5)
		h_scores[r * n_scores + 19 + r] = f32(7.25)
		h_scores[r * n_scores + 33 + r] = f32(5.5)
		h_scores[r * n_scores + 47 + r] = f32(3.75)
	}
	req_scratch := cuda.hist_topk_scratch_bytes(i32(k_rows), i32(n_scores), i32(top_k))
	alloc_scratch := if req_scratch > 0 { req_scratch } else { u64(4096) }
	d_scores := synth_gpu_alloc(u64(k_rows * n_scores) * 4)
	d_vals := synth_gpu_alloc(u64(k_rows * top_k) * 4)
	d_idx := synth_gpu_alloc(u64(k_rows * top_k) * 4)
	d_sc := synth_gpu_alloc(alloc_scratch)
	defer {
		cuda.free_device(d_scores)
		cuda.free_device(d_vals)
		cuda.free_device(d_idx)
		cuda.free_device(d_sc)
	}
	synth_gpu_h2d(d_scores, h_scores.data, u64(k_rows * n_scores) * 4, s)
	assert dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
		mode:          7
		scores:        unsafe { &f32(d_scores) }
		out_f32:       unsafe { &f32(d_vals) }
		out_idx:       unsafe { &i32(d_idx) }
		scratch:       d_sc
		scratch_bytes: alloc_scratch
		rows:          i32(k_rows)
		n_elems:       i32(n_scores)
		top_k:         i32(top_k)
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0
	mut h_vals := []f32{len: k_rows * top_k, init: f32(math.nan())}
	mut h_idx := []i32{len: k_rows * top_k, init: i32(-1)}
	synth_device_to_host(h_vals.data, d_vals, u64(k_rows * top_k) * 4, s)
	synth_device_to_host(h_idx.data, d_idx, u64(k_rows * top_k) * 4, s)
	for r in 0 .. k_rows {
		mut sum_v := f32(0.0)
		for k in 0 .. top_k {
			v := h_vals[r * top_k + k]
			id := h_idx[r * top_k + k]
			assert id >= 0 && id < n_scores
			assert approx_eq_f32(v, h_scores[r * n_scores + int(id)], f32(1e-5))
			sum_v += v
		}
		assert approx_eq_f32(sum_v, f32(9.5 + 7.25 + 5.5 + 3.75), f32(1e-4))
	}
}

fn test_dispatch_synth_gemv_moe_live_gpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	s := cuda.Stream(unsafe { nil })

	// 1. Mode 14: moe_warp_top8_f32 exact top-8 selection + renorm weight sum == 1.0.
	num_tokens := 2
	num_experts := 16
	mut h_logits := []f32{len: num_tokens * num_experts}
	for t in 0 .. num_tokens {
		for e in 0 .. num_experts {
			h_logits[t * num_experts + e] = f32(-5.0) + f32(e) * f32(0.1)
		}
		for k in 0 .. 8 {
			h_logits[t * num_experts + 8 + k] = f32(2.0) + f32(k) * f32(0.5) + f32(t) * f32(0.25)
		}
	}
	d_logits := synth_gpu_alloc(u64(h_logits.len) * 4)
	d_ids := synth_gpu_alloc(u64(num_tokens * 8) * 4)
	d_wts := synth_gpu_alloc(u64(num_tokens * 8) * 4)
	defer {
		cuda.free_device(d_logits)
		cuda.free_device(d_ids)
		cuda.free_device(d_wts)
	}
	synth_gpu_h2d(d_logits, h_logits.data, u64(h_logits.len) * 4, s)
	assert dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{
		mode:            14
		logits_f32:      unsafe { &f32(d_logits) }
		out_ids_i32:     unsafe { &i32(d_ids) }
		out_weights_f32: unsafe { &f32(d_wts) }
		num_tokens:      i32(num_tokens)
		num_experts:     i32(num_experts)
		renorm:          1
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0

	mut h_ids := []i32{len: num_tokens * 8, init: i32(-1)}
	mut h_wts := []f32{len: num_tokens * 8, init: f32(math.nan())}
	synth_device_to_host(h_ids.data, d_ids, u64(num_tokens * 8) * 4, s)
	synth_device_to_host(h_wts.data, d_wts, u64(num_tokens * 8) * 4, s)
	for t in 0 .. num_tokens {
		mut w_sum := f32(0.0)
		for k in 0 .. 8 {
			eid := h_ids[t * 8 + k]
			wt := h_wts[t * 8 + k]
			assert eid >= 8 && eid < 16
			assert wt > 0.0 && !math.is_nan(f64(wt))
			w_sum += wt
		}
		assert approx_eq_f32(w_sum, f32(1.0), f32(1e-4))
	}

	// 2. Mode 15: quant_e2m1_branchless_u8 exact FP4 E2M1 nibble packing parity.
	h_fp := [f32(0.0), f32(0.5), f32(1.0), f32(1.5), f32(2.0), f32(3.0), f32(4.0), f32(6.0), f32(-0.5),
		f32(-1.0), f32(-2.0), f32(-6.0)]
	expected_packed := [u8(0x10), u8(0x32), u8(0x54), u8(0x76), u8(0xA9), u8(0xFC)]
	d_fp := synth_gpu_alloc(u64(h_fp.len) * 4)
	d_pk := synth_gpu_alloc(u64(expected_packed.len))
	defer {
		cuda.free_device(d_fp)
		cuda.free_device(d_pk)
	}
	synth_gpu_h2d(d_fp, h_fp.data, u64(h_fp.len) * 4, s)
	assert dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{
		mode:      15
		in_f32:    unsafe { &f32(d_fp) }
		out_u8:    unsafe { &u8(d_pk) }
		num_elems: i32(h_fp.len)
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0
	mut h_pk := []u8{len: expected_packed.len, init: u8(0xAA)}
	synth_device_to_host(h_pk.data, d_pk, u64(expected_packed.len), s)
	for i in 0 .. expected_packed.len {
		assert h_pk[i] == expected_packed[i]
	}

	// 3. Mode 5: moe_bucket_sort_experts exact active expert count & bucket totals.
	bs_tokens := 3
	bs_topk := 2
	bs_exp := 8
	h_eids := [i32(2), 5, 2, 7, 5, 2]
	d_eids := synth_gpu_alloc(u64(h_eids.len) * 4)
	d_se := synth_gpu_alloc(u64(bs_exp) * 4)
	d_sc := synth_gpu_alloc(u64(bs_exp) * 4)
	d_off := synth_gpu_alloc(u64(bs_exp + 1) * 4)
	d_bmax := synth_gpu_alloc(4)
	d_nact := synth_gpu_alloc(4)
	defer {
		cuda.free_device(d_eids)
		cuda.free_device(d_se)
		cuda.free_device(d_sc)
		cuda.free_device(d_off)
		cuda.free_device(d_bmax)
		cuda.free_device(d_nact)
	}
	synth_gpu_h2d(d_eids, h_eids.data, u64(h_eids.len) * 4, s)
	assert dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{
		mode:           5
		expert_ids:     unsafe { &i32(d_eids) }
		sorted_experts: unsafe { &i32(d_se) }
		sorted_counts:  unsafe { &i32(d_sc) }
		expert_offsets: unsafe { &i32(d_off) }
		bucket_max:     unsafe { &i32(d_bmax) }
		num_active:     unsafe { &i32(d_nact) }
		num_tokens:     i32(bs_tokens)
		top_k:          i32(bs_topk)
		num_experts:    i32(bs_exp)
	}, s) == 0
	assert cuda.stream_synchronize(s) == 0
	mut h_nact := []i32{len: 1}
	mut h_bmax := []i32{len: 1}
	synth_device_to_host(h_nact.data, d_nact, 4, s)
	synth_device_to_host(h_bmax.data, d_bmax, 4, s)
	assert h_nact[0] == 3 // experts {2, 5, 7}
	assert h_bmax[0] == 3 // expert 2 appears 3 times
}

fn test_synth_kernels_step_dispatch_live_model_end_to_end() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	// Verify synth_kernels_step_dispatch fails closed when armed without live GPU buffers.
	mut ctx := DispatchCtx{
		dims: infra.ModelDims{
			hidden_dim:   2048
			num_kv_heads: 4
			head_dim:     128
		}
	}
	ctx.cfg.kv_codec = 'subspace_steer'
	mut failed_nil := false
	synth_kernels_step_dispatch(&ctx, 2, 4, false, false) or { failed_nil = true }
	assert failed_nil

	// Default prod codec passes through with zero allocations.
	ctx.cfg.kv_codec = 'nvfp4'
	synth_kernels_step_dispatch(&ctx, 2, 4, false, false) or {
		assert false, 'default prod codec should pass through: ${err}'
	}

	// Real live GPU execution through synth_kernels_step_dispatch('subspace_steer')
	// with real FP16 arena inputs converted into non-aliasing FP32 scratch sub-slices.
	dims := ctx.dims
	rows := 2
	dim := if dims.hidden_dim > 0 { dims.hidden_dim } else { 64 }
	total := rows * dim
	mut h_res_f16 := []u16{len: total}
	mut h_steer_f16 := []u16{len: dim}
	mut h_res_ref := []f32{len: total}
	mut h_steer_ref := []f32{len: dim}
	for i in 0 .. total {
		v := f32((i % 16) - 8) * f32(0.125) + f32(1.0)
		h_res_f16[i] = adapters.f32_to_f16_bits(v)
		h_res_ref[i] = v
	}
	for d in 0 .. dim {
		v := f32(0.5) + f32(d % 8) * f32(0.125)
		h_steer_f16[d] = adapters.f32_to_f16_bits(v)
		h_steer_ref[d] = v
	}
	d_res := synth_gpu_alloc(u64(total) * 2)
	d_steer := synth_gpu_alloc(u64(dim) * 2)
	scratch_bytes := u64(1024 * 1024)
	d_scratch := synth_gpu_alloc(scratch_bytes)
	defer {
		cuda.free_device(d_res)
		cuda.free_device(d_steer)
		cuda.free_device(d_scratch)
	}
	synth_gpu_h2d(d_res, h_res_f16.data, u64(total) * 2, ctx.streams.compute)
	synth_gpu_h2d(d_steer, h_steer_f16.data, u64(dim) * 2, ctx.streams.compute)

	ctx.act.residual = d_res
	ctx.act.normed = d_steer
	ctx.act.moe_scratch = d_scratch
	ctx.cfg.kv_codec = 'subspace_steer'
	synth_kernels_step_dispatch(&ctx, rows, 1, false, false) or {
		assert false, 'subspace_steer step dispatch failed: ${err}'
	}
	assert cuda.stream_synchronize(ctx.streams.compute) == 0

	res_off := ((u64(total) * 4 + 255) & ~u64(255)) + ((u64(dim) * 4 + 255) & ~u64(255))
	out_ptr := unsafe { voidptr(u64(d_scratch) + res_off) }
	mut h_out := []f32{len: total, init: f32(math.nan())}
	synth_device_to_host(h_out.data, out_ptr, u64(total) * 4, ctx.streams.compute)
	for r in 0 .. rows {
		for d in 0 .. dim {
			idx := r * dim + d
			assert !math.is_nan(f64(h_out[idx]))
			assert approx_eq_f32(h_out[idx], h_res_ref[idx] + h_steer_ref[d], f32(1e-3))
		}
	}

	// Verify varbal_k4v2 prefill + decode with real FP16 inputs, shared_inter_buf == nil
	// (non-aliasing metadata in moe_scratch), and real zero-initialized req_row_ptr.
	vb_heads := if dims.num_kv_heads > 0 { dims.num_kv_heads } else { 1 }
	vb_hdim := if dims.head_dim > 0 { dims.head_dim } else { 64 }
	vb_seq := 4
	vb_elems := vb_heads * vb_seq * vb_hdim
	mut h_kv_f16 := []u16{len: vb_elems}
	for i in 0 .. vb_elems {
		h_kv_f16[i] = adapters.f32_to_f16_bits(f32(((i % 11) - 5)) * f32(0.125))
	}
	q_elems := rows * vb_heads * vb_hdim
	mut h_q_f16 := []u16{len: q_elems}
	for i in 0 .. q_elems {
		h_q_f16[i] = adapters.f32_to_f16_bits(f32(((i % 7) - 3)) * f32(0.125) + f32(0.25))
	}
	h_seqlens := [i32(vb_seq), i32(vb_seq)]
	d_k_f16 := synth_gpu_alloc(u64(vb_elems) * 2)
	d_v_f16 := synth_gpu_alloc(u64(vb_elems) * 2)
	d_q_f16 := synth_gpu_alloc(u64(q_elems) * 2)
	d_k4 := synth_gpu_alloc(u64(vb_elems))
	d_v2 := synth_gpu_alloc(u64(vb_elems))
	d_attn := synth_gpu_alloc(u64(q_elems) * 2)
	d_seqlens := synth_gpu_alloc(u64(rows) * 4)
	defer {
		cuda.free_device(d_k_f16)
		cuda.free_device(d_v_f16)
		cuda.free_device(d_q_f16)
		cuda.free_device(d_k4)
		cuda.free_device(d_v2)
		cuda.free_device(d_attn)
		cuda.free_device(d_seqlens)
	}
	synth_gpu_h2d(d_k_f16, h_kv_f16.data, u64(vb_elems) * 2, ctx.streams.compute)
	synth_gpu_h2d(d_v_f16, h_kv_f16.data, u64(vb_elems) * 2, ctx.streams.compute)
	synth_gpu_h2d(d_q_f16, h_q_f16.data, u64(q_elems) * 2, ctx.streams.compute)
	synth_gpu_h2d(d_seqlens, h_seqlens.data, u64(rows) * 4, ctx.streams.compute)

	ctx.act.k_buf = d_k_f16
	ctx.act.v_buf = d_v_f16
	ctx.act.q_buf = d_q_f16
	ctx.act.attn_out = d_attn
	ctx.act.shared_inter_buf = unsafe { nil }
	ctx.kv_bufs.k_nvfp4 = d_k4
	ctx.kv_bufs.v_nvfp4 = d_v2
	ctx.kv_bufs.d_seqlens = unsafe { &i32(d_seqlens) }
	ctx.cfg.max_seq_len = vb_seq
	ctx.cfg.kv_codec = 'varbal_k4v2'
	synth_kernels_step_dispatch(&ctx, vb_seq, vb_seq, true, false) or {
		assert false, 'varbal_k4v2 prefill failed: ${err}'
	}
	synth_kernels_step_dispatch(&ctx, rows, vb_seq, false, false) or {
		assert false, 'varbal_k4v2 decode failed: ${err}'
	}
	assert cuda.stream_synchronize(ctx.streams.compute) == 0

	// Exceeding configured max_seq_len fails closed instead of shifting metadata offsets.
	mut failed_seq_oob := false
	synth_kernels_step_dispatch(&ctx, rows, vb_seq + 1, false, false) or { failed_seq_oob = true }
	assert failed_seq_oob

	meta_b := (u64(vb_heads * vb_seq) * 4 + 255) & ~u64(255)
	col_b := (u64(vb_heads * vb_hdim) * 4 + 255) & ~u64(255)
	q_b := (u64(q_elems) * 4 + 255) & ~u64(255)
	vb_out_ptr := unsafe { voidptr(u64(d_scratch) + meta_b * 4 + col_b + q_b) }
	mut h_vb_out := []f32{len: q_elems, init: f32(math.nan())}
	synth_device_to_host(h_vb_out.data, vb_out_ptr, u64(q_elems) * 4, ctx.streams.compute)
	for i in 0 .. q_elems {
		assert !math.is_nan(f64(h_vb_out[i])) && !math.is_inf(f64(h_vb_out[i]), 0)
	}

	// Verify synth_gemv_shortk fails closed when lm_head_w is EXL3-quantized.
	ctx.act.lm_head_exl3 = true
	ctx.act.lm_head_w = d_res
	ctx.cfg.kv_codec = 'synth_gemv_shortk'
	mut failed_exl3 := false
	synth_kernels_step_dispatch(&ctx, rows, 1, false, false) or { failed_exl3 = true }
	assert failed_exl3
}
