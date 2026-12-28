// Qwen4 GDN v2 decode warp-local and v-coalesced parity and
// CUDA graph replay GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave195b_gpu_test.v
// =============================================================================

fn wave195b_f32_to_f16(v f32) u16 {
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

fn wave195b_f16_to_f32(h u16) f32 {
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

fn wave195b_is_nan_or_inf_f16(h u16) bool {
	return (h & 0x7c00) == 0x7c00
}

fn wave195b_poison_f16(d_ptr voidptr, elems int, stream Stream) {
	mut h := []u16{len: elems, init: u16(0x7e00)}
	assert memcpy_sync(d_ptr, h.data, u64(elems) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn wave195b_silu(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn wave195b_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn wave195b_softplus(x f64) f64 {
	if x > 20.0 {
		return x
	}
	return math.log(1.0 + math.exp(x))
}

fn wave195b_had128(v []f64) []f64 {
	mut a := v.clone()
	mut step := 1
	for step < 128 {
		for i := 0; i < 128; i += step * 2 {
			for j := 0; j < step; j++ {
				u := a[i + j]
				w := a[i + j + step]
				a[i + j] = u + w
				a[i + j + step] = u - w
			}
		}
		step <<= 1
	}
	scale := 1.0 / math.sqrt(128.0)
	for i in 0 .. 128 {
		a[i] *= scale
	}
	return a
}

// Independent CPU FP32/FP64 reference for multi-step GDN recurrence.
fn wave195b_cpu_gdn_ref(
	qkv []u16,
	conv_w []u16,
	conv_b []u16,
	init_conv []u16,
	init_ssm []u16,
	a_proj []u16,
	b_proj []u16,
	a_log []f32,
	dt_bias []f32,
	bsz int,
	seqlen int,
	num_k_heads int,
	head_k_dim int,
	num_v_heads int,
	head_v_dim int,
	gf int
) []f64 {
	width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	conv_per_ls := width * 4
	ssm_per_ls := num_v_heads * head_k_dim * head_v_dim
	out_row_dim := num_v_heads * head_v_dim
	mut out := []f64{len: bsz * seqlen * out_row_dim}

	mut conv_state := []f64{len: bsz * conv_per_ls}
	for i in 0 .. conv_state.len {
		conv_state[i] = f64(wave195b_f16_to_f32(init_conv[i]))
	}
	mut ssm_state := []f64{len: bsz * ssm_per_ls}
	for i in 0 .. ssm_state.len {
		ssm_state[i] = f64(wave195b_f16_to_f32(init_ssm[i]))
	}

	q_scale := 1.0 / math.sqrt(f64(head_k_dim))
	for b in 0 .. bsz {
		for t in 0 .. seqlen {
			tok := b * seqlen + t
			// Update conv state for all channels in this row
			mut conv_out := []f64{len: width}
			for c in 0 .. width {
				cs_off := b * conv_per_ls + c * 4
				conv_state[cs_off + 0] = conv_state[cs_off + 1]
				conv_state[cs_off + 1] = conv_state[cs_off + 2]
				conv_state[cs_off + 2] = conv_state[cs_off + 3]
				conv_state[cs_off + 3] = f64(wave195b_f16_to_f32(qkv[tok * width + c]))
				mut acc := f64(wave195b_f16_to_f32(conv_b[c]))
				for k in 0 .. 4 {
					acc += conv_state[cs_off + k] * f64(wave195b_f16_to_f32(conv_w[c * 4 + k]))
				}
				conv_out[c] = wave195b_silu(acc)
			}

			for h in 0 .. num_v_heads {
				kg := h / gf
				mut qv := []f64{len: head_k_dim}
				mut kv := []f64{len: head_k_dim}
				mut q2 := 0.0
				mut k2 := 0.0
				for i in 0 .. head_k_dim {
					q_idx := kg * head_k_dim + i
					k_idx := num_k_heads * head_k_dim + kg * head_k_dim + i
					qv[i] = conv_out[q_idx]
					kv[i] = conv_out[k_idx]
					q2 += qv[i] * qv[i]
					k2 += kv[i] * kv[i]
				}
				q_inv := (1.0 / math.sqrt(q2 + 1e-6)) * q_scale
				k_inv := 1.0 / math.sqrt(k2 + 1e-6)
				for i in 0 .. head_k_dim {
					qv[i] *= q_inv
					kv[i] *= k_inv
				}

				a_in := f64(wave195b_f16_to_f32(a_proj[tok * num_v_heads + h]))
				b_in := f64(wave195b_f16_to_f32(b_proj[tok * num_v_heads + h]))
				g := -math.exp(f64(a_log[h])) * wave195b_softplus(a_in + f64(dt_bias[h]))
				decay := math.exp(g)
				beta := wave195b_sigmoid(b_in)

				s_off := b * ssm_per_ls + h * head_k_dim * head_v_dim
				for j in 0 .. head_v_dim {
					v_idx := 2 * num_k_heads * head_k_dim + h * head_v_dim + j
					vv := conv_out[v_idx]
					mut vp := 0.0
					for i in 0 .. head_k_dim {
						idx := s_off + i * head_v_dim + j
						ssm_state[idx] *= decay
						vp += ssm_state[idx] * kv[i]
					}
					delta := beta * (vv - vp)
					mut o := 0.0
					for i in 0 .. head_k_dim {
						idx := s_off + i * head_v_dim + j
						ssm_state[idx] += kv[i] * delta
						o += ssm_state[idx] * qv[i]
					}
					out[tok * out_row_dim + h * head_v_dim + j] = o
				}
			}
		}
	}
	return out
}

fn test_gpu_wave195b_gdn_v2_decode_warp_local_parity_and_graph() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	num_k_heads := i32(2)
	head_k_dim := i32(128)
	num_v_heads := i32(4)
	head_v_dim := i32(128)
	gf := i32(2)
	num_gdn_layers := i32(1)
	max_bsz := 8
	max_seqlen := 3
	width := int(2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim)
	conv_per_ls := width * 4
	ssm_per_ls := int(num_v_heads * head_k_dim * head_v_dim)
	out_row_dim := int(num_v_heads * head_v_dim)

	qkv_bytes := u64(max_bsz * max_seqlen * width) * 2
	conv_w_bytes := u64(width * 4) * 2
	conv_b_bytes := u64(width) * 2
	conv_state_bytes := u64(max_bsz * conv_per_ls) * 2
	ssm_state_bytes := u64(max_bsz * ssm_per_ls) * 2
	ab_bytes := u64(max_bsz * max_seqlen * int(num_v_heads)) * 2
	head_f32_bytes := u64(num_v_heads) * 4
	out_bytes := u64(max_bsz * max_seqlen * out_row_dim) * 2
	z_bytes := u64(max_bsz * out_row_dim) * 2
	norm_w_bytes := u64(head_v_dim) * 2
	suh_bytes := u64(out_row_dim) * 2

	d_qkv := malloc_device(qkv_bytes) or {
		assert false, '${err}'
		return
	}
	d_conv_w := malloc_device(conv_w_bytes) or {
		assert false, '${err}'
		return
	}
	d_conv_b := malloc_device(conv_b_bytes) or {
		assert false, '${err}'
		return
	}
	d_base_conv := malloc_device(conv_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_base_ssm := malloc_device(ssm_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_stage_conv := malloc_device(conv_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_stage_ssm := malloc_device(ssm_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_a_proj := malloc_device(ab_bytes) or {
		assert false, '${err}'
		return
	}
	d_b_proj := malloc_device(ab_bytes) or {
		assert false, '${err}'
		return
	}
	d_a_log := malloc_device(head_f32_bytes) or {
		assert false, '${err}'
		return
	}
	d_dt_bias := malloc_device(head_f32_bytes) or {
		assert false, '${err}'
		return
	}
	d_out := malloc_device(out_bytes) or {
		assert false, '${err}'
		return
	}
	d_out_graph := malloc_device(out_bytes) or {
		assert false, '${err}'
		return
	}
	d_z := malloc_device(z_bytes) or {
		assert false, '${err}'
		return
	}
	d_norm_w := malloc_device(norm_w_bytes) or {
		assert false, '${err}'
		return
	}
	d_suh := malloc_device(suh_bytes) or {
		assert false, '${err}'
		return
	}
	d_out_had := malloc_device(z_bytes) or {
		assert false, '${err}'
		return
	}
	d_out_had_graph := malloc_device(z_bytes) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_qkv)
		free_device(d_conv_w)
		free_device(d_conv_b)
		free_device(d_base_conv)
		free_device(d_base_ssm)
		free_device(d_stage_conv)
		free_device(d_stage_ssm)
		free_device(d_a_proj)
		free_device(d_b_proj)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_out)
		free_device(d_out_graph)
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out_had)
		free_device(d_out_had_graph)
	}

	mut h_conv_w := []u16{len: width * 4}
	mut h_conv_b := []u16{len: width}
	for i in 0 .. h_conv_w.len {
		h_conv_w[i] = wave195b_f32_to_f16(f32(((i * 17 + 3) % 19) - 9) * f32(0.03))
	}
	for i in 0 .. h_conv_b.len {
		h_conv_b[i] = wave195b_f32_to_f16(f32(((i * 11 + 5) % 13) - 6) * f32(0.01))
	}
	mut h_a_log := []f32{len: int(num_v_heads)}
	mut h_dt_bias := []f32{len: int(num_v_heads)}
	for h in 0 .. int(num_v_heads) {
		h_a_log[h] = f32(-1.5) + f32(h) * f32(0.2)
		h_dt_bias[h] = f32(-0.5) + f32(h) * f32(0.1)
	}
	mut h_norm_w := []u16{len: int(head_v_dim)}
	for i in 0 .. int(head_v_dim) {
		h_norm_w[i] = wave195b_f32_to_f16(f32(0.85) + f32(i % 7) * f32(0.05))
	}
	mut h_suh := []u16{len: out_row_dim}
	for i in 0 .. out_row_dim {
		h_suh[i] = wave195b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	assert memcpy_sync(d_conv_w, h_conv_w.data, conv_w_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_conv_b, h_conv_b.data, conv_b_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a_log, h_a_log.data, head_f32_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt_bias, h_dt_bias.data, head_f32_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, norm_w_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, suh_bytes, cuda_memcpy_host_to_device) == 0

	bsz_list := [i32(1), 4, 8]
	for bsz in bsz_list {
		slots := bsz
		// 1. Multi-step recurrence (seqlen=3) parity + CUDA graph bit-exactness
		seqlen := i32(3)
		qkv_elems := int(bsz) * int(seqlen) * width
		conv_elems := int(bsz) * conv_per_ls
		ssm_elems := int(bsz) * ssm_per_ls
		ab_elems := int(bsz) * int(seqlen) * int(num_v_heads)
		out_elems := int(bsz) * int(seqlen) * out_row_dim

		mut h_qkv := []u16{len: qkv_elems}
		mut h_init_conv := []u16{len: conv_elems}
		mut h_init_ssm := []u16{len: ssm_elems}
		mut h_a_proj := []u16{len: ab_elems}
		mut h_b_proj := []u16{len: ab_elems}
		for i in 0 .. qkv_elems {
			h_qkv[i] = wave195b_f32_to_f16(f32(((i * 23 + int(bsz) * 7) % 29) - 14) * f32(0.04))
		}
		for i in 0 .. conv_elems {
			h_init_conv[i] = wave195b_f32_to_f16(f32(((i * 13 + 1) % 17) - 8) * f32(0.03))
		}
		for i in 0 .. ssm_elems {
			h_init_ssm[i] = wave195b_f32_to_f16(f32(((i * 31 + 5) % 23) - 11) * f32(0.02))
		}
		for i in 0 .. ab_elems {
			h_a_proj[i] = wave195b_f32_to_f16(f32(((i * 7 + 2) % 11) - 5) * f32(0.15))
			h_b_proj[i] = wave195b_f32_to_f16(f32(((i * 5 + 3) % 13) - 6) * f32(0.12))
		}

		ref_out := wave195b_cpu_gdn_ref(h_qkv, h_conv_w, h_conv_b, h_init_conv, h_init_ssm,
			h_a_proj, h_b_proj, h_a_log, h_dt_bias, int(bsz), int(seqlen), int(num_k_heads),
			int(head_k_dim), int(num_v_heads), int(head_v_dim), int(gf))

		assert memcpy_sync(d_qkv, h_qkv.data, u64(qkv_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_base_conv, h_init_conv.data, u64(conv_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_base_ssm, h_init_ssm.data, u64(ssm_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_a_proj, h_a_proj.data, u64(ab_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_b_proj, h_b_proj.data, u64(ab_elems) * 2, cuda_memcpy_host_to_device) == 0

		// Law 33: poison outputs & staged state with FP16 quiet NaN
		wave195b_poison_f16(d_out, out_elems, stream)
		wave195b_poison_f16(d_stage_conv, conv_elems, stream)
		wave195b_poison_f16(d_stage_ssm, ssm_elems, stream)

		rc := gdn_step_v2_f16state(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
			d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias, unsafe { nil },
			d_out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
			num_gdn_layers, slots, gf, 0, 1, stream)
		assert rc == 0, 'gdn_step_v2_f16state failed bsz=${bsz}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut h_out := []u16{len: out_elems}
		assert memcpy_sync(h_out.data, d_out, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
		mut nan_inf := 0
		mut diff_sq := 0.0
		mut ref_sq := 0.0
		for i in 0 .. out_elems {
			if wave195b_is_nan_or_inf_f16(h_out[i]) {
				nan_inf++
			}
			a := f64(wave195b_f16_to_f32(h_out[i]))
			r := ref_out[i]
			d := a - r
			diff_sq += d * d
			ref_sq += r * r
		}
		assert nan_inf == 0, 'gdn_step_v2_f16state bsz=${bsz}: nan_inf=${nan_inf}'
		rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
		assert rel_l2 < 1e-3, 'gdn_step_v2_f16state bsz=${bsz}: rel_l2=${rel_l2}'

		// CUDA graph capture + replay bit-exactness (staged_mode=1 reads base, writes stage)
		wave195b_poison_f16(d_out_graph, out_elems, stream)
		wave195b_poison_f16(d_stage_conv, conv_elems, stream)
		wave195b_poison_f16(d_stage_ssm, ssm_elems, stream)
		assert stream_begin_capture(stream) == 0
		rc_cap := gdn_step_v2_f16state(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
			d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias, unsafe { nil },
			d_out_graph, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
			num_gdn_layers, slots, gf, 0, 1, stream)
		assert rc_cap == 0, 'graph capture failed bsz=${bsz}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0
		graph_destroy_pair(gr, ex)

		mut h_out_graph := []u16{len: out_elems}
		assert memcpy_sync(h_out_graph.data, d_out_graph, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. out_elems {
			assert h_out_graph[i] == h_out[i], 'graph mismatch bsz=${bsz} idx=${i}: graph=${h_out_graph[i]} eager=${h_out[i]}'
		}

		// 2. Fused norm + Hadamard (seqlen=1) parity + CUDA graph bit-exactness
		z_elems := int(bsz) * out_row_dim
		mut h_z := []u16{len: z_elems}
		for i in 0 .. z_elems {
			h_z[i] = wave195b_f32_to_f16(f32(((i * 19 + 4) % 21) - 10) * f32(0.08))
		}
		assert memcpy_sync(d_z, h_z.data, u64(z_elems) * 2, cuda_memcpy_host_to_device) == 0

		ref_y1 := wave195b_cpu_gdn_ref(h_qkv[..int(bsz) * width], h_conv_w, h_conv_b,
			h_init_conv, h_init_ssm, h_a_proj[..int(bsz) * int(num_v_heads)],
			h_b_proj[..int(bsz) * int(num_v_heads)], h_a_log, h_dt_bias, int(bsz), 1,
			int(num_k_heads), int(head_k_dim), int(num_v_heads), int(head_v_dim), int(gf))
		mut ref_had := []f64{len: z_elems}
		for b in 0 .. int(bsz) {
			for h in 0 .. int(num_v_heads) {
				off := b * out_row_dim + h * 128
				mut sq := 0.0
				for j in 0 .. 128 {
					y := ref_y1[off + j]
					sq += y * y
				}
				inv_rms := 1.0 / math.sqrt(sq / 128.0 + 1e-6)
				mut v := []f64{len: 128}
				for j in 0 .. 128 {
					y := ref_y1[off + j]
					z := f64(wave195b_f16_to_f32(h_z[off + j]))
					w := f64(wave195b_f16_to_f32(h_norm_w[j]))
					s := f64(wave195b_f16_to_f32(h_suh[h * 128 + j]))
					v[j] = (y * inv_rms) * ((w * s) * wave195b_silu(z))
				}
				hv := wave195b_had128(v)
				for j in 0 .. 128 {
					ref_had[off + j] = hv[j]
				}
			}
		}

		wave195b_poison_f16(d_out_had, z_elems, stream)
		wave195b_poison_f16(d_stage_conv, conv_elems, stream)
		wave195b_poison_f16(d_stage_ssm, ssm_elems, stream)
		rc_f := gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv,
			d_base_ssm, d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias,
			unsafe { nil }, unsafe { nil }, d_z, d_norm_w, d_suh, d_out_had, f32(1e-6), 0,
			bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots,
			gf, 0, 1, stream)
		assert rc_f == 0, 'gdn_step_v2_f16state_fused_norm_had failed bsz=${bsz}: rc=${rc_f}'
		assert stream_synchronize(stream) == 0

		mut h_had := []u16{len: z_elems}
		assert memcpy_sync(h_had.data, d_out_had, u64(z_elems) * 2, cuda_memcpy_device_to_host) == 0
		mut had_nan := 0
		mut had_diff_sq := 0.0
		mut had_ref_sq := 0.0
		for i in 0 .. z_elems {
			if wave195b_is_nan_or_inf_f16(h_had[i]) {
				had_nan++
			}
			a := f64(wave195b_f16_to_f32(h_had[i]))
			r := ref_had[i]
			d := a - r
			had_diff_sq += d * d
			had_ref_sq += r * r
		}
		assert had_nan == 0, 'fused_norm_had bsz=${bsz}: nan_inf=${had_nan}'
		had_rel_l2 := math.sqrt(had_diff_sq / math.max(had_ref_sq, 1e-12))
		assert had_rel_l2 < 1e-3, 'fused_norm_had bsz=${bsz}: rel_l2=${had_rel_l2}'

		wave195b_poison_f16(d_out_had_graph, z_elems, stream)
		wave195b_poison_f16(d_stage_conv, conv_elems, stream)
		wave195b_poison_f16(d_stage_ssm, ssm_elems, stream)
		assert stream_begin_capture(stream) == 0
		rc_fcap := gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv,
			d_base_ssm, d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias,
			unsafe { nil }, unsafe { nil }, d_z, d_norm_w, d_suh, d_out_had_graph, f32(1e-6),
			0, bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers,
			slots, gf, 0, 1, stream)
		assert rc_fcap == 0, 'fused_norm_had graph capture failed bsz=${bsz}: rc=${rc_fcap}'
		mut gr_f := Graph(unsafe { nil })
		mut ex_f := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr_f, &ex_f) == 0
		assert graph_launch(ex_f, stream) == 0
		assert stream_synchronize(stream) == 0
		graph_destroy_pair(gr_f, ex_f)

		mut h_had_graph := []u16{len: z_elems}
		assert memcpy_sync(h_had_graph.data, d_out_had_graph, u64(z_elems) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. z_elems {
			assert h_had_graph[i] == h_had[i], 'fused_norm_had graph mismatch bsz=${bsz} idx=${i}: graph=${h_had_graph[i]} eager=${h_had[i]}'
		}
	}
}

// =============================================================================
// Source section: ffi_wave198b_gpu_test.v
// =============================================================================

fn wave198b_f32_to_f16(v f32) u16 {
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

fn wave198b_f16_to_f32(h u16) f32 {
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

fn wave198b_is_nan_or_inf_f16(h u16) bool {
	return (h & 0x7c00) == 0x7c00
}

fn wave198b_poison_f16(d_ptr voidptr, elems int, stream Stream) {
	mut h := []u16{len: elems, init: u16(0x7e00)}
	assert memcpy_sync(d_ptr, h.data, u64(elems) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn wave198b_silu(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn wave198b_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn wave198b_softplus(x f64) f64 {
	if x > 20.0 {
		return x
	}
	return math.log(1.0 + math.exp(x))
}

fn wave198b_had128(v []f64) []f64 {
	mut a := v.clone()
	mut step := 1
	for step < 128 {
		for i := 0; i < 128; i += step * 2 {
			for j := 0; j < step; j++ {
				u := a[i + j]
				w := a[i + j + step]
				a[i + j] = u + w
				a[i + j + step] = u - w
			}
		}
		step <<= 1
	}
	scale := 1.0 / math.sqrt(128.0)
	for i in 0 .. 128 {
		a[i] *= scale
	}
	return a
}

// Independent CPU FP64 reference for multi-step GDN recurrence.
fn wave198b_cpu_gdn_ref(
	qkv []u16,
	conv_w []u16,
	conv_b []u16,
	init_conv []u16,
	init_ssm []u16,
	a_proj []u16,
	b_proj []u16,
	a_log []f32,
	dt_bias []f32,
	bsz int,
	seqlen int,
	num_k_heads int,
	head_k_dim int,
	num_v_heads int,
	head_v_dim int,
	gf int
) []f64 {
	width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	conv_per_ls := width * 4
	ssm_per_ls := num_v_heads * head_k_dim * head_v_dim
	out_row_dim := num_v_heads * head_v_dim
	mut out := []f64{len: bsz * seqlen * out_row_dim}

	mut conv_state := []f64{len: bsz * conv_per_ls}
	for i in 0 .. conv_state.len {
		conv_state[i] = f64(wave198b_f16_to_f32(init_conv[i]))
	}
	mut ssm_state := []f64{len: bsz * ssm_per_ls}
	for i in 0 .. ssm_state.len {
		ssm_state[i] = f64(wave198b_f16_to_f32(init_ssm[i]))
	}

	q_scale := 1.0 / math.sqrt(f64(head_k_dim))
	for b in 0 .. bsz {
		for t in 0 .. seqlen {
			tok := b * seqlen + t
			mut conv_out := []f64{len: width}
			for c in 0 .. width {
				cs_off := b * conv_per_ls + c * 4
				conv_state[cs_off + 0] = conv_state[cs_off + 1]
				conv_state[cs_off + 1] = conv_state[cs_off + 2]
				conv_state[cs_off + 2] = conv_state[cs_off + 3]
				conv_state[cs_off + 3] = f64(wave198b_f16_to_f32(qkv[tok * width + c]))
				mut acc := f64(wave198b_f16_to_f32(conv_b[c]))
				for k in 0 .. 4 {
					acc += conv_state[cs_off + k] * f64(wave198b_f16_to_f32(conv_w[c * 4 + k]))
				}
				conv_out[c] = wave198b_silu(acc)
			}

			for h in 0 .. num_v_heads {
				kg := h / gf
				mut qv := []f64{len: head_k_dim}
				mut kv := []f64{len: head_k_dim}
				mut q2 := 0.0
				mut k2 := 0.0
				for i in 0 .. head_k_dim {
					q_idx := kg * head_k_dim + i
					k_idx := num_k_heads * head_k_dim + kg * head_k_dim + i
					qv[i] = conv_out[q_idx]
					kv[i] = conv_out[k_idx]
					q2 += qv[i] * qv[i]
					k2 += kv[i] * kv[i]
				}
				q_inv := (1.0 / math.sqrt(q2 + 1e-6)) * q_scale
				k_inv := 1.0 / math.sqrt(k2 + 1e-6)
				for i in 0 .. head_k_dim {
					qv[i] *= q_inv
					kv[i] *= k_inv
				}

				a_in := f64(wave198b_f16_to_f32(a_proj[tok * num_v_heads + h]))
				b_in := f64(wave198b_f16_to_f32(b_proj[tok * num_v_heads + h]))
				g := -math.exp(f64(a_log[h])) * wave198b_softplus(a_in + f64(dt_bias[h]))
				decay := math.exp(g)
				beta := wave198b_sigmoid(b_in)

				s_off := b * ssm_per_ls + h * head_k_dim * head_v_dim
				for j in 0 .. head_v_dim {
					v_idx := 2 * num_k_heads * head_k_dim + h * head_v_dim + j
					vv := conv_out[v_idx]
					mut vp := 0.0
					for i in 0 .. head_k_dim {
						idx := s_off + i * head_v_dim + j
						ssm_state[idx] *= decay
						vp += ssm_state[idx] * kv[i]
					}
					delta := beta * (vv - vp)
					mut o := 0.0
					for i in 0 .. head_k_dim {
						idx := s_off + i * head_v_dim + j
						ssm_state[idx] += kv[i] * delta
						o += ssm_state[idx] * qv[i]
					}
					out[tok * out_row_dim + h * head_v_dim + j] = o
				}
			}
		}
	}
	return out
}

fn test_gpu_wave198b_gdn_v2_decode_v_coalesced_parity_and_graph() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	num_k_heads := i32(2)
	head_k_dim := i32(128)
	num_v_heads := i32(4)
	head_v_dim := i32(128)
	gf := i32(2)
	num_gdn_layers := i32(1)
	max_bsz := 8
	max_seqlen := 3
	width := int(2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim)
	conv_per_ls := width * 4
	ssm_per_ls := int(num_v_heads * head_k_dim * head_v_dim)
	out_row_dim := int(num_v_heads * head_v_dim)

	qkv_bytes := u64(max_bsz * max_seqlen * width) * 2
	conv_w_bytes := u64(width * 4) * 2
	conv_b_bytes := u64(width) * 2
	conv_state_bytes := u64(max_bsz * conv_per_ls) * 2
	ssm_state_bytes := u64(max_bsz * ssm_per_ls) * 2
	ab_bytes := u64(max_bsz * max_seqlen * int(num_v_heads)) * 2
	head_f32_bytes := u64(num_v_heads) * 4
	out_bytes := u64(max_bsz * max_seqlen * out_row_dim) * 2
	z_bytes := u64(max_bsz * out_row_dim) * 2
	norm_w_bytes := u64(head_v_dim) * 2
	suh_bytes := u64(out_row_dim) * 2

	d_qkv := malloc_device(qkv_bytes) or {
		assert false, '${err}'
		return
	}
	d_conv_w := malloc_device(conv_w_bytes) or {
		assert false, '${err}'
		return
	}
	d_conv_b := malloc_device(conv_b_bytes) or {
		assert false, '${err}'
		return
	}
	d_base_conv := malloc_device(conv_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_base_ssm := malloc_device(ssm_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_stage_conv := malloc_device(conv_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_stage_ssm := malloc_device(ssm_state_bytes) or {
		assert false, '${err}'
		return
	}
	d_a_proj := malloc_device(ab_bytes) or {
		assert false, '${err}'
		return
	}
	d_b_proj := malloc_device(ab_bytes) or {
		assert false, '${err}'
		return
	}
	d_a_log := malloc_device(head_f32_bytes) or {
		assert false, '${err}'
		return
	}
	d_dt_bias := malloc_device(head_f32_bytes) or {
		assert false, '${err}'
		return
	}
	d_out := malloc_device(out_bytes) or {
		assert false, '${err}'
		return
	}
	d_out_graph := malloc_device(out_bytes) or {
		assert false, '${err}'
		return
	}
	d_z := malloc_device(z_bytes) or {
		assert false, '${err}'
		return
	}
	d_norm_w := malloc_device(norm_w_bytes) or {
		assert false, '${err}'
		return
	}
	d_suh := malloc_device(suh_bytes) or {
		assert false, '${err}'
		return
	}
	d_out_had := malloc_device(z_bytes) or {
		assert false, '${err}'
		return
	}
	d_out_had_graph := malloc_device(z_bytes) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_qkv)
		free_device(d_conv_w)
		free_device(d_conv_b)
		free_device(d_base_conv)
		free_device(d_base_ssm)
		free_device(d_stage_conv)
		free_device(d_stage_ssm)
		free_device(d_a_proj)
		free_device(d_b_proj)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_out)
		free_device(d_out_graph)
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out_had)
		free_device(d_out_had_graph)
	}

	mut h_conv_w := []u16{len: width * 4}
	mut h_conv_b := []u16{len: width}
	for i in 0 .. h_conv_w.len {
		h_conv_w[i] = wave198b_f32_to_f16(f32(((i * 17 + 3) % 19) - 9) * f32(0.03))
	}
	for i in 0 .. h_conv_b.len {
		h_conv_b[i] = wave198b_f32_to_f16(f32(((i * 11 + 5) % 13) - 6) * f32(0.01))
	}
	mut h_a_log := []f32{len: int(num_v_heads)}
	mut h_dt_bias := []f32{len: int(num_v_heads)}
	for h in 0 .. int(num_v_heads) {
		h_a_log[h] = f32(-1.5) + f32(h) * f32(0.2)
		h_dt_bias[h] = f32(-0.5) + f32(h) * f32(0.1)
	}
	mut h_norm_w := []u16{len: int(head_v_dim)}
	for i in 0 .. int(head_v_dim) {
		h_norm_w[i] = wave198b_f32_to_f16(f32(0.85) + f32(i % 7) * f32(0.05))
	}
	mut h_suh := []u16{len: out_row_dim}
	for i in 0 .. out_row_dim {
		h_suh[i] = wave198b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	assert memcpy_sync(d_conv_w, h_conv_w.data, conv_w_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_conv_b, h_conv_b.data, conv_b_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a_log, h_a_log.data, head_f32_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt_bias, h_dt_bias.data, head_f32_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, norm_w_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, suh_bytes, cuda_memcpy_host_to_device) == 0

	bsz_list := [i32(1), 4, 8]
	seqlen_list := [i32(1), 3]
	for bsz in bsz_list {
		slots := bsz
		conv_elems := int(bsz) * conv_per_ls
		ssm_elems := int(bsz) * ssm_per_ls

		mut h_init_conv := []u16{len: conv_elems}
		mut h_init_ssm := []u16{len: ssm_elems}
		for i in 0 .. conv_elems {
			h_init_conv[i] = wave198b_f32_to_f16(f32(((i * 13 + 1) % 17) - 8) * f32(0.03))
		}
		for i in 0 .. ssm_elems {
			h_init_ssm[i] = wave198b_f32_to_f16(f32(((i * 31 + 5) % 23) - 11) * f32(0.02))
		}
		assert memcpy_sync(d_base_conv, h_init_conv.data, u64(conv_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_base_ssm, h_init_ssm.data, u64(ssm_elems) * 2, cuda_memcpy_host_to_device) == 0

		// 1. gdn_step_v2_f16state for seqlen in [1, 3]: CPU FP64 parity + 3x CUDA graph replay bit-exactness
		for seqlen in seqlen_list {
			qkv_elems := int(bsz) * int(seqlen) * width
			ab_elems := int(bsz) * int(seqlen) * int(num_v_heads)
			out_elems := int(bsz) * int(seqlen) * out_row_dim

			mut h_qkv := []u16{len: qkv_elems}
			mut h_a_proj := []u16{len: ab_elems}
			mut h_b_proj := []u16{len: ab_elems}
			for i in 0 .. qkv_elems {
				h_qkv[i] = wave198b_f32_to_f16(f32(((i * 23 + int(bsz) * 7 + int(seqlen) * 3) % 29) - 14) * f32(0.04))
			}
			for i in 0 .. ab_elems {
				h_a_proj[i] = wave198b_f32_to_f16(f32(((i * 7 + 2) % 11) - 5) * f32(0.15))
				h_b_proj[i] = wave198b_f32_to_f16(f32(((i * 5 + 3) % 13) - 6) * f32(0.12))
			}

			ref_out := wave198b_cpu_gdn_ref(h_qkv, h_conv_w, h_conv_b, h_init_conv, h_init_ssm,
				h_a_proj, h_b_proj, h_a_log, h_dt_bias, int(bsz), int(seqlen), int(num_k_heads),
				int(head_k_dim), int(num_v_heads), int(head_v_dim), int(gf))

			assert memcpy_sync(d_qkv, h_qkv.data, u64(qkv_elems) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_a_proj, h_a_proj.data, u64(ab_elems) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_b_proj, h_b_proj.data, u64(ab_elems) * 2, cuda_memcpy_host_to_device) == 0

			// Law 33: poison outputs & staged state with FP16 quiet NaN
			wave198b_poison_f16(d_out, out_elems, stream)
			wave198b_poison_f16(d_stage_conv, conv_elems, stream)
			wave198b_poison_f16(d_stage_ssm, ssm_elems, stream)

			rc := gdn_step_v2_f16state(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
				d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias, unsafe { nil },
				d_out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
				num_gdn_layers, slots, gf, 0, 1, stream)
			assert rc == 0, 'gdn_step_v2_f16state failed bsz=${bsz} seqlen=${seqlen}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut h_out := []u16{len: out_elems}
			assert memcpy_sync(h_out.data, d_out, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
			mut nan_inf := 0
			mut diff_sq := 0.0
			mut ref_sq := 0.0
			for i in 0 .. out_elems {
				if wave198b_is_nan_or_inf_f16(h_out[i]) {
					nan_inf++
				}
				a := f64(wave198b_f16_to_f32(h_out[i]))
				r := ref_out[i]
				d := a - r
				diff_sq += d * d
				ref_sq += r * r
			}
			assert nan_inf == 0, 'gdn_step_v2_f16state bsz=${bsz} seqlen=${seqlen}: nan_inf=${nan_inf}'
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 1e-3, 'gdn_step_v2_f16state bsz=${bsz} seqlen=${seqlen}: rel_l2=${rel_l2}'

			// 3x CUDA graph capture + replay bit-exactness
			assert stream_begin_capture(stream) == 0
			rc_cap := gdn_step_v2_f16state(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
				d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias, unsafe { nil },
				d_out_graph, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
				num_gdn_layers, slots, gf, 0, 1, stream)
			assert rc_cap == 0, 'graph capture failed bsz=${bsz} seqlen=${seqlen}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
			for rep in 0 .. 3 {
				wave198b_poison_f16(d_out_graph, out_elems, stream)
				wave198b_poison_f16(d_stage_conv, conv_elems, stream)
				wave198b_poison_f16(d_stage_ssm, ssm_elems, stream)
				assert graph_launch(ex, stream) == 0
				assert stream_synchronize(stream) == 0
				mut h_out_graph := []u16{len: out_elems}
				assert memcpy_sync(h_out_graph.data, d_out_graph, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
				for i in 0 .. out_elems {
					assert h_out_graph[i] == h_out[i], 'graph mismatch bsz=${bsz} seqlen=${seqlen} rep=${rep} idx=${i}: graph=${h_out_graph[i]} eager=${h_out[i]}'
				}
			}
			graph_destroy_pair(gr, ex)
		}

		// 2. gdn_step_v2_f16state_fused_norm_had (seqlen=1): CPU FP64 parity + 3x CUDA graph replay bit-exactness
		z_elems := int(bsz) * out_row_dim
		qkv1_elems := int(bsz) * width
		ab1_elems := int(bsz) * int(num_v_heads)
		mut h_qkv1 := []u16{len: qkv1_elems}
		mut h_a1 := []u16{len: ab1_elems}
		mut h_b1 := []u16{len: ab1_elems}
		mut h_z := []u16{len: z_elems}
		for i in 0 .. qkv1_elems {
			h_qkv1[i] = wave198b_f32_to_f16(f32(((i * 23 + int(bsz) * 7) % 29) - 14) * f32(0.04))
		}
		for i in 0 .. ab1_elems {
			h_a1[i] = wave198b_f32_to_f16(f32(((i * 7 + 2) % 11) - 5) * f32(0.15))
			h_b1[i] = wave198b_f32_to_f16(f32(((i * 5 + 3) % 13) - 6) * f32(0.12))
		}
		for i in 0 .. z_elems {
			h_z[i] = wave198b_f32_to_f16(f32(((i * 19 + 4) % 21) - 10) * f32(0.08))
		}
		assert memcpy_sync(d_qkv, h_qkv1.data, u64(qkv1_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_a_proj, h_a1.data, u64(ab1_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_b_proj, h_b1.data, u64(ab1_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_z, h_z.data, u64(z_elems) * 2, cuda_memcpy_host_to_device) == 0

		ref_y1 := wave198b_cpu_gdn_ref(h_qkv1, h_conv_w, h_conv_b, h_init_conv, h_init_ssm,
			h_a1, h_b1, h_a_log, h_dt_bias, int(bsz), 1, int(num_k_heads), int(head_k_dim),
			int(num_v_heads), int(head_v_dim), int(gf))
		mut ref_had := []f64{len: z_elems}
		for b in 0 .. int(bsz) {
			for h in 0 .. int(num_v_heads) {
				off := b * out_row_dim + h * 128
				mut sq := 0.0
				for j in 0 .. 128 {
					y := ref_y1[off + j]
					sq += y * y
				}
				inv_rms := 1.0 / math.sqrt(sq / 128.0 + 1e-6)
				mut v := []f64{len: 128}
				for j in 0 .. 128 {
					y := ref_y1[off + j]
					z := f64(wave198b_f16_to_f32(h_z[off + j]))
					w := f64(wave198b_f16_to_f32(h_norm_w[j]))
					s := f64(wave198b_f16_to_f32(h_suh[h * 128 + j]))
					v[j] = (y * inv_rms) * ((w * s) * wave198b_silu(z))
				}
				hv := wave198b_had128(v)
				for j in 0 .. 128 {
					ref_had[off + j] = hv[j]
				}
			}
		}

		wave198b_poison_f16(d_out_had, z_elems, stream)
		wave198b_poison_f16(d_stage_conv, conv_elems, stream)
		wave198b_poison_f16(d_stage_ssm, ssm_elems, stream)
		rc_f := gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv,
			d_base_ssm, d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias,
			unsafe { nil }, unsafe { nil }, d_z, d_norm_w, d_suh, d_out_had, f32(1e-6), 0,
			bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots,
			gf, 0, 1, stream)
		assert rc_f == 0, 'gdn_step_v2_f16state_fused_norm_had failed bsz=${bsz}: rc=${rc_f}'
		assert stream_synchronize(stream) == 0

		mut h_had := []u16{len: z_elems}
		assert memcpy_sync(h_had.data, d_out_had, u64(z_elems) * 2, cuda_memcpy_device_to_host) == 0
		mut had_nan := 0
		mut had_diff_sq := 0.0
		mut had_ref_sq := 0.0
		for i in 0 .. z_elems {
			if wave198b_is_nan_or_inf_f16(h_had[i]) {
				had_nan++
			}
			a := f64(wave198b_f16_to_f32(h_had[i]))
			r := ref_had[i]
			d := a - r
			had_diff_sq += d * d
			had_ref_sq += r * r
		}
		assert had_nan == 0, 'fused_norm_had bsz=${bsz}: nan_inf=${had_nan}'
		had_rel_l2 := math.sqrt(had_diff_sq / math.max(had_ref_sq, 1e-12))
		assert had_rel_l2 < 1e-3, 'fused_norm_had bsz=${bsz}: rel_l2=${had_rel_l2}'

		// 3x CUDA graph capture + replay bit-exactness
		assert stream_begin_capture(stream) == 0
		rc_fcap := gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv,
			d_base_ssm, d_stage_conv, d_stage_ssm, d_a_proj, d_b_proj, d_a_log, d_dt_bias,
			unsafe { nil }, unsafe { nil }, d_z, d_norm_w, d_suh, d_out_had_graph, f32(1e-6),
			0, bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers,
			slots, gf, 0, 1, stream)
		assert rc_fcap == 0, 'fused_norm_had graph capture failed bsz=${bsz}: rc=${rc_fcap}'
		mut gr_f := Graph(unsafe { nil })
		mut ex_f := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr_f, &ex_f) == 0
		for rep in 0 .. 3 {
			wave198b_poison_f16(d_out_had_graph, z_elems, stream)
			wave198b_poison_f16(d_stage_conv, conv_elems, stream)
			wave198b_poison_f16(d_stage_ssm, ssm_elems, stream)
			assert graph_launch(ex_f, stream) == 0
			assert stream_synchronize(stream) == 0
			mut h_had_graph := []u16{len: z_elems}
			assert memcpy_sync(h_had_graph.data, d_out_had_graph, u64(z_elems) * 2, cuda_memcpy_device_to_host) == 0
			for i in 0 .. z_elems {
				assert h_had_graph[i] == h_had[i], 'fused_norm_had graph mismatch bsz=${bsz} rep=${rep} idx=${i}: graph=${h_had_graph[i]} eager=${h_had[i]}'
			}
		}
		graph_destroy_pair(gr_f, ex_f)
	}
}
