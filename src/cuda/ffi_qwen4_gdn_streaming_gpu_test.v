// Qwen4 GDN v2 decode L1 streaming and in-place QK conv1d parity
// and CUDA graph replay GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave199a_gpu_test.v
// =============================================================================

fn wave199a_f32_to_f16(v f32) u16 {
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

fn wave199a_f16_to_f32(h u16) f32 {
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

fn wave199a_is_nan_or_inf_f16(h u16) bool {
	return (h & 0x7c00) == 0x7c00
}

fn wave199a_poison_f16(d_ptr voidptr, elems int, stream Stream) {
	mut h := []u16{len: elems, init: u16(0x7e00)}
	assert memcpy_sync(d_ptr, h.data, u64(elems) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn wave199a_silu(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn wave199a_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn wave199a_softplus(x f64) f64 {
	if x > 20.0 {
		return x
	}
	return math.log(1.0 + math.exp(x))
}

fn wave199a_had128(v []f64) []f64 {
	mut a := v.clone()
	mut step := 1
	for step < 128 {
		for i := 0; i < 128; i += step * 2 {
			for j in 0 .. step {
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

// Independent CPU FP64 reference for multi-step GDN recurrence (2-pass L1-cached streaming parity).
fn wave199a_cpu_gdn_ref(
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
		conv_state[i] = f64(wave199a_f16_to_f32(init_conv[i]))
	}
	mut ssm_state := []f64{len: bsz * ssm_per_ls}
	for i in 0 .. ssm_state.len {
		ssm_state[i] = f64(wave199a_f16_to_f32(init_ssm[i]))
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
				conv_state[cs_off + 3] = f64(wave199a_f16_to_f32(qkv[tok * width + c]))
				mut acc := f64(wave199a_f16_to_f32(conv_b[c]))
				for k in 0 .. 4 {
					acc += conv_state[cs_off + k] * f64(wave199a_f16_to_f32(conv_w[c * 4 + k]))
				}
				conv_out[c] = wave199a_silu(acc)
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

				a_in := f64(wave199a_f16_to_f32(a_proj[tok * num_v_heads + h]))
				b_in := f64(wave199a_f16_to_f32(b_proj[tok * num_v_heads + h]))
				g := -math.exp(f64(a_log[h])) * wave199a_softplus(a_in + f64(dt_bias[h]))
				decay := math.exp(g)
				beta := wave199a_sigmoid(b_in)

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

fn test_gpu_wave199a_gdn_v2_decode_l1_streaming_parity_and_graph() {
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
		h_conv_w[i] = wave199a_f32_to_f16(f32(((i * 19 + 5) % 21) - 10) * f32(0.03))
	}
	for i in 0 .. h_conv_b.len {
		h_conv_b[i] = wave199a_f32_to_f16(f32(((i * 13 + 7) % 15) - 7) * f32(0.01))
	}
	mut h_a_log := []f32{len: int(num_v_heads)}
	mut h_dt_bias := []f32{len: int(num_v_heads)}
	for h in 0 .. int(num_v_heads) {
		h_a_log[h] = f32(-1.4) + f32(h) * f32(0.25)
		h_dt_bias[h] = f32(-0.4) + f32(h) * f32(0.12)
	}
	mut h_norm_w := []u16{len: int(head_v_dim)}
	for i in 0 .. int(head_v_dim) {
		h_norm_w[i] = wave199a_f32_to_f16(f32(0.80) + f32(i % 9) * f32(0.04))
	}
	mut h_suh := []u16{len: out_row_dim}
	for i in 0 .. out_row_dim {
		h_suh[i] = wave199a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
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
			h_init_conv[i] = wave199a_f32_to_f16(f32(((i * 11 + 3) % 19) - 9) * f32(0.03))
		}
		for i in 0 .. ssm_elems {
			h_init_ssm[i] = wave199a_f32_to_f16(f32(((i * 29 + 7) % 23) - 11) * f32(0.02))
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
				h_qkv[i] = wave199a_f32_to_f16(f32(((i * 23 + int(bsz) * 5 + int(seqlen) * 7) % 29) - 14) * f32(0.04))
			}
			for i in 0 .. ab_elems {
				h_a_proj[i] = wave199a_f32_to_f16(f32(((i * 7 + 3) % 11) - 5) * f32(0.15))
				h_b_proj[i] = wave199a_f32_to_f16(f32(((i * 5 + 1) % 13) - 6) * f32(0.12))
			}

			ref_out := wave199a_cpu_gdn_ref(h_qkv, h_conv_w, h_conv_b, h_init_conv, h_init_ssm,
				h_a_proj, h_b_proj, h_a_log, h_dt_bias, int(bsz), int(seqlen), int(num_k_heads),
				int(head_k_dim), int(num_v_heads), int(head_v_dim), int(gf))

			assert memcpy_sync(d_qkv, h_qkv.data, u64(qkv_elems) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_a_proj, h_a_proj.data, u64(ab_elems) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_b_proj, h_b_proj.data, u64(ab_elems) * 2, cuda_memcpy_host_to_device) == 0

			// Law 33: poison outputs & staged state with FP16 quiet NaN
			wave199a_poison_f16(d_out, out_elems, stream)
			wave199a_poison_f16(d_stage_conv, conv_elems, stream)
			wave199a_poison_f16(d_stage_ssm, ssm_elems, stream)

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
				if wave199a_is_nan_or_inf_f16(h_out[i]) {
					nan_inf++
				}
				a := f64(wave199a_f16_to_f32(h_out[i]))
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
				wave199a_poison_f16(d_out_graph, out_elems, stream)
				wave199a_poison_f16(d_stage_conv, conv_elems, stream)
				wave199a_poison_f16(d_stage_ssm, ssm_elems, stream)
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
			h_qkv1[i] = wave199a_f32_to_f16(f32(((i * 23 + int(bsz) * 5) % 29) - 14) * f32(0.04))
		}
		for i in 0 .. ab1_elems {
			h_a1[i] = wave199a_f32_to_f16(f32(((i * 7 + 3) % 11) - 5) * f32(0.15))
			h_b1[i] = wave199a_f32_to_f16(f32(((i * 5 + 1) % 13) - 6) * f32(0.12))
		}
		for i in 0 .. z_elems {
			h_z[i] = wave199a_f32_to_f16(f32(((i * 19 + 4) % 21) - 10) * f32(0.08))
		}
		assert memcpy_sync(d_qkv, h_qkv1.data, u64(qkv1_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_a_proj, h_a1.data, u64(ab1_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_b_proj, h_b1.data, u64(ab1_elems) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_z, h_z.data, u64(z_elems) * 2, cuda_memcpy_host_to_device) == 0

		ref_y1 := wave199a_cpu_gdn_ref(h_qkv1, h_conv_w, h_conv_b, h_init_conv, h_init_ssm,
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
					z := f64(wave199a_f16_to_f32(h_z[off + j]))
					w := f64(wave199a_f16_to_f32(h_norm_w[j]))
					s := f64(wave199a_f16_to_f32(h_suh[h * 128 + j]))
					v[j] = (y * inv_rms) * ((w * s) * wave199a_silu(z))
				}
				hv := wave199a_had128(v)
				for j in 0 .. 128 {
					ref_had[off + j] = hv[j]
				}
			}
		}

		wave199a_poison_f16(d_out_had, z_elems, stream)
		wave199a_poison_f16(d_stage_conv, conv_elems, stream)
		wave199a_poison_f16(d_stage_ssm, ssm_elems, stream)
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
			if wave199a_is_nan_or_inf_f16(h_had[i]) {
				had_nan++
			}
			a := f64(wave199a_f16_to_f32(h_had[i]))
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
			wave199a_poison_f16(d_out_had_graph, z_elems, stream)
			wave199a_poison_f16(d_stage_conv, conv_elems, stream)
			wave199a_poison_f16(d_stage_ssm, ssm_elems, stream)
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

// =============================================================================
// Source section: ffi_wave208a_gpu_test.v
// =============================================================================

fn w208a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w208a_f16_to_f32(h u16) f32 {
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

fn w208a_rel_l2_f16(a []u16, b []u16, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		fa := f64(w208a_f16_to_f32(a[i]))
		fb := f64(w208a_f16_to_f32(b[i]))
		d := fa - fb
		diff_sq += d * d
		ref_sq += fb * fb
	}
	return math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
}

fn test_wave208a_gdn_qk_conv_inplace_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_k_heads := 16
	head_k_dim := 128
	num_v_heads := 32
	head_v_dim := 128
	group_factor := num_v_heads / num_k_heads
	gdn_k := 4
	width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	out_row_dim := num_v_heads * head_v_dim
	conv_per_ls := width * gdn_k
	ssm_per_ls := num_v_heads * head_k_dim * head_v_dim
	norm_eps := f32(1e-6)
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	for rows in [1, 4, 8] {
		slots := rows
		mut seed := u32(0x208A0000 + rows * 17)

		mut h_conv_w := []u16{len: width * gdn_k}
		for i in 0 .. h_conv_w.len {
			seed = seed * 1664525 + 1013904223
			h_conv_w[i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
		}
		mut h_conv_b := []u16{len: width}
		for i in 0 .. h_conv_b.len {
			seed = seed * 1664525 + 1013904223
			h_conv_b[i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05)
		}
		mut h_a_log := []f32{len: num_v_heads}
		mut h_dt_bias := []f32{len: num_v_heads}
		for i in 0 .. num_v_heads {
			seed = seed * 1664525 + 1013904223
			h_a_log[i] = -1.5 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
			seed = seed * 1664525 + 1013904223
			h_dt_bias[i] = (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2
		}
		mut h_norm_w := []u16{len: head_v_dim}
		for i in 0 .. head_v_dim {
			seed = seed * 1664525 + 1013904223
			h_norm_w[i] = w208a_f32_to_f16(0.9 + (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.2)
		}
		mut h_suh := []u16{len: out_row_dim}
		for i in 0 .. out_row_dim {
			seed = seed * 1664525 + 1013904223
			h_suh[i] = if (seed & 0x80000000) != 0 {
				w208a_f32_to_f16(-1.0)
			} else {
				w208a_f32_to_f16(1.0)
			}
		}
		mut h_slots := []i32{len: rows}
		for r in 0 .. rows {
			h_slots[r] = i32(r)
		}

		// Initial conv and SSM states
		mut h_conv_init := []u16{len: slots * conv_per_ls}
		for i in 0 .. h_conv_init.len {
			seed = seed * 1664525 + 1013904223
			h_conv_init[i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.3)
		}
		mut h_ssm_init := []u16{len: slots * ssm_per_ls}
		for i in 0 .. h_ssm_init.len {
			seed = seed * 1664525 + 1013904223
			h_ssm_init[i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
		}

		// 3 consecutive decode steps of inputs
		num_steps := 3
		mut h_qkv_steps := [][]u16{len: num_steps}
		mut h_a_steps := [][]u16{len: num_steps}
		mut h_b_steps := [][]u16{len: num_steps}
		mut h_z_steps := [][]u16{len: num_steps}
		for s in 0 .. num_steps {
			h_qkv_steps[s] = []u16{len: rows * width}
			for i in 0 .. h_qkv_steps[s].len {
				seed = seed * 1664525 + 1013904223
				h_qkv_steps[s][i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.4)
			}
			h_a_steps[s] = []u16{len: rows * num_v_heads}
			h_b_steps[s] = []u16{len: rows * num_v_heads}
			for i in 0 .. rows * num_v_heads {
				seed = seed * 1664525 + 1013904223
				h_a_steps[s][i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.3)
				seed = seed * 1664525 + 1013904223
				h_b_steps[s][i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.3)
			}
			h_z_steps[s] = []u16{len: rows * out_row_dim}
			for i in 0 .. h_z_steps[s].len {
				seed = seed * 1664525 + 1013904223
				h_z_steps[s][i] = w208a_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.4)
			}
		}

		// Allocate device buffers
		d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
		d_conv_b := malloc_device(u64(h_conv_b.len) * 2) or { panic(err) }
		d_a_log := malloc_device(u64(h_a_log.len) * 4) or { panic(err) }
		d_dt_bias := malloc_device(u64(h_dt_bias.len) * 4) or { panic(err) }
		d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
		d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
		d_slots := malloc_device(u64(h_slots.len) * 4) or { panic(err) }
		d_qkv := malloc_device(u64(rows * width) * 2) or { panic(err) }
		d_a := malloc_device(u64(rows * num_v_heads) * 2) or { panic(err) }
		d_b := malloc_device(u64(rows * num_v_heads) * 2) or { panic(err) }
		d_z := malloc_device(u64(rows * out_row_dim) * 2) or { panic(err) }
		d_base_conv := malloc_device(u64(slots * conv_per_ls + canary_n) * 2) or { panic(err) }
		d_base_ssm := malloc_device(u64(slots * ssm_per_ls + canary_n) * 2) or { panic(err) }
		d_stage_conv := malloc_device(u64(slots * conv_per_ls + canary_n) * 2) or { panic(err) }
		d_stage_ssm := malloc_device(u64(slots * ssm_per_ls + canary_n) * 2) or { panic(err) }
		d_out_had := malloc_device(u64(rows * out_row_dim + canary_n) * 2) or { panic(err) }
		d_out_ref := malloc_device(u64(rows * out_row_dim + canary_n) * 2) or { panic(err) }

		assert memcpy_sync(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_conv_b, h_conv_b.data, u64(h_conv_b.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_a_log, h_a_log.data, u64(h_a_log.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dt_bias, h_dt_bias.data, u64(h_dt_bias.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_slots, h_slots.data, u64(h_slots.len) * 4, cuda_memcpy_host_to_device) == 0

		// Prepare host poison + canary buffers
		mut h_out_poison := []u16{len: rows * out_row_dim + canary_n, init: nan_h}
		for i in rows * out_row_dim .. h_out_poison.len {
			h_out_poison[i] = canary_h
		}
		mut h_conv_buf := []u16{len: slots * conv_per_ls + canary_n, init: canary_h}
		for i in 0 .. h_conv_init.len {
			h_conv_buf[i] = h_conv_init[i]
		}
		mut h_ssm_buf := []u16{len: slots * ssm_per_ls + canary_n, init: canary_h}
		for i in 0 .. h_ssm_init.len {
			h_ssm_buf[i] = h_ssm_init[i]
		}

		// Expected CPU 4-tap conv_state ring tracker
		mut h_conv_expected := h_conv_init.clone()

		// Upload initial state for in-place (staged_mode = 0 -> qk_mode = 2)
		assert memcpy_sync(d_base_conv, h_conv_buf.data, u64(h_conv_buf.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_base_ssm, h_ssm_buf.data, u64(h_ssm_buf.len) * 2, cuda_memcpy_host_to_device) == 0

		// Run 3 consecutive decode steps in-place and compare conv_state shift + staged_mode=1 parity on step 0
		for s in 0 .. num_steps {
			assert memcpy_sync(d_qkv, h_qkv_steps[s].data, u64(rows * width) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_a, h_a_steps[s].data, u64(rows * num_v_heads) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_b, h_b_steps[s].data, u64(rows * num_v_heads) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_z, h_z_steps[s].data, u64(rows * out_row_dim) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out_had, h_out_poison.data, u64(h_out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

			// On step 0, also run staged_mode=1 reference (src_conv != dst_conv, qk_mode=1) from identical initial state
			if s == 0 {
				assert memcpy_sync(d_stage_conv, h_conv_buf.data, u64(h_conv_buf.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_stage_ssm, h_ssm_buf.data, u64(h_ssm_buf.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_out_ref, h_out_poison.data, u64(h_out_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc_ref := unsafe {
					gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
						d_stage_conv, d_stage_ssm, d_a, d_b, d_a_log, d_dt_bias,
						&i32(d_slots), nil, d_z, d_norm_w, d_suh, d_out_ref,
						norm_eps, 0, i32(rows), 1, i32(num_k_heads), i32(head_k_dim),
						i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor), 0, 1, stream)
				}
				assert rc_ref == 0, 'staged_mode=1 ref failed rows=${rows}: rc=${rc_ref}'
				assert stream_synchronize(stream) == 0
			}

			// In-place decode step (staged_mode=0 -> qk_mode=2)
			rc := unsafe {
				gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
					nil, nil, d_a, d_b, d_a_log, d_dt_bias,
					&i32(d_slots), nil, d_z, d_norm_w, d_suh, d_out_had,
					norm_eps, 0, i32(rows), 1, i32(num_k_heads), i32(head_k_dim),
					i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor), 0, 0, stream)
			}
			assert rc == 0, 'in-place step failed rows=${rows} step=${s}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			// Advance expected CPU 4-tap conv_state ring
			for r in 0 .. rows {
				for col in 0 .. width {
					base := r * conv_per_ls + col * gdn_k
					h_conv_expected[base + 0] = h_conv_expected[base + 1]
					h_conv_expected[base + 1] = h_conv_expected[base + 2]
					h_conv_expected[base + 2] = h_conv_expected[base + 3]
					h_conv_expected[base + 3] = h_qkv_steps[s][r * width + col]
				}
			}

			// Read back conv_state and out_had
			mut h_conv_got := []u16{len: slots * conv_per_ls + canary_n}
			assert memcpy_sync(h_conv_got.data, d_base_conv, u64(h_conv_got.len) * 2, cuda_memcpy_device_to_host) == 0
			mut h_out_got := []u16{len: rows * out_row_dim + canary_n}
			assert memcpy_sync(h_out_got.data, d_out_had, u64(h_out_got.len) * 2, cuda_memcpy_device_to_host) == 0

			// Verify exact bit-for-bit 4-tap conv_state ring shift (Q, K, and V)
			for i in 0 .. h_conv_expected.len {
				assert h_conv_got[i] == h_conv_expected[i], 'conv_state mismatch rows=${rows} step=${s} idx=${i}: got=0x${h_conv_got[i]:x} exp=0x${h_conv_expected[i]:x}'
			}
			// Verify no NaN and intact trailing canaries
			for i in 0 .. rows * out_row_dim {
				assert !math.is_nan(f64(w208a_f16_to_f32(h_out_got[i]))), 'NaN in out_had rows=${rows} step=${s} idx=${i}'
			}
			for i in rows * out_row_dim .. h_out_got.len {
				assert h_out_got[i] == canary_h, 'out_had canary clobbered rows=${rows} step=${s}'
			}
			for i in slots * conv_per_ls .. h_conv_got.len {
				assert h_conv_got[i] == canary_h, 'conv_state canary clobbered rows=${rows} step=${s}'
			}

			// On step 0, verify parity vs staged_mode=1 reference
			if s == 0 {
				mut h_out_ref := []u16{len: rows * out_row_dim + canary_n}
				assert memcpy_sync(h_out_ref.data, d_out_ref, u64(h_out_ref.len) * 2, cuda_memcpy_device_to_host) == 0
				rel := w208a_rel_l2_f16(h_out_got, h_out_ref, rows * out_row_dim)
				assert rel < 1e-4, 'in-place vs staged_mode=1 rel_l2=${rel} rows=${rows}'
			}
		}

		// 3x bit-exact CUDA graph replays (with Law 33 NaN poisoning before each replay)
		assert memcpy_sync(d_qkv, h_qkv_steps[0].data, u64(rows * width) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_a, h_a_steps[0].data, u64(rows * num_v_heads) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_b, h_b_steps[0].data, u64(rows * num_v_heads) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_z, h_z_steps[0].data, u64(rows * out_row_dim) * 2, cuda_memcpy_host_to_device) == 0

		mut graph := Graph(unsafe { nil })
		mut graph_exec := GraphExec(unsafe { nil })
		assert stream_begin_capture(stream) == 0, 'stream_begin_capture failed rows=${rows}'
		rc_cap := unsafe {
			gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, d_conv_b, d_base_conv, d_base_ssm,
				nil, nil, d_a, d_b, d_a_log, d_dt_bias,
				&i32(d_slots), nil, d_z, d_norm_w, d_suh, d_out_had,
				norm_eps, 0, i32(rows), 1, i32(num_k_heads), i32(head_k_dim),
				i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor), 0, 0, stream)
		}
		assert rc_cap == 0, 'graph capture launch failed rows=${rows}: rc=${rc_cap}'
		assert stream_end_capture_and_instantiate(stream, &graph, &graph_exec) == 0, 'stream_end_capture_and_instantiate failed rows=${rows}'

		mut h_graph_out_0 := []u16{len: rows * out_row_dim + canary_n}
		mut h_graph_conv_0 := []u16{len: slots * conv_per_ls + canary_n}
		mut h_graph_ssm_0 := []u16{len: slots * ssm_per_ls + canary_n}
		for rep in 0 .. 3 {
			// Reset initial states and poison out_had before each replay
			assert memcpy_sync(d_base_conv, h_conv_buf.data, u64(h_conv_buf.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_base_ssm, h_ssm_buf.data, u64(h_ssm_buf.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out_had, h_out_poison.data, u64(h_out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

			assert graph_launch(graph_exec, stream) == 0, 'graph_launch failed rows=${rows} rep=${rep}'
			assert stream_synchronize(stream) == 0

			mut h_out_rep := []u16{len: rows * out_row_dim + canary_n}
			mut h_conv_rep := []u16{len: slots * conv_per_ls + canary_n}
			mut h_ssm_rep := []u16{len: slots * ssm_per_ls + canary_n}
			assert memcpy_sync(h_out_rep.data, d_out_had, u64(h_out_rep.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(h_conv_rep.data, d_base_conv, u64(h_conv_rep.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(h_ssm_rep.data, d_base_ssm, u64(h_ssm_rep.len) * 2, cuda_memcpy_device_to_host) == 0

			for i in rows * out_row_dim .. h_out_rep.len {
				assert h_out_rep[i] == canary_h, 'graph replay out_had canary clobbered rows=${rows} rep=${rep}'
			}
			for i in slots * conv_per_ls .. h_conv_rep.len {
				assert h_conv_rep[i] == canary_h, 'graph replay conv canary clobbered rows=${rows} rep=${rep}'
			}
			for i in slots * ssm_per_ls .. h_ssm_rep.len {
				assert h_ssm_rep[i] == canary_h, 'graph replay ssm canary clobbered rows=${rows} rep=${rep}'
			}
			if rep == 0 {
				h_graph_out_0 = h_out_rep.clone()
				h_graph_conv_0 = h_conv_rep.clone()
				h_graph_ssm_0 = h_ssm_rep.clone()
			} else {
				for i in 0 .. rows * out_row_dim {
					assert h_out_rep[i] == h_graph_out_0[i], 'graph replay out_had drift rows=${rows} rep=${rep} idx=${i}'
				}
				for i in 0 .. slots * conv_per_ls {
					assert h_conv_rep[i] == h_graph_conv_0[i], 'graph replay conv drift rows=${rows} rep=${rep} idx=${i}'
				}
				for i in 0 .. slots * ssm_per_ls {
					assert h_ssm_rep[i] == h_graph_ssm_0[i], 'graph replay ssm drift rows=${rows} rep=${rep} idx=${i}'
				}
			}
		}

		graph_destroy_pair(graph, graph_exec)

		free_device(d_conv_w)
		free_device(d_conv_b)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_slots)
		free_device(d_qkv)
		free_device(d_a)
		free_device(d_b)
		free_device(d_z)
		free_device(d_base_conv)
		free_device(d_base_ssm)
		free_device(d_stage_conv)
		free_device(d_stage_ssm)
		free_device(d_out_had)
		free_device(d_out_ref)
	}
}
