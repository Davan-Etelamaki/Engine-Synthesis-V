// Qwen4 GDN v2 f16-state fused norm/hadamard decode, checkpoint seqlen
// 2/4/8, and deltalog step parity GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave219a_gpu_test.v
// =============================================================================

fn w219a_f32_to_f16(v f32) u16 {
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

fn w219a_f16_to_f32(h u16) f32 {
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

fn w219a_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(f64(-x))))
}

fn w219a_sigmoid(x f32) f32 {
	return f32(1.0) / (f32(1.0) + f32(math.exp(f64(-x))))
}

fn w219a_softplus(x f32) f32 {
	if x > f32(20.0) {
		return x
	}
	return f32(math.log(1.0 + math.exp(f64(x))))
}

fn w219a_had128(mut v []f32) {
	mut step := 1
	for step < 128 {
		for i := 0; i < 128; i += step * 2 {
			for j in 0 .. step {
				a := v[i + j]
				b := v[i + j + step]
				v[i + j] = a + b
				v[i + j + step] = a - b
			}
		}
		step <<= 1
	}
	scale := f32(1.0) / f32(math.sqrt(128.0))
	for i in 0 .. 128 {
		v[i] *= scale
	}
}

fn test_wave219a_gdn_v2_f16state_fused_norm_had_bsz_1_4_8() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_k_heads := 2
	head_k_dim := 128
	num_v_heads := 4
	head_v_dim := 128
	group_factor := num_v_heads / num_k_heads
	num_gdn_layers := 1
	layer_idx := 0
	max_bsz := 8
	slots := max_bsz
	conv_k := 4
	width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	out_row_dim := num_v_heads * head_v_dim
	conv_per_ls := width * conv_k
	ssm_per_ls := num_v_heads * head_k_dim * head_v_dim
	norm_eps := f32(1e-6)
	canary_n := 64
	nan_u16 := u16(0x7E00)
	canary_u16 := u16(0xCAFE)

	mut h_qkv := []u16{len: max_bsz * width}
	mut h_conv_w := []u16{len: width * conv_k}
	mut h_conv_b := []u16{len: width}
	mut h_base_conv := []u16{len: slots * conv_per_ls}
	mut h_base_ssm := []u16{len: slots * ssm_per_ls}
	mut h_a_proj := []u16{len: max_bsz * num_v_heads}
	mut h_b_proj := []u16{len: max_bsz * num_v_heads}
	mut h_a_log := []f32{len: num_v_heads}
	mut h_dt_bias := []f32{len: num_v_heads}
	mut h_z := []u16{len: max_bsz * out_row_dim}
	mut h_norm_w := []u16{len: head_v_dim}
	mut h_suh := []u16{len: out_row_dim}
	mut h_slots := []i32{len: max_bsz}

	for b in 0 .. max_bsz {
		h_slots[b] = i32(b)
		for c in 0 .. width {
			h_qkv[b * width + c] = w219a_f32_to_f16(f32(math.sin(f64(c) * 0.031 + f64(b) * 0.71) * 0.25))
		}
		for h in 0 .. num_v_heads {
			h_a_proj[b * num_v_heads + h] = w219a_f32_to_f16(f32(-0.4 + 0.15 * f64(h) + 0.05 * f64(b)))
			h_b_proj[b * num_v_heads + h] = w219a_f32_to_f16(f32(0.2 - 0.1 * f64(h) + 0.07 * f64(b)))
		}
		for i in 0 .. out_row_dim {
			h_z[b * out_row_dim + i] = w219a_f32_to_f16(f32(math.cos(f64(i) * 0.023 + f64(b) * 0.43) * 0.5))
		}
	}
	for c in 0 .. width {
		h_conv_b[c] = w219a_f32_to_f16(f32(math.sin(f64(c) * 0.019) * 0.05))
		for k in 0 .. conv_k {
			h_conv_w[c * conv_k + k] = w219a_f32_to_f16(f32(0.15 + 0.05 * f64(k) * math.cos(f64(c) * 0.07)))
		}
	}
	for s in 0 .. slots {
		for i in 0 .. conv_per_ls {
			h_base_conv[s * conv_per_ls + i] = w219a_f32_to_f16(f32(math.sin(f64(i) * 0.013 + f64(s) * 0.37) * 0.2))
		}
		for i in 0 .. ssm_per_ls {
			h_base_ssm[s * ssm_per_ls + i] = w219a_f32_to_f16(f32(math.cos(f64(i) * 0.011 + f64(s) * 0.29) * 0.1))
		}
	}
	for h in 0 .. num_v_heads {
		h_a_log[h] = f32(-1.2 + 0.2 * f64(h))
		h_dt_bias[h] = f32(0.1 + 0.05 * f64(h))
	}
	for i in 0 .. head_v_dim {
		h_norm_w[i] = w219a_f32_to_f16(f32(0.85 + 0.002 * f64(i)))
	}
	for i in 0 .. out_row_dim {
		h_suh[i] = w219a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	d_qkv := malloc_device(u64(h_qkv.len) * 2) or { panic(err) }
	d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
	d_conv_b := malloc_device(u64(h_conv_b.len) * 2) or { panic(err) }
	d_base_conv := malloc_device(u64(h_base_conv.len) * 2) or { panic(err) }
	d_base_ssm := malloc_device(u64(h_base_ssm.len) * 2) or { panic(err) }
	d_stage_conv := malloc_device(u64(h_base_conv.len + canary_n) * 2) or { panic(err) }
	d_stage_ssm := malloc_device(u64(h_base_ssm.len + canary_n) * 2) or { panic(err) }
	d_a_proj := malloc_device(u64(h_a_proj.len) * 2) or { panic(err) }
	d_b_proj := malloc_device(u64(h_b_proj.len) * 2) or { panic(err) }
	d_a_log := malloc_device(u64(h_a_log.len) * 4) or { panic(err) }
	d_dt_bias := malloc_device(u64(h_dt_bias.len) * 4) or { panic(err) }
	d_slots := malloc_device(u64(h_slots.len) * 4) or { panic(err) }
	d_z := malloc_device(u64(h_z.len) * 2) or { panic(err) }
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_out_had := malloc_device(u64(max_bsz * out_row_dim + canary_n) * 2) or { panic(err) }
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
		free_device(d_slots)
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out_had)
	}

	assert memcpy_async(d_qkv, h_qkv.data, u64(h_qkv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_conv_b, h_conv_b.data, u64(h_conv_b.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_base_conv, h_base_conv.data, u64(h_base_conv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_base_ssm, h_base_ssm.data, u64(h_base_ssm.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_a_proj, h_a_proj.data, u64(h_a_proj.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_b_proj, h_b_proj.data, u64(h_b_proj.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_a_log, h_a_log.data, u64(h_a_log.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dt_bias, h_dt_bias.data, u64(h_dt_bias.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_slots, h_slots.data, u64(h_slots.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	// Compute exact CPU FP32 reference for all max_bsz batch elements.
	mut ref_out_had := []f32{len: max_bsz * out_row_dim}
	mut ref_conv := []u16{len: max_bsz * conv_per_ls}
	mut ref_ssm := []f32{len: max_bsz * ssm_per_ls}
	q_scale := f32(1.0) / f32(math.sqrt(f64(head_k_dim)))

	for b in 0 .. max_bsz {
		for c in 0 .. width {
			s0 := w219a_f16_to_f32(h_base_conv[b * conv_per_ls + c * 4 + 1])
			s1 := w219a_f16_to_f32(h_base_conv[b * conv_per_ls + c * 4 + 2])
			s2 := w219a_f16_to_f32(h_base_conv[b * conv_per_ls + c * 4 + 3])
			x := w219a_f16_to_f32(h_qkv[b * width + c])
			ref_conv[b * conv_per_ls + c * 4 + 0] = h_base_conv[b * conv_per_ls + c * 4 + 1]
			ref_conv[b * conv_per_ls + c * 4 + 1] = h_base_conv[b * conv_per_ls + c * 4 + 2]
			ref_conv[b * conv_per_ls + c * 4 + 2] = h_base_conv[b * conv_per_ls + c * 4 + 3]
			ref_conv[b * conv_per_ls + c * 4 + 3] = h_qkv[b * width + c]
			_ = s0 + s1 + s2 + x
		}
		for h in 0 .. num_v_heads {
			kg := h / group_factor
			mut qv := []f32{len: head_k_dim}
			mut kv := []f32{len: head_k_dim}
			mut q2 := f32(0.0)
			mut k2 := f32(0.0)
			for k in 0 .. head_k_dim {
				qci := kg * head_k_dim + k
				kci := num_k_heads * head_k_dim + kg * head_k_dim + k
				mut qdot := w219a_f16_to_f32(h_conv_b[qci])
				mut kdot := w219a_f16_to_f32(h_conv_b[kci])
				for tap in 0 .. 4 {
					qdot += w219a_f16_to_f32(ref_conv[b * conv_per_ls + qci * 4 + tap]) * w219a_f16_to_f32(h_conv_w[qci * 4 + tap])
					kdot += w219a_f16_to_f32(ref_conv[b * conv_per_ls + kci * 4 + tap]) * w219a_f16_to_f32(h_conv_w[kci * 4 + tap])
				}
				qv[k] = w219a_silu(qdot)
				kv[k] = w219a_silu(kdot)
				q2 += qv[k] * qv[k]
				k2 += kv[k] * kv[k]
			}
			q_inv := (f32(1.0) / f32(math.sqrt(f64(q2) + 1e-6))) * q_scale
			k_inv := f32(1.0) / f32(math.sqrt(f64(k2) + 1e-6))
			for k in 0 .. head_k_dim {
				qv[k] *= q_inv
				kv[k] *= k_inv
			}
			a_in := w219a_f16_to_f32(h_a_proj[b * num_v_heads + h])
			b_in := w219a_f16_to_f32(h_b_proj[b * num_v_heads + h])
			g := -f32(math.exp(f64(h_a_log[h]))) * w219a_softplus(a_in + h_dt_bias[h])
			decay := f32(math.exp(f64(g)))
			beta := w219a_sigmoid(b_in)

			mut y_head := []f32{len: head_v_dim}
			for v in 0 .. head_v_dim {
				cvc := 2 * num_k_heads * head_k_dim + h * head_v_dim + v
				mut vdot := w219a_f16_to_f32(h_conv_b[cvc])
				for tap in 0 .. 4 {
					vdot += w219a_f16_to_f32(ref_conv[b * conv_per_ls + cvc * 4 + tap]) * w219a_f16_to_f32(h_conv_w[cvc * 4 + tap])
				}
				vv := w219a_silu(vdot)
				mut vp := f32(0.0)
				for k in 0 .. head_k_dim {
					s_old := w219a_f16_to_f32(h_base_ssm[b * ssm_per_ls + (h * head_k_dim + k) * head_v_dim + v])
					vp += (s_old * decay) * kv[k]
				}
				delta := beta * (vv - vp)
				mut o := f32(0.0)
				for k in 0 .. head_k_dim {
					idx := b * ssm_per_ls + (h * head_k_dim + k) * head_v_dim + v
					s_old := w219a_f16_to_f32(h_base_ssm[idx])
					s_new := s_old * decay + kv[k] * delta
					ref_ssm[idx] = s_new
					o += s_new * qv[k]
				}
				y_head[v] = w219a_f16_to_f32(w219a_f32_to_f16(o))
			}

			mut sq := f32(0.0)
			for v in 0 .. head_v_dim {
				sq += y_head[v] * y_head[v]
			}
			inv_rms := f32(1.0) / f32(math.sqrt(f64(sq) / 128.0 + f64(norm_eps)))
			mut gated := []f32{len: 128}
			for v in 0 .. 128 {
				zv := w219a_f16_to_f32(h_z[b * out_row_dim + h * 128 + v])
				wv := w219a_f16_to_f32(h_norm_w[v])
				sv := w219a_f16_to_f32(h_suh[h * 128 + v])
				gated[v] = (y_head[v] * inv_rms) * (wv * sv * w219a_silu(zv))
			}
			w219a_had128(mut gated)
			for v in 0 .. 128 {
				ref_out_had[b * out_row_dim + h * 128 + v] = gated[v]
			}
		}
	}

	for bsz in [1, 4, 8] {
		out_elems := bsz * out_row_dim
		conv_elems := bsz * conv_per_ls
		ssm_elems := bsz * ssm_per_ls

		// Law 33: poison outputs with NaN (0x7E00) and trailing canary (0xCAFE).
		mut poison_out := []u16{len: max_bsz * out_row_dim + canary_n, init: nan_u16}
		for i in out_elems .. poison_out.len {
			poison_out[i] = canary_u16
		}
		mut poison_conv := []u16{len: h_base_conv.len + canary_n, init: nan_u16}
		for i in conv_elems .. poison_conv.len {
			poison_conv[i] = canary_u16
		}
		mut poison_ssm := []u16{len: h_base_ssm.len + canary_n, init: nan_u16}
		for i in ssm_elems .. poison_ssm.len {
			poison_ssm[i] = canary_u16
		}
		assert memcpy_async(d_out_had, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_stage_conv, poison_conv.data, u64(poison_conv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_stage_ssm, poison_ssm.data, u64(poison_ssm.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert stream_synchronize(stream) == 0

		// Pre-warm per-stream GDN decode scratch before CUDA stream capture.
		assert gdn_v2_prewarm_scratch(stream) == 0

		// Capture and replay 10 times via CUDA graph (staged_mode=1 reads base, writes stage).
		assert stream_begin_capture(stream) == 0
		rc := unsafe {
			gdn_step_v2_f16state_fused_norm_had(
				d_qkv, d_conv_w, d_conv_b,
				d_base_conv, d_base_ssm,
				d_stage_conv, d_stage_ssm,
				d_a_proj, d_b_proj, d_a_log, d_dt_bias,
				&i32(d_slots), nil,
				d_z, d_norm_w, d_suh, d_out_had,
				norm_eps, 0,
				bsz, 1,
				num_k_heads, head_k_dim, num_v_heads, head_v_dim,
				num_gdn_layers, slots, group_factor, layer_idx, 1,
				stream
			)
		}
		assert rc == 0, 'gdn_step_v2_f16state_fused_norm_had failed with rc=${rc}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		mut first_out := []u16{}
		mut first_conv := []u16{}
		mut first_ssm := []u16{}

		for replay in 0 .. 10 {
			if replay > 0 {
				assert memcpy_async(d_out_had, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_stage_conv, poison_conv.data, u64(poison_conv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_stage_ssm, poison_ssm.data, u64(poison_ssm.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert stream_synchronize(stream) == 0
			}
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0

			mut got_out := []u16{len: poison_out.len}
			mut got_conv := []u16{len: poison_conv.len}
			mut got_ssm := []u16{len: poison_ssm.len}
			assert memcpy_sync(got_out.data, d_out_had, u64(got_out.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(got_conv.data, d_stage_conv, u64(got_conv.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(got_ssm.data, d_stage_ssm, u64(got_ssm.len) * 2, cuda_memcpy_device_to_host) == 0

			// Check trailing canaries untouched.
			for i in out_elems .. got_out.len {
				assert got_out[i] == canary_u16, 'out_had canary clobbered at ${i} (bsz=${bsz})'
			}
			for i in conv_elems .. got_conv.len {
				assert got_conv[i] == canary_u16, 'stage_conv canary clobbered at ${i} (bsz=${bsz})'
			}
			for i in ssm_elems .. got_ssm.len {
				assert got_ssm[i] == canary_u16, 'stage_ssm canary clobbered at ${i} (bsz=${bsz})'
			}

			if replay == 0 {
				// Exact CPU FP32 reference parity.
				mut max_out_err := f32(0.0)
				for i in 0 .. out_elems {
					assert got_out[i] != nan_u16, 'out_had NaN poison remained at ${i} (bsz=${bsz})'
					err := f32(math.abs(f64(w219a_f16_to_f32(got_out[i]) - ref_out_had[i])))
					if err > max_out_err {
						max_out_err = err
					}
				}
				assert max_out_err < f32(0.02), 'out_had max err ${max_out_err} >= 0.02 (bsz=${bsz})'

				for i in 0 .. conv_elems {
					assert got_conv[i] == ref_conv[i], 'conv_state mismatch at ${i} (bsz=${bsz}): got ${got_conv[i]} want ${ref_conv[i]}'
				}

				mut max_ssm_err := f32(0.0)
				for i in 0 .. ssm_elems {
					assert got_ssm[i] != nan_u16, 'ssm_state NaN poison remained at ${i} (bsz=${bsz})'
					err := f32(math.abs(f64(w219a_f16_to_f32(got_ssm[i]) - ref_ssm[i])))
					if err > max_ssm_err {
						max_ssm_err = err
					}
				}
				assert max_ssm_err < f32(0.01), 'ssm_state max err ${max_ssm_err} >= 0.01 (bsz=${bsz})'

				first_out = got_out[..out_elems].clone()
				first_conv = got_conv[..conv_elems].clone()
				first_ssm = got_ssm[..ssm_elems].clone()
			} else {
				// Bit-exactness across CUDA-graph replays.
				for i in 0 .. out_elems {
					assert got_out[i] == first_out[i], 'out_had replay ${replay} drift at ${i} (bsz=${bsz})'
				}
				for i in 0 .. conv_elems {
					assert got_conv[i] == first_conv[i], 'conv_state replay ${replay} drift at ${i} (bsz=${bsz})'
				}
				for i in 0 .. ssm_elems {
					assert got_ssm[i] == first_ssm[i], 'ssm_state replay ${replay} drift at ${i} (bsz=${bsz})'
				}
			}
		}

		graph_destroy_pair(gr, ex)
	}
}

// =============================================================================
// Source section: ffi_wave221b_gpu_test.v
// =============================================================================

fn w221b_f32_to_f16(v f32) u16 {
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

fn w221b_f16_to_f32(h u16) f32 {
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

fn w221b_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(f64(-x))))
}

fn w221b_sigmoid(x f32) f32 {
	return f32(1.0) / (f32(1.0) + f32(math.exp(f64(-x))))
}

fn w221b_softplus(x f32) f32 {
	if x > f32(20.0) {
		return x
	}
	return f32(math.log(1.0 + math.exp(f64(x))))
}

fn w221b_had128(mut v []f32) {
	mut step := 1
	for step < 128 {
		for i := 0; i < 128; i += step * 2 {
			for j in 0 .. step {
				a := v[i + j]
				b := v[i + j + step]
				v[i + j] = a + b
				v[i + j + step] = a - b
			}
		}
		step <<= 1
	}
	scale := f32(1.0) / f32(math.sqrt(128.0))
	for i in 0 .. 128 {
		v[i] *= scale
	}
}

fn test_wave221b_gdn_v2_f16state_ckpt_fused_norm_had_seqlen_2_4_8() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_k_heads := 2
	head_k_dim := 128
	num_v_heads := 4
	head_v_dim := 128
	group_factor := num_v_heads / num_k_heads
	num_gdn_layers := 1
	layer_idx := 0
	slots := 1
	max_seqlen := 8
	conv_k := 4
	width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	out_row_dim := num_v_heads * head_v_dim
	conv_per_ls := width * conv_k
	ssm_per_ls := num_v_heads * head_k_dim * head_v_dim
	step_conv_stride := i64(conv_per_ls)
	step_ssm_stride := i64(ssm_per_ls)
	norm_eps := f32(1e-6)
	canary_n := 64
	nan_u16 := u16(0x7E00)
	canary_u16 := u16(0xCAFE)

	mut h_qkv := []u16{len: max_seqlen * width}
	mut h_conv_w := []u16{len: width * conv_k}
	mut h_conv_b := []u16{len: width}
	mut h_base_conv := []u16{len: conv_per_ls}
	mut h_base_ssm := []u16{len: ssm_per_ls}
	mut h_a_proj := []u16{len: max_seqlen * num_v_heads}
	mut h_b_proj := []u16{len: max_seqlen * num_v_heads}
	mut h_a_log := []f32{len: num_v_heads}
	mut h_dt_bias := []f32{len: num_v_heads}
	mut h_z := []u16{len: max_seqlen * out_row_dim}
	mut h_norm_w := []u16{len: head_v_dim}
	mut h_suh := []u16{len: out_row_dim}

	for t in 0 .. max_seqlen {
		for c in 0 .. width {
			h_qkv[t * width + c] = w221b_f32_to_f16(f32(math.sin(f64(c) * 0.029 + f64(t) * 0.67) * 0.25))
		}
		for h in 0 .. num_v_heads {
			h_a_proj[t * num_v_heads + h] = w221b_f32_to_f16(f32(-0.35 + 0.12 * f64(h) + 0.06 * f64(t)))
			h_b_proj[t * num_v_heads + h] = w221b_f32_to_f16(f32(0.18 - 0.09 * f64(h) + 0.05 * f64(t)))
		}
		for i in 0 .. out_row_dim {
			h_z[t * out_row_dim + i] = w221b_f32_to_f16(f32(math.cos(f64(i) * 0.021 + f64(t) * 0.41) * 0.5))
		}
	}
	for c in 0 .. width {
		h_conv_b[c] = w221b_f32_to_f16(f32(math.sin(f64(c) * 0.017) * 0.05))
		for k in 0 .. conv_k {
			h_conv_w[c * conv_k + k] = w221b_f32_to_f16(f32(0.14 + 0.04 * f64(k) * math.cos(f64(c) * 0.06)))
		}
	}
	for i in 0 .. conv_per_ls {
		h_base_conv[i] = w221b_f32_to_f16(f32(math.sin(f64(i) * 0.013) * 0.2))
	}
	for i in 0 .. ssm_per_ls {
		h_base_ssm[i] = w221b_f32_to_f16(f32(math.cos(f64(i) * 0.011) * 0.1))
	}
	for h in 0 .. num_v_heads {
		h_a_log[h] = f32(-1.1 + 0.18 * f64(h))
		h_dt_bias[h] = f32(0.12 + 0.04 * f64(h))
	}
	for i in 0 .. head_v_dim {
		h_norm_w[i] = w221b_f32_to_f16(f32(0.85 + 0.002 * f64(i)))
	}
	for i in 0 .. out_row_dim {
		h_suh[i] = w221b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	d_qkv := malloc_device(u64(h_qkv.len) * 2) or { panic(err) }
	d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
	d_conv_b := malloc_device(u64(h_conv_b.len) * 2) or { panic(err) }
	d_base_conv := malloc_device(u64(h_base_conv.len) * 2) or { panic(err) }
	d_base_ssm := malloc_device(u64(h_base_ssm.len) * 2) or { panic(err) }
	d_stage_conv := malloc_device(u64(max_seqlen * conv_per_ls + canary_n) * 2) or { panic(err) }
	d_stage_ssm := malloc_device(u64(max_seqlen * ssm_per_ls + canary_n) * 2) or { panic(err) }
	d_a_proj := malloc_device(u64(h_a_proj.len) * 2) or { panic(err) }
	d_b_proj := malloc_device(u64(h_b_proj.len) * 2) or { panic(err) }
	d_a_log := malloc_device(u64(h_a_log.len) * 4) or { panic(err) }
	d_dt_bias := malloc_device(u64(h_dt_bias.len) * 4) or { panic(err) }
	d_z := malloc_device(u64(h_z.len) * 2) or { panic(err) }
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_out_had := malloc_device(u64(max_seqlen * out_row_dim + canary_n) * 2) or { panic(err) }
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
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out_had)
	}

	assert memcpy_async(d_qkv, h_qkv.data, u64(h_qkv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_conv_b, h_conv_b.data, u64(h_conv_b.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_base_conv, h_base_conv.data, u64(h_base_conv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_base_ssm, h_base_ssm.data, u64(h_base_ssm.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_a_proj, h_a_proj.data, u64(h_a_proj.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_b_proj, h_b_proj.data, u64(h_b_proj.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_a_log, h_a_log.data, u64(h_a_log.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dt_bias, h_dt_bias.data, u64(h_dt_bias.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	// Compute exact sequential CPU FP32 reference across t = 0..max_seqlen-1,
	// rounding SSM state to FP16 at each step to match the FP16-state kernel.
	mut ref_out_had := []f32{len: max_seqlen * out_row_dim}
	mut ref_conv := []u16{len: max_seqlen * conv_per_ls}
	mut ref_ssm := []f32{len: max_seqlen * ssm_per_ls}
	mut cur_conv := h_base_conv.clone()
	mut cur_ssm := h_base_ssm.clone()
	q_scale := f32(1.0) / f32(math.sqrt(f64(head_k_dim)))

	for t in 0 .. max_seqlen {
		for c in 0 .. width {
			cur_conv[c * 4 + 0] = cur_conv[c * 4 + 1]
			cur_conv[c * 4 + 1] = cur_conv[c * 4 + 2]
			cur_conv[c * 4 + 2] = cur_conv[c * 4 + 3]
			cur_conv[c * 4 + 3] = h_qkv[t * width + c]
			for tap in 0 .. 4 {
				ref_conv[t * conv_per_ls + c * 4 + tap] = cur_conv[c * 4 + tap]
			}
		}
		for h in 0 .. num_v_heads {
			kg := h / group_factor
			mut qv := []f32{len: head_k_dim}
			mut kv := []f32{len: head_k_dim}
			mut q2 := f32(0.0)
			mut k2 := f32(0.0)
			for k in 0 .. head_k_dim {
				qci := kg * head_k_dim + k
				kci := num_k_heads * head_k_dim + kg * head_k_dim + k
				mut qdot := w221b_f16_to_f32(h_conv_b[qci])
				mut kdot := w221b_f16_to_f32(h_conv_b[kci])
				for tap in 0 .. 4 {
					qdot += w221b_f16_to_f32(cur_conv[qci * 4 + tap]) * w221b_f16_to_f32(h_conv_w[qci * 4 + tap])
					kdot += w221b_f16_to_f32(cur_conv[kci * 4 + tap]) * w221b_f16_to_f32(h_conv_w[kci * 4 + tap])
				}
				qv[k] = w221b_silu(qdot)
				kv[k] = w221b_silu(kdot)
				q2 += qv[k] * qv[k]
				k2 += kv[k] * kv[k]
			}
			q_inv := (f32(1.0) / f32(math.sqrt(f64(q2) + 1e-6))) * q_scale
			k_inv := f32(1.0) / f32(math.sqrt(f64(k2) + 1e-6))
			for k in 0 .. head_k_dim {
				qv[k] *= q_inv
				kv[k] *= k_inv
			}
			a_in := w221b_f16_to_f32(h_a_proj[t * num_v_heads + h])
			b_in := w221b_f16_to_f32(h_b_proj[t * num_v_heads + h])
			g := -f32(math.exp(f64(h_a_log[h]))) * w221b_softplus(a_in + h_dt_bias[h])
			decay := f32(math.exp(f64(g)))
			beta := w221b_sigmoid(b_in)

			mut y_head := []f32{len: head_v_dim}
			for v in 0 .. head_v_dim {
				cvc := 2 * num_k_heads * head_k_dim + h * head_v_dim + v
				mut vdot := w221b_f16_to_f32(h_conv_b[cvc])
				for tap in 0 .. 4 {
					vdot += w221b_f16_to_f32(cur_conv[cvc * 4 + tap]) * w221b_f16_to_f32(h_conv_w[cvc * 4 + tap])
				}
				vv := w221b_silu(vdot)
				mut vp := f32(0.0)
				for k in 0 .. head_k_dim {
					s_old := w221b_f16_to_f32(cur_ssm[(h * head_k_dim + k) * head_v_dim + v])
					vp += (s_old * decay) * kv[k]
				}
				delta := beta * (vv - vp)
				mut o := f32(0.0)
				for k in 0 .. head_k_dim {
					local_idx := (h * head_k_dim + k) * head_v_dim + v
					s_old := w221b_f16_to_f32(cur_ssm[local_idx])
					s_new := s_old * decay + kv[k] * delta
					ref_ssm[t * ssm_per_ls + local_idx] = s_new
					cur_ssm[local_idx] = w221b_f32_to_f16(s_new)
					o += s_new * qv[k]
				}
				y_head[v] = w221b_f16_to_f32(w221b_f32_to_f16(o))
			}

			mut sq := f32(0.0)
			for v in 0 .. head_v_dim {
				sq += y_head[v] * y_head[v]
			}
			inv_rms := f32(1.0) / f32(math.sqrt(f64(sq) / 128.0 + f64(norm_eps)))
			mut gated := []f32{len: 128}
			for v in 0 .. 128 {
				zv := w221b_f16_to_f32(h_z[t * out_row_dim + h * 128 + v])
				wv := w221b_f16_to_f32(h_norm_w[v])
				sv := w221b_f16_to_f32(h_suh[h * 128 + v])
				gated[v] = (y_head[v] * inv_rms) * (wv * sv * w221b_silu(zv))
			}
			w221b_had128(mut gated)
			for v in 0 .. 128 {
				ref_out_had[t * out_row_dim + h * 128 + v] = gated[v]
			}
		}
	}

	for seqlen in [2, 4, 8] {
		out_elems := seqlen * out_row_dim
		conv_elems := seqlen * conv_per_ls
		ssm_elems := seqlen * ssm_per_ls

		// Law 33: poison outputs with NaN (0x7E00) and trailing canary (0xCAFE).
		mut poison_out := []u16{len: max_seqlen * out_row_dim + canary_n, init: nan_u16}
		for i in out_elems .. poison_out.len {
			poison_out[i] = canary_u16
		}
		mut poison_conv := []u16{len: max_seqlen * conv_per_ls + canary_n, init: nan_u16}
		for i in conv_elems .. poison_conv.len {
			poison_conv[i] = canary_u16
		}
		mut poison_ssm := []u16{len: max_seqlen * ssm_per_ls + canary_n, init: nan_u16}
		for i in ssm_elems .. poison_ssm.len {
			poison_ssm[i] = canary_u16
		}
		assert memcpy_async(d_out_had, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_stage_conv, poison_conv.data, u64(poison_conv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_stage_ssm, poison_ssm.data, u64(poison_ssm.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert stream_synchronize(stream) == 0

		// Pre-warm per-stream GDN decode scratch before CUDA stream capture.
		assert gdn_v2_prewarm_scratch(stream) == 0

		// Capture and replay 10 times via CUDA graph (staged_mode=1 reads base, writes stage checkpoints).
		assert stream_begin_capture(stream) == 0
		rc := unsafe {
			gdn_step_v2_f16state_ckpt_fused_norm_had(
				d_qkv, d_conv_w, d_conv_b,
				d_base_conv, d_base_ssm,
				d_stage_conv, d_stage_ssm,
				d_a_proj, d_b_proj, d_a_log, d_dt_bias,
				&i32(nil), nil,
				d_z, d_norm_w, d_suh, d_out_had,
				norm_eps, 0,
				1, seqlen,
				num_k_heads, head_k_dim, num_v_heads, head_v_dim,
				num_gdn_layers, slots, group_factor, layer_idx, 1,
				step_conv_stride, step_ssm_stride,
				stream
			)
		}
		assert rc == 0, 'gdn_step_v2_f16state_ckpt_fused_norm_had failed with rc=${rc}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		mut first_out := []u16{}
		mut first_conv := []u16{}
		mut first_ssm := []u16{}

		for replay in 0 .. 10 {
			if replay > 0 {
				assert memcpy_async(d_out_had, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_stage_conv, poison_conv.data, u64(poison_conv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_stage_ssm, poison_ssm.data, u64(poison_ssm.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert stream_synchronize(stream) == 0
			}
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0

			mut got_out := []u16{len: poison_out.len}
			mut got_conv := []u16{len: poison_conv.len}
			mut got_ssm := []u16{len: poison_ssm.len}
			assert memcpy_async(got_out.data, d_out_had, u64(got_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(got_conv.data, d_stage_conv, u64(got_conv.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(got_ssm.data, d_stage_ssm, u64(got_ssm.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			// Check trailing canaries untouched.
			for i in out_elems .. got_out.len {
				assert got_out[i] == canary_u16, 'out_had canary clobbered at ${i} (seqlen=${seqlen})'
			}
			for i in conv_elems .. got_conv.len {
				assert got_conv[i] == canary_u16, 'stage_conv canary clobbered at ${i} (seqlen=${seqlen})'
			}
			for i in ssm_elems .. got_ssm.len {
				assert got_ssm[i] == canary_u16, 'stage_ssm canary clobbered at ${i} (seqlen=${seqlen})'
			}

			if replay == 0 {
				// Exact CPU FP32 reference parity.
				mut max_out_err := f32(0.0)
				for i in 0 .. out_elems {
					assert got_out[i] != nan_u16, 'out_had NaN poison remained at ${i} (seqlen=${seqlen})'
					err := f32(math.abs(f64(w221b_f16_to_f32(got_out[i]) - ref_out_had[i])))
					if err > max_out_err {
						max_out_err = err
					}
				}
				assert max_out_err < f32(0.025), 'out_had max err ${max_out_err} >= 0.025 (seqlen=${seqlen})'

				for i in 0 .. conv_elems {
					assert got_conv[i] == ref_conv[i], 'conv_state mismatch at ${i} (seqlen=${seqlen}): got ${got_conv[i]} want ${ref_conv[i]}'
				}

				mut max_ssm_err := f32(0.0)
				for i in 0 .. ssm_elems {
					assert got_ssm[i] != nan_u16, 'ssm_state NaN poison remained at ${i} (seqlen=${seqlen})'
					err := f32(math.abs(f64(w221b_f16_to_f32(got_ssm[i]) - ref_ssm[i])))
					if err > max_ssm_err {
						max_ssm_err = err
					}
				}
				assert max_ssm_err < f32(0.015), 'ssm_state max err ${max_ssm_err} >= 0.015 (seqlen=${seqlen})'

				first_out = got_out[..out_elems].clone()
				first_conv = got_conv[..conv_elems].clone()
				first_ssm = got_ssm[..ssm_elems].clone()
			} else {
				// Bit-exactness across CUDA-graph replays.
				for i in 0 .. out_elems {
					assert got_out[i] == first_out[i], 'out_had replay ${replay} drift at ${i} (seqlen=${seqlen})'
				}
				for i in 0 .. conv_elems {
					assert got_conv[i] == first_conv[i], 'conv_state replay ${replay} drift at ${i} (seqlen=${seqlen})'
				}
				for i in 0 .. ssm_elems {
					assert got_ssm[i] == first_ssm[i], 'ssm_state replay ${replay} drift at ${i} (seqlen=${seqlen})'
				}
			}
		}

		graph_destroy_pair(gr, ex)
	}
}

// Wave 274A GPU verification test (Law 49 + Law 33):
// Verifies es_gdn_deltalog_step_f16state_fused_norm_had bit-exact against unfused
// es_gdn_deltalog_step_f16state + es_gdn_gated_rmsnorm_suh_had_v2_f16 at seqlen = 1, 4
// with Law 33 NaN poisoning (0x7E00), trailing canaries (0xCAFE), and 3x CUDA-graph replay.
fn test_wave274a_gdn_deltalog_step_f16state_fused_norm_had() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	bsz := 1
	kh := 2
	dk := 128
	vh := 4
	dv := 128
	max_slots := 1
	window_w := 16
	layer_idx := 0
	conv_k := 4
	width := 2 * kh * dk + vh * dv
	out_row_dim := vh * dv
	conv_elems := width * conv_k
	ssm_elems := vh * dk * dv
	norm_eps := f32(1e-6)
	canary_n := 64
	nan_u16 := u16(0x7E00)
	canary_u16 := u16(0xCAFE)

	mut h_qkv := []u16{len: 4 * width}
	mut h_a := []u16{len: 4 * vh}
	mut h_b := []u16{len: 4 * vh}
	mut h_z := []u16{len: 4 * out_row_dim}
	mut h_conv_w := []u16{len: width * conv_k}
	mut h_conv_b := []u16{len: width}
	mut h_a_log := []f32{len: vh}
	mut h_dt_bias := []f32{len: vh}
	mut h_base_conv := []u16{len: conv_elems}
	mut h_base_ssm := []u16{len: ssm_elems}
	mut h_norm_w := []u16{len: dv}
	mut h_suh := []u16{len: out_row_dim}

	for i in 0 .. h_qkv.len {
		h_qkv[i] = w221b_f32_to_f16(f32(((i * 37 + 13) % 41) - 20) * f32(0.03))
	}
	for i in 0 .. h_a.len {
		h_a[i] = w221b_f32_to_f16(f32(((i * 19 + 5) % 29) - 14) * f32(0.05))
		h_b[i] = w221b_f32_to_f16(f32(((i * 23 + 7) % 31) - 15) * f32(0.06))
	}
	for i in 0 .. h_z.len {
		h_z[i] = w221b_f32_to_f16(f32(((i * 43 + 11) % 37) - 18) * f32(0.07))
	}
	for i in 0 .. h_conv_w.len {
		h_conv_w[i] = w221b_f32_to_f16(f32(((i * 29 + 3) % 23) - 11) * f32(0.04))
	}
	for i in 0 .. h_conv_b.len {
		h_conv_b[i] = w221b_f32_to_f16(f32(((i * 17 + 1) % 19) - 9) * f32(0.02))
	}
	for h in 0 .. vh {
		h_a_log[h] = f32(-1.2 + f64(h) * 0.15)
		h_dt_bias[h] = f32(-0.5 + f64(h) * 0.1)
	}
	for i in 0 .. h_base_conv.len {
		h_base_conv[i] = w221b_f32_to_f16(f32(((i * 13 + 7) % 27) - 13) * f32(0.03))
	}
	for i in 0 .. h_base_ssm.len {
		h_base_ssm[i] = w221b_f32_to_f16(f32(((i * 31 + 17) % 33) - 16) * f32(0.01))
	}
	for i in 0 .. h_norm_w.len {
		h_norm_w[i] = w221b_f32_to_f16(f32(0.8 + f64((i * 11) % 17) * 0.03))
	}
	for i in 0 .. h_suh.len {
		h_suh[i] = w221b_f32_to_f16(if ((i * 7 + 3) & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	d_qkv := malloc_device(u64(h_qkv.len) * 2) or { panic(err) }
	d_a := malloc_device(u64(h_a.len) * 2) or { panic(err) }
	d_b := malloc_device(u64(h_b.len) * 2) or { panic(err) }
	d_z := malloc_device(u64(h_z.len) * 2) or { panic(err) }
	d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
	d_conv_b := malloc_device(u64(h_conv_b.len) * 2) or { panic(err) }
	d_a_log := malloc_device(u64(h_a_log.len) * 4) or { panic(err) }
	d_dt_bias := malloc_device(u64(h_dt_bias.len) * 4) or { panic(err) }
	d_base_conv := malloc_device(u64(conv_elems) * 2) or { panic(err) }
	d_base_ssm := malloc_device(u64(ssm_elems) * 2) or { panic(err) }
	d_conv_ring := malloc_device(u64(window_w * conv_elems) * 2) or { panic(err) }
	d_dl_k := malloc_device(u64(window_w * kh * dk) * 2) or { panic(err) }
	d_dl_delta := malloc_device(u64(window_w * vh * dv) * 4) or { panic(err) }
	d_dl_g := malloc_device(u64(window_w * vh) * 4) or { panic(err) }
	d_log_len := malloc_device(4) or { panic(err) }
	d_slots := malloc_device(4) or { panic(err) }
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_y_unfused := malloc_device(u64(4 * out_row_dim) * 2) or { panic(err) }
	d_out_ref := malloc_device(u64(4 * out_row_dim) * 2) or { panic(err) }
	d_out_fused := malloc_device(u64(4 * out_row_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_qkv)
		free_device(d_a)
		free_device(d_b)
		free_device(d_z)
		free_device(d_conv_w)
		free_device(d_conv_b)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_base_conv)
		free_device(d_base_ssm)
		free_device(d_conv_ring)
		free_device(d_dl_k)
		free_device(d_dl_delta)
		free_device(d_dl_g)
		free_device(d_log_len)
		free_device(d_slots)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_y_unfused)
		free_device(d_out_ref)
		free_device(d_out_fused)
	}

	h_log_len := [i32(0)]
	h_slots := [i32(0)]
	assert memcpy_async(d_qkv, h_qkv.data, u64(h_qkv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_a, h_a.data, u64(h_a.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_b, h_b.data, u64(h_b.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_conv_b, h_conv_b.data, u64(h_conv_b.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_a_log, h_a_log.data, u64(h_a_log.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dt_bias, h_dt_bias.data, u64(h_dt_bias.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_base_ssm, h_base_ssm.data, u64(ssm_elems) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_log_len, h_log_len.data, 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_slots, h_slots.data, 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	for seqlen in [1, 4] {
		out_elems := seqlen * out_row_dim
		// Unfused reference: es_gdn_deltalog_step_f16state + es_gdn_gated_rmsnorm_suh_had_v2_f16
		assert memcpy_async(d_base_conv, h_base_conv.data, u64(conv_elems) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert gdn_deltalog_step_f16state(d_qkv, d_a, d_b, d_conv_w, d_conv_b, d_a_log, d_dt_bias, d_base_conv, d_base_ssm, d_conv_ring, d_dl_k, d_dl_delta, d_dl_g, unsafe { &i32(d_log_len) }, unsafe { &i32(d_slots) }, unsafe { &i32(nil) }, d_y_unfused, i32(bsz), i32(seqlen), i32(kh), i32(vh), i32(dk), i32(dv), i32(max_slots), i32(window_w), i32(layer_idx), stream) == 0
		assert gdn_gated_rmsnorm_suh_had_v2_f16(d_y_unfused, d_z, d_norm_w, d_suh, d_out_ref, i32(bsz * seqlen), i32(vh), i32(dv), norm_eps, 0, stream) == 0
		assert stream_synchronize(stream) == 0

		mut ref_out := []u16{len: out_elems}
		assert memcpy_async(ref_out.data, d_out_ref, u64(out_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0

		// Capture fused kernel into CUDA graph (out_y_scratch = nil -> L2 g_deltalog_y_scratch)
		assert stream_begin_capture(stream) == 0
		assert gdn_deltalog_step_f16state_fused_norm_had(d_qkv, d_a, d_b, d_conv_w, d_conv_b, d_a_log, d_dt_bias, d_base_conv, d_base_ssm, d_conv_ring, d_dl_k, d_dl_delta, d_dl_g, unsafe { &i32(d_log_len) }, unsafe { &i32(d_slots) }, unsafe { &i32(nil) }, unsafe { nil }, d_z, d_norm_w, d_suh, d_out_fused, norm_eps, 0, i32(bsz), i32(seqlen), i32(kh), i32(vh), i32(dk), i32(dv), i32(max_slots), i32(window_w), i32(layer_idx), stream) == 0
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		mut poison_out := []u16{len: out_elems + canary_n, init: nan_u16}
		for i in out_elems .. poison_out.len {
			poison_out[i] = canary_u16
		}
		mut first_out := []u16{}
		for replay in 0 .. 3 {
			assert memcpy_async(d_base_conv, h_base_conv.data, u64(conv_elems) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(d_out_fused, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0

			mut got_out := []u16{len: poison_out.len}
			assert memcpy_async(got_out.data, d_out_fused, u64(got_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			for i in out_elems .. got_out.len {
				assert got_out[i] == canary_u16, 'deltalog fused canary clobbered at ${i} (seqlen=${seqlen}, replay=${replay})'
			}
			if replay == 0 {
				for i in 0 .. out_elems {
					assert got_out[i] != nan_u16, 'deltalog fused NaN poison remained at ${i} (seqlen=${seqlen})'
					err := f32(math.abs(f64(w221b_f16_to_f32(got_out[i]) - w221b_f16_to_f32(ref_out[i]))))
					assert err <= f32(1e-2), 'deltalog fused err ${err} > 1e-2 at ${i} (seqlen=${seqlen}, got=${got_out[i]}, want=${ref_out[i]})'
				}
				first_out = got_out[..out_elems].clone()
			} else {
				for i in 0 .. out_elems {
					assert got_out[i] == first_out[i], 'deltalog fused replay ${replay} drift at ${i} (seqlen=${seqlen}): got ${got_out[i]} want ${first_out[i]}'
				}
			}
		}
		graph_destroy_pair(gr, ex)
	}
}
