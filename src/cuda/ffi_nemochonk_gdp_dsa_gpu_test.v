// NemoChonk GDP-3 (gated DeltaNet, 3-step Householder) and DSA (indexer,
// top-k, sparse attention, dpos, 64-tok WY prefill) GPU verification suite.
// Invariants: NaN/sentinel poisoning, trailing canaries, CPU FP32/FP64 parity.
module cuda

import math

fn nc_gd_det_f32(idx int, seed int, scale f32) f32 {
	return f32(math.sin(f64(idx * seed + 17) * 0.13)) * scale
}

fn nc_gd_f32_to_f16(v f32) u16 {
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

fn nc_gd_f16_to_f32(h u16) f32 {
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

fn nc_gd_silu(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn nc_gd_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn nc_gd_softplus(x f64) f64 {
	if x > 20.0 {
		return x
	}
	return math.log(1.0 + math.exp(x))
}

fn nc_gd_rel_l2_f32(got []f32, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'nc_gd ${label} non-finite at idx=${i}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn nc_gd_gdp_cpu_ref(
	q_in []u16,
	k_in []u16,
	v_in []u16,
	w_beta []u16,
	w_decay []u16,
	wo_gate []u16,
	conv_w_q []u16,
	conv_w_k []u16,
	conv_w_v []u16,
	a_log []f32,
	dt_bias []f32,
	o_norm []u16,
	mut conv_state_q []u16,
	mut conv_state_k []u16,
	mut conv_state_v []u16,
	mut ssm_state []f32,
	batch_size int,
	seq_len int,
	h_v int,
	d_k int,
	d_v int,
) []f32 {
	n_hh := 3
	conv_k := 4
	conv_s := 3
	q_scale := 1.0 / math.sqrt(f64(d_k))
	mut out := []f32{len: batch_size * seq_len * h_v * d_v}

	for b in 0 .. batch_size {
		for h in 0 .. h_v {
			a_exp := math.exp(f64(a_log[h]))
			dt_b := f64(dt_bias[h])
			state_base := (b * h_v + h) * d_v * d_k
			cs_q_base := (b * h_v + h) * d_k * conv_s
			cs_k_base := (b * h_v + h) * n_hh * d_k * conv_s
			cs_v_base := (b * h_v + h) * n_hh * d_v * conv_s
			cw_q_base := h * d_k * conv_k
			cw_k_base := h * n_hh * d_k * conv_k
			cw_v_base := h * n_hh * d_v * conv_k

			for t in 0 .. seq_len {
				bth := (b * seq_len + t) * h_v + h

				// 1. Causal conv1d + SiLU after conv1d on q, k, v + L2-norm on q, k.
				mut q_vec := []f64{len: d_k}
				mut q_sq := f64(0.0)
				for dk in 0 .. d_k {
					cs := cs_q_base + dk * conv_s
					cw := cw_q_base + dk * conv_k
					x_h := q_in[bth * d_k + dk]
					s0 := f64(nc_gd_f16_to_f32(conv_state_q[cs + 0]))
					s1 := f64(nc_gd_f16_to_f32(conv_state_q[cs + 1]))
					s2 := f64(nc_gd_f16_to_f32(conv_state_q[cs + 2]))
					x := f64(nc_gd_f16_to_f32(x_h))
					y := s0 * f64(nc_gd_f16_to_f32(conv_w_q[cw + 0])) +
						s1 * f64(nc_gd_f16_to_f32(conv_w_q[cw + 1])) +
						s2 * f64(nc_gd_f16_to_f32(conv_w_q[cw + 2])) +
						x * f64(nc_gd_f16_to_f32(conv_w_q[cw + 3]))
					conv_state_q[cs + 0] = nc_gd_f32_to_f16(f32(s1))
					conv_state_q[cs + 1] = nc_gd_f32_to_f16(f32(s2))
					conv_state_q[cs + 2] = x_h
					qv := nc_gd_silu(y)
					q_vec[dk] = qv
					q_sq += qv * qv
				}
				q_inv := q_scale / math.sqrt(q_sq + 1e-6)
				for dk in 0 .. d_k {
					q_vec[dk] *= q_inv
				}

				mut k_vec := []f64{len: n_hh * d_k}
				for j in 0 .. n_hh {
					mut k_sq := f64(0.0)
					for dk in 0 .. d_k {
						off := j * d_k + dk
						cs := cs_k_base + off * conv_s
						cw := cw_k_base + off * conv_k
						x_h := k_in[bth * (n_hh * d_k) + off]
						s0 := f64(nc_gd_f16_to_f32(conv_state_k[cs + 0]))
						s1 := f64(nc_gd_f16_to_f32(conv_state_k[cs + 1]))
						s2 := f64(nc_gd_f16_to_f32(conv_state_k[cs + 2]))
						x := f64(nc_gd_f16_to_f32(x_h))
						y := s0 * f64(nc_gd_f16_to_f32(conv_w_k[cw + 0])) +
							s1 * f64(nc_gd_f16_to_f32(conv_w_k[cw + 1])) +
							s2 * f64(nc_gd_f16_to_f32(conv_w_k[cw + 2])) +
							x * f64(nc_gd_f16_to_f32(conv_w_k[cw + 3]))
						conv_state_k[cs + 0] = nc_gd_f32_to_f16(f32(s1))
						conv_state_k[cs + 1] = nc_gd_f32_to_f16(f32(s2))
						conv_state_k[cs + 2] = x_h
						kv := nc_gd_silu(y)
						k_vec[off] = kv
						k_sq += kv * kv
					}
					k_inv := 1.0 / math.sqrt(k_sq + 1e-6)
					for dk in 0 .. d_k {
						k_vec[j * d_k + dk] *= k_inv
					}
				}

				mut v_vec := []f64{len: n_hh * d_v}
				for j in 0 .. n_hh {
					for dv in 0 .. d_v {
						off := j * d_v + dv
						cs := cs_v_base + off * conv_s
						cw := cw_v_base + off * conv_k
						x_h := v_in[bth * (n_hh * d_v) + off]
						s0 := f64(nc_gd_f16_to_f32(conv_state_v[cs + 0]))
						s1 := f64(nc_gd_f16_to_f32(conv_state_v[cs + 1]))
						s2 := f64(nc_gd_f16_to_f32(conv_state_v[cs + 2]))
						x := f64(nc_gd_f16_to_f32(x_h))
						y := s0 * f64(nc_gd_f16_to_f32(conv_w_v[cw + 0])) +
							s1 * f64(nc_gd_f16_to_f32(conv_w_v[cw + 1])) +
							s2 * f64(nc_gd_f16_to_f32(conv_w_v[cw + 2])) +
							x * f64(nc_gd_f16_to_f32(conv_w_v[cw + 3]))
						conv_state_v[cs + 0] = nc_gd_f32_to_f16(f32(s1))
						conv_state_v[cs + 1] = nc_gd_f32_to_f16(f32(s2))
						conv_state_v[cs + 2] = x_h
						v_vec[off] = nc_gd_silu(y)
					}
				}

				// 2. Beta (plain sigmoid) and decay g.
				betas := [
					nc_gd_sigmoid(f64(nc_gd_f16_to_f32(w_beta[bth * n_hh + 0]))),
					nc_gd_sigmoid(f64(nc_gd_f16_to_f32(w_beta[bth * n_hh + 1]))),
					nc_gd_sigmoid(f64(nc_gd_f16_to_f32(w_beta[bth * n_hh + 2]))),
				]
				g := -a_exp * nc_gd_softplus(f64(nc_gd_f16_to_f32(w_decay[bth])) + dt_b)
				decay := math.exp(g)

				// 3. 3-step Householder update: j=0 with decay, j=1,2 no decay, readout after j=2.
				mut o_vec := []f64{len: d_v}
				for dv in 0 .. d_v {
					row_off := state_base + dv * d_k
					for dk in 0 .. d_k {
						ssm_state[row_off + dk] = f32(f64(ssm_state[row_off + dk]) * decay)
					}
					for j in 0 .. n_hh {
						mut sk := f64(0.0)
						for dk in 0 .. d_k {
							sk += f64(ssm_state[row_off + dk]) * k_vec[j * d_k + dk]
						}
						delta := betas[j] * (v_vec[j * d_v + dv] - sk)
						for dk in 0 .. d_k {
							ssm_state[row_off + dk] = f32(f64(ssm_state[row_off + dk]) +
								delta * k_vec[j * d_k + dk])
						}
					}
					mut ov := f64(0.0)
					for dk in 0 .. d_k {
						ov += f64(ssm_state[row_off + dk]) * q_vec[dk]
					}
					o_vec[dv] = ov
				}

				// 4. Mamba2 output gate BEFORE norm (norm_before_gate = false).
				mut u_vec := []f64{len: d_v}
				mut u_sq := f64(0.0)
				for dv in 0 .. d_v {
					u := o_vec[dv] * nc_gd_silu(f64(nc_gd_f16_to_f32(wo_gate[bth * d_v + dv])))
					u_vec[dv] = u
					u_sq += u * u
				}
				inv_rms := 1.0 / math.sqrt(u_sq / f64(d_v) + 1e-5)
				for dv in 0 .. d_v {
					y := u_vec[dv] * inv_rms * f64(nc_gd_f16_to_f32(o_norm[h * d_v + dv]))
					out[bth * d_v + dv] = f32(y)
				}
			}
		}
	}
	return out
}

fn test_nemochonk_gdp_step_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	batch_size := 1
	prefill_len := 4
	h_v := 24
	d_k := 128
	d_v := 64
	n_hh := 3
	conv_k := 4
	conv_s := 3
	canary_n := 32
	f16_qnan := u16(0x7e00)
	canary_u16 := u16(0x5a5a)
	canary_f32 := math.f32_from_bits(u32(0x3f812345))

	mut q_in := []u16{len: batch_size * prefill_len * h_v * d_k}
	mut k_in := []u16{len: batch_size * prefill_len * h_v * n_hh * d_k}
	mut v_in := []u16{len: batch_size * prefill_len * h_v * n_hh * d_v}
	mut w_beta := []u16{len: batch_size * prefill_len * h_v * n_hh}
	mut w_decay := []u16{len: batch_size * prefill_len * h_v}
	mut wo_gate := []u16{len: batch_size * prefill_len * h_v * d_v}
	mut conv_w_q := []u16{len: h_v * d_k * conv_k}
	mut conv_w_k := []u16{len: h_v * n_hh * d_k * conv_k}
	mut conv_w_v := []u16{len: h_v * n_hh * d_v * conv_k}
	mut a_log := []f32{len: h_v}
	mut dt_bias := []f32{len: h_v}
	mut o_norm := []u16{len: h_v * d_v}

	for i in 0 .. q_in.len {
		q_in[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i * 13 + 7) * 0.017) * 0.4))
	}
	for i in 0 .. k_in.len {
		k_in[i] = nc_gd_f32_to_f16(f32(math.cos(f64(i * 11 + 3) * 0.019) * 0.4))
	}
	for i in 0 .. v_in.len {
		v_in[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i * 17 + 5) * 0.023) * 0.35))
	}
	for i in 0 .. w_beta.len {
		w_beta[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i * 7 + 1) * 0.31) * 1.2))
	}
	for i in 0 .. w_decay.len {
		w_decay[i] = nc_gd_f32_to_f16(f32(-0.5 + 0.3 * math.cos(f64(i * 5 + 2) * 0.27)))
	}
	for i in 0 .. wo_gate.len {
		wo_gate[i] = nc_gd_f32_to_f16(f32(0.4 + 0.6 * math.sin(f64(i * 19 + 11) * 0.029)))
	}
	for i in 0 .. conv_w_q.len {
		conv_w_q[i] = nc_gd_f32_to_f16(f32(0.25 * math.cos(f64(i * 3 + 1) * 0.07)))
	}
	for i in 0 .. conv_w_k.len {
		conv_w_k[i] = nc_gd_f32_to_f16(f32(0.25 * math.sin(f64(i * 5 + 2) * 0.05)))
	}
	for i in 0 .. conv_w_v.len {
		conv_w_v[i] = nc_gd_f32_to_f16(f32(0.25 * math.cos(f64(i * 7 + 3) * 0.06)))
	}
	for h in 0 .. h_v {
		a_log[h] = f32(-1.2 - 0.05 * f64(h))
		dt_bias[h] = f32(-0.4 + 0.03 * f64(h))
	}
	for i in 0 .. o_norm.len {
		o_norm[i] = nc_gd_f32_to_f16(f32(0.9 + 0.2 * math.sin(f64(i) * 0.11)))
	}

	init_cs_q := []u16{len: batch_size * h_v * d_k * conv_s, init: nc_gd_f32_to_f16(0.05)}
	init_cs_k := []u16{len: batch_size * h_v * n_hh * d_k * conv_s, init: nc_gd_f32_to_f16(-0.04)}
	init_cs_v := []u16{len: batch_size * h_v * n_hh * d_v * conv_s, init: nc_gd_f32_to_f16(0.03)}
	mut init_ssm := []f32{len: batch_size * h_v * d_v * d_k}
	for i in 0 .. init_ssm.len {
		init_ssm[i] = f32(math.sin(f64(i * 29 + 3) * 0.007) * 0.02)
	}

	// CPU reference for multi-token prefill (seq_len = 4).
	mut ref_cs_q := init_cs_q.clone()
	mut ref_cs_k := init_cs_k.clone()
	mut ref_cs_v := init_cs_v.clone()
	mut ref_ssm := init_ssm.clone()
	ref_out := nc_gd_gdp_cpu_ref(q_in, k_in, v_in, w_beta, w_decay, wo_gate, conv_w_q, conv_w_k,
		conv_w_v, a_log, dt_bias, o_norm, mut ref_cs_q, mut ref_cs_k, mut ref_cs_v, mut ref_ssm,
		batch_size, prefill_len, h_v, d_k, d_v)

	d_q := malloc_device(u64(q_in.len) * 2) or { panic('malloc d_q') }
	d_k_buf := malloc_device(u64(k_in.len) * 2) or { panic('malloc d_k') }
	d_v_buf := malloc_device(u64(v_in.len) * 2) or { panic('malloc d_v') }
	d_beta := malloc_device(u64(w_beta.len) * 2) or { panic('malloc d_beta') }
	d_decay := malloc_device(u64(w_decay.len) * 2) or { panic('malloc d_decay') }
	d_gate := malloc_device(u64(wo_gate.len) * 2) or { panic('malloc d_gate') }
	d_cw_q := malloc_device(u64(conv_w_q.len) * 2) or { panic('malloc d_cw_q') }
	d_cw_k := malloc_device(u64(conv_w_k.len) * 2) or { panic('malloc d_cw_k') }
	d_cw_v := malloc_device(u64(conv_w_v.len) * 2) or { panic('malloc d_cw_v') }
	d_alog := malloc_device(u64(a_log.len) * 4) or { panic('malloc d_alog') }
	d_dt := malloc_device(u64(dt_bias.len) * 4) or { panic('malloc d_dt') }
	d_onorm := malloc_device(u64(o_norm.len) * 2) or { panic('malloc d_onorm') }
	d_cs_q := malloc_device(u64(init_cs_q.len) * 2) or { panic('malloc d_cs_q') }
	d_cs_k := malloc_device(u64(init_cs_k.len) * 2) or { panic('malloc d_cs_k') }
	d_cs_v := malloc_device(u64(init_cs_v.len) * 2) or { panic('malloc d_cs_v') }
	d_ssm := malloc_device(u64(init_ssm.len + canary_n) * 4) or { panic('malloc d_ssm') }
	out_elems := batch_size * prefill_len * h_v * d_v
	d_out := malloc_device(u64(out_elems + canary_n) * 2) or { panic('malloc d_out') }
	defer {
		free_device(d_q)
		free_device(d_k_buf)
		free_device(d_v_buf)
		free_device(d_beta)
		free_device(d_decay)
		free_device(d_gate)
		free_device(d_cw_q)
		free_device(d_cw_k)
		free_device(d_cw_v)
		free_device(d_alog)
		free_device(d_dt)
		free_device(d_onorm)
		free_device(d_cs_q)
		free_device(d_cs_k)
		free_device(d_cs_v)
		free_device(d_ssm)
		free_device(d_out)
	}

	assert memcpy_async(d_q, q_in.data, u64(q_in.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_k_buf, k_in.data, u64(k_in.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_v_buf, v_in.data, u64(v_in.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_beta, w_beta.data, u64(w_beta.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_decay, w_decay.data, u64(w_decay.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_gate, wo_gate.data, u64(wo_gate.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cw_q, conv_w_q.data, u64(conv_w_q.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cw_k, conv_w_k.data, u64(conv_w_k.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cw_v, conv_w_v.data, u64(conv_w_v.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_alog, a_log.data, u64(a_log.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dt, dt_bias.data, u64(dt_bias.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_onorm, o_norm.data, u64(o_norm.len) * 2, cuda_memcpy_host_to_device, stream) == 0

	mut ssm_with_canary := []f32{len: init_ssm.len + canary_n}
	for i in 0 .. init_ssm.len {
		ssm_with_canary[i] = init_ssm[i]
	}
	for i in 0 .. canary_n {
		ssm_with_canary[init_ssm.len + i] = canary_f32
	}

	mut poison_out := []u16{len: out_elems + canary_n, init: f16_qnan}
	for i in 0 .. canary_n {
		poison_out[out_elems + i] = canary_u16
	}

	// 1. Multi-token prefill (seq_len = 4) eager parity.
	assert memcpy_async(d_cs_q, init_cs_q.data, u64(init_cs_q.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cs_k, init_cs_k.data, u64(init_cs_k.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cs_v, init_cs_v.data, u64(init_cs_v.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ssm, ssm_with_canary.data, u64(ssm_with_canary.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_out, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0

	rc_prefill := unsafe {
		nc_gdp_step_f16(d_q, d_k_buf, d_v_buf, d_beta, d_decay, d_gate, d_cw_q, d_cw_k, d_cw_v,
			&f32(d_alog), &f32(d_dt), d_onorm, d_cs_q, d_cs_k, d_cs_v, &f32(d_ssm), d_out,
			i32(batch_size), i32(prefill_len), i32(h_v), i32(d_k), i32(d_v), stream)
	}
	assert rc_prefill == 0, 'nc_gd gdp prefill rc=${rc_prefill}'
	assert stream_synchronize(stream) == 0

	mut got_out_u16 := []u16{len: out_elems + canary_n}
	mut got_ssm := []f32{len: init_ssm.len + canary_n}
	assert memcpy_sync(got_out_u16.data, d_out, u64(got_out_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_ssm.data, d_ssm, u64(got_ssm.len) * 4, cuda_memcpy_device_to_host) == 0

	for i in 0 .. canary_n {
		assert got_out_u16[out_elems + i] == canary_u16, 'nc_gd gdp out canary clobbered at +${i}'
		assert math.f32_bits(got_ssm[init_ssm.len + i]) == math.f32_bits(canary_f32), 'nc_gd gdp ssm canary clobbered at +${i}'
	}

	mut got_out_f32 := []f32{len: out_elems}
	for i in 0 .. out_elems {
		got_out_f32[i] = nc_gd_f16_to_f32(got_out_u16[i])
	}
	rel_out := nc_gd_rel_l2_f32(got_out_f32, ref_out, out_elems, 'gdp_prefill_out')
	assert rel_out < 5e-3, 'nc_gd gdp prefill out rel_l2=${rel_out} >= 5e-3'
	rel_ssm := nc_gd_rel_l2_f32(got_ssm, ref_ssm, init_ssm.len, 'gdp_prefill_ssm')
	assert rel_ssm < 1e-4, 'nc_gd gdp prefill ssm rel_l2=${rel_ssm} >= 1e-4'

	// 2. Multi-step decode (4x seq_len=1) must match multi-token prefill (seq_len=4).
	assert memcpy_async(d_cs_q, init_cs_q.data, u64(init_cs_q.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cs_k, init_cs_k.data, u64(init_cs_k.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_cs_v, init_cs_v.data, u64(init_cs_v.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ssm, ssm_with_canary.data, u64(ssm_with_canary.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_out, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0

	for t in 0 .. prefill_len {
		q_ptr := unsafe { voidptr(&u8(d_q) + u64(t * h_v * d_k) * 2) }
		k_ptr := unsafe { voidptr(&u8(d_k_buf) + u64(t * h_v * n_hh * d_k) * 2) }
		v_ptr := unsafe { voidptr(&u8(d_v_buf) + u64(t * h_v * n_hh * d_v) * 2) }
		b_ptr := unsafe { voidptr(&u8(d_beta) + u64(t * h_v * n_hh) * 2) }
		dc_ptr := unsafe { voidptr(&u8(d_decay) + u64(t * h_v) * 2) }
		g_ptr := unsafe { voidptr(&u8(d_gate) + u64(t * h_v * d_v) * 2) }
		o_ptr := unsafe { voidptr(&u8(d_out) + u64(t * h_v * d_v) * 2) }
		rc_dec := unsafe {
			nc_gdp_step_f16(q_ptr, k_ptr, v_ptr, b_ptr, dc_ptr, g_ptr, d_cw_q, d_cw_k, d_cw_v,
				&f32(d_alog), &f32(d_dt), d_onorm, d_cs_q, d_cs_k, d_cs_v, &f32(d_ssm), o_ptr,
				i32(batch_size), i32(1), i32(h_v), i32(d_k), i32(d_v), stream)
		}
		assert rc_dec == 0, 'nc_gd gdp decode t=${t} rc=${rc_dec}'
	}
	assert stream_synchronize(stream) == 0

	mut dec_out_u16 := []u16{len: out_elems + canary_n}
	assert memcpy_sync(dec_out_u16.data, d_out, u64(dec_out_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. out_elems {
		assert dec_out_u16[i] == got_out_u16[i], 'nc_gd gdp decode vs prefill drift at idx=${i}'
	}

	// 3. 3x bit-exact CUDA graph replays (prefill).
	assert stream_begin_capture(stream) == 0
	rc_cap := unsafe {
		nc_gdp_step_f16(d_q, d_k_buf, d_v_buf, d_beta, d_decay, d_gate, d_cw_q, d_cw_k, d_cw_v,
			&f32(d_alog), &f32(d_dt), d_onorm, d_cs_q, d_cs_k, d_cs_v, &f32(d_ssm), d_out,
			i32(batch_size), i32(prefill_len), i32(h_v), i32(d_k), i32(d_v), stream)
	}
	assert rc_cap == 0
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

	for rep in 0 .. 3 {
		assert memcpy_async(d_cs_q, init_cs_q.data, u64(init_cs_q.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_cs_k, init_cs_k.data, u64(init_cs_k.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_cs_v, init_cs_v.data, u64(init_cs_v.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_ssm, ssm_with_canary.data, u64(ssm_with_canary.len) * 4, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_out, poison_out.data, u64(poison_out.len) * 2, cuda_memcpy_host_to_device, stream) == 0

		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0

		mut rep_out := []u16{len: out_elems + canary_n}
		assert memcpy_sync(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert rep_out[out_elems + i] == canary_u16, 'nc_gd gdp rep=${rep} canary clobbered at +${i}'
		}
		for i in 0 .. out_elems {
			assert rep_out[i] == got_out_u16[i], 'nc_gd gdp rep=${rep} bit drift at idx=${i}'
		}
	}
	graph_destroy_pair(gr, ex)
}

fn nc_gd_dsa_cpu_ref(
	q_idx []u16,
	k_idx []u16,
	w_idx []u16,
	num_queries int,
	kv_len int,
	q_pos_offset int,
	h_idx int,
	d_idx int,
	topk int,
) []i32 {
	weights_scale := 1.0 / math.sqrt(f64(d_idx * h_idx))
	mut out := []i32{len: num_queries * topk, init: i32(-1)}

	for r in 0 .. num_queries {
		causal_pos := q_pos_offset + r
		valid_len := if causal_pos + 1 < kv_len { causal_pos + 1 } else { kv_len }
		if valid_len <= 0 {
			continue
		}
		if valid_len <= topk {
			for k in 0 .. valid_len {
				out[r * topk + k] = i32(k)
			}
			continue
		}
		mut scores := []f32{len: valid_len}
		mut idxs := []i32{len: valid_len}
		mut ws := []f32{len: h_idx}
		for h in 0 .. h_idx {
			ws[h] = f32(f64(nc_gd_f16_to_f32(w_idx[r * h_idx + h])) * weights_scale)
		}
		for j in 0 .. valid_len {
			mut s := f32(0.0)
			for h in 0 .. h_idx {
				mut dot := f32(0.0)
				q_off := (r * h_idx + h) * d_idx
				k_off := j * d_idx
				for d in 0 .. d_idx {
					dot += nc_gd_f16_to_f32(q_idx[q_off + d]) * nc_gd_f16_to_f32(k_idx[k_off + d])
				}
				if dot > 0.0 {
					s += ws[h] * dot
				}
			}
			scores[j] = s
			idxs[j] = i32(j)
		}
		// Partial selection of topk elements (descending score, tie-break smaller index).
		k_eff := if valid_len < topk { valid_len } else { topk }
		mut used := []bool{len: valid_len}
		for k in 0 .. k_eff {
			mut best_j := -1
			mut best_s := f32(-1e30)
			for j in 0 .. valid_len {
				if used[j] {
					continue
				}
				if best_j < 0 || scores[j] > best_s || (scores[j] == best_s && j < best_j) {
					best_j = j
					best_s = scores[j]
				}
			}
			used[best_j] = true
			out[r * topk + k] = i32(best_j)
		}
	}
	return out
}

fn test_nemochonk_dsa_indexer_topk_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	h_idx := 4
	d_idx := 128
	topk := 2048
	num_queries := 2
	max_seq := 3072
	canary_n := 32
	canary_i32 := i32(0x5a5a5a5a)

	mut q_idx := []u16{len: num_queries * h_idx * d_idx}
	mut k_idx := []u16{len: max_seq * d_idx}
	mut w_idx := []u16{len: num_queries * h_idx}
	for i in 0 .. q_idx.len {
		q_idx[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i * 19 + 3) * 0.031) * 0.5))
	}
	for j in 0 .. max_seq {
		scale := 0.2 + 0.6 * f64((j * 131 + 17) % 97) / 97.0
		for d in 0 .. d_idx {
			k_idx[j * d_idx + d] = nc_gd_f32_to_f16(f32(math.cos(f64(j * 7 + d * 13) * 0.023) * scale))
		}
	}
	for i in 0 .. w_idx.len {
		w_idx[i] = nc_gd_f32_to_f16(f32(0.5 + 0.3 * f64(i % 4)))
	}

	d_q := malloc_device(u64(q_idx.len) * 2) or { panic('malloc d_q') }
	d_k := malloc_device(u64(k_idx.len) * 2) or { panic('malloc d_k') }
	d_w := malloc_device(u64(w_idx.len) * 2) or { panic('malloc d_w') }
	out_elems := num_queries * topk
	d_out := malloc_device(u64(out_elems + canary_n) * 4) or { panic('malloc d_out') }
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_w)
		free_device(d_out)
	}

	assert memcpy_async(d_q, q_idx.data, u64(q_idx.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_k, k_idx.data, u64(k_idx.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_w, w_idx.data, u64(w_idx.len) * 2, cuda_memcpy_host_to_device, stream) == 0

	mut poison := []i32{len: out_elems + canary_n, init: i32(-999)}
	for i in 0 .. canary_n {
		poison[out_elems + i] = canary_i32
	}

	for seq_len in [16, 256, 3072] {
		q_pos_offset := seq_len - num_queries
		ref_ids := nc_gd_dsa_cpu_ref(q_idx, k_idx, w_idx, num_queries, seq_len, q_pos_offset,
			h_idx, d_idx, topk)

		assert memcpy_async(d_out, poison.data, u64(poison.len) * 4, cuda_memcpy_host_to_device, stream) == 0
		rc := unsafe {
			nc_dsa_indexer_topk_f16(d_q, d_k, d_w, &i32(d_out), i32(num_queries), i32(seq_len),
				i32(q_pos_offset), i32(h_idx), i32(d_idx), i32(topk), stream)
		}
		assert rc == 0, 'nc_gd dsa seq_len=${seq_len} rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut got_ids := []i32{len: out_elems + canary_n}
		assert memcpy_sync(got_ids.data, d_out, u64(got_ids.len) * 4, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert got_ids[out_elems + i] == canary_i32, 'nc_gd dsa seq_len=${seq_len} canary clobbered at +${i}'
		}
		for i in 0 .. out_elems {
			assert got_ids[i] == ref_ids[i], 'nc_gd dsa seq_len=${seq_len} mismatch at idx=${i}: got=${got_ids[i]} want=${ref_ids[i]}'
		}

		// 3x bit-exact CUDA graph replays with sentinel poisoning before each replay.
		assert stream_begin_capture(stream) == 0
		rc_cap := unsafe {
			nc_dsa_indexer_topk_f16(d_q, d_k, d_w, &i32(d_out), i32(num_queries), i32(seq_len),
				i32(q_pos_offset), i32(h_idx), i32(d_idx), i32(topk), stream)
		}
		assert rc_cap == 0
		mut gr := voidptr(unsafe { nil })
		mut ex := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		for rep in 0 .. 3 {
			assert memcpy_async(d_out, poison.data, u64(poison.len) * 4, cuda_memcpy_host_to_device, stream) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0

			mut rep_ids := []i32{len: out_elems + canary_n}
			assert memcpy_sync(rep_ids.data, d_out, u64(rep_ids.len) * 4, cuda_memcpy_device_to_host) == 0
			for i in 0 .. canary_n {
				assert rep_ids[out_elems + i] == canary_i32, 'nc_gd dsa seq_len=${seq_len} rep=${rep} canary clobbered'
			}
			for i in 0 .. out_elems {
				assert rep_ids[i] == got_ids[i], 'nc_gd dsa seq_len=${seq_len} rep=${rep} drift at idx=${i}'
			}
		}
		graph_destroy_pair(gr, ex)
	}
}

fn nc_gd_dsa_sparse_attn_cpu_ref(
	q_f16 []u16,
	k_f16 []u16,
	v_f16 []u16,
	idx_topk []i32,
	rows int,
	kv_len int,
	q_heads int,
	kv_heads int,
	head_dim int,
	topk int,
	sm_scale f32,
	q_pos_offset int,
) []f32 {
	mut out := []f32{len: rows * q_heads * head_dim}
	heads_per_kv := q_heads / kv_heads
	for r in 0 .. rows {
		causal_limit := q_pos_offset + r
		for qh in 0 .. q_heads {
			kvh := qh / heads_per_kv
			q_base := (r * q_heads + qh) * head_dim
			mut scores := []f64{}
			mut t_list := []int{}
			if kv_len <= topk {
				end_t := if causal_limit + 1 < kv_len { causal_limit + 1 } else { kv_len }
				for t in 0 .. end_t {
					k_base := (t * kv_heads + kvh) * head_dim
					mut dot := f64(0.0)
					for d in 0 .. head_dim {
						dot += f64(nc_gd_f16_to_f32(q_f16[q_base + d])) * f64(nc_gd_f16_to_f32(k_f16[k_base + d]))
					}
					scores << dot * f64(sm_scale)
					t_list << t
				}
			} else {
				for j in 0 .. topk {
					t := int(idx_topk[r * topk + j])
					if t < 0 || t >= kv_len || t > causal_limit {
						continue
					}
					k_base := (t * kv_heads + kvh) * head_dim
					mut dot := f64(0.0)
					for d in 0 .. head_dim {
						dot += f64(nc_gd_f16_to_f32(q_f16[q_base + d])) * f64(nc_gd_f16_to_f32(k_f16[k_base + d]))
					}
					scores << dot * f64(sm_scale)
					t_list << t
				}
			}
			if scores.len == 0 {
				continue
			}
			mut max_s := scores[0]
			for s in scores {
				if s > max_s {
					max_s = s
				}
			}
			mut sum_e := f64(0.0)
			mut exps := []f64{len: scores.len}
			for i, s in scores {
				e := math.exp(s - max_s)
				exps[i] = e
				sum_e += e
			}
			for d in 0 .. head_dim {
				mut acc := f64(0.0)
				for i, t in t_list {
					v_base := (t * kv_heads + kvh) * head_dim
					acc += exps[i] * f64(nc_gd_f16_to_f32(v_f16[v_base + d]))
				}
				out[q_base + d] = f32(acc / sum_e)
			}
		}
	}
	return out
}

fn nc_gd_run_dsa_sparse_attn_case(
	rows int,
	kv_len int,
	q_heads int,
	kv_heads int,
	head_dim int,
	topk int,
	q_pos_offset int,
	idx_topk []i32,
	label string,
) {
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	mut q_f16 := []u16{len: rows * q_heads * head_dim}
	for i in 0 .. q_f16.len {
		q_f16[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i) * 0.07) * 0.6))
	}
	mut k_f16 := []u16{len: kv_len * kv_heads * head_dim}
	mut v_f16 := []u16{len: kv_len * kv_heads * head_dim}
	for i in 0 .. k_f16.len {
		k_f16[i] = nc_gd_f32_to_f16(f32(math.cos(f64(i) * 0.05) * 0.6))
		v_f16[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i) * 0.09 + 0.3) * 0.5))
	}

	ref_out := nc_gd_dsa_sparse_attn_cpu_ref(q_f16, k_f16, v_f16, idx_topk, rows, kv_len,
		q_heads, kv_heads, head_dim, topk, sm_scale, q_pos_offset)

	canary_len := 16
	out_elems := rows * q_heads * head_dim
	mut out_poison := []u16{len: out_elems + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		out_poison[out_elems + i] = u16(0x5a5a)
	}

	d_q := malloc_device(u64(q_f16.len) * 2) or { panic(err) }
	defer { free_device(d_q) }
	d_k := malloc_device(u64(k_f16.len) * 2) or { panic(err) }
	defer { free_device(d_k) }
	d_v := malloc_device(u64(v_f16.len) * 2) or { panic(err) }
	defer { free_device(d_v) }
	d_idx := malloc_device(u64(idx_topk.len) * 4) or { panic(err) }
	defer { free_device(d_idx) }
	d_out := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
	defer { free_device(d_out) }

	assert memcpy_sync(d_q, q_f16.data, u64(q_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k, k_f16.data, u64(k_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v, v_f16.data, u64(v_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_idx, idx_topk.data, u64(idx_topk.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	rc := unsafe {
		nc_dsa_sparse_attn_f16(d_q, d_k, d_v, &i32(d_idx), d_out, i32(rows), i32(kv_len),
			i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, i32(q_pos_offset),
			stream)
	}
	assert rc == 0, 'nc_dsa_sparse_attn_f16 (${label}) failed rc=${rc}'
	assert stream_synchronize(stream) == 0

	mut got_u16 := []u16{len: out_poison.len}
	assert memcpy_sync(got_u16.data, d_out, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_len {
		assert got_u16[out_elems + i] == u16(0x5a5a), 'dsa_sparse_attn (${label}) canary corrupted at ${i}'
	}

	mut got_f32 := []f32{len: out_elems}
	for i in 0 .. out_elems {
		got_f32[i] = nc_gd_f16_to_f32(got_u16[i])
	}
	err_l2 := nc_gd_rel_l2_f32(got_f32, ref_out, out_elems, 'dsa_sparse_attn_${label}')
	assert err_l2 < 5e-3, 'dsa_sparse_attn (${label}) rel_l2=${err_l2}'
}

fn test_nemochonk_dsa_sparse_attn_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// Case A: kv_len <= topk (dense causal path) with head_dim=256, q_heads=16, kv_heads=1
	idx_dummy := []i32{len: 3 * 16, init: i32(-1)}
	nc_gd_run_dsa_sparse_attn_case(3, 8, 16, 1, 256, 16, 5, idx_dummy, 'dense_causal')

	// Case B: kv_len > topk (sparse selection path with -1 padding and causal future filtering)
	idx_sparse := [
		i32(0), 3, 7, 10, -1, 14, // row 0: causal_limit=10, so 14 and -1 are skipped
		i32(1), 5, 9, 11, 12, -1, // row 1: causal_limit=11, so 12 and -1 are skipped
	]
	nc_gd_run_dsa_sparse_attn_case(2, 16, 16, 1, 256, 6, 10, idx_sparse, 'sparse_topk')
}

fn test_nemochonk_dsa_dpos_kernels_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	kv_cap := 8
	pos := i32(3)
	kv_len := int(pos + 1)
	q_heads := 16
	kv_heads := 1
	head_dim := 256
	kv_dim := kv_heads * head_dim
	h_idx := 4
	d_idx := 128
	topk := 2

	mut k_in := []u16{len: kv_dim}
	mut v_in := []u16{len: kv_dim}
	mut idx_k_in := []u16{len: d_idx}
	for i in 0 .. kv_dim {
		k_in[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 3, 0.5))
		v_in[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 5, 0.5))
	}
	for i in 0 .. d_idx {
		idx_k_in[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 7, 0.5))
	}

	mut k_cache := []u16{len: kv_cap * kv_dim}
	mut v_cache := []u16{len: kv_cap * kv_dim}
	mut ik_cache := []u16{len: kv_cap * d_idx}
	for t in 0 .. int(pos) {
		for i in 0 .. kv_dim {
			k_cache[t * kv_dim + i] = nc_gd_f32_to_f16(nc_gd_det_f32(t * kv_dim + i, 11, 0.4))
			v_cache[t * kv_dim + i] = nc_gd_f32_to_f16(nc_gd_det_f32(t * kv_dim + i, 13, 0.4))
		}
		for i in 0 .. d_idx {
			ik_cache[t * d_idx + i] = nc_gd_f32_to_f16(nc_gd_det_f32(t * d_idx + i, 17, 0.4))
		}
	}

	mut q_idx := []u16{len: h_idx * d_idx}
	mut w_idx := []u16{len: h_idx}
	for i in 0 .. q_idx.len {
		q_idx[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 19, 0.5))
	}
	for i in 0 .. w_idx.len {
		w_idx[i] = nc_gd_f32_to_f16(f32(0.25 + f64(i) * 0.1))
	}
	mut q_f16 := []u16{len: q_heads * head_dim}
	for i in 0 .. q_f16.len {
		q_f16[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 23, 0.4))
	}

	d_pos := unsafe { &i32(malloc_device(4) or { panic(err) }) }
	d_k_in := malloc_device(u64(k_in.len) * 2) or { panic(err) }
	d_v_in := malloc_device(u64(v_in.len) * 2) or { panic(err) }
	d_ik_in := malloc_device(u64(idx_k_in.len) * 2) or { panic(err) }
	d_k_cache := malloc_device(u64(k_cache.len) * 2) or { panic(err) }
	d_v_cache := malloc_device(u64(v_cache.len) * 2) or { panic(err) }
	d_ik_cache := malloc_device(u64(ik_cache.len) * 2) or { panic(err) }
	d_q_idx := malloc_device(u64(q_idx.len) * 2) or { panic(err) }
	d_w_idx := malloc_device(u64(w_idx.len) * 2) or { panic(err) }
	d_topk_dpos := unsafe { &i32(malloc_device(u64(topk) * 4) or { panic(err) }) }
	d_topk_ref := unsafe { &i32(malloc_device(u64(topk) * 4) or { panic(err) }) }
	d_q_f16 := malloc_device(u64(q_f16.len) * 2) or { panic(err) }
	d_out_dpos := malloc_device(u64(q_f16.len) * 2) or { panic(err) }
	d_out_ref := malloc_device(u64(q_f16.len) * 2) or { panic(err) }
	defer {
		free_device(voidptr(d_pos))
		free_device(d_k_in)
		free_device(d_v_in)
		free_device(d_ik_in)
		free_device(d_k_cache)
		free_device(d_v_cache)
		free_device(d_ik_cache)
		free_device(d_q_idx)
		free_device(d_w_idx)
		free_device(voidptr(d_topk_dpos))
		free_device(voidptr(d_topk_ref))
		free_device(d_q_f16)
		free_device(d_out_dpos)
		free_device(d_out_ref)
	}

	assert memcpy_sync(voidptr(d_pos), voidptr(&pos), 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k_in, k_in.data, u64(k_in.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v_in, v_in.data, u64(v_in.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ik_in, idx_k_in.data, u64(idx_k_in.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k_cache, k_cache.data, u64(k_cache.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v_cache, v_cache.data, u64(v_cache.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ik_cache, ik_cache.data, u64(ik_cache.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_q_idx, q_idx.data, u64(q_idx.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w_idx, w_idx.data, u64(w_idx.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_q_f16, q_f16.data, u64(q_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	d_sid := unsafe { &i32(malloc_device(4) or { panic(err) }) }
	sid0 := i32(0)
	assert memcpy_sync(voidptr(d_sid), voidptr(&sid0), 4, cuda_memcpy_host_to_device) == 0
	d_k_ptrs := unsafe { &voidptr(malloc_device(u64(sizeof(voidptr))) or { panic(err) }) }
	d_v_ptrs := unsafe { &voidptr(malloc_device(u64(sizeof(voidptr))) or { panic(err) }) }
	d_ik_ptrs := unsafe { &voidptr(malloc_device(u64(sizeof(voidptr))) or { panic(err) }) }
	k_tbl := [d_k_cache]
	v_tbl := [d_v_cache]
	ik_tbl := [d_ik_cache]
	assert memcpy_sync(voidptr(d_k_ptrs), k_tbl.data, u64(sizeof(voidptr)), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_v_ptrs), v_tbl.data, u64(sizeof(voidptr)), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ik_ptrs), ik_tbl.data, u64(sizeof(voidptr)), cuda_memcpy_host_to_device) == 0
	defer {
		free_device(voidptr(d_sid))
		free_device(voidptr(d_k_ptrs))
		free_device(voidptr(d_v_ptrs))
		free_device(voidptr(d_ik_ptrs))
	}
	assert nc_dsa_kv_append_batched_dpos_f16(d_k_in, d_v_in, d_ik_in, d_k_ptrs, d_v_ptrs,
		d_ik_ptrs, d_sid, d_pos, 1, i32(kv_dim), i32(d_idx), i32(kv_cap), stream) == 0
	assert nc_dsa_indexer_topk_batched_dpos_f16(d_q_idx, d_ik_ptrs, d_w_idx, d_topk_dpos, d_sid,
		d_pos, 1, i32(h_idx), i32(d_idx), i32(topk), stream) == 0
	assert nc_dsa_indexer_topk_f16(d_q_idx, d_ik_cache, d_w_idx, d_topk_ref, 1, i32(kv_len), pos,
		i32(h_idx), i32(d_idx), i32(topk), stream) == 0
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	assert nc_dsa_sparse_attn_batched_dpos_f16(d_q_f16, d_k_ptrs, d_v_ptrs, d_topk_dpos,
		d_out_dpos, d_sid, d_pos, 1, i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk),
		sm_scale, stream) == 0
	assert nc_dsa_sparse_attn_f16(d_q_f16, d_k_cache, d_v_cache, d_topk_ref, d_out_ref, 1,
		i32(kv_len), i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, pos, stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_topk := []i32{len: topk}
	mut ref_topk := []i32{len: topk}
	assert memcpy_sync(got_topk.data, voidptr(d_topk_dpos), u64(topk) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_topk.data, voidptr(d_topk_ref), u64(topk) * 4, cuda_memcpy_device_to_host) == 0
	for i in 0 .. topk {
		assert got_topk[i] == ref_topk[i], 'nc_dsa_indexer_topk_dpos mismatch at ${i}: got=${got_topk[i]} ref=${ref_topk[i]}'
	}

	mut got_out := []u16{len: q_f16.len}
	mut ref_out := []u16{len: q_f16.len}
	assert memcpy_sync(got_out.data, d_out_dpos, u64(got_out.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(ref_out.data, d_out_ref, u64(ref_out.len) * 2, cuda_memcpy_device_to_host) == 0
	// MQA tensor-core path and split-KV dpos path use different reduction orders; verify FP16 analytical bounds.
	mut max_abs := f64(0.0)
	mut err_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. got_out.len {
		g := got_out[i]
		r := ref_out[i]
		assert (g & 0x7c00) != 0x7c00 && (r & 0x7c00) != 0x7c00, 'nc_dsa_sparse_attn_dpos non-finite at ${i}: got=${g} ref=${r}'
		gf := f64(nc_gd_f16_to_f32(g))
		rf := f64(nc_gd_f16_to_f32(r))
		diff := math.abs(gf - rf)
		if diff > max_abs {
			max_abs = diff
		}
		err_sq += diff * diff
		ref_sq += rf * rf
		tol := f64(1e-3) + f64(1e-3) * math.abs(rf)
		assert diff <= tol, 'nc_dsa_sparse_attn_dpos mismatch at ${i}: got=${gf} ref=${rf} diff=${diff} tol=${tol}'
	}
	rel_l2 := if ref_sq > 0.0 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }
	println('nc_dsa_sparse_attn_dpos parity: max_abs=${max_abs} rel_l2=${rel_l2}')
	assert rel_l2 <= f64(1e-3), 'nc_dsa_sparse_attn_dpos rel_l2=${rel_l2} > 1e-3'
}

fn test_nemochonk_gdp_wy_prefill_parity_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	batch := 1
	seq_len := 64
	h_v := 2
	d_k := 128
	d_v := 64
	n_hh := 3
	conv_k := 4
	conv_s := 3
	canary_n := 16
	canary_u16 := u16(0x5a5a)

	q_n := batch * seq_len * h_v * d_k
	k_n := batch * seq_len * h_v * n_hh * d_k
	v_n := batch * seq_len * h_v * n_hh * d_v
	beta_n := batch * seq_len * h_v * n_hh
	decay_n := batch * seq_len * h_v
	gate_n := batch * seq_len * h_v * d_v
	cw_q_n := h_v * d_k * conv_k
	cw_k_n := h_v * n_hh * d_k * conv_k
	cw_v_n := h_v * n_hh * d_v * conv_k
	onorm_n := h_v * d_v
	cs_q_n := batch * h_v * d_k * conv_s
	cs_k_n := batch * h_v * n_hh * d_k * conv_s
	cs_v_n := batch * h_v * n_hh * d_v * conv_s
	ssm_n := batch * h_v * d_v * d_k
	out_n := batch * seq_len * h_v * d_v

	mut q_h := []u16{len: q_n}
	mut k_h := []u16{len: k_n}
	mut v_h := []u16{len: v_n}
	mut beta_h := []u16{len: beta_n}
	mut decay_h := []u16{len: decay_n}
	mut gate_h := []u16{len: gate_n}
	mut cw_q_h := []u16{len: cw_q_n}
	mut cw_k_h := []u16{len: cw_k_n}
	mut cw_v_h := []u16{len: cw_v_n}
	mut onorm_h := []u16{len: onorm_n}
	mut a_log_h := []f32{len: h_v}
	mut dt_bias_h := []f32{len: h_v}
	mut cs_q_init := []u16{len: cs_q_n}
	mut cs_k_init := []u16{len: cs_k_n}
	mut cs_v_init := []u16{len: cs_v_n}
	mut ssm_init := []f32{len: ssm_n}

	for i in 0 .. q_n {
		q_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 7, 0.45))
	}
	for i in 0 .. k_n {
		k_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 11, 0.45))
	}
	for i in 0 .. v_n {
		v_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 13, 0.4))
	}
	for i in 0 .. beta_n {
		beta_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 5, 1.2) - f32(0.5))
	}
	for i in 0 .. decay_n {
		decay_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 3, 0.6) - f32(1.5))
	}
	for i in 0 .. gate_n {
		gate_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 17, 0.5))
	}
	for i in 0 .. cw_q_n {
		cw_q_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 19, 0.25))
	}
	for i in 0 .. cw_k_n {
		cw_k_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 23, 0.25))
	}
	for i in 0 .. cw_v_n {
		cw_v_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 29, 0.25))
	}
	for i in 0 .. onorm_n {
		onorm_h[i] = nc_gd_f32_to_f16(f32(0.9) + nc_gd_det_f32(i, 31, 0.15))
	}
	for h in 0 .. h_v {
		a_log_h[h] = f32(-1.2) + f32(h) * f32(0.3)
		dt_bias_h[h] = f32(-0.4) + f32(h) * f32(0.15)
	}
	for i in 0 .. cs_q_n {
		cs_q_init[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 37, 0.3))
	}
	for i in 0 .. cs_k_n {
		cs_k_init[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 41, 0.3))
	}
	for i in 0 .. cs_v_n {
		cs_v_init[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 43, 0.3))
	}
	for i in 0 .. ssm_n {
		ssm_init[i] = nc_gd_det_f32(i, 47, 0.08)
	}

	mut out_poison := []u16{len: out_n + canary_n, init: u16(0x7e00)}
	for i in 0 .. canary_n {
		out_poison[out_n + i] = canary_u16
	}

	d_q := malloc_device(u64(q_n) * 2) or { panic(err) }
	d_k_buf := malloc_device(u64(k_n) * 2) or { panic(err) }
	d_v_buf := malloc_device(u64(v_n) * 2) or { panic(err) }
	d_beta := malloc_device(u64(beta_n) * 2) or { panic(err) }
	d_decay := malloc_device(u64(decay_n) * 2) or { panic(err) }
	d_gate := malloc_device(u64(gate_n) * 2) or { panic(err) }
	d_cw_q := malloc_device(u64(cw_q_n) * 2) or { panic(err) }
	d_cw_k := malloc_device(u64(cw_k_n) * 2) or { panic(err) }
	d_cw_v := malloc_device(u64(cw_v_n) * 2) or { panic(err) }
	d_onorm := malloc_device(u64(onorm_n) * 2) or { panic(err) }
	d_a_log := malloc_device(u64(h_v) * 4) or { panic(err) }
	d_dt_bias := malloc_device(u64(h_v) * 4) or { panic(err) }

	d_cs_q_ref := malloc_device(u64(cs_q_n) * 2) or { panic(err) }
	d_cs_k_ref := malloc_device(u64(cs_k_n) * 2) or { panic(err) }
	d_cs_v_ref := malloc_device(u64(cs_v_n) * 2) or { panic(err) }
	d_ssm_ref := malloc_device(u64(ssm_n) * 4) or { panic(err) }
	d_out_ref := malloc_device(u64(out_n) * 2) or { panic(err) }

	d_cs_q_wy := malloc_device(u64(cs_q_n) * 2) or { panic(err) }
	d_cs_k_wy := malloc_device(u64(cs_k_n) * 2) or { panic(err) }
	d_cs_v_wy := malloc_device(u64(cs_v_n) * 2) or { panic(err) }
	d_ssm_wy := malloc_device(u64(ssm_n) * 4) or { panic(err) }
	d_out_wy := malloc_device(u64(out_poison.len) * 2) or { panic(err) }

	defer {
		free_device(d_q)
		free_device(d_k_buf)
		free_device(d_v_buf)
		free_device(d_beta)
		free_device(d_decay)
		free_device(d_gate)
		free_device(d_cw_q)
		free_device(d_cw_k)
		free_device(d_cw_v)
		free_device(d_onorm)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_cs_q_ref)
		free_device(d_cs_k_ref)
		free_device(d_cs_v_ref)
		free_device(d_ssm_ref)
		free_device(d_out_ref)
		free_device(d_cs_q_wy)
		free_device(d_cs_k_wy)
		free_device(d_cs_v_wy)
		free_device(d_ssm_wy)
		free_device(d_out_wy)
	}

	assert memcpy_sync(d_q, q_h.data, u64(q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k_buf, k_h.data, u64(k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v_buf, v_h.data, u64(v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_beta, beta_h.data, u64(beta_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_decay, decay_h.data, u64(decay_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gate, gate_h.data, u64(gate_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw_q, cw_q_h.data, u64(cw_q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw_k, cw_k_h.data, u64(cw_k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw_v, cw_v_h.data, u64(cw_v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_onorm, onorm_h.data, u64(onorm_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a_log, a_log_h.data, u64(h_v) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt_bias, dt_bias_h.data, u64(h_v) * 4, cuda_memcpy_host_to_device) == 0

	assert memcpy_sync(d_cs_q_ref, cs_q_init.data, u64(cs_q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_k_ref, cs_k_init.data, u64(cs_k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_v_ref, cs_v_init.data, u64(cs_v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ssm_ref, ssm_init.data, u64(ssm_n) * 4, cuda_memcpy_host_to_device) == 0

	assert memcpy_sync(d_cs_q_wy, cs_q_init.data, u64(cs_q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_k_wy, cs_k_init.data, u64(cs_k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_v_wy, cs_v_init.data, u64(cs_v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ssm_wy, ssm_init.data, u64(ssm_n) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out_wy, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	// Reference: 64 sequential decode steps (seq_len = 1)
	for t in 0 .. seq_len {
		q_p := unsafe { voidptr(&u8(d_q) + u64(t * h_v * d_k) * 2) }
		k_p := unsafe { voidptr(&u8(d_k_buf) + u64(t * h_v * n_hh * d_k) * 2) }
		v_p := unsafe { voidptr(&u8(d_v_buf) + u64(t * h_v * n_hh * d_v) * 2) }
		b_p := unsafe { voidptr(&u8(d_beta) + u64(t * h_v * n_hh) * 2) }
		dc_p := unsafe { voidptr(&u8(d_decay) + u64(t * h_v) * 2) }
		g_p := unsafe { voidptr(&u8(d_gate) + u64(t * h_v * d_v) * 2) }
		o_p := unsafe { voidptr(&u8(d_out_ref) + u64(t * h_v * d_v) * 2) }
		assert nc_gdp_step_f16(q_p, k_p, v_p, b_p, dc_p, g_p, d_cw_q, d_cw_k, d_cw_v,
			unsafe { &f32(d_a_log) }, unsafe { &f32(d_dt_bias) }, d_onorm, d_cs_q_ref, d_cs_k_ref,
			d_cs_v_ref, unsafe { &f32(d_ssm_ref) }, o_p, i32(batch), i32(1), i32(h_v), i32(d_k),
			i32(d_v), stream) == 0
	}

	// WY prefill: single launch with seq_len = 64
	assert nc_gdp_step_f16(d_q, d_k_buf, d_v_buf, d_beta, d_decay, d_gate, d_cw_q, d_cw_k, d_cw_v,
		unsafe { &f32(d_a_log) }, unsafe { &f32(d_dt_bias) }, d_onorm, d_cs_q_wy, d_cs_k_wy,
		d_cs_v_wy, unsafe { &f32(d_ssm_wy) }, d_out_wy, i32(batch), i32(seq_len), i32(h_v),
		i32(d_k), i32(d_v), stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_out_ref := []u16{len: out_n}
	mut got_out_wy := []u16{len: out_n + canary_n}
	mut got_ssm_ref := []f32{len: ssm_n}
	mut got_ssm_wy := []f32{len: ssm_n}
	mut got_cs_q_ref := []u16{len: cs_q_n}
	mut got_cs_q_wy := []u16{len: cs_q_n}
	mut got_cs_k_ref := []u16{len: cs_k_n}
	mut got_cs_k_wy := []u16{len: cs_k_n}
	mut got_cs_v_ref := []u16{len: cs_v_n}
	mut got_cs_v_wy := []u16{len: cs_v_n}

	assert memcpy_sync(got_out_ref.data, d_out_ref, u64(out_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_out_wy.data, d_out_wy, u64(got_out_wy.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_ssm_ref.data, d_ssm_ref, u64(ssm_n) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_ssm_wy.data, d_ssm_wy, u64(ssm_n) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_q_ref.data, d_cs_q_ref, u64(cs_q_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_q_wy.data, d_cs_q_wy, u64(cs_q_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_k_ref.data, d_cs_k_ref, u64(cs_k_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_k_wy.data, d_cs_k_wy, u64(cs_k_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_v_ref.data, d_cs_v_ref, u64(cs_v_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_v_wy.data, d_cs_v_wy, u64(cs_v_n) * 2, cuda_memcpy_device_to_host) == 0

	for i in 0 .. canary_n {
		assert got_out_wy[out_n + i] == canary_u16, 'gdp wy canary corrupted at ${i}'
	}
	for i in 0 .. cs_q_n {
		assert got_cs_q_wy[i] == got_cs_q_ref[i], 'gdp wy conv_state_q mismatch at ${i}'
	}
	for i in 0 .. cs_k_n {
		assert got_cs_k_wy[i] == got_cs_k_ref[i], 'gdp wy conv_state_k mismatch at ${i}'
	}
	for i in 0 .. cs_v_n {
		assert got_cs_v_wy[i] == got_cs_v_ref[i], 'gdp wy conv_state_v mismatch at ${i}'
	}

	mut max_out_diff := f32(0.0)
	for i in 0 .. out_n {
		g := nc_gd_f16_to_f32(got_out_wy[i])
		w := nc_gd_f16_to_f32(got_out_ref[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'gdp wy out non-finite at ${i}'
		d := f32(math.abs(f64(g - w)))
		if d > max_out_diff {
			max_out_diff = d
		}
	}
	assert max_out_diff < 5e-3, 'gdp wy out max_diff=${max_out_diff} >= 5e-3'

	mut max_ssm_diff := f32(0.0)
	for i in 0 .. ssm_n {
		g := got_ssm_wy[i]
		w := got_ssm_ref[i]
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'gdp wy ssm non-finite at ${i}'
		d := f32(math.abs(f64(g - w)))
		if d > max_ssm_diff {
			max_ssm_diff = d
		}
	}
	assert max_ssm_diff < 5e-3, 'gdp wy ssm max_diff=${max_ssm_diff} >= 5e-3'
	println('GDP WY parity (seq_len=64): max_out_diff=${max_out_diff}, max_ssm_diff=${max_ssm_diff}')
}
