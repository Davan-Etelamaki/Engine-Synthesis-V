// NemoChonk wide-residual ops, activations/router/layernorm, INT8 W32
// embedding/GEMV, and EXL3 (3.5 bpw / mul24 WMMA) GPU verification suite.
// Invariants: NaN/sentinel poisoning, trailing canaries, CPU FP32/FP64 parity.
module cuda

import math

fn nc_ox_det_f32(idx int, seed int, scale f32) f32 {
	return f32(math.sin(f64(idx * seed + 17) * 0.13)) * scale
}

fn nc_ox_f32_to_f16(v f32) u16 {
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

fn nc_ox_f16_to_f32(h u16) f32 {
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

fn nc_ox_sigmoid(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn nc_ox_rel_l2_f16(got []u16, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(nc_ox_f16_to_f32(got[i]))
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'nc_ox ${label} non-finite f16 at idx=${i}: 0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn nc_ox_rel_l2_f32(got []f32, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'nc_ox ${label} non-finite f32 at idx=${i}: 0x${math.f32_bits(got[i]):08x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn nc_ox_poison_f16(d_buf voidptr, n int, canary_n int, canary_u16 u16, stream Stream) {
	mut buf := []u16{len: n + canary_n, init: u16(0x7e00)}
	for i in 0 .. canary_n {
		buf[n + i] = canary_u16
	}
	assert memcpy_async(d_buf, buf.data, u64(buf.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn nc_ox_check_canary_f16(got []u16, n int, canary_n int, canary_u16 u16, label string) {
	for i in 0 .. canary_n {
		assert got[n + i] == canary_u16, 'nc_ox ${label} f16 canary clobbered at +${i}'
	}
}

fn nc_ox_decode_mul1_f32(w u32) f32 {
	p := (w & 0xffff) * u32(0x83DCD12D)
	b0 := p & 0xff
	b1 := (p >> 8) & 0xff
	b2 := (p >> 16) & 0xff
	b3 := (p >> 24) & 0xff
	sum_u16 := u16(u32(0x6400) + b0 + b1 + b2 + b3)
	h := nc_ox_f16_to_f32(sum_u16)
	k_inv := nc_ox_f16_to_f32(u16(0x1eee))
	k_bias := nc_ox_f16_to_f32(u16(0xc931))
	return nc_ox_f16_to_f32(nc_ox_f32_to_f16(h * k_inv + k_bias))
}

fn nc_ox_funnelshift_r(lo u32, hi u32, shift int) u32 {
	s := shift & 31
	if s == 0 {
		return lo
	}
	return u32(((u64(hi) << 32) | u64(lo)) >> u32(s))
}

fn nc_ox_decode_mul24_f32(w u32) f32 {
	p := (w & 0xffff) * u32(0x00DCD12D)
	b := i32((p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff) + ((p >> 24) & 0xff))
	q := (b - 509) >> 2
	s_fix := f32(4.0 * 887.0 / 131072.0)
	return nc_ox_f16_to_f32(nc_ox_f32_to_f16(f32(q) * s_fix))
}

fn test_nemochonk_wide_res_ops_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	num_res := 4
	hidden := 256
	max_rows := 8
	canary_n := 32
	canary_u16 := u16(0x5a5a)
	eps := f32(1e-6)
	max_forget := f32(0.5)

	mut embed := []u16{len: max_rows * hidden}
	mut u_in := []u16{len: max_rows * hidden}
	mut norm_w := []u16{len: hidden}
	for r in 0 .. max_rows {
		for h in 0 .. hidden {
			embed[r * hidden + h] = nc_ox_f32_to_f16(f32(math.sin(f64((r + 1) * 19 + h * 7) * 0.03) * 0.8))
			u_in[r * hidden + h] = nc_ox_f32_to_f16(f32(math.cos(f64((r + 2) * 13 + h * 5) * 0.04) * 0.6))
		}
	}
	for h in 0 .. hidden {
		norm_w[h] = nc_ox_f32_to_f16(f32(0.85 + 0.3 * math.sin(f64(h) * 0.07)))
	}
	read_logit := [f32(-0.7), f32(0.2), f32(0.9), f32(-0.1)]
	write_logit := [f32(-0.4), f32(0.6), f32(-1.1), f32(0.3)]
	ret_logit := [f32(0.5), f32(-0.8), f32(1.2), f32(0.0)]

	d_embed := malloc_device(u64(embed.len) * 2) or { panic('malloc d_embed') }
	d_u := malloc_device(u64(u_in.len) * 2) or { panic('malloc d_u') }
	d_nw := malloc_device(u64(norm_w.len) * 2) or { panic('malloc d_nw') }
	d_rl := malloc_device(u64(read_logit.len) * 4) or { panic('malloc d_rl') }
	d_wl := malloc_device(u64(write_logit.len) * 4) or { panic('malloc d_wl') }
	d_ret := malloc_device(u64(ret_logit.len) * 4) or { panic('malloc d_ret') }
	d_state := malloc_device(u64(max_rows * num_res * hidden + canary_n) * 2) or { panic('malloc d_state') }
	d_out := malloc_device(u64(max_rows * hidden + canary_n) * 2) or { panic('malloc d_out') }
	defer {
		free_device(d_embed)
		free_device(d_u)
		free_device(d_nw)
		free_device(d_rl)
		free_device(d_wl)
		free_device(d_ret)
		free_device(d_state)
		free_device(d_out)
	}

	assert memcpy_async(d_embed, embed.data, u64(embed.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_u, u_in.data, u64(u_in.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_nw, norm_w.data, u64(norm_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_rl, read_logit.data, u64(read_logit.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wl, write_logit.data, u64(write_logit.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ret, ret_logit.data, u64(ret_logit.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	for rows in [1, 4, 8] {
		state_n := rows * num_res * hidden
		out_n := rows * hidden

		// 1. nc_wide_res_init_f16
		mut ref_init := []f32{len: state_n}
		for r in 0 .. rows {
			for s in 0 .. num_res {
				for h in 0 .. hidden {
					ref_init[(r * num_res + s) * hidden + h] = nc_ox_f16_to_f32(embed[r * hidden + h])
				}
			}
		}
		nc_ox_poison_f16(d_state, state_n, canary_n, canary_u16, stream)
		assert nc_wide_res_init_f16(d_embed, d_state, i32(rows), i32(num_res), i32(hidden), stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_init := []u16{len: state_n + canary_n}
		assert memcpy_sync(got_init.data, d_state, u64(got_init.len) * 2, cuda_memcpy_device_to_host) == 0
		nc_ox_check_canary_f16(got_init, state_n, canary_n, canary_u16, 'init_r${rows}')
		assert nc_ox_rel_l2_f16(got_init, ref_init, state_n, 'init_r${rows}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert nc_wide_res_init_f16(d_embed, d_state, i32(rows), i32(num_res), i32(hidden), stream) == 0
		mut gr1 := voidptr(unsafe { nil })
		mut ex1 := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr1, &ex1) == 0
		for rep in 0 .. 3 {
			nc_ox_poison_f16(d_state, state_n, canary_n, canary_u16, stream)
			assert graph_launch(ex1, stream) == 0
			assert stream_synchronize(stream) == 0
			mut rep_buf := []u16{len: state_n + canary_n}
			assert memcpy_sync(rep_buf.data, d_state, u64(rep_buf.len) * 2, cuda_memcpy_device_to_host) == 0
			nc_ox_check_canary_f16(rep_buf, state_n, canary_n, canary_u16, 'init_r${rows}_rep${rep}')
			for i in 0 .. state_n {
				assert rep_buf[i] == got_init[i], 'init graph drift r=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr1, ex1)

		// 2. nc_wide_res_write_f16 (in-place on state)
		mut ref_write := []f32{len: state_n}
		for r in 0 .. rows {
			for s in 0 .. num_res {
				w_s := 2.0 * nc_ox_sigmoid(f64(write_logit[s]))
				r_s := 1.0 - f64(max_forget) * nc_ox_sigmoid(-f64(ret_logit[s]))
				for h in 0 .. hidden {
					idx := (r * num_res + s) * hidden + h
					prev := f64(nc_ox_f16_to_f32(got_init[idx]))
					uv := f64(nc_ox_f16_to_f32(u_in[r * hidden + h]))
					ref_write[idx] = f32(r_s * prev + w_s * uv)
				}
			}
		}
		assert memcpy_async(d_state, got_init.data, u64(got_init.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert nc_wide_res_write_f16(d_state, d_u, unsafe { &f32(d_wl) }, unsafe { &f32(d_ret) }, max_forget, i32(rows), i32(num_res), i32(hidden), stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_write := []u16{len: state_n + canary_n}
		assert memcpy_sync(got_write.data, d_state, u64(got_write.len) * 2, cuda_memcpy_device_to_host) == 0
		nc_ox_check_canary_f16(got_write, state_n, canary_n, canary_u16, 'write_r${rows}')
		assert nc_ox_rel_l2_f16(got_write, ref_write, state_n, 'write_r${rows}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert nc_wide_res_write_f16(d_state, d_u, unsafe { &f32(d_wl) }, unsafe { &f32(d_ret) }, max_forget, i32(rows), i32(num_res), i32(hidden), stream) == 0
		mut gr2 := voidptr(unsafe { nil })
		mut ex2 := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr2, &ex2) == 0
		for rep in 0 .. 3 {
			assert memcpy_async(d_state, got_init.data, u64(got_init.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert graph_launch(ex2, stream) == 0
			assert stream_synchronize(stream) == 0
			mut rep_buf := []u16{len: state_n + canary_n}
			assert memcpy_sync(rep_buf.data, d_state, u64(rep_buf.len) * 2, cuda_memcpy_device_to_host) == 0
			nc_ox_check_canary_f16(rep_buf, state_n, canary_n, canary_u16, 'write_r${rows}_rep${rep}')
			for i in 0 .. state_n {
				assert rep_buf[i] == got_write[i], 'write graph drift r=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr2, ex2)

		// 3. nc_wide_res_read_rmsnorm_f16 (reads from got_write state)
		mut ref_read := []f32{len: out_n}
		for r in 0 .. rows {
			mut y_row := []f64{len: hidden}
			mut ss := f64(0.0)
			for h in 0 .. hidden {
				mut acc := f64(0.0)
				for s in 0 .. num_res {
					w_s := nc_ox_sigmoid(f64(read_logit[s]))
					acc += w_s * f64(nc_ox_f16_to_f32(got_write[(r * num_res + s) * hidden + h]))
				}
				y_row[h] = acc
				ss += acc * acc
			}
			inv_rms := 1.0 / math.sqrt(ss / f64(hidden) + f64(eps))
			for h in 0 .. hidden {
				ref_read[r * hidden + h] = f32(y_row[h] * inv_rms * f64(nc_ox_f16_to_f32(norm_w[h])))
			}
		}
		nc_ox_poison_f16(d_out, out_n, canary_n, canary_u16, stream)
		assert nc_wide_res_read_rmsnorm_f16(d_state, unsafe { &f32(d_rl) }, d_nw, d_out, i32(rows), i32(num_res), i32(hidden), eps, stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_read := []u16{len: out_n + canary_n}
		assert memcpy_sync(got_read.data, d_out, u64(got_read.len) * 2, cuda_memcpy_device_to_host) == 0
		nc_ox_check_canary_f16(got_read, out_n, canary_n, canary_u16, 'read_r${rows}')
		assert nc_ox_rel_l2_f16(got_read, ref_read, out_n, 'read_r${rows}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert nc_wide_res_read_rmsnorm_f16(d_state, unsafe { &f32(d_rl) }, d_nw, d_out, i32(rows), i32(num_res), i32(hidden), eps, stream) == 0
		mut gr3 := voidptr(unsafe { nil })
		mut ex3 := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr3, &ex3) == 0
		for rep in 0 .. 3 {
			nc_ox_poison_f16(d_out, out_n, canary_n, canary_u16, stream)
			assert graph_launch(ex3, stream) == 0
			assert stream_synchronize(stream) == 0
			mut rep_buf := []u16{len: out_n + canary_n}
			assert memcpy_sync(rep_buf.data, d_out, u64(rep_buf.len) * 2, cuda_memcpy_device_to_host) == 0
			nc_ox_check_canary_f16(rep_buf, out_n, canary_n, canary_u16, 'read_r${rows}_rep${rep}')
			for i in 0 .. out_n {
				assert rep_buf[i] == got_read[i], 'read graph drift r=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr3, ex3)
	}
}

fn test_nemochonk_act_router_layernorm_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	hidden := 256
	num_experts := 64
	top_k := 6
	max_rows := 8
	canary_n := 32
	canary_u16 := u16(0x5a5a)
	canary_i32 := i32(0x5a5a5a5a)
	canary_f32 := math.f32_from_bits(u32(0x3f812345))
	f32_qnan := math.f32_from_bits(u32(0x7fc00000))
	scale := f32(16.0)
	routed_scale := f32(2.5)
	eps := f32(1e-6)

	mut x_f16 := []u16{len: max_rows * hidden}
	mut gate_f16 := []u16{len: num_experts * hidden}
	mut biases := []f32{len: num_experts}
	mut ln_w := []u16{len: hidden}
	mut ln_b := []u16{len: hidden}
	for r in 0 .. max_rows {
		for h in 0 .. hidden {
			// Span negative, moderate positive, and large positive (>16) values for clamped squared relu.
			v := f32(math.sin(f64((r + 1) * 29 + h * 11) * 0.05) * 18.0)
			x_f16[r * hidden + h] = nc_ox_f32_to_f16(v)
		}
	}
	for e in 0 .. num_experts {
		sc := 0.01 + 0.03 * f64((e * 17) % 13) / 13.0
		for h in 0 .. hidden {
			gate_f16[e * hidden + h] = nc_ox_f32_to_f16(f32(math.cos(f64((e + 5) * 23 + h * 7) * 0.02) * sc))
		}
		// Non-trivial biases to verify bias affects selection only, not weights.
		biases[e] = f32(0.15 * math.sin(f64(e * 3 + 1)))
	}
	for h in 0 .. hidden {
		ln_w[h] = nc_ox_f32_to_f16(f32(0.9 + 0.2 * math.cos(f64(h) * 0.09)))
		ln_b[h] = nc_ox_f32_to_f16(f32(0.1 * math.sin(f64(h) * 0.13)))
	}

	d_x := malloc_device(u64(x_f16.len) * 2) or { panic('malloc d_x') }
	d_gate := malloc_device(u64(gate_f16.len) * 2) or { panic('malloc d_gate') }
	d_bias := malloc_device(u64(biases.len) * 4) or { panic('malloc d_bias') }
	d_ln_w := malloc_device(u64(ln_w.len) * 2) or { panic('malloc d_ln_w') }
	d_ln_b := malloc_device(u64(ln_b.len) * 2) or { panic('malloc d_ln_b') }
	d_out_f16 := malloc_device(u64(max_rows * hidden + canary_n) * 2) or { panic('malloc d_out_f16') }
	d_ids := malloc_device(u64(max_rows * top_k + canary_n) * 4) or { panic('malloc d_ids') }
	d_wts := malloc_device(u64(max_rows * top_k + canary_n) * 4) or { panic('malloc d_wts') }
	defer {
		free_device(d_x)
		free_device(d_gate)
		free_device(d_bias)
		free_device(d_ln_w)
		free_device(d_ln_b)
		free_device(d_out_f16)
		free_device(d_ids)
		free_device(d_wts)
	}

	assert memcpy_sync(d_x, x_f16.data, u64(x_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gate, gate_f16.data, u64(gate_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bias, biases.data, u64(biases.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ln_w, ln_w.data, u64(ln_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ln_b, ln_b.data, u64(ln_b.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4, 8] {
		numel := rows * hidden

		// 4. nc_clamped_squared_relu_f16
		mut ref_act := []f32{len: numel}
		for i in 0 .. numel {
			xv := f64(nc_ox_f16_to_f32(x_f16[i]))
			if xv <= 0.0 {
				ref_act[i] = 0.0
			} else {
				v := f64(scale) * math.tanh(xv / f64(scale))
				ref_act[i] = f32(v * v)
			}
		}
		nc_ox_poison_f16(d_out_f16, numel, canary_n, canary_u16, stream)
		assert nc_clamped_squared_relu_f16(d_x, d_out_f16, i64(numel), scale, stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_act := []u16{len: numel + canary_n}
		assert memcpy_sync(got_act.data, d_out_f16, u64(got_act.len) * 2, cuda_memcpy_device_to_host) == 0
		nc_ox_check_canary_f16(got_act, numel, canary_n, canary_u16, 'act_r${rows}')
		assert nc_ox_rel_l2_f16(got_act, ref_act, numel, 'act_r${rows}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert nc_clamped_squared_relu_f16(d_x, d_out_f16, i64(numel), scale, stream) == 0
		mut gr4 := voidptr(unsafe { nil })
		mut ex4 := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr4, &ex4) == 0
		for rep in 0 .. 3 {
			nc_ox_poison_f16(d_out_f16, numel, canary_n, canary_u16, stream)
			assert graph_launch(ex4, stream) == 0
			assert stream_synchronize(stream) == 0
			mut rep_buf := []u16{len: numel + canary_n}
			assert memcpy_sync(rep_buf.data, d_out_f16, u64(rep_buf.len) * 2, cuda_memcpy_device_to_host) == 0
			nc_ox_check_canary_f16(rep_buf, numel, canary_n, canary_u16, 'act_r${rows}_rep${rep}')
			for i in 0 .. numel {
				assert rep_buf[i] == got_act[i], 'act graph drift r=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr4, ex4)

		// 5. nc_router_norm_sigmoid_topk_f32
		rt_n := rows * top_k
		mut ref_ids := []i32{len: rt_n}
		mut ref_wts := []f32{len: rt_n}
		for r in 0 .. rows {
			mut p_arr := []f64{len: num_experts}
			mut k_arr := []f64{len: num_experts}
			mut used := []bool{len: num_experts}
			for e in 0 .. num_experts {
				mut acc := f64(0.0)
				for h in 0 .. hidden {
					acc += f64(nc_ox_f16_to_f32(x_f16[r * hidden + h])) * f64(nc_ox_f16_to_f32(gate_f16[e * hidden + h]))
				}
				p := nc_ox_sigmoid(acc)
				p_arr[e] = p
				k_arr[e] = p + f64(biases[e])
			}
			mut sum_p := f64(0.0)
			for k in 0 .. top_k {
				mut best_v := -1e30
				mut best_e := -1
				for e in 0 .. num_experts {
					if !used[e] && (best_e < 0 || k_arr[e] > best_v || (k_arr[e] == best_v && e < best_e)) {
						best_v = k_arr[e]
						best_e = e
					}
				}
				used[best_e] = true
				ref_ids[r * top_k + k] = i32(best_e)
				sum_p += p_arr[best_e]
			}
			for k in 0 .. top_k {
				eid := ref_ids[r * top_k + k]
				ref_wts[r * top_k + k] = f32((p_arr[eid] / (sum_p + 1e-20)) * f64(routed_scale))
			}
		}

		mut p_ids := []i32{len: rt_n + canary_n, init: i32(-999)}
		mut p_wts := []f32{len: rt_n + canary_n, init: f32_qnan}
		for i in 0 .. canary_n {
			p_ids[rt_n + i] = canary_i32
			p_wts[rt_n + i] = canary_f32
		}
		assert memcpy_sync(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device) == 0
		assert nc_router_norm_sigmoid_topk_f32(d_x, d_gate, unsafe { &f32(d_bias) }, unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(hidden), i32(num_experts), i32(top_k), routed_scale, stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_ids := []i32{len: rt_n + canary_n}
		mut got_wts := []f32{len: rt_n + canary_n}
		assert memcpy_sync(got_ids.data, d_ids, u64(got_ids.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(got_wts.data, d_wts, u64(got_wts.len) * 4, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert got_ids[rt_n + i] == canary_i32, 'router ids canary clobbered'
			assert math.f32_bits(got_wts[rt_n + i]) == math.f32_bits(canary_f32), 'router wts canary clobbered'
		}
		for i in 0 .. rt_n {
			assert got_ids[i] == ref_ids[i], 'router id mismatch r=${rows} i=${i}: got=${got_ids[i]} want=${ref_ids[i]}'
		}
		assert nc_ox_rel_l2_f32(got_wts, ref_wts, rt_n, 'router_r${rows}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert nc_router_norm_sigmoid_topk_f32(d_x, d_gate, unsafe { &f32(d_bias) }, unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(hidden), i32(num_experts), i32(top_k), routed_scale, stream) == 0
		mut gr5 := voidptr(unsafe { nil })
		mut ex5 := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr5, &ex5) == 0
		for rep in 0 .. 3 {
			assert memcpy_sync(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex5, stream) == 0
			assert stream_synchronize(stream) == 0
			mut r_ids := []i32{len: rt_n + canary_n}
			mut r_wts := []f32{len: rt_n + canary_n}
			assert memcpy_sync(r_ids.data, d_ids, u64(r_ids.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(r_wts.data, d_wts, u64(r_wts.len) * 4, cuda_memcpy_device_to_host) == 0
			for i in 0 .. canary_n {
				assert r_ids[rt_n + i] == canary_i32, 'router rep ids canary clobbered'
				assert math.f32_bits(r_wts[rt_n + i]) == math.f32_bits(canary_f32), 'router rep wts canary clobbered'
			}
			for i in 0 .. rt_n {
				assert r_ids[i] == got_ids[i], 'router graph id drift r=${rows} rep=${rep} i=${i}'
				assert math.f32_bits(r_wts[i]) == math.f32_bits(got_wts[i]), 'router graph wt drift r=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr5, ex5)

		// 6. nc_layernorm_bias_f16
		mut ref_ln := []f32{len: numel}
		for r in 0 .. rows {
			mut sum_x := f64(0.0)
			for h in 0 .. hidden {
				sum_x += f64(nc_ox_f16_to_f32(x_f16[r * hidden + h]))
			}
			mean := sum_x / f64(hidden)
			mut sum_sq := f64(0.0)
			for h in 0 .. hidden {
				d := f64(nc_ox_f16_to_f32(x_f16[r * hidden + h])) - mean
				sum_sq += d * d
			}
			inv_std := 1.0 / math.sqrt(sum_sq / f64(hidden) + f64(eps))
			for h in 0 .. hidden {
				y := (f64(nc_ox_f16_to_f32(x_f16[r * hidden + h])) - mean) * inv_std * f64(nc_ox_f16_to_f32(ln_w[h])) + f64(nc_ox_f16_to_f32(ln_b[h]))
				ref_ln[r * hidden + h] = f32(y)
			}
		}
		nc_ox_poison_f16(d_out_f16, numel, canary_n, canary_u16, stream)
		assert nc_layernorm_bias_f16(d_x, d_ln_w, d_ln_b, d_out_f16, i32(rows), i32(hidden), eps, stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_ln := []u16{len: numel + canary_n}
		assert memcpy_sync(got_ln.data, d_out_f16, u64(got_ln.len) * 2, cuda_memcpy_device_to_host) == 0
		nc_ox_check_canary_f16(got_ln, numel, canary_n, canary_u16, 'ln_r${rows}')
		assert nc_ox_rel_l2_f16(got_ln, ref_ln, numel, 'ln_r${rows}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert nc_layernorm_bias_f16(d_x, d_ln_w, d_ln_b, d_out_f16, i32(rows), i32(hidden), eps, stream) == 0
		mut gr6 := voidptr(unsafe { nil })
		mut ex6 := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr6, &ex6) == 0
		for rep in 0 .. 3 {
			nc_ox_poison_f16(d_out_f16, numel, canary_n, canary_u16, stream)
			assert graph_launch(ex6, stream) == 0
			assert stream_synchronize(stream) == 0
			mut rep_buf := []u16{len: numel + canary_n}
			assert memcpy_sync(rep_buf.data, d_out_f16, u64(rep_buf.len) * 2, cuda_memcpy_device_to_host) == 0
			nc_ox_check_canary_f16(rep_buf, numel, canary_n, canary_u16, 'ln_r${rows}_rep${rep}')
			for i in 0 .. numel {
				assert rep_buf[i] == got_ln[i], 'ln graph drift r=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr6, ex6)
	}
}

fn test_nemochonk_embed_lookup_int8_w32_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rows := 4
	hidden_dim := 128
	vocab_size := 64
	groups := hidden_dim / 32

	token_ids := [i32(0), i32(17), i32(-1), i32(vocab_size)]
	mut weight_i8 := []i8{len: vocab_size * hidden_dim}
	mut scales_f16 := []u16{len: vocab_size * groups}
	for v in 0 .. vocab_size {
		for d in 0 .. hidden_dim {
			weight_i8[v * hidden_dim + d] = i8(((v * 13 + d * 7) % 251) - 125)
		}
		for g in 0 .. groups {
			s := f32(0.005 + f64((v * 5 + g * 3) % 19) * 0.002)
			scales_f16[v * groups + g] = nc_ox_f32_to_f16(s)
		}
	}

	mut ref_out := []f32{len: rows * hidden_dim}
	for r in 0 .. rows {
		tid := int(token_ids[r])
		for d in 0 .. hidden_dim {
			if tid < 0 || tid >= vocab_size {
				ref_out[r * hidden_dim + d] = 0.0
			} else {
				w := f32(weight_i8[tid * hidden_dim + d])
				s := nc_ox_f16_to_f32(scales_f16[tid * groups + (d >> 5)])
				ref_out[r * hidden_dim + d] = w * s
			}
		}
	}

	canary_len := 16
	out_elems := rows * hidden_dim
	mut out_poison := []u16{len: out_elems + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		out_poison[out_elems + i] = u16(0x5a5a)
	}

	d_tok := malloc_device(u64(rows) * 4) or { panic(err) }
	defer { free_device(d_tok) }
	d_w := malloc_device(u64(weight_i8.len)) or { panic(err) }
	defer { free_device(d_w) }
	d_sc := malloc_device(u64(scales_f16.len) * 2) or { panic(err) }
	defer { free_device(d_sc) }
	d_out := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
	defer { free_device(d_out) }

	assert memcpy_sync(d_tok, token_ids.data, u64(rows) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, weight_i8.data, u64(weight_i8.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sc, scales_f16.data, u64(scales_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	rc := unsafe {
		nc_embed_lookup_int8_w32_f16(&i32(d_tok), &i8(d_w), d_sc, d_out, i32(rows),
			i32(hidden_dim), i32(vocab_size), stream)
	}
	assert rc == 0, 'nc_embed_lookup_int8_w32_f16 failed rc=${rc}'
	assert stream_synchronize(stream) == 0

	mut got_u16 := []u16{len: out_poison.len}
	assert memcpy_sync(got_u16.data, d_out, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_len {
		assert got_u16[out_elems + i] == u16(0x5a5a), 'embed canary corrupted at ${i}'
	}

	mut got_f32 := []f32{len: out_elems}
	for i in 0 .. out_elems {
		got_f32[i] = nc_ox_f16_to_f32(got_u16[i])
	}
	err_l2 := nc_ox_rel_l2_f32(got_f32, ref_out, out_elems, 'embed_i8_w32')
	assert err_l2 < 1e-3, 'embed_i8_w32 rel_l2=${err_l2}'
}

fn test_nemochonk_gemv_int8_w32_f16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rows := 3
	k_dim := 128
	n_dim := 19
	groups := k_dim / 32

	mut x_f16 := []u16{len: rows * k_dim}
	for r in 0 .. rows {
		for k in 0 .. k_dim {
			v := f32(math.sin(f64(r * 31 + k) * 0.13) * 0.5)
			x_f16[r * k_dim + k] = nc_ox_f32_to_f16(v)
		}
	}

	mut weight_i8 := []i8{len: n_dim * k_dim}
	mut scales_f16 := []u16{len: n_dim * groups}
	for n in 0 .. n_dim {
		for k in 0 .. k_dim {
			weight_i8[n * k_dim + k] = i8(((n * 29 + k * 11) % 241) - 120)
		}
		for g in 0 .. groups {
			s := f32(0.004 + f64((n * 7 + g * 5) % 17) * 0.0015)
			scales_f16[n * groups + g] = nc_ox_f32_to_f16(s)
		}
	}

	mut ref_y := []f32{len: rows * n_dim}
	for r in 0 .. rows {
		for n in 0 .. n_dim {
			mut acc := f32(0.0)
			for g in 0 .. groups {
				s := nc_ox_f16_to_f32(scales_f16[n * groups + g])
				for lane in 0 .. 32 {
					k := g * 32 + lane
					xv := nc_ox_f16_to_f32(x_f16[r * k_dim + k])
					wv := f32(weight_i8[n * k_dim + k])
					acc += xv * (wv * s)
				}
			}
			ref_y[r * n_dim + n] = acc
		}
	}

	canary_len := 16
	y_elems := rows * n_dim
	mut y_poison := []u16{len: y_elems + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		y_poison[y_elems + i] = u16(0x5a5a)
	}

	d_x := malloc_device(u64(x_f16.len) * 2) or { panic(err) }
	defer { free_device(d_x) }
	d_w := malloc_device(u64(weight_i8.len)) or { panic(err) }
	defer { free_device(d_w) }
	d_sc := malloc_device(u64(scales_f16.len) * 2) or { panic(err) }
	defer { free_device(d_sc) }
	d_y := malloc_device(u64(y_poison.len) * 2) or { panic(err) }
	defer { free_device(d_y) }

	assert memcpy_sync(d_x, x_f16.data, u64(x_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, weight_i8.data, u64(weight_i8.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sc, scales_f16.data, u64(scales_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_y, y_poison.data, u64(y_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	rc := unsafe {
		nc_gemv_int8_w32_f16(d_x, &i8(d_w), d_sc, d_y, i32(rows), i32(k_dim), i32(n_dim), stream)
	}
	assert rc == 0, 'nc_gemv_int8_w32_f16 failed rc=${rc}'
	assert stream_synchronize(stream) == 0

	mut got_u16 := []u16{len: y_poison.len}
	assert memcpy_sync(got_u16.data, d_y, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_len {
		assert got_u16[y_elems + i] == u16(0x5a5a), 'gemv canary corrupted at ${i}'
	}

	mut got_f32 := []f32{len: y_elems}
	for i in 0 .. y_elems {
		got_f32[i] = nc_ox_f16_to_f32(got_u16[i])
	}
	err_l2 := nc_ox_rel_l2_f32(got_f32, ref_y, y_elems, 'gemv_i8_w32')
	assert err_l2 < 5e-3, 'gemv_i8_w32 rel_l2=${err_l2}'
}

fn test_nemochonk_exl3_half_bpw_3p5_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rows := 2
	k_dim := 128
	n_dim := 128
	ktiles := k_dim >> 4
	ntiles := n_dim >> 4
	ka := 3
	bits2 := 2 * ka + 1 // 7 (3.5 bpw, shape[2] == 56 uint16 == 28 uint32)
	words := 4 * bits2 // 28
	gspan := 18 + 3 * ka // 27

	mut trellis := []u32{len: ktiles * ntiles * words}
	mut rng := u32(0x35b01234)
	for i in 0 .. trellis.len {
		rng = rng * u32(1664525) + u32(1013904223)
		trellis[i] = rng
	}

	mut w_ref := []f32{len: k_dim * n_dim}
	for kt in 0 .. ktiles {
		for nt in 0 .. ntiles {
			tile_off := (kt * ntiles + nt) * words
			for lane in 0 .. 32 {
				t_offset := lane << 3
				e7 := ((t_offset >> 1) + 4) * bits2 + 128 * bits2
				e3 := e7 - 2 * bits2

				hi7 := (e7 - 1) >> 5
				lo7 := (e7 - gspan) >> 5
				s7 := (-e7) & 31
				t7 := nc_ox_funnelshift_r(trellis[tile_off + hi7 % words], trellis[tile_off + lo7 % words], s7)
				w7 := t7 & 0xffff
				w6 := (t7 >> (ka + 1)) & 0xffff
				w5 := (t7 >> (2 * ka + 1)) & 0xffff
				w4 := (t7 >> (3 * ka + 2)) & 0xffff

				hi3 := (e3 - 1) >> 5
				lo3 := (e3 - gspan) >> 5
				s3 := (-e3) & 31
				t3 := nc_ox_funnelshift_r(trellis[tile_off + hi3 % words], trellis[tile_off + lo3 % words], s3)
				w3 := t3 & 0xffff
				w2 := (t3 >> (ka + 1)) & 0xffff
				w1 := (t3 >> (2 * ka + 1)) & 0xffff
				w0 := (t3 >> (3 * ka + 2)) & 0xffff

				dn0 := lane >> 2
				dn1 := dn0 + 8
				kl := lane & 3
				base_k := kt * 16
				base_n := nt * 16

				w_ref[(base_k + 2 * kl) * n_dim + base_n + dn0] = nc_ox_decode_mul1_f32(w0)
				w_ref[(base_k + 2 * kl + 1) * n_dim + base_n + dn0] = nc_ox_decode_mul1_f32(w1)
				w_ref[(base_k + 2 * kl + 8) * n_dim + base_n + dn0] = nc_ox_decode_mul1_f32(w2)
				w_ref[(base_k + 2 * kl + 9) * n_dim + base_n + dn0] = nc_ox_decode_mul1_f32(w3)
				w_ref[(base_k + 2 * kl) * n_dim + base_n + dn1] = nc_ox_decode_mul1_f32(w4)
				w_ref[(base_k + 2 * kl + 1) * n_dim + base_n + dn1] = nc_ox_decode_mul1_f32(w5)
				w_ref[(base_k + 2 * kl + 8) * n_dim + base_n + dn1] = nc_ox_decode_mul1_f32(w6)
				w_ref[(base_k + 2 * kl + 9) * n_dim + base_n + dn1] = nc_ox_decode_mul1_f32(w7)
			}
		}
	}

	mut x_u16 := []u16{len: rows * k_dim}
	mut x_f32 := []f32{len: rows * k_dim}
	for i in 0 .. rows * k_dim {
		v := nc_ox_det_f32(i, 71, 0.4)
		h := nc_ox_f32_to_f16(v)
		x_u16[i] = h
		x_f32[i] = nc_ox_f16_to_f32(h)
	}

	mut y_ref := []f32{len: rows * n_dim}
	for r in 0 .. rows {
		for n in 0 .. n_dim {
			mut acc := f32(0.0)
			for k in 0 .. k_dim {
				acc += x_f32[r * k_dim + k] * w_ref[k * n_dim + n]
			}
			y_ref[r * n_dim + n] = acc
		}
	}

	canary_len := 16
	mut y_poison := []u16{len: rows * n_dim + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		y_poison[rows * n_dim + i] = u16(0x5a5a)
	}

	d_x := malloc_device(u64(x_u16.len) * 2) or { panic(err) }
	defer { free_device(d_x) }
	d_trellis := malloc_device(u64(trellis.len) * 4) or { panic(err) }
	defer { free_device(d_trellis) }
	d_y := malloc_device(u64(y_poison.len) * 2) or { panic(err) }
	defer { free_device(d_y) }
	assert memcpy_sync(d_x, x_u16.data, u64(x_u16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis, trellis.data, u64(trellis.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_y, y_poison.data, u64(y_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	// Invalid codebook for half-bpw must return error
	rc_bad := gemv_exl3_had(d_x, d_trellis, unsafe { nil }, unsafe { nil }, unsafe { nil },
		d_y, i32(rows), i32(k_dim), i32(n_dim), i32(107), i32(0), stream)
	assert rc_bad != 0, '3.5 bpw with cb=0 must fail'

	rc := gemv_exl3_had(d_x, d_trellis, unsafe { nil }, unsafe { nil }, unsafe { nil },
		d_y, i32(rows), i32(k_dim), i32(n_dim), i32(107), i32(2), stream)
	assert rc == 0, 'gemv_exl3_had 3.5 bpw failed rc=${rc}'
	assert stream_synchronize(stream) == 0

	mut got_u16 := []u16{len: y_poison.len}
	assert memcpy_sync(got_u16.data, d_y, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_len {
		assert got_u16[rows * n_dim + i] == u16(0x5a5a), '3.5 bpw canary corrupted at ${i}'
	}
	mut got_f32 := []f32{len: rows * n_dim}
	for i in 0 .. rows * n_dim {
		got_f32[i] = nc_ox_f16_to_f32(got_u16[i])
	}
	err_l2 := nc_ox_rel_l2_f32(got_f32, y_ref, rows * n_dim, 'exl3_3p5_bpw')
	assert err_l2 < 5e-3, 'exl3 3.5 bpw rel_l2=${err_l2}'
}

fn test_nemochonk_exl3_mul24_wmma_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	for rows in [1, 6] {
		k_dim := 128
		n_dim := 128
		ktiles := k_dim >> 4
		ntiles := n_dim >> 4

		mut x_u16 := []u16{len: rows * k_dim}
		mut x_f32 := []f32{len: rows * k_dim}
		for i in 0 .. rows * k_dim {
			v := f32(math.sin(f64(i * 19 + 5) * 0.11) * 0.4)
			h := nc_ox_f32_to_f16(v)
			x_u16[i] = h
			x_f32[i] = nc_ox_f16_to_f32(h)
		}

		canary_len := 16
		mut y_poison := []u16{len: rows * n_dim + canary_len, init: u16(0x7e00)}
		for i in 0 .. canary_len {
			y_poison[rows * n_dim + i] = u16(0x5a5a)
		}

		d_x := malloc_device(u64(x_u16.len) * 2) or { panic(err) }
		defer { free_device(d_x) }
		d_y := malloc_device(u64(y_poison.len) * 2) or { panic(err) }
		defer { free_device(d_y) }
		assert memcpy_sync(d_x, x_u16.data, u64(x_u16.len) * 2, cuda_memcpy_host_to_device) == 0
		stream := Stream(unsafe { nil })

		// Case A: integer bpw = 6, codebook_id = 5 (mul24 + WMMA 16x16)
		{
			bits := 6
			tile_u32 := bits * 8
			mut trellis := []u32{len: ktiles * ntiles * tile_u32}
			mut rng := u32(0x6b051234)
			for i in 0 .. trellis.len {
				rng = rng * u32(1664525) + u32(1013904223)
				trellis[i] = rng
			}

			mut w_ref := []f32{len: k_dim * n_dim}
			for kt in 0 .. ktiles {
				for nt in 0 .. ntiles {
					tile_off := (kt * ntiles + nt) * tile_u32
					base_k := kt * 16
					base_n := nt * 16
					for lane in 0 .. 32 {
						r_base := 8 * (lane >> 4)
						col := lane & 15
						for j in 0 .. 8 {
							t_idx := (lane << 3) + j
							b1 := (t_idx + 257) * bits
							b0 := b1 - 16
							i0 := b0 >> 5
							i1 := (b1 - 1) >> 5
							s0 := ((i1 + 1) << 5) - b1
							a := trellis[tile_off + i0 % tile_u32]
							b := trellis[tile_off + i1 % tile_u32]
							w_val := u32((((u64(a) << 32) | u64(b)) >> u64(s0)) & 0xffff)
							w_ref[(base_k + r_base + j) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w_val)
						}
					}
				}
			}

			mut y_ref := []f32{len: rows * n_dim}
			for r in 0 .. rows {
				for n in 0 .. n_dim {
					mut acc := f32(0.0)
					for k in 0 .. k_dim {
						acc += x_f32[r * k_dim + k] * w_ref[k * n_dim + n]
					}
					y_ref[r * n_dim + n] = acc
				}
			}

			d_trellis := malloc_device(u64(trellis.len) * 4) or { panic(err) }
			defer { free_device(d_trellis) }
			assert memcpy_sync(d_trellis, trellis.data, u64(trellis.len) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_y, y_poison.data, u64(y_poison.len) * 2, cuda_memcpy_host_to_device) == 0

			rc := gemv_exl3_had(d_x, d_trellis, unsafe { nil }, unsafe { nil }, unsafe { nil },
				d_y, i32(rows), i32(k_dim), i32(n_dim), i32(bits), i32(5), stream)
			assert rc == 0, 'gemv_exl3_had mul24 6bpw rows=${rows} failed rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut got_u16 := []u16{len: y_poison.len}
			assert memcpy_sync(got_u16.data, d_y, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
			for i in 0 .. canary_len {
				assert got_u16[rows * n_dim + i] == u16(0x5a5a), 'mul24 6bpw rows=${rows} canary corrupted at ${i}'
			}
			mut got_f32 := []f32{len: rows * n_dim}
			for i in 0 .. rows * n_dim {
				got_f32[i] = nc_ox_f16_to_f32(got_u16[i])
			}
			err_l2 := nc_ox_rel_l2_f32(got_f32, y_ref, rows * n_dim, 'exl3_mul24_6bpw_r${rows}')
			assert err_l2 < 5e-3, 'exl3 mul24 6bpw rows=${rows} rel_l2=${err_l2}'
		}

		// Case B: half-integer bpw = 107 (3.5 bpw), codebook_id = 5 (mul24 + WMMA 16x16)
		{
			ka := 3
			bits2 := 2 * ka + 1
			words := 4 * bits2
			gspan := 18 + 3 * ka
			mut trellis := []u32{len: ktiles * ntiles * words}
			mut rng := u32(0x35c51234)
			for i in 0 .. trellis.len {
				rng = rng * u32(1664525) + u32(1013904223)
				trellis[i] = rng
			}

			mut w_ref := []f32{len: k_dim * n_dim}
			for kt in 0 .. ktiles {
				for nt in 0 .. ntiles {
					tile_off := (kt * ntiles + nt) * words
					base_k := kt * 16
					base_n := nt * 16
					for lane in 0 .. 32 {
						t_offset := lane << 3
						e7 := ((t_offset >> 1) + 4) * bits2 + 128 * bits2
						e3 := e7 - 2 * bits2

						hi7 := (e7 - 1) >> 5
						lo7 := (e7 - gspan) >> 5
						s7 := (-e7) & 31
						t7 := nc_ox_funnelshift_r(trellis[tile_off + hi7 % words], trellis[tile_off + lo7 % words],
							s7)
						w7 := t7 & 0xffff
						w6 := (t7 >> (ka + 1)) & 0xffff
						w5 := (t7 >> (2 * ka + 1)) & 0xffff
						w4 := (t7 >> (3 * ka + 2)) & 0xffff

						hi3 := (e3 - 1) >> 5
						lo3 := (e3 - gspan) >> 5
						s3 := (-e3) & 31
						t3 := nc_ox_funnelshift_r(trellis[tile_off + hi3 % words], trellis[tile_off + lo3 % words],
							s3)
						w3 := t3 & 0xffff
						w2 := (t3 >> (ka + 1)) & 0xffff
						w1 := (t3 >> (2 * ka + 1)) & 0xffff
						w0 := (t3 >> (3 * ka + 2)) & 0xffff

						r_base := 8 * (lane >> 4)
						col := lane & 15
						w_ref[(base_k + r_base + 0) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w0)
						w_ref[(base_k + r_base + 1) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w1)
						w_ref[(base_k + r_base + 2) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w2)
						w_ref[(base_k + r_base + 3) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w3)
						w_ref[(base_k + r_base + 4) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w4)
						w_ref[(base_k + r_base + 5) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w5)
						w_ref[(base_k + r_base + 6) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w6)
						w_ref[(base_k + r_base + 7) * n_dim + base_n + col] = nc_ox_decode_mul24_f32(w7)
					}
				}
			}

			mut y_ref := []f32{len: rows * n_dim}
			for r in 0 .. rows {
				for n in 0 .. n_dim {
					mut acc := f32(0.0)
					for k in 0 .. k_dim {
						acc += x_f32[r * k_dim + k] * w_ref[k * n_dim + n]
					}
					y_ref[r * n_dim + n] = acc
				}
			}

			d_trellis := malloc_device(u64(trellis.len) * 4) or { panic(err) }
			defer { free_device(d_trellis) }
			assert memcpy_sync(d_trellis, trellis.data, u64(trellis.len) * 4, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_y, y_poison.data, u64(y_poison.len) * 2, cuda_memcpy_host_to_device) == 0

			rc := gemv_exl3_had(d_x, d_trellis, unsafe { nil }, unsafe { nil }, unsafe { nil },
				d_y, i32(rows), i32(k_dim), i32(n_dim), i32(107), i32(5), stream)
			assert rc == 0, 'gemv_exl3_had mul24 3.5bpw rows=${rows} failed rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut got_u16 := []u16{len: y_poison.len}
			assert memcpy_sync(got_u16.data, d_y, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
			for i in 0 .. canary_len {
				assert got_u16[rows * n_dim + i] == u16(0x5a5a), 'mul24 3.5bpw rows=${rows} canary corrupted at ${i}'
			}
			mut got_f32 := []f32{len: rows * n_dim}
			for i in 0 .. rows * n_dim {
				got_f32[i] = nc_ox_f16_to_f32(got_u16[i])
			}
			err_l2 := nc_ox_rel_l2_f32(got_f32, y_ref, rows * n_dim, 'exl3_mul24_3p5bpw_r${rows}')
			assert err_l2 < 5e-3, 'exl3 mul24 3.5bpw rows=${rows} rel_l2=${err_l2}'
		}
	}
}
