// NemoChonk MoE mul24, EXL3 mul24 decode, wide-residual raw/rmsnorm/real-dim
// FP64 parity, and 4b/6b GEMV prewarm/fused/lm-head GPU verification suite.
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

fn nc_ox_decode_mul24_f32(w u32) f32 {
	p := (w & 0xffff) * u32(0x00DCD12D)
	b := i32((p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff) + ((p >> 24) & 0xff))
	q := (b - 509) >> 2
	s_fix := f32(4.0 * 887.0 / 131072.0)
	return nc_ox_f16_to_f32(nc_ox_f32_to_f16(f32(q) * s_fix))
}

fn nc_ox_had128_cpu(mut v []f32, offset int) {
	mut h := 1
	for h < 128 {
		mut i := 0
		for i < 128 {
			for j in i .. i + h {
				x := v[offset + j]
				y := v[offset + j + h]
				v[offset + j] = x + y
				v[offset + j + h] = x - y
			}
			i += h * 2
		}
		h <<= 1
	}
	inv_sqrt128 := f32(0.08838834764831843)
	for i in 0 .. 128 {
		v[offset + i] *= inv_sqrt128
	}
}

fn nc_ox_wide_res_read_rmsnorm_cpu_fp64(
	state_h []u16,
	read_logits []f32,
	norm_w_h []u16,
	use_norm bool,
	rows int,
	num_res int,
	hidden int,
	eps f32,
) []f32 {
	mut out := []f32{len: rows * hidden}
	mut ws := []f64{len: num_res}
	for s in 0 .. num_res {
		ws[s] = nc_ox_sigmoid(f64(read_logits[s]))
	}
	for r in 0 .. rows {
		mut sum_sq := f64(0.0)
		mut y := []f64{len: hidden}
		for h in 0 .. hidden {
			mut acc := f64(0.0)
			for s in 0 .. num_res {
				sv := f64(nc_ox_f16_to_f32(state_h[(r * num_res + s) * hidden + h]))
				acc += ws[s] * sv
			}
			y[h] = acc
			sum_sq += acc * acc
		}
		if use_norm {
			inv_rms := 1.0 / math.sqrt(sum_sq / f64(hidden) + f64(eps))
			for h in 0 .. hidden {
				nw := f64(nc_ox_f16_to_f32(norm_w_h[h]))
				out[r * hidden + h] = f32(y[h] * inv_rms * nw)
			}
		} else {
			for h in 0 .. hidden {
				out[r * hidden + h] = f32(y[h])
			}
		}
	}
	return out
}

fn test_nemochonk_moe_mul24_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	num_experts := 3
	top_k := 2
	latent_dim := 128
	moe_inter := 128
	clamp_scale := f32(10.0)
	canary_len := 16
	stream := Stream(unsafe { nil })

	// Build 3 experts: w1 (3.0 bpw, 24 u32/tile) and w2 (3.5 bpw, 28 u32/tile)
	w1_ktiles := latent_dim >> 4
	w1_ntiles := moe_inter >> 4
	w2_ktiles := moe_inter >> 4
	w2_ntiles := latent_dim >> 4

	mut w1_refs := [][]f32{len: num_experts}
	mut w2_refs := [][]f32{len: num_experts}
	mut w1_suh_f32 := [][]f32{len: num_experts}
	mut w1_svh_f32 := [][]f32{len: num_experts}
	mut w2_suh_f32 := [][]f32{len: num_experts}
	mut w2_svh_f32 := [][]f32{len: num_experts}

	mut h_w1_t_ptrs := []voidptr{len: num_experts, init: unsafe { nil }}
	mut h_w1_su_ptrs := []voidptr{len: num_experts, init: unsafe { nil }}
	mut h_w1_sv_ptrs := []voidptr{len: num_experts, init: unsafe { nil }}
	mut h_w2_t_ptrs := []voidptr{len: num_experts, init: unsafe { nil }}
	mut h_w2_su_ptrs := []voidptr{len: num_experts, init: unsafe { nil }}
	mut h_w2_sv_ptrs := []voidptr{len: num_experts, init: unsafe { nil }}

	mut rng := u32(0x13572468)
	for e in 0 .. num_experts {
		// w1 trellis (3.0 bpw)
		mut t1 := []u32{len: w1_ktiles * w1_ntiles * 24}
		for i in 0 .. t1.len {
			rng = rng * u32(1664525) + u32(1013904223)
			t1[i] = rng
		}
		mut w1_ref := []f32{len: latent_dim * moe_inter}
		for kt in 0 .. w1_ktiles {
			for nt in 0 .. w1_ntiles {
				tile_off := (kt * w1_ntiles + nt) * 24
				for lane in 0 .. 32 {
					r_base := 8 * (lane >> 4)
					col := lane & 15
					for j in 0 .. 8 {
						t_idx := (lane << 3) + j
						b1 := (t_idx + 257) * 3
						b0 := b1 - 16
						i0 := b0 >> 5
						i1 := (b1 - 1) >> 5
						s0 := ((i1 + 1) << 5) - b1
						a := t1[tile_off + i0 % 24]
						b := t1[tile_off + i1 % 24]
						w_val := u32((((u64(a) << 32) | u64(b)) >> u64(s0)) & 0xffff)
						w1_ref[(kt * 16 + r_base + j) * moe_inter + nt * 16 + col] = nc_ox_decode_mul24_f32(w_val)
					}
				}
			}
		}
		w1_refs[e] = w1_ref

		// w2 trellis (3.5 bpw, KA=3, 28 u32/tile)
		mut t2 := []u32{len: w2_ktiles * w2_ntiles * 28}
		for i in 0 .. t2.len {
			rng = rng * u32(1664525) + u32(1013904223)
			t2[i] = rng
		}
		mut w2_ref := []f32{len: moe_inter * latent_dim}
		for kt in 0 .. w2_ktiles {
			for nt in 0 .. w2_ntiles {
				tile_off := (kt * w2_ntiles + nt) * 28
				for lane in 0 .. 32 {
					r_base := 8 * (lane >> 4)
					col := lane & 15
					t_off := lane << 3
					e7 := ((t_off >> 1) + 4) * 7 + 128 * 7
					e3 := e7 - 14
					hi7 := (e7 - 1) >> 5
					lo7 := (e7 - 27) >> 5
					s7 := (-e7) & 31
					v7 := u32((((u64(t2[tile_off + lo7 % 28]) << 32) | u64(t2[tile_off + hi7 % 28])) >> u64(s7)) & 0xffffffff)
					hi3 := (e3 - 1) >> 5
					lo3 := (e3 - 27) >> 5
					s3 := (-e3) & 31
					v3 := u32((((u64(t2[tile_off + lo3 % 28]) << 32) | u64(t2[tile_off + hi3 % 28])) >> u64(s3)) & 0xffffffff)
					w2_ref[(kt * 16 + r_base + 0) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32((v3 >> 11) & 0xffff)
					w2_ref[(kt * 16 + r_base + 1) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32((v3 >> 7) & 0xffff)
					w2_ref[(kt * 16 + r_base + 2) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32((v3 >> 4) & 0xffff)
					w2_ref[(kt * 16 + r_base + 3) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32(v3 & 0xffff)
					w2_ref[(kt * 16 + r_base + 4) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32((v7 >> 11) & 0xffff)
					w2_ref[(kt * 16 + r_base + 5) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32((v7 >> 7) & 0xffff)
					w2_ref[(kt * 16 + r_base + 6) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32((v7 >> 4) & 0xffff)
					w2_ref[(kt * 16 + r_base + 7) * latent_dim + nt * 16 + col] = nc_ox_decode_mul24_f32(v7 & 0xffff)
				}
			}
		}
		w2_refs[e] = w2_ref

		mut su1_u16 := []u16{len: latent_dim}
		mut sv1_u16 := []u16{len: moe_inter}
		mut su2_u16 := []u16{len: moe_inter}
		mut sv2_u16 := []u16{len: latent_dim}
		mut su1_f := []f32{len: latent_dim}
		mut sv1_f := []f32{len: moe_inter}
		mut su2_f := []f32{len: moe_inter}
		mut sv2_f := []f32{len: latent_dim}
		for i in 0 .. latent_dim {
			s1 := if ((i + e) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
			s2 := if ((i + e * 3) & 2) == 0 { f32(1.0) } else { f32(-1.0) }
			su1_f[i] = s1
			sv2_f[i] = s2
			su1_u16[i] = nc_ox_f32_to_f16(s1)
			sv2_u16[i] = nc_ox_f32_to_f16(s2)
		}
		for i in 0 .. moe_inter {
			s1 := if ((i + e * 2) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
			s2 := if ((i + e) & 2) == 0 { f32(1.0) } else { f32(-1.0) }
			sv1_f[i] = s1
			su2_f[i] = s2
			sv1_u16[i] = nc_ox_f32_to_f16(s1)
			su2_u16[i] = nc_ox_f32_to_f16(s2)
		}
		w1_suh_f32[e] = su1_f
		w1_svh_f32[e] = sv1_f
		w2_suh_f32[e] = su2_f
		w2_svh_f32[e] = sv2_f

		d_t1 := malloc_device(u64(t1.len) * 4) or { panic(err) }
		d_su1 := malloc_device(u64(su1_u16.len) * 2) or { panic(err) }
		d_sv1 := malloc_device(u64(sv1_u16.len) * 2) or { panic(err) }
		d_t2 := malloc_device(u64(t2.len) * 4) or { panic(err) }
		d_su2 := malloc_device(u64(su2_u16.len) * 2) or { panic(err) }
		d_sv2 := malloc_device(u64(sv2_u16.len) * 2) or { panic(err) }
		assert memcpy_sync(d_t1, t1.data, u64(t1.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_su1, su1_u16.data, u64(su1_u16.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sv1, sv1_u16.data, u64(sv1_u16.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_t2, t2.data, u64(t2.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_su2, su2_u16.data, u64(su2_u16.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sv2, sv2_u16.data, u64(sv2_u16.len) * 2, cuda_memcpy_host_to_device) == 0
		h_w1_t_ptrs[e] = d_t1
		h_w1_su_ptrs[e] = d_su1
		h_w1_sv_ptrs[e] = d_sv1
		h_w2_t_ptrs[e] = d_t2
		h_w2_su_ptrs[e] = d_su2
		h_w2_sv_ptrs[e] = d_sv2
	}
	defer {
		for e in 0 .. num_experts {
			free_device(h_w1_t_ptrs[e])
			free_device(h_w1_su_ptrs[e])
			free_device(h_w1_sv_ptrs[e])
			free_device(h_w2_t_ptrs[e])
			free_device(h_w2_su_ptrs[e])
			free_device(h_w2_sv_ptrs[e])
		}
	}

	d_w1_t_tbl := unsafe { &voidptr(malloc_device(u64(num_experts) * 8) or { panic(err) }) }
	d_w1_su_tbl := unsafe { &voidptr(malloc_device(u64(num_experts) * 8) or { panic(err) }) }
	d_w1_sv_tbl := unsafe { &voidptr(malloc_device(u64(num_experts) * 8) or { panic(err) }) }
	d_w2_t_tbl := unsafe { &voidptr(malloc_device(u64(num_experts) * 8) or { panic(err) }) }
	d_w2_su_tbl := unsafe { &voidptr(malloc_device(u64(num_experts) * 8) or { panic(err) }) }
	d_w2_sv_tbl := unsafe { &voidptr(malloc_device(u64(num_experts) * 8) or { panic(err) }) }
	defer {
		free_device(voidptr(d_w1_t_tbl))
		free_device(voidptr(d_w1_su_tbl))
		free_device(voidptr(d_w1_sv_tbl))
		free_device(voidptr(d_w2_t_tbl))
		free_device(voidptr(d_w2_su_tbl))
		free_device(voidptr(d_w2_sv_tbl))
	}
	assert memcpy_sync(voidptr(d_w1_t_tbl), h_w1_t_ptrs.data, u64(num_experts) * 8, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_su_tbl), h_w1_su_ptrs.data, u64(num_experts) * 8, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_sv_tbl), h_w1_sv_ptrs.data, u64(num_experts) * 8, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_t_tbl), h_w2_t_ptrs.data, u64(num_experts) * 8, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_su_tbl), h_w2_su_ptrs.data, u64(num_experts) * 8, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_sv_tbl), h_w2_sv_ptrs.data, u64(num_experts) * 8, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4] {
		mut x_u16 := []u16{len: rows * latent_dim}
		mut x_f32 := []f32{len: rows * latent_dim}
		for i in 0 .. x_u16.len {
			v := f32((i * 17 + 5) % 29 - 14) * f32(0.08)
			x_u16[i] = nc_ox_f32_to_f16(v)
			x_f32[i] = nc_ox_f16_to_f32(x_u16[i])
		}
		mut h_ids := []i32{len: rows * top_k}
		mut h_weights := []f32{len: rows * top_k}
		for r in 0 .. rows {
			h_ids[r * top_k + 0] = i32(r % num_experts)
			h_ids[r * top_k + 1] = i32((r + 1) % num_experts)
			h_weights[r * top_k + 0] = f32(0.65)
			h_weights[r * top_k + 1] = f32(0.35)
		}

		// CPU reference for w1_act and w2_accum
		mut act_ref := []f32{len: rows * top_k * moe_inter}
		mut sum_ref := []f32{len: rows * latent_dim}
		for r in 0 .. rows {
			for k in 0 .. top_k {
				rk := r * top_k + k
				eid := int(h_ids[rk])
				mut xh := []f32{len: latent_dim}
				for d in 0 .. latent_dim {
					xh[d] = x_f32[r * latent_dim + d] * w1_suh_f32[eid][d]
				}
				nc_ox_had128_cpu(mut xh, 0)
				mut y1 := []f32{len: moe_inter}
				for n in 0 .. moe_inter {
					mut acc := f32(0.0)
					for d in 0 .. latent_dim {
						acc += xh[d] * w1_refs[eid][d * moe_inter + n]
					}
					y1[n] = acc
				}
				nc_ox_had128_cpu(mut y1, 0)
				mut act_f16 := []f32{len: moe_inter}
				for n in 0 .. moe_inter {
					yv := y1[n] * w1_svh_f32[eid][n]
					mut av := f32(0.0)
					if yv > 0.0 {
						t := clamp_scale * f32(math.tanh(f64(yv / clamp_scale)))
						av = t * t
					}
					act_ref[rk * moe_inter + n] = av
					act_f16[n] = nc_ox_f16_to_f32(nc_ox_f32_to_f16(av))
				}
				// w2
				mut ah := []f32{len: moe_inter}
				for d in 0 .. moe_inter {
					ah[d] = act_f16[d] * w2_suh_f32[eid][d]
				}
				nc_ox_had128_cpu(mut ah, 0)
				mut y2 := []f32{len: latent_dim}
				for n in 0 .. latent_dim {
					mut acc := f32(0.0)
					for d in 0 .. moe_inter {
						acc += ah[d] * w2_refs[eid][d * latent_dim + n]
					}
					y2[n] = acc
				}
				nc_ox_had128_cpu(mut y2, 0)
				for n in 0 .. latent_dim {
					sum_ref[r * latent_dim + n] += y2[n] * w2_svh_f32[eid][n] * h_weights[rk]
				}
			}
		}

		mut act_poison := []u16{len: rows * top_k * moe_inter + canary_len, init: u16(0x7e00)}
		mut sum_poison := []u16{len: rows * latent_dim + canary_len, init: u16(0x7e00)}
		for i in 0 .. canary_len {
			act_poison[rows * top_k * moe_inter + i] = u16(0x5a5a)
			sum_poison[rows * latent_dim + i] = u16(0x5a5a)
		}

		d_x := malloc_device(u64(x_u16.len) * 2) or { panic(err) }
		d_ids := unsafe { &i32(malloc_device(u64(h_ids.len) * 4) or { panic(err) }) }
		d_weights := unsafe { &f32(malloc_device(u64(h_weights.len) * 4) or { panic(err) }) }
		d_act := malloc_device(u64(act_poison.len) * 2) or { panic(err) }
		d_sum := malloc_device(u64(sum_poison.len) * 2) or { panic(err) }
		defer {
			free_device(d_x)
			free_device(voidptr(d_ids))
			free_device(voidptr(d_weights))
			free_device(d_act)
			free_device(d_sum)
		}
		assert memcpy_sync(d_x, x_u16.data, u64(x_u16.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(voidptr(d_ids), h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(voidptr(d_weights), h_weights.data, u64(h_weights.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_act, act_poison.data, u64(act_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sum, sum_poison.data, u64(sum_poison.len) * 2, cuda_memcpy_host_to_device) == 0

		rc1 := nc_moe_mul24_w1_act_f16(d_x, d_ids, d_w1_t_tbl, d_w1_su_tbl, d_w1_sv_tbl, d_act,
			i32(rows), i32(top_k), i32(num_experts), i32(latent_dim), i32(moe_inter), clamp_scale,
			stream)
		assert rc1 == 0, 'nc_moe_mul24_w1_act_f16 rows=${rows} failed rc=${rc1}'

		rc2 := nc_moe_mul24_w2_accum_f16(d_act, d_ids, d_weights, d_w2_t_tbl, d_w2_su_tbl,
			d_w2_sv_tbl, d_sum, i32(rows), i32(top_k), i32(num_experts), i32(moe_inter),
			i32(latent_dim), stream)
		assert rc2 == 0, 'nc_moe_mul24_w2_accum_f16 rows=${rows} failed rc=${rc2}'
		assert stream_synchronize(stream) == 0

		mut got_act_u16 := []u16{len: act_poison.len}
		mut got_sum_u16 := []u16{len: sum_poison.len}
		assert memcpy_sync(got_act_u16.data, d_act, u64(got_act_u16.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(got_sum_u16.data, d_sum, u64(got_sum_u16.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_len {
			assert got_act_u16[rows * top_k * moe_inter + i] == u16(0x5a5a), 'w1_act canary corrupted at ${i}'
			assert got_sum_u16[rows * latent_dim + i] == u16(0x5a5a), 'w2_accum canary corrupted at ${i}'
		}
		mut got_act_f32 := []f32{len: rows * top_k * moe_inter}
		for i in 0 .. got_act_f32.len {
			got_act_f32[i] = nc_ox_f16_to_f32(got_act_u16[i])
		}
		err_w1 := nc_ox_rel_l2_f32(got_act_f32, act_ref, got_act_f32.len, 'nc_moe_w1_act_r${rows}')
		assert err_w1 < 5e-3, 'nc_moe_mul24_w1_act_f16 rows=${rows} rel_l2=${err_w1}'

		mut got_sum_f32 := []f32{len: rows * latent_dim}
		for i in 0 .. got_sum_f32.len {
			got_sum_f32[i] = nc_ox_f16_to_f32(got_sum_u16[i])
		}
		err_w2 := nc_ox_rel_l2_f32(got_sum_f32, sum_ref, got_sum_f32.len, 'nc_moe_w2_accum_r${rows}')
		assert err_w2 < 5e-3, 'nc_moe_mul24_w2_accum_f16 rows=${rows} rel_l2=${err_w2}'
	}
}

fn test_nemochonk_gemv_mul24_decode_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	k_dim := 256
	n_dim := 256
	bpw := 6
	tile_u32 := 8 * bpw
	ktiles := k_dim >> 4
	ntiles := n_dim >> 4
	canary_len := 16

	mut trellis := []u32{len: ktiles * ntiles * tile_u32}
	mut rng := u32(0x03a62401)
	for i in 0 .. trellis.len {
		rng = rng * u32(1664525) + u32(1013904223)
		trellis[i] = rng
	}

	mut w_ref := []f32{len: k_dim * n_dim}
	for kt in 0 .. ktiles {
		for nt in 0 .. ntiles {
			tile_off := (kt * ntiles + nt) * tile_u32
			for lane in 0 .. 32 {
				r_base := 8 * (lane >> 4)
				col := lane & 15
				for j in 0 .. 8 {
					t_idx := (lane << 3) + j
					b1 := (t_idx + 257) * bpw
					b0 := b1 - 16
					i0 := b0 >> 5
					i1 := (b1 - 1) >> 5
					s0 := ((i1 + 1) << 5) - b1
					a := trellis[tile_off + i0 % tile_u32]
					b := trellis[tile_off + i1 % tile_u32]
					w_val := u32((((u64(a) << 32) | u64(b)) >> u64(s0)) & 0xffff)
					w_ref[(kt * 16 + r_base + j) * n_dim + nt * 16 + col] = nc_ox_decode_mul24_f32(w_val)
				}
			}
		}
	}

	mut x_u16 := []u16{len: k_dim}
	mut x_f32 := []f32{len: k_dim}
	mut suh_u16 := []u16{len: k_dim}
	mut suh_f32 := []f32{len: k_dim}
	for i in 0 .. k_dim {
		xv := f32((i * 19 + 7) % 31 - 15) * f32(0.06)
		x_u16[i] = nc_ox_f32_to_f16(xv)
		x_f32[i] = nc_ox_f16_to_f32(x_u16[i])
		sv := if ((i * 3 + 1) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
		suh_u16[i] = nc_ox_f32_to_f16(sv)
		suh_f32[i] = sv
	}
	mut svh_u16 := []u16{len: n_dim}
	mut svh_f32 := []f32{len: n_dim}
	for i in 0 .. n_dim {
		sv := if ((i * 5 + 2) & 2) == 0 { f32(1.0) } else { f32(-1.0) }
		svh_u16[i] = nc_ox_f32_to_f16(sv)
		svh_f32[i] = sv
	}

	// CPU reference: suh + FWHT-128 per 128-block -> matvec -> FWHT-128 per 128-block + svh
	mut xh := []f32{len: k_dim}
	for i in 0 .. k_dim {
		xh[i] = x_f32[i] * suh_f32[i]
	}
	for kb := 0; kb < k_dim; kb += 128 {
		nc_ox_had128_cpu(mut xh, kb)
	}
	mut y_ref := []f32{len: n_dim}
	for n in 0 .. n_dim {
		mut acc := f32(0.0)
		for k in 0 .. k_dim {
			acc += xh[k] * w_ref[k * n_dim + n]
		}
		y_ref[n] = acc
	}
	for nb := 0; nb < n_dim; nb += 128 {
		nc_ox_had128_cpu(mut y_ref, nb)
	}
	for n in 0 .. n_dim {
		y_ref[n] *= svh_f32[n]
	}

	mut y_poison := []u16{len: n_dim + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		y_poison[n_dim + i] = u16(0x5a5a)
	}

	d_x := malloc_device(u64(x_u16.len) * 2) or { panic(err) }
	d_t := malloc_device(u64(trellis.len) * 4) or { panic(err) }
	d_suh := malloc_device(u64(suh_u16.len) * 2) or { panic(err) }
	d_svh := malloc_device(u64(svh_u16.len) * 2) or { panic(err) }
	d_y := malloc_device(u64(y_poison.len) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_t)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_y)
	}
	assert memcpy_sync(d_x, x_u16.data, u64(x_u16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_t, trellis.data, u64(trellis.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, suh_u16.data, u64(suh_u16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, svh_u16.data, u64(svh_u16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_y, y_poison.data, u64(y_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	rc := nc_gemv_exl3_mul24_decode_f16(d_x, d_t, d_suh, d_svh, d_y, i32(k_dim), i32(n_dim),
		i32(bpw), stream)
	assert rc == 0, 'nc_gemv_exl3_mul24_decode_f16 failed rc=${rc}'
	assert stream_synchronize(stream) == 0

	mut got_u16 := []u16{len: y_poison.len}
	assert memcpy_sync(got_u16.data, d_y, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_len {
		assert got_u16[n_dim + i] == u16(0x5a5a), 'nc_gemv_exl3_mul24_decode_f16 canary corrupted at ${i}'
	}
	mut got_f32 := []f32{len: n_dim}
	for i in 0 .. n_dim {
		got_f32[i] = nc_ox_f16_to_f32(got_u16[i])
	}
	err_l2 := nc_ox_rel_l2_f32(got_f32, y_ref, n_dim, 'nc_gemv_exl3_mul24_decode_bpw6')
	assert err_l2 < 5e-3, 'nc_gemv_exl3_mul24_decode_f16 rel_l2=${err_l2}'
}

fn test_nemochonk_wide_res_read_raw_unnorm_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	canary_n := 16
	canary_u16 := u16(0x5a5a)
	for num_res in [3, 4] {
		rows := 4
		hidden := 256
		state_n := rows * num_res * hidden
		out_n := rows * hidden
		mut state_h := []u16{len: state_n}
		mut rl_h := []f32{len: num_res}
		for s in 0 .. num_res {
			rl_h[s] = f32(-0.4) + f32(s) * f32(0.35)
		}
		for i in 0 .. state_n {
			v := f32(((i * 17 + 11) % 29) - 14) * f32(0.125)
			state_h[i] = nc_ox_f32_to_f16(v)
		}
		mut ref_raw := []f32{len: out_n}
		for r in 0 .. rows {
			for h in 0 .. hidden {
				mut acc := f64(0.0)
				for s in 0 .. num_res {
					w := 1.0 / (1.0 + math.exp(-f64(rl_h[s])))
					acc += w * f64(nc_ox_f16_to_f32(state_h[(r * num_res + s) * hidden + h]))
				}
				ref_raw[r * hidden + h] = f32(acc)
			}
		}
		mut poison := []u16{len: out_n + canary_n, init: u16(0x7e00)}
		for i in 0 .. canary_n {
			poison[out_n + i] = canary_u16
		}
		d_state := malloc_device(u64(state_n) * 2) or { panic(err) }
		d_rl := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_out := malloc_device(u64(poison.len) * 2) or { panic(err) }
		defer {
			free_device(d_state)
			free_device(d_rl)
			free_device(d_out)
		}
		assert memcpy_sync(d_state, state_h.data, u64(state_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_rl, rl_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out, poison.data, u64(poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert nc_wide_res_read_rmsnorm_f16(d_state, unsafe { &f32(d_rl) }, unsafe { nil },
			d_out, i32(rows), i32(num_res), i32(hidden), f32(1e-5), stream) == 0
		assert stream_synchronize(stream) == 0
		mut got := []u16{len: out_n + canary_n}
		assert memcpy_sync(got.data, d_out, u64(got.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert got[out_n + i] == canary_u16, 'raw wide_res canary corrupted at ${i}'
		}
		mut got_f32 := []f32{len: out_n}
		for i in 0 .. out_n {
			got_f32[i] = nc_ox_f16_to_f32(got[i])
		}
		err := nc_ox_rel_l2_f32(got_f32, ref_raw, out_n, 'wide_res_raw_r${num_res}')
		assert err < 1e-3, 'wide_res_raw num_res=${num_res} rel_l2=${err}'
	}
}

fn test_nemochonk_wide_res_write_read_rmsnorm_parity_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	canary_n := 16
	canary_u16 := u16(0x5a5a)
	max_forget := f32(0.5)
	eps := f32(1e-5)

	cases := [
		[3, 4, 2048], // fast vec8 num_residuals==3, hidden_dim<=2048 path
		[4, 4, 256],  // generic fallback num_residuals!=3
	]
	for c in cases {
		num_res := c[0]
		rows := c[1]
		hidden := c[2]
		state_n := rows * num_res * hidden
		out_n := rows * hidden

		mut state_init := []u16{len: state_n}
		mut u_h := []u16{len: out_n}
		mut nw_h := []u16{len: hidden}
		for i in 0 .. state_n {
			state_init[i] = nc_ox_f32_to_f16(nc_ox_det_f32(i, 7, 0.4))
		}
		for i in 0 .. out_n {
			u_h[i] = nc_ox_f32_to_f16(nc_ox_det_f32(i, 13, 0.35))
		}
		for i in 0 .. hidden {
			nw_h[i] = nc_ox_f32_to_f16(f32(0.8) + nc_ox_det_f32(i, 5, 0.2))
		}

		mut wl_h := []f32{len: num_res}
		mut ret_h := []f32{len: num_res}
		mut nrl_h := []f32{len: num_res}
		for s in 0 .. num_res {
			wl_h[s] = f32(-0.3) + f32(s) * f32(0.25)
			ret_h[s] = f32(0.2) - f32(s) * f32(0.15)
			nrl_h[s] = f32(-0.4) + f32(s) * f32(0.35)
		}

		mut out_poison := []u16{len: out_n + canary_n, init: u16(0x7e00)}
		for i in 0 .. canary_n {
			out_poison[out_n + i] = canary_u16
		}

		d_state_ref := malloc_device(u64(state_n) * 2) or { panic(err) }
		d_state_fused := malloc_device(u64(state_n) * 2) or { panic(err) }
		d_u := malloc_device(u64(out_n) * 2) or { panic(err) }
		d_nw := malloc_device(u64(hidden) * 2) or { panic(err) }
		d_wl := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_ret := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_nrl := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_out_ref := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
		d_out_fused := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
		defer {
			free_device(d_state_ref)
			free_device(d_state_fused)
			free_device(d_u)
			free_device(d_nw)
			free_device(d_wl)
			free_device(d_ret)
			free_device(d_nrl)
			free_device(d_out_ref)
			free_device(d_out_fused)
		}

		assert memcpy_sync(d_state_ref, state_init.data, u64(state_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_state_fused, state_init.data, u64(state_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_u, u_h.data, u64(out_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_nw, nw_h.data, u64(hidden) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_wl, wl_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ret, ret_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_nrl, nrl_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out_ref, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out_fused, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

		// Reference: sequential write + read_rmsnorm
		assert nc_wide_res_write_f16(d_state_ref, d_u, unsafe { &f32(d_wl) }, unsafe { &f32(d_ret) },
			max_forget, i32(rows), i32(num_res), i32(hidden), stream) == 0
		assert nc_wide_res_read_rmsnorm_f16(d_state_ref, unsafe { &f32(d_nrl) }, d_nw, d_out_ref,
			i32(rows), i32(num_res), i32(hidden), eps, stream) == 0

		// Fused: single launch
		assert nc_wide_res_write_read_rmsnorm_f16(d_state_fused, d_u, unsafe { &f32(d_wl) },
			unsafe { &f32(d_ret) }, max_forget, unsafe { &f32(d_nrl) }, d_nw, d_out_fused,
			i32(rows), i32(num_res), i32(hidden), eps, stream) == 0
		assert stream_synchronize(stream) == 0

		mut got_state_ref := []u16{len: state_n}
		mut got_state_fused := []u16{len: state_n}
		mut got_out_ref := []u16{len: out_n + canary_n}
		mut got_out_fused := []u16{len: out_n + canary_n}
		assert memcpy_sync(got_state_ref.data, d_state_ref, u64(state_n) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(got_state_fused.data, d_state_fused, u64(state_n) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(got_out_ref.data, d_out_ref, u64(got_out_ref.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(got_out_fused.data, d_out_fused, u64(got_out_fused.len) * 2, cuda_memcpy_device_to_host) == 0

		for i in 0 .. canary_n {
			assert got_out_fused[out_n + i] == canary_u16, 'fused wide_res canary corrupted at ${i}'
		}

		mut s_ref_f32 := []f32{len: state_n}
		mut s_fus_f32 := []f32{len: state_n}
		for i in 0 .. state_n {
			s_ref_f32[i] = nc_ox_f16_to_f32(got_state_ref[i])
			s_fus_f32[i] = nc_ox_f16_to_f32(got_state_fused[i])
		}
		s_err := nc_ox_rel_l2_f32(s_fus_f32, s_ref_f32, state_n, 'wide_res_fused_state_r${num_res}')
		assert s_err < 1e-3, 'wide_res_fused state num_res=${num_res} rel_l2=${s_err}'

		mut o_ref_f32 := []f32{len: out_n}
		mut o_fus_f32 := []f32{len: out_n}
		for i in 0 .. out_n {
			o_ref_f32[i] = nc_ox_f16_to_f32(got_out_ref[i])
			o_fus_f32[i] = nc_ox_f16_to_f32(got_out_fused[i])
		}
		o_err := nc_ox_rel_l2_f32(o_fus_f32, o_ref_f32, out_n, 'wide_res_fused_out_r${num_res}')
		assert o_err < 2e-3, 'wide_res_fused out num_res=${num_res} rel_l2=${o_err}'
	}
}

fn test_nemochonk_wide_res_real_dims_fp64_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	canary_n := 16
	canary_u16 := u16(0x5a5a)
	max_forget := f32(0.5)
	eps := f32(1e-5)

	// (num_residuals, rows, hidden_dim):
	//  - (3, 4, 3072): real NemoChonk hidden_dim=3072 (n_vec=384, block=384 single-pass uint4 fast path)
	//  - (3, 4, 2048): n_vec=256, block=256 single-pass uint4 fast path
	//  - (4, 4, 3072): num_residuals=4 generic fallback at block=384
	//  - (4, 4, 384):  num_residuals=4 generic fallback at block=256
	cases := [
		[3, 4, 3072],
		[3, 4, 2048],
		[4, 4, 3072],
		[4, 4, 384],
	]
	for c in cases {
		num_res := c[0]
		rows := c[1]
		hidden := c[2]
		state_n := rows * num_res * hidden
		out_n := rows * hidden

		mut state_init := []u16{len: state_n + canary_n}
		mut u_h := []u16{len: out_n}
		mut nw_h := []u16{len: hidden}
		for i in 0 .. state_n {
			state_init[i] = nc_ox_f32_to_f16(nc_ox_det_f32(i, 7, 0.45))
		}
		for i in 0 .. canary_n {
			state_init[state_n + i] = canary_u16
		}
		for i in 0 .. out_n {
			u_h[i] = nc_ox_f32_to_f16(nc_ox_det_f32(i, 13, 0.35))
		}
		for i in 0 .. hidden {
			nw_h[i] = nc_ox_f32_to_f16(f32(0.85) + nc_ox_det_f32(i, 5, 0.2))
		}

		mut wl_h := []f32{len: num_res}
		mut ret_h := []f32{len: num_res}
		mut nrl_h := []f32{len: num_res}
		for s in 0 .. num_res {
			wl_h[s] = f32(-0.35) + f32(s) * f32(0.25)
			ret_h[s] = f32(0.25) - f32(s) * f32(0.18)
			nrl_h[s] = f32(-0.45) + f32(s) * f32(0.32)
		}

		// Exact CPU FP64 reference for standalone read_rmsnorm (normed + raw unnorm)
		ref_read_norm := nc_ox_wide_res_read_rmsnorm_cpu_fp64(state_init, nrl_h, nw_h, true, rows,
			num_res, hidden, eps)
		ref_read_raw := nc_ox_wide_res_read_rmsnorm_cpu_fp64(state_init, nrl_h, nw_h, false, rows,
			num_res, hidden, eps)

		// Exact CPU FP64 reference for fused write_read_rmsnorm
		mut ref_state_after := []f32{len: state_n}
		mut ref_state_after_u16 := []u16{len: state_n}
		for r in 0 .. rows {
			for s in 0 .. num_res {
				w_s := 2.0 * nc_ox_sigmoid(f64(wl_h[s]))
				r_s := 1.0 - f64(max_forget) * nc_ox_sigmoid(-f64(ret_h[s]))
				for h in 0 .. hidden {
					idx := (r * num_res + s) * hidden + h
					prev := f64(nc_ox_f16_to_f32(state_init[idx]))
					uv := f64(nc_ox_f16_to_f32(u_h[r * hidden + h]))
					nv := f32(r_s * prev + w_s * uv)
					ref_state_after[idx] = nv
					ref_state_after_u16[idx] = nc_ox_f32_to_f16(nv)
				}
			}
		}
		ref_fused_out := nc_ox_wide_res_read_rmsnorm_cpu_fp64(ref_state_after_u16, nrl_h, nw_h, true,
			rows, num_res, hidden, eps)

		mut out_poison := []u16{len: out_n + canary_n, init: u16(0x7e00)}
		for i in 0 .. canary_n {
			out_poison[out_n + i] = canary_u16
		}

		d_state := malloc_device(u64(state_init.len) * 2) or { panic(err) }
		d_u := malloc_device(u64(out_n) * 2) or { panic(err) }
		d_nw := malloc_device(u64(hidden) * 2) or { panic(err) }
		d_wl := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_ret := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_nrl := malloc_device(u64(num_res) * 4) or { panic(err) }
		d_out := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
		defer {
			free_device(d_state)
			free_device(d_u)
			free_device(d_nw)
			free_device(d_wl)
			free_device(d_ret)
			free_device(d_nrl)
			free_device(d_out)
		}

		assert memcpy_sync(d_state, state_init.data, u64(state_init.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_u, u_h.data, u64(out_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_nw, nw_h.data, u64(hidden) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_wl, wl_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ret, ret_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_nrl, nrl_h.data, u64(num_res) * 4, cuda_memcpy_host_to_device) == 0

		// 1. Standalone nc_wide_res_read_rmsnorm_f16 (normed)
		assert memcpy_sync(d_out, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert nc_wide_res_read_rmsnorm_f16(d_state, unsafe { &f32(d_nrl) }, d_nw, d_out,
			i32(rows), i32(num_res), i32(hidden), eps, stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_out := []u16{len: out_poison.len}
		assert memcpy_sync(got_out.data, d_out, u64(got_out.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert got_out[out_n + i] == canary_u16, 'wide_res_read_norm r=${num_res} h=${hidden} canary corrupted at ${i}'
		}
		mut got_f32 := []f32{len: out_n}
		for i in 0 .. out_n {
			got_f32[i] = nc_ox_f16_to_f32(got_out[i])
		}
		read_err := nc_ox_rel_l2_f32(got_f32, ref_read_norm, out_n, 'wide_res_read_r${num_res}_h${hidden}')
		assert read_err < 2e-3, 'wide_res_read_norm r=${num_res} h=${hidden} rel_l2=${read_err}'

		// 2. Standalone nc_wide_res_read_rmsnorm_f16 (raw unnormalized, norm_weight = nil)
		assert memcpy_sync(d_out, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert nc_wide_res_read_rmsnorm_f16(d_state, unsafe { &f32(d_nrl) }, unsafe { nil }, d_out,
			i32(rows), i32(num_res), i32(hidden), eps, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(got_out.data, d_out, u64(got_out.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert got_out[out_n + i] == canary_u16, 'wide_res_read_raw r=${num_res} h=${hidden} canary corrupted at ${i}'
		}
		for i in 0 .. out_n {
			got_f32[i] = nc_ox_f16_to_f32(got_out[i])
		}
		raw_err := nc_ox_rel_l2_f32(got_f32, ref_read_raw, out_n, 'wide_res_raw_r${num_res}_h${hidden}')
		assert raw_err < 2e-3, 'wide_res_read_raw r=${num_res} h=${hidden} rel_l2=${raw_err}'

		// 3. Fused nc_wide_res_write_read_rmsnorm_f16 vs exact CPU FP64 reference
		assert memcpy_sync(d_out, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert nc_wide_res_write_read_rmsnorm_f16(d_state, d_u, unsafe { &f32(d_wl) },
			unsafe { &f32(d_ret) }, max_forget, unsafe { &f32(d_nrl) }, d_nw, d_out, i32(rows),
			i32(num_res), i32(hidden), eps, stream) == 0
		assert stream_synchronize(stream) == 0
		mut got_state := []u16{len: state_init.len}
		assert memcpy_sync(got_state.data, d_state, u64(got_state.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(got_out.data, d_out, u64(got_out.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. canary_n {
			assert got_state[state_n + i] == canary_u16, 'wide_res_fused state r=${num_res} h=${hidden} canary corrupted at ${i}'
			assert got_out[out_n + i] == canary_u16, 'wide_res_fused out r=${num_res} h=${hidden} canary corrupted at ${i}'
		}
		mut got_state_f32 := []f32{len: state_n}
		for i in 0 .. state_n {
			got_state_f32[i] = nc_ox_f16_to_f32(got_state[i])
		}
		s_err := nc_ox_rel_l2_f32(got_state_f32, ref_state_after, state_n, 'wide_res_fused_state_r${num_res}_h${hidden}')
		assert s_err < 1.5e-3, 'wide_res_fused state r=${num_res} h=${hidden} rel_l2=${s_err}'
		for i in 0 .. out_n {
			got_f32[i] = nc_ox_f16_to_f32(got_out[i])
		}
		o_err := nc_ox_rel_l2_f32(got_f32, ref_fused_out, out_n, 'wide_res_fused_out_r${num_res}_h${hidden}')
		assert o_err < 2e-3, 'wide_res_fused out r=${num_res} h=${hidden} rel_l2=${o_err}'
	}
}

fn test_nemochonk_gemv_4b6b_prewarm_and_ops_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	// 1. nc_gemv_4b6b_prewarm_scratch guards and valid prewarm
	assert nc_gemv_4b6b_prewarm_scratch(0, 256, 4, stream) != 0, 'gemv prewarm accepted max_rows=0'
	assert nc_gemv_4b6b_prewarm_scratch(8, 100, 4, stream) != 0, 'gemv prewarm accepted unaligned n=100'
	assert nc_gemv_4b6b_prewarm_scratch(8, 256, 4, stream) == 0, 'gemv prewarm failed for 8x256x4'

	rows := 2
	k_dim := 128
	n4 := 128
	n6 := 128
	n_lm := 256
	ktiles := k_dim >> 4
	ntiles4 := n4 >> 4
	ntiles6 := n6 >> 4
	ntiles_lm := n_lm >> 4
	canary_n := 16
	canary_u16 := u16(0x5a5a)

	mut rng := u32(0x1f2e3d4c)
	mut t4 := []u32{len: ktiles * ntiles4 * 32}
	for i in 0 .. t4.len {
		rng = rng * u32(1664525) + u32(1013904223)
		t4[i] = rng
	}
	mut t6 := []u32{len: ktiles * ntiles6 * 48}
	for i in 0 .. t6.len {
		rng = rng * u32(1664525) + u32(1013904223)
		t6[i] = rng
	}
	mut t_lm := []u32{len: ktiles * ntiles_lm * 48}
	for i in 0 .. t_lm.len {
		rng = rng * u32(1664525) + u32(1013904223)
		t_lm[i] = rng
	}

	mut x_u16 := []u16{len: rows * k_dim}
	for i in 0 .. x_u16.len {
		x_u16[i] = nc_ox_f32_to_f16(nc_ox_det_f32(i, 17, 0.35))
	}
	mut suh4 := []u16{len: k_dim}
	mut suh6 := []u16{len: k_dim}
	mut suh_lm := []u16{len: k_dim}
	mut suh_lm_f32 := []f32{len: k_dim}
	for i in 0 .. k_dim {
		s4 := if ((i * 3 + 1) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
		s6 := if ((i * 5 + 2) & 2) == 0 { f32(1.0) } else { f32(-1.0) }
		sl := if ((i * 7 + 3) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
		suh4[i] = nc_ox_f32_to_f16(s4)
		suh6[i] = nc_ox_f32_to_f16(s6)
		suh_lm[i] = nc_ox_f32_to_f16(sl)
		suh_lm_f32[i] = sl
	}
	mut svh4 := []u16{len: n4}
	mut svh6 := []u16{len: n6}
	for i in 0 .. n4 {
		svh4[i] = nc_ox_f32_to_f16(if ((i * 5 + 1) & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n6 {
		svh6[i] = nc_ox_f32_to_f16(if ((i * 3 + 2) & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	mut svh_lm := []u16{len: n_lm}
	for i in 0 .. n_lm {
		svh_lm[i] = nc_ox_f32_to_f16(if ((i * 9 + 1) & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut x_pre_fwht := []u16{len: rows * k_dim}
	for r in 0 .. rows {
		mut xh := []f32{len: k_dim}
		for k in 0 .. k_dim {
			xh[k] = nc_ox_f16_to_f32(x_u16[r * k_dim + k]) * suh_lm_f32[k]
		}
		for kb := 0; kb < k_dim; kb += 128 {
			nc_ox_had128_cpu(mut xh, kb)
		}
		for k in 0 .. k_dim {
			x_pre_fwht[r * k_dim + k] = nc_ox_f32_to_f16(xh[k])
		}
	}

	d_x := malloc_device(u64(x_u16.len) * 2) or { panic(err) }
	d_x_pre := malloc_device(u64(x_pre_fwht.len) * 2) or { panic(err) }
	d_t4 := malloc_device(u64(t4.len) * 4) or { panic(err) }
	d_t6 := malloc_device(u64(t6.len) * 4) or { panic(err) }
	d_t_lm := malloc_device(u64(t_lm.len) * 4) or { panic(err) }
	d_suh4 := malloc_device(u64(suh4.len) * 2) or { panic(err) }
	d_suh6 := malloc_device(u64(suh6.len) * 2) or { panic(err) }
	d_suh_lm := malloc_device(u64(suh_lm.len) * 2) or { panic(err) }
	d_svh4 := malloc_device(u64(svh4.len) * 2) or { panic(err) }
	d_svh6 := malloc_device(u64(svh6.len) * 2) or { panic(err) }
	d_svh_lm := malloc_device(u64(svh_lm.len) * 2) or { panic(err) }
	d_y4_ref := malloc_device(u64(rows * n4 + canary_n) * 2) or { panic(err) }
	d_y4 := malloc_device(u64(rows * n4 + canary_n) * 2) or { panic(err) }
	d_y4_fus := malloc_device(u64(rows * n4 + canary_n) * 2) or { panic(err) }
	d_y6_ref := malloc_device(u64(rows * n6 + canary_n) * 2) or { panic(err) }
	d_y6 := malloc_device(u64(rows * n6 + canary_n) * 2) or { panic(err) }
	d_y6_fus := malloc_device(u64(rows * n6 + canary_n) * 2) or { panic(err) }
	d_ylm_ref := malloc_device(u64(rows * n_lm + canary_n) * 2) or { panic(err) }
	d_ylm := malloc_device(u64(rows * n_lm + canary_n) * 2) or { panic(err) }
	d_ylm_pre := malloc_device(u64(rows * n_lm + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_x_pre)
		free_device(d_t4)
		free_device(d_t6)
		free_device(d_t_lm)
		free_device(d_suh4)
		free_device(d_suh6)
		free_device(d_suh_lm)
		free_device(d_svh4)
		free_device(d_svh6)
		free_device(d_svh_lm)
		free_device(d_y4_ref)
		free_device(d_y4)
		free_device(d_y4_fus)
		free_device(d_y6_ref)
		free_device(d_y6)
		free_device(d_y6_fus)
		free_device(d_ylm_ref)
		free_device(d_ylm)
		free_device(d_ylm_pre)
	}

	assert memcpy_sync(d_x, x_u16.data, u64(x_u16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_x_pre, x_pre_fwht.data, u64(x_pre_fwht.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_t4, t4.data, u64(t4.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_t6, t6.data, u64(t6.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_t_lm, t_lm.data, u64(t_lm.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh4, suh4.data, u64(suh4.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh6, suh6.data, u64(suh6.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_lm, suh_lm.data, u64(suh_lm.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh4, svh4.data, u64(svh4.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh6, svh6.data, u64(svh6.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_lm, svh_lm.data, u64(svh_lm.len) * 2, cuda_memcpy_host_to_device) == 0

	// 2. nc_gemv_4b6b_f16 (bpw=4 and bpw=6 vs row-wise nc_gemv_exl3_mul24_decode_f16 + guard)
	assert nc_gemv_4b6b_f16(d_x, d_t4, d_suh4, d_svh4, d_y4, i32(rows), i32(k_dim), i32(n4), 4,
		2, stream) != 0, 'nc_gemv_4b6b_f16 accepted invalid pool_id=2'

	nc_ox_poison_f16(d_y4_ref, rows * n4, canary_n, canary_u16, stream)
	nc_ox_poison_f16(d_y4, rows * n4, canary_n, canary_u16, stream)
	nc_ox_poison_f16(d_y6_ref, rows * n6, canary_n, canary_u16, stream)
	nc_ox_poison_f16(d_y6, rows * n6, canary_n, canary_u16, stream)
	for r in 0 .. rows {
		xr := unsafe { voidptr(&u8(d_x) + u64(r * k_dim) * 2) }
		y4r := unsafe { voidptr(&u8(d_y4_ref) + u64(r * n4) * 2) }
		y6r := unsafe { voidptr(&u8(d_y6_ref) + u64(r * n6) * 2) }
		assert nc_gemv_exl3_mul24_decode_f16(xr, d_t4, d_suh4, d_svh4, y4r, i32(k_dim), i32(n4),
			4, stream) == 0
		assert nc_gemv_exl3_mul24_decode_f16(xr, d_t6, d_suh6, d_svh6, y6r, i32(k_dim), i32(n6),
			6, stream) == 0
	}
	assert nc_gemv_4b6b_f16(d_x, d_t4, d_suh4, d_svh4, d_y4, i32(rows), i32(k_dim), i32(n4), 4,
		0, stream) == 0
	assert nc_gemv_4b6b_f16(d_x, d_t6, d_suh6, d_svh6, d_y6, i32(rows), i32(k_dim), i32(n6), 6,
		0, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_y4_ref := []u16{len: rows * n4 + canary_n}
	mut h_y4 := []u16{len: rows * n4 + canary_n}
	mut h_y6_ref := []u16{len: rows * n6 + canary_n}
	mut h_y6 := []u16{len: rows * n6 + canary_n}
	assert memcpy_sync(h_y4_ref.data, d_y4_ref, u64(h_y4_ref.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_y4.data, d_y4, u64(h_y4.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_y6_ref.data, d_y6_ref, u64(h_y6_ref.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_y6.data, d_y6, u64(h_y6.len) * 2, cuda_memcpy_device_to_host) == 0
	nc_ox_check_canary_f16(h_y4_ref, rows * n4, canary_n, canary_u16, 'gemv_4b_ref')
	nc_ox_check_canary_f16(h_y4, rows * n4, canary_n, canary_u16, 'gemv_4b')
	nc_ox_check_canary_f16(h_y6_ref, rows * n6, canary_n, canary_u16, 'gemv_6b_ref')
	nc_ox_check_canary_f16(h_y6, rows * n6, canary_n, canary_u16, 'gemv_6b')

	mut y4_ref_f32 := []f32{len: rows * n4}
	mut y4_f32 := []f32{len: rows * n4}
	for i in 0 .. rows * n4 {
		y4_ref_f32[i] = nc_ox_f16_to_f32(h_y4_ref[i])
		y4_f32[i] = nc_ox_f16_to_f32(h_y4[i])
	}
	assert nc_ox_rel_l2_f32(y4_f32, y4_ref_f32, rows * n4, 'gemv_4b6b_bpw4') < 5e-3

	mut y6_ref_f32 := []f32{len: rows * n6}
	mut y6_f32 := []f32{len: rows * n6}
	for i in 0 .. rows * n6 {
		y6_ref_f32[i] = nc_ox_f16_to_f32(h_y6_ref[i])
		y6_f32[i] = nc_ox_f16_to_f32(h_y6[i])
	}
	assert nc_ox_rel_l2_f32(y6_f32, y6_ref_f32, rows * n6, 'gemv_4b6b_bpw6') < 5e-3

	// 3. nc_gemv_4b6b_fused_f16 (mixed bpw=4 + bpw=6 with distinct suh/svh vs single calls)
	nc_ox_poison_f16(d_y4_fus, rows * n4, canary_n, canary_u16, stream)
	nc_ox_poison_f16(d_y6_fus, rows * n6, canary_n, canary_u16, stream)
	projs := [
		NcGemvProj{
			trellis: d_t4
			suh_f16: d_suh4
			svh_f16: d_svh4
			y_f16:   d_y4_fus
			n_dim:   i32(n4)
			bpw:     4
		},
		NcGemvProj{
			trellis: d_t6
			suh_f16: d_suh6
			svh_f16: d_svh6
			y_f16:   d_y6_fus
			n_dim:   i32(n6)
			bpw:     6
		},
	]
	assert nc_gemv_4b6b_fused_f16(d_x, &projs[0], 0, i32(rows), i32(k_dim), 0, stream) != 0, 'fused accepted num_projs=0'
	assert nc_gemv_4b6b_fused_f16(d_x, &projs[0], 2, i32(rows), i32(k_dim), 2, stream) != 0, 'fused accepted pool_id=2'
	assert nc_gemv_4b6b_fused_f16(d_x, &projs[0], 2, i32(rows), i32(k_dim), 0, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_y4_fus := []u16{len: rows * n4 + canary_n}
	mut h_y6_fus := []u16{len: rows * n6 + canary_n}
	assert memcpy_sync(h_y4_fus.data, d_y4_fus, u64(h_y4_fus.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_y6_fus.data, d_y6_fus, u64(h_y6_fus.len) * 2, cuda_memcpy_device_to_host) == 0
	nc_ox_check_canary_f16(h_y4_fus, rows * n4, canary_n, canary_u16, 'gemv_4b_fused')
	nc_ox_check_canary_f16(h_y6_fus, rows * n6, canary_n, canary_u16, 'gemv_6b_fused')

	mut y4_fus_f32 := []f32{len: rows * n4}
	for i in 0 .. rows * n4 {
		y4_fus_f32[i] = nc_ox_f16_to_f32(h_y4_fus[i])
	}
	assert nc_ox_rel_l2_f32(y4_fus_f32, y4_f32, rows * n4, 'gemv_4b6b_fused_p0') < 1e-3

	mut y6_fus_f32 := []f32{len: rows * n6}
	for i in 0 .. rows * n6 {
		y6_fus_f32[i] = nc_ox_f16_to_f32(h_y6_fus[i])
	}
	assert nc_ox_rel_l2_f32(y6_fus_f32, y6_f32, rows * n6, 'gemv_4b6b_fused_p1') < 1e-3

	// 4. nc_gemv_6b_lmhead_persistent_f16 (standard vs nc_gemv_4b6b_f16 and suh=nil pre-FWHT)
	assert nc_gemv_6b_lmhead_persistent_f16(d_x, d_t_lm, d_suh_lm, d_svh_lm, d_ylm, i32(rows),
		i32(k_dim), i32(n_lm), -1, stream) != 0, 'lmhead accepted grid_ctas=-1'
	nc_ox_poison_f16(d_ylm_ref, rows * n_lm, canary_n, canary_u16, stream)
	nc_ox_poison_f16(d_ylm, rows * n_lm, canary_n, canary_u16, stream)
	nc_ox_poison_f16(d_ylm_pre, rows * n_lm, canary_n, canary_u16, stream)

	assert nc_gemv_4b6b_f16(d_x, d_t_lm, d_suh_lm, d_svh_lm, d_ylm_ref, i32(rows), i32(k_dim),
		i32(n_lm), 6, 0, stream) == 0
	assert nc_gemv_6b_lmhead_persistent_f16(d_x, d_t_lm, d_suh_lm, d_svh_lm, d_ylm, i32(rows),
		i32(k_dim), i32(n_lm), 0, stream) == 0
	assert nc_gemv_6b_lmhead_persistent_f16(d_x_pre, d_t_lm, unsafe { nil }, d_svh_lm, d_ylm_pre,
		i32(rows), i32(k_dim), i32(n_lm), 0, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_ylm_ref := []u16{len: rows * n_lm + canary_n}
	mut h_ylm := []u16{len: rows * n_lm + canary_n}
	mut h_ylm_pre := []u16{len: rows * n_lm + canary_n}
	assert memcpy_sync(h_ylm_ref.data, d_ylm_ref, u64(h_ylm_ref.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_ylm.data, d_ylm, u64(h_ylm.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_ylm_pre.data, d_ylm_pre, u64(h_ylm_pre.len) * 2, cuda_memcpy_device_to_host) == 0
	nc_ox_check_canary_f16(h_ylm_ref, rows * n_lm, canary_n, canary_u16, 'lmhead_6b_ref')
	nc_ox_check_canary_f16(h_ylm, rows * n_lm, canary_n, canary_u16, 'lmhead_6b')
	nc_ox_check_canary_f16(h_ylm_pre, rows * n_lm, canary_n, canary_u16, 'lmhead_6b_pre')

	mut ylm_ref_f32 := []f32{len: rows * n_lm}
	mut ylm_f32 := []f32{len: rows * n_lm}
	mut ylm_pre_f32 := []f32{len: rows * n_lm}
	for i in 0 .. rows * n_lm {
		ylm_ref_f32[i] = nc_ox_f16_to_f32(h_ylm_ref[i])
		ylm_f32[i] = nc_ox_f16_to_f32(h_ylm[i])
		ylm_pre_f32[i] = nc_ox_f16_to_f32(h_ylm_pre[i])
	}
	assert nc_ox_rel_l2_f32(ylm_f32, ylm_ref_f32, rows * n_lm, 'lmhead_6b_vs_4b6b') < 1e-3
	assert nc_ox_rel_l2_f32(ylm_pre_f32, ylm_ref_f32, rows * n_lm, 'lmhead_6b_prefwht') < 5e-3
}
