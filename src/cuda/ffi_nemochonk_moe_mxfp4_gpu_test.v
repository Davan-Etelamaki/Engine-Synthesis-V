// NemoChonk MXFP4 MoE (W4A16 prefill, grouped decode, single-row decode) and
// sigmoid top-k router GPU verification suite.
//
// Gate 9 covered CUDA calls:
//   - nc_moe_mxfp4_prewarm_scratch
//   - nc_moe_mxfp4_w1_act_f16
//   - nc_moe_mxfp4_w2_accum_f16
//   - nc_router_norm_sigmoid_topk_f32
//
// Real shapes:
//   - MoE: latent_dim = 768 (and 24608 smem-false path), moe_inter = 4096,
//          num_experts = 512, top_k in [1, 3, 4, 8], rows in [1, 2, 4, 7, 64]
//   - Router: hidden_dim = 3072, num_experts in [67, 512], top_k = 8,
//             rows in [1, 8, 10, 32] (all three dispatch paths)
//
// Invariants:
//   - NaN/sentinel output poisoning and trailing canary guards
//   - CPU FP32/FP64 reference parity across negative and saturating
//     clamped_squared_relu branches (with positive controls)
//   - 10x activation outlier stress guard against W4A4 precision collapse
//   - Router weight normalization sum matches routed_scale and no duplicate IDs
module cuda

import math

fn nc_mm_det_f32(idx int, seed int, scale f32) f32 {
	return f32(math.sin(f64(idx * seed + 17) * 0.13)) * scale
}

fn nc_mm_f32_to_f16(v f32) u16 {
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

fn nc_mm_f16_to_f32(h u16) f32 {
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

fn nc_mm_rel_l2_f32(got []f32, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'nc_mm ${label} non-finite at idx=${i}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn nc_mm_fp4_e2m1_decode(nibble u8) f32 {
	lut := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
		-6.0]
	return lut[int(nibble & 0x0f)]
}

fn nc_mm_ue8m0_to_f32(s u8) f32 {
	if s == 0 {
		return 0.0
	}
	return math.f32_from_bits(u32(s) << 23)
}

fn nc_mm_sigmoid_f64(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

struct NcMmScoredIdx {
	score f64
	idx   int
}

fn test_nemochonk_moe_mxfp4_prewarm_scratch_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	assert nc_moe_mxfp4_prewarm_scratch(8, 4096, stream) == 0
	assert nc_moe_mxfp4_prewarm_scratch(0, 4096, stream) != 0
	assert nc_moe_mxfp4_prewarm_scratch(8, 0, stream) != 0
	assert stream_synchronize(stream) == 0
}

fn test_nemochonk_moe_mxfp4_w1_w2_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rows := 2
	top_k := 3
	num_experts := 4
	latent_dim := 64
	moe_inter := 2048
	clamp_scale := f32(7.0)
	total_rk := rows * top_k
	w1_bytes_per_row := latent_dim / 2
	w1_sc_per_row := latent_dim / 32
	w2_bytes_per_row := moe_inter / 2
	w2_sc_per_row := moe_inter / 32

	mut latent_f16 := []u16{len: rows * latent_dim}
	mut latent_f32 := []f32{len: rows * latent_dim}
	for i in 0 .. latent_f16.len {
		v := nc_mm_det_f32(i, 11, 0.75)
		latent_f16[i] = nc_mm_f32_to_f16(v)
		latent_f32[i] = nc_mm_f16_to_f32(latent_f16[i])
	}

	moe_ids := [i32(0), i32(2), i32(-1), i32(1), i32(3), i32(0)]
	moe_weights := [f32(0.6), f32(0.4), f32(0.5), f32(0.7), f32(0.3), f32(0.0)]

	mut w1_w_host := [][]u8{len: num_experts}
	mut w1_sc_host := [][]u8{len: num_experts}
	mut w2_w_host := [][]u8{len: num_experts}
	mut w2_sc_host := [][]u8{len: num_experts}

	mut d_w1_w_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w1_sc_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w2_w_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w2_sc_list := []voidptr{len: num_experts, init: unsafe { nil }}

	for e in 0 .. num_experts {
		w1_w_host[e] = []u8{len: moe_inter * w1_bytes_per_row}
		w1_sc_host[e] = []u8{len: moe_inter * w1_sc_per_row}
		w2_w_host[e] = []u8{len: latent_dim * w2_bytes_per_row}
		w2_sc_host[e] = []u8{len: latent_dim * w2_sc_per_row}

		for n in 0 .. moe_inter {
			for j in 0 .. w1_bytes_per_row {
				lo := u8((e * 5 + n * 3 + j * 7) & 0x0f)
				hi := u8((e * 11 + n * 13 + j * 2 + 1) & 0x0f)
				w1_w_host[e][n * w1_bytes_per_row + j] = lo | (hi << 4)
			}
			for g in 0 .. w1_sc_per_row {
				s := if (e + n + g) % 17 == 0 { u8(0) } else { u8(120 + ((e * 3 + n + g * 5) % 6)) }
				w1_sc_host[e][n * w1_sc_per_row + g] = s
			}
		}
		for n in 0 .. latent_dim {
			for j in 0 .. w2_bytes_per_row {
				lo := u8((e * 7 + n * 5 + j * 3) & 0x0f)
				hi := u8((e * 13 + n * 11 + j * 9 + 3) & 0x0f)
				w2_w_host[e][n * w2_bytes_per_row + j] = lo | (hi << 4)
			}
			for g in 0 .. w2_sc_per_row {
				s := if (e + n + g) % 19 == 0 { u8(0) } else { u8(118 + ((e * 5 + n + g * 3) % 5)) }
				w2_sc_host[e][n * w2_sc_per_row + g] = s
			}
		}

		d_w1_w_list[e] = malloc_device(u64(w1_w_host[e].len)) or { panic(err) }
		d_w1_sc_list[e] = malloc_device(u64(w1_sc_host[e].len)) or { panic(err) }
		d_w2_w_list[e] = malloc_device(u64(w2_w_host[e].len)) or { panic(err) }
		d_w2_sc_list[e] = malloc_device(u64(w2_sc_host[e].len)) or { panic(err) }
		assert memcpy_sync(d_w1_w_list[e], w1_w_host[e].data, u64(w1_w_host[e].len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w1_sc_list[e], w1_sc_host[e].data, u64(w1_sc_host[e].len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_w_list[e], w2_w_host[e].data, u64(w2_w_host[e].len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_sc_list[e], w2_sc_host[e].data, u64(w2_sc_host[e].len), cuda_memcpy_host_to_device) == 0
	}
	defer {
		for e in 0 .. num_experts {
			free_device(d_w1_w_list[e])
			free_device(d_w1_sc_list[e])
			free_device(d_w2_w_list[e])
			free_device(d_w2_sc_list[e])
		}
	}

	// CPU exact reference for w1 + clamped_squared_relu
	mut ref_act := []f32{len: total_rk * moe_inter}
	mut ref_act_f16_vals := []f32{len: total_rk * moe_inter}
	for rk in 0 .. total_rk {
		r := rk / top_k
		eid := int(moe_ids[rk])
		for n in 0 .. moe_inter {
			if eid < 0 || eid >= num_experts {
				ref_act[rk * moe_inter + n] = 0.0
				ref_act_f16_vals[rk * moe_inter + n] = 0.0
				continue
			}
			mut acc := f32(0.0)
			for g in 0 .. w1_sc_per_row {
				sc := nc_mm_ue8m0_to_f32(w1_sc_host[eid][n * w1_sc_per_row + g])
				mut g_sum := f32(0.0)
				for j in 0 .. 16 {
					b := w1_w_host[eid][n * w1_bytes_per_row + g * 16 + j]
					w_lo := nc_mm_fp4_e2m1_decode(b & 0x0f)
					w_hi := nc_mm_fp4_e2m1_decode(b >> 4)
					c0 := g * 32 + j * 2
					g_sum += w_lo * latent_f32[r * latent_dim + c0]
					g_sum += w_hi * latent_f32[r * latent_dim + c0 + 1]
				}
				acc += g_sum * sc
			}
			mut y := f32(0.0)
			if acc > 0.0 {
				v := clamp_scale * f32(math.tanh(f64(acc / clamp_scale)))
				y = v * v
			}
			ref_act[rk * moe_inter + n] = y
			ref_act_f16_vals[rk * moe_inter + n] = nc_mm_f16_to_f32(nc_mm_f32_to_f16(y))
		}
	}

	// CPU exact reference for w2 weighted accumulation
	mut ref_sum := []f32{len: rows * latent_dim}
	for rk in 0 .. total_rk {
		r := rk / top_k
		eid := int(moe_ids[rk])
		wt := moe_weights[rk]
		if eid < 0 || eid >= num_experts || wt == 0.0 {
			continue
		}
		for n in 0 .. latent_dim {
			mut acc := f32(0.0)
			for g in 0 .. w2_sc_per_row {
				sc := nc_mm_ue8m0_to_f32(w2_sc_host[eid][n * w2_sc_per_row + g])
				mut g_sum := f32(0.0)
				for j in 0 .. 16 {
					b := w2_w_host[eid][n * w2_bytes_per_row + g * 16 + j]
					w_lo := nc_mm_fp4_e2m1_decode(b & 0x0f)
					w_hi := nc_mm_fp4_e2m1_decode(b >> 4)
					c0 := g * 32 + j * 2
					g_sum += w_lo * ref_act_f16_vals[rk * moe_inter + c0]
					g_sum += w_hi * ref_act_f16_vals[rk * moe_inter + c0 + 1]
				}
				acc += g_sum * sc
			}
			ref_sum[r * latent_dim + n] += acc * wt
		}
	}

	canary_len := 16
	act_elems := total_rk * moe_inter
	mut act_poison := []u16{len: act_elems + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		act_poison[act_elems + i] = u16(0x5a5a)
	}
	sum_elems := rows * latent_dim
	mut sum_poison := []u16{len: sum_elems + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		sum_poison[sum_elems + i] = u16(0x5a5a)
	}

	d_latent := malloc_device(u64(latent_f16.len) * 2) or { panic(err) }
	d_ids := &i32(malloc_device(u64(moe_ids.len) * 4) or { panic(err) })
	d_wts := &f32(malloc_device(u64(moe_weights.len) * 4) or { panic(err) })
	d_w1_w_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_w1_sc_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_w2_w_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_w2_sc_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_act := malloc_device(u64(act_poison.len) * 2) or { panic(err) }
	d_sum := malloc_device(u64(sum_poison.len) * 2) or { panic(err) }
	defer {
		free_device(d_latent)
		free_device(voidptr(d_ids))
		free_device(voidptr(d_wts))
		free_device(voidptr(d_w1_w_ptrs))
		free_device(voidptr(d_w1_sc_ptrs))
		free_device(voidptr(d_w2_w_ptrs))
		free_device(voidptr(d_w2_sc_ptrs))
		free_device(d_act)
		free_device(d_sum)
	}

	assert memcpy_sync(d_latent, latent_f16.data, u64(latent_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ids), moe_ids.data, u64(moe_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_wts), moe_weights.data, u64(moe_weights.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_w_ptrs), d_w1_w_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_sc_ptrs), d_w1_sc_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_w_ptrs), d_w2_w_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_sc_ptrs), d_w2_sc_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_act, act_poison.data, u64(act_poison.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sum, sum_poison.data, u64(sum_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	assert nc_moe_mxfp4_w1_act_f16(d_latent, d_ids, d_w1_w_ptrs, d_w1_sc_ptrs, d_act, i32(rows),
		i32(top_k), i32(num_experts), i32(latent_dim), i32(moe_inter), clamp_scale, stream) == 0
	assert nc_moe_mxfp4_w2_accum_f16(d_act, d_ids, d_wts, d_w2_w_ptrs, d_w2_sc_ptrs, d_sum,
		i32(rows), i32(top_k), i32(num_experts), i32(moe_inter), i32(latent_dim), stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_act_u16 := []u16{len: act_poison.len}
	mut got_sum_u16 := []u16{len: sum_poison.len}
	assert memcpy_sync(got_act_u16.data, d_act, u64(got_act_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_sum_u16.data, d_sum, u64(got_sum_u16.len) * 2, cuda_memcpy_device_to_host) == 0

	for i in 0 .. canary_len {
		assert got_act_u16[act_elems + i] == u16(0x5a5a), 'nc_moe_mxfp4_w1 canary corrupted at ${i}'
		assert got_sum_u16[sum_elems + i] == u16(0x5a5a), 'nc_moe_mxfp4_w2 canary corrupted at ${i}'
	}

	mut got_act_f32 := []f32{len: act_elems}
	for i in 0 .. act_elems {
		got_act_f32[i] = nc_mm_f16_to_f32(got_act_u16[i])
	}
	w1_err := nc_mm_rel_l2_f32(got_act_f32, ref_act, act_elems, 'mxfp4_w1')
	assert w1_err < 2e-3, 'nc_moe_mxfp4_w1_act_f16 rel_l2=${w1_err}'

	mut got_sum_f32 := []f32{len: sum_elems}
	for i in 0 .. sum_elems {
		got_sum_f32[i] = nc_mm_f16_to_f32(got_sum_u16[i])
	}
	w2_err := nc_mm_rel_l2_f32(got_sum_f32, ref_sum, sum_elems, 'mxfp4_w2')
	assert w2_err < 2e-3, 'nc_moe_mxfp4_w2_accum_f16 rel_l2=${w2_err}'
}

fn nc_mm_mxfp4_verify_regime(rows int, top_k int, num_experts int, latent_dim int, moe_inter int) {
	clamp_scale := f32(7.0)
	total_rk := rows * top_k
	w1_bytes_per_row := latent_dim / 2
	w1_sc_per_row := latent_dim / 32
	w2_bytes_per_row := moe_inter / 2
	w2_sc_per_row := moe_inter / 32

	mut latent_f16 := []u16{len: rows * latent_dim}
	mut latent_f32 := []f32{len: rows * latent_dim}
	for i in 0 .. latent_f16.len {
		v := nc_mm_det_f32(i + rows * 7, 13, 0.5)
		latent_f16[i] = nc_mm_f32_to_f16(v)
		latent_f32[i] = nc_mm_f16_to_f32(latent_f16[i])
	}

	mut moe_ids := []i32{len: total_rk}
	mut moe_weights := []f32{len: total_rk}
	for rk in 0 .. total_rk {
		// Leave some experts empty to exercise compaction.
		moe_ids[rk] = i32((rk * 3 + 1) % (num_experts - 1))
		moe_weights[rk] = f32(0.25 + 0.1 * f32(rk % 5))
	}

	fp4_lut := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0,
		-3.0, -4.0, -6.0]

	mut w1_w_host := [][]u8{len: num_experts}
	mut w1_sc_host := [][]u8{len: num_experts}
	mut w2_w_host := [][]u8{len: num_experts}
	mut w2_sc_host := [][]u8{len: num_experts}

	mut d_w1_w_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w1_sc_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w2_w_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w2_sc_list := []voidptr{len: num_experts, init: unsafe { nil }}

	for e in 0 .. num_experts {
		mut w1w := []u8{len: moe_inter * w1_bytes_per_row}
		mut w1s := []u8{len: moe_inter * w1_sc_per_row}
		mut w2w := []u8{len: latent_dim * w2_bytes_per_row}
		mut w2s := []u8{len: latent_dim * w2_sc_per_row}
		for i in 0 .. w1w.len {
			lo := u8((i * 7 + e * 3 + 1) & 15)
			hi := u8((i * 11 + e * 5 + 3) & 15)
			w1w[i] = lo | (hi << 4)
		}
		for i in 0 .. w1s.len {
			w1s[i] = u8(123 + ((i + e) % 3))
		}
		for i in 0 .. w2w.len {
			lo := u8((i * 5 + e * 7 + 2) & 15)
			hi := u8((i * 13 + e * 3 + 5) & 15)
			w2w[i] = lo | (hi << 4)
		}
		for i in 0 .. w2s.len {
			w2s[i] = u8(122 + ((i + e) % 3))
		}
		w1_w_host[e] = w1w
		w1_sc_host[e] = w1s
		w2_w_host[e] = w2w
		w2_sc_host[e] = w2s

		d_w1_w_list[e] = malloc_device(u64(w1w.len)) or { panic(err) }
		d_w1_sc_list[e] = malloc_device(u64(w1s.len)) or { panic(err) }
		d_w2_w_list[e] = malloc_device(u64(w2w.len)) or { panic(err) }
		d_w2_sc_list[e] = malloc_device(u64(w2s.len)) or { panic(err) }
		assert memcpy_sync(d_w1_w_list[e], w1w.data, u64(w1w.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w1_sc_list[e], w1s.data, u64(w1s.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_w_list[e], w2w.data, u64(w2w.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_sc_list[e], w2s.data, u64(w2s.len), cuda_memcpy_host_to_device) == 0
	}
	defer {
		for e in 0 .. num_experts {
			free_device(d_w1_w_list[e])
			free_device(d_w1_sc_list[e])
			free_device(d_w2_w_list[e])
			free_device(d_w2_sc_list[e])
		}
	}

	// CPU reference
	mut ref_act := []f32{len: total_rk * moe_inter}
	mut ref_act_f16 := []f32{len: total_rk * moe_inter}
	for rk in 0 .. total_rk {
		r := rk / top_k
		eid := int(moe_ids[rk])
		for n in 0 .. moe_inter {
			mut acc := f32(0.0)
			for g in 0 .. w1_sc_per_row {
				sc_u8 := w1_sc_host[eid][n * w1_sc_per_row + g]
				sc := math.f32_from_bits(u32(sc_u8) << 23)
				mut gsum := f32(0.0)
				for j in 0 .. 16 {
					b := w1_w_host[eid][n * w1_bytes_per_row + g * 16 + j]
					w0 := fp4_lut[b & 15]
					w1 := fp4_lut[(b >> 4) & 15]
					x0 := latent_f32[r * latent_dim + g * 32 + j * 2]
					x1 := latent_f32[r * latent_dim + g * 32 + j * 2 + 1]
					gsum += w0 * x0 + w1 * x1
				}
				acc += gsum * sc
			}
			mut y := f32(0.0)
			if acc > 0.0 {
				v := clamp_scale * f32(math.tanh(f64(acc / clamp_scale)))
				y = v * v
			}
			ref_act[rk * moe_inter + n] = y
			ref_act_f16[rk * moe_inter + n] = nc_mm_f16_to_f32(nc_mm_f32_to_f16(y))
		}
	}

	mut ref_sum := []f32{len: rows * latent_dim}
	for rk in 0 .. total_rk {
		r := rk / top_k
		eid := int(moe_ids[rk])
		wt := moe_weights[rk]
		for n in 0 .. latent_dim {
			mut acc := f32(0.0)
			for g in 0 .. w2_sc_per_row {
				sc_u8 := w2_sc_host[eid][n * w2_sc_per_row + g]
				sc := math.f32_from_bits(u32(sc_u8) << 23)
				mut gsum := f32(0.0)
				for j in 0 .. 16 {
					b := w2_w_host[eid][n * w2_bytes_per_row + g * 16 + j]
					w0 := fp4_lut[b & 15]
					w1 := fp4_lut[(b >> 4) & 15]
					x0 := ref_act_f16[rk * moe_inter + g * 32 + j * 2]
					x1 := ref_act_f16[rk * moe_inter + g * 32 + j * 2 + 1]
					gsum += w0 * x0 + w1 * x1
				}
				acc += gsum * sc
			}
			ref_sum[r * latent_dim + n] += acc * wt
		}
	}

	d_latent := malloc_device(u64(latent_f16.len) * 2) or { panic(err) }
	d_ids := &i32(malloc_device(u64(moe_ids.len) * 4) or { panic(err) })
	d_wts := &f32(malloc_device(u64(moe_weights.len) * 4) or { panic(err) })
	d_w1_w_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_w1_sc_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_w2_w_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_w2_sc_ptrs := &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) })
	d_act := malloc_device(u64(total_rk * moe_inter) * 2) or { panic(err) }
	d_sum := malloc_device(u64(rows * latent_dim) * 2) or { panic(err) }
	defer {
		free_device(d_latent)
		free_device(voidptr(d_ids))
		free_device(voidptr(d_wts))
		free_device(voidptr(d_w1_w_ptrs))
		free_device(voidptr(d_w1_sc_ptrs))
		free_device(voidptr(d_w2_w_ptrs))
		free_device(voidptr(d_w2_sc_ptrs))
		free_device(d_act)
		free_device(d_sum)
	}

	assert memcpy_sync(d_latent, latent_f16.data, u64(latent_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ids), moe_ids.data, u64(moe_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_wts), moe_weights.data, u64(moe_weights.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_w_ptrs), d_w1_w_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_sc_ptrs), d_w1_sc_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_w_ptrs), d_w2_w_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_sc_ptrs), d_w2_sc_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	assert nc_moe_mxfp4_prewarm_scratch(i32(rows), i32(latent_dim), stream) == 0
	assert nc_moe_mxfp4_w1_act_f16(d_latent, d_ids, d_w1_w_ptrs, d_w1_sc_ptrs, d_act, i32(rows),
		i32(top_k), i32(num_experts), i32(latent_dim), i32(moe_inter), clamp_scale, stream) == 0
	assert nc_moe_mxfp4_w2_accum_f16(d_act, d_ids, d_wts, d_w2_w_ptrs, d_w2_sc_ptrs, d_sum,
		i32(rows), i32(top_k), i32(num_experts), i32(moe_inter), i32(latent_dim), stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_act_u16 := []u16{len: total_rk * moe_inter}
	mut got_sum_u16 := []u16{len: rows * latent_dim}
	assert memcpy_sync(got_act_u16.data, d_act, u64(got_act_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_sum_u16.data, d_sum, u64(got_sum_u16.len) * 2, cuda_memcpy_device_to_host) == 0

	mut got_act_f32 := []f32{len: total_rk * moe_inter}
	for i in 0 .. got_act_f32.len {
		got_act_f32[i] = nc_mm_f16_to_f32(got_act_u16[i])
	}
	w1_err := nc_mm_rel_l2_f32(got_act_f32, ref_act, got_act_f32.len, 'mxfp4_w1_r${rows}')
	assert w1_err < 5e-3, 'nc_moe_mxfp4_w1_act_f16 rows=${rows} rel_l2=${w1_err}'

	mut got_sum_f32 := []f32{len: rows * latent_dim}
	for i in 0 .. got_sum_f32.len {
		got_sum_f32[i] = nc_mm_f16_to_f32(got_sum_u16[i])
	}
	w2_err := nc_mm_rel_l2_f32(got_sum_f32, ref_sum, got_sum_f32.len, 'mxfp4_w2_r${rows}')
	assert w2_err < 5e-3, 'nc_moe_mxfp4_w2_accum_f16 rows=${rows} rel_l2=${w2_err}'
}

fn test_nemochonk_moe_mxfp4_regimes_parity_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// rows=1: fused decode1 path (half-warp & full-warp)
	nc_mm_mxfp4_verify_regime(1, 3, 5, 64, 128)
	// rows=4: graph-safe expert-grouped multi-row decode
	nc_mm_mxfp4_verify_regime(4, 3, 5, 64, 128)
	// rows=64: compacted M=64 active-expert WMMA prefill
	nc_mm_mxfp4_verify_regime(64, 3, 5, 64, 128)
}

@[direct_array_access]
fn nc_mm_verify_router_case(
	rows int,
	hidden_dim int,
	num_experts int,
	top_k int,
	routed_scale f32,
	label string,
) {
	stream := Stream(unsafe { nil })
	canary_n := 16
	canary_i32 := i32(0x5a5a5a5a)
	canary_f32 := f32(12345.25)

	mut x_h := []u16{len: rows * hidden_dim}
	mut gate_h := []u16{len: num_experts * hidden_dim}
	mut bias_h := []f32{len: num_experts}
	for i in 0 .. x_h.len {
		x_h[i] = nc_mm_f32_to_f16(nc_mm_det_f32(i, 7, 0.25))
	}
	for i in 0 .. gate_h.len {
		gate_h[i] = nc_mm_f32_to_f16(nc_mm_det_f32(i, 11, 0.18))
	}
	for e in 0 .. num_experts {
		// Deterministic distinct bias spread avoids razor-thin FP32/FP64 ties.
		bias_h[e] = f32(math.sin(f64(e * 3 + 1) * 0.71) * 0.35)
	}

	// Exact CPU FP64 reference
	mut x_f64 := []f64{len: x_h.len}
	for i in 0 .. x_h.len {
		x_f64[i] = f64(nc_mm_f16_to_f32(x_h[i]))
	}
	mut gate_f64 := []f64{len: gate_h.len}
	for i in 0 .. gate_h.len {
		gate_f64[i] = f64(nc_mm_f16_to_f32(gate_h[i]))
	}
	mut ref_ids := []i32{len: rows * top_k}
	mut ref_wts := []f32{len: rows * top_k}
	mut ref_keys := []f64{len: rows * num_experts}
	mut ref_probs := []f64{len: rows * num_experts}
	for r in 0 .. rows {
		mut items := []NcMmScoredIdx{len: num_experts}
		for e in 0 .. num_experts {
			mut dot := f64(0.0)
			x_base := r * hidden_dim
			g_base := e * hidden_dim
			xp := unsafe { &f64(x_f64.data) + x_base }
			gp := unsafe { &f64(gate_f64.data) + g_base }
			mut d := 0
			unsafe {
				for d + 4 <= hidden_dim {
					dot += xp[d] * gp[d]
					dot += xp[d + 1] * gp[d + 1]
					dot += xp[d + 2] * gp[d + 2]
					dot += xp[d + 3] * gp[d + 3]
					d += 4
				}
				for d < hidden_dim {
					dot += xp[d] * gp[d]
					d++
				}
			}
			p := nc_mm_sigmoid_f64(dot)
			key := p + f64(bias_h[e])
			ref_probs[r * num_experts + e] = p
			ref_keys[r * num_experts + e] = key
			items[e] = NcMmScoredIdx{
				score: key
				idx:   e
			}
		}
		items.sort_with_compare(fn (a &NcMmScoredIdx, b &NcMmScoredIdx) int {
			if a.score > b.score {
				return -1
			}
			if a.score < b.score {
				return 1
			}
			if a.idx < b.idx {
				return -1
			}
			if a.idx > b.idx {
				return 1
			}
			return 0
		})
		mut sum_p := f64(0.0)
		for k in 0 .. top_k {
			eid := items[k].idx
			ref_ids[r * top_k + k] = i32(eid)
			sum_p += ref_probs[r * num_experts + eid]
		}
		inv_sum := f64(routed_scale) / (sum_p + 1e-20)
		for k in 0 .. top_k {
			eid := int(ref_ids[r * top_k + k])
			ref_wts[r * top_k + k] = f32(ref_probs[r * num_experts + eid] * inv_sum)
		}
	}

	out_elems := rows * top_k
	mut ids_poison := []i32{len: out_elems + canary_n, init: i32(-999)}
	mut wts_poison := []f32{len: out_elems + canary_n, init: f32(math.nan())}
	for i in 0 .. canary_n {
		ids_poison[out_elems + i] = canary_i32
		wts_poison[out_elems + i] = canary_f32
	}

	d_x := malloc_device(u64(x_h.len) * 2) or { panic(err) }
	d_gate := malloc_device(u64(gate_h.len) * 2) or { panic(err) }
	d_bias := malloc_device(u64(bias_h.len) * 4) or { panic(err) }
	d_ids := unsafe { &i32(malloc_device(u64(ids_poison.len) * 4) or { panic(err) }) }
	d_wts := unsafe { &f32(malloc_device(u64(wts_poison.len) * 4) or { panic(err) }) }
	defer {
		free_device(d_x)
		free_device(d_gate)
		free_device(d_bias)
		free_device(voidptr(d_ids))
		free_device(voidptr(d_wts))
	}
	assert memcpy_sync(d_x, x_h.data, u64(x_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gate, gate_h.data, u64(gate_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bias, bias_h.data, u64(bias_h.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ids), ids_poison.data, u64(ids_poison.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_wts), wts_poison.data, u64(wts_poison.len) * 4, cuda_memcpy_host_to_device) == 0

	assert nc_router_norm_sigmoid_topk_f32(d_x, d_gate, unsafe { &f32(d_bias) }, d_ids, d_wts,
		i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), routed_scale, stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_ids := []i32{len: ids_poison.len}
	mut got_wts := []f32{len: wts_poison.len}
	assert memcpy_sync(got_ids.data, voidptr(d_ids), u64(got_ids.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_wts.data, voidptr(d_wts), u64(got_wts.len) * 4, cuda_memcpy_device_to_host) == 0

	for i in 0 .. canary_n {
		assert got_ids[out_elems + i] == canary_i32, 'router (${label}) id canary corrupted at ${i}'
		assert got_wts[out_elems + i] == canary_f32, 'router (${label}) wt canary corrupted at ${i}'
	}

	for r in 0 .. rows {
		base := r * top_k
		mut w_sum := f64(0.0)
		mut seen := map[int]bool{}
		for k in 0 .. top_k {
			g := int(got_ids[base + k])
			w := int(ref_ids[base + k])
			assert g >= 0 && g < num_experts, 'router (${label}) invalid eid=${g} at r=${r} k=${k}'
			assert !seen[g], 'router (${label}) duplicate eid=${g} at r=${r}'
			seen[g] = true
			assert !math.is_nan(got_wts[base + k]) && !math.is_inf(got_wts[base + k], 0), 'router (${label}) non-finite weight at r=${r} k=${k}'
			w_sum += f64(got_wts[base + k])
			if g != w {
				gap := math.abs(ref_keys[r * num_experts + g] - ref_keys[r * num_experts + w])
				assert gap < 1e-4, 'router (${label}) r=${r} k=${k}: got=${g} want=${w} key_gap=${gap}'
			}
		}
		assert math.abs(w_sum - f64(routed_scale)) < 1e-3, 'router (${label}) r=${r}: weight sum=${w_sum} != routed_scale=${routed_scale}'
	}
	w_err := nc_mm_rel_l2_f32(got_wts[..out_elems], ref_wts, out_elems, 'router_${label}')
	assert w_err < 2e-3, 'router (${label}) weight rel_l2=${w_err}'
}

fn test_nemochonk_router_all_three_paths_fp64_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// Path 1: rows=1 (scores + 4-warp parallel topk_only) at real NemoChonk 512x3072
	nc_mm_verify_router_case(1, 3072, 512, 8, f32(2.5), 'path1_rows1_512x3072')
	// Path 1 upper boundary: rows=8
	nc_mm_verify_router_case(8, 3072, 512, 8, f32(2.5), 'path1_rows8_512x3072')
	// Path 2: rows=10 (fallback nc_router_norm_sigmoid_topk_f32_kernel) at real 512x3072
	nc_mm_verify_router_case(10, 3072, 512, 8, f32(2.5), 'path2_rows10_512x3072')
	// Path 3: rows=32 (cuBLAS TC GEMM + float4 logits_sigmoid_topk) at real 512x3072
	nc_mm_verify_router_case(32, 3072, 512, 8, f32(2.5), 'path3_rows32_512x3072')
	// Path 3 scalar tail: rows=32, num_experts=67 (non-multiple-of-4)
	nc_mm_verify_router_case(32, 3072, 67, 8, f32(2.0), 'path3_rows32_scalar_tail_67')
}

fn nc_mm_mxfp4_verify_pooled_regime(
	rows int,
	top_k int,
	num_experts int,
	pool_experts int,
	latent_dim int,
	moe_inter int,
	moe_ids []i32,
	label string,
) {
	clamp_scale := f32(7.0)
	total_rk := rows * top_k
	assert moe_ids.len == total_rk
	w1_bytes_per_row := latent_dim / 2
	w1_sc_per_row := latent_dim / 32
	w2_bytes_per_row := moe_inter / 2
	w2_sc_per_row := moe_inter / 32
	canary_n := 16
	canary_u16 := u16(0x5a5a)

	mut latent_f16 := []u16{len: rows * latent_dim}
	mut latent_f32 := []f32{len: rows * latent_dim}
	for i in 0 .. latent_f16.len {
		v := nc_mm_det_f32(i + rows * 7, 13, 0.45)
		latent_f16[i] = nc_mm_f32_to_f16(v)
		latent_f32[i] = nc_mm_f16_to_f32(latent_f16[i])
	}

	mut moe_weights := []f32{len: total_rk}
	for rk in 0 .. total_rk {
		moe_weights[rk] = f32(0.2 + 0.08 * f32(rk % 7))
	}

	mut w1_w_pool := [][]u8{len: pool_experts}
	mut w1_sc_pool := [][]u8{len: pool_experts}
	mut w2_w_pool := [][]u8{len: pool_experts}
	mut w2_sc_pool := [][]u8{len: pool_experts}

	mut d_w1_w_pool := []voidptr{len: pool_experts, init: unsafe { nil }}
	mut d_w1_sc_pool := []voidptr{len: pool_experts, init: unsafe { nil }}
	mut d_w2_w_pool := []voidptr{len: pool_experts, init: unsafe { nil }}
	mut d_w2_sc_pool := []voidptr{len: pool_experts, init: unsafe { nil }}

	for p in 0 .. pool_experts {
		mut w1w := []u8{len: moe_inter * w1_bytes_per_row}
		mut w1s := []u8{len: moe_inter * w1_sc_per_row}
		mut w2w := []u8{len: latent_dim * w2_bytes_per_row}
		mut w2s := []u8{len: latent_dim * w2_sc_per_row}
		for i in 0 .. w1w.len {
			lo := u8((i * 7 + p * 3 + 1) & 15)
			hi := u8((i * 11 + p * 5 + 3) & 15)
			w1w[i] = lo | (hi << 4)
		}
		for i in 0 .. w1s.len {
			w1s[i] = u8(122 + ((i + p) % 4))
		}
		for i in 0 .. w2w.len {
			lo := u8((i * 5 + p * 7 + 2) & 15)
			hi := u8((i * 13 + p * 3 + 5) & 15)
			w2w[i] = lo | (hi << 4)
		}
		for i in 0 .. w2s.len {
			w2s[i] = u8(121 + ((i + p) % 4))
		}
		w1_w_pool[p] = w1w
		w1_sc_pool[p] = w1s
		w2_w_pool[p] = w2w
		w2_sc_pool[p] = w2s
		d_w1_w_pool[p] = malloc_device(u64(w1w.len)) or { panic(err) }
		d_w1_sc_pool[p] = malloc_device(u64(w1s.len)) or { panic(err) }
		d_w2_w_pool[p] = malloc_device(u64(w2w.len)) or { panic(err) }
		d_w2_sc_pool[p] = malloc_device(u64(w2s.len)) or { panic(err) }
		assert memcpy_sync(d_w1_w_pool[p], w1w.data, u64(w1w.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w1_sc_pool[p], w1s.data, u64(w1s.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_w_pool[p], w2w.data, u64(w2w.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_sc_pool[p], w2s.data, u64(w2s.len), cuda_memcpy_host_to_device) == 0
	}
	defer {
		for p in 0 .. pool_experts {
			free_device(d_w1_w_pool[p])
			free_device(d_w1_sc_pool[p])
			free_device(d_w2_w_pool[p])
			free_device(d_w2_sc_pool[p])
		}
	}

	mut w1_w_tbl := []voidptr{len: num_experts, init: unsafe { nil }}
	mut w1_sc_tbl := []voidptr{len: num_experts, init: unsafe { nil }}
	mut w2_w_tbl := []voidptr{len: num_experts, init: unsafe { nil }}
	mut w2_sc_tbl := []voidptr{len: num_experts, init: unsafe { nil }}
	for e in 0 .. num_experts {
		pi := e % pool_experts
		w1_w_tbl[e] = d_w1_w_pool[pi]
		w1_sc_tbl[e] = d_w1_sc_pool[pi]
		w2_w_tbl[e] = d_w2_w_pool[pi]
		w2_sc_tbl[e] = d_w2_sc_pool[pi]
	}

	// Exact CPU reference (FP64 accumulation)
	fp4_lut_f64 := [f64(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0,
		-3.0, -4.0, -6.0]
	mut ue8m0_f64 := []f64{len: 256}
	for s_i in 0 .. 256 {
		ue8m0_f64[s_i] = f64(math.f32_from_bits(u32(s_i) << 23))
	}
	mut latent_f64 := []f64{len: latent_f32.len}
	for i in 0 .. latent_f32.len {
		latent_f64[i] = f64(latent_f32[i])
	}
	mut ref_act := []f32{len: total_rk * moe_inter}
	mut ref_act_f16_f64 := []f64{len: total_rk * moe_inter}
	unsafe {
		lutp := &f64(fp4_lut_f64.data)
		scp_lut := &f64(ue8m0_f64.data)
		latp := &f64(latent_f64.data)
		actp := &f32(ref_act.data)
		act64p := &f64(ref_act_f16_f64.data)
		for rk in 0 .. total_rk {
			r := rk / top_k
			pi := int(moe_ids[rk]) % pool_experts
			w1wp := &u8(w1_w_pool[pi].data)
			w1sp := &u8(w1_sc_pool[pi].data)
			xr := latp + r * latent_dim
			rk_off := rk * moe_inter
			for n in 0 .. moe_inter {
				mut acc := f64(0.0)
				wn := w1wp + n * w1_bytes_per_row
				sn := w1sp + n * w1_sc_per_row
				for g in 0 .. w1_sc_per_row {
					sc := scp_lut[sn[g]]
					mut gsum := f64(0.0)
					wg := wn + g * 16
					xg := xr + g * 32
					mut j := 0
					for j < 16 {
						b0 := wg[j]
						b1 := wg[j + 1]
						b2 := wg[j + 2]
						b3 := wg[j + 3]
						xoff := xg + j * 2
						gsum += lutp[b0 & 15] * xoff[0] + lutp[b0 >> 4] * xoff[1]
						gsum += lutp[b1 & 15] * xoff[2] + lutp[b1 >> 4] * xoff[3]
						gsum += lutp[b2 & 15] * xoff[4] + lutp[b2 >> 4] * xoff[5]
						gsum += lutp[b3 & 15] * xoff[6] + lutp[b3 >> 4] * xoff[7]
						j += 4
					}
					acc += gsum * sc
				}
				mut y := f32(0.0)
				if acc > 0.0 {
					v := f64(clamp_scale) * math.tanh(acc / f64(clamp_scale))
					y = f32(v * v)
				}
				actp[rk_off + n] = y
				act64p[rk_off + n] = f64(nc_mm_f16_to_f32(nc_mm_f32_to_f16(y)))
			}
		}
	}

	mut ref_sum := []f32{len: rows * latent_dim}
	unsafe {
		lutp := &f64(fp4_lut_f64.data)
		scp_lut := &f64(ue8m0_f64.data)
		act64p := &f64(ref_act_f16_f64.data)
		sump := &f32(ref_sum.data)
		for rk in 0 .. total_rk {
			r := rk / top_k
			pi := int(moe_ids[rk]) % pool_experts
			wt := f64(moe_weights[rk])
			w2wp := &u8(w2_w_pool[pi].data)
			w2sp := &u8(w2_sc_pool[pi].data)
			xr := act64p + rk * moe_inter
			sr := sump + r * latent_dim
			for n in 0 .. latent_dim {
				mut acc := f64(0.0)
				wn := w2wp + n * w2_bytes_per_row
				sn := w2sp + n * w2_sc_per_row
				for g in 0 .. w2_sc_per_row {
					sc := scp_lut[sn[g]]
					mut gsum := f64(0.0)
					wg := wn + g * 16
					xg := xr + g * 32
					mut j := 0
					for j < 16 {
						b0 := wg[j]
						b1 := wg[j + 1]
						b2 := wg[j + 2]
						b3 := wg[j + 3]
						xoff := xg + j * 2
						gsum += lutp[b0 & 15] * xoff[0] + lutp[b0 >> 4] * xoff[1]
						gsum += lutp[b1 & 15] * xoff[2] + lutp[b1 >> 4] * xoff[3]
						gsum += lutp[b2 & 15] * xoff[4] + lutp[b2 >> 4] * xoff[5]
						gsum += lutp[b3 & 15] * xoff[6] + lutp[b3 >> 4] * xoff[7]
						j += 4
					}
					acc += gsum * sc
				}
				sr[n] += f32(acc * wt)
			}
		}
	}

	act_elems := total_rk * moe_inter
	sum_elems := rows * latent_dim
	mut act_poison := []u16{len: act_elems + canary_n, init: u16(0x7e00)}
	mut sum_poison := []u16{len: sum_elems + canary_n, init: u16(0x7e00)}
	for i in 0 .. canary_n {
		act_poison[act_elems + i] = canary_u16
		sum_poison[sum_elems + i] = canary_u16
	}

	d_latent := malloc_device(u64(latent_f16.len) * 2) or { panic(err) }
	d_ids := unsafe { &i32(malloc_device(u64(moe_ids.len) * 4) or { panic(err) }) }
	d_wts := unsafe { &f32(malloc_device(u64(moe_weights.len) * 4) or { panic(err) }) }
	d_w1_w_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_w1_sc_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_w2_w_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_w2_sc_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_act := malloc_device(u64(act_poison.len) * 2) or { panic(err) }
	d_sum := malloc_device(u64(sum_poison.len) * 2) or { panic(err) }
	defer {
		free_device(d_latent)
		free_device(voidptr(d_ids))
		free_device(voidptr(d_wts))
		free_device(voidptr(d_w1_w_ptrs))
		free_device(voidptr(d_w1_sc_ptrs))
		free_device(voidptr(d_w2_w_ptrs))
		free_device(voidptr(d_w2_sc_ptrs))
		free_device(d_act)
		free_device(d_sum)
	}

	assert memcpy_sync(d_latent, latent_f16.data, u64(latent_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ids), moe_ids.data, u64(moe_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_wts), moe_weights.data, u64(moe_weights.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_w_ptrs), w1_w_tbl.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_sc_ptrs), w1_sc_tbl.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_w_ptrs), w2_w_tbl.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_sc_ptrs), w2_sc_tbl.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_act, act_poison.data, u64(act_poison.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sum, sum_poison.data, u64(sum_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	assert nc_moe_mxfp4_prewarm_scratch(i32(rows), i32(latent_dim), stream) == 0
	assert nc_moe_mxfp4_w1_act_f16(d_latent, d_ids, d_w1_w_ptrs, d_w1_sc_ptrs, d_act, i32(rows),
		i32(top_k), i32(num_experts), i32(latent_dim), i32(moe_inter), clamp_scale, stream) == 0
	assert nc_moe_mxfp4_w2_accum_f16(d_act, d_ids, d_wts, d_w2_w_ptrs, d_w2_sc_ptrs, d_sum,
		i32(rows), i32(top_k), i32(num_experts), i32(moe_inter), i32(latent_dim), stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_act_u16 := []u16{len: act_poison.len}
	mut got_sum_u16 := []u16{len: sum_poison.len}
	assert memcpy_sync(got_act_u16.data, d_act, u64(got_act_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_sum_u16.data, d_sum, u64(got_sum_u16.len) * 2, cuda_memcpy_device_to_host) == 0

	for i in 0 .. canary_n {
		assert got_act_u16[act_elems + i] == canary_u16, 'mxfp4 (${label}) w1 canary corrupted at ${i}'
		assert got_sum_u16[sum_elems + i] == canary_u16, 'mxfp4 (${label}) w2 canary corrupted at ${i}'
	}

	mut got_act_f32 := []f32{len: act_elems}
	for i in 0 .. act_elems {
		got_act_f32[i] = nc_mm_f16_to_f32(got_act_u16[i])
	}
	w1_err := nc_mm_rel_l2_f32(got_act_f32, ref_act, act_elems, 'mxfp4_w1_${label}')
	assert w1_err < 5e-3, 'mxfp4 w1 (${label}) rel_l2=${w1_err}'

	mut got_sum_f32 := []f32{len: sum_elems}
	for i in 0 .. sum_elems {
		got_sum_f32[i] = nc_mm_f16_to_f32(got_sum_u16[i])
	}
	w2_err := nc_mm_rel_l2_f32(got_sum_f32, ref_sum, sum_elems, 'mxfp4_w2_${label}')
	assert w2_err < 5e-3, 'mxfp4 w2 (${label}) rel_l2=${w2_err}'
}

fn test_nemochonk_moe_mxfp4_real_dims_and_outlier_stress_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// 1. rows=1 decode1<true> (smem path, latent_dim=768, num_groups=24, moe_inter=4096, num_experts=512)
	ids_r1 := [i32(0), 17, 127, 255, 256, 301, 444, 511]
	nc_mm_mxfp4_verify_pooled_regime(1, 8, 512, 8, 768, 4096, ids_r1, 'decode1_smem_true_768x4096')

	// 2. rows=1 decode1<false> (direct global path, latent_dim=24608 > 24576)
	ids_r1_lg := [i32(1)]
	nc_mm_mxfp4_verify_pooled_regime(1, 1, 2, 2, 24608, 32, ids_r1_lg, 'decode1_smem_false_24608x32')

	// 3. rows=7 (16-lane half-warp grouped decode + 256-thread parallel prefix scan over 512 experts)
	mut ids_r7 := []i32{len: 7 * 4}
	seed_eids := [i32(0), 19, 255, 256, 300, 412, 511]
	for rk in 0 .. ids_r7.len {
		ids_r7[rk] = seed_eids[(rk * 3 + rk / 4) % seed_eids.len]
	}
	nc_mm_mxfp4_verify_pooled_regime(7, 4, 512, 8, 768, 4096, ids_r7, 'grouped_r7_768x4096_e512')

	// 4. rows=64 exact W4A16 mma.sync.m16n8k16 prefill (tile_m==32 full tile + tile_m<32 partial tile, eids span 0..511)
	mut ids_r64 := []i32{len: 64}
	for r in 0 .. 64 {
		if r < 40 {
			ids_r64[r] = i32(317) // 40 rows -> 1 full tile (32) + 1 partial tile (8) in second 256-expert scan chunk
		} else {
			ids_r64[r] = i32((r - 40) * 21 % 512)
		}
	}
	nc_mm_mxfp4_verify_pooled_regime(64, 1, 512, 8, 768, 4096, ids_r64, 'wmma_r64_768x4096_e512')
}

fn test_nemochonk_moe_mxfp4_w4a16_outlier_and_clamp_stress_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	rows := 64
	top_k := 2
	num_experts := 8
	latent_dim := 768
	moe_inter := 256
	clamp_scale := f32(7.0)
	total_rk := rows * top_k
	w1_bytes_per_row := latent_dim / 2
	w1_sc_per_row := latent_dim / 32
	w2_bytes_per_row := moe_inter / 2
	w2_sc_per_row := moe_inter / 32
	canary_n := 16
	canary_u16 := u16(0x5a5a)

	// Inject 10x activation outliers (up to +/-12.0 vs normal ~0.3) that destroy W4A4 activations!
	mut latent_f16 := []u16{len: rows * latent_dim}
	mut latent_f32 := []f32{len: rows * latent_dim}
	for r in 0 .. rows {
		for k in 0 .. latent_dim {
			mut v := nc_mm_det_f32(r * 31 + k, 17, 0.3)
			if k == 0 || k == 33 || k == 127 || k == 511 {
				v = if ((r + k) & 1) == 0 { f32(12.0) } else { f32(-12.0) }
			}
			latent_f16[r * latent_dim + k] = nc_mm_f32_to_f16(v)
			latent_f32[r * latent_dim + k] = nc_mm_f16_to_f32(latent_f16[r * latent_dim + k])
		}
	}

	mut moe_ids := []i32{len: total_rk}
	mut moe_weights := []f32{len: total_rk}
	for rk in 0 .. total_rk {
		moe_ids[rk] = i32((rk * 3 + 1) % num_experts)
		moe_weights[rk] = f32(0.35 + 0.1 * f32(rk % 4))
	}

	mut w1_w_host := [][]u8{len: num_experts}
	mut w1_sc_host := [][]u8{len: num_experts}
	mut w2_w_host := [][]u8{len: num_experts}
	mut w2_sc_host := [][]u8{len: num_experts}
	mut d_w1_w_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w1_sc_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w2_w_list := []voidptr{len: num_experts, init: unsafe { nil }}
	mut d_w2_sc_list := []voidptr{len: num_experts, init: unsafe { nil }}
	for e in 0 .. num_experts {
		mut w1w := []u8{len: moe_inter * w1_bytes_per_row}
		mut w1s := []u8{len: moe_inter * w1_sc_per_row}
		mut w2w := []u8{len: latent_dim * w2_bytes_per_row}
		mut w2s := []u8{len: latent_dim * w2_sc_per_row}
		for i in 0 .. w1w.len {
			lo := u8((i * 7 + e * 5 + 1) & 15)
			hi := u8((i * 11 + e * 3 + 7) & 15)
			w1w[i] = lo | (hi << 4)
		}
		for i in 0 .. w1s.len {
			// Span wide UE8M0 scales (2^-7 to 2^+1) to stress scale application under outliers
			w1s[i] = u8(120 + ((i * 3 + e) % 9))
		}
		// Force row 0 & row 1 of every expert to have large positive weights/scale on outlier col 0
		// so both saturating positive and negative clamped_squared_relu branches are strongly exercised.
		for j in 0 .. 16 {
			w1w[0 * w1_bytes_per_row + j] = u8(0x77)
			w1w[1 * w1_bytes_per_row + j] = u8(0xFF)
		}
		w1s[0 * w1_sc_per_row] = u8(128)
		w1s[1 * w1_sc_per_row] = u8(128)
		for i in 0 .. w2w.len {
			lo := u8((i * 5 + e * 11 + 2) & 15)
			hi := u8((i * 13 + e * 3 + 9) & 15)
			w2w[i] = lo | (hi << 4)
		}
		for i in 0 .. w2s.len {
			w2s[i] = u8(118 + ((i * 5 + e) % 7))
		}
		w1_w_host[e] = w1w
		w1_sc_host[e] = w1s
		w2_w_host[e] = w2w
		w2_sc_host[e] = w2s
		d_w1_w_list[e] = malloc_device(u64(w1w.len)) or { panic(err) }
		d_w1_sc_list[e] = malloc_device(u64(w1s.len)) or { panic(err) }
		d_w2_w_list[e] = malloc_device(u64(w2w.len)) or { panic(err) }
		d_w2_sc_list[e] = malloc_device(u64(w2s.len)) or { panic(err) }
		assert memcpy_sync(d_w1_w_list[e], w1w.data, u64(w1w.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w1_sc_list[e], w1s.data, u64(w1s.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_w_list[e], w2w.data, u64(w2w.len), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2_sc_list[e], w2s.data, u64(w2s.len), cuda_memcpy_host_to_device) == 0
	}
	defer {
		for e in 0 .. num_experts {
			free_device(d_w1_w_list[e])
			free_device(d_w1_sc_list[e])
			free_device(d_w2_w_list[e])
			free_device(d_w2_sc_list[e])
		}
	}

	fp4_lut_f64 := [f64(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0,
		-3.0, -4.0, -6.0]
	mut ue8m0_f64 := []f64{len: 256}
	for s_i in 0 .. 256 {
		ue8m0_f64[s_i] = f64(math.f32_from_bits(u32(s_i) << 23))
	}
	mut latent_f64 := []f64{len: latent_f32.len}
	for i in 0 .. latent_f32.len {
		latent_f64[i] = f64(latent_f32[i])
	}
	mut ref_act := []f32{len: total_rk * moe_inter}
	mut ref_act_f16_f64 := []f64{len: total_rk * moe_inter}
	mut count_zero := 0
	mut count_sat := 0
	unsafe {
		lutp := &f64(fp4_lut_f64.data)
		scp_lut := &f64(ue8m0_f64.data)
		latp := &f64(latent_f64.data)
		actp := &f32(ref_act.data)
		act64p := &f64(ref_act_f16_f64.data)
		for rk in 0 .. total_rk {
			r := rk / top_k
			eid := int(moe_ids[rk])
			w1wp := &u8(w1_w_host[eid].data)
			w1sp := &u8(w1_sc_host[eid].data)
			xr := latp + r * latent_dim
			rk_off := rk * moe_inter
			for n in 0 .. moe_inter {
				mut acc := f64(0.0)
				wn := w1wp + n * w1_bytes_per_row
				sn := w1sp + n * w1_sc_per_row
				for g in 0 .. w1_sc_per_row {
					sc := scp_lut[sn[g]]
					mut gsum := f64(0.0)
					wg := wn + g * 16
					xg := xr + g * 32
					mut j := 0
					for j < 16 {
						b0 := wg[j]
						b1 := wg[j + 1]
						b2 := wg[j + 2]
						b3 := wg[j + 3]
						xoff := xg + j * 2
						gsum += lutp[b0 & 15] * xoff[0] + lutp[b0 >> 4] * xoff[1]
						gsum += lutp[b1 & 15] * xoff[2] + lutp[b1 >> 4] * xoff[3]
						gsum += lutp[b2 & 15] * xoff[4] + lutp[b2 >> 4] * xoff[5]
						gsum += lutp[b3 & 15] * xoff[6] + lutp[b3 >> 4] * xoff[7]
						j += 4
					}
					acc += gsum * sc
				}
				mut y := f32(0.0)
				if acc <= 0.0 {
					count_zero++
				} else {
					v := f64(clamp_scale) * math.tanh(acc / f64(clamp_scale))
					y = f32(v * v)
					if y > clamp_scale * clamp_scale * f32(0.95) {
						count_sat++
					}
				}
				actp[rk_off + n] = y
				act64p[rk_off + n] = f64(nc_mm_f16_to_f32(nc_mm_f32_to_f16(y)))
			}
		}
	}
	assert count_zero > 0, 'positive control: stress test must exercise negative clamped_squared_relu branch'
	assert count_sat > 0, 'positive control: stress test must exercise saturating clamped_squared_relu branch'

	mut ref_sum := []f32{len: rows * latent_dim}
	unsafe {
		lutp := &f64(fp4_lut_f64.data)
		scp_lut := &f64(ue8m0_f64.data)
		act64p := &f64(ref_act_f16_f64.data)
		sump := &f32(ref_sum.data)
		for rk in 0 .. total_rk {
			r := rk / top_k
			eid := int(moe_ids[rk])
			wt := f64(moe_weights[rk])
			w2wp := &u8(w2_w_host[eid].data)
			w2sp := &u8(w2_sc_host[eid].data)
			xr := act64p + rk * moe_inter
			sr := sump + r * latent_dim
			for n in 0 .. latent_dim {
				mut acc := f64(0.0)
				wn := w2wp + n * w2_bytes_per_row
				sn := w2sp + n * w2_sc_per_row
				for g in 0 .. w2_sc_per_row {
					sc := scp_lut[sn[g]]
					mut gsum := f64(0.0)
					wg := wn + g * 16
					xg := xr + g * 32
					mut j := 0
					for j < 16 {
						b0 := wg[j]
						b1 := wg[j + 1]
						b2 := wg[j + 2]
						b3 := wg[j + 3]
						xoff := xg + j * 2
						gsum += lutp[b0 & 15] * xoff[0] + lutp[b0 >> 4] * xoff[1]
						gsum += lutp[b1 & 15] * xoff[2] + lutp[b1 >> 4] * xoff[3]
						gsum += lutp[b2 & 15] * xoff[4] + lutp[b2 >> 4] * xoff[5]
						gsum += lutp[b3 & 15] * xoff[6] + lutp[b3 >> 4] * xoff[7]
						j += 4
					}
					acc += gsum * sc
				}
				sr[n] += f32(acc * wt)
			}
		}
	}

	act_elems := total_rk * moe_inter
	sum_elems := rows * latent_dim
	mut act_poison := []u16{len: act_elems + canary_n, init: u16(0x7e00)}
	mut sum_poison := []u16{len: sum_elems + canary_n, init: u16(0x7e00)}
	for i in 0 .. canary_n {
		act_poison[act_elems + i] = canary_u16
		sum_poison[sum_elems + i] = canary_u16
	}

	d_latent := malloc_device(u64(latent_f16.len) * 2) or { panic(err) }
	d_ids := unsafe { &i32(malloc_device(u64(moe_ids.len) * 4) or { panic(err) }) }
	d_wts := unsafe { &f32(malloc_device(u64(moe_weights.len) * 4) or { panic(err) }) }
	d_w1_w_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_w1_sc_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_w2_w_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_w2_sc_ptrs := unsafe { &voidptr(malloc_device(u64(num_experts) * sizeof(voidptr)) or { panic(err) }) }
	d_act := malloc_device(u64(act_poison.len) * 2) or { panic(err) }
	d_sum := malloc_device(u64(sum_poison.len) * 2) or { panic(err) }
	defer {
		free_device(d_latent)
		free_device(voidptr(d_ids))
		free_device(voidptr(d_wts))
		free_device(voidptr(d_w1_w_ptrs))
		free_device(voidptr(d_w1_sc_ptrs))
		free_device(voidptr(d_w2_w_ptrs))
		free_device(voidptr(d_w2_sc_ptrs))
		free_device(d_act)
		free_device(d_sum)
	}
	assert memcpy_sync(d_latent, latent_f16.data, u64(latent_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ids), moe_ids.data, u64(moe_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_wts), moe_weights.data, u64(moe_weights.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_w_ptrs), d_w1_w_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w1_sc_ptrs), d_w1_sc_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_w_ptrs), d_w2_w_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_w2_sc_ptrs), d_w2_sc_list.data, u64(num_experts) * sizeof(voidptr),
		cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_act, act_poison.data, u64(act_poison.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sum, sum_poison.data, u64(sum_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	assert nc_moe_mxfp4_prewarm_scratch(i32(rows), i32(latent_dim), stream) == 0
	assert nc_moe_mxfp4_w1_act_f16(d_latent, d_ids, d_w1_w_ptrs, d_w1_sc_ptrs, d_act, i32(rows),
		i32(top_k), i32(num_experts), i32(latent_dim), i32(moe_inter), clamp_scale, stream) == 0
	assert nc_moe_mxfp4_w2_accum_f16(d_act, d_ids, d_wts, d_w2_w_ptrs, d_w2_sc_ptrs, d_sum,
		i32(rows), i32(top_k), i32(num_experts), i32(moe_inter), i32(latent_dim), stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_act_u16 := []u16{len: act_poison.len}
	mut got_sum_u16 := []u16{len: sum_poison.len}
	assert memcpy_sync(got_act_u16.data, d_act, u64(got_act_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_sum_u16.data, d_sum, u64(got_sum_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_n {
		assert got_act_u16[act_elems + i] == canary_u16, 'mxfp4 outlier w1 canary corrupted at ${i}'
		assert got_sum_u16[sum_elems + i] == canary_u16, 'mxfp4 outlier w2 canary corrupted at ${i}'
	}

	max_clamp := clamp_scale * clamp_scale + f32(0.05)
	mut got_act_f32 := []f32{len: act_elems}
	for i in 0 .. act_elems {
		v := nc_mm_f16_to_f32(got_act_u16[i])
		assert v >= 0.0 && v <= max_clamp, 'mxfp4 clamped_squared_relu out of bounds at ${i}: ${v}'
		if ref_act[i] == 0.0 {
			assert v == 0.0, 'mxfp4 clamped_squared_relu expected exact 0.0 at ${i}, got ${v}'
		}
		got_act_f32[i] = v
	}
	w1_err := nc_mm_rel_l2_f32(got_act_f32, ref_act, act_elems, 'mxfp4_outlier_w1')
	assert w1_err < 5e-3, 'mxfp4 W4A16 outlier stress w1 rel_l2=${w1_err} (W4A4 regression guard!)'

	mut got_sum_f32 := []f32{len: sum_elems}
	for i in 0 .. sum_elems {
		got_sum_f32[i] = nc_mm_f16_to_f32(got_sum_u16[i])
	}
	w2_err := nc_mm_rel_l2_f32(got_sum_f32, ref_sum, sum_elems, 'mxfp4_outlier_w2')
	assert w2_err < 5e-3, 'mxfp4 W4A16 outlier stress w2 rel_l2=${w2_err} (W4A4 regression guard!)'
}
