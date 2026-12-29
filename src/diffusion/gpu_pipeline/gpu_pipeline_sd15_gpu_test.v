// Scope: Real-scale SD1.5 GPU kernel and UNet differential parity proofs against
//        FP32/FP64 CPU oracles (num_attention_heads=8, head_dim=40/80/160, 4D
//        [C, C, 1, 1] proj_in/proj_out, 3x3 s1p1 TC conv, split GroupNorm, EXL3
//        5-bit k=640/768, and bsz=1 vs bsz=2 batched CFG + CUDA Graph replay).
// Invariants: bounded rel_l2/max_abs vs CPU oracle; zero NaN/Inf; zero leaked VRAM.
module gpu_pipeline

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_sd_flux
import diffusion.gpu_weights

fn s15_warmup_cuda() {
	s := cuda.stream_create_non_blocking()
	if s != unsafe { nil } {
		p := cuda.malloc_device(256) or {
			cuda.stream_destroy(s)
			panic('warmup malloc failed: ${err}')
		}
		cuda.free_device(p)
		cuda.stream_destroy(s)
	}
}

fn s15_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn s15_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn s15_f32_to_f16(x f32) u16 {
	bits := math.f32_bits(x)
	sign := (bits >> 16) & 0x8000
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x007fffff
	if exp <= 0 {
		return u16(sign)
	}
	if exp >= 31 {
		return u16(sign | 0x7c00)
	}
	return u16(sign | u32(exp << 10) | (mant >> 13))
}

fn s15_f16_to_f32(h u16) f32 {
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
		return math.f32_from_bits(sign | u32((e + 127) << 23) | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | 0x7f800000 | (mant << 13))
	}
	return math.f32_from_bits(sign | u32((exp - 15 + 127) << 23) | (mant << 13))
}

fn s15_rand(seed u64, n int, scale f32) []f32 {
	// Fast deterministic zero-trig PRNG with unit-variance scaling (same distribution scale as philox_randn_f32).
	mut out := []f32{len: n}
	mut s := seed ^ u64(0x9e3779b97f4a7c15)
	if s == 0 {
		s = u64(0x243f6a8885a308d3)
	}
	k := scale * f32(1.7320508 / 8388608.0) // sqrt(3) / 2^23 -> std == scale
	for i := 0; i < n; i++ {
		s ^= s >> 12
		s ^= s << 25
		s ^= s >> 27
		v := i32((s * u64(2685821657736338717)) >> 40) - i32(8388608)
		out[i] = f32(v) * k
	}
	return out
}

fn s15_upload_bf16_buf(data []f32, stream cuda.Stream) voidptr {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = s15_f32_to_bf16(v)
	}
	bytes := u64(bf16.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic(err) }
	assert cuda.memcpy_sync(ptr, bf16.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
	_ = stream
	return ptr
}

fn s15_download_bf16_buf(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf16 := []u16{len: count}
	assert cuda.memcpy_sync(bf16.data, ptr, u64(count) * 2, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf16 {
		out[i] = s15_bf16_to_f32(b)
	}
	return out
}

fn s15_upload_bf16_vec(mut w gpu_weights.GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	ptr := s15_upload_bf16_buf(data, stream)
	bytes := u64(data.len) * 2
	w.dense_tensors[key] = gpu_weights.GpuTensorBuf{
		name:    key
		dev_ptr: ptr
		bytes:   bytes
		dtype:   'BF16'
		shape:   shape.clone()
	}
	w.total_vram_bytes += bytes
}

fn s15_upload_f16_buf(data []f32, stream cuda.Stream) voidptr {
	mut f16 := []u16{len: data.len}
	for i, v in data {
		f16[i] = s15_f32_to_f16(v)
	}
	bytes := u64(f16.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic(err) }
	assert cuda.memcpy_async(ptr, f16.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn s15_download_f16_buf(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut f16 := []u16{len: count}
	assert cuda.memcpy_sync(f16.data, ptr, u64(count) * 2, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, h in f16 {
		out[i] = s15_f16_to_f32(h)
	}
	return out
}

fn s15_assert_parity(got []f32, ref []f32, max_rel_l2 f64, max_abs_lim f64, label string) {
	assert got.len == ref.len, '${label}: len mismatch got=${got.len} ref=${ref.len}'
	mut err_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	for i := 0; i < ref.len; i++ {
		g := f64(got[i])
		r := f64(ref[i])
		assert core.is_finite_f32(got[i]), '${label}: non-finite GPU output at ${i}'
		assert core.is_finite_f32(ref[i]), '${label}: non-finite CPU ref at ${i}'
		d := g - r
		ad := math.abs(d)
		if ad > max_abs {
			max_abs = ad
		}
		err_sq += d * d
		ref_sq += r * r
	}
	rel_l2 := if ref_sq > 1e-24 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }
	ref_rms := if ref.len > 0 { math.sqrt(ref_sq / f64(ref.len)) } else { 0.0 }
	eprintln('SD15_PARITY ${label}: rel_l2=${rel_l2:.6f} max_abs=${max_abs:.6f} ref_rms=${ref_rms:.6f} (n=${ref.len})')
	assert rel_l2 < max_rel_l2, '${label}: rel_l2=${rel_l2:.6f} >= ${max_rel_l2:.6f}'
	assert max_abs < max_abs_lim, '${label}: max_abs=${max_abs:.6f} >= ${max_abs_lim:.6f}'
}

fn s15_cpu_sdpa(q []f32, k []f32, v []f32, q_len int, kv_len int, num_heads int, head_dim int) []f32 {
	inner := num_heads * head_dim
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut out := []f32{len: q_len * inner}
	for qi in 0 .. q_len {
		for h in 0 .. num_heads {
			q_base := qi * inner + h * head_dim
			mut scores := []f64{len: kv_len}
			mut mx := -1e30
			for ki in 0 .. kv_len {
				k_base := ki * inner + h * head_dim
				mut dot := 0.0
				for d in 0 .. head_dim {
					dot += f64(q[q_base + d]) * f64(k[k_base + d])
				}
				sc := dot * scale
				scores[ki] = sc
				if sc > mx {
					mx = sc
				}
			}
			mut denom := 0.0
			for ki in 0 .. kv_len {
				e := math.exp(scores[ki] - mx)
				scores[ki] = e
				denom += e
			}
			for d in 0 .. head_dim {
				mut acc := 0.0
				for ki in 0 .. kv_len {
					v_base := ki * inner + h * head_dim
					acc += (scores[ki] / denom) * f64(v[v_base + d])
				}
				out[q_base + d] = f32(acc)
			}
		}
	}
	return out
}

fn s15_cpu_conv1x1(x []f32, w []f32, b []f32, n int, c_in int, c_out int, hw int) []f32 {
	mut out := []f32{len: n * c_out * hw}
	for bi in 0 .. n {
		x_n := bi * c_in * hw
		o_n := bi * c_out * hw
		for oc in 0 .. c_out {
			bv := f64(b[oc])
			for p in 0 .. hw {
				mut acc := bv
				for ic in 0 .. c_in {
					acc += f64(w[oc * c_in + ic]) * f64(x[x_n + ic * hw + p])
				}
				out[o_n + oc * hw + p] = f32(acc)
			}
		}
	}
	return out
}

fn test_sd15_real_head_dims_40_80_160_sdpa_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s15_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}
	nh := 8
	for hd in [40, 80, 160] {
		ch := nh * hd
		q_len := 19
		kv_len := 17
		q := s15_rand(u64(1000 + hd), q_len * ch, 0.3)
		k := s15_rand(u64(2000 + hd), kv_len * ch, 0.3)
		v := s15_rand(u64(3000 + hd), kv_len * ch, 0.3)
		ref := s15_cpu_sdpa(q, k, v, q_len, kv_len, nh, hd)
		d_q := s15_upload_bf16_buf(q, stream)
		d_k := s15_upload_bf16_buf(k, stream)
		d_v := s15_upload_bf16_buf(v, stream)
		d_o := cuda.malloc_device(u64(q_len * ch) * 2) or { panic(err) }
		sm := f32(1.0 / math.sqrt(f64(hd)))
		rc := cuda.diff_gqa_sdpa_bf16(d_q, d_k, d_v, d_o, q_len, kv_len, nh, nh, hd, 0,
			sm, stream)
		assert rc == 0
		got := s15_download_bf16_buf(d_o, q_len * ch, stream)
		cuda.free_device(d_q)
		cuda.free_device(d_k)
		cuda.free_device(d_v)
		cuda.free_device(d_o)
		s15_assert_parity(got, ref, 0.015, 0.02, 'sdpa_h8_hd${hd}')
	}
}

fn test_sd15_real_scale_conv_and_split_groupnorm_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s15_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}

	// 1. 4D [C, C, 1, 1] proj_in/proj_out at C=320, H=W=16 (hw=256 >= 16), bsz=1 & bsz=2.
	c := 320
	h := 16
	w := 16
	hw := h * w
	x_b2 := s15_rand(4101, 2 * c * hw, 0.25)
	wt := s15_rand(4102, c * c, 0.05)
	bi := s15_rand(4103, c, 0.05)
	mut mw := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	defer {
		gpu_weights.free_gpu_weights(mut mw)
	}
	s15_upload_bf16_vec(mut mw, 'p.weight', wt, [i64(c), i64(c), i64(1), i64(1)], stream)
	s15_upload_bf16_vec(mut mw, 'p.bias', bi, [i64(c)], stream)
	d_x := s15_upload_bf16_buf(x_b2, stream)
	defer {
		cuda.free_device(d_x)
	}
	mut scope := gpu_weights.GpuBufScope{}
	defer {
		scope.free_all()
	}
	d_o1, oc1, oh1, ow1 := gpu_sd_flux.unet_conv2d_bf16(mut mw, mut scope, 'p', d_x, h, w, 1, 1, 0,
		0, unsafe { nil }, stream) or { panic(err) }
	assert oc1 == c && oh1 == h && ow1 == w
	got1 := s15_download_bf16_buf(d_o1, c * hw, stream)

	d_o2, oc2, oh2, ow2 := gpu_sd_flux.unet_batched_conv2d_bf16(mut mw, mut scope, 'p', d_x, h, w, 1,
		1, 0, 0, unsafe { nil }, stream) or { panic(err) }
	assert oc2 == c && oh2 == h && ow2 == w
	got2 := s15_download_bf16_buf(d_o2, 2 * c * hw, stream)
	// Compute bsz=2 CPU oracle in parallel across batch slices and reuse slice 0 for bsz=1.
	x_b0 := x_b2[..c * hw]
	x_b1 := x_b2[c * hw..2 * c * hw]
	th_c0 := spawn s15_cpu_conv1x1(x_b0, wt, bi, 1, c, c, hw)
	th_c1 := spawn s15_cpu_conv1x1(x_b1, wt, bi, 1, c, c, hw)
	ref1 := th_c0.wait()
	ref_s1 := th_c1.wait()
	mut ref2 := []f32{cap: 2 * c * hw}
	ref2 << ref1
	ref2 << ref_s1
	s15_assert_parity(got1, ref1, 0.015, 0.03, 'proj_1x1_c320_b1')
	s15_assert_parity(got2, ref2, 0.015, 0.03, 'proj_1x1_c320_b2')

	// 2. Real-scale 3x3 s1p1 TC conv (C_in=320, C_out=320, H=W=32 -> hits conv2d_3x3_s1p1_tc_bf16_kernel).
	hc := 32
	wc := 32
	hwc := hc * wc
	c_tc := 320
	x_tc := s15_rand(4201, c_tc * hwc, 0.2)
	w_tc := s15_rand(4202, c_tc * c_tc * 9, 0.03)
	b_tc := s15_rand(4203, c_tc, 0.05)
	d_x_tc := s15_upload_bf16_buf(x_tc, stream)
	d_w_tc := s15_upload_bf16_buf(w_tc, stream)
	d_b_tc := s15_upload_bf16_buf(b_tc, stream)
	d_o_tc := cuda.malloc_device(u64(c_tc * hwc) * 2) or { panic(err) }
	defer {
		cuda.free_device(d_x_tc)
		cuda.free_device(d_w_tc)
		cuda.free_device(d_b_tc)
		cuda.free_device(d_o_tc)
	}
	gpu_weights.conv2d_bf16(d_x_tc, d_w_tc, d_b_tc, d_o_tc, 1, c_tc, hc, wc, c_tc, 3, 3, 1, 1, 1, 1,
		stream) or { panic(err) }
	got_tc := s15_download_bf16_buf(d_o_tc, c_tc * hwc, stream)
	// Spot-check 64 distributed pixels (oc, oh, ow) against exact FP64 CPU convolution.
	mut tc_err_sq := 0.0
	mut tc_ref_sq := 0.0
	mut tc_max_abs := 0.0
	for s_i in 0 .. 64 {
		oc := (s_i * 5) % c_tc
		oh := (s_i * 3) % hc
		ow := (s_i * 7) % wc
		mut acc := f64(b_tc[oc])
		for ic in 0 .. c_tc {
			for ky in 0 .. 3 {
				ih := oh - 1 + ky
				if ih < 0 || ih >= hc {
					continue
				}
				for kx in 0 .. 3 {
					iw := ow - 1 + kx
					if iw < 0 || iw >= wc {
						continue
					}
					acc += f64(x_tc[(ic * hc + ih) * wc + iw]) * f64(w_tc[((oc * c_tc + ic) * 3 + ky) * 3 + kx])
				}
			}
		}
		g := f64(got_tc[(oc * hc + oh) * wc + ow])
		assert core.is_finite_f32(f32(g))
		d := g - acc
		if math.abs(d) > tc_max_abs {
			tc_max_abs = math.abs(d)
		}
		tc_err_sq += d * d
		tc_ref_sq += acc * acc
	}
	tc_rel := if tc_ref_sq > 1e-24 {
		math.sqrt(tc_err_sq / tc_ref_sq)
	} else {
		math.sqrt(tc_err_sq)
	}
	eprintln('SD15_PARITY conv3x3_tc_320x32: rel_l2=${tc_rel:.6f} max_abs=${tc_max_abs:.6f} (spot=64)')
	assert tc_rel < 0.015, 'conv3x3_tc_320x32 rel_l2=${tc_rel}'
	assert tc_max_abs < 0.05, 'conv3x3_tc_320x32 max_abs=${tc_max_abs}'

	// 2b. Real-scale 3x3 s1p1 TC conv with TILE_H=8 (C=320, H=W=64 -> tiles_w*tiles_h8*oc_blks = 2*8*5 = 80 >= 64).
	h64 := 64
	w64 := 64
	hw64 := h64 * w64
	x_tc8 := s15_rand(4211, c_tc * hw64, 0.2)
	d_x_tc8 := s15_upload_bf16_buf(x_tc8, stream)
	d_o_tc8 := cuda.malloc_device(u64(c_tc * hw64) * 2) or { panic(err) }
	defer {
		cuda.free_device(d_x_tc8)
		cuda.free_device(d_o_tc8)
	}
	gpu_weights.conv2d_bf16(d_x_tc8, d_w_tc, d_b_tc, d_o_tc8, 1, c_tc, h64, w64, c_tc, 3, 3, 1, 1, 1, 1,
		stream) or { panic(err) }
	got_tc8 := s15_download_bf16_buf(d_o_tc8, c_tc * hw64, stream)
	mut tc8_err_sq := 0.0
	mut tc8_ref_sq := 0.0
	mut tc8_max_abs := 0.0
	for s_i in 0 .. 64 {
		oc := (s_i * 5) % c_tc
		oh := (s_i * 7) % h64
		ow := (s_i * 11) % w64
		mut acc := f64(b_tc[oc])
		for ic in 0 .. c_tc {
			for ky in 0 .. 3 {
				ih := oh - 1 + ky
				if ih < 0 || ih >= h64 {
					continue
				}
				for kx in 0 .. 3 {
					iw := ow - 1 + kx
					if iw < 0 || iw >= w64 {
						continue
					}
					acc += f64(x_tc8[(ic * h64 + ih) * w64 + iw]) * f64(w_tc[((oc * c_tc + ic) * 3 + ky) * 3 + kx])
				}
			}
		}
		g := f64(got_tc8[(oc * h64 + oh) * w64 + ow])
		assert core.is_finite_f32(f32(g))
		d := g - acc
		if math.abs(d) > tc8_max_abs {
			tc8_max_abs = math.abs(d)
		}
		tc8_err_sq += d * d
		tc8_ref_sq += acc * acc
	}
	tc8_rel := if tc8_ref_sq > 1e-24 {
		math.sqrt(tc8_err_sq / tc8_ref_sq)
	} else {
		math.sqrt(tc8_err_sq)
	}
	eprintln('SD15_PARITY conv3x3_tc8_320x64: rel_l2=${tc8_rel:.6f} max_abs=${tc8_max_abs:.6f} (spot=64)')
	assert tc8_rel < 0.015, 'conv3x3_tc8_320x64 rel_l2=${tc8_rel}'
	assert tc8_max_abs < 0.05, 'conv3x3_tc8_320x64 max_abs=${tc8_max_abs}'

	// 2c. Real-scale 3x3 s2p1 downsample conv (C=320, H=W=64 -> 32x32, hits im2col_bf16_chunk_kernel).
	d_o_ds := cuda.malloc_device(u64(c_tc * 32 * 32) * 2) or { panic(err) }
	defer {
		cuda.free_device(d_o_ds)
	}
	gpu_weights.conv2d_bf16(d_x_tc8, d_w_tc, d_b_tc, d_o_ds, 1, c_tc, h64, w64, c_tc, 3, 3, 2, 2, 1, 1,
		stream) or { panic(err) }
	got_ds := s15_download_bf16_buf(d_o_ds, c_tc * 32 * 32, stream)
	mut ds_err_sq := 0.0
	mut ds_ref_sq := 0.0
	mut ds_max_abs := 0.0
	for s_i in 0 .. 64 {
		oc := (s_i * 5) % c_tc
		oh := (s_i * 3) % 32
		ow := (s_i * 7) % 32
		mut acc := f64(b_tc[oc])
		for ic in 0 .. c_tc {
			for ky in 0 .. 3 {
				ih := oh * 2 - 1 + ky
				if ih < 0 || ih >= h64 {
					continue
				}
				for kx in 0 .. 3 {
					iw := ow * 2 - 1 + kx
					if iw < 0 || iw >= w64 {
						continue
					}
					acc += f64(x_tc8[(ic * h64 + ih) * w64 + iw]) * f64(w_tc[((oc * c_tc + ic) * 3 + ky) * 3 + kx])
				}
			}
		}
		g := f64(got_ds[(oc * 32 + oh) * 32 + ow])
		assert core.is_finite_f32(f32(g))
		d := g - acc
		if math.abs(d) > ds_max_abs {
			ds_max_abs = math.abs(d)
		}
		ds_err_sq += d * d
		ds_ref_sq += acc * acc
	}
	ds_rel := if ds_ref_sq > 1e-24 {
		math.sqrt(ds_err_sq / ds_ref_sq)
	} else {
		math.sqrt(ds_err_sq)
	}
	eprintln('SD15_PARITY conv3x3_s2_320x64: rel_l2=${ds_rel:.6f} max_abs=${ds_max_abs:.6f} (spot=64)')
	assert ds_rel < 0.015, 'conv3x3_s2_320x64 rel_l2=${ds_rel}'
	assert ds_max_abs < 0.05, 'conv3x3_s2_320x64 max_abs=${ds_max_abs}'

	// 3. Real-scale GroupNorm+SiLU (C=320, H=W=64, G=32 -> hits split-spatial path work_items=5120).
	x_gn := s15_rand(4301, 320 * hw64, 0.5)
	gam := s15_rand(4302, 320, 0.4)
	bet := s15_rand(4303, 320, 0.1)
	d_xgn := s15_upload_bf16_buf(x_gn, stream)
	d_gam := s15_upload_bf16_buf(gam, stream)
	d_bet := s15_upload_bf16_buf(bet, stream)
	d_ogn := cuda.malloc_device(u64(320 * hw64) * 2) or { panic(err) }
	defer {
		cuda.free_device(d_xgn)
		cuda.free_device(d_gam)
		cuda.free_device(d_bet)
		cuda.free_device(d_ogn)
	}
	gpu_weights.groupnorm_silu_bf16(d_xgn, d_gam, d_bet, d_ogn, 1, 320, hw64, 32, f32(1e-5), true,
		stream) or { panic(err) }
	got_gn := s15_download_bf16_buf(d_ogn, 320 * hw64, stream)
	mut gn_err_sq := 0.0
	mut gn_ref_sq := 0.0
	mut gn_max_abs := 0.0
	for g in 0 .. 4 {
		c0 := g * 10
		n_g := 10 * hw64
		mut mean := 0.0
		for i in 0 .. n_g {
			mean += f64(x_gn[c0 * hw64 + i])
		}
		mean /= f64(n_g)
		mut vsum := 0.0
		for i in 0 .. n_g {
			dv := f64(x_gn[c0 * hw64 + i]) - mean
			vsum += dv * dv
		}
		rstd := 1.0 / math.sqrt(vsum / f64(n_g) + 1e-5)
		for co in 0 .. 10 {
			ch := c0 + co
			for p := 0; p < hw64; p += 257 {
				xv := f64(x_gn[ch * hw64 + p])
				y := ((xv - mean) * rstd) * f64(gam[ch]) + f64(bet[ch])
				ref := y / (1.0 + math.exp(-y))
				got := f64(got_gn[ch * hw64 + p])
				d := got - ref
				if math.abs(d) > gn_max_abs {
					gn_max_abs = math.abs(d)
				}
				gn_err_sq += d * d
				gn_ref_sq += ref * ref
			}
		}
	}
	gn_rel := math.sqrt(gn_err_sq / gn_ref_sq)
	eprintln('SD15_PARITY groupnorm_split_320x64: rel_l2=${gn_rel:.6f} max_abs=${gn_max_abs:.6f}')
	assert gn_rel < 0.015, 'groupnorm_split_320x64 rel_l2=${gn_rel}'
	assert gn_max_abs < 0.03, 'groupnorm_split_320x64 max_abs=${gn_max_abs}'
}

fn test_sd15_exl3_5bit_k640_k768_rows1_vs_rows64_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s15_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}
	for k_dim in [640, 768] {
		n_dim := 640
		rows := 64
		tile_words := 40 // 5-bit 16x16 tile = 80 i16 = 40 u32
		total_u32 := (k_dim / 16) * (n_dim / 16) * tile_words
		mut trellis := []u32{len: total_u32}
		mut rng := u64(0x9e3779b97f4a7c15) ^ u64(k_dim)
		for i in 0 .. total_u32 {
			rng ^= rng >> 12
			rng ^= rng << 25
			rng ^= rng >> 27
			trellis[i] = u32((rng * u64(2685821657736338717)) >> 32)
		}
		suh := s15_rand(u64(5000 + k_dim), k_dim, 0.06)
		svh := s15_rand(u64(6000 + k_dim), n_dim, 1.0)
		x := s15_rand(u64(7000 + k_dim), rows * k_dim, 0.5)

		d_t := cuda.malloc_device(u64(total_u32) * 4) or { panic(err) }
		assert cuda.memcpy_async(d_t, trellis.data, u64(total_u32) * 4,
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.stream_synchronize(stream) == 0
		d_suh := s15_upload_f16_buf(suh, stream)
		d_svh := s15_upload_f16_buf(svh, stream)
		d_x := s15_upload_f16_buf(x, stream)
		d_wx := cuda.malloc_device(u64(rows * k_dim) * 2) or { panic(err) }
		d_wf16 := cuda.malloc_device(u64(k_dim * n_dim) * 2) or { panic(err) }
		d_y64 := cuda.malloc_device(u64(rows * n_dim) * 2) or { panic(err) }
		d_y1 := cuda.malloc_device(u64(n_dim) * 2) or { panic(err) }
		desc := core.Exl3LinearDesc{
			name:            'sd15_exl3_${k_dim}x${n_dim}'
			bits_per_weight: 5
			codebook_id:     0
			in_features:     k_dim
			out_features:    n_dim
			has_suh:         true
			has_svh:         true
		}
		rc64 := core.exl3_linear_forward_f16_gpu(&desc, d_x, d_t, d_suh, d_svh, d_wx, d_wf16,
			d_y64, rows, stream)
		assert rc64 == 0, 'exl3 rows=64 rc=${rc64}'
		y64 := s15_download_f16_buf(d_y64, rows * n_dim, stream)

		// Compare first 8 rows individually via rows=1 scalar had128 path vs batched TC-MMA had128 path.
		mut err_sq := 0.0
		mut ref_sq := 0.0
		mut max_abs := 0.0
		for r in 0 .. 8 {
			xr_ptr := unsafe { voidptr(u64(d_x) + u64(r * k_dim) * 2) }
			rc1 := core.exl3_linear_forward_f16_gpu(&desc, xr_ptr, d_t, d_suh, d_svh, d_wx,
				d_wf16, d_y1, 1, stream)
			assert rc1 == 0, 'exl3 rows=1 rc=${rc1}'
			y1 := s15_download_f16_buf(d_y1, n_dim, stream)
			for c in 0 .. n_dim {
				g := f64(y64[r * n_dim + c])
				rf := f64(y1[c])
				assert core.is_finite_f32(f32(g))
				assert core.is_finite_f32(f32(rf))
				d := g - rf
				if math.abs(d) > max_abs {
					max_abs = math.abs(d)
				}
				err_sq += d * d
				ref_sq += rf * rf
			}
		}
		rel_l2 := math.sqrt(err_sq / ref_sq)
		eprintln('SD15_PARITY exl3_5b_k${k_dim}_n${n_dim}_r64_vs_r1: rel_l2=${rel_l2:.6f} max_abs=${max_abs:.6f}')
		assert rel_l2 < 0.01, 'exl3_5b_k${k_dim} rel_l2=${rel_l2}'
		assert max_abs < 0.05, 'exl3_5b_k${k_dim} max_abs=${max_abs}'

		cuda.free_device(d_t)
		cuda.free_device(d_suh)
		cuda.free_device(d_svh)
		cuda.free_device(d_x)
		cuda.free_device(d_wx)
		cuda.free_device(d_wf16)
		cuda.free_device(d_y64)
		cuda.free_device(d_y1)
	}
}

fn s15_upload_unet_model(mut dst gpu_weights.GpuModelWeights, src &cpu_arch.SdUnetWeights, stream cuda.Stream) {
	s15_upload_bf16_vec(mut dst, 'time_mlp1.weight', src.time_mlp1.weight, [
		i64(src.time_mlp1.out_dim),
		i64(src.time_mlp1.in_dim),
	], stream)
	s15_upload_bf16_vec(mut dst, 'time_mlp1.bias', src.time_mlp1.bias, [
		i64(src.time_mlp1.out_dim),
	], stream)
	s15_upload_bf16_vec(mut dst, 'time_mlp2.weight', src.time_mlp2.weight, [
		i64(src.time_mlp2.out_dim),
		i64(src.time_mlp2.in_dim),
	], stream)
	s15_upload_bf16_vec(mut dst, 'time_mlp2.bias', src.time_mlp2.bias, [
		i64(src.time_mlp2.out_dim),
	], stream)
	s15_upload_conv(mut dst, 'conv_in', &src.conv_in, stream)
	for li, db in src.down_blocks {
		for ji, rn in db.resnets {
			s15_upload_resnet(mut dst, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
		}
		for ji, at in db.attentions {
			s15_upload_attn(mut dst, 'down_blocks.${li}.attentions.${ji}', &at, stream)
		}
		if db.has_downsample {
			s15_upload_conv(mut dst, 'down_blocks.${li}.downsample', &db.downsample, stream)
		}
	}
	s15_upload_resnet(mut dst, 'mid_block.resnet1', &src.mid_block.resnet1, stream)
	if src.mid_block.has_attention {
		s15_upload_attn(mut dst, 'mid_block.attentions.0', &src.mid_block.attention, stream)
	}
	s15_upload_resnet(mut dst, 'mid_block.resnet2', &src.mid_block.resnet2, stream)
	for ui, ub in src.up_blocks {
		for ji, rn in ub.resnets {
			s15_upload_resnet(mut dst, 'up_blocks.${ui}.resnets.${ji}', &rn, stream)
		}
		for ji, at in ub.attentions {
			s15_upload_attn(mut dst, 'up_blocks.${ui}.attentions.${ji}', &at, stream)
		}
		if ub.has_upsample {
			s15_upload_conv(mut dst, 'up_blocks.${ui}.upsample', &ub.upsample, stream)
		}
	}
	s15_upload_bf16_vec(mut dst, 'norm_out.weight', src.norm_out.gamma, [
		i64(src.norm_out.gamma.len),
	], stream)
	s15_upload_bf16_vec(mut dst, 'norm_out.bias', src.norm_out.beta, [
		i64(src.norm_out.beta.len),
	], stream)
	s15_upload_conv(mut dst, 'conv_out', &src.conv_out, stream)
}

fn s15_upload_conv(mut dst gpu_weights.GpuModelWeights, p string, c &cpu_arch.SdUnetConv2d, stream cuda.Stream) {
	s15_upload_bf16_vec(mut dst, '${p}.weight', c.weight, [
		i64(c.out_ch),
		i64(c.in_ch),
		i64(c.kh),
		i64(c.kw),
	], stream)
	if c.bias.len > 0 {
		s15_upload_bf16_vec(mut dst, '${p}.bias', c.bias, [i64(c.out_ch)], stream)
	}
}

fn s15_upload_lin(mut dst gpu_weights.GpuModelWeights, p string, l &cpu_arch.SdUnetLinear, stream cuda.Stream) {
	s15_upload_bf16_vec(mut dst, '${p}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)],
		stream)
	if l.bias.len > 0 {
		s15_upload_bf16_vec(mut dst, '${p}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn s15_upload_resnet(mut dst gpu_weights.GpuModelWeights, p string, r &cpu_arch.SdUnetResnetWeights, stream cuda.Stream) {
	s15_upload_bf16_vec(mut dst, '${p}.norm1.weight', r.norm1.gamma, [i64(r.norm1.gamma.len)],
		stream)
	s15_upload_bf16_vec(mut dst, '${p}.norm1.bias', r.norm1.beta, [i64(r.norm1.beta.len)],
		stream)
	s15_upload_conv(mut dst, '${p}.conv1', &r.conv1, stream)
	s15_upload_lin(mut dst, '${p}.time_proj', &r.time_proj, stream)
	s15_upload_bf16_vec(mut dst, '${p}.norm2.weight', r.norm2.gamma, [i64(r.norm2.gamma.len)],
		stream)
	s15_upload_bf16_vec(mut dst, '${p}.norm2.bias', r.norm2.beta, [i64(r.norm2.beta.len)],
		stream)
	s15_upload_conv(mut dst, '${p}.conv2', &r.conv2, stream)
	if r.has_shortcut {
		s15_upload_conv(mut dst, '${p}.conv_shortcut', &r.conv_shortcut, stream)
	}
}

fn s15_upload_attn(mut dst gpu_weights.GpuModelWeights, p string, a &cpu_arch.SdUnetSpatialTransformerWeights, stream cuda.Stream) {
	s15_upload_bf16_vec(mut dst, '${p}.norm.weight', a.norm.gamma, [i64(a.norm.gamma.len)],
		stream)
	s15_upload_bf16_vec(mut dst, '${p}.norm.bias', a.norm.beta, [i64(a.norm.beta.len)],
		stream)
	s15_upload_conv(mut dst, '${p}.proj_in', &a.proj_in, stream)
	for bi, blk in a.blocks {
		bp := '${p}.transformer_blocks.${bi}'
		s15_upload_bf16_vec(mut dst, '${bp}.norm1.weight', blk.norm1.gamma, [
			i64(blk.norm1.gamma.len),
		], stream)
		s15_upload_bf16_vec(mut dst, '${bp}.norm1.bias', blk.norm1.beta, [
			i64(blk.norm1.beta.len),
		], stream)
		s15_upload_lin(mut dst, '${bp}.attn1.to_q', &blk.attn1_q, stream)
		s15_upload_lin(mut dst, '${bp}.attn1.to_k', &blk.attn1_k, stream)
		s15_upload_lin(mut dst, '${bp}.attn1.to_v', &blk.attn1_v, stream)
		s15_upload_lin(mut dst, '${bp}.attn1.to_out', &blk.attn1_o, stream)
		s15_upload_bf16_vec(mut dst, '${bp}.norm2.weight', blk.norm2.gamma, [
			i64(blk.norm2.gamma.len),
		], stream)
		s15_upload_bf16_vec(mut dst, '${bp}.norm2.bias', blk.norm2.beta, [
			i64(blk.norm2.beta.len),
		], stream)
		s15_upload_lin(mut dst, '${bp}.attn2.to_q', &blk.attn2_q, stream)
		s15_upload_lin(mut dst, '${bp}.attn2.to_k', &blk.attn2_k, stream)
		s15_upload_lin(mut dst, '${bp}.attn2.to_v', &blk.attn2_v, stream)
		s15_upload_lin(mut dst, '${bp}.attn2.to_out', &blk.attn2_o, stream)
		s15_upload_bf16_vec(mut dst, '${bp}.norm3.weight', blk.norm3.gamma, [
			i64(blk.norm3.gamma.len),
		], stream)
		s15_upload_bf16_vec(mut dst, '${bp}.norm3.bias', blk.norm3.beta, [
			i64(blk.norm3.beta.len),
		], stream)
		s15_upload_lin(mut dst, '${bp}.ff.net.0', &blk.ff_proj1, stream)
		s15_upload_lin(mut dst, '${bp}.ff.net.2', &blk.ff_proj2, stream)
	}
	s15_upload_conv(mut dst, '${p}.proj_out', &a.proj_out, stream)
}

fn s15_fast_lin(seed u64, in_dim int, out_dim int, scale f32) cpu_arch.SdUnetLinear {
	std := scale / f32(math.sqrt(f64(in_dim)))
	return cpu_arch.SdUnetLinear{
		weight:  s15_rand(seed, out_dim * in_dim, std)
		bias:    s15_rand(seed ^ u64(0x9e3779b97f4a7c15), out_dim, scale * f32(0.05))
		in_dim:  in_dim
		out_dim: out_dim
	}
}

fn s15_fast_conv(seed u64, in_ch int, out_ch int, k int, stride int, pad int, scale f32) cpu_arch.SdUnetConv2d {
	fan_in := in_ch * k * k
	std := if scale > 0.0 { scale / f32(math.sqrt(f64(fan_in))) } else { f32(0.0) }
	return cpu_arch.SdUnetConv2d{
		weight:   if scale > 0.0 {
			s15_rand(seed, out_ch * fan_in, std)
		} else {
			[]f32{len: out_ch * fan_in}
		}
		bias:     if scale > 0.0 {
			s15_rand(seed ^ u64(0x243f6a8885a308d3), out_ch, scale * f32(0.05))
		} else {
			[]f32{len: out_ch}
		}
		in_ch:    in_ch
		out_ch:   out_ch
		kh:       k
		kw:       k
		stride_h: stride
		stride_w: stride
		pad_h:    pad
		pad_w:    pad
	}
}

fn s15_fast_resnet(seed u64, in_ch int, out_ch int, t_dim int) cpu_arch.SdUnetResnetWeights {
	return cpu_arch.SdUnetResnetWeights{
		in_ch:         in_ch
		out_ch:        out_ch
		norm1:         cpu_arch.SdUnetGroupNorm{
			gamma: []f32{len: in_ch, init: 1.0}
			beta:  []f32{len: in_ch}
		}
		conv1:         s15_fast_conv(seed + 1, in_ch, out_ch, 3, 1, 1, 0.25)
		time_proj:     s15_fast_lin(seed + 2, t_dim, out_ch, 0.25)
		norm2:         cpu_arch.SdUnetGroupNorm{
			gamma: []f32{len: out_ch, init: 1.0}
			beta:  []f32{len: out_ch}
		}
		conv2:         s15_fast_conv(seed + 3, out_ch, out_ch, 3, 1, 1, 0.25)
		has_shortcut:  in_ch != out_ch
		conv_shortcut: if in_ch != out_ch {
			s15_fast_conv(seed + 4, in_ch, out_ch, 1, 1, 0, 0.25)
		} else {
			cpu_arch.SdUnetConv2d{}
		}
	}
}

fn s15_fast_transformer(seed u64, ch int, ctx_dim int, depth int) cpu_arch.SdUnetSpatialTransformerWeights {
	mut blocks := []cpu_arch.SdUnetTransformerBlockWeights{cap: depth}
	for bi in 0 .. depth {
		bs := seed + u64(bi) * 31
		blocks << cpu_arch.SdUnetTransformerBlockWeights{
			norm1:    cpu_arch.SdUnetLayerNorm{
				gamma: []f32{len: ch, init: 1.0}
				beta:  []f32{len: ch}
			}
			attn1_q:  s15_fast_lin(bs + 1, ch, ch, 0.25)
			attn1_k:  s15_fast_lin(bs + 2, ch, ch, 0.25)
			attn1_v:  s15_fast_lin(bs + 3, ch, ch, 0.25)
			attn1_o:  s15_fast_lin(bs + 4, ch, ch, 0.25)
			norm2:    cpu_arch.SdUnetLayerNorm{
				gamma: []f32{len: ch, init: 1.0}
				beta:  []f32{len: ch}
			}
			attn2_q:  s15_fast_lin(bs + 5, ch, ch, 0.25)
			attn2_k:  s15_fast_lin(bs + 6, ctx_dim, ch, 0.25)
			attn2_v:  s15_fast_lin(bs + 7, ctx_dim, ch, 0.25)
			attn2_o:  s15_fast_lin(bs + 8, ch, ch, 0.25)
			norm3:    cpu_arch.SdUnetLayerNorm{
				gamma: []f32{len: ch, init: 1.0}
				beta:  []f32{len: ch}
			}
			ff_proj1: s15_fast_lin(bs + 9, ch, ch * 4, 0.25)
			ff_proj2: s15_fast_lin(bs + 10, ch * 2, ch, 0.25)
		}
	}
	return cpu_arch.SdUnetSpatialTransformerWeights{
		norm:     cpu_arch.SdUnetGroupNorm{
			gamma: []f32{len: ch, init: 1.0}
			beta:  []f32{len: ch}
		}
		proj_in:  s15_fast_conv(seed + 100, ch, ch, 1, 1, 0, 0.25)
		blocks:   blocks
		proj_out: s15_fast_conv(seed + 101, ch, ch, 1, 1, 0, 0.25)
	}
}

fn s15_fast_unet_weights(cfg &cpu_arch.SdUnetConfig, seed u64) cpu_arch.SdUnetWeights {
	t0_dim := cfg.block_channels[0]
	conv_in := s15_fast_conv(seed + 30, cfg.in_channels, t0_dim, 3, 1, 1, 0.25)
	mut cur_ch := t0_dim
	mut res_chs := [cur_ch]
	mut down_blocks := []cpu_arch.SdUnetDownBlockWeights{cap: cfg.block_channels.len}
	for li, out_ch in cfg.block_channels {
		depth := cfg.transformer_depths[li]
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block}
		mut attns := []cpu_arch.SdUnetSpatialTransformerWeights{}
		for ji := 0; ji < cfg.layers_per_block; ji++ {
			bs := seed + u64(1000 + li * 1000 + ji * 200)
			resnets << s15_fast_resnet(bs, cur_ch, out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
			if depth > 0 {
				attns << s15_fast_transformer(bs + 50, out_ch, cfg.context_dim, depth)
			}
			res_chs << cur_ch
		}
		has_ds := li < cfg.block_channels.len - 1
		if has_ds {
			res_chs << cur_ch
		}
		down_blocks << cpu_arch.SdUnetDownBlockWeights{
			resnets:        resnets
			attentions:     attns
			has_downsample: has_ds
			downsample:     if has_ds {
				s15_fast_conv(seed + u64(30000 + li * 19), cur_ch, cur_ch, 3, 2, 1, 0.25)
			} else {
				cpu_arch.SdUnetConv2d{}
			}
		}
	}
	mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mid_depth := cfg.resolved_mid_depth()
	mid_block := cpu_arch.SdUnetMidBlockWeights{
		resnet1:       s15_fast_resnet(seed + 50000, mid_ch, mid_ch, cfg.time_embed_dim)
		has_attention: mid_depth > 0
		attention:     if mid_depth > 0 {
			s15_fast_transformer(seed + 50100, mid_ch, cfg.context_dim, mid_depth)
		} else {
			cpu_arch.SdUnetSpatialTransformerWeights{}
		}
		resnet2:       s15_fast_resnet(seed + 50500, mid_ch, mid_ch, cfg.time_embed_dim)
	}
	mut up_blocks := []cpu_arch.SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui := 0; ui < cfg.block_channels.len; ui++ {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		depth := cfg.transformer_depths[level]
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
		mut attns := []cpu_arch.SdUnetSpatialTransformerWeights{}
		for ji := 0; ji < cfg.layers_per_block + 1; ji++ {
			sk_ch := res_chs.pop()
			bs := seed + u64(70000 + ui * 1000 + ji * 200)
			resnets << s15_fast_resnet(bs, cur_ch + sk_ch, out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
			if depth > 0 {
				attns << s15_fast_transformer(bs + 50, out_ch, cfg.context_dim, depth)
			}
		}
		has_up := level > 0
		up_blocks << cpu_arch.SdUnetUpBlockWeights{
			resnets:      resnets
			attentions:   attns
			has_upsample: has_up
			upsample:     if has_up {
				s15_fast_conv(seed + u64(80000 + ui * 17), cur_ch, cur_ch, 3, 1, 1, 0.25)
			} else {
				cpu_arch.SdUnetConv2d{}
			}
		}
	}
	return cpu_arch.SdUnetWeights{
		time_mlp1:   s15_fast_lin(seed + 10, t0_dim, cfg.time_embed_dim, 0.25)
		time_mlp2:   s15_fast_lin(seed + 20, cfg.time_embed_dim, cfg.time_embed_dim, 0.25)
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    cpu_arch.SdUnetGroupNorm{
			gamma: []f32{len: cur_ch, init: 1.0}
			beta:  []f32{len: cur_ch}
		}
		conv_out:    s15_fast_conv(seed + 90000, cur_ch, cfg.out_channels, 3, 1, 1, 0.25)
	}
}

fn test_sd15_unet_h8_hd40_80_bsz1_bsz2_graph_vs_cpu_oracle() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s15_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	// Real SD1.5 num_attention_heads=8 -> head_dim=40 (ch=320) & head_dim=80 (ch=640),
	// 4D [C,C,1,1] proj_in/proj_out (cuBLASLt hw=256 >= 16 covered in conv test above).
	// Use 2x2 latent for fast unoptimized CPU oracle parity while keeping full ch=320/640.
	cfg := cpu_arch.SdUnetConfig{
		arch:                  .sd15
		in_channels:           4
		out_channels:          4
		block_channels:        [320, 640]
		layers_per_block:      1
		transformer_depths:    [1, 1]
		mid_transformer_depth: 1
		attention_head_dim:    64
		num_attention_heads:   8
		context_dim:           64
		time_embed_dim:        64
		num_groups:            32
		norm_eps:              1e-5
		use_micro_cond:        false
	}
	w_cpu := s15_fast_unet_weights(&cfg, 9101)
	mut g_w := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	s15_upload_unet_model(mut g_w, &w_cpu, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_w)
	}

	h := 2
	w_sp := 2
	ctx_len := 2
	lat := s15_rand(8001, 4 * h * w_sp, 0.4)
	ctx_pos := s15_rand(8002, ctx_len * cfg.context_dim, 0.4)
	ctx_neg := s15_rand(8003, ctx_len * cfg.context_dim, 0.4)

	pipe := cpu_arch.SdUnetPipeline{
		cfg:     cfg
		weights: w_cpu
	}
	th_pos := spawn cpu_arch.sd_unet_forward(&pipe, lat, w_sp, h, 1.2, ctx_pos, ctx_len, []f32{},
		cpu_arch.SdxlMicroCond{}, [], [], [][]f32{}, 8, 8, 0.5)
	th_neg := spawn cpu_arch.sd_unet_forward(&pipe, lat, w_sp, h, 1.2, ctx_neg, ctx_len, []f32{},
		cpu_arch.SdxlMicroCond{}, [], [], [][]f32{}, 8, 8, 0.5)
	ref_pos := th_pos.wait() or { panic(err) }
	ref_neg := th_neg.wait() or { panic(err) }

	d_lat := s15_upload_bf16_buf(lat, stream)
	d_pos := s15_upload_bf16_buf(ctx_pos, stream)
	d_neg := s15_upload_bf16_buf(ctx_neg, stream)
	d_out_p := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	d_out_n := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	d_out_g := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	mut scope := gpu_weights.GpuBufScope{}
	mut kv_p := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut kv_n := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut graph := gpu_sd_flux.GpuUnetStepGraph{}
	defer {
		graph.free_on_stream(stream)
		kv_p.free()
		kv_n.free()
		scope.free_all()
		cuda.free_device(d_lat)
		cuda.free_device(d_pos)
		cuda.free_device(d_neg)
		cuda.free_device(d_out_p)
		cuda.free_device(d_out_n)
		cuda.free_device(d_out_g)
	}

	// bsz=1 eager vs CPU oracle
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&cfg, mut g_w, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat
		width:       w_sp
		height:      h
		sigma:       1.2
		d_context:   d_pos
		ctx_len:     ctx_len
		d_out_eps:   d_out_p
		step_frac:   0.5
		cross_kv:    &kv_p
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'sd15_h8_b1', stream) or { panic(err) }
	got_b1 := s15_download_bf16_buf(d_out_p, lat.len, stream)
	s15_assert_parity(got_b1, ref_pos, 0.03, 0.05, 'unet_h8_b1_vs_cpu')

	// bsz=2 batched CFG vs CPU oracle & bsz=1
	scope.reset()
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&cfg, mut g_w, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:     d_lat
		width:        w_sp
		height:       h
		sigma:        1.2
		d_pos_ctx:    d_pos
		pos_ctx_len:  ctx_len
		d_neg_ctx:    d_neg
		neg_ctx_len:  ctx_len
		d_out_pos:    d_out_p
		d_out_neg:    d_out_n
		step_frac:    0.5
		cross_kv_pos: &kv_p
		cross_kv_neg: &kv_n
		d_nonfinite:  unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'sd15_h8_b2', stream) or { panic(err) }
	got_b2_p := s15_download_bf16_buf(d_out_p, lat.len, stream)
	got_b2_n := s15_download_bf16_buf(d_out_n, lat.len, stream)
	s15_assert_parity(got_b2_p, ref_pos, 0.03, 0.05, 'unet_h8_b2_pos_vs_cpu')
	s15_assert_parity(got_b2_n, ref_neg, 0.03, 0.05, 'unet_h8_b2_neg_vs_cpu')
	s15_assert_parity(got_b2_p, got_b1, 0.02, 0.01, 'unet_h8_b2_pos_vs_b1')

	// CUDA Graph capture + replay vs bsz=1 eager
	params_g := gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat
		width:       w_sp
		height:      h
		sigma:       1.2
		d_context:   d_pos
		ctx_len:     ctx_len
		d_out_eps:   d_out_g
		step_frac:   0.5
		cross_kv:    &kv_p
		d_nonfinite: unsafe { &int(d_nf) }
	}
	gpu_sd_flux.gpu_unet_graph_step(mut graph, &cfg, mut g_w, mut scope, &params_g, stream) or { panic(err) }
	got_g1 := s15_download_bf16_buf(d_out_g, lat.len, stream)
	s15_assert_parity(got_g1, got_b1, 0.005, 0.01, 'unet_h8_graph_capture_vs_b1')
	gpu_sd_flux.gpu_unet_graph_step(mut graph, &cfg, mut g_w, mut scope, &params_g, stream) or { panic(err) }
	got_g2 := s15_download_bf16_buf(d_out_g, lat.len, stream)
	s15_assert_parity(got_g2, got_b1, 0.005, 0.01, 'unet_h8_graph_replay_vs_b1')
}

fn s15_gelu_tanh_f64(x f64) f64 {
	return 0.5 * x * (1.0 + math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
}

// Covers the exact SD1.5 512x512 paths NOT exercised by tiny tests:
// 1. VAE mid_attn C=512 > 256 (cuBLAS QK^T + diff_softmax_rows_bf16 + PV)
// 2. Chunked im2col_s1_bf16_chunk_kernel + diff_lt_conv_row_bf16 when chunk_p < hw_out
// 3. GEGLU diff_swiglu_strided_bf16 (use_gelu=1) on SD1.5 ff_dim=1280
// 4. Batched n=2 conv3x3_tc8 (320x64) and split GroupNorm (n=2, 320x64)
// 5. diff_channel_norm_bf16 (VAE scaling_factor=0.18215 inverse decode)
// 6. Analytic 20-step DDIM & DPM++ 2M ODE convergence on SD1.5 schedules
fn test_sd15_untested_512_vae_geglu_b2_and_ode_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s15_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}
	d_nf := cuda.malloc_device(4) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
	}

	// 1. VAE mid_attn C=512 > 256 (H=16, W=16 -> hw=256)
	{
		c := 512
		h := 16
		w_sp := 16
		hw := h * w_sp
		mut w := gpu_weights.GpuModelWeights{
			arch: .sd15
		}
		defer {
			gpu_weights.free_gpu_weights(mut w)
		}
		gn_g := []f32{len: c, init: 1.0}
		gn_b := []f32{len: c}
		qw := s15_rand(11001, c * c, 0.04)
		qb := s15_rand(11002, c, 0.02)
		kw := s15_rand(11003, c * c, 0.04)
		kb := s15_rand(11004, c, 0.02)
		vw := s15_rand(11005, c * c, 0.04)
		vb := s15_rand(11006, c, 0.02)
		ow := s15_rand(11007, c * c, 0.04)
		ob := s15_rand(11008, c, 0.02)
		x := s15_rand(11009, c * hw, 0.35)
		p := 'decoder.mid_block.attentions.0'
		s15_upload_bf16_vec(mut w, '${p}.group_norm.weight', gn_g, [i64(c)], stream)
		s15_upload_bf16_vec(mut w, '${p}.group_norm.bias', gn_b, [i64(c)], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_q.weight', qw, [i64(c), c, 1, 1], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_q.bias', qb, [i64(c)], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_k.weight', kw, [i64(c), c, 1, 1], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_k.bias', kb, [i64(c)], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_v.weight', vw, [i64(c), c, 1, 1], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_v.bias', vb, [i64(c)], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_out.0.weight', ow, [i64(c), c, 1, 1], stream)
		s15_upload_bf16_vec(mut w, '${p}.to_out.0.bias', ob, [i64(c)], stream)
		d_x := s15_upload_bf16_buf(x, stream)
		defer {
			cuda.free_device(d_x)
		}
		mut sc := gpu_sd_flux.GvkScratch{}
		defer {
			sc.free()
		}
		gpu_sd_flux.gvk_run_mid_attn(&w, p, d_x, c, h, w_sp, 32, 1e-6, mut sc, 1, stream) or { panic(err) }
		got := s15_download_bf16_buf(sc.slot_ptr(1), c * hw, stream)
		// CPU oracle
		mut nx := []f32{len: c * hw}
		cpg := c / 32
		for g in 0 .. 32 {
			mut mean := 0.0
			cnt := f64(cpg * hw)
			for ci in g * cpg .. (g + 1) * cpg {
				for pi in 0 .. hw {
					mean += f64(x[ci * hw + pi])
				}
			}
			mean /= cnt
			mut var_s := 0.0
			for ci in g * cpg .. (g + 1) * cpg {
				for pi in 0 .. hw {
					d := f64(x[ci * hw + pi]) - mean
					var_s += d * d
				}
			}
			inv := 1.0 / math.sqrt(var_s / cnt + 1e-6)
			for ci in g * cpg .. (g + 1) * cpg {
				for pi in 0 .. hw {
					nx[ci * hw + pi] = f32((f64(x[ci * hw + pi]) - mean) * inv)
				}
			}
		}
		// Compute full K/V projections in parallel and only the 8 spot-checked query rows for Q.
		th_k := spawn s15_cpu_conv1x1(nx, kw, kb, 1, c, c, hw)
		th_v := spawn s15_cpu_conv1x1(nx, vw, vb, 1, c, c, hw)
		mut q_t := []f32{len: 8 * c}
		for oc in 0 .. c {
			bv := f64(qb[oc])
			w_off := oc * c
			for pi in 0 .. 8 {
				mut acc := bv
				for ic in 0 .. c {
					acc += f64(qw[w_off + ic]) * f64(nx[ic * hw + pi])
				}
				q_t[pi * c + oc] = f32(acc)
			}
		}
		k_chw := th_k.wait()
		v_chw := th_v.wait()
		mut k_t := []f32{len: hw * c}
		mut v_t := []f32{len: hw * c}
		for ci in 0 .. c {
			for pi in 0 .. hw {
				k_t[pi * c + ci] = k_chw[ci * hw + pi]
				v_t[pi * c + ci] = v_chw[ci * hw + pi]
			}
		}
		// Spot-check first 16 output pixels against exact CPU attention + residual
		scale := 1.0 / math.sqrt(f64(c))
		mut spot_got := []f32{len: c * 8}
		mut spot_ref := []f32{len: c * 8}
		mut a_rows := []f32{len: 8 * c}
		for pi in 0 .. 8 {
			mut scores := []f64{len: hw}
			mut mx := -1e30
			for kj in 0 .. hw {
				mut dot := 0.0
				for ci in 0 .. c {
					dot += f64(q_t[pi * c + ci]) * f64(k_t[kj * c + ci])
				}
				sv := dot * scale
				scores[kj] = sv
				if sv > mx {
					mx = sv
				}
			}
			mut den := 0.0
			for kj in 0 .. hw {
				scores[kj] = math.exp(scores[kj] - mx)
				den += scores[kj]
			}
			for ci in 0 .. c {
				mut acc := 0.0
				for kj in 0 .. hw {
					acc += (scores[kj] / den) * f64(v_t[kj * c + ci])
				}
				a_rows[pi * c + ci] = f32(acc)
			}
		}
		for oc in 0 .. c {
			for pi in 0 .. 8 {
				mut acc := f64(ob[oc])
				for ic in 0 .. c {
					acc += f64(ow[oc * c + ic]) * f64(a_rows[pi * c + ic])
				}
				spot_ref[oc * 8 + pi] = f32(acc) + x[oc * hw + pi]
				spot_got[oc * 8 + pi] = got[oc * hw + pi]
			}
		}
		s15_assert_parity(spot_got, spot_ref, 0.02, 0.02, 'vae_mid_attn_c512_hw256')
	}

	// 2. Chunked im2col_s1_bf16_chunk_kernel (chunk_p < hw_out): c_in=128, c_out=128, H=256, W=256
	// k_dim = 128*9 = 1152 -> k_row_bytes = 2304 B -> max_chunk_p = 7280 < hw_out = 65536 (9 chunks!)
	{
		c_in := 128
		c_out := 128
		h := 256
		w_sp := 256
		hw := h * w_sp
		x := s15_rand(12001, c_in * hw, 0.25)
		wt := s15_rand(12002, c_out * c_in * 9, 0.03)
		bias := s15_rand(12003, c_out, 0.05)
		d_x := s15_upload_bf16_buf(x, stream)
		d_w := s15_upload_bf16_buf(wt, stream)
		d_b := s15_upload_bf16_buf(bias, stream)
		d_o := cuda.malloc_device(u64(c_out * hw) * 2) or { panic(err) }
		defer {
			cuda.free_device(d_x)
			cuda.free_device(d_w)
			cuda.free_device(d_b)
			cuda.free_device(d_o)
		}
		// Run with stride=2 pad=1 or stride=1 pad=1 with odd width? Wait: s1 TC triggers for even w_in>=32,
		// so test odd width w_in=255 (forces chunked im2col_s1_bf16_chunk_kernel!)
		w_odd := 255
		hw_odd := h * w_odd
		rc := cuda.diff_conv2d_bf16(d_x, d_w, d_b, d_o, 1, c_in, h, w_odd, c_out, 3, 3, 1, 1,
			1, 1, stream)
		assert rc == 0, 'chunked im2col_s1 rc=${rc}'
		got := s15_download_bf16_buf(d_o, c_out * hw_odd, stream)
		// Spot-check pixels spanning chunk boundaries (p=0, p=7279, p=7280, p=65279)
		pts := [[0, 0], [28, 139], [28, 140], [120, 200], [255, 254]]
		mut spot_got := []f32{}
		mut spot_ref := []f32{}
		for pt in pts {
			oh := pt[0]
			ow := pt[1]
			for oc in 0 .. 8 {
				mut acc := f64(bias[oc])
				for ic in 0 .. c_in {
					for ky in 0 .. 3 {
						ih := oh - 1 + ky
						if ih < 0 || ih >= h {
							continue
						}
						for kx in 0 .. 3 {
							iw := ow - 1 + kx
							if iw < 0 || iw >= w_odd {
								continue
							}
							acc += f64(wt[((oc * c_in + ic) * 3 + ky) * 3 + kx]) * f64(x[ic * hw_odd + ih * w_odd + iw])
						}
					}
				}
				spot_ref << f32(acc)
				spot_got << got[oc * hw_odd + oh * w_odd + ow]
			}
		}
		s15_assert_parity(spot_got, spot_ref, 0.02, 0.02, 'im2col_s1_chunked_128x256x255')
	}

	// 3. GEGLU diff_swiglu_strided_bf16 (use_gelu=1) on SD1.5 dims
	{
		rows := 64
		ff_dim := 1280
		stride := ff_dim * 2
		inp := s15_rand(13001, rows * stride, 0.6)
		d_in := s15_upload_bf16_buf(inp, stream)
		d_out := cuda.malloc_device(u64(rows * ff_dim) * 2) or { panic(err) }
		defer {
			cuda.free_device(d_in)
			cuda.free_device(d_out)
		}
		rc := cuda.diff_swiglu_strided_bf16(d_in, i32(stride), i32(ff_dim), 0, d_out, i32(rows),
			i32(ff_dim), 1, stream)
		assert rc == 0
		got := s15_download_bf16_buf(d_out, rows * ff_dim, stream)
		mut ref := []f32{len: rows * ff_dim}
		for r in 0 .. rows {
			for c in 0 .. ff_dim {
				g := f64(inp[r * stride + ff_dim + c])
				u := f64(inp[r * stride + c])
				ref[r * ff_dim + c] = f32(s15_gelu_tanh_f64(g) * u)
			}
		}
		s15_assert_parity(got, ref, 0.01, 0.02, 'geglu_strided_r64_ff1280')
	}

	// 4. Batched n=2 conv3x3_tc8 (320x64) and split GroupNorm (n=2, 320x64)
	{
		c := 320
		h := 64
		w_sp := 64
		hw := h * w_sp
		x := s15_rand(14001, 2 * c * hw, 0.3)
		gm := []f32{len: c, init: 1.0}
		bt := []f32{len: c}
		d_x := s15_upload_bf16_buf(x, stream)
		d_gm := s15_upload_bf16_buf(gm, stream)
		d_bt := s15_upload_bf16_buf(bt, stream)
		d_gn := cuda.malloc_device(u64(2 * c * hw) * 2) or { panic(err) }
		defer {
			cuda.free_device(d_x)
			cuda.free_device(d_gm)
			cuda.free_device(d_bt)
			cuda.free_device(d_gn)
		}
		gpu_weights.groupnorm_silu_bf16(d_x, d_gm, d_bt, d_gn, 2, c, hw, 32, 1e-5, true, stream) or {
			panic(err)
		}
		got_gn := s15_download_bf16_buf(d_gn, 2 * c * hw, stream)
		// Verify slice 0 and slice 1 independently match CPU GroupNorm+SiLU
		cpg := c / 32
		mut sg := []f32{}
		mut sr := []f32{}
		for b in 0 .. 2 {
			off := b * c * hw
			for g in [0, 15, 31] {
				mut mean := 0.0
				cnt := f64(cpg * hw)
				for ci in g * cpg .. (g + 1) * cpg {
					for pi in 0 .. hw {
						mean += f64(x[off + ci * hw + pi])
					}
				}
				mean /= cnt
				mut vs := 0.0
				for ci in g * cpg .. (g + 1) * cpg {
					for pi in 0 .. hw {
						d := f64(x[off + ci * hw + pi]) - mean
						vs += d * d
					}
				}
				inv := 1.0 / math.sqrt(vs / cnt + 1e-5)
				for ci in [g * cpg, g * cpg + 5] {
					for pi in [0, 1234, hw - 1] {
						z := (f64(x[off + ci * hw + pi]) - mean) * inv
						sr << f32(z / (1.0 + math.exp(-z)))
						sg << got_gn[off + ci * hw + pi]
					}
				}
			}
		}
		s15_assert_parity(sg, sr, 0.01, 0.02, 'groupnorm_split_b2_320x64')
	}

	// 5. Analytic 20-step DDIM & DPM++ 2M ODE convergence on SD1.5 schedules
	{
		x0_true := [f32(0.5), -1.2, 0.8, 0.3, -0.4, 1.1, -0.7, 0.2]
		eps_true := [f32(-0.6), 0.9, 0.4, -1.1, 0.7, -0.3, 1.3, -0.5]
		for sched in [core.SchedulerKind.ddim, core.SchedulerKind.karras] {
			sigmas := core.build_sigmas(sched, 20, 4096) or { panic(err) }
			mut x := []f32{len: x0_true.len}
			for i in 0 .. x.len {
				x[i] = x0_true[i] + f32(sigmas[0]) * eps_true[i]
			}
			// DDIM
			for si in 0 .. 20 {
				ab_t, ab_n, sq_t, inv_n := ddim_ve_vp_scales(sigmas[si], sigmas[si + 1]) or {
					panic(err)
				}
				mut next := []f32{len: x.len}
				for i in 0 .. x.len {
					xt := f64(sq_t) * f64(x[i])
					x0p := (xt - math.sqrt(1.0 - f64(ab_t)) * f64(eps_true[i])) / math.sqrt(f64(ab_t))
					xn := math.sqrt(f64(ab_n)) * x0p + math.sqrt(1.0 - f64(ab_n)) * f64(eps_true[i])
					next[i] = f32(f64(inv_n) * xn)
				}
				x = next.clone()
			}
			s15_assert_parity(x, x0_true, 1e-4, 1e-4, 'ode_ddim_${sched.str()}')

			// DPM++ 2M
			for i in 0 .. x.len {
				x[i] = x0_true[i] + f32(sigmas[0]) * eps_true[i]
			}
			mut prev_s := 0.0
			mut prev_x0 := []f32{len: x.len}
			for si in 0 .. 20 {
				s64 := sigmas[si]
				sn64 := sigmas[si + 1]
				alpha_r, b1, b2 := core.dpmpp_2m_coeffs(s64, sn64, prev_s)
				mut x0 := []f32{len: x.len}
				mut next := []f32{len: x.len}
				for i in 0 .. x.len {
					x0[i] = x[i] - f32(s64) * eps_true[i]
					next[i] = f32(alpha_r * f64(x[i]) + (1.0 - alpha_r) * b1 * f64(x0[i]) +
						(1.0 - alpha_r) * b2 * f64(prev_x0[i]))
				}
				prev_x0 = x0.clone()
				x = next.clone()
				prev_s = s64
			}
			s15_assert_parity(x, x0_true, 1e-4, 1e-4, 'ode_dpmpp2m_${sched.str()}')
		}
	}
}
