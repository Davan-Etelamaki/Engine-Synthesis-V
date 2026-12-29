// Scope: Unit and FP64-oracle tests for spatial hint, visual condition, and Control-LoRA adapters.
// Targets: pixel-unshuffle, safetensors loaders, ViT encoder, linear/perceiver heads, decoupled attn.
// Invariants: exact identity at scale=0, FP64 oracle parity, default-DENY on missing/bad/non-finite weights.
// Note: CPU-only test suite with self-contained safetensors writer; no GPU or downloads.
module gpu_weights

import encoding.binary
import math
import os
import diffusion.core
import diffusion.cpu_arch_te

fn adapt_write_safetensors(path string, header_json string, payload []u8) {
	hdr_bytes := header_json.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + payload.len}
	binary.little_endian_put_u64(mut buf[0..8], u64(hdr_bytes.len))
	copy(mut buf[8..8 + hdr_bytes.len], hdr_bytes)
	if payload.len > 0 {
		copy(mut buf[8 + hdr_bytes.len..], payload)
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn adapt_append_f32_le(mut dst []u8, vals []f32) {
	for v in vals {
		mut tmp := []u8{len: 4}
		binary.little_endian_put_u32(mut tmp, math.f32_bits(v))
		dst << tmp
	}
}

fn adapt_append_bf16_le(mut dst []u8, vals []f32) {
	for v in vals {
		bits := u16(math.f32_bits(v) >> 16)
		mut tmp := []u8{len: 2}
		binary.little_endian_put_u16(mut tmp, bits)
		dst << tmp
	}
}

fn make_adapter_tmp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_diff_adapt_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

struct TensorSpec {
	name  string
	shape []i64
	vals  []f32
	bf16  bool
}

fn write_specs_safetensors(path string, specs []TensorSpec) {
	mut payload := []u8{}
	mut entries := []string{cap: specs.len}
	mut off := u64(0)
	for sp in specs {
		mut shape_parts := []string{cap: sp.shape.len}
		for d in sp.shape {
			shape_parts << d.str()
		}
		dtype := if sp.bf16 { 'BF16' } else { 'F32' }
		byte_len := if sp.bf16 { u64(sp.vals.len) * 2 } else { u64(sp.vals.len) * 4 }
		if sp.bf16 {
			adapt_append_bf16_le(mut payload, sp.vals)
		} else {
			adapt_append_f32_le(mut payload, sp.vals)
		}
		entries << '"${sp.name}":{"dtype":"${dtype}","shape":[${shape_parts.join(',')}],"data_offsets":[${off},${off + byte_len}]}'
		off += byte_len
	}
	hdr := '{${entries.join(',')}}'
	adapt_write_safetensors(path, hdr, payload)
}

fn ref_fill(n int, seed f32, scale f32) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = f32(math.sin(f64(i) * 0.73 + f64(seed) * 1.37)) * scale
	}
	return out
}

fn ref_conv2d_f64(x []f64, c_in int, h_in int, w_in int, w []f64, b []f64, c_out int, kh int, kw int, stride int, pad int) ([]f64, int, int) {
	ho := (h_in + 2 * pad - kh) / stride + 1
	wo := (w_in + 2 * pad - kw) / stride + 1
	mut out := []f64{len: c_out * ho * wo}
	for oc := 0; oc < c_out; oc++ {
		bv := if b.len > 0 { b[oc] } else { 0.0 }
		for oy := 0; oy < ho; oy++ {
			for ox := 0; ox < wo; ox++ {
				mut acc := bv
				for ic := 0; ic < c_in; ic++ {
					for ky := 0; ky < kh; ky++ {
						iy := oy * stride - pad + ky
						if iy < 0 || iy >= h_in {
							continue
						}
						for kx := 0; kx < kw; kx++ {
							ix := ox * stride - pad + kx
							if ix < 0 || ix >= w_in {
								continue
							}
							acc += x[(ic * h_in + iy) * w_in + ix] * w[((oc * c_in + ic) * kh + ky) * kw + kx]
						}
					}
				}
				out[(oc * ho + oy) * wo + ox] = acc
			}
		}
	}
	return out, ho, wo
}

fn ref_sdpa_f64(q []f64, k []f64, v []f64, q_len int, kv_len int, num_heads int, head_dim int) []f64 {
	hidden := num_heads * head_dim
	sc := 1.0 / math.sqrt(f64(head_dim))
	mut out := []f64{len: q_len * hidden}
	mut scores := []f64{len: kv_len}
	for h := 0; h < num_heads; h++ {
		ho := h * head_dim
		for qi := 0; qi < q_len; qi++ {
			qb := qi * hidden + ho
			mut mx := -1e300
			for ki := 0; ki < kv_len; ki++ {
				kb := ki * hidden + ho
				mut dot := 0.0
				for d := 0; d < head_dim; d++ {
					dot += q[qb + d] * k[kb + d]
				}
				scores[ki] = dot * sc
				if scores[ki] > mx {
					mx = scores[ki]
				}
			}
			mut se := 0.0
			for ki := 0; ki < kv_len; ki++ {
				scores[ki] = math.exp(scores[ki] - mx)
				se += scores[ki]
			}
			for d := 0; d < head_dim; d++ {
				mut acc := 0.0
				for ki := 0; ki < kv_len; ki++ {
					acc += (scores[ki] / se) * v[ki * hidden + ho + d]
				}
				out[qb + d] = acc
			}
		}
	}
	return out
}

fn to_f64(xs []f32) []f64 {
	mut out := []f64{len: xs.len}
	for i, v in xs {
		out[i] = f64(v)
	}
	return out
}

fn t2i_max_abs_diff(got []f32, want []f64) f64 {
	assert got.len == want.len
	mut mx := 0.0
	for i := 0; i < got.len; i++ {
		d := math.abs(f64(got[i]) - want[i])
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn test_spatial_hint_pixel_unshuffle_and_default_config() {
	def := cpu_arch_te.default_spatial_hint_config()
	assert def.in_channels == 3
	assert def.downscale_factor == 8
	assert def.channels == [320, 640, 1280, 1280]
	assert def.nums_rb == 2
	assert def.downsample_stages == [false, true, true, true]

	// Default downsample flags for empty downsample_stages must match SD1.5 [H/8, H/16, H/32, H/64].
	empty_ds_cfg := cpu_arch_te.SpatialHintConfig{
		in_channels:       1
		downscale_factor:  8
		channels:          [1, 1, 1, 1]
		nums_rb:           1
		ksize:             3
		sk:                false
		light_mode:        false
		activation:        .relu
		downsample_stages: []bool{}
	}
	flags := cpu_arch_te.resolve_spatial_downsample_flags(&empty_ds_cfg) or { panic(err) }
	assert flags == [false, true, true, true]

	// End-to-end SD1.5 pyramid check: 64x64 input -> [8x8, 4x4, 2x2, 1x1] = [H/8, H/16, H/32, H/64].
	mut p_stages := []cpu_arch_te.SpatialHintStage{cap: 4}
	for s := 0; s < 4; s++ {
		p_stages << cpu_arch_te.SpatialHintStage{
			downsample_before: flags[s]
			in_ch:             1
			out_ch:            1
			resnets:           [
				cpu_arch_te.SpatialHintResBlock{
					in_ch:    1
					out_ch:   1
					mid_ch:   1
					ksize:    3
					block1_w: ref_fill(9, f32(s + 1), 0.1)
					block1_b: [f32(0.0)]
					block2_w: ref_fill(9, f32(s + 5), 0.1)
					block2_b: [f32(0.0)]
				},
			]
		}
	}
	p_ad := cpu_arch_te.SpatialHintAdapter{
		config:    empty_ds_cfg
		conv_in_w: ref_fill(1 * 64 * 3 * 3, 2.0, 0.05)
		conv_in_b: [f32(0.0)]
		stages:    p_stages
	}
	p_maps := cpu_arch_te.spatial_hint_forward_cpu_f32(&p_ad, ref_fill(64 * 64, 1.0, 0.5), 1, 64, 64) or {
		panic(err)
	}
	assert p_maps.len == 4
	expected_hw := [8, 4, 2, 1]
	for s, exp_sz in expected_hw {
		assert p_maps[s].height == exp_sz && p_maps[s].width == exp_sz, 'stage ${s} got ${p_maps[s].height}x${p_maps[s].width}, want ${exp_sz}x${exp_sz}'
	}

	// Verify CUDA activation dispatch codes (including direct ReLU act_kind=3).
	assert spatial_hint_act_cuda_kind(.silu) == 0
	assert spatial_hint_act_cuda_kind(.gelu_tanh) == 1
	assert spatial_hint_act_cuda_kind(.relu) == 3

	// Verify BF16 conversion helper and default-DENY on freed/empty GPU weight caches.
	bf16_vals := adapter_f32_to_bf16_slice([f32(0.0), 1.5, -2.25])
	assert bf16_vals.len == 3
	assert gfl_bf16_to_f32(bf16_vals[0]) == 0.0
	assert gfl_bf16_to_f32(bf16_vals[1]) == 1.5
	assert gfl_bf16_to_f32(bf16_vals[2]) == -2.25

	mut empty_sh_gpu := SpatialHintGpuWeights{}
	empty_sh_gpu.free()
	assert !empty_sh_gpu.valid
	mut cache_denied := false
	validate_spatial_hint_gpu_weights(&p_ad, &empty_sh_gpu) or { cache_denied = true }
	assert cache_denied

	mut empty_cr_gpu := ControlRankGpuWeights{}
	empty_cr_gpu.free()
	assert !empty_cr_gpu.valid

	// Real 8x pixel unshuffle: [1, 3, 16, 16] -> [1, 192, 2, 2]
	x8 := ref_fill(1 * 3 * 16 * 16, 1.0, 1.0)
	unshuf8, c8, h8, w8 := cpu_arch_te.pixel_unshuffle_nchw_f32(x8, 1, 3, 16, 16, 8) or { panic(err) }
	assert c8 == 192 && h8 == 2 && w8 == 2
	assert unshuf8.len == x8.len
	// Spot-check exact mapping: oc = c*64 + dy*8 + dx at (oy=1, ox=1) -> (iy=8+dy, ix=8+dx)
	assert unshuf8[(2 * 64 + 3 * 8 + 5) * 4 + 3] == x8[(2 * 16 + 11) * 16 + 13]

	// Exact 2x unshuffle oracle
	x2 := [
		f32(1.0),
		2.0,
		3.0,
		4.0,
		5.0,
		6.0,
		7.0,
		8.0,
		9.0,
		10.0,
		11.0,
		12.0,
		13.0,
		14.0,
		15.0,
		16.0,
	]
	u2, c2, h2, w2 := cpu_arch_te.pixel_unshuffle_nchw_f32(x2, 1, 1, 4, 4, 2) or { panic(err) }
	assert c2 == 4 && h2 == 2 && w2 == 2
	want_u2 := [
		f32(1.0),
		3.0,
		9.0,
		11.0,
		2.0,
		4.0,
		10.0,
		12.0,
		5.0,
		7.0,
		13.0,
		15.0,
		6.0,
		8.0,
		14.0,
		16.0,
	]
	assert u2.len == want_u2.len
	for i, wv in want_u2 {
		assert u2[i] == wv
	}

	// Reject non-divisible dims and NaN
	mut failed := false
	cpu_arch_te.pixel_unshuffle_nchw_f32(x2, 1, 1, 4, 4, 3) or { failed = true }
	assert failed
	mut bad_x := x2.clone()
	bad_x[0] = f32(math.nan())
	failed = false
	cpu_arch_te.pixel_unshuffle_nchw_f32(bad_x, 1, 1, 4, 4, 2) or { failed = true }
	assert failed
}

fn test_spatial_hint_load_forward_and_inject_oracles() {
	dir := make_adapter_tmp_dir('spatial')
	defer {
		os.rmdir_all(dir) or {}
	}
	// Compact 2-stage full adapter (r=2, channels=[2, 4], nums_rb=1, ksize=3)
	cfg := cpu_arch_te.SpatialHintConfig{
		in_channels:       1
		downscale_factor:  2
		channels:          [2, 4]
		nums_rb:           1
		ksize:             3
		sk:                false
		light_mode:        false
		activation:        .relu
		downsample_stages: [false, true]
	}
	cin_w := ref_fill(2 * 4 * 3 * 3, 2.0, 0.2)
	cin_b := ref_fill(2, 3.0, 0.1)
	s0_b1w := ref_fill(2 * 2 * 3 * 3, 4.0, 0.15)
	s0_b1b := ref_fill(2, 5.0, 0.05)
	s0_b2w := ref_fill(2 * 2 * 3 * 3, 6.0, 0.15)
	s0_b2b := ref_fill(2, 7.0, 0.05)
	s1_inw := ref_fill(4 * 2 * 3 * 3, 8.0, 0.25)
	s1_inb := ref_fill(4, 9.0, 0.05)
	s1_b1w := ref_fill(4 * 4 * 3 * 3, 10.0, 0.1)
	s1_b1b := ref_fill(4, 11.0, 0.05)
	s1_b2w := ref_fill(4 * 4 * 3 * 3, 12.0, 0.1)
	s1_b2b := ref_fill(4, 13.0, 0.05)

	specs := [
		TensorSpec{'adapter.conv_in.weight', [i64(2), 4, 3, 3], cin_w, false},
		TensorSpec{'adapter.conv_in.bias', [i64(2)], cin_b, false},
		TensorSpec{'adapter.body.0.resnets.0.block1.weight', [i64(2), 2, 3, 3], s0_b1w, false},
		TensorSpec{'adapter.body.0.resnets.0.block1.bias', [i64(2)], s0_b1b, false},
		TensorSpec{'adapter.body.0.resnets.0.block2.weight', [i64(2), 2, 3, 3], s0_b2w, false},
		TensorSpec{'adapter.body.0.resnets.0.block2.bias', [i64(2)], s0_b2b, false},
		TensorSpec{'adapter.body.1.in_conv.weight', [i64(4), 2, 3, 3], s1_inw, false},
		TensorSpec{'adapter.body.1.in_conv.bias', [i64(4)], s1_inb, false},
		TensorSpec{'adapter.body.1.resnets.0.block1.weight', [i64(4), 4, 3, 3], s1_b1w, false},
		TensorSpec{'adapter.body.1.resnets.0.block1.bias', [i64(4)], s1_b1b, false},
		TensorSpec{'adapter.body.1.resnets.0.block2.weight', [i64(4), 4, 3, 3], s1_b2w, false},
		TensorSpec{'adapter.body.1.resnets.0.block2.bias', [i64(4)], s1_b2b, false},
	]
	p := os.join_path(dir, 'full_diffusers.safetensors')
	write_specs_safetensors(p, specs)
	ad := cpu_arch_te.load_spatial_hint_adapter_safetensors(p, &cfg) or { panic(err) }

	// Forward on [1, 1, 8, 8] -> unshuffle [1, 4, 4, 4] -> stage0 [1, 2, 4, 4] -> stage1 [1, 4, 2, 2]
	x := ref_fill(1 * 1 * 8 * 8, 1.5, 0.8)
	fmaps := cpu_arch_te.spatial_hint_forward_cpu_f32(&ad, x, 1, 8, 8) or { panic(err) }
	assert fmaps.len == 2
	assert fmaps[0].channels == 2 && fmaps[0].height == 4 && fmaps[0].width == 4
	assert fmaps[1].channels == 4 && fmaps[1].height == 2 && fmaps[1].width == 2

	// Independent FP64 oracle for stage 0 and stage 1
	unshuf, _, _, _ := cpu_arch_te.pixel_unshuffle_nchw_f32(x, 1, 1, 8, 8, 2) or { panic(err) }
	h0, _, _ := ref_conv2d_f64(to_f64(unshuf), 4, 4, 4, to_f64(cin_w), to_f64(cin_b),
		2, 3, 3, 1, 1)
	mut r0, _, _ := ref_conv2d_f64(h0, 2, 4, 4, to_f64(s0_b1w), to_f64(s0_b1b), 2, 3, 3,
		1, 1)
	for i := 0; i < r0.len; i++ {
		if r0[i] < 0.0 {
			r0[i] = 0.0
		}
	}
	r0, _, _ = ref_conv2d_f64(r0, 2, 4, 4, to_f64(s0_b2w), to_f64(s0_b2b), 2, 3, 3, 1, 1)
	mut want0 := []f64{len: h0.len}
	for i := 0; i < h0.len; i++ {
		want0[i] = h0[i] + r0[i]
	}
	assert t2i_max_abs_diff(fmaps[0].data, want0) < 1e-5

	// AvgPool 2x2: [2, 4, 4] -> [2, 2, 2]
	mut pool := []f64{len: 2 * 2 * 2}
	for ch := 0; ch < 2; ch++ {
		for oy := 0; oy < 2; oy++ {
			for ox := 0; ox < 2; ox++ {
				mut s := 0.0
				for dy := 0; dy < 2; dy++ {
					for dx := 0; dx < 2; dx++ {
						s += want0[(ch * 4 + oy * 2 + dy) * 4 + (ox * 2 + dx)]
					}
				}
				pool[(ch * 2 + oy) * 2 + ox] = s * 0.25
			}
		}
	}
	h1, _, _ := ref_conv2d_f64(pool, 2, 2, 2, to_f64(s1_inw), to_f64(s1_inb), 4, 3, 3, 1,
		1)
	mut r1, _, _ := ref_conv2d_f64(h1, 4, 2, 2, to_f64(s1_b1w), to_f64(s1_b1b), 4, 3, 3,
		1, 1)
	for i := 0; i < r1.len; i++ {
		if r1[i] < 0.0 {
			r1[i] = 0.0
		}
	}
	r1, _, _ = ref_conv2d_f64(r1, 4, 2, 2, to_f64(s1_b2w), to_f64(s1_b2b), 4, 3, 3, 1, 1)
	mut want1 := []f64{len: h1.len}
	for i := 0; i < h1.len; i++ {
		want1[i] = h1[i] + r1[i]
	}
	assert t2i_max_abs_diff(fmaps[1].data, want1) < 1e-5

	// Residual injection: exact identity at scale=0, exact add at scale=0.5
	base0 := ref_fill(fmaps[0].data.len, 21.0, 0.4)
	base1 := ref_fill(fmaps[1].data.len, 22.0, 0.4)
	mut unet_id := [base0.clone(), base1.clone()]
	cpu_arch_te.inject_spatial_hint_residuals_f32(mut unet_id, fmaps, 0.0) or { panic(err) }
	assert unet_id[0] == base0 && unet_id[1] == base1
	mut unet_sc := [base0.clone(), base1.clone()]
	cpu_arch_te.inject_spatial_hint_residuals_f32(mut unet_sc, fmaps, 0.5) or { panic(err) }
	for i := 0; i < base0.len; i++ {
		assert math.abs(f64(unet_sc[0][i]) - (f64(base0[i]) + 0.5 * f64(fmaps[0].data[i]))) < 1e-6
	}

	// Native flat layout + light mode test
	lcfg := cpu_arch_te.SpatialHintConfig{
		in_channels:       1
		downscale_factor:  2
		channels:          [4]
		nums_rb:           1
		ksize:             3
		sk:                false
		light_mode:        true
		activation:        .relu
		downsample_stages: [false]
	}
	lspecs := [
		TensorSpec{'conv_in.weight', [i64(4), 4, 3, 3], ref_fill(4 * 4 * 9, 1.0, 0.1), true},
		TensorSpec{'conv_in.bias', [i64(4)], ref_fill(4, 2.0, 0.1), true},
		TensorSpec{'body.0.conv1.weight', [i64(1), 4, 1, 1], ref_fill(4, 3.0, 0.1), false},
		TensorSpec{'body.0.conv1.bias', [i64(1)], [f32(0.05)], false},
		TensorSpec{'body.0.conv2.weight', [i64(1), 1, 3, 3], ref_fill(9, 4.0, 0.1), false},
		TensorSpec{'body.0.conv2.bias', [i64(1)], [f32(-0.02)], false},
		TensorSpec{'body.0.conv3.weight', [i64(4), 1, 1, 1], ref_fill(4, 5.0, 0.1), false},
		TensorSpec{'body.0.conv3.bias', [i64(4)], ref_fill(4, 6.0, 0.05), false},
	]
	lp := os.join_path(dir, 'light_flat.safetensors')
	write_specs_safetensors(lp, lspecs)
	lad := cpu_arch_te.load_spatial_hint_adapter_safetensors(lp, &lcfg) or { panic(err) }
	lf := cpu_arch_te.spatial_hint_forward_cpu_f32(&lad, ref_fill(16, 1.0, 0.5), 1, 4, 4) or { panic(err) }
	assert lf.len == 1 && lf[0].channels == 4 && lf[0].height == 2 && lf[0].width == 2

	// Default-DENY: missing tensor, shape mismatch, non-finite weight
	miss_p := os.join_path(dir, 'miss.safetensors')
	write_specs_safetensors(miss_p, specs[..specs.len - 1])
	mut rejected := false
	cpu_arch_te.load_spatial_hint_adapter_safetensors(miss_p, &cfg) or { rejected = true }
	assert rejected

	// sk=true expects 1x1 in_conv and optional [out_ch, cur_in, 1, 1] separate .sk branch.
	sk_cfg := cpu_arch_te.SpatialHintConfig{
		in_channels:       1
		downscale_factor:  2
		channels:          [2, 4]
		nums_rb:           1
		ksize:             3
		sk:                true
		light_mode:        false
		activation:        .relu
		downsample_stages: [false, true]
	}
	sk_inw := ref_fill(4 * 2 * 1 * 1, 14.0, 0.2)
	sk_inb := ref_fill(4, 15.0, 0.05)
	sk_skw := ref_fill(4 * 2 * 1 * 1, 16.0, 0.2)
	sk_skb := ref_fill(4, 17.0, 0.05)
	sk_specs := [
		TensorSpec{'adapter.conv_in.weight', [i64(2), 4, 3, 3], cin_w, false},
		TensorSpec{'adapter.conv_in.bias', [i64(2)], cin_b, false},
		TensorSpec{'adapter.body.0.resnets.0.block1.weight', [i64(2), 2, 3, 3], s0_b1w, false},
		TensorSpec{'adapter.body.0.resnets.0.block1.bias', [i64(2)], s0_b1b, false},
		TensorSpec{'adapter.body.0.resnets.0.block2.weight', [i64(2), 2, 3, 3], s0_b2w, false},
		TensorSpec{'adapter.body.0.resnets.0.block2.bias', [i64(2)], s0_b2b, false},
		TensorSpec{'adapter.body.1.in_conv.weight', [i64(4), 2, 1, 1], sk_inw, false},
		TensorSpec{'adapter.body.1.in_conv.bias', [i64(4)], sk_inb, false},
		TensorSpec{'adapter.body.1.resnets.0.sk.weight', [i64(4), 2, 1, 1], sk_skw, false},
		TensorSpec{'adapter.body.1.resnets.0.sk.bias', [i64(4)], sk_skb, false},
		TensorSpec{'adapter.body.1.resnets.0.block1.weight', [i64(4), 4, 3, 3], s1_b1w, false},
		TensorSpec{'adapter.body.1.resnets.0.block1.bias', [i64(4)], s1_b1b, false},
		TensorSpec{'adapter.body.1.resnets.0.block2.weight', [i64(4), 4, 3, 3], s1_b2w, false},
		TensorSpec{'adapter.body.1.resnets.0.block2.bias', [i64(4)], s1_b2b, false},
	]
	sk_p := os.join_path(dir, 'sk_true.safetensors')
	write_specs_safetensors(sk_p, sk_specs)
	sk_ad := cpu_arch_te.load_spatial_hint_adapter_safetensors(sk_p, &sk_cfg) or { panic(err) }
	assert sk_ad.stages[1].resnets[0].in_conv_k == 1
	assert sk_ad.stages[1].resnets[0].has_sk_conv
	sk_maps := cpu_arch_te.spatial_hint_forward_cpu_f32(&sk_ad, x, 1, 8, 8) or { panic(err) }
	assert sk_maps.len == 2 && sk_maps[1].channels == 4

	mut bad_specs := specs.clone()
	bad_specs[0] = TensorSpec{'adapter.conv_in.weight', [i64(2), 4, 1, 1], ref_fill(8, 1.0, 0.1), false}
	shape_p := os.join_path(dir, 'bad_shape.safetensors')
	write_specs_safetensors(shape_p, bad_specs)
	rejected = false
	cpu_arch_te.load_spatial_hint_adapter_safetensors(shape_p, &cfg) or { rejected = true }
	assert rejected

	mut nan_w := cin_w.clone()
	nan_w[3] = f32(math.inf(1))
	mut nan_specs := specs.clone()
	nan_specs[0] = TensorSpec{'adapter.conv_in.weight', [i64(2), 4, 3, 3], nan_w, false}
	nan_p := os.join_path(dir, 'nan.safetensors')
	write_specs_safetensors(nan_p, nan_specs)
	rejected = false
	cpu_arch_te.load_spatial_hint_adapter_safetensors(nan_p, &cfg) or { rejected = true }
	assert rejected
}

fn test_visual_encoder_and_linear_perceiver_adapters() {
	dir := make_adapter_tmp_dir('visual')
	defer {
		os.rmdir_all(dir) or {}
	}
	// 1. Compact ViT visual encoder forward check (image=4x4, patch=2x2 -> 4 patches + CLS = 5 tokens, dim=4, heads=2)
	enc := cpu_arch_te.VisualEncoderWeights{
		config:    cpu_arch_te.VisualEncoderConfig{
			image_size:  4
			patch_size:  2
			in_channels: 1
			embed_dim:   4
			num_layers:  1
			num_heads:   2
			mlp_dim:     6
			eps:         1e-5
			quick_gelu:  true
		}
		cls_token: ref_fill(4, 1.0, 0.2)
		patch_w:   ref_fill(4 * 1 * 2 * 2, 2.0, 0.2)
		patch_b:   ref_fill(4, 3.0, 0.1)
		pos_embed: ref_fill(5 * 4, 4.0, 0.1)
		pre_ln_w:  [f32(1.0), 1.0, 1.0, 1.0]
		pre_ln_b:  [f32(0.0), 0.0, 0.0, 0.0]
		layers:    [
			cpu_arch_te.VisualEncoderLayerWeights{
				ln1_w: [f32(1.0), 1.0, 1.0, 1.0]
				ln1_b: [f32(0.0), 0.0, 0.0, 0.0]
				q_w:   ref_fill(16, 5.0, 0.2)
				q_b:   ref_fill(4, 6.0, 0.05)
				k_w:   ref_fill(16, 7.0, 0.2)
				k_b:   ref_fill(4, 8.0, 0.05)
				v_w:   ref_fill(16, 9.0, 0.2)
				v_b:   ref_fill(4, 10.0, 0.05)
				o_w:   ref_fill(16, 11.0, 0.2)
				o_b:   ref_fill(4, 12.0, 0.05)
				ln2_w: [f32(1.0), 1.0, 1.0, 1.0]
				ln2_b: [f32(0.0), 0.0, 0.0, 0.0]
				fc1_w: ref_fill(24, 13.0, 0.2)
				fc1_b: ref_fill(6, 14.0, 0.05)
				fc2_w: ref_fill(24, 15.0, 0.2)
				fc2_b: ref_fill(4, 16.0, 0.05)
			},
		]
		post_ln_w: [f32(1.0), 1.0, 1.0, 1.0]
		post_ln_b: [f32(0.0), 0.0, 0.0, 0.0]
	}
	v_out, v_seq := cpu_arch_te.visual_encoder_forward_cpu_f32(&enc, ref_fill(16, 17.0, 0.5)) or { panic(err) }
	assert v_seq == 5 && v_out.len == 20
	for val in v_out {
		assert core.is_finite_f32(val)
	}
	mut empty_ve_gpu := VisualEncoderGpuWeights{}
	empty_ve_gpu.free()
	assert !empty_ve_gpu.valid
	mut ve_denied := false
	validate_visual_encoder_gpu_weights(&enc, &empty_ve_gpu) or { ve_denied = true }
	assert ve_denied

	// 2. Linear visual condition adapter safetensors load + projection + K/V oracle
	lcfg := cpu_arch_te.VisualProjConfig{
		kind:           .linear
		clip_dim:       4
		cross_attn_dim: 4
		num_tokens:     2
		eps:            1e-5
	}
	lspecs := [
		TensorSpec{'image_proj.proj.weight', [i64(8), 4], ref_fill(32, 1.0, 0.2), false},
		TensorSpec{'image_proj.proj.bias', [i64(8)], ref_fill(8, 2.0, 0.1), false},
		TensorSpec{'image_proj.norm.weight', [i64(4)], [f32(1.1), 0.9, 1.2, 0.8], false},
		TensorSpec{'image_proj.norm.bias', [i64(4)], [f32(0.1), -0.1, 0.05, 0.0], false},
		TensorSpec{'ip_adapter.0.to_k_ip.weight', [i64(4), 4], ref_fill(16, 3.0, 0.2), false},
		TensorSpec{'ip_adapter.0.to_v_ip.weight', [i64(4), 4], ref_fill(16, 4.0, 0.2), false},
		TensorSpec{'ip_adapter.1.to_k_ip.weight', [i64(4), 4], ref_fill(16, 5.0, 0.2), false},
		TensorSpec{'ip_adapter.1.to_v_ip.weight', [i64(4), 4], ref_fill(16, 6.0, 0.2), false},
	]
	lp := os.join_path(dir, 'ip_linear.safetensors')
	write_specs_safetensors(lp, lspecs)
	lad := cpu_arch_te.load_visual_condition_adapter_safetensors(lp, &lcfg, 2) or { panic(err) }
	pooled := v_out[0..4]
	tokens, nt := cpu_arch_te.visual_project_tokens_cpu_f32(&lad, pooled, 1) or { panic(err) }
	assert nt == 2 && tokens.len == 8
	k_ip, v_ip := cpu_arch_te.visual_project_kv_cpu_f32(&lad, 0, tokens, nt) or { panic(err) }
	assert k_ip.len == 8 && v_ip.len == 8

	// Reject seq_len != 1 for linear head
	mut bad_seq := false
	cpu_arch_te.visual_project_tokens_cpu_f32(&lad, v_out, 5) or { bad_seq = true }
	assert bad_seq

	// 3. Perceiver resampler head (3D latents [1, 2, 4]) safetensors load + forward
	pcfg := cpu_arch_te.VisualProjConfig{
		kind:           .perceiver_resampler
		clip_dim:       4
		cross_attn_dim: 4
		num_tokens:     2
		dim:            4
		depth:          1
		num_heads:      2
		ff_mult:        2
		eps:            1e-5
	}
	pspecs := [
		TensorSpec{'image_proj.latents', [i64(1), 2, 4], ref_fill(8, 1.0, 0.2), false},
		TensorSpec{'image_proj.proj_in.weight', [i64(4), 4], ref_fill(16, 2.0, 0.2), false},
		TensorSpec{'image_proj.proj_in.bias', [i64(4)], ref_fill(4, 3.0, 0.05), false},
		TensorSpec{'image_proj.layers.0.0.norm1.weight', [i64(4)], [f32(1.0), 1.0, 1.0, 1.0], false},
		TensorSpec{'image_proj.layers.0.0.norm1.bias', [i64(4)], [f32(0.0), 0.0, 0.0, 0.0], false},
		TensorSpec{'image_proj.layers.0.0.norm2.weight', [i64(4)], [f32(1.0), 1.0, 1.0, 1.0], false},
		TensorSpec{'image_proj.layers.0.0.norm2.bias', [i64(4)], [f32(0.0), 0.0, 0.0, 0.0], false},
		TensorSpec{'image_proj.layers.0.0.to_q.weight', [i64(4), 4], ref_fill(16, 4.0, 0.2), false},
		TensorSpec{'image_proj.layers.0.0.to_kv.weight', [i64(8), 4], ref_fill(32, 5.0, 0.2), false},
		TensorSpec{'image_proj.layers.0.0.to_out.weight', [i64(4), 4], ref_fill(16, 6.0, 0.2), false},
		TensorSpec{'image_proj.layers.0.1.0.weight', [i64(4)], [f32(1.0), 1.0, 1.0, 1.0], false},
		TensorSpec{'image_proj.layers.0.1.0.bias', [i64(4)], [f32(0.0), 0.0, 0.0, 0.0], false},
		TensorSpec{'image_proj.layers.0.1.1.weight', [i64(8), 4], ref_fill(32, 7.0, 0.2), false},
		TensorSpec{'image_proj.layers.0.1.3.weight', [i64(4), 8], ref_fill(32, 8.0, 0.2), false},
		TensorSpec{'image_proj.proj_out.weight', [i64(4), 4], ref_fill(16, 9.0, 0.2), false},
		TensorSpec{'image_proj.proj_out.bias', [i64(4)], ref_fill(4, 10.0, 0.05), false},
		TensorSpec{'image_proj.norm_out.weight', [i64(4)], [f32(1.0), 1.0, 1.0, 1.0], false},
		TensorSpec{'image_proj.norm_out.bias', [i64(4)], [f32(0.0), 0.0, 0.0, 0.0], false},
		TensorSpec{'ip_adapter.0.to_k_ip.weight', [i64(4), 4], ref_fill(16, 11.0, 0.2), false},
		TensorSpec{'ip_adapter.0.to_v_ip.weight', [i64(4), 4], ref_fill(16, 12.0, 0.2), false},
	]
	pp := os.join_path(dir, 'ip_resampler.safetensors')
	write_specs_safetensors(pp, pspecs)
	pad := cpu_arch_te.load_visual_condition_adapter_safetensors(pp, &pcfg, 1) or { panic(err) }
	ptoks, pnt := cpu_arch_te.visual_project_tokens_cpu_f32(&pad, v_out, v_seq) or { panic(err) }
	assert pnt == 2 && ptoks.len == 8
	for val in ptoks {
		assert core.is_finite_f32(val)
	}

	// Default-DENY missing ip_adapter.1.to_v_ip.weight
	mp := os.join_path(dir, 'ip_missing.safetensors')
	write_specs_safetensors(mp, lspecs[..lspecs.len - 1])
	mut miss_kv := false
	cpu_arch_te.load_visual_condition_adapter_safetensors(mp, &lcfg, 2) or { miss_kv = true }
	assert miss_kv
}

fn test_decoupled_cross_attention_fp64_oracle_and_identity() {
	q_len := 3
	txt_len := 4
	ip_len := 2
	num_heads := 2
	head_dim := 2
	hidden := num_heads * head_dim
	q := ref_fill(q_len * hidden, 1.0, 0.9)
	kt := ref_fill(txt_len * hidden, 2.0, 0.8)
	vt := ref_fill(txt_len * hidden, 3.0, 0.7)
	ki := ref_fill(ip_len * hidden, 4.0, 0.9)
	vi := ref_fill(ip_len * hidden, 5.0, 0.8)

	want_txt := ref_sdpa_f64(to_f64(q), to_f64(kt), to_f64(vt), q_len, txt_len, num_heads,
		head_dim)
	want_ip := ref_sdpa_f64(to_f64(q), to_f64(ki), to_f64(vi), q_len, ip_len, num_heads,
		head_dim)

	// scale == 0.0 must match text-only SDPA exactly
	out0 := cpu_arch_te.decoupled_cross_attention_cpu_f32(q, kt, vt, ki, vi, q_len, txt_len, ip_len,
		num_heads, head_dim, 0.0) or { panic(err) }
	assert t2i_max_abs_diff(out0, want_txt) < 1e-6

	// scale == 0.75 matches independent FP64 sum
	scale := f32(0.75)
	out_s := cpu_arch_te.decoupled_cross_attention_cpu_f32(q, kt, vt, ki, vi, q_len, txt_len, ip_len,
		num_heads, head_dim, scale) or { panic(err) }
	mut want_sum := []f64{len: want_txt.len}
	for i := 0; i < want_txt.len; i++ {
		want_sum[i] = want_txt[i] + f64(scale) * want_ip[i]
	}
	assert t2i_max_abs_diff(out_s, want_sum) < 1e-6

	// Reject non-finite scale
	mut bad := false
	cpu_arch_te.decoupled_cross_attention_cpu_f32(q, kt, vt, ki, vi, q_len, txt_len, ip_len, num_heads,
		head_dim, f32(math.nan())) or { bad = true }
	assert bad
}

fn test_control_rank_adapter_load_hint_and_lora_delta() {
	dir := make_adapter_tmp_dir('ctrl_rank')
	defer {
		os.rmdir_all(dir) or {}
	}
	h0_w := ref_fill(2 * 1 * 3 * 3, 1.0, 0.2)
	h0_b := ref_fill(2, 2.0, 0.05)
	h1_w := ref_fill(4 * 2 * 3 * 3, 3.0, 0.2)
	h1_b := ref_fill(4, 4.0, 0.05)
	lora_a := [f32(1.0), -0.5, 0.25, 0.5, 0.75, -1.0, 0.5, 0.25] // [2, 4]
	lora_b := [f32(0.5), -0.25, 0.25, 0.5, -0.5, 0.75] // [3, 2]
	alpha := [f32(4.0)] // alpha/rank = 4/2 = 2.0

	target := 'down_blocks.0.attn1.to_q'
	specs := [
		TensorSpec{'input_hint_block.0.weight', [i64(2), 1, 3, 3], h0_w, false},
		TensorSpec{'input_hint_block.0.bias', [i64(2)], h0_b, false},
		TensorSpec{'controlnet_cond_embedding.blocks.0.weight', [i64(4), 2, 3, 3], h1_w, false},
		TensorSpec{'controlnet_cond_embedding.blocks.0.bias', [i64(4)], h1_b, false},
		TensorSpec{'${target}.lora_down.weight', [i64(2), 4], lora_a, false},
		TensorSpec{'${target}.lora_up.weight', [i64(3), 2], lora_b, false},
		TensorSpec{'${target}.alpha', []i64{}, alpha, false},
	]
	p := os.join_path(dir, 'ctrl_lora.safetensors')
	write_specs_safetensors(p, specs)

	ad := cpu_arch_te.load_control_rank_adapter_safetensors_with_strides(p, ['input_hint_block.0',
		'controlnet_cond_embedding.blocks.0'], [target], [1, 2]) or { panic(err) }
	assert ad.kind == .control_lora
	assert ad.hint_layers.len == 2
	assert ad.hint_layers[0].stride == 1 && ad.hint_layers[1].stride == 2

	// Canonical 8-conv ControlNet stack preserves stride=1 on final 256->320 conv_out (8x, not 16x).
	ch_pairs := [[16, 3], [16, 16], [32, 16], [32, 32], [96, 32], [96, 96], [256, 96], [320, 256]]
	expected_st := [1, 1, 2, 1, 2, 1, 2, 1]
	mut total_down := 1
	for idx, cp in ch_pairs {
		st, pad := cpu_arch_te.infer_hint_conv_stride_pad(idx, 8, []int{}, cp[1], cp[0], 3, 3) or { panic(err) }
		assert st == expected_st[idx], 'canonical layer ${idx} stride got=${st} want=${expected_st[idx]}'
		assert pad == 1
		total_down *= st
	}
	assert total_down == 8

	// Hint forward verified against FP64 conv -> SiLU -> stride-2 conv
	hint := ref_fill(1 * 1 * 4 * 4, 5.0, 0.6)
	hout, hc, hh, hw := cpu_arch_te.control_rank_hint_forward_cpu_f32(&ad, hint, 1, 4, 4) or { panic(err) }
	assert hc == 4 && hh == 2 && hw == 2
	mut mid, _, _ := ref_conv2d_f64(to_f64(hint), 1, 4, 4, to_f64(h0_w), to_f64(h0_b),
		2, 3, 3, 1, 1)
	for i := 0; i < mid.len; i++ {
		mid[i] = mid[i] / (1.0 + math.exp(-mid[i]))
	}
	want_h, _, _ := ref_conv2d_f64(mid, 2, 4, 4, to_f64(h1_w), to_f64(h1_b), 4, 3, 3, 2,
		1)
	assert t2i_max_abs_diff(hout, want_h) < 1e-6

	// LoRA delta: out += scale_mult * (alpha/rank) * ((x @ A^T) @ B^T)
	x := [f32(1.0), 2.0, -1.0, 0.5, -0.5, 1.5, 0.25, -0.75] // [2, 4]
	base := [f32(0.1), 0.2, 0.3, -0.1, -0.2, -0.3] // [2, 3]
	mut out0 := base.clone()
	cpu_arch_te.control_rank_apply_delta_cpu_f32(&ad, target, x, mut out0, 2, 4, 3, 0.0) or { panic(err) }
	assert out0 == base

	mut out_s := base.clone()
	cpu_arch_te.control_rank_apply_delta_cpu_f32(&ad, target, x, mut out_s, 2, 4, 3, 0.5) or { panic(err) }
	// effective scale = 2.0 * 0.5 = 1.0
	for r := 0; r < 2; r++ {
		mut tmp := []f64{len: 2}
		for k := 0; k < 2; k++ {
			for j := 0; j < 4; j++ {
				tmp[k] += f64(x[r * 4 + j]) * f64(lora_a[k * 4 + j])
			}
		}
		for o := 0; o < 3; o++ {
			mut acc := 0.0
			for k := 0; k < 2; k++ {
				acc += tmp[k] * f64(lora_b[o * 2 + k])
			}
			assert math.abs(f64(out_s[r * 3 + o]) - (f64(base[r * 3 + o]) + acc)) < 1e-6
		}
	}

	// Exact erf GELU sanity check used in Perceiver Resampler FFN.
	assert math.abs(cpu_arch_te.adapter_gelu_erf_f64(0.5) - 0.5 * 0.5 * (1.0 + math.erf(0.5 / math.sqrt(2.0)))) < 1e-15
	// Default-DENY checks: missing required target, invalid prefix, missing bias, unknown runtime key
	mut denied := false
	cpu_arch_te.load_control_rank_adapter_safetensors(p, ['input_hint_block.0'], ['missing.target']) or {
		denied = true
	}
	assert denied
	denied = false
	cpu_arch_te.load_control_rank_adapter_safetensors(p, ['random_conv.0'], [target]) or { denied = true }
	assert denied
	denied = false
	cpu_arch_te.control_rank_apply_delta_cpu_f32(&ad, 'nope', x, mut out0, 2, 4, 3, 1.0) or { denied = true }
	assert denied
	denied = false
	cpu_arch_te.load_control_rank_adapter_safetensors(p, [], [target]) or { denied = true }
	assert denied

	// Dispatch helper: apply_control_rank_cpu_f32 matches separate hint + delta calls.
	mut out_disp := base.clone()
	hd, hcd, hhd, hwd := cpu_arch_te.apply_control_rank_cpu_f32(&ad, hint, 1, 4, 4, target, x, mut out_disp,
		2, 4, 3, 0.5) or { panic(err) }
	assert hcd == hc && hhd == hh && hwd == hw && hd == hout
	assert t2i_max_abs_diff(out_disp, to_f64(out_s)) == 0.0
}

fn test_apply_t2i_and_ip_adapter_cpu_dispatch() {
	// 1. T2I-Adapter dispatch matches forward + residual injection.
	dir := make_adapter_tmp_dir('dispatch')
	defer {
		os.rmdir_all(dir) or {}
	}
	t2i_cfg := cpu_arch_te.SpatialHintConfig{
		in_channels:       1
		downscale_factor:  2
		channels:          [2, 2]
		nums_rb:           1
		ksize:             3
		sk:                false
		light_mode:        false
		activation:        .relu
		downsample_stages: [false, true]
	}
	specs := [
		TensorSpec{'adapter.conv_in.weight', [i64(2), 4, 3, 3], ref_fill(2 * 4 * 9, 1.0, 0.1), false},
		TensorSpec{'adapter.conv_in.bias', [i64(2)], ref_fill(2, 2.0, 0.1), false},
		TensorSpec{'adapter.body.0.resnets.0.block1.weight', [i64(2), 2, 3, 3], ref_fill(2 * 2 * 9,
			3.0, 0.1), false},
		TensorSpec{'adapter.body.0.resnets.0.block1.bias', [i64(2)], ref_fill(2, 5.0, 0.1), false},
		TensorSpec{'adapter.body.0.resnets.0.block2.weight', [i64(2), 2, 3, 3], ref_fill(2 * 2 * 9,
			7.0, 0.1), false},
		TensorSpec{'adapter.body.0.resnets.0.block2.bias', [i64(2)], ref_fill(2, 9.0, 0.1), false},
		TensorSpec{'adapter.body.1.resnets.0.block1.weight', [i64(2), 2, 3, 3], ref_fill(2 * 2 * 9,
			4.0, 0.1), false},
		TensorSpec{'adapter.body.1.resnets.0.block1.bias', [i64(2)], ref_fill(2, 6.0, 0.1), false},
		TensorSpec{'adapter.body.1.resnets.0.block2.weight', [i64(2), 2, 3, 3], ref_fill(2 * 2 * 9,
			8.0, 0.1), false},
		TensorSpec{'adapter.body.1.resnets.0.block2.bias', [i64(2)], ref_fill(2, 10.0, 0.1), false},
	]
	tp := os.join_path(dir, 't2i.safetensors')
	write_specs_safetensors(tp, specs)
	tad := cpu_arch_te.load_spatial_hint_adapter_safetensors(tp, &t2i_cfg) or { panic(err) }
	hint := ref_fill(16, 11.0, 0.5)
	fref := cpu_arch_te.spatial_hint_forward_cpu_f32(&tad, hint, 1, 4, 4) or { panic(err) }
	mut u_ref := [fref[0].data.clone(), fref[1].data.clone()]
	for i in 0 .. u_ref.len {
		for j in 0 .. u_ref[i].len {
			u_ref[i][j] = 0.25
		}
	}
	mut u_disp := [u_ref[0].clone(), u_ref[1].clone()]
	cpu_arch_te.inject_spatial_hint_residuals_f32(mut u_ref, fref, 0.5) or { panic(err) }
	fdisp := cpu_arch_te.apply_t2i_adapter_cpu_f32(&tad, hint, 1, 4, 4, mut u_disp, 0.5) or { panic(err) }
	assert fdisp.len == fref.len
	assert t2i_max_abs_diff(u_disp[0], to_f64(u_ref[0])) == 0.0
	assert t2i_max_abs_diff(u_disp[1], to_f64(u_ref[1])) == 0.0

	// 2. IP-Adapter dispatch (ip_scale == 0.0 exact text-only identity, ip_scale > 0.0 full path).
	enc := cpu_arch_te.VisualEncoderWeights{
		config:    cpu_arch_te.VisualEncoderConfig{
			image_size:  4
			patch_size:  2
			in_channels: 1
			embed_dim:   4
			num_heads:   2
			mlp_dim:     4
			num_layers:  1
		}
		patch_w:   ref_fill(4 * 1 * 2 * 2, 1.0, 0.1)
		patch_b:   ref_fill(4, 2.0, 0.1)
		cls_token: ref_fill(4, 3.0, 0.1)
		pos_embed: ref_fill(5 * 4, 4.0, 0.1)
		layers:    [
			cpu_arch_te.VisualEncoderLayerWeights{
				ln1_w: ref_fill(4, 5.0, 0.1)
				ln1_b: ref_fill(4, 6.0, 0.1)
				q_w:   ref_fill(16, 7.0, 0.1)
				q_b:   ref_fill(4, 8.0, 0.1)
				k_w:   ref_fill(16, 9.0, 0.1)
				k_b:   ref_fill(4, 10.0, 0.1)
				v_w:   ref_fill(16, 11.0, 0.1)
				v_b:   ref_fill(4, 12.0, 0.1)
				o_w:   ref_fill(16, 13.0, 0.1)
				o_b:   ref_fill(4, 14.0, 0.1)
				ln2_w: ref_fill(4, 15.0, 0.1)
				ln2_b: ref_fill(4, 16.0, 0.1)
				fc1_w: ref_fill(16, 17.0, 0.1)
				fc1_b: ref_fill(4, 18.0, 0.1)
				fc2_w: ref_fill(16, 19.0, 0.1)
				fc2_b: ref_fill(4, 20.0, 0.1)
			},
		]
	}
	vad := cpu_arch_te.VisualConditionAdapter{
		proj_config: cpu_arch_te.VisualProjConfig{
			kind:           .linear
			clip_dim:       4
			cross_attn_dim: 4
			num_tokens:     2
		}
		proj_w:      ref_fill(8 * 4, 21.0, 0.1)
		proj_b:      ref_fill(8, 22.0, 0.1)
		proj_norm_w: ref_fill(4, 23.0, 0.1)
		proj_norm_b: ref_fill(4, 24.0, 0.1)
		kv_layers:   [
			cpu_arch_te.VisualCrossAttnKvLayer{
				layer_key: 'ip_adapter.0'
				to_k_w:    ref_fill(16, 25.0, 0.1)
				to_v_w:    ref_fill(16, 26.0, 0.1)
			},
		]
	}
	img := ref_fill(16, 27.0, 0.2)
	q := ref_fill(2 * 4, 28.0, 0.3)
	kt := ref_fill(2 * 4, 29.0, 0.3)
	vt := ref_fill(2 * 4, 30.0, 0.3)
	out_zero := cpu_arch_te.apply_ip_adapter_cpu_f32(&enc, &vad, img, 0, q, kt, vt, 2, 2, 2, 2, 0.0) or {
		panic(err)
	}
	txt_only := cpu_arch_te.sd35_sdpa(q, kt, vt, 2, 2, 2, 2) or { panic(err) }
	assert t2i_max_abs_diff(out_zero, to_f64(txt_only)) == 0.0
	out_ip := cpu_arch_te.apply_ip_adapter_cpu_f32(&enc, &vad, img, 0, q, kt, vt, 2, 2, 2, 2, 0.5) or {
		panic(err)
	}
	ve, _ := cpu_arch_te.visual_encoder_forward_cpu_f32(&enc, img) or { panic(err) }
	toks, nt := cpu_arch_te.visual_project_tokens_cpu_f32(&vad, ve[0..4].clone(), 1) or { panic(err) }
	ki, vi := cpu_arch_te.visual_project_kv_cpu_f32(&vad, 0, toks, nt) or { panic(err) }
	want_ip := cpu_arch_te.decoupled_cross_attention_cpu_f32(q, kt, vt, ki, vi, 2, 2, nt, 2, 2, 0.5) or {
		panic(err)
	}
	assert t2i_max_abs_diff(out_ip, to_f64(want_ip)) == 0.0
}
