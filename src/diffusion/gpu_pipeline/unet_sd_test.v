// Scope: SDXL/SD1.5 UNet configs, FP64 parity, micro-cond, Classic Multi-ControlNet, LoRA, denoising.
// Targets: SDXL+SD1.5 tiny forward parity, zero-conv identity, stacking order/linearity, Karras/DDIM loops.
// Invariants: FP64 diff < 1e-5, exact baseline on weight=0 and LoRA revert, mask=0 anchored, NaN rejected.
module gpu_pipeline

import math
import tokenizer
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_sd_flux
import diffusion.guidance

fn uref64_silu(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn uref64_gelu(x f64) f64 {
	k := math.sqrt(2.0 / math.pi)
	return 0.5 * x * (1.0 + math.tanh(k * (x + 0.044715 * x * x * x)))
}

fn uref64_linear(x []f64, w &cpu_arch.SdUnetLinear, rows int) []f64 {
	mut out := []f64{len: rows * w.out_dim}
	has_b := w.bias.len == w.out_dim
	for r := 0; r < rows; r++ {
		for o := 0; o < w.out_dim; o++ {
			mut acc := if has_b { f64(w.bias[o]) } else { 0.0 }
			for i := 0; i < w.in_dim; i++ {
				acc += x[r * w.in_dim + i] * f64(w.weight[o * w.in_dim + i])
			}
			out[r * w.out_dim + o] = acc
		}
	}
	return out
}

fn uref64_conv2d(x []f64, h_in int, w_in int, c &cpu_arch.SdUnetConv2d) ([]f64, int, int) {
	h_out := (h_in + 2 * c.pad_h - c.kh) / c.stride_h + 1
	w_out := (w_in + 2 * c.pad_w - c.kw) / c.stride_w + 1
	has_b := c.bias.len == c.out_ch
	mut out := []f64{len: c.out_ch * h_out * w_out}
	for oc := 0; oc < c.out_ch; oc++ {
		for oh := 0; oh < h_out; oh++ {
			for ow := 0; ow < w_out; ow++ {
				mut acc := if has_b { f64(c.bias[oc]) } else { 0.0 }
				for ic := 0; ic < c.in_ch; ic++ {
					for kh := 0; kh < c.kh; kh++ {
						ih := oh * c.stride_h - c.pad_h + kh
						if ih < 0 || ih >= h_in {
							continue
						}
						for kw := 0; kw < c.kw; kw++ {
							iw := ow * c.stride_w - c.pad_w + kw
							if iw < 0 || iw >= w_in {
								continue
							}
							wi := (((oc * c.in_ch) + ic) * c.kh + kh) * c.kw + kw
							acc += x[ic * h_in * w_in + ih * w_in + iw] * f64(c.weight[wi])
						}
					}
				}
				out[oc * h_out * w_out + oh * w_out + ow] = acc
			}
		}
	}
	return out, h_out, w_out
}

fn uref64_gn(x []f64, ch int, hw int, gn &cpu_arch.SdUnetGroupNorm, groups int, eps f64, silu bool) []f64 {
	gch := ch / groups
	gsz := gch * hw
	mut out := []f64{len: x.len}
	for g := 0; g < groups; g++ {
		cs := g * gch
		mut sum := 0.0
		for c := cs; c < cs + gch; c++ {
			for p := 0; p < hw; p++ {
				sum += x[c * hw + p]
			}
		}
		mean := sum / f64(gsz)
		mut var := 0.0
		for c := cs; c < cs + gch; c++ {
			for p := 0; p < hw; p++ {
				d := x[c * hw + p] - mean
				var += d * d
			}
		}
		inv := 1.0 / math.sqrt(var / f64(gsz) + eps)
		for c := cs; c < cs + gch; c++ {
			for p := 0; p < hw; p++ {
				v := (x[c * hw + p] - mean) * inv * f64(gn.gamma[c]) + f64(gn.beta[c])
				out[c * hw + p] = if silu { uref64_silu(v) } else { v }
			}
		}
	}
	return out
}

fn uref64_ln(x []f64, rows int, dim int, ln &cpu_arch.SdUnetLayerNorm, eps f64) []f64 {
	mut out := []f64{len: x.len}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut sum := 0.0
		for j := 0; j < dim; j++ {
			sum += x[off + j]
		}
		mean := sum / f64(dim)
		mut var := 0.0
		for j := 0; j < dim; j++ {
			d := x[off + j] - mean
			var += d * d
		}
		inv := 1.0 / math.sqrt(var / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = (x[off + j] - mean) * inv * f64(ln.gamma[j]) + f64(ln.beta[j])
		}
	}
	return out
}

fn uref64_mha(q []f64, k []f64, v []f64, ql int, kvl int, heads int, hdim int) []f64 {
	dim := heads * hdim
	scale := 1.0 / math.sqrt(f64(hdim))
	mut out := []f64{len: ql * dim}
	for hd := 0; hd < heads; hd++ {
		for qi := 0; qi < ql; qi++ {
			mut sc := []f64{len: kvl}
			mut mx := -1e300
			for ki := 0; ki < kvl; ki++ {
				mut dot := 0.0
				for d := 0; d < hdim; d++ {
					dot += q[qi * dim + hd * hdim + d] * k[ki * dim + hd * hdim + d]
				}
				sc[ki] = dot * scale
				if sc[ki] > mx {
					mx = sc[ki]
				}
			}
			mut den := 0.0
			for ki := 0; ki < kvl; ki++ {
				sc[ki] = math.exp(sc[ki] - mx)
				den += sc[ki]
			}
			for d := 0; d < hdim; d++ {
				mut acc := 0.0
				for ki := 0; ki < kvl; ki++ {
					acc += (sc[ki] / den) * v[ki * dim + hd * hdim + d]
				}
				out[qi * dim + hd * hdim + d] = acc
			}
		}
	}
	return out
}

fn uref64_sin(val f64, dim int) []f64 {
	half := dim / 2
	log_max := math.log(10000.0)
	mut out := []f64{len: dim}
	for i := 0; i < half; i++ {
		arg := val * math.exp(-log_max * f64(i) / f64(half))
		out[i] = math.cos(arg)
		out[half + i] = math.sin(arg)
	}
	return out
}

fn uref64_resnet(x []f64, h_in int, w_in int, t_emb []f64, rn &cpu_arch.SdUnetResnetWeights, cfg &cpu_arch.SdUnetConfig) []f64 {
	hw := h_in * w_in
	mut h := uref64_gn(x, rn.in_ch, hw, &rn.norm1, cfg.num_groups, f64(cfg.norm_eps), true)
	h, _, _ = uref64_conv2d(h, h_in, w_in, &rn.conv1)
	mut ts := []f64{len: t_emb.len}
	for i, v in t_emb {
		ts[i] = uref64_silu(v)
	}
	tp := uref64_linear(ts, &rn.time_proj, 1)
	for c := 0; c < rn.out_ch; c++ {
		for p := 0; p < hw; p++ {
			h[c * hw + p] += tp[c]
		}
	}
	h = uref64_gn(h, rn.out_ch, hw, &rn.norm2, cfg.num_groups, f64(cfg.norm_eps), true)
	h, _, _ = uref64_conv2d(h, h_in, w_in, &rn.conv2)
	sc := if rn.has_shortcut {
		s, _, _ := uref64_conv2d(x, h_in, w_in, &rn.conv_shortcut)
		s
	} else {
		x
	}
	mut out := []f64{len: h.len}
	for i := 0; i < h.len; i++ {
		out[i] = h[i] + sc[i]
	}
	return out
}

fn uref64_transformer(x []f64, ch int, h_in int, w_in int, ctx []f64, ctx_len int, tr &cpu_arch.SdUnetSpatialTransformerWeights, cfg &cpu_arch.SdUnetConfig) []f64 {
	hw := h_in * w_in
	n := uref64_gn(x, ch, hw, &tr.norm, cfg.num_groups, f64(cfg.norm_eps), false)
	pi, _, _ := uref64_conv2d(n, h_in, w_in, &tr.proj_in)
	mut seq := []f64{len: hw * ch}
	for p := 0; p < hw; p++ {
		for c := 0; c < ch; c++ {
			seq[p * ch + c] = pi[c * hw + p]
		}
	}
	heads := ch / cfg.attention_head_dim
	for blk in tr.blocks {
		n1 := uref64_ln(seq, hw, ch, &blk.norm1, f64(cfg.norm_eps))
		q1 := uref64_linear(n1, &blk.attn1_q, hw)
		k1 := uref64_linear(n1, &blk.attn1_k, hw)
		v1 := uref64_linear(n1, &blk.attn1_v, hw)
		o1 := uref64_linear(uref64_mha(q1, k1, v1, hw, hw, heads, cfg.attention_head_dim),
			&blk.attn1_o, hw)
		for i := 0; i < seq.len; i++ {
			seq[i] += o1[i]
		}
		n2 := uref64_ln(seq, hw, ch, &blk.norm2, f64(cfg.norm_eps))
		q2 := uref64_linear(n2, &blk.attn2_q, hw)
		k2 := uref64_linear(ctx, &blk.attn2_k, ctx_len)
		v2 := uref64_linear(ctx, &blk.attn2_v, ctx_len)
		o2 := uref64_linear(uref64_mha(q2, k2, v2, hw, ctx_len, heads, cfg.attention_head_dim),
			&blk.attn2_o, hw)
		for i := 0; i < seq.len; i++ {
			seq[i] += o2[i]
		}
		n3 := uref64_ln(seq, hw, ch, &blk.norm3, f64(cfg.norm_eps))
		vg := uref64_linear(n3, &blk.ff_proj1, hw)
		fd := blk.ff_proj1.out_dim / 2
		mut act := []f64{len: hw * fd}
		for r := 0; r < hw; r++ {
			for j := 0; j < fd; j++ {
				act[r * fd + j] = vg[r * 2 * fd + j] * uref64_gelu(vg[r * 2 * fd + fd + j])
			}
		}
		fo := uref64_linear(act, &blk.ff_proj2, hw)
		for i := 0; i < seq.len; i++ {
			seq[i] += fo[i]
		}
	}
	mut nchw := []f64{len: ch * hw}
	for c := 0; c < ch; c++ {
		for p := 0; p < hw; p++ {
			nchw[c * hw + p] = seq[p * ch + c]
		}
	}
	po, _, _ := uref64_conv2d(nchw, h_in, w_in, &tr.proj_out)
	mut out := []f64{len: x.len}
	for i := 0; i < x.len; i++ {
		out[i] = x[i] + po[i]
	}
	return out
}

fn uref64_unet_forward(cfg &cpu_arch.SdUnetConfig, w &cpu_arch.SdUnetWeights, lat []f32, width int, height int, sigma f32, ctx []f32, ctx_len int, pooled []f32, micro cpu_arch.SdxlMicroCond) []f64 {
	c_in := 1.0 / math.sqrt(f64(sigma) * f64(sigma) + 1.0)
	mut x := []f64{len: lat.len}
	for i, v in lat {
		x[i] = f64(v) * c_in
	}
	mut c64 := []f64{len: ctx.len}
	for i, v in ctx {
		c64[i] = f64(v)
	}
	ts := uref64_ddpm_sigma_to_timestep(f64(sigma))
	mut th := uref64_linear(uref64_sin(ts, w.time_mlp1.in_dim), &w.time_mlp1, 1)
	for i := 0; i < th.len; i++ {
		th[i] = uref64_silu(th[i])
	}
	mut t_emb := uref64_linear(th, &w.time_mlp2, 1)
	if cfg.use_micro_cond {
		mut av := []f64{}
		for v in pooled {
			av << f64(v)
		}
		for fv in [micro.orig_h, micro.orig_w, micro.crop_y, micro.crop_x, micro.target_h,
			micro.target_w] {
			av << uref64_sin(f64(fv), cfg.add_time_proj_dim)
		}
		mut ah := uref64_linear(av, &w.add_linear1, 1)
		for i := 0; i < ah.len; i++ {
			ah[i] = uref64_silu(ah[i])
		}
		ae := uref64_linear(ah, &w.add_linear2, 1)
		for i := 0; i < t_emb.len; i++ {
			t_emb[i] += ae[i]
		}
	}
	mut h, mut ch_h, mut ch_w := uref64_conv2d(x, height, width, &w.conv_in)
	mut skips := [][]f64{}
	skips << h.clone()
	for li, blk in w.down_blocks {
		ch := cfg.block_channels[li]
		for ji, rn in blk.resnets {
			h = uref64_resnet(h, ch_h, ch_w, t_emb, &rn, cfg)
			if ji < blk.attentions.len {
				h = uref64_transformer(h, ch, ch_h, ch_w, c64, ctx_len, &blk.attentions[ji], cfg)
			}
			skips << h.clone()
		}
		if blk.has_downsample {
			h, ch_h, ch_w = uref64_conv2d(h, ch_h, ch_w, &blk.downsample)
			skips << h.clone()
		}
	}
	h = uref64_resnet(h, ch_h, ch_w, t_emb, &w.mid_block.resnet1, cfg)
	if w.mid_block.has_attention {
		h = uref64_transformer(h, cfg.block_channels[cfg.block_channels.len - 1], ch_h, ch_w, c64,
			ctx_len, &w.mid_block.attention, cfg)
	}
	h = uref64_resnet(h, ch_h, ch_w, t_emb, &w.mid_block.resnet2, cfg)
	mut cur_ch := cfg.block_channels[cfg.block_channels.len - 1]
	for ui, blk in w.up_blocks {
		lv := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[lv]
		for ji, rn in blk.resnets {
			sk := skips.pop()
			mut cat := []f64{cap: h.len + sk.len}
			cat << h
			cat << sk
			h = uref64_resnet(cat, ch_h, ch_w, t_emb, &rn, cfg)
			cur_ch = out_ch
			if ji < blk.attentions.len {
				h = uref64_transformer(h, cur_ch, ch_h, ch_w, c64, ctx_len, &blk.attentions[ji],
					cfg)
			}
		}
		if blk.has_upsample {
			oh := ch_h * 2
			ow := ch_w * 2
			mut up := []f64{len: cur_ch * oh * ow}
			for c := 0; c < cur_ch; c++ {
				for y := 0; y < oh; y++ {
					for xx := 0; xx < ow; xx++ {
						up[c * oh * ow + y * ow + xx] = h[c * ch_h * ch_w + (y >> 1) * ch_w +
							(xx >> 1)]
					}
				}
			}
			h, ch_h, ch_w = uref64_conv2d(up, oh, ow, &blk.upsample)
		}
	}
	no := uref64_gn(h, cur_ch, ch_h * ch_w, &w.norm_out, cfg.num_groups, f64(cfg.norm_eps), true)
	out, _, _ := uref64_conv2d(no, ch_h, ch_w, &w.conv_out)
	return out
}

fn tiny_sdxl_cfg() cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:               .sdxl
		in_channels:        4
		out_channels:       4
		block_channels:     [4, 8]
		layers_per_block:   1
		transformer_depths: [0, 1]
		attention_head_dim: 4
		context_dim:        8
		time_embed_dim:     8
		add_time_proj_dim:  4
		projection_dim:     8 + 6 * 4
		pooled_dim:         8
		num_groups:         2
		norm_eps:           1e-5
		use_micro_cond:     true
	}
}

fn tiny_sd15_cfg() cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:               .sd15
		in_channels:        4
		out_channels:       4
		block_channels:     [4, 8]
		layers_per_block:   1
		transformer_depths: [1, 1]
		attention_head_dim: 4
		context_dim:        6
		time_embed_dim:     8
		add_time_proj_dim:  0
		projection_dim:     0
		pooled_dim:         0
		num_groups:         2
		norm_eps:           1e-5
		use_micro_cond:     false
	}
}

fn unet_test_max_diff_32_64(a []f32, b []f64) f64 {
	mut mx := 0.0
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - b[i])
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn unet_test_max_diff_32(a []f32, b []f32) f64 {
	mut mx := 0.0
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - f64(b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn test_sd_unet_configs_and_validation() {
	xl := cpu_arch.sdxl_unet_config()
	xl.validate() or { panic(err) }
	assert xl.in_channels == 4
	assert xl.out_channels == 4
	assert xl.block_channels == [320, 640, 1280]
	assert xl.context_dim == 2048
	assert xl.add_time_proj_dim == 256
	assert xl.projection_dim == 2816
	assert xl.use_micro_cond

	s15 := cpu_arch.sd15_unet_config()
	s15.validate() or { panic(err) }
	assert s15.block_channels == [320, 640, 1280, 1280]
	assert s15.context_dim == 768
	assert !s15.use_micro_cond

	bad := cpu_arch.SdUnetConfig{
		arch:               .sdxl
		block_channels:     [320]
		transformer_depths: [0, 1]
	}
	mut failed := false
	bad.validate() or { failed = true }
	assert failed
}

fn test_sd_unet_fp64_parity_sdxl_and_sd15() {
	// SDXL tiny config with micro-conditioning
	xl_cfg := tiny_sdxl_cfg()
	xl_w := init_sd_unet_deterministic_weights(xl_cfg, 100) or { panic(err) }
	xl_pipe := cpu_arch.SdUnetPipeline{
		cfg:     xl_cfg
		weights: xl_w
	}
	lat := core.philox_randn_f32(200, 4 * 4 * 4)
	xl_ctx := core.philox_randn_f32(201, 3 * xl_cfg.context_dim)
	xl_pooled := core.philox_randn_f32(202, xl_cfg.pooled_dim)
	micro_a := cpu_arch.SdxlMicroCond{
		orig_h:   512
		orig_w:   512
		crop_y:   0
		crop_x:   0
		target_h: 512
		target_w: 512
	}
	got_xl := cpu_arch.sd_unet_forward(&xl_pipe, lat, 4, 4, 1.2, xl_ctx, 3, xl_pooled, micro_a, [],
		[], [], 0, 0, 0.5) or { panic(err) }
	ref_xl := uref64_unet_forward(&xl_cfg, &xl_w, lat, 4, 4, 1.2, xl_ctx, 3, xl_pooled, micro_a)
	assert unet_test_max_diff_32_64(got_xl, ref_xl) < 1e-5

	// SDXL micro-conditioning sensitivity check
	micro_b := cpu_arch.SdxlMicroCond{
		orig_h:   1024
		orig_w:   768
		crop_y:   64
		crop_x:   32
		target_h: 1024
		target_w: 768
	}
	got_xl_b := cpu_arch.sd_unet_forward(&xl_pipe, lat, 4, 4, 1.2, xl_ctx, 3, xl_pooled, micro_b, [],
		[], [], 0, 0, 0.5) or { panic(err) }
	assert unet_test_max_diff_32(got_xl, got_xl_b) > 1e-4

	// SD1.5 tiny config without micro-conditioning
	s15_cfg := tiny_sd15_cfg()
	s15_w := init_sd_unet_deterministic_weights(s15_cfg, 300) or { panic(err) }
	s15_pipe := cpu_arch.SdUnetPipeline{
		cfg:     s15_cfg
		weights: s15_w
	}
	s15_ctx := core.philox_randn_f32(301, 2 * s15_cfg.context_dim)
	got_15 := cpu_arch.sd_unet_forward(&s15_pipe, lat, 4, 4, 0.8, s15_ctx, 2, [], cpu_arch.SdxlMicroCond{}, [],
		[], [], 0, 0, 0.5) or { panic(err) }
	ref_15 := uref64_unet_forward(&s15_cfg, &s15_w, lat, 4, 4, 0.8, s15_ctx, 2, [],
		cpu_arch.SdxlMicroCond{})
	assert unet_test_max_diff_32_64(got_15, ref_15) < 1e-5
}

fn test_classic_multi_controlnet_identity_and_linearity() {
	cfg := tiny_sdxl_cfg()
	weights := init_sd_unet_deterministic_weights(cfg, 400) or { panic(err) }
	cn_zero := cpu_arch.init_classic_controlnet_deterministic(&cfg, 'zero-cn', 410, [2], 0.0) or {
		panic(err)
	}
	cn_a := cpu_arch.init_classic_controlnet_deterministic(&cfg, 'edge-cn', 420, [2], 0.4) or {
		panic(err)
	}
	cn_b := cpu_arch.init_classic_controlnet_deterministic(&cfg, 'depth-cn', 430, [2], 0.4) or {
		panic(err)
	}
	pipe := cpu_arch.SdUnetPipeline{
		cfg:         cfg
		weights:     weights
		controlnets: [cn_zero, cn_a, cn_b]
	}

	// Build RGB control map (8x8 -> 2x downsample -> 4x4 latent).
	mut rgb := []u8{len: 8 * 8 * 3}
	for i := 0; i < rgb.len; i++ {
		rgb[i] = u8((i * 37) % 256)
	}
	hint_a := cpu_arch.rgb_hwc_u8_to_nchw_f32(rgb, 8, 8) or { panic(err) }
	mut rgb_b := []u8{len: 8 * 8 * 3}
	for i := 0; i < rgb_b.len; i++ {
		rgb_b[i] = u8((i * 73 + 19) % 256)
	}
	hint_b := cpu_arch.rgb_hwc_u8_to_nchw_f32(rgb_b, 8, 8) or { panic(err) }

	lat := core.philox_randn_f32(450, 4 * 4 * 4)
	ctx := core.philox_randn_f32(451, 2 * cfg.context_dim)
	pooled := core.philox_randn_f32(452, cfg.pooled_dim)
	micro := cpu_arch.SdxlMicroCond{}

	// Direct zero-conv check: zero_conv_scale=0.0 yields exact zero residuals.
	t_emb := core.philox_randn_f32(453, cfg.time_embed_dim)
	z_downs, z_mid := cpu_arch.classic_controlnet_forward(&cfg, &cn_zero, lat, 4, 4, t_emb, ctx, 2,
		hint_a, 8, 8) or { panic(err) }
	for d in z_downs {
		for v in d {
			assert v == 0.0
		}
	}
	for v in z_mid {
		assert v == 0.0
	}

	// Weight=0 preserves exact bit-for-bit UNet identity.
	base := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, ctx, 2, pooled, micro, [], [], [], 0, 0,
		0.5) or { panic(err) }
	u_zero := core.ControlNetUnit{
		model:          'edge-cn'
		image_b64:      'AA'
		weight:         0.0
		guidance_start: 0.0
		guidance_end:   1.0
	}
	with_zero := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, ctx, 2, pooled, micro, [], [u_zero],
		[hint_a], 8, 8, 0.5) or { panic(err) }
	assert with_zero == base

	// Weight>0 creates measurable shift.
	u_a := core.ControlNetUnit{
		model:          'edge-cn'
		image_b64:      'AA'
		weight:         0.8
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .balanced
	}
	u_b := core.ControlNetUnit{
		model:          'depth-cn'
		image_b64:      'AA'
		weight:         0.6
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .control_priority
	}
	with_a := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, ctx, 2, pooled, micro, [], [u_a],
		[hint_a], 8, 8, 0.5) or { panic(err) }
	assert unet_test_max_diff_32(with_a, base) > 1e-4

	// Stacking order invariance (AB == BA within float associativity).
	out_ab := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, ctx, 2, pooled, micro, [], [u_a, u_b],
		[hint_a, hint_b], 8, 8, 0.5) or { panic(err) }
	out_ba := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, ctx, 2, pooled, micro, [], [u_b, u_a],
		[hint_b, hint_a], 8, 8, 0.5) or { panic(err) }
	assert unet_test_max_diff_32(out_ab, out_ba) < 1e-6

	// Direct residual linearity proof: R(2*w_a) == 2 * R(w_a).
	ad, _ := cpu_arch.classic_controlnet_forward(&cfg, &cn_a, lat, 4, 4, t_emb, ctx, 2, hint_a, 8, 8) or {
		panic(err)
	}
	bd, _ := cpu_arch.classic_controlnet_forward(&cfg, &cn_b, lat, 4, 4, t_emb, ctx, 2, hint_b, 8, 8) or {
		panic(err)
	}
	mut sum_r := []f32{len: ad[0].len}
	core.accumulate_control_residuals_f32(mut sum_r, [ad[0], bd[0]], [f32(0.5), 1.5]) or { panic(err) }
	for i := 0; i < sum_r.len; i++ {
		exp_v := f32(0.5) * ad[0][i] + f32(1.5) * bd[0][i]
		assert math.abs(f64(sum_r[i]) - f64(exp_v)) < 1e-6
	}
}

fn test_sd_unet_lora_and_karras_ddim_denoising() {
	cfg := tiny_sdxl_cfg()
	weights := init_sd_unet_deterministic_weights(cfg, 600) or { panic(err) }
	mk_lora := fn (name string, seed u64, dim int) cpu_arch.SdUnetLoraAdapter {
		mut layers := map[string]core.RuntimeLoraLayer{}
		layers['mid_block.attentions.0.transformer_blocks.0.attn1.to_out'] = core.RuntimeLoraLayer{
			a_weights: core.philox_randn_f32(seed, 2 * dim)
			b_weights: core.philox_randn_f32(seed + 1, dim * 2)
			rank:      2
			in_dim:    dim
			out_dim:   dim
			scale:     0.6
		}
		return cpu_arch.SdUnetLoraAdapter{
			name:   name
			layers: layers
		}
	}
	pipe := cpu_arch.SdUnetPipeline{
		cfg:           cfg
		weights:       weights
		lora_adapters: [mk_lora('la', 610, 8), mk_lora('lb', 620, 8)]
	}
	lat := core.philox_randn_f32(630, 4 * 4 * 4)
	pos_ctx := core.philox_randn_f32(631, 2 * cfg.context_dim)
	neg_ctx := core.philox_randn_f32(632, 2 * cfg.context_dim)
	pos_p := core.philox_randn_f32(633, cfg.pooled_dim)
	neg_p := core.philox_randn_f32(634, cfg.pooled_dim)
	micro := cpu_arch.SdxlMicroCond{}

	// Non-destructive LoRA A -> B -> none exact baseline identity.
	base := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, pos_ctx, 2, pos_p, micro, [], [], [], 0, 0,
		0.5) or { panic(err) }
	out_a := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, pos_ctx, 2, pos_p, micro, [
		core.LoraUnit{
			name:   'la'
			weight: 1.0
		},
	], [], [], 0, 0, 0.5) or { panic(err) }
	out_b := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, pos_ctx, 2, pos_p, micro, [
		core.LoraUnit{
			name:   'lb'
			weight: 1.0
		},
	], [], [], 0, 0, 0.5) or { panic(err) }
	reverted := cpu_arch.sd_unet_forward(&pipe, lat, 4, 4, 1.0, pos_ctx, 2, pos_p, micro, [], [], [],
		0, 0, 0.5) or { panic(err) }
	assert unet_test_max_diff_32(out_a, base) > 1e-4
	assert unet_test_max_diff_32(out_b, base) > 1e-4
	assert unet_test_max_diff_32(out_a, out_b) > 1e-4
	assert reverted == base

	// Single denoise step
	step_out := cpu_arch.sd_unet_denoise_step_rescaled(&pipe, lat, 4, 4, 2.0, 1.0, 5.0, pipe.rescale_phi,
		pos_ctx, 2, pos_p, neg_ctx, 2, neg_p, micro, [], [], [], 0, 0, 0.2) or { panic(err) }
	assert unet_test_max_diff_32(step_out, lat) > 1e-4

	// resolved_mid_depth fallback and explicit override
	assert cfg.resolved_mid_depth() == cfg.transformer_depths[cfg.transformer_depths.len - 1]
	xl_def := cpu_arch.sdxl_unet_config()
	assert xl_def.resolved_mid_depth() == xl_def.transformer_depths[xl_def.transformer_depths.len - 1]
	xl_ovr := cpu_arch.SdUnetConfig{
		...xl_def
		mid_transformer_depth: 2
	}
	assert xl_ovr.resolved_mid_depth() == 2

	// sd_unet_denoise_step_rescaled parity at phi=0.0, divergence at phi=0.7, and bounds guard
	step_r0 := cpu_arch.sd_unet_denoise_step_rescaled(&pipe, lat, 4, 4, 2.0, 1.0, 5.0, 0.0, pos_ctx,
		2, pos_p, neg_ctx, 2, neg_p, micro, [], [], [], 0, 0, 0.2) or { panic(err) }
	assert step_r0 == step_out
	step_r7 := cpu_arch.sd_unet_denoise_step_rescaled(&pipe, lat, 4, 4, 2.0, 1.0, 5.0, 0.7, pos_ctx,
		2, pos_p, neg_ctx, 2, neg_p, micro, [], [], [], 0, 0, 0.2) or { panic(err) }
	assert step_r7.len == lat.len
	for v in step_r7 {
		assert core.is_finite_f32(v)
	}
	assert unet_test_max_diff_32(step_r7, step_r0) > 1e-5
	for bad_phi in [f32(-0.1), f32(1.2), f32(math.nan())] {
		mut rejected := false
		_ = cpu_arch.sd_unet_denoise_step_rescaled(&pipe, lat, 4, 4, 2.0, 1.0, 5.0, bad_phi, pos_ctx,
			2, pos_p, neg_ctx, 2, neg_p, micro, [], [], [], 0, 0, 0.2) or {
			rejected = true
			[]f32{}
		}
		assert rejected, 'expected reject for bad rescale_phi=${bad_phi}'
	}

	// Karras deterministic denoising
	k1 := cpu_arch.run_sd_unet_denoising(&pipe, &cpu_arch.SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   5.0
		denoise:     1.0
		scheduler:   .karras
		seed:        77
		pos_context: pos_ctx
		pos_ctx_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_ctx_len: 2
		neg_pooled:  neg_p
		micro_cond:  micro
	}) or { panic(err) }
	k2 := cpu_arch.run_sd_unet_denoising(&pipe, &cpu_arch.SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   5.0
		denoise:     1.0
		scheduler:   .karras
		seed:        77
		pos_context: pos_ctx
		pos_ctx_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_ctx_len: 2
		neg_pooled:  neg_p
		micro_cond:  micro
	}) or { panic(err) }
	assert k1.steps_run == 4
	assert k1.latent == k2.latent

	// DDIM denoising + inpaint mask preservation (mask=0 stays equal to init_latent at final step).
	mut mask := []f32{len: 16}
	for i := 0; i < 8; i++ {
		mask[i] = 1.0
	}
	ddim_res := cpu_arch.run_sd_unet_denoising(&pipe, &cpu_arch.SdUnetDenoiseParams{
		width:        4
		height:       4
		steps:        4
		cfg_scale:    1.0
		denoise:      0.5
		scheduler:    .ddim
		seed:         88
		pos_context:  pos_ctx
		pos_ctx_len:  2
		pos_pooled:   pos_p
		micro_cond:   micro
		init_latent:  lat
		inpaint_mask: mask
	}) or { panic(err) }
	assert ddim_res.steps_run == 2
	for c := 0; c < 4; c++ {
		for p := 8; p < 16; p++ {
			idx := c * 16 + p
			assert math.abs(f64(ddim_res.latent[idx]) - f64(lat[idx])) < 1e-6
		}
	}

	// NaN rejection
	mut bad_lat := lat.clone()
	bad_lat[3] = f32(math.nan())
	mut caught_nan := false
	cpu_arch.sd_unet_forward(&pipe, bad_lat, 4, 4, 1.0, pos_ctx, 2, pos_p, micro, [], [], [], 0, 0,
		0.5) or { caught_nan = true }
	assert caught_nan
}

// init_sd_unet_deterministic_weights constructs deterministic seeded FP32 UNet weights.
fn init_sd_unet_deterministic_weights(cfg cpu_arch.SdUnetConfig, seed u64) !cpu_arch.SdUnetWeights {
	cfg.validate()!
	conv_in, down_blocks, mid_block, mut res_chs := cpu_arch.sd_unet_det_encoder(&cfg, seed)
	mut cur_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mut up_blocks := []cpu_arch.SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui := 0; ui < cfg.block_channels.len; ui++ {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		depth := cfg.transformer_depths[level]
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
		mut attns := []cpu_arch.SdUnetSpatialTransformerWeights{}
		for ji := 0; ji < cfg.layers_per_block + 1; ji++ {
			skip_ch := res_chs.pop()
			bs := seed + u64(70000 + ui * 1000 + ji * 200)
			resnets << cpu_arch.sd_unet_det_resnet(bs, cur_ch + skip_ch, out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
			if depth > 0 {
				attns << cpu_arch.sd_unet_det_transformer(bs + 50, out_ch, cfg.context_dim, depth)
			}
		}
		has_us := level > 0
		us := if has_us {
			cpu_arch.sd_unet_det_conv(seed + u64(70000 + ui * 1000 + 900), cur_ch, cur_ch, 3, 1, 1, 0.5)
		} else {
			cpu_arch.SdUnetConv2d{}
		}
		up_blocks << cpu_arch.SdUnetUpBlockWeights{
			resnets:      resnets
			attentions:   attns
			has_upsample: has_us
			upsample:     us
		}
	}
	t_in_dim := cfg.block_channels[0]
	add_l1 := if cfg.use_micro_cond {
		cpu_arch.sd_unet_det_linear(seed + 11, cfg.projection_dim, cfg.time_embed_dim, 0.5)
	} else {
		cpu_arch.SdUnetLinear{}
	}
	add_l2 := if cfg.use_micro_cond {
		cpu_arch.sd_unet_det_linear(seed + 12, cfg.time_embed_dim, cfg.time_embed_dim, 0.5)
	} else {
		cpu_arch.SdUnetLinear{}
	}
	return cpu_arch.SdUnetWeights{
		time_mlp1:   cpu_arch.sd_unet_det_linear(seed + 9, t_in_dim, cfg.time_embed_dim, 0.5)
		time_mlp2:   cpu_arch.sd_unet_det_linear(seed + 10, cfg.time_embed_dim, cfg.time_embed_dim, 0.5)
		add_linear1: add_l1
		add_linear2: add_l2
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    cpu_arch.sd_unet_det_gn(cur_ch)
		conv_out:    cpu_arch.sd_unet_det_conv(seed + 99000, cur_ch, cfg.out_channels, 3, 1, 1, 0.5)
	}
}

fn uref64_ddpm_sigma_to_timestep(s f64) f64 {
	sb0 := math.sqrt(0.00085)
	sb1 := math.sqrt(0.012)
	mut ab := 1.0
	mut sigs := []f64{len: 1000}
	for t := 0; t < 1000; t++ {
		sb := sb0 + (f64(t) / 999.0) * (sb1 - sb0)
		ab *= (1.0 - sb * sb)
		sigs[t] = math.sqrt((1.0 - ab) / ab)
	}
	if s <= sigs[0] {
		return 0.0
	}
	if s >= sigs[999] {
		return 999.0
	}
	mut lo := 0
	mut hi := 999
	for lo + 1 < hi {
		mid := (lo + hi) / 2
		if sigs[mid] <= s {
			lo = mid
		} else {
			hi = mid
		}
	}
	w := (math.log(s) - math.log(sigs[lo])) / (math.log(sigs[hi]) - math.log(sigs[lo]))
	return f64(lo) + w
}

fn test_ddpm_sigma_to_timestep_exact_schedule() {
	// Independent analytic scaled-linear DDPM schedule (beta_start=0.00085, beta_end=0.012).
	sb0 := math.sqrt(0.00085)
	sb1 := math.sqrt(0.012)
	mut ab := 1.0
	mut ref_sigmas := []f64{len: 1000}
	for t := 0; t < 1000; t++ {
		sb := sb0 + (f64(t) / 999.0) * (sb1 - sb0)
		ab *= (1.0 - sb * sb)
		ref_sigmas[t] = math.sqrt((1.0 - ab) / ab)
	}
	assert cpu_arch.sd_unet_sigma_to_timestep(f32(0.0)) == f32(0.0)
	assert cpu_arch.sd_unet_sigma_to_timestep(f32(ref_sigmas[0] * 0.5)) == f32(0.0)
	assert math.abs(f64(cpu_arch.sd_unet_sigma_to_timestep(f32(ref_sigmas[0])))) < 1e-6
	assert cpu_arch.sd_unet_sigma_to_timestep(f32(ref_sigmas[999])) == f32(999.0)
	assert cpu_arch.sd_unet_sigma_to_timestep(f32(100.0)) == f32(999.0)
	for t in [1, 50, 250, 500, 750, 950] {
		got := cpu_arch.sd_unet_sigma_to_timestep(f32(ref_sigmas[t]))
		assert math.abs(f64(got) - f64(t)) < 0.01, 't=${t} got=${got}'
	}
	// Interior geometric mean lies halfway between integer knots in log-sigma space.
	mid_s := f32(math.sqrt(ref_sigmas[500] * ref_sigmas[501]))
	mid_t := cpu_arch.sd_unet_sigma_to_timestep(mid_s)
	assert math.abs(f64(mid_t) - 500.5) < 0.02, 'mid_t=${mid_t}'
	// Strictly monotonic over representative sigma values.
	mut prev := cpu_arch.sd_unet_sigma_to_timestep(f32(0.05))
	for sv in [f32(0.1), 0.5, 1.0, 2.0, 5.0, 10.0, 14.0] {
		cur := cpu_arch.sd_unet_sigma_to_timestep(sv)
		assert cur > prev
		prev = cur
	}
}

fn test_ldm_key_mapper_sd15_sdxl_exl3_vae_and_passthrough() {
	mut k := ''
	mut ok := false
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.time_embed.0.weight', .sd15)
	assert ok && k == 'time_mlp1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.time_embed.2.bias', .sdxl)
	assert ok && k == 'time_mlp2.bias'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.label_emb.0.0.weight', .sdxl)
	assert ok && k == 'add_linear1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.label_emb.0.2.bias', .sdxl)
	assert ok && k == 'add_linear2.bias'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.out.0.weight', .sd15)
	assert ok && k == 'norm_out.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.out.2.weight', .sdxl)
	assert ok && k == 'conv_out.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.0.0.weight', .sd15)
	assert ok && k == 'conv_in.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.3.0.op.weight', .sd15)
	assert ok && k == 'down_blocks.0.downsample.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.4.0.in_layers.0.weight',
		.sdxl)
	assert ok && k == 'down_blocks.1.resnets.0.norm1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.4.0.in_layers.2.weight',
		.sdxl)
	assert ok && k == 'down_blocks.1.resnets.0.conv1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.4.0.emb_layers.1.bias',
		.sdxl)
	assert ok && k == 'down_blocks.1.resnets.0.time_proj.bias'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.4.0.out_layers.3.weight',
		.sdxl)
	assert ok && k == 'down_blocks.1.resnets.0.conv2.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.4.0.skip_connection.weight',
		.sdxl)
	assert ok && k == 'down_blocks.1.resnets.0.conv_shortcut.weight'
	// EXL3 suffixes preserved identically.
	for sfx in ['.trellis', '.suh', '.svh', '.mcg', '.mul1'] {
		k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_out.0${sfx}',
			.sdxl)
		assert ok && k == 'down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out${sfx}'
		k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.middle_block.1.transformer_blocks.0.ff.net.0.proj${sfx}',
			.sdxl)
		assert ok && k == 'mid_block.attentions.0.transformer_blocks.0.ff.net.0${sfx}'
	}
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.output_blocks.2.1.conv.weight', .sd15)
	assert ok && k == 'up_blocks.0.upsample.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.output_blocks.2.2.conv.weight', .sdxl)
	assert ok && k == 'up_blocks.0.upsample.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('model.diffusion_model.output_blocks.5.2.conv.bias', .sdxl)
	assert ok && k == 'up_blocks.1.upsample.bias'
	// Text encoders: SD1.5 CLIP-L, SDXL CLIP-L, SDXL OpenCLIP-G.
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('cond_stage_model.transformer.text_model.embeddings.token_embedding.weight',
		.sd15)
	assert ok && k == 'clip_l.text_model.embeddings.token_embedding.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight',
		.sdxl)
	assert ok && k == 'clip_l.text_model.encoder.layers.0.mlp.fc1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight',
		.sdxl)
	assert ok && k == 'clip_g.text_model.encoder.layers.0.self_attn.in_proj_weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('conditioner.embedders.1.model.transformer.resblocks.5.mlp.c_fc.weight',
		.sdxl)
	assert ok && k == 'clip_g.text_model.encoder.layers.5.mlp.fc1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('conditioner.embedders.1.model.transformer.resblocks.5.mlp.c_proj.bias',
		.sdxl)
	assert ok && k == 'clip_g.text_model.encoder.layers.5.mlp.fc2.bias'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('conditioner.embedders.1.model.ln_final.weight', .sdxl)
	assert ok && k == 'clip_g.text_model.final_layer_norm.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('conditioner.embedders.1.model.text_projection', .sdxl)
	assert ok && k == 'clip_g.text_projection.weight'
	// VAE keys including reversed decoder.up indices.
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.decoder.up.3.block.0.conv1.weight', .sd15)
	assert ok && k == 'decoder.up_blocks.0.resnets.0.conv1.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.decoder.up.3.upsample.conv.bias', .sd15)
	assert ok && k == 'decoder.up_blocks.0.upsamplers.0.conv.bias'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.decoder.up.0.block.2.nin_shortcut.weight',
		.sdxl)
	assert ok && k == 'decoder.up_blocks.3.resnets.2.conv_shortcut.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.encoder.down.0.downsample.conv.weight',
		.sd15)
	assert ok && k == 'encoder.down_blocks.0.downsamplers.0.conv.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.encoder.mid.attn_1.proj_out.weight', .sd15)
	assert ok && k == 'encoder.mid_block.attentions.0.to_out.0.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.quant_conv.weight', .sd15)
	assert ok && k == 'quant_conv.weight'
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('first_stage_model.post_quant_conv.bias', .sd15)
	assert ok && k == 'post_quant_conv.bias'
	// Schedule buffers recognized; diffusers keys pass through untouched.
	assert gpu_sd_flux.is_ldm_non_model_buffer('alphas_cumprod')
	assert gpu_sd_flux.is_ldm_non_model_buffer('cond_stage_model.transformer.text_model.embeddings.position_ids')
	assert gpu_sd_flux.is_ldm_non_model_buffer('conditioner.embedders.1.model.logit_scale')
	k, ok = gpu_sd_flux.map_ldm_key_to_canonical('down_blocks.0.resnets.0.conv1.weight', .sdxl)
	assert !ok && k == 'down_blocks.0.resnets.0.conv1.weight'
}

fn helper_multi_mix_latent_denoise(base_lat []f32, noise []f32, denoise f32) ![]f32 {
	if base_lat.len != noise.len {
		return error('multi_mix_latent_denoise: length mismatch ${base_lat.len} != ${noise.len}')
	}
	d := if core.is_finite_f32(denoise) && denoise > 0.0 && denoise <= 1.0 {
		denoise
	} else {
		f32(1.0)
	}
	mut out := []f32{len: base_lat.len}
	for i := 0; i < base_lat.len; i++ {
		out[i] = (1.0 - d) * base_lat[i] + d * noise[i]
	}
	return out
}

fn test_multi_stage_helpers_mix_and_clip_bpe() {
	mixed := helper_multi_mix_latent_denoise([f32(2.0), 4.0], [f32(10.0), 0.0],
		f32(0.25))!
	assert math.abs(f64(mixed[0]) - 4.0) < 1e-6
	assert math.abs(f64(mixed[1]) - 3.0) < 1e-6
	mut bpe_vocab := map[string]u32{}
	bpe_vocab['c'] = 10
	bpe_vocab['a'] = 11
	bpe_vocab['t'] = 12
	bpe := tokenizer.new_bpe_tokenizer(bpe_vocab, []string{}, map[string]u32{})
	clip_cfg := cpu_arch_te.clip_l_config()
	empty_patch := core.PromptEmbeddingPatch{}
	ids := multi_tokenize_clip_ids(&bpe, 'cat', &clip_cfg, &empty_patch)!
	assert ids.len == clip_cfg.max_position_embeddings
	assert ids[0] == int(clip_cfg.bos_token_id)
	assert ids[ids.len - 1] == int(clip_cfg.pad_token_id)
	assert ids[1] != int(clip_cfg.pad_token_id)
}

fn test_sd_unet_resolve_attn_heads_and_dim_sd15_and_sdxl() {
	sd15 := cpu_arch.sd15_unet_config()
	sd15.validate()!
	h1, d1 := sd15.resolve_attn_heads_and_dim(320)!
	assert h1 == 8 && d1 == 40
	h2, d2 := sd15.resolve_attn_heads_and_dim(640)!
	assert h2 == 8 && d2 == 80
	h3, d3 := sd15.resolve_attn_heads_and_dim(1280)!
	assert h3 == 8 && d3 == 160

	sdxl := cpu_arch.sdxl_unet_config()
	sdxl.validate()!
	xh1, xd1 := sdxl.resolve_attn_heads_and_dim(320)!
	assert xh1 == 5 && xd1 == 64
	xh2, xd2 := sdxl.resolve_attn_heads_and_dim(640)!
	assert xh2 == 10 && xd2 == 64
	xh3, xd3 := sdxl.resolve_attn_heads_and_dim(1280)!
	assert xh3 == 20 && xd3 == 64

	// Default-DENY on non-divisible channels or invalid head_dim.
	mut failed := false
	_, _ = sd15.resolve_attn_heads_and_dim(322) or {
		failed = true
		0, 0
	}
	assert failed
	failed = false
	_, _ = sdxl.resolve_attn_heads_and_dim(300) or {
		failed = true
		0, 0
	}
	assert failed
	failed = false
	_, _ = sd15.resolve_attn_heads_and_dim(4096) or {
		failed = true
		0, 0
	}
	assert failed
}

fn test_sd_unet_spectral_balance_config_wiring() {
	base_cfg := cpu_arch.SdUnetConfig{
		arch:                  .sdxl
		in_channels:           4
		out_channels:          4
		block_channels:        [4, 8]
		layers_per_block:      1
		transformer_depths:    [0, 0]
		mid_transformer_depth: 0
		attention_head_dim:    4
		context_dim:           4
		time_embed_dim:        8
		num_groups:            2
	}
	bal_cfg := cpu_arch.SdUnetConfig{
		...base_cfg
		spectral_balance: core.SpectralBalanceConfig{
			b1: 1.3
			b2: 1.1
			s1: 0.7
			s2: 0.9
		}
	}
	w := init_sd_unet_deterministic_weights(base_cfg, u64(77))!
	pipe_base := cpu_arch.SdUnetPipeline{
		cfg:     base_cfg
		weights: w
	}
	pipe_bal := cpu_arch.SdUnetPipeline{
		cfg:     bal_cfg
		weights: w
	}
	lat := core.philox_randn_f32(u64(11), 4 * 4 * 4)
	ctx := core.philox_randn_f32(u64(12), 2 * 4)
	out_base := cpu_arch.sd_unet_forward(&pipe_base, lat, 4, 4, f32(1.0), ctx, 2, []f32{},
		cpu_arch.SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0, f32(0.0))!
	out_bal := cpu_arch.sd_unet_forward(&pipe_bal, lat, 4, 4, f32(1.0), ctx, 2, []f32{},
		cpu_arch.SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0, f32(0.0))!
	assert out_base.len == out_bal.len
	assert out_base != out_bal, 'non-unity spectral balance must change UNet output'
	// Explicit unity spectral balance matches default bit-exact.
	uni_cfg := cpu_arch.SdUnetConfig{
		...base_cfg
		spectral_balance: core.SpectralBalanceConfig{
			b1: 1.0
			b2: 1.0
			s1: 1.0
			s2: 1.0
		}
	}
	pipe_uni := cpu_arch.SdUnetPipeline{
		cfg:     uni_cfg
		weights: w
	}
	out_uni := cpu_arch.sd_unet_forward(&pipe_uni, lat, 4, 4, f32(1.0), ctx, 2, []f32{},
		cpu_arch.SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0, f32(0.0))!
	assert out_uni == out_base
}

fn test_unet_cpu_dpmpp_2m_ve_coordinates_analytical_oracle() {
	// 1. Pure VE coordinates (alpha_s = alpha_t = 1.0) integrate constant x0 exactly
	//    across a multi-step sigma schedule, whereas mixed VP/VE alphas diverge.
	x0_true := [1.5, -2.0, 0.75, 3.25]
	eps_true := [-0.5, 1.25, -1.0, 0.5]
	sigmas_ve := [4.0, 2.0, 1.0, 0.5, 0.0]
	mut x_ve := []f64{len: x0_true.len}
	mut x_mixed := []f64{len: x0_true.len}
	for i := 0; i < x0_true.len; i++ {
		v := x0_true[i] + sigmas_ve[0] * eps_true[i]
		x_ve[i] = v
		x_mixed[i] = v
	}
	mut st_ve := guidance.MultistepSolverState{}
	mut st_mixed := guidance.MultistepSolverState{}
	mut max_mixed_err := 0.0
	for step := 0; step < sigmas_ve.len - 1; step++ {
		s := sigmas_ve[step]
		sn := sigmas_ve[step + 1]
		x_ve = st_ve.step_f64(x_ve, x0_true, 1.0, math.max(1e-6, s), 1.0, sn)!
		a_s := 1.0 / math.sqrt(1.0 + s * s)
		a_t := 1.0 / math.sqrt(1.0 + sn * sn)
		x_mixed = st_mixed.step_f64(x_mixed, x0_true, a_s, math.max(1e-6, s), a_t, sn)!
		for i := 0; i < x0_true.len; i++ {
			want := x0_true[i] + sn * eps_true[i]
			assert math.abs(x_ve[i] - want) < 1e-12, 'VE mismatch step=${step} i=${i}: ${x_ve[i]} vs ${want}'
			dm := math.abs(x_mixed[i] - want)
			if dm > max_mixed_err {
				max_mixed_err = dm
			}
		}
	}
	assert max_mixed_err > 1e-3, 'expected mixed VP/VE coordinates to diverge on intermediate steps, got ${max_mixed_err}'

	// 2. End-to-end run_sd_unet_denoising(.dpmpp_2m) matches manual VE MultistepSolverState oracle.
	cfg := cpu_arch.SdUnetConfig{
		in_channels:           4
		out_channels:          4
		block_channels:        [4, 8]
		layers_per_block:      1
		transformer_depths:    [0, 0]
		mid_transformer_depth: 0
		attention_head_dim:    4
		context_dim:           4
		time_embed_dim:        8
		num_groups:            2
	}
	w := init_sd_unet_deterministic_weights(cfg, u64(99))!
	pipe := cpu_arch.SdUnetPipeline{
		cfg:     cfg
		weights: w
	}
	ctx := core.philox_randn_f32(u64(123), 2 * 4)
	neg_ctx := core.philox_randn_f32(u64(124), 2 * 4)
	res := cpu_arch.run_sd_unet_denoising(&pipe, &cpu_arch.SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   3.0
		denoise:     1.0
		sampler:     .dpmpp_2m
		scheduler:   .karras
		seed:        55
		pos_context: ctx
		pos_ctx_len: 2
		neg_context: neg_ctx
		neg_ctx_len: 2
	})!
	noise := core.philox_randn_f32(u64(55), 4 * 4 * 4)
	mut lat_ref := []f32{len: noise.len}
	for i := 0; i < noise.len; i++ {
		lat_ref[i] = f32(res.sigmas[0] * f64(noise[i]))
	}
	mut ref_state := guidance.MultistepSolverState{}
	for i := 0; i < 4; i++ {
		step_frac := f32(i) / f32(4)
		sigma := res.sigmas[i]
		sigma_next := res.sigmas[i + 1]
		mut s64 := []f64{len: lat_ref.len}
		for j, v in lat_ref {
			s64[j] = f64(v)
		}
		pred_next32 := cpu_arch.sd_unet_denoise_step_rescaled(&pipe, lat_ref, 4, 4, f32(sigma),
			f32(sigma_next), 3.0, 0.0, ctx, 2, []f32{}, neg_ctx, 2, []f32{}, cpu_arch.SdxlMicroCond{},
			[]core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0, step_frac)!
		mut v1 := []f64{len: lat_ref.len}
		if sigma != sigma_next {
			inv_dt := 1.0 / (sigma_next - sigma)
			for j := 0; j < lat_ref.len; j++ {
				v1[j] = (f64(pred_next32[j]) - s64[j]) * inv_dt
			}
		}
		x0 := core.convert_pred_to_x0_f64(s64, v1, sigma, .eps)!
		next64 := ref_state.step_f64(s64, x0, 1.0, math.max(1e-6, sigma), 1.0, sigma_next)!
		for j, nv in next64 {
			lat_ref[j] = f32(nv)
		}
	}
	assert res.latent == lat_ref, 'run_sd_unet_denoising(.dpmpp_2m) did not match VE MultistepSolverState oracle'
}
