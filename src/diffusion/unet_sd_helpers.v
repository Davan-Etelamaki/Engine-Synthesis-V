// Deterministic SD1.5 / SDXL UNet & ClassicControlNet weight initializer helpers
// split out from unet_sd.v to keep both files well under the LOC budget.
module diffusion

import math

fn sd_unet_det_linear(seed u64, in_dim int, out_dim int, scale f32) SdUnetLinear {
	raw := philox_randn_f32(seed, out_dim * in_dim)
	mut w := []f32{len: raw.len}
	std := scale / f32(math.sqrt(f64(in_dim)))
	for i, v in raw {
		w[i] = v * std
	}
	raw_b := philox_randn_f32(seed ^ u64(0x9e3779b97f4a7c15), out_dim)
	mut b := []f32{len: out_dim}
	for i, v in raw_b {
		b[i] = v * scale * f32(0.05)
	}
	return SdUnetLinear{
		weight:  w
		bias:    b
		in_dim:  in_dim
		out_dim: out_dim
	}
}

fn sd_unet_det_conv(seed u64, in_ch int, out_ch int, k int, stride int, pad int, scale f32) SdUnetConv2d {
	fan_in := in_ch * k * k
	raw := philox_randn_f32(seed, out_ch * fan_in)
	mut w := []f32{len: raw.len}
	if scale > 0.0 {
		std := scale / f32(math.sqrt(f64(fan_in)))
		for i, v in raw {
			w[i] = v * std
		}
	}
	mut b := []f32{len: out_ch}
	if scale > 0.0 {
		raw_b := philox_randn_f32(seed ^ u64(0x243f6a8885a308d3), out_ch)
		for i, v in raw_b {
			b[i] = v * scale * f32(0.05)
		}
	}
	return SdUnetConv2d{
		weight:   w
		bias:     b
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

fn sd_unet_det_gn(ch int) SdUnetGroupNorm {
	mut g := []f32{len: ch}
	for i := 0; i < ch; i++ {
		g[i] = 1.0
	}
	return SdUnetGroupNorm{
		gamma: g
		beta:  []f32{len: ch}
	}
}

fn sd_unet_det_ln(dim int) SdUnetLayerNorm {
	mut g := []f32{len: dim}
	for i := 0; i < dim; i++ {
		g[i] = 1.0
	}
	return SdUnetLayerNorm{
		gamma: g
		beta:  []f32{len: dim}
	}
}

fn sd_unet_det_resnet(seed u64, in_ch int, out_ch int, time_dim int) SdUnetResnetWeights {
	has_sc := in_ch != out_ch
	return SdUnetResnetWeights{
		in_ch:         in_ch
		out_ch:        out_ch
		norm1:         sd_unet_det_gn(in_ch)
		conv1:         sd_unet_det_conv(seed + 1, in_ch, out_ch, 3, 1, 1, 0.5)
		time_proj:     sd_unet_det_linear(seed + 2, time_dim, out_ch, 0.4)
		norm2:         sd_unet_det_gn(out_ch)
		conv2:         sd_unet_det_conv(seed + 3, out_ch, out_ch, 3, 1, 1, 0.5)
		has_shortcut:  has_sc
		conv_shortcut: if has_sc {
			sd_unet_det_conv(seed + 4, in_ch, out_ch, 1, 1, 0, 0.5)
		} else {
			SdUnetConv2d{}
		}
	}
}

fn sd_unet_det_transformer(seed u64, ch int, ctx_dim int, depth int) SdUnetSpatialTransformerWeights {
	mut blocks := []SdUnetTransformerBlockWeights{cap: depth}
	for d := 0; d < depth; d++ {
		bs := seed + u64((d + 1) * 31)
		blocks << SdUnetTransformerBlockWeights{
			norm1:    sd_unet_det_ln(ch)
			attn1_q:  sd_unet_det_linear(bs + 1, ch, ch, 0.4)
			attn1_k:  sd_unet_det_linear(bs + 2, ch, ch, 0.4)
			attn1_v:  sd_unet_det_linear(bs + 3, ch, ch, 0.4)
			attn1_o:  sd_unet_det_linear(bs + 4, ch, ch, 0.4)
			norm2:    sd_unet_det_ln(ch)
			attn2_q:  sd_unet_det_linear(bs + 5, ch, ch, 0.4)
			attn2_k:  sd_unet_det_linear(bs + 6, ctx_dim, ch, 0.4)
			attn2_v:  sd_unet_det_linear(bs + 7, ctx_dim, ch, 0.4)
			attn2_o:  sd_unet_det_linear(bs + 8, ch, ch, 0.4)
			norm3:    sd_unet_det_ln(ch)
			ff_proj1: sd_unet_det_linear(bs + 9, ch, ch * 4, 0.4)
			ff_proj2: sd_unet_det_linear(bs + 10, ch * 2, ch, 0.4)
		}
	}
	return SdUnetSpatialTransformerWeights{
		norm:     sd_unet_det_gn(ch)
		proj_in:  sd_unet_det_conv(seed + 100, ch, ch, 1, 1, 0, 0.5)
		blocks:   blocks
		proj_out: sd_unet_det_conv(seed + 101, ch, ch, 1, 1, 0, 0.5)
	}
}

fn sd_unet_det_encoder(cfg &SdUnetConfig, seed u64) (SdUnetConv2d, []SdUnetDownBlockWeights, SdUnetMidBlockWeights, []int) {
	conv_in := sd_unet_det_conv(seed + 1, cfg.in_channels, cfg.block_channels[0], 3, 1, 1, 0.5)
	mut cur_ch := cfg.block_channels[0]
	mut down_blocks := []SdUnetDownBlockWeights{cap: cfg.block_channels.len}
	mut res_chs := [cur_ch]
	for li, out_ch in cfg.block_channels {
		depth := cfg.transformer_depths[li]
		mut resnets := []SdUnetResnetWeights{cap: cfg.layers_per_block}
		mut attns := []SdUnetSpatialTransformerWeights{}
		for ji := 0; ji < cfg.layers_per_block; ji++ {
			bs := seed + u64((li + 1) * 1000 + ji * 200)
			resnets << sd_unet_det_resnet(bs, cur_ch, out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
			if depth > 0 {
				attns << sd_unet_det_transformer(bs + 50, out_ch, cfg.context_dim, depth)
			}
			res_chs << cur_ch
		}
		has_ds := li < cfg.block_channels.len - 1
		mut ds := SdUnetConv2d{}
		if has_ds {
			ds = sd_unet_det_conv(seed + u64((li + 1) * 1000 + 900), cur_ch, cur_ch, 3, 2, 1, 0.5)
			res_chs << cur_ch
		}
		down_blocks << SdUnetDownBlockWeights{
			resnets:        resnets
			attentions:     attns
			has_downsample: has_ds
			downsample:     ds
		}
	}
	mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mid_depth := cfg.resolved_mid_depth()
	mid_has_attn := mid_depth > 0
	mid_block := SdUnetMidBlockWeights{
		resnet1:       sd_unet_det_resnet(seed + 50000, mid_ch, mid_ch, cfg.time_embed_dim)
		has_attention: mid_has_attn
		attention:     if mid_has_attn {
			sd_unet_det_transformer(seed + 50500, mid_ch, cfg.context_dim, mid_depth)
		} else {
			SdUnetSpatialTransformerWeights{}
		}
		resnet2:       sd_unet_det_resnet(seed + 51000, mid_ch, mid_ch, cfg.time_embed_dim)
	}
	return conv_in, down_blocks, mid_block, res_chs
}

// init_classic_controlnet_deterministic builds a deterministic ClassicControlNet matching cfg.
// hint_strides controls spatial downsampling of the [3, H_img, W_img] control hint map.
// zero_conv_scale == 0.0 initializes all 1x1 output projections to exact zeros.
pub fn init_classic_controlnet_deterministic(cfg &SdUnetConfig, name string, seed u64, hint_strides []int, zero_conv_scale f32) !ClassicControlNet {
	cfg.validate()!
	if name.trim_space().len == 0 {
		return error('init_classic_controlnet_deterministic: name must not be empty')
	}
	if hint_strides.len == 0 {
		return error('init_classic_controlnet_deterministic: hint_strides must not be empty')
	}
	conv_in, down_blocks, mid_block, res_chs := sd_unet_det_encoder(cfg, seed)
	mut hint_convs := []SdUnetConv2d{cap: hint_strides.len}
	mut cur_in := 3
	for idx, st in hint_strides {
		if st != 1 && st != 2 {
			return error('init_classic_controlnet_deterministic: invalid stride ${st}')
		}
		out_c := if idx == hint_strides.len - 1 {
			cfg.block_channels[0]
		} else {
			if cfg.block_channels[0] < 8 { cfg.block_channels[0] } else { 8 }
		}
		hint_convs << sd_unet_det_conv(seed + u64(90000 + idx * 13), cur_in, out_c, 3, st, 1, 0.5)
		cur_in = out_c
	}
	mut down_zeros := []SdUnetConv2d{cap: res_chs.len}
	for idx, ch in res_chs {
		down_zeros << sd_unet_det_conv(seed + u64(95000 + idx * 7), ch, ch, 1, 1, 0,
			zero_conv_scale)
	}
	mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mid_zero := sd_unet_det_conv(seed + 98000, mid_ch, mid_ch, 1, 1, 0, zero_conv_scale)
	return ClassicControlNet{
		name:             name
		cond_embed_convs: hint_convs
		conv_in:          conv_in
		down_blocks:      down_blocks
		mid_block:        mid_block
		down_zero_convs:  down_zeros
		mid_zero_conv:    mid_zero
	}
}
