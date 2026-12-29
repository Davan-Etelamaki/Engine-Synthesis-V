// Deterministic SD1.5 / SDXL UNet & ClassicControlNet weight initializer helpers
// split out from unet_sd.v to keep both files well under the LOC budget.
module cpu_arch

import math
import diffusion.core

pub fn sd_unet_det_linear(seed u64, in_dim int, out_dim int, scale f32) SdUnetLinear {
	raw := core.philox_randn_f32(seed, out_dim * in_dim)
	mut w := []f32{len: raw.len}
	std := scale / f32(math.sqrt(f64(in_dim)))
	for i, v in raw {
		w[i] = v * std
	}
	raw_b := core.philox_randn_f32(seed ^ u64(0x9e3779b97f4a7c15), out_dim)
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

pub fn sd_unet_det_conv(seed u64, in_ch int, out_ch int, k int, stride int, pad int, scale f32) SdUnetConv2d {
	fan_in := in_ch * k * k
	raw := core.philox_randn_f32(seed, out_ch * fan_in)
	mut w := []f32{len: raw.len}
	if scale > 0.0 {
		std := scale / f32(math.sqrt(f64(fan_in)))
		for i, v in raw {
			w[i] = v * std
		}
	}
	mut b := []f32{len: out_ch}
	if scale > 0.0 {
		raw_b := core.philox_randn_f32(seed ^ u64(0x243f6a8885a308d3), out_ch)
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

pub fn sd_unet_det_gn(ch int) SdUnetGroupNorm {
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

pub fn sd_unet_det_resnet(seed u64, in_ch int, out_ch int, time_dim int) SdUnetResnetWeights {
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

pub fn sd_unet_det_transformer(seed u64, ch int, ctx_dim int, depth int) SdUnetSpatialTransformerWeights {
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

pub fn sd_unet_det_encoder(cfg &SdUnetConfig, seed u64) (SdUnetConv2d, []SdUnetDownBlockWeights, SdUnetMidBlockWeights, []int) {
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

pub fn sd_unet_self_attn_with_tome(n1 []f32, hw int, ch int, blk &SdUnetTransformerBlockWeights, num_heads int, head_dim int, bp string, adapters []SdUnetLoraAdapter, active_loras []core.LoraUnit, tome_ratio f32) ![]f32 {
	if tome_ratio > 0.0 && hw >= 2 {
		mp, n1_m := core.build_bipartite_merge_map(n1, hw, ch, tome_ratio)!
		m_len := mp.merged_len
		q1 := sd_unet_linear_forward(n1_m, &blk.attn1_q, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_q'))!
		k1 := sd_unet_linear_forward(n1_m, &blk.attn1_k, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_k'))!
		v1 := sd_unet_linear_forward(n1_m, &blk.attn1_v, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_v'))!
		a1 := sd_unet_mha(q1, k1, v1, m_len, m_len, num_heads, head_dim)!
		o1_m := sd_unet_linear_forward(a1, &blk.attn1_o, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_out'))!
		return core.unmerge_tokens_f32(o1_m, &mp, ch)
	}
	q1 := sd_unet_linear_forward(n1, &blk.attn1_q, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_q'))!
	k1 := sd_unet_linear_forward(n1, &blk.attn1_k, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_k'))!
	v1 := sd_unet_linear_forward(n1, &blk.attn1_v, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_v'))!
	a1 := sd_unet_mha(q1, k1, v1, hw, hw, num_heads, head_dim)!
	return sd_unet_linear_forward(a1, &blk.attn1_o, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_out'))
}

// resolve_attn_heads_and_dim returns (num_heads, head_dim) for channel width ch.
pub fn (cfg &SdUnetConfig) resolve_attn_heads_and_dim(ch int) !(int, int) {
	if ch <= 0 {
		return error('sd_unet config: invalid channel width ${ch}')
	}
	if cfg.num_attention_heads > 0 {
		if ch % cfg.num_attention_heads != 0 {
			return error('sd_unet config: channel ${ch} must be divisible by num_attention_heads=${cfg.num_attention_heads}')
		}
		hd := ch / cfg.num_attention_heads
		if hd <= 0 || hd > 256 {
			return error('sd_unet config: resolved head_dim=${hd} out of [1, 256] for channel ${ch}')
		}
		return cfg.num_attention_heads, hd
	}
	if cfg.attention_head_dim <= 0 || cfg.attention_head_dim > 256 {
		return error('sd_unet config: attention_head_dim=${cfg.attention_head_dim} out of [1, 256]')
	}
	if ch % cfg.attention_head_dim != 0 {
		return error('sd_unet config: channel ${ch} must be divisible by attention_head_dim=${cfg.attention_head_dim}')
	}
	return ch / cfg.attention_head_dim, cfg.attention_head_dim
}

pub fn check_upsample_target_dims(up_h int, up_w int, target_h int, target_w int, ctx_label string) !bool {
	if up_h <= 0 || up_w <= 0 || target_h <= 0 || target_w <= 0 {
		return error('${ctx_label}: invalid upsample/skip dims ${up_h}x${up_w} vs ${target_h}x${target_w}')
	}
	if up_h == target_h && up_w == target_w {
		return false
	}
	dh := up_h - target_h
	dw := up_w - target_w
	if dh < 0 || dw < 0 || dh > 1 || dw > 1 {
		return error('${ctx_label}: upsample spatial mismatch ${up_h}x${up_w} vs skip ${target_h}x${target_w}')
	}
	return true
}

pub fn crop_nchw_f32_cpu(src []f32, batch int, channels int, src_h int, src_w int, dst_h int, dst_w int) ![]f32 {
	if batch <= 0 || channels <= 0 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 {
		return error('crop_nchw_f32_cpu: invalid dims b=${batch} c=${channels} src=${src_h}x${src_w} dst=${dst_h}x${dst_w}')
	}
	if dst_h > src_h || dst_w > src_w {
		return error('crop_nchw_f32_cpu: dst ${dst_h}x${dst_w} exceeds src ${src_h}x${src_w}')
	}
	planes := core.checked_mul_u64(u64(batch), u64(channels))!
	src_plane := core.checked_mul_u64(u64(src_h), u64(src_w))!
	dst_plane := core.checked_mul_u64(u64(dst_h), u64(dst_w))!
	expected_src := core.checked_mul_u64(planes, src_plane)!
	expected_dst := core.checked_mul_u64(planes, dst_plane)!
	if u64(src.len) != expected_src {
		return error('crop_nchw_f32_cpu: src len ${src.len} != expected ${expected_src}')
	}
	if dst_h == src_h && dst_w == src_w {
		return src.clone()
	}
	mut dst := []f32{len: int(expected_dst)}
	for p := u64(0); p < planes; p++ {
		s_base := int(p * src_plane)
		d_base := int(p * dst_plane)
		for r := 0; r < dst_h; r++ {
			s_off := s_base + r * src_w
			d_off := d_base + r * dst_w
			for col := 0; col < dst_w; col++ {
				dst[d_off + col] = src[s_off + col]
			}
		}
	}
	return dst
}

pub fn maybe_crop_upsample_f32_cpu(src []f32, batch int, channels int, up_h int, up_w int, target_h int, target_w int, ctx_label string) !([]f32, int, int) {
	need_crop := check_upsample_target_dims(up_h, up_w, target_h, target_w, ctx_label)!
	if !need_crop {
		return src, up_h, up_w
	}
	cropped := crop_nchw_f32_cpu(src, batch, channels, up_h, up_w, target_h, target_w)!
	return cropped, target_h, target_w
}

pub fn build_arch_vae_kl_config(arch core.DiffusionArch) !VaeKlConfig {
	return match arch {
		.flux1 { vae_kl_flux_16ch_config() }
		.flux2, .flux3_klein { vae_kl_flux2_32ch_config() }
		.sd35 { vae_kl_sd35_16ch_config() }
		.sdxl { vae_kl_sdxl_4ch_config() }
		.sd15 { vae_kl_sd15_4ch_config() }
		else { error('arch ${arch.str()} does not use AutoencoderKL') }
	}
}

pub fn build_arch_flux_config(arch core.DiffusionArch, distilled bool) !FluxConfig {
	return match arch {
		.flux1 {
			if distilled { flux1_schnell_config() } else { flux1_dev_config() }
		}
		.flux2 {
			flux2_config(3072, 24, 4096, 64, 19, 38)
		}
		else {
			error('arch ${arch.str()} does not use FluxConfig')
		}
	}
}

pub fn build_arch_sd35_config(variant string) !Sd35Config {
	return match variant.trim_space().to_lower() {
		'large', 'sd35_large' { sd35_large_config() }
		'medium', 'sd35_medium' { sd35_medium_config() }
		'turbo', 'sd35_turbo' { sd35_turbo_config() }
		else { error('unknown sd35 variant: ${variant}') }
	}
}

pub fn build_arch_unet_config(arch core.DiffusionArch) !SdUnetConfig {
	return match arch {
		.sdxl { sdxl_unet_config() }
		.sd15 { sd15_unet_config() }
		else { error('arch ${arch.str()} does not use SdUnetConfig') }
	}
}
