module cpu_arch

import math
import diffusion.core

// VaeKlConfig configures shared AutoencoderKL models (4-ch, 16-ch, and Flux.2 32-ch latent spaces).
pub struct VaeKlConfig {
pub:
	variant            string
	in_channels        int
	out_channels       int
	z_channels         int
	block_out_channels []int
	layers_per_block   int
	norm_num_groups    int
	norm_eps           f32
	scaling_factor     f32
	shift_factor       f32
	spatial_downsample int
	sample_tile_size   int
	tile_overlap       int
	batch_norm_eps     f32
	patchify_factor    int = 1
}

// VaeResnetWeights stores FP32 parameters for one GroupNorm-SiLU-Conv2d ResNet block.
pub struct VaeResnetWeights {
pub:
	in_ch      int
	out_ch     int
	norm1_w    []f32
	norm1_b    []f32
	conv1_w    []f32
	conv1_b    []f32
	norm2_w    []f32
	norm2_b    []f32
	conv2_w    []f32
	conv2_b    []f32
	shortcut_w []f32
	shortcut_b []f32
}

// VaeMidAttnWeights stores FP32 parameters for one spatial self-attention mid block.
pub struct VaeMidAttnWeights {
pub:
	channels int
	norm_w   []f32
	norm_b   []f32
	q_w      []f32
	q_b      []f32
	k_w      []f32
	k_b      []f32
	v_w      []f32
	v_b      []f32
	proj_w   []f32
	proj_b   []f32
}

// VaeDownBlockWeights stores encoder ResNet blocks and optional stride-2 downsample conv.
pub struct VaeDownBlockWeights {
pub:
	resnets        []VaeResnetWeights
	has_downsample bool
	down_w         []f32
	down_b         []f32
}

// VaeUpBlockWeights stores decoder ResNet blocks and optional nearest-upsample + conv.
pub struct VaeUpBlockWeights {
pub:
	resnets      []VaeResnetWeights
	has_upsample bool
	up_w         []f32
	up_b         []f32
}

// VaeKlWeights stores complete encoder and decoder parameters for AutoencoderKL.
pub struct VaeKlWeights {
pub:
	enc_conv_in_w     []f32
	enc_conv_in_b     []f32
	down_blocks       []VaeDownBlockWeights
	enc_mid_res1      VaeResnetWeights
	enc_mid_attn      VaeMidAttnWeights
	enc_mid_res2      VaeResnetWeights
	enc_norm_out_w    []f32
	enc_norm_out_b    []f32
	enc_conv_out_w    []f32
	enc_conv_out_b    []f32
	has_quant_conv    bool
	quant_conv_w      []f32
	quant_conv_b      []f32
	has_post_quant    bool
	post_quant_w      []f32
	post_quant_b      []f32
	dec_conv_in_w     []f32
	dec_conv_in_b     []f32
	dec_mid_res1      VaeResnetWeights
	dec_mid_attn      VaeMidAttnWeights
	dec_mid_res2      VaeResnetWeights
	up_blocks         []VaeUpBlockWeights
	dec_norm_out_w    []f32
	dec_norm_out_b    []f32
	dec_conv_out_w    []f32
	dec_conv_out_b    []f32
}

// AutoencoderKL implements shared 4-channel and 16-channel KL variational autoencoding
// with full Conv2d, GroupNorm, SiLU, ResNet, Mid-Attention, and tiled overlap blending.
pub struct AutoencoderKL {
pub:
	cfg     VaeKlConfig
	weights VaeKlWeights
}

// vae_kl_flux_16ch_config returns the canonical 16-channel latent config for Flux.1 / Flux.2.
pub fn vae_kl_flux_16ch_config() VaeKlConfig {
	return VaeKlConfig{
		variant:            'kl_16ch_flux'
		in_channels:        3
		out_channels:       3
		z_channels:         16
		block_out_channels: [128, 256, 512, 512]
		layers_per_block:   2
		norm_num_groups:    32
		norm_eps:           f32(1e-6)
		scaling_factor:     f32(0.3611)
		shift_factor:       f32(0.1159)
		spatial_downsample: 8
		sample_tile_size:   1024
		tile_overlap:       128
	}
}

// vae_kl_sd35_16ch_config returns the canonical 16-channel latent config for SD3.5.
pub fn vae_kl_sd35_16ch_config() VaeKlConfig {
	return VaeKlConfig{
		variant:            'kl_16ch_sd35'
		in_channels:        3
		out_channels:       3
		z_channels:         16
		block_out_channels: [128, 256, 512, 512]
		layers_per_block:   2
		norm_num_groups:    32
		norm_eps:           f32(1e-6)
		scaling_factor:     f32(1.5305)
		shift_factor:       f32(0.0609)
		spatial_downsample: 8
		sample_tile_size:   1024
		tile_overlap:       128
	}
}

// vae_kl_sdxl_4ch_config returns the canonical 4-channel latent config for SDXL.
pub fn vae_kl_sdxl_4ch_config() VaeKlConfig {
	return VaeKlConfig{
		variant:            'kl_4ch_sdxl'
		in_channels:        3
		out_channels:       3
		z_channels:         4
		block_out_channels: [128, 256, 512, 512]
		layers_per_block:   2
		norm_num_groups:    32
		norm_eps:           f32(1e-6)
		scaling_factor:     f32(0.13025)
		shift_factor:       f32(0.0)
		spatial_downsample: 8
		sample_tile_size:   1024
		tile_overlap:       128
	}
}

// vae_kl_flux2_32ch_config returns the official AutoencoderKLFlux2 configuration
// (32-ch latent space, 2x2 patchify -> 128-ch DiT input, BN eps 1e-4).
pub fn vae_kl_flux2_32ch_config() VaeKlConfig {
	return VaeKlConfig{
		variant:            'kl_32ch_flux2'
		in_channels:        3
		out_channels:       3
		z_channels:         32
		block_out_channels: [128, 256, 512, 512]
		layers_per_block:   2
		norm_num_groups:    32
		norm_eps:           f32(1e-6)
		scaling_factor:     f32(1.0)
		shift_factor:       f32(0.0)
		spatial_downsample: 8
		sample_tile_size:   1024
		tile_overlap:       128
		batch_norm_eps:     f32(1e-4)
		patchify_factor:    2
	}
}

// vae_kl_flux2_patchify_2x2 packs CHW latent [C, H, W] (H, W even) into [C*4, H/2, W/2]
// matching FLUX.2's 2x2 latent patchify (32ch -> 128ch DiT input).
pub fn vae_kl_flux2_patchify_2x2(latents []f32, channels int, h int, w int) !([]f32, int, int, int) {
	if channels <= 0 || h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0 {
		return error('vae_kl_flux2_patchify_2x2: invalid dims ${channels}x${h}x${w} (H, W must be even positive)')
	}
	if latents.len != channels * h * w {
		return error('vae_kl_flux2_patchify_2x2: len mismatch got ${latents.len}, expected ${channels * h * w}')
	}
	vae_kl_assert_finite(latents, 'vae_kl_flux2_patchify_2x2.in')!
	ph := h / 2
	pw := w / 2
	out_ch := channels * 4
	mut out := []f32{len: out_ch * ph * pw}
	for c := 0; c < channels; c++ {
		for py := 0; py < 2; py++ {
			for px := 0; px < 2; px++ {
				oc := (c * 2 + py) * 2 + px
				for y := 0; y < ph; y++ {
					for x := 0; x < pw; x++ {
						src := (c * h + (y * 2 + py)) * w + (x * 2 + px)
						dst := (oc * ph + y) * pw + x
						out[dst] = latents[src]
					}
				}
			}
		}
	}
	return out, out_ch, ph, pw
}

// vae_kl_flux2_unpatchify_2x2 unpacks [C*4, pH, pW] back into [C, pH*2, pW*2]
// matching FLUX.2's 2x2 latent unpatchify (128ch DiT output -> 32ch VAE latent).
pub fn vae_kl_flux2_unpatchify_2x2(packed []f32, packed_ch int, ph int, pw int) !([]f32, int, int, int) {
	if packed_ch <= 0 || packed_ch % 4 != 0 || ph <= 0 || pw <= 0 {
		return error('vae_kl_flux2_unpatchify_2x2: invalid dims ${packed_ch}x${ph}x${pw}')
	}
	if packed.len != packed_ch * ph * pw {
		return error('vae_kl_flux2_unpatchify_2x2: len mismatch got ${packed.len}, expected ${packed_ch * ph * pw}')
	}
	vae_kl_assert_finite(packed, 'vae_kl_flux2_unpatchify_2x2.in')!
	channels := packed_ch / 4
	h := ph * 2
	w := pw * 2
	mut out := []f32{len: channels * h * w}
	for c := 0; c < channels; c++ {
		for py := 0; py < 2; py++ {
			for px := 0; px < 2; px++ {
				oc := (c * 2 + py) * 2 + px
				for y := 0; y < ph; y++ {
					for x := 0; x < pw; x++ {
						src := (oc * ph + y) * pw + x
						dst := (c * h + (y * 2 + py)) * w + (x * 2 + px)
						out[dst] = packed[src]
					}
				}
			}
		}
	}
	return out, channels, h, w
}

// vae_kl_flux2_bn_normalize applies AutoencoderKLFlux2 batch-norm latent stats:
//   inverse=false (encode): (x - mean) / sqrt(var + eps)
//   inverse=true  (decode): x * sqrt(var + eps) + mean
pub fn vae_kl_flux2_bn_normalize(x []f32, running_mean []f32, running_var []f32, channels int, h int, w int, eps f32, inverse bool) ![]f32 {
	if channels <= 0 || h <= 0 || w <= 0 || !core.is_finite_f32(eps) || eps <= 0.0 {
		return error('vae_kl_flux2_bn_normalize: invalid dims or eps')
	}
	hw := h * w
	if x.len != channels * hw || running_mean.len != channels || running_var.len != channels {
		return error('vae_kl_flux2_bn_normalize: shape mismatch')
	}
	mut out := []f32{len: x.len}
	eps64 := f64(eps)
	for c := 0; c < channels; c++ {
		mu := f64(running_mean[c])
		va := f64(running_var[c])
		if !core.is_finite_f32(running_mean[c]) || !core.is_finite_f32(running_var[c]) || va < 0.0 {
			return error('vae_kl_flux2_bn_normalize: invalid running stats at channel ${c}')
		}
		std := math.sqrt(va + eps64)
		off := c * hw
		for i := 0; i < hw; i++ {
			v := f64(x[off + i])
			if !core.is_finite_f32(x[off + i]) {
				return error('vae_kl_flux2_bn_normalize: non-finite input at c=${c} i=${i}')
			}
			res := if inverse { f32(v * std + mu) } else { f32((v - mu) / std) }
			if !core.is_finite_f32(res) {
				return error('vae_kl_flux2_bn_normalize: non-finite output at c=${c} i=${i}')
			}
			out[off + i] = res
		}
	}
	return out
}

// vae_kl_sd15_4ch_config returns the canonical 4-channel latent config for SD1.5.
pub fn vae_kl_sd15_4ch_config() VaeKlConfig {
	return VaeKlConfig{
		variant:            'kl_4ch_sd15'
		in_channels:        3
		out_channels:       3
		z_channels:         4
		block_out_channels: [128, 256, 512, 512]
		layers_per_block:   2
		norm_num_groups:    32
		norm_eps:           f32(1e-6)
		scaling_factor:     f32(0.18215)
		shift_factor:       f32(0.0)
		spatial_downsample: 8
		sample_tile_size:   512
		tile_overlap:       64
	}
}

fn vae_kl_check_vec(vals []f32, expected int, label string) ! {
	if vals.len != expected {
		return error('${label}: length mismatch got ${vals.len}, expected ${expected}')
	}
	for i, v in vals {
		if !core.is_finite_f32(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

pub fn vae_kl_assert_finite(vals []f32, label string) ! {
	for i, v in vals {
		if !core.is_finite_f32(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

fn vae_kl_validate_resnet(r &VaeResnetWeights, groups int, label string) ! {
	if r.in_ch <= 0 || r.out_ch <= 0 {
		return error('${label}: invalid channels ${r.in_ch} -> ${r.out_ch}')
	}
	if r.in_ch % groups != 0 || r.out_ch % groups != 0 {
		return error('${label}: channels (${r.in_ch}, ${r.out_ch}) not divisible by groups=${groups}')
	}
	vae_kl_check_vec(r.norm1_w, r.in_ch, '${label}.norm1_w')!
	vae_kl_check_vec(r.norm1_b, r.in_ch, '${label}.norm1_b')!
	vae_kl_check_vec(r.conv1_w, r.out_ch * r.in_ch * 9, '${label}.conv1_w')!
	vae_kl_check_vec(r.conv1_b, r.out_ch, '${label}.conv1_b')!
	vae_kl_check_vec(r.norm2_w, r.out_ch, '${label}.norm2_w')!
	vae_kl_check_vec(r.norm2_b, r.out_ch, '${label}.norm2_b')!
	vae_kl_check_vec(r.conv2_w, r.out_ch * r.out_ch * 9, '${label}.conv2_w')!
	vae_kl_check_vec(r.conv2_b, r.out_ch, '${label}.conv2_b')!
	if r.in_ch != r.out_ch {
		vae_kl_check_vec(r.shortcut_w, r.out_ch * r.in_ch, '${label}.shortcut_w')!
		vae_kl_check_vec(r.shortcut_b, r.out_ch, '${label}.shortcut_b')!
	}
}

fn vae_kl_validate_attn(a &VaeMidAttnWeights, groups int, label string) ! {
	c := a.channels
	if c <= 0 || c % groups != 0 {
		return error('${label}: invalid channels ${c} for groups=${groups}')
	}
	vae_kl_check_vec(a.norm_w, c, '${label}.norm_w')!
	vae_kl_check_vec(a.norm_b, c, '${label}.norm_b')!
	vae_kl_check_vec(a.q_w, c * c, '${label}.q_w')!
	vae_kl_check_vec(a.q_b, c, '${label}.q_b')!
	vae_kl_check_vec(a.k_w, c * c, '${label}.k_w')!
	vae_kl_check_vec(a.k_b, c, '${label}.k_b')!
	vae_kl_check_vec(a.v_w, c * c, '${label}.v_w')!
	vae_kl_check_vec(a.v_b, c, '${label}.v_b')!
	vae_kl_check_vec(a.proj_w, c * c, '${label}.proj_w')!
	vae_kl_check_vec(a.proj_b, c, '${label}.proj_b')!
}

// new_autoencoder_kl validates config and weights and returns a ready AutoencoderKL.
pub fn new_autoencoder_kl(cfg &VaeKlConfig, weights &VaeKlWeights) !AutoencoderKL {
	if cfg.in_channels <= 0 || cfg.out_channels <= 0 || cfg.z_channels <= 0 {
		return error('vae_kl: channel counts must be positive')
	}
	if cfg.block_out_channels.len == 0 || cfg.layers_per_block <= 0 || cfg.norm_num_groups <= 0 {
		return error('vae_kl: invalid block/layer/group configuration')
	}
	if !core.is_finite_f32(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('vae_kl: norm_eps must be finite and > 0')
	}
	if !core.is_finite_f32(cfg.scaling_factor) || cfg.scaling_factor <= 0.0
		|| !core.is_finite_f32(cfg.shift_factor) {
		return error('vae_kl: scaling_factor must be finite > 0 and shift_factor finite')
	}
	if cfg.spatial_downsample <= 0 {
		return error('vae_kl: spatial_downsample must be positive')
	}
	if weights.down_blocks.len != cfg.block_out_channels.len
		|| weights.up_blocks.len != cfg.block_out_channels.len {
		return error('vae_kl: down_blocks/up_blocks count must match block_out_channels.len')
	}
	g := cfg.norm_num_groups
	base_ch := cfg.block_out_channels[0]
	mid_ch := cfg.block_out_channels[cfg.block_out_channels.len - 1]
	vae_kl_check_vec(weights.enc_conv_in_w, base_ch * cfg.in_channels * 9, 'vae.enc_conv_in_w')!
	vae_kl_check_vec(weights.enc_conv_in_b, base_ch, 'vae.enc_conv_in_b')!
	mut cur_ch := base_ch
	mut expected_ds := 1
	for bi, db in weights.down_blocks {
		out_ch := cfg.block_out_channels[bi]
		if db.resnets.len != cfg.layers_per_block {
			return error('vae.down[${bi}]: resnet count ${db.resnets.len} != ${cfg.layers_per_block}')
		}
		for ri, rn in db.resnets {
			if rn.in_ch != cur_ch || rn.out_ch != out_ch {
				return error('vae.down[${bi}].res[${ri}]: expected ${cur_ch}->${out_ch}, got ${rn.in_ch}->${rn.out_ch}')
			}
			vae_kl_validate_resnet(&rn, g, 'vae.down[${bi}].res[${ri}]')!
			cur_ch = out_ch
		}
		if db.has_downsample {
			vae_kl_check_vec(db.down_w, cur_ch * cur_ch * 9, 'vae.down[${bi}].down_w')!
			vae_kl_check_vec(db.down_b, cur_ch, 'vae.down[${bi}].down_b')!
			expected_ds *= 2
		}
	}
	if expected_ds != cfg.spatial_downsample {
		return error('vae_kl: downsample factor ${expected_ds} != spatial_downsample ${cfg.spatial_downsample}')
	}
	vae_kl_validate_resnet(&weights.enc_mid_res1, g, 'vae.enc_mid_res1')!
	vae_kl_validate_attn(&weights.enc_mid_attn, g, 'vae.enc_mid_attn')!
	vae_kl_validate_resnet(&weights.enc_mid_res2, g, 'vae.enc_mid_res2')!
	vae_kl_check_vec(weights.enc_norm_out_w, mid_ch, 'vae.enc_norm_out_w')!
	vae_kl_check_vec(weights.enc_norm_out_b, mid_ch, 'vae.enc_norm_out_b')!
	vae_kl_check_vec(weights.enc_conv_out_w, 2 * cfg.z_channels * mid_ch * 9, 'vae.enc_conv_out_w')!
	vae_kl_check_vec(weights.enc_conv_out_b, 2 * cfg.z_channels, 'vae.enc_conv_out_b')!
	if weights.has_quant_conv {
		vae_kl_check_vec(weights.quant_conv_w, 4 * cfg.z_channels * cfg.z_channels, 'vae.quant_conv_w')!
		vae_kl_check_vec(weights.quant_conv_b, 2 * cfg.z_channels, 'vae.quant_conv_b')!
	}
	if weights.has_post_quant {
		vae_kl_check_vec(weights.post_quant_w, cfg.z_channels * cfg.z_channels, 'vae.post_quant_w')!
		vae_kl_check_vec(weights.post_quant_b, cfg.z_channels, 'vae.post_quant_b')!
	}
	vae_kl_check_vec(weights.dec_conv_in_w, mid_ch * cfg.z_channels * 9, 'vae.dec_conv_in_w')!
	vae_kl_check_vec(weights.dec_conv_in_b, mid_ch, 'vae.dec_conv_in_b')!
	vae_kl_validate_resnet(&weights.dec_mid_res1, g, 'vae.dec_mid_res1')!
	vae_kl_validate_attn(&weights.dec_mid_attn, g, 'vae.dec_mid_attn')!
	vae_kl_validate_resnet(&weights.dec_mid_res2, g, 'vae.dec_mid_res2')!
	cur_ch = mid_ch
	mut expected_us := 1
	for bi, ub in weights.up_blocks {
		target_ch := cfg.block_out_channels[cfg.block_out_channels.len - 1 - bi]
		if ub.resnets.len != cfg.layers_per_block {
			return error('vae.up[${bi}]: resnet count ${ub.resnets.len} != ${cfg.layers_per_block}')
		}
		for ri, rn in ub.resnets {
			if rn.in_ch != cur_ch || rn.out_ch != target_ch {
				return error('vae.up[${bi}].res[${ri}]: expected ${cur_ch}->${target_ch}, got ${rn.in_ch}->${rn.out_ch}')
			}
			vae_kl_validate_resnet(&rn, g, 'vae.up[${bi}].res[${ri}]')!
			cur_ch = target_ch
		}
		if ub.has_upsample {
			vae_kl_check_vec(ub.up_w, cur_ch * cur_ch * 9, 'vae.up[${bi}].up_w')!
			vae_kl_check_vec(ub.up_b, cur_ch, 'vae.up[${bi}].up_b')!
			expected_us *= 2
		}
	}
	if expected_us != cfg.spatial_downsample {
		return error('vae_kl: upsample factor ${expected_us} != spatial_downsample ${cfg.spatial_downsample}')
	}
	vae_kl_check_vec(weights.dec_norm_out_w, base_ch, 'vae.dec_norm_out_w')!
	vae_kl_check_vec(weights.dec_norm_out_b, base_ch, 'vae.dec_norm_out_b')!
	vae_kl_check_vec(weights.dec_conv_out_w, cfg.out_channels * base_ch * 9, 'vae.dec_conv_out_w')!
	vae_kl_check_vec(weights.dec_conv_out_b, cfg.out_channels, 'vae.dec_conv_out_b')!
	return AutoencoderKL{
		cfg:     *cfg
		weights: *weights
	}
}

// vae_kl_scale_latents applies canonical affine latent scaling: (z - shift) * scale.
pub fn vae_kl_scale_latents(raw_latents []f32, cfg &VaeKlConfig) ![]f32 {
	if !core.is_finite_f32(cfg.scaling_factor) || cfg.scaling_factor <= 0.0
		|| !core.is_finite_f32(cfg.shift_factor) {
		return error('vae_kl_scale_latents: invalid scale/shift params')
	}
	mut out := []f32{len: raw_latents.len}
	sc := f64(cfg.scaling_factor)
	sh := f64(cfg.shift_factor)
	for i, v in raw_latents {
		if !core.is_finite_f32(v) {
			return error('vae_kl_scale_latents: non-finite input at index ${i}')
		}
		sv := f32((f64(v) - sh) * sc)
		if !core.is_finite_f32(sv) {
			return error('vae_kl_scale_latents: non-finite output at index ${i}')
		}
		out[i] = sv
	}
	return out
}

// vae_kl_unscale_latents reverses canonical affine latent scaling: z / scale + shift.
pub fn vae_kl_unscale_latents(scaled_latents []f32, cfg &VaeKlConfig) ![]f32 {
	if !core.is_finite_f32(cfg.scaling_factor) || cfg.scaling_factor <= 0.0
		|| !core.is_finite_f32(cfg.shift_factor) {
		return error('vae_kl_unscale_latents: invalid scale/shift params')
	}
	mut out := []f32{len: scaled_latents.len}
	inv_sc := 1.0 / f64(cfg.scaling_factor)
	sh := f64(cfg.shift_factor)
	for i, v in scaled_latents {
		if !core.is_finite_f32(v) {
			return error('vae_kl_unscale_latents: non-finite input at index ${i}')
		}
		uv := f32(f64(v) * inv_sc + sh)
		if !core.is_finite_f32(uv) {
			return error('vae_kl_unscale_latents: non-finite output at index ${i}')
		}
		out[i] = uv
	}
	return out
}

fn vae_kl_silu_f64(x f64) f64 {
	if x >= 0.0 {
		return x / (1.0 + math.exp(-x))
	}
	ex := math.exp(x)
	return x * ex / (1.0 + ex)
}

fn vae_kl_groupnorm(x []f32, gamma []f32, beta []f32, c int, h int, w int, groups int, eps f32, apply_silu bool) ![]f32 {
	hw := h * w
	c_per_g := c / groups
	n_per_g := c_per_g * hw
	mut out := []f32{len: c * hw}
	eps64 := f64(eps)
	for g := 0; g < groups; g++ {
		c_start := g * c_per_g
		c_end := c_start + c_per_g
		mut sum := 0.0
		for ch := c_start; ch < c_end; ch++ {
			off := ch * hw
			for i := 0; i < hw; i++ {
				sum += f64(x[off + i])
			}
		}
		mean := sum / f64(n_per_g)
		mut var_sum := 0.0
		for ch := c_start; ch < c_end; ch++ {
			off := ch * hw
			for i := 0; i < hw; i++ {
				d := f64(x[off + i]) - mean
				var_sum += d * d
			}
		}
		inv_std := 1.0 / math.sqrt(var_sum / f64(n_per_g) + eps64)
		for ch := c_start; ch < c_end; ch++ {
			off := ch * hw
			gm := f64(gamma[ch])
			bt := f64(beta[ch])
			for i := 0; i < hw; i++ {
				mut val := (f64(x[off + i]) - mean) * inv_std * gm + bt
				if apply_silu {
					val = vae_kl_silu_f64(val)
				}
				fv := f32(val)
				if !core.is_finite_f32(fv) {
					return error('vae_kl_groupnorm: non-finite output at c=${ch}, i=${i}')
				}
				out[off + i] = fv
			}
		}
	}
	return out
}

fn vae_kl_conv2d(x []f32, w []f32, b []f32, c_in int, h_in int, w_in int, c_out int, kh int, kw int, stride int, pad int) !([]f32, int, int) {
	h_out := (h_in + 2 * pad - kh) / stride + 1
	w_out := (w_in + 2 * pad - kw) / stride + 1
	if h_out <= 0 || w_out <= 0 {
		return error('vae_kl_conv2d: invalid output dims ${h_out}x${w_out}')
	}
	mut out := []f32{len: c_out * h_out * w_out}
	has_bias := b.len == c_out
	for oc := 0; oc < c_out; oc++ {
		bv := if has_bias { f64(b[oc]) } else { 0.0 }
		for oy := 0; oy < h_out; oy++ {
			for ox := 0; ox < w_out; ox++ {
				mut acc := bv
				for ic := 0; ic < c_in; ic++ {
					w_base := (oc * c_in + ic) * kh * kw
					x_base := ic * h_in * w_in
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
							acc += f64(x[x_base + iy * w_in + ix]) * f64(w[w_base + ky * kw + kx])
						}
					}
				}
				fv := f32(acc)
				if !core.is_finite_f32(fv) {
					return error('vae_kl_conv2d: non-finite output at (${oc}, ${oy}, ${ox})')
				}
				out[(oc * h_out + oy) * w_out + ox] = fv
			}
		}
	}
	return out, h_out, w_out
}

fn vae_kl_upsample_nearest_2x(x []f32, c int, h int, w int) []f32 {
	ho := h * 2
	wo := w * 2
	mut out := []f32{len: c * ho * wo}
	for ch := 0; ch < c; ch++ {
		src_ch := ch * h * w
		dst_ch := ch * ho * wo
		for y := 0; y < h; y++ {
			for xx := 0; xx < w; xx++ {
				val := x[src_ch + y * w + xx]
				d0 := dst_ch + (y * 2) * wo + xx * 2
				d1 := dst_ch + (y * 2 + 1) * wo + xx * 2
				out[d0] = val
				out[d0 + 1] = val
				out[d1] = val
				out[d1 + 1] = val
			}
		}
	}
	return out
}

fn vae_kl_run_resnet(x []f32, h int, w int, r &VaeResnetWeights, groups int, eps f32) ![]f32 {
	h1 := vae_kl_groupnorm(x, r.norm1_w, r.norm1_b, r.in_ch, h, w, groups, eps, true)!
	c1, _, _ := vae_kl_conv2d(h1, r.conv1_w, r.conv1_b, r.in_ch, h, w, r.out_ch, 3, 3, 1, 1)!
	h2 := vae_kl_groupnorm(c1, r.norm2_w, r.norm2_b, r.out_ch, h, w, groups, eps, true)!
	c2, _, _ := vae_kl_conv2d(h2, r.conv2_w, r.conv2_b, r.out_ch, h, w, r.out_ch, 3, 3, 1, 1)!
	mut out := if r.in_ch != r.out_ch {
		sc, _, _ := vae_kl_conv2d(x, r.shortcut_w, r.shortcut_b, r.in_ch, h, w, r.out_ch, 1, 1, 1, 0)!
		sc.clone()
	} else {
		x.clone()
	}
	for i := 0; i < out.len; i++ {
		out[i] += c2[i]
	}
	vae_kl_assert_finite(out, 'vae_kl.resnet')!
	return out
}

fn vae_kl_run_mid_attn(x []f32, h int, w int, a &VaeMidAttnWeights, groups int, eps f32) ![]f32 {
	c := a.channels
	hw := h * w
	nx := vae_kl_groupnorm(x, a.norm_w, a.norm_b, c, h, w, groups, eps, false)!
	q, _, _ := vae_kl_conv2d(nx, a.q_w, a.q_b, c, h, w, c, 1, 1, 1, 0)!
	k, _, _ := vae_kl_conv2d(nx, a.k_w, a.k_b, c, h, w, c, 1, 1, 1, 0)!
	v, _, _ := vae_kl_conv2d(nx, a.v_w, a.v_b, c, h, w, c, 1, 1, 1, 0)!
	scale := 1.0 / math.sqrt(f64(c))
	mut attn := []f32{len: c * hw}
	mut scores := []f64{len: hw}
	for qi := 0; qi < hw; qi++ {
		mut mx := -1e30
		for ki := 0; ki < hw; ki++ {
			mut dot := 0.0
			for ch := 0; ch < c; ch++ {
				dot += f64(q[ch * hw + qi]) * f64(k[ch * hw + ki])
			}
			sc := dot * scale
			scores[ki] = sc
			if sc > mx {
				mx = sc
			}
		}
		mut sum := 0.0
		for ki := 0; ki < hw; ki++ {
			e := math.exp(scores[ki] - mx)
			scores[ki] = e
			sum += e
		}
		inv := if sum > 0.0 { 1.0 / sum } else { 0.0 }
		for ch := 0; ch < c; ch++ {
			mut acc := 0.0
			v_off := ch * hw
			for ki := 0; ki < hw; ki++ {
				acc += (scores[ki] * inv) * f64(v[v_off + ki])
			}
			attn[v_off + qi] = f32(acc)
		}
	}
	proj, _, _ := vae_kl_conv2d(attn, a.proj_w, a.proj_b, c, h, w, c, 1, 1, 1, 0)!
	mut out := x.clone()
	for i := 0; i < out.len; i++ {
		out[i] += proj[i]
	}
	vae_kl_assert_finite(out, 'vae_kl.mid_attn')!
	return out
}

// encode_f32 encodes CHW FP32 pixels in [-1, 1] into scaled latent mean tensors.
pub fn (v &AutoencoderKL) encode_f32(pixels_chw []f32, width int, height int) !([]f32, int, int) {
	if width <= 0 || height <= 0 {
		return error('vae_kl encode_f32: invalid dims ${width}x${height}')
	}
	if width % v.cfg.spatial_downsample != 0 || height % v.cfg.spatial_downsample != 0 {
		return error('vae_kl encode_f32: dims ${width}x${height} must be divisible by ${v.cfg.spatial_downsample}')
	}
	expected := v.cfg.in_channels * height * width
	if pixels_chw.len != expected {
		return error('vae_kl encode_f32: pixel len ${pixels_chw.len} != ${expected}')
	}
	vae_kl_assert_finite(pixels_chw, 'vae_kl.encode_input')!
	g := v.cfg.norm_num_groups
	eps := v.cfg.norm_eps
	mut cur, mut ch_h, mut ch_w := vae_kl_conv2d(pixels_chw, v.weights.enc_conv_in_w, v.weights.enc_conv_in_b, v.cfg.in_channels, height, width, v.cfg.block_out_channels[0], 3, 3, 1, 1)!
	mut cur_c := v.cfg.block_out_channels[0]
	for db in v.weights.down_blocks {
		for rn in db.resnets {
			cur = vae_kl_run_resnet(cur, ch_h, ch_w, &rn, g, eps)!
			cur_c = rn.out_ch
		}
		if db.has_downsample {
			cur, ch_h, ch_w = vae_kl_conv2d(cur, db.down_w, db.down_b, cur_c, ch_h, ch_w, cur_c, 3, 3, 2, 1)!
		}
	}
	cur = vae_kl_run_resnet(cur, ch_h, ch_w, &v.weights.enc_mid_res1, g, eps)!
	cur = vae_kl_run_mid_attn(cur, ch_h, ch_w, &v.weights.enc_mid_attn, g, eps)!
	cur = vae_kl_run_resnet(cur, ch_h, ch_w, &v.weights.enc_mid_res2, g, eps)!
	cur = vae_kl_groupnorm(cur, v.weights.enc_norm_out_w, v.weights.enc_norm_out_b, cur_c, ch_h, ch_w, g, eps, true)!
	mut moments, lat_h, lat_w := vae_kl_conv2d(cur, v.weights.enc_conv_out_w, v.weights.enc_conv_out_b, cur_c, ch_h, ch_w, 2 * v.cfg.z_channels, 3, 3, 1, 1)!
	if v.weights.has_quant_conv {
		moments, lat_h, lat_w = vae_kl_conv2d(moments, v.weights.quant_conv_w, v.weights.quant_conv_b, 2 * v.cfg.z_channels, lat_h, lat_w, 2 * v.cfg.z_channels, 1, 1, 1, 0)!
	}
	// Deterministic mean channel slice (first z_channels of moments).
	mean_len := v.cfg.z_channels * lat_h * lat_w
	raw_mean := moments[..mean_len].clone()
	scaled := vae_kl_scale_latents(raw_mean, &v.cfg)!
	return scaled, lat_w, lat_h
}

// decode_f32 decodes scaled latent tensors into CHW FP32 pixels (unclamped [-1, 1] domain).
pub fn (v &AutoencoderKL) decode_f32(latents []f32, lat_w int, lat_h int) ![]f32 {
	if lat_w <= 0 || lat_h <= 0 {
		return error('vae_kl decode_f32: invalid latent dims ${lat_w}x${lat_h}')
	}
	expected := v.cfg.z_channels * lat_h * lat_w
	if latents.len != expected {
		return error('vae_kl decode_f32: latent len ${latents.len} != ${expected}')
	}
	mut z := vae_kl_unscale_latents(latents, &v.cfg)!
	if v.weights.has_post_quant {
		z, _, _ = vae_kl_conv2d(z, v.weights.post_quant_w, v.weights.post_quant_b, v.cfg.z_channels, lat_h, lat_w, v.cfg.z_channels, 1, 1, 1, 0)!
	}
	g := v.cfg.norm_num_groups
	eps := v.cfg.norm_eps
	mid_ch := v.cfg.block_out_channels[v.cfg.block_out_channels.len - 1]
	mut cur, mut ch_h, mut ch_w := vae_kl_conv2d(z, v.weights.dec_conv_in_w, v.weights.dec_conv_in_b, v.cfg.z_channels, lat_h, lat_w, mid_ch, 3, 3, 1, 1)!
	mut cur_c := mid_ch
	cur = vae_kl_run_resnet(cur, ch_h, ch_w, &v.weights.dec_mid_res1, g, eps)!
	cur = vae_kl_run_mid_attn(cur, ch_h, ch_w, &v.weights.dec_mid_attn, g, eps)!
	cur = vae_kl_run_resnet(cur, ch_h, ch_w, &v.weights.dec_mid_res2, g, eps)!
	for ub in v.weights.up_blocks {
		for rn in ub.resnets {
			cur = vae_kl_run_resnet(cur, ch_h, ch_w, &rn, g, eps)!
			cur_c = rn.out_ch
		}
		if ub.has_upsample {
			cur = vae_kl_upsample_nearest_2x(cur, cur_c, ch_h, ch_w)
			ch_h *= 2
			ch_w *= 2
			cur, ch_h, ch_w = vae_kl_conv2d(cur, ub.up_w, ub.up_b, cur_c, ch_h, ch_w, cur_c, 3, 3, 1, 1)!
		}
	}
	cur = vae_kl_groupnorm(cur, v.weights.dec_norm_out_w, v.weights.dec_norm_out_b, cur_c, ch_h, ch_w, g, eps, true)!
	out, _, _ := vae_kl_conv2d(cur, v.weights.dec_conv_out_w, v.weights.dec_conv_out_b, cur_c, ch_h, ch_w, v.cfg.out_channels, 3, 3, 1, 1)!
	vae_kl_assert_finite(out, 'vae_kl.decode_output')!
	return out
}

pub fn vae_kl_tile_starts(total int, tile int, overlap int) []int {
	if tile >= total {
		return [0]
	}
	stride := tile - overlap
	mut starts := []int{}
	mut pos := 0
	for {
		if pos + tile >= total {
			starts << (total - tile)
			break
		}
		starts << pos
		pos += stride
	}
	return starts
}

pub fn vae_kl_blend_weight(y int, x int, tile_h int, tile_w int, overlap int, has_top bool, has_bottom bool, has_left bool, has_right bool) f64 {
	if overlap <= 0 {
		return 1.0
	}
	mut wy := 1.0
	if has_top && y < overlap {
		wy = f64(y + 1) / f64(overlap + 1)
	}
	if has_bottom && tile_h - 1 - y < overlap {
		wb := f64(tile_h - y) / f64(overlap + 1)
		if wb < wy {
			wy = wb
		}
	}
	mut wx := 1.0
	if has_left && x < overlap {
		wx = f64(x + 1) / f64(overlap + 1)
	}
	if has_right && tile_w - 1 - x < overlap {
		wr := f64(tile_w - x) / f64(overlap + 1)
		if wr < wx {
			wx = wr
		}
	}
	return wx * wy
}

// encode_tiled encodes CHW FP32 pixels using overlapping spatial tiles with linear feather blending.
pub fn (v &AutoencoderKL) encode_tiled(pixels_chw []f32, width int, height int, tile_size int, overlap int) !([]f32, int, int) {
	ds := v.cfg.spatial_downsample
	if tile_size <= 0 || tile_size % ds != 0 {
		return error('vae_kl encode_tiled: tile_size=${tile_size} must be positive and divisible by ${ds}')
	}
	if overlap < 0 || overlap >= tile_size || overlap % ds != 0 {
		return error('vae_kl encode_tiled: overlap=${overlap} must be in [0, tile_size) and divisible by ${ds}')
	}
	if width <= tile_size && height <= tile_size {
		return v.encode_f32(pixels_chw, width, height)
	}
	if width % ds != 0 || height % ds != 0 {
		return error('vae_kl encode_tiled: dims ${width}x${height} must be divisible by ${ds}')
	}
	expected := v.cfg.in_channels * height * width
	if pixels_chw.len != expected {
		return error('vae_kl encode_tiled: pixel len ${pixels_chw.len} != ${expected}')
	}
	vae_kl_assert_finite(pixels_chw, 'vae_kl.encode_tiled_input')!
	tw := if tile_size < width { tile_size } else { width }
	th := if tile_size < height { tile_size } else { height }
	ys := vae_kl_tile_starts(height, th, overlap)
	xs := vae_kl_tile_starts(width, tw, overlap)
	lat_w := width / ds
	lat_h := height / ds
	lat_ov := overlap / ds
	zc := v.cfg.z_channels
	mut acc := []f64{len: zc * lat_h * lat_w}
	mut wsum := []f64{len: lat_h * lat_w}
	mut tile := []f32{len: v.cfg.in_channels * th * tw}

	for yi, y0 in ys {
		for xi, x0 in xs {
			for ch := 0; ch < v.cfg.in_channels; ch++ {
				for dy := 0; dy < th; dy++ {
					src := (ch * height + y0 + dy) * width + x0
					dst := (ch * th + dy) * tw
					copy(mut tile[dst..dst + tw], pixels_chw[src..src + tw])
				}
			}
			lat_tile, tlw, tlh := v.encode_f32(tile, tw, th)!
			ly0 := y0 / ds
			lx0 := x0 / ds
			for dy := 0; dy < tlh; dy++ {
				for dx := 0; dx < tlw; dx++ {
					bw := vae_kl_blend_weight(dy, dx, tlh, tlw, lat_ov, yi > 0, yi < ys.len - 1, xi > 0, xi < xs.len - 1)
					wsum[(ly0 + dy) * lat_w + (lx0 + dx)] += bw
					for ch := 0; ch < zc; ch++ {
						acc[(ch * lat_h + ly0 + dy) * lat_w + (lx0 + dx)] += bw * f64(lat_tile[(ch * tlh + dy) * tlw + dx])
					}
				}
			}
		}
	}
	mut out := []f32{len: zc * lat_h * lat_w}
	for i := 0; i < lat_h * lat_w; i++ {
		if wsum[i] <= 0.0 {
			return error('vae_kl encode_tiled: uncovered latent pixel at ${i}')
		}
		inv := 1.0 / wsum[i]
		for ch := 0; ch < zc; ch++ {
			out[ch * lat_h * lat_w + i] = f32(acc[ch * lat_h * lat_w + i] * inv)
		}
	}
	vae_kl_assert_finite(out, 'vae_kl.encode_tiled_output')!
	return out, lat_w, lat_h
}

// decode_tiled decodes scaled latents using overlapping spatial tiles with linear feather blending.
pub fn (v &AutoencoderKL) decode_tiled(latents []f32, lat_w int, lat_h int, tile_size int, overlap int) ![]f32 {
	if tile_size <= 0 {
		return error('vae_kl decode_tiled: tile_size must be positive')
	}
	if overlap < 0 || overlap >= tile_size {
		return error('vae_kl decode_tiled: overlap=${overlap} must be in [0, tile_size)')
	}
	if lat_w <= tile_size && lat_h <= tile_size {
		return v.decode_f32(latents, lat_w, lat_h)
	}
	expected := v.cfg.z_channels * lat_h * lat_w
	if latents.len != expected {
		return error('vae_kl decode_tiled: latent len ${latents.len} != ${expected}')
	}
	vae_kl_assert_finite(latents, 'vae_kl.decode_tiled_input')!
	ds := v.cfg.spatial_downsample
	tlw := if tile_size < lat_w { tile_size } else { lat_w }
	tlh := if tile_size < lat_h { tile_size } else { lat_h }
	ys := vae_kl_tile_starts(lat_h, tlh, overlap)
	xs := vae_kl_tile_starts(lat_w, tlw, overlap)
	out_w := lat_w * ds
	out_h := lat_h * ds
	pix_ov := overlap * ds
	oc := v.cfg.out_channels
	mut acc := []f64{len: oc * out_h * out_w}
	mut wsum := []f64{len: out_h * out_w}
	mut tile := []f32{len: v.cfg.z_channels * tlh * tlw}

	for yi, ly0 in ys {
		for xi, lx0 in xs {
			for ch := 0; ch < v.cfg.z_channels; ch++ {
				for dy := 0; dy < tlh; dy++ {
					src := (ch * lat_h + ly0 + dy) * lat_w + lx0
					dst := (ch * tlh + dy) * tlw
					copy(mut tile[dst..dst + tlw], latents[src..src + tlw])
				}
			}
			pix_tile := v.decode_f32(tile, tlw, tlh)!
			tpw := tlw * ds
			tph := tlh * ds
			py0 := ly0 * ds
			px0 := lx0 * ds
			for dy := 0; dy < tph; dy++ {
				for dx := 0; dx < tpw; dx++ {
					bw := vae_kl_blend_weight(dy, dx, tph, tpw, pix_ov, yi > 0, yi < ys.len - 1, xi > 0, xi < xs.len - 1)
					wsum[(py0 + dy) * out_w + (px0 + dx)] += bw
					for ch := 0; ch < oc; ch++ {
						acc[(ch * out_h + py0 + dy) * out_w + (px0 + dx)] += bw * f64(pix_tile[(ch * tph + dy) * tpw + dx])
					}
				}
			}
		}
	}
	mut out := []f32{len: oc * out_h * out_w}
	for i := 0; i < out_h * out_w; i++ {
		if wsum[i] <= 0.0 {
			return error('vae_kl decode_tiled: uncovered pixel at ${i}')
		}
		inv := 1.0 / wsum[i]
		for ch := 0; ch < oc; ch++ {
			out[ch * out_h * out_w + i] = f32(acc[ch * out_h * out_w + i] * inv)
		}
	}
	vae_kl_assert_finite(out, 'vae_kl.decode_tiled_output')!
	return out
}

// vae_kl_chw_to_rgb01 converts decoded CHW [-1, 1] activations into clamped HWC [0, 1] RGB,
// failing loudly on any non-finite value.
pub fn vae_kl_chw_to_rgb01(chw []f32, width int, height int, channels int) ![]f32 {
	if width <= 0 || height <= 0 || channels <= 0 {
		return error('vae_kl_chw_to_rgb01: invalid dims')
	}
	if chw.len != channels * width * height {
		return error('vae_kl_chw_to_rgb01: len mismatch got ${chw.len}, expected ${channels * width * height}')
	}
	hw := width * height
	mut out := []f32{len: hw * channels}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			pi := y * width + x
			for ch := 0; ch < channels; ch++ {
				val := chw[ch * hw + pi]
				if !core.is_finite_f32(val) {
					return error('vae_kl_chw_to_rgb01: non-finite value at (${x}, ${y}, ${ch})')
				}
				mut norm := (val + 1.0) * f32(0.5)
				if norm < 0.0 {
					norm = 0.0
				} else if norm > 1.0 {
					norm = 1.0
				}
				out[pi * channels + ch] = norm
			}
		}
	}
	return out
}

// encode satisfies DiffusionVae by mapping u8 HWC [0,255] pixels to scaled latents.
pub fn (v &AutoencoderKL) encode(pixels []u8, width int, height int, channels int) !([]f32, int, int) {
	if channels != v.cfg.in_channels {
		return error('vae_kl encode: channel mismatch got ${channels}, expected ${v.cfg.in_channels}')
	}
	if pixels.len != width * height * channels {
		return error('vae_kl encode: buffer len ${pixels.len} != ${width * height * channels}')
	}
	hw := width * height
	mut chw := []f32{len: channels * hw}
	for i := 0; i < hw; i++ {
		for ch := 0; ch < channels; ch++ {
			chw[ch * hw + i] = f32(pixels[i * channels + ch]) / f32(127.5) - f32(1.0)
		}
	}
	if v.cfg.sample_tile_size > 0 && (width > v.cfg.sample_tile_size || height > v.cfg.sample_tile_size) {
		return v.encode_tiled(chw, width, height, v.cfg.sample_tile_size, v.cfg.tile_overlap)
	}
	return v.encode_f32(chw, width, height)
}

// decode satisfies DiffusionVae by decoding scaled latents into clamped u8 HWC [0,255] pixels.
pub fn (v &AutoencoderKL) decode(latent []f32, latent_w int, latent_h int, output_channels int) ![]u8 {
	if output_channels != v.cfg.out_channels {
		return error('vae_kl decode: channel mismatch got ${output_channels}, expected ${v.cfg.out_channels}')
	}
	lat_tile := if v.cfg.sample_tile_size > 0 {
		v.cfg.sample_tile_size / v.cfg.spatial_downsample
	} else {
		0
	}
	lat_ov := if v.cfg.tile_overlap > 0 {
		v.cfg.tile_overlap / v.cfg.spatial_downsample
	} else {
		0
	}
	chw := if lat_tile > 0 && (latent_w > lat_tile || latent_h > lat_tile) {
		v.decode_tiled(latent, latent_w, latent_h, lat_tile, lat_ov)!
	} else {
		v.decode_f32(latent, latent_w, latent_h)!
	}
	out_w := latent_w * v.cfg.spatial_downsample
	out_h := latent_h * v.cfg.spatial_downsample
	rgb01 := vae_kl_chw_to_rgb01(chw, out_w, out_h, output_channels)!
	mut out := []u8{len: rgb01.len}
	for i, fv in rgb01 {
		scaled := math.round(f64(fv) * 255.0)
		out[i] = if scaled <= 0.0 {
			u8(0)
		} else if scaled >= 255.0 {
			u8(255)
		} else {
			u8(scaled)
		}
	}
	return out
}

// spatial_factor satisfies DiffusionVae by returning the spatial downsample ratio.
pub fn (v &AutoencoderKL) spatial_factor() int {
	return v.cfg.spatial_downsample
}
