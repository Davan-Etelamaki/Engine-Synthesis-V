module cpu_arch

import math
import os
import x.json2
import diffusion.core
import diffusion.cpu_arch_te

// QwenVaePreset selects between the RGBA 64-ch Qwen-Image 2.1 VAE and the RGB 16-ch v1 VAE.
pub enum QwenVaePreset {
	qwen_image_21
	qwen_image_v1
}

// TileBlendMode controls overlap weighting for tiled VAE encode and decode.
pub enum TileBlendMode {
	cosine
	linear
}

// QwenVaeConfig describes AutoencoderKLQwenImage21 (and Qwen-Image v1) structural
// dimensions and per-channel latent normalization statistics.
pub struct QwenVaeConfig {
pub:
	preset               QwenVaePreset
	base_dim             int
	decoder_base_dim     int
	dim_mult             []int
	in_channels          int
	out_channels         int
	z_dim                int
	scale_factor_spatial int
	num_res_blocks       int
	use_channel_rmsnorm  bool
	time_conv_2d         bool
	is_residual          bool
	temperal_downsample  []bool
	expected_2d_keys     int
	eps                  f64
	latents_mean         []f32
	latents_std          []f32
	has_calibrated_stats bool
}

// QwenVaeConv2d holds immutable NCHW/OIHW 2D convolution weights and optional bias.
pub struct QwenVaeConv2d {
pub:
	weight []f32
	bias   []f32
	c_out  int
	c_in   int
	kh     int
	kw     int
}

// QwenVaeResBlock holds a 2D residual block with channel-wise RMSNorm gamma (or
// GroupNorm) and an optional 2D 1x1 time_conv projection (zero 5D weights).
pub struct QwenVaeResBlock {
pub:
	norm1_gamma []f32
	conv1       QwenVaeConv2d
	norm2_gamma []f32
	conv2       QwenVaeConv2d
	shortcut    QwenVaeConv2d
	has_short   bool
	time_conv   QwenVaeConv2d
	has_time    bool
}

// QwenVaeMidAttn holds mid-block single-head 2D spatial self-attention weights.
pub struct QwenVaeMidAttn {
pub:
	norm_gamma []f32
	to_q       QwenVaeConv2d
	to_k       QwenVaeConv2d
	to_v       QwenVaeConv2d
	to_out     QwenVaeConv2d
}

// QwenVaeStage mirrors one down_blocks.{i} or up_blocks.{i} checkpoint stage.
pub struct QwenVaeStage {
pub:
	resnets       []QwenVaeResBlock
	has_resample  bool
	resample_conv QwenVaeConv2d
}

// QwenVaeWeights stores all 2D encoder, quantizer, mid-block, and decoder weights.
// When enc_down_stages / dec_up_stages are populated, encode/decode follow the exact
// multi-stage down_blocks / up_blocks checkpoint layout used by gpu_qwen_vae.v.
pub struct QwenVaeWeights {
pub:
	enc_conv_in     QwenVaeConv2d
	enc_blocks      []QwenVaeResBlock
	enc_down_stages []QwenVaeStage
	enc_mid_attn    QwenVaeMidAttn
	enc_norm_out    []f32
	enc_conv_out    QwenVaeConv2d
	quant_conv      QwenVaeConv2d
	post_quant_conv QwenVaeConv2d
	dec_conv_in     QwenVaeConv2d
	dec_mid_attn    QwenVaeMidAttn
	dec_blocks      []QwenVaeResBlock
	dec_up_stages   []QwenVaeStage
	dec_norm_out    []f32
	dec_conv_out    QwenVaeConv2d
}

// Qwen21Vae executes AutoencoderKLQwenImage21 (4-ch RGBA, z_dim=64, 16x spatial)
// or Qwen-Image v1 (3-ch RGB, z_dim=16, 8x spatial) with optional tiled blending.
pub struct Qwen21Vae {
pub:
	cfg             QwenVaeConfig
	weights         QwenVaeWeights
	tile_size       int
	tile_overlap    int
	blend_mode      TileBlendMode = .cosine
	enable_mid_attn bool          = true
}

// qwen_vae_preset returns verified structural parameters for preset.
// Note: latents_mean/latents_std default to identity (0.0/1.0) until loaded
// from a local config.json via parse_qwen21_vae_config_json.
pub fn qwen_vae_preset(preset QwenVaePreset) QwenVaeConfig {
	return match preset {
		.qwen_image_21 {
			QwenVaeConfig{
				preset:               .qwen_image_21
				base_dim:             96
				decoder_base_dim:     144
				dim_mult:             [1, 2, 4, 8, 8]
				in_channels:          4
				out_channels:         4
				z_dim:                64
				scale_factor_spatial: 16
				num_res_blocks:       2
				use_channel_rmsnorm:  true
				time_conv_2d:         true
				expected_2d_keys:     238
				eps:                  1e-6
				latents_mean:         []f32{len: 64, init: f32(0.0)}
				latents_std:          []f32{len: 64, init: f32(1.0)}
				has_calibrated_stats: false
			}
		}
		.qwen_image_v1 {
			QwenVaeConfig{
				preset:               .qwen_image_v1
				base_dim:             96
				decoder_base_dim:     96
				dim_mult:             [1, 2, 4, 4]
				in_channels:          3
				out_channels:         3
				z_dim:                16
				scale_factor_spatial: 8
				num_res_blocks:       2
				use_channel_rmsnorm:  false
				time_conv_2d:         false
				expected_2d_keys:     0
				eps:                  1e-6
				latents_mean:         []f32{len: 16, init: f32(0.0)}
				latents_std:          []f32{len: 16, init: f32(1.0)}
				has_calibrated_stats: false
			}
		}
	}
}

// validate verifies channel counts, latent stats, spatial stride, and finiteness.
pub fn (c &QwenVaeConfig) validate() ! {
	if c.base_dim <= 0 || c.decoder_base_dim <= 0 || c.z_dim <= 0 {
		return error('vae dims must be positive')
	}
	if c.in_channels != 3 && c.in_channels != 4 {
		return error('vae in_channels must be 3 or 4, got ${c.in_channels}')
	}
	if c.out_channels != 3 && c.out_channels != 4 {
		return error('vae out_channels must be 3 or 4, got ${c.out_channels}')
	}
	if c.scale_factor_spatial <= 0 || (c.scale_factor_spatial & (c.scale_factor_spatial - 1)) != 0 {
		return error('vae scale_factor_spatial must be a positive power of 2, got ${c.scale_factor_spatial}')
	}
	if c.dim_mult.len == 0 {
		return error('vae dim_mult must not be empty')
	}
	if c.num_res_blocks <= 0 {
		return error('vae num_res_blocks must be positive')
	}
	if c.is_residual && c.dim_mult.len > 1 && c.temperal_downsample.len != c.dim_mult.len - 1 {
		return error('vae temperal_downsample len (${c.temperal_downsample.len}) must equal dim_mult.len - 1 (${c.dim_mult.len - 1}) when is_residual=true')
	}
	if c.eps <= 0.0 || math.is_nan(c.eps) || math.is_inf(c.eps, 0) {
		return error('vae eps must be finite and > 0')
	}
	if c.latents_mean.len != c.z_dim || c.latents_std.len != c.z_dim {
		return error('vae latents_mean/std length must equal z_dim=${c.z_dim}')
	}
	for i := 0; i < c.z_dim; i++ {
		if !core.is_finite_f32(c.latents_mean[i]) || !core.is_finite_f32(c.latents_std[i]) {
			return error('vae latents_mean/std contains non-finite value at channel ${i}')
		}
		if c.latents_std[i] <= 0.0 {
			return error('vae latents_std must be > 0 at channel ${i}, got ${c.latents_std[i]}')
		}
	}
}

fn parse_f32_array(m map[string]json2.Any, key string) ![]f32 {
	raw := m[key] or { return []f32{} }
	if raw !is []json2.Any {
		return error('expected array for ${key}')
	}
	arr := raw.as_array()
	mut out := []f32{len: arr.len}
	for i, v in arr {
		fv := f32(v.f64())
		if !core.is_finite_f32(fv) {
			return error('non-finite entry in ${key}[${i}]')
		}
		out[i] = fv
	}
	return out
}

fn parse_int_array(m map[string]json2.Any, key string, fallback []int) []int {
	raw := m[key] or { return fallback.clone() }
	if raw !is []json2.Any {
		return fallback.clone()
	}
	arr := raw.as_array()
	if arr.len == 0 {
		return fallback.clone()
	}
	mut out := []int{len: arr.len}
	for i, v in arr {
		out[i] = v.int()
	}
	return out
}

fn parse_bool_array(m map[string]json2.Any, key string) ![]bool {
	raw := m[key] or { return []bool{} }
	if raw !is []json2.Any {
		return error('expected array for ${key}')
	}
	arr := raw.as_array()
	mut out := []bool{len: arr.len}
	for i, v in arr {
		if v !is bool {
			return error('expected bool entry in ${key}[${i}]')
		}
		out[i] = v.bool()
	}
	return out
}

fn default_temperal_downsample(dim_mult_len int) []bool {
	if dim_mult_len <= 1 {
		return []bool{}
	}
	n := dim_mult_len - 1
	mut out := []bool{len: n, init: true}
	out[0] = false
	return out
}

// parse_qwen21_vae_config_json parses local VAE config.json metadata including
// exact per-channel latents_mean and latents_std arrays.
pub fn parse_qwen21_vae_config_json(json_text string) !QwenVaeConfig {
	root_any := json2.decode[json2.Any](json_text)!
	if root_any !is map[string]json2.Any {
		return error('vae config.json root must be an object')
	}
	m := root_any.as_map()
	z_dim := core.json_int(m, ['z_dim', 'latent_channels'], 64)
	is_v21 := z_dim == 64 || core.json_int(m, ['decoder_base_dim'], 0) == 144
		|| core.json_int(m, ['in_channels'], 0) == 4
	base := qwen_vae_preset(if is_v21 { .qwen_image_21 } else { .qwen_image_v1 })
	mean := parse_f32_array(m, 'latents_mean')!
	std := parse_f32_array(m, 'latents_std')!
	if mean.len == 0 || std.len == 0 {
		return error('vae config.json missing required latents_mean/latents_std arrays (mean.len=${mean.len}, std.len=${std.len}, z_dim=${z_dim})')
	}
	if mean.len != z_dim || std.len != z_dim {
		return error('vae config.json latents_mean/latents_std length mismatch: got mean=${mean.len}, std=${std.len}, expected z_dim=${z_dim}')
	}
	dim_mult := parse_int_array(m, 'dim_mult', base.dim_mult)
	is_res := core.json_bool(m, ['is_residual'], false)
	mut temp_ds := parse_bool_array(m, 'temperal_downsample')!
	if is_res && temp_ds.len == 0 {
		temp_ds = default_temperal_downsample(dim_mult.len)
	}
	calibrated := true
	cfg := QwenVaeConfig{
		preset:               base.preset
		base_dim:             core.json_int(m, ['base_dim'], base.base_dim)
		decoder_base_dim:     core.json_int(m, ['decoder_base_dim'], base.decoder_base_dim)
		dim_mult:             dim_mult
		in_channels:          core.json_int(m, ['in_channels'], base.in_channels)
		out_channels:         core.json_int(m, ['out_channels'], base.out_channels)
		z_dim:                z_dim
		scale_factor_spatial: core.json_int(m, ['scale_factor_spatial'], base.scale_factor_spatial)
		num_res_blocks:       core.json_int(m, ['num_res_blocks'], base.num_res_blocks)
		use_channel_rmsnorm:  base.use_channel_rmsnorm
		time_conv_2d:         base.time_conv_2d
		is_residual:          is_res
		temperal_downsample:  temp_ds
		expected_2d_keys:     base.expected_2d_keys
		eps:                  core.json_f64(m, ['eps'], base.eps)
		latents_mean:         mean
		latents_std:          std
		has_calibrated_stats: calibrated
	}
	cfg.validate()!
	return cfg
}

// load_qwen21_vae_config_local reads config.json from a local directory with zero network I/O.
pub fn load_qwen21_vae_config_local(vae_dir string) !QwenVaeConfig {
	if vae_dir.len == 0 || !os.is_dir(vae_dir) {
		return error('local vae directory does not exist: ${vae_dir}')
	}
	path := os.join_path(vae_dir, 'config.json')
	if !os.is_file(path) {
		return error('missing local vae config.json: ${path}')
	}
	raw := os.read_file(path)!
	return parse_qwen21_vae_config_json(raw)
}

// validate_qwen21_vae_tensor_shapes enforces the 2D-only AutoencoderKLQwenImage21
// weight contract: zero 5D tensors, 2D 1x1 time_conv weights, exact boundary shapes,
// and channel-wise RMSNorm .gamma keys.
pub fn validate_qwen21_vae_tensor_shapes(shapes map[string][]i64, cfg &QwenVaeConfig) !int {
	if shapes.len == 0 {
		return error('vae tensor shape map is empty')
	}
	mut saw_rmsnorm_gamma := false
	for k, sh in shapes {
		if sh.len == 5 && cfg.preset == .qwen_image_21 {
			return error('forbidden 5D VAE tensor detected for ${k}: shape=${sh}')
		}
		if k.ends_with('.time_conv.weight') {
			if sh.len != 4 || sh[2] != 1 || sh[3] != 1 {
				return error('time_conv tensor ${k} must be 2D 1x1 conv [C,C,1,1], got ${sh}')
			}
		}
		if k.ends_with('.gamma') {
			saw_rmsnorm_gamma = true
		}
	}
	if cfg.use_channel_rmsnorm && !saw_rmsnorm_gamma {
		return error('AutoencoderKLQwenImage21 expects channel-wise RMSNorm .gamma keys')
	}
	// Verify canonical boundary tensor shapes when present.
	expected_shapes := {
		'encoder.conv_in.weight':  [i64(cfg.base_dim), i64(cfg.in_channels), 3, 3]
		'quant_conv.weight':       [i64(2 * cfg.z_dim), i64(2 * cfg.z_dim), 1, 1]
		'post_quant_conv.weight':  [i64(cfg.z_dim), i64(cfg.z_dim), 1, 1]
		'decoder.conv_out.weight': [i64(cfg.out_channels), i64(cfg.decoder_base_dim), 3, 3]
	}
	for k, want in expected_shapes {
		if got := shapes[k] {
			if got != want {
				return error('vae tensor ${k} shape mismatch: got ${got}, expected ${want}')
			}
		}
	}
	if cfg.preset == .qwen_image_21 {
		final_mult := if cfg.dim_mult.len > 0 { cfg.dim_mult.last() } else { 8 }
		if got := shapes['encoder.conv_out.weight'] {
			want := [i64(2 * cfg.z_dim), i64(cfg.base_dim * final_mult), 3, 3]
			if got != want {
				return error('vae encoder.conv_out.weight mismatch: got ${got}, expected ${want}')
			}
		}
		if got := shapes['decoder.conv_in.weight'] {
			want := [i64(cfg.decoder_base_dim * final_mult), i64(cfg.z_dim), 3, 3]
			if got != want {
				return error('vae decoder.conv_in.weight mismatch: got ${got}, expected ${want}')
			}
		}
	}
	return shapes.len
}

fn validate_conv2d(c &QwenVaeConv2d, label string) ! {
	if c.c_out <= 0 || c.c_in <= 0 || c.kh <= 0 || c.kw <= 0 {
		return error('vae conv ${label} dims must be positive')
	}
	if c.weight.len != c.c_out * c.c_in * c.kh * c.kw {
		return error('vae conv ${label} weight len mismatch')
	}
	if c.bias.len != 0 && c.bias.len != c.c_out {
		return error('vae conv ${label} bias len mismatch')
	}
	cpu_arch_te.assert_all_finite_f32(c.weight, '${label}.weight')!
	cpu_arch_te.assert_all_finite_f32(c.bias, '${label}.bias')!
}

// new_qwen21_vae validates config, weights, and tiling parameters before returning a VAE.
pub fn new_qwen21_vae(cfg &QwenVaeConfig, weights &QwenVaeWeights, tile_size int, tile_overlap int, blend_mode TileBlendMode, enable_mid_attn bool) !Qwen21Vae {
	cfg.validate()!
	if tile_size < 0 || tile_overlap < 0 || (tile_size > 0 && tile_overlap >= tile_size) {
		return error('invalid vae tiling params: tile_size=${tile_size}, tile_overlap=${tile_overlap}')
	}
	validate_conv2d(&weights.enc_conv_in, 'enc_conv_in')!
	validate_conv2d(&weights.enc_conv_out, 'enc_conv_out')!
	validate_conv2d(&weights.quant_conv, 'quant_conv')!
	validate_conv2d(&weights.post_quant_conv, 'post_quant_conv')!
	validate_conv2d(&weights.dec_conv_in, 'dec_conv_in')!
	validate_conv2d(&weights.dec_conv_out, 'dec_conv_out')!
	cpu_arch_te.assert_all_finite_f32(weights.enc_norm_out, 'enc_norm_out')!
	cpu_arch_te.assert_all_finite_f32(weights.dec_norm_out, 'dec_norm_out')!
	for i, b in weights.enc_blocks {
		validate_conv2d(&b.conv1, 'enc_block.${i}.conv1')!
		validate_conv2d(&b.conv2, 'enc_block.${i}.conv2')!
		if b.has_short {
			validate_conv2d(&b.shortcut, 'enc_block.${i}.shortcut')!
		}
		if b.has_time {
			validate_conv2d(&b.time_conv, 'enc_block.${i}.time_conv')!
		}
		cpu_arch_te.assert_all_finite_f32(b.norm1_gamma, 'enc_block.${i}.norm1_gamma')!
		cpu_arch_te.assert_all_finite_f32(b.norm2_gamma, 'enc_block.${i}.norm2_gamma')!
	}
	for i, b in weights.dec_blocks {
		validate_conv2d(&b.conv1, 'dec_block.${i}.conv1')!
		validate_conv2d(&b.conv2, 'dec_block.${i}.conv2')!
		if b.has_short {
			validate_conv2d(&b.shortcut, 'dec_block.${i}.shortcut')!
		}
		if b.has_time {
			validate_conv2d(&b.time_conv, 'dec_block.${i}.time_conv')!
		}
		cpu_arch_te.assert_all_finite_f32(b.norm1_gamma, 'dec_block.${i}.norm1_gamma')!
		cpu_arch_te.assert_all_finite_f32(b.norm2_gamma, 'dec_block.${i}.norm2_gamma')!
	}
	return Qwen21Vae{
		cfg:             *cfg
		weights:         *weights
		tile_size:       tile_size
		tile_overlap:    tile_overlap
		blend_mode:      blend_mode
		enable_mid_attn: enable_mid_attn
	}
}

// spatial_factor returns the spatial downsampling/upsampling factor of the VAE.
pub fn (v &Qwen21Vae) spatial_factor() int {
	return v.cfg.scale_factor_spatial
}

// normalize_latents_f32 applies per-channel (z - mean) / std affine normalization.
pub fn (v &Qwen21Vae) normalize_latents_f32(latent []f32, lw int, lh int) ![]f32 {
	c := v.cfg.z_dim
	hw := lw * lh
	if lw <= 0 || lh <= 0 || latent.len != c * hw {
		return error('normalize_latents_f32 shape mismatch: got ${latent.len}, expected ${c * hw}')
	}
	cpu_arch_te.assert_all_finite_f32(latent, 'normalize_latents_input')!
	mut out := []f32{len: latent.len}
	for ch := 0; ch < c; ch++ {
		m := v.cfg.latents_mean[ch]
		inv_s := f32(1.0 / f64(v.cfg.latents_std[ch]))
		off := ch * hw
		for i := 0; i < hw; i++ {
			out[off + i] = (latent[off + i] - m) * inv_s
		}
	}
	cpu_arch_te.assert_all_finite_f32(out, 'normalize_latents_output')!
	return out
}

// denormalize_latents_f32 applies per-channel z * std + mean affine inversion.
pub fn (v &Qwen21Vae) denormalize_latents_f32(latent []f32, lw int, lh int) ![]f32 {
	c := v.cfg.z_dim
	hw := lw * lh
	if lw <= 0 || lh <= 0 || latent.len != c * hw {
		return error('denormalize_latents_f32 shape mismatch: got ${latent.len}, expected ${c * hw}')
	}
	cpu_arch_te.assert_all_finite_f32(latent, 'denormalize_latents_input')!
	mut out := []f32{len: latent.len}
	for ch := 0; ch < c; ch++ {
		m := v.cfg.latents_mean[ch]
		s := v.cfg.latents_std[ch]
		off := ch * hw
		for i := 0; i < hw; i++ {
			out[off + i] = latent[off + i] * s + m
		}
	}
	cpu_arch_te.assert_all_finite_f32(out, 'denormalize_latents_output')!
	return out
}

fn vae_channel_rmsnorm(x []f32, gamma []f32, c int, h int, w int, eps f64) []f32 {
	hw := h * w
	mut out := []f32{len: c * hw}
	for p := 0; p < hw; p++ {
		mut sum_sq := f64(0.0)
		for ch := 0; ch < c; ch++ {
			v := f64(x[ch * hw + p])
			sum_sq += v * v
		}
		inv_rms := 1.0 / math.sqrt(sum_sq / f64(c) + eps)
		for ch := 0; ch < c; ch++ {
			idx := ch * hw + p
			out[idx] = f32(f64(x[idx]) * inv_rms * f64(gamma[ch]))
		}
	}
	return out
}

fn vae_silu_slice(x []f32) []f32 {
	mut out := []f32{len: x.len}
	for i, val in x {
		out[i] = f32(cpu_arch_te.qwen_silu_f64(f64(val)))
	}
	return out
}

fn vae_conv2d_nchw(x []f32, conv &QwenVaeConv2d, h int, w int) []f32 {
	pad_h := conv.kh / 2
	pad_w := conv.kw / 2
	hw := h * w
	mut out := []f32{len: conv.c_out * hw}
	for oc := 0; oc < conv.c_out; oc++ {
		b := if conv.bias.len > 0 { conv.bias[oc] } else { f32(0.0) }
		for y := 0; y < h; y++ {
			for xi := 0; xi < w; xi++ {
				mut acc := f64(b)
				for ic := 0; ic < conv.c_in; ic++ {
					w_ic := ((oc * conv.c_in) + ic) * conv.kh * conv.kw
					x_ic := ic * hw
					for ky := 0; ky < conv.kh; ky++ {
						iy := y + ky - pad_h
						if iy < 0 || iy >= h {
							continue
						}
						for kx := 0; kx < conv.kw; kx++ {
							ix := xi + kx - pad_w
							if ix < 0 || ix >= w {
								continue
							}
							acc += f64(x[x_ic + iy * w + ix]) * f64(conv.weight[w_ic + ky * conv.kw + kx])
						}
					}
				}
				out[oc * hw + y * w + xi] = f32(acc)
			}
		}
	}
	return out
}

fn vae_run_resblock(x []f32, blk &QwenVaeResBlock, h int, w int, eps f64) []f32 {
	c_in := blk.conv1.c_in
	c_out := blk.conv1.c_out
	n1 := vae_channel_rmsnorm(x, blk.norm1_gamma, c_in, h, w, eps)
	a1 := vae_silu_slice(n1)
	c1 := vae_conv2d_nchw(a1, &blk.conv1, h, w)
	n2 := vae_channel_rmsnorm(c1, blk.norm2_gamma, c_out, h, w, eps)
	a2 := vae_silu_slice(n2)
	c2 := vae_conv2d_nchw(a2, &blk.conv2, h, w)
	skip := if blk.has_short { vae_conv2d_nchw(x, &blk.shortcut, h, w) } else { x }
	mut out := []f32{len: c2.len}
	for i := 0; i < out.len; i++ {
		out[i] = skip[i] + c2[i]
	}
	if blk.has_time {
		tc := vae_conv2d_nchw(out, &blk.time_conv, h, w)
		for i := 0; i < out.len; i++ {
			out[i] += tc[i]
		}
	}
	return out
}

fn vae_run_mid_attn(x []f32, attn &QwenVaeMidAttn, h int, w int, eps f64) []f32 {
	c := attn.to_q.c_in
	hw := h * w
	n := vae_channel_rmsnorm(x, attn.norm_gamma, c, h, w, eps)
	q := vae_conv2d_nchw(n, &attn.to_q, h, w)
	k := vae_conv2d_nchw(n, &attn.to_k, h, w)
	v := vae_conv2d_nchw(n, &attn.to_v, h, w)
	scale := 1.0 / math.sqrt(f64(c))
	mut attn_out := []f32{len: c * hw}
	mut scores := []f64{len: hw}
	for qi := 0; qi < hw; qi++ {
		mut ms := -1e300
		for ki := 0; ki < hw; ki++ {
			mut dot := 0.0
			for ch := 0; ch < c; ch++ {
				dot += f64(q[ch * hw + qi]) * f64(k[ch * hw + ki])
			}
			sc := dot * scale
			scores[ki] = sc
			if sc > ms {
				ms = sc
			}
		}
		mut den := 0.0
		for ki := 0; ki < hw; ki++ {
			e := math.exp(scores[ki] - ms)
			scores[ki] = e
			den += e
		}
		for ch := 0; ch < c; ch++ {
			mut acc := 0.0
			for ki := 0; ki < hw; ki++ {
				acc += (scores[ki] / den) * f64(v[ch * hw + ki])
			}
			attn_out[ch * hw + qi] = f32(acc)
		}
	}
	proj := vae_conv2d_nchw(attn_out, &attn.to_out, h, w)
	mut out := []f32{len: x.len}
	for i := 0; i < x.len; i++ {
		out[i] = x[i] + proj[i]
	}
	return out
}

fn vae_avg_downsample(x []f32, c int, h int, w int, factor int) ([]f32, int, int) {
	if factor <= 1 {
		return x, h, w
	}
	lh := h / factor
	lw := w / factor
	hw := h * w
	lhw := lh * lw
	inv := f32(1.0 / f64(factor * factor))
	mut out := []f32{len: c * lhw}
	for ch := 0; ch < c; ch++ {
		for ly := 0; ly < lh; ly++ {
			for lx := 0; lx < lw; lx++ {
				mut acc := f32(0.0)
				for dy := 0; dy < factor; dy++ {
					for dx := 0; dx < factor; dx++ {
						acc += x[ch * hw + (ly * factor + dy) * w + (lx * factor + dx)]
					}
				}
				out[ch * lhw + ly * lw + lx] = acc * inv
			}
		}
	}
	return out, lh, lw
}

fn vae_nearest_upsample(x []f32, c int, lh int, lw int, factor int) ([]f32, int, int) {
	if factor <= 1 {
		return x, lh, lw
	}
	h := lh * factor
	w := lw * factor
	hw := h * w
	lhw := lh * lw
	mut out := []f32{len: c * hw}
	for ch := 0; ch < c; ch++ {
		for y := 0; y < h; y++ {
			ly := y / factor
			for xi := 0; xi < w; xi++ {
				lx := xi / factor
				out[ch * hw + y * w + xi] = x[ch * lhw + ly * lw + lx]
			}
		}
	}
	return out, h, w
}

fn vae_conv2d_strided_asym_pad(x []f32, conv &QwenVaeConv2d, h int, w int) ([]f32, int, int) {
	// Matches GPU qvae_run_downsample_asym_pad_into: ZeroPad2d((0,1,0,1)) + stride=2, pad=0.
	ph := h + 1
	pw := w + 1
	h_out := (ph - conv.kh) / 2 + 1
	w_out := (pw - conv.kw) / 2 + 1
	hw_in := h * w
	hw_out := h_out * w_out
	mut out := []f32{len: conv.c_out * hw_out}
	for oc := 0; oc < conv.c_out; oc++ {
		bias := if oc < conv.bias.len { f64(conv.bias[oc]) } else { 0.0 }
		w_oc := oc * conv.c_in * conv.kh * conv.kw
		for y := 0; y < h_out; y++ {
			for xi := 0; xi < w_out; xi++ {
				mut acc := bias
				for ic := 0; ic < conv.c_in; ic++ {
					w_ic := w_oc + ic * conv.kh * conv.kw
					x_ic := ic * hw_in
					for ky := 0; ky < conv.kh; ky++ {
						iy := y * 2 + ky
						if iy < 0 || iy >= h {
							continue
						}
						for kx := 0; kx < conv.kw; kx++ {
							ix := xi * 2 + kx
							if ix < 0 || ix >= w {
								continue
							}
							acc += f64(x[x_ic + iy * w + ix]) * f64(conv.weight[w_ic + ky * conv.kw + kx])
						}
					}
				}
				out[oc * hw_out + y * w_out + xi] = f32(acc)
			}
		}
	}
	return out, h_out, w_out
}

pub fn qwen_vae_stage_factor_t(cfg &QwenVaeConfig, stage_idx int, is_decoder bool) !int {
	if stage_idx < 0 || stage_idx >= cfg.temperal_downsample.len {
		return error('qwen21 vae stage_idx=${stage_idx} out of bounds for temperal_downsample.len=${cfg.temperal_downsample.len}')
	}
	idx := if is_decoder { cfg.temperal_downsample.len - 1 - stage_idx } else { stage_idx }
	return if cfg.temperal_downsample[idx] { 2 } else { 1 }
}

// vae_qwen21_dup_up_3d_add adds T=1 (first_chunk=True) DupUp3D(x_copy) into out.
fn vae_qwen21_dup_up_3d_add(mut out []f32, x_copy []f32, in_c int, out_c int, h_in int, w_in int, factor_t int, factor_s int) ! {
	if in_c <= 0 || out_c <= 0 || h_in <= 0 || w_in <= 0 || factor_t <= 0 || factor_s <= 0 {
		return error('DupUp3D invalid dims/factors')
	}
	factor := factor_t * factor_s * factor_s
	num := out_c * factor
	if num % in_c != 0 {
		return error('DupUp3D non-divisible ratio: out_c(${out_c})*factor(${factor}) % in_c(${in_c}) != 0')
	}
	repeats := num / in_c
	h_out := h_in * factor_s
	w_out := w_in * factor_s
	if x_copy.len != in_c * h_in * w_in || out.len != out_c * h_out * w_out {
		return error('DupUp3D buffer len mismatch')
	}
	hw_in := h_in * w_in
	hw_out := h_out * w_out
	t_sub := factor_t - 1
	for oc := 0; oc < out_c; oc++ {
		for yo := 0; yo < h_out; yo++ {
			yi := yo / factor_s
			dy := yo % factor_s
			for xo := 0; xo < w_out; xo++ {
				xi := xo / factor_s
				dx := xo % factor_s
				rep_c := (((oc * factor_t + t_sub) * factor_s + dy) * factor_s + dx)
				ic := rep_c / repeats
				out[oc * hw_out + yo * w_out + xo] += x_copy[ic * hw_in + yi * w_in + xi]
			}
		}
	}
}

// vae_qwen21_avg_down_3d_add adds T=1 AvgDown3D(x_copy) into out.
fn vae_qwen21_avg_down_3d_add(mut out []f32, x_copy []f32, in_c int, out_c int, h_in int, w_in int, factor_t int, factor_s int) ! {
	if in_c <= 0 || out_c <= 0 || h_in <= 0 || w_in <= 0 || factor_t <= 0 || factor_s <= 0 {
		return error('AvgDown3D invalid dims/factors')
	}
	if h_in % factor_s != 0 || w_in % factor_s != 0 {
		return error('AvgDown3D spatial dims ${h_in}x${w_in} not divisible by factor_s=${factor_s}')
	}
	factor := factor_t * factor_s * factor_s
	num := in_c * factor
	if num % out_c != 0 {
		return error('AvgDown3D non-divisible ratio: in_c(${in_c})*factor(${factor}) % out_c(${out_c}) != 0')
	}
	group_size := num / out_c
	h_out := h_in / factor_s
	w_out := w_in / factor_s
	if x_copy.len != in_c * h_in * w_in || out.len != out_c * h_out * w_out {
		return error('AvgDown3D buffer len mismatch')
	}
	hw_in := h_in * w_in
	hw_out := h_out * w_out
	t_keep := factor_t - 1
	inv_g := f64(1.0) / f64(group_size)
	for oc := 0; oc < out_c; oc++ {
		flat_base := oc * group_size
		for yo := 0; yo < h_out; yo++ {
			for xo := 0; xo < w_out; xo++ {
				mut acc := f64(0.0)
				for g := 0; g < group_size; g++ {
					flat := flat_base + g
					dx := flat % factor_s
					q1 := flat / factor_s
					dy := q1 % factor_s
					q2 := q1 / factor_s
					t_sub := q2 % factor_t
					if t_sub != t_keep {
						continue
					}
					ic := q2 / factor_t
					acc += f64(x_copy[ic * hw_in + (yo * factor_s + dy) * w_in + (xo * factor_s + dx)])
				}
				out[oc * hw_out + yo * w_out + xo] += f32(acc * inv_g)
			}
		}
	}
}

fn vae_encode_nchw_single(v &Qwen21Vae, nchw []f32, h int, w int) !([]f32, int, int) {
	mut cur := vae_conv2d_nchw(nchw, &v.weights.enc_conv_in, h, w)
	mut cur_c := v.weights.enc_conv_in.c_out
	mut lh := h
	mut lw := w
	if v.weights.enc_down_stages.len > 0 {
		mut x_copy := []f32{}
		for si, st in v.weights.enc_down_stages {
			use_res := v.cfg.is_residual && st.has_resample
			stage_in_c := cur_c
			stage_in_h := lh
			stage_in_w := lw
			if use_res {
				if x_copy.len < cur.len {
					x_copy = []f32{len: cur.len}
				}
				copy(mut x_copy[..cur.len], cur)
			}
			for blk in st.resnets {
				cur = vae_run_resblock(cur, &blk, lh, lw, v.cfg.eps)
				cur_c = blk.conv2.c_out
			}
			if st.has_resample {
				cur, lh, lw = vae_conv2d_strided_asym_pad(cur, &st.resample_conv, lh, lw)
				cur_c = st.resample_conv.c_out
			}
			if use_res {
				ft := qwen_vae_stage_factor_t(&v.cfg, si, false)!
				vae_qwen21_avg_down_3d_add(mut cur, x_copy[..stage_in_c * stage_in_h * stage_in_w], stage_in_c, cur_c, stage_in_h,
					stage_in_w, ft, 2)!
			}
		}
		exp_lh := h / v.cfg.scale_factor_spatial
		exp_lw := w / v.cfg.scale_factor_spatial
		if lh != exp_lh || lw != exp_lw {
			return error('vae encode staged spatial dims ${lh}x${lw} != expected ${exp_lh}x${exp_lw}')
		}
		if v.enable_mid_attn {
			cur = vae_run_mid_attn(cur, &v.weights.enc_mid_attn, lh, lw, v.cfg.eps)
		}
	} else {
		for blk in v.weights.enc_blocks {
			cur = vae_run_resblock(cur, &blk, h, w, v.cfg.eps)
		}
		ds, dlh, dlw := vae_avg_downsample(cur, v.cfg.base_dim, h, w, v.cfg.scale_factor_spatial)
		lh = dlh
		lw = dlw
		cur_c = v.cfg.base_dim
		cur = if v.enable_mid_attn {
			vae_run_mid_attn(ds, &v.weights.enc_mid_attn, lh, lw, v.cfg.eps)
		} else {
			ds
		}
	}
	cur = vae_channel_rmsnorm(cur, v.weights.enc_norm_out, cur_c, lh, lw, v.cfg.eps)
	cur = vae_silu_slice(cur)
	cur = vae_conv2d_nchw(cur, &v.weights.enc_conv_out, lh, lw)
	moments := vae_conv2d_nchw(cur, &v.weights.quant_conv, lh, lw)
	// First z_dim channels represent posterior mean.
	z_len := v.cfg.z_dim * lh * lw
	mean := moments[..z_len].clone()
	normed := v.normalize_latents_f32(mean, lw, lh)!
	return normed, lw, lh
}

pub fn vae_decode_nchw_single(v &Qwen21Vae, latent []f32, lw int, lh int) !([]f32, int, int) {
	denorm := v.denormalize_latents_f32(latent, lw, lh)!
	z := vae_conv2d_nchw(denorm, &v.weights.post_quant_conv, lh, lw)
	mut cur := vae_conv2d_nchw(z, &v.weights.dec_conv_in, lh, lw)
	mut cur_c := v.weights.dec_conv_in.c_out
	mut h := lh
	mut w := lw
	if v.enable_mid_attn {
		cur = vae_run_mid_attn(cur, &v.weights.dec_mid_attn, h, w, v.cfg.eps)
	}
	if v.weights.dec_up_stages.len > 0 {
		mut max_x_len := cur.len
		mut sim_c := cur_c
		mut sim_h := h
		mut sim_w := w
		for st in v.weights.dec_up_stages {
			if sim_c * sim_h * sim_w > max_x_len {
				max_x_len = sim_c * sim_h * sim_w
			}
			for blk in st.resnets {
				sim_c = blk.conv2.c_out
			}
			if st.has_resample {
				sim_h *= 2
				sim_w *= 2
				sim_c = st.resample_conv.c_out
			}
		}
		mut x_copy := []f32{len: max_x_len}
		for si, st in v.weights.dec_up_stages {
			use_res := v.cfg.is_residual && st.has_resample
			stage_in_c := cur_c
			stage_in_h := h
			stage_in_w := w
			if use_res {
				copy(mut x_copy[..cur.len], cur)
			}
			for blk in st.resnets {
				cur = vae_run_resblock(cur, &blk, h, w, v.cfg.eps)
				cur_c = blk.conv2.c_out
			}
			if st.has_resample {
				up, uh, uw := vae_nearest_upsample(cur, cur_c, h, w, 2)
				h = uh
				w = uw
				cur = vae_conv2d_nchw(up, &st.resample_conv, h, w)
				cur_c = st.resample_conv.c_out
			}
			if use_res {
				ft := qwen_vae_stage_factor_t(&v.cfg, si, true)!
				vae_qwen21_dup_up_3d_add(mut cur, x_copy[..stage_in_c * stage_in_h * stage_in_w], stage_in_c, cur_c, stage_in_h,
					stage_in_w, ft, 2)!
			}
		}
		exp_h := lh * v.cfg.scale_factor_spatial
		exp_w := lw * v.cfg.scale_factor_spatial
		if h != exp_h || w != exp_w {
			return error('vae decode staged spatial dims ${h}x${w} != expected ${exp_h}x${exp_w}')
		}
	} else {
		up, uh, uw := vae_nearest_upsample(cur, v.cfg.decoder_base_dim, lh, lw,
			v.cfg.scale_factor_spatial)
		h = uh
		w = uw
		cur_c = v.cfg.decoder_base_dim
		cur = up.clone()
		for blk in v.weights.dec_blocks {
			cur = vae_run_resblock(cur, &blk, h, w, v.cfg.eps)
		}
	}
	cur = vae_channel_rmsnorm(cur, v.weights.dec_norm_out, cur_c, h, w, v.cfg.eps)
	cur = vae_silu_slice(cur)
	out := vae_conv2d_nchw(cur, &v.weights.dec_conv_out, h, w)
	cpu_arch_te.assert_all_finite_f32(out, 'vae_decode_nchw_single')!
	return out, w, h
}

pub fn tile_axis_starts_checked(total int, tile int, overlap int) ![]int {
	if tile <= 0 || overlap < 0 || overlap >= tile {
		return error('tile_axis_starts: invalid tile=${tile} overlap=${overlap} (require tile > 0 and 0 <= overlap < tile)')
	}
	if total <= tile {
		return [0]
	}
	stride := tile - overlap
	mut starts := []int{}
	mut pos := 0
	for {
		if pos + tile >= total {
			starts << total - tile
			break
		}
		starts << pos
		pos += stride
	}
	return starts
}

pub fn tile_axis_starts(total int, tile int, overlap int) []int {
	if tile <= 0 {
		return [0]
	}
	return tile_axis_starts_checked(total, tile, overlap) or { panic(err.msg()) }
}

pub fn tile_overlaps_for_index(idx int, starts []int, tile_len int) (int, int) {
	ov_left := if idx > 0 {
		ov := starts[idx - 1] + tile_len - starts[idx]
		if ov > 0 {
			ov
		} else {
			0
		}
	} else {
		0
	}
	ov_right := if idx + 1 < starts.len {
		ov := starts[idx] + tile_len - starts[idx + 1]
		if ov > 0 {
			ov
		} else {
			0
		}
	} else {
		0
	}
	return ov_left, ov_right
}

pub fn blend_weight_1d(i int, len int, ov_left int, ov_right int, mode TileBlendMode) f32 {
	mut w := f64(1.0)
	if ov_left > 0 && i < ov_left {
		t := (f64(i) + 0.5) / f64(ov_left)
		w_l := if mode == .cosine { 0.5 - 0.5 * math.cos(math.pi * t) } else { t }
		if w_l < w {
			w = w_l
		}
	}
	if ov_right > 0 && i >= len - ov_right {
		t := (f64(len - 1 - i) + 0.5) / f64(ov_right)
		w_r := if mode == .cosine { 0.5 - 0.5 * math.cos(math.pi * t) } else { t }
		if w_r < w {
			w = w_r
		}
	}
	return f32(w)
}

pub fn crop_nchw(src []f32, c int, h int, w int, y0 int, x0 int, th int, tw int) []f32 {
	mut out := []f32{len: c * th * tw}
	for ch := 0; ch < c; ch++ {
		for y := 0; y < th; y++ {
			for xi := 0; xi < tw; xi++ {
				out[ch * th * tw + y * tw + xi] = src[ch * h * w + (y0 + y) * w + (x0 + xi)]
			}
		}
	}
	return out
}

fn encode_nchw_tiled(v &Qwen21Vae, nchw []f32, h int, w int, tile_px int, overlap_px int) !([]f32, int, int) {
	sf := v.cfg.scale_factor_spatial
	if tile_px <= 0 {
		return vae_encode_nchw_single(v, nchw, h, w)
	}
	if overlap_px < 0 || overlap_px >= tile_px {
		return error('vae encode: invalid tile_size=${tile_px} overlap=${overlap_px} (require 0 <= overlap < tile_size)')
	}
	if w <= tile_px && h <= tile_px {
		return vae_encode_nchw_single(v, nchw, h, w)
	}
	if tile_px % sf != 0 || overlap_px % sf != 0 {
		return error('vae encode tile_size (${tile_px}) and overlap (${overlap_px}) must be divisible by spatial_factor (${sf})')
	}
	tw := if tile_px < w { tile_px } else { w }
	th := if tile_px < h { tile_px } else { h }
	xs := if w <= tw { [0] } else { tile_axis_starts_checked(w, tw, overlap_px)! }
	ys := if h <= th { [0] } else { tile_axis_starts_checked(h, th, overlap_px)! }
	lw := w / sf
	lh := h / sf
	c := v.cfg.z_dim
	mut acc := []f32{len: c * lh * lw}
	mut wsum := []f32{len: lh * lw}
	for yi, y0 in ys {
		ov_top_px, ov_bot_px := tile_overlaps_for_index(yi, ys, th)
		ov_top := ov_top_px / sf
		ov_bot := ov_bot_px / sf
		for xi, x0 in xs {
			ov_left_px, ov_right_px := tile_overlaps_for_index(xi, xs, tw)
			ov_left := ov_left_px / sf
			ov_right := ov_right_px / sf
			patch := crop_nchw(nchw, v.cfg.in_channels, h, w, y0, x0, th, tw)
			z_tile, ltw, lth := vae_encode_nchw_single(v, patch, th, tw)!
			ly0 := y0 / sf
			lx0 := x0 / sf
			for ly := 0; ly < lth; ly++ {
				wy := blend_weight_1d(ly, lth, ov_top, ov_bot, v.blend_mode)
				for lx := 0; lx < ltw; lx++ {
					wx := blend_weight_1d(lx, ltw, ov_left, ov_right, v.blend_mode)
					wt := wy * wx
					g_idx := (ly0 + ly) * lw + (lx0 + lx)
					wsum[g_idx] += wt
					for ch := 0; ch < c; ch++ {
						acc[ch * lh * lw + g_idx] += wt * z_tile[ch * lth * ltw + ly * ltw + lx]
					}
				}
			}
		}
	}
	for p := 0; p < lh * lw; p++ {
		if wsum[p] <= 0.0 {
			return error('vae tiled encode uncovered latent pixel at ${p}')
		}
		inv := f32(1.0 / f64(wsum[p]))
		for ch := 0; ch < c; ch++ {
			acc[ch * lh * lw + p] *= inv
		}
	}
	cpu_arch_te.assert_all_finite_f32(acc, 'vae_encode_tiled')!
	return acc, lw, lh
}

fn decode_nchw_tiled(v &Qwen21Vae, latent []f32, lw int, lh int, tile_lat int, overlap_lat int) !([]f32, int, int) {
	sf := v.cfg.scale_factor_spatial
	if tile_lat <= 0 {
		return vae_decode_nchw_single(v, latent, lw, lh)
	}
	if overlap_lat < 0 || overlap_lat >= tile_lat {
		return error('vae decode: invalid tile_lat=${tile_lat} overlap_lat=${overlap_lat} (require 0 <= overlap_lat < tile_lat)')
	}
	if lw <= tile_lat && lh <= tile_lat {
		return vae_decode_nchw_single(v, latent, lw, lh)
	}
	ltw := if tile_lat < lw { tile_lat } else { lw }
	lth := if tile_lat < lh { tile_lat } else { lh }
	xs := if lw <= ltw { [0] } else { tile_axis_starts_checked(lw, ltw, overlap_lat)! }
	ys := if lh <= lth { [0] } else { tile_axis_starts_checked(lh, lth, overlap_lat)! }
	w := lw * sf
	h := lh * sf
	c := v.cfg.out_channels
	mut acc := []f32{len: c * h * w}
	mut wsum := []f32{len: h * w}
	for yi, ly0 in ys {
		ov_top_l, ov_bot_l := tile_overlaps_for_index(yi, ys, lth)
		ov_top := ov_top_l * sf
		ov_bot := ov_bot_l * sf
		for xi, lx0 in xs {
			ov_left_l, ov_right_l := tile_overlaps_for_index(xi, xs, ltw)
			ov_left := ov_left_l * sf
			ov_right := ov_right_l * sf
			z_patch := crop_nchw(latent, v.cfg.z_dim, lh, lw, ly0, lx0, lth, ltw)
			px_tile, ptw, pth := vae_decode_nchw_single(v, z_patch, ltw, lth)!
			y0 := ly0 * sf
			x0 := lx0 * sf
			for y := 0; y < pth; y++ {
				wy := blend_weight_1d(y, pth, ov_top, ov_bot, v.blend_mode)
				for xi2 := 0; xi2 < ptw; xi2++ {
					wx := blend_weight_1d(xi2, ptw, ov_left, ov_right, v.blend_mode)
					wt := wy * wx
					g_idx := (y0 + y) * w + (x0 + xi2)
					wsum[g_idx] += wt
					for ch := 0; ch < c; ch++ {
						acc[ch * h * w + g_idx] += wt * px_tile[ch * pth * ptw + y * ptw + xi2]
					}
				}
			}
		}
	}
	for p := 0; p < h * w; p++ {
		if wsum[p] <= 0.0 {
			return error('vae tiled decode uncovered pixel at ${p}')
		}
		inv := f32(1.0 / f64(wsum[p]))
		for ch := 0; ch < c; ch++ {
			acc[ch * h * w + p] *= inv
		}
	}
	cpu_arch_te.assert_all_finite_f32(acc, 'vae_decode_tiled')!
	return acc, w, h
}

pub fn pixels_u8_to_nchw_f32(pixels []u8, width int, height int, src_ch int, dst_ch int) ![]f32 {
	if width <= 0 || height <= 0 {
		return error('invalid image dims ${width}x${height}')
	}
	if pixels.len != width * height * src_ch {
		return error('pixel buffer length mismatch: got ${pixels.len}, expected ${width * height * src_ch}')
	}
	hw := width * height
	mut nchw := []f32{len: dst_ch * hw}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			p := y * width + x
			src_off := p * src_ch
			for ch := 0; ch < dst_ch; ch++ {
				val := if ch < src_ch {
					f32(pixels[src_off + ch]) / f32(127.5) - f32(1.0)
				} else {
					f32(1.0)
				}
				nchw[ch * hw + p] = val
			}
		}
	}
	return nchw
}

fn nchw_f32_to_pixels_u8(nchw []f32, width int, height int, src_ch int, out_ch int) ![]u8 {
	cpu_arch_te.assert_all_finite_f32(nchw, 'vae_pixels_out')!
	hw := width * height
	mut out := []u8{len: hw * out_ch}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			p := y * width + x
			dst_off := p * out_ch
			for ch := 0; ch < out_ch; ch++ {
				val := if ch < src_ch {
					nchw[ch * hw + p]
				} else {
					f32(1.0)
				}
				scaled := (val + f32(1.0)) * f32(127.5)
				clamped := if scaled < 0.0 {
					f32(0.0)
				} else if scaled > 255.0 {
					f32(255.0)
				} else {
					scaled
				}
				out[dst_off + ch] = u8(math.round(f64(clamped)))
			}
		}
	}
	return out
}

// encode satisfies DiffusionVae, encoding HxWxC u8 pixels (RGB or RGBA) into
// normalized NCHW FP32 latents with optional tiled overlap blending.
pub fn (v &Qwen21Vae) encode(pixels []u8, width int, height int, channels int) !([]f32, int, int) {
	sf := v.cfg.scale_factor_spatial
	if width <= 0 || height <= 0 || width % sf != 0 || height % sf != 0 {
		return error('vae encode dims ${width}x${height} must be positive and divisible by ${sf}')
	}
	if channels != 3 && channels != 4 {
		return error('vae encode channels must be 3 or 4, got ${channels}')
	}
	nchw := pixels_u8_to_nchw_f32(pixels, width, height, channels, v.cfg.in_channels)!
	return encode_nchw_tiled(v, nchw, height, width, v.tile_size, v.tile_overlap)
}

// decode satisfies DiffusionVae, decoding normalized NCHW FP32 latents into
// HxWxC u8 pixels preserving native 4-channel RGBA when output_channels==4.
pub fn (v &Qwen21Vae) decode(latent []f32, latent_w int, latent_h int, output_channels int) ![]u8 {
	if latent_w <= 0 || latent_h <= 0 {
		return error('vae decode latent dims must be positive: ${latent_w}x${latent_h}')
	}
	if output_channels != 3 && output_channels != 4 {
		return error('vae decode output_channels must be 3 or 4, got ${output_channels}')
	}
	if latent.len != v.cfg.z_dim * latent_w * latent_h {
		return error('vae decode latent len mismatch: got ${latent.len}, expected ${v.cfg.z_dim * latent_w * latent_h}')
	}
	cpu_arch_te.assert_all_finite_f32(latent, 'vae_decode_input_latent')!
	if v.tile_overlap < 0 {
		return error('vae decode: negative tile_overlap=${v.tile_overlap}')
	}
	sf := v.cfg.scale_factor_spatial
	tile_lat := if v.tile_size > 0 { v.tile_size / sf } else { 0 }
	ov_lat := v.tile_overlap / sf
	nchw, w, h := decode_nchw_tiled(v, latent, latent_w, latent_h, tile_lat, ov_lat)!
	return nchw_f32_to_pixels_u8(nchw, w, h, v.cfg.out_channels, output_channels)
}
