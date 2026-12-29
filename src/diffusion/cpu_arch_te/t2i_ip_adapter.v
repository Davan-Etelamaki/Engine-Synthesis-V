module cpu_arch_te

import math
import diffusion.core
import diffusion.preproc

// SpatialHintAct selects the activation inside spatial hint adapter residual blocks.
pub enum SpatialHintAct {
	relu
	silu
	gelu_tanh
}

// SpatialHintConfig configures a multi-scale pixel-unshuffle spatial hint adapter
// (ref: https://arxiv.org/abs/2302.08453).
pub struct SpatialHintConfig {
pub:
	in_channels       int   = 3
	downscale_factor  int   = 8
	channels          []int = [320, 640, 1280, 1280]
	nums_rb           int   = 2
	ksize             int   = 3
	sk                bool  = true
	light_mode        bool
	activation        SpatialHintAct = .relu
	downsample_stages []bool
}

// SpatialHintResBlock holds weights for one residual block inside a spatial hint stage.
pub struct SpatialHintResBlock {
pub:
	in_ch       int
	out_ch      int
	mid_ch      int
	ksize       int
	has_in_conv bool
	in_conv_k   int = 1
	in_conv_w   []f32
	in_conv_b   []f32
	has_sk_conv bool
	sk_conv_w   []f32
	sk_conv_b   []f32
	block1_w    []f32
	block1_b    []f32
	block2_w    []f32
	block2_b    []f32
	has_block3  bool
	block3_w    []f32
	block3_b    []f32
}

// SpatialHintStage holds one resolution scale of a spatial hint adapter.
pub struct SpatialHintStage {
pub:
	downsample_before bool
	in_ch             int
	out_ch            int
	resnets           []SpatialHintResBlock
}

// SpatialHintAdapter stores validated weights for a multi-scale spatial hint adapter.
pub struct SpatialHintAdapter {
pub:
	config    SpatialHintConfig
	conv_in_w []f32
	conv_in_b []f32
	stages    []SpatialHintStage
}

// SpatialHintFeatureMap holds one NCHW FP32 feature map emitted by a spatial hint stage.
pub struct SpatialHintFeatureMap {
pub:
	data     []f32
	batch    int
	channels int
	height   int
	width    int
}

// VisualProjKind selects the visual token projection head used by VisualConditionAdapter.
pub enum VisualProjKind {
	linear
	perceiver_resampler
}

// VisualEncoderConfig configures a patch-embedding ViT vision encoder.
pub struct VisualEncoderConfig {
pub:
	image_size  int  = 224
	patch_size  int  = 14
	in_channels int  = 3
	embed_dim   int  = 1024
	num_layers  int  = 24
	num_heads   int  = 16
	mlp_dim     int  = 4096
	eps         f32  = 1e-5
	quick_gelu  bool = true
}

// VisualEncoderLayerWeights holds weights for one ViT transformer block.
pub struct VisualEncoderLayerWeights {
pub:
	ln1_w []f32
	ln1_b []f32
	q_w   []f32
	q_b   []f32
	k_w   []f32
	k_b   []f32
	v_w   []f32
	v_b   []f32
	o_w   []f32
	o_b   []f32
	ln2_w []f32
	ln2_b []f32
	fc1_w []f32
	fc1_b []f32
	fc2_w []f32
	fc2_b []f32
}

// VisualEncoderWeights stores full weights for a ViT visual backbone.
pub struct VisualEncoderWeights {
pub:
	config    VisualEncoderConfig
	cls_token []f32
	patch_w   []f32
	patch_b   []f32
	pos_embed []f32
	pre_ln_w  []f32
	pre_ln_b  []f32
	layers    []VisualEncoderLayerWeights
	post_ln_w []f32
	post_ln_b []f32
}

// VisualProjConfig configures a decoupled visual condition adapter head
// (ref: https://arxiv.org/abs/2308.06721).
pub struct VisualProjConfig {
pub:
	kind           VisualProjKind = .linear
	clip_dim       int            = 1024
	cross_attn_dim int            = 768
	num_tokens     int            = 4
	dim            int            = 1024
	depth          int            = 4
	num_heads      int            = 12
	ff_mult        int            = 4
	eps            f32            = 1e-5
}

// ResamplerLayerWeights holds weights for one latent cross-attention + FFN resampler layer.
pub struct ResamplerLayerWeights {
pub:
	norm1_w   []f32
	norm1_b   []f32
	norm2_w   []f32
	norm2_b   []f32
	to_q_w    []f32
	to_kv_w   []f32
	to_out_w  []f32
	ff_norm_w []f32
	ff_norm_b []f32
	ff_fc1_w  []f32
	ff_fc2_w  []f32
}

// VisualCrossAttnKvLayer stores decoupled image K/V projection weights for one cross-attn layer.
pub struct VisualCrossAttnKvLayer {
pub:
	layer_key string
	to_k_w    []f32
	to_v_w    []f32
}

// VisualConditionAdapter stores a validated visual projection head and decoupled K/V layers.
pub struct VisualConditionAdapter {
pub:
	proj_config      VisualProjConfig
	proj_w           []f32
	proj_b           []f32
	proj_norm_w      []f32
	proj_norm_b      []f32
	latents          []f32
	proj_in_w        []f32
	proj_in_b        []f32
	resampler_layers []ResamplerLayerWeights
	proj_out_w       []f32
	proj_out_b       []f32
	norm_out_w       []f32
	norm_out_b       []f32
	kv_layers        []VisualCrossAttnKvLayer
}

// ControlHintConvLayer holds one convolutional layer from a Control-LoRA hint encoder.
pub struct ControlHintConvLayer {
pub:
	key    string
	weight []f32
	bias   []f32
	c_in   int
	c_out  int
	kh     int
	kw     int
	stride int
	pad    int
}

// ControlRankAdapter holds a hint encoder plus low-rank delta adapters for control blocks.
pub struct ControlRankAdapter {
pub:
	kind        core.ControlNetKind = .control_lora
	hint_layers []ControlHintConvLayer
	lora_layers map[string]core.RuntimeLoraLayer
	pairs       []core.LoraPair
	metadata    map[string]string
}

// ---- Shared validation and numeric primitives ----

fn adapter_shapes_equal(a []i64, b []i64) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn adapter_try_load_exact_tensor(hdr &core.SafetensorsHeader, keys []string, expected_shape []i64, label string) !([]f32, bool) {
	for k in keys {
		if k in hdr.tensors {
			vals, shape := core.read_safetensors_tensor_f32(hdr, k)!
			if !adapter_shapes_equal(shape, expected_shape) {
				return error('${label}: tensor ${k} shape mismatch: got ${shape}, expected ${expected_shape}')
			}
			core.lora_assert_all_finite(vals, '${label}(${k})')!
			return vals, true
		}
	}
	return []f32{}, false
}

fn adapter_load_exact_tensor(hdr &core.SafetensorsHeader, keys []string, expected_shape []i64, label string) ![]f32 {
	vals, ok := adapter_try_load_exact_tensor(hdr, keys, expected_shape, label)!
	if !ok {
		return error('${label}: missing required tensor (tried ${keys}) in ${hdr.path}')
	}
	return vals
}

fn adapter_try_load_conv_pair(hdr &core.SafetensorsHeader, prefixes []string, w_shape []i64, label string) !([]f32, []f32, bool) {
	w, ok := adapter_try_load_exact_tensor(hdr, prefixes.map('${it}.weight'), w_shape,
		'${label}.weight')!
	if !ok {
		return []f32{}, []f32{}, false
	}
	b := adapter_load_exact_tensor(hdr, prefixes.map('${it}.bias'), [w_shape[0]], '${label}.bias')!
	return w, b, true
}

fn adapter_load_conv_pair(hdr &core.SafetensorsHeader, prefixes []string, w_shape []i64, label string) !([]f32, []f32) {
	w, b, ok := adapter_try_load_conv_pair(hdr, prefixes, w_shape, label)!
	if !ok {
		return error('${label}: missing required weight/bias pair (tried ${prefixes}) in ${hdr.path}')
	}
	return w, b
}

fn adapter_load_norm_pair(hdr &core.SafetensorsHeader, prefixes []string, dim i64, label string) !([]f32, []f32) {
	return adapter_load_conv_pair(hdr, prefixes, [dim], label)
}

pub fn adapter_gelu_erf_f64(x f64) f64 {
	return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
}

fn adapter_gelu_tanh_f64(x f64) f64 {
	c := math.sqrt(2.0 / math.pi)
	return 0.5 * x * (1.0 + math.tanh(c * (x + 0.044715 * x * x * x)))
}

fn adapter_quick_gelu_f64(x f64) f64 {
	return x / (1.0 + math.exp(-1.702 * x))
}

fn adapter_silu_f64(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn adapter_apply_hint_act_f32(mut vals []f32, act SpatialHintAct) {
	match act {
		.relu {
			for i := 0; i < vals.len; i++ {
				if vals[i] < 0.0 {
					vals[i] = 0.0
				}
			}
		}
		.silu {
			for i := 0; i < vals.len; i++ {
				vals[i] = f32(adapter_silu_f64(f64(vals[i])))
			}
		}
		.gelu_tanh {
			for i := 0; i < vals.len; i++ {
				vals[i] = f32(adapter_gelu_tanh_f64(f64(vals[i])))
			}
		}
	}
}

fn adapter_conv2d_f32(x []f32, n int, c_in int, h_in int, w_in int, weight []f32, bias []f32, c_out int, kh int, kw int, stride_h int, stride_w int, pad_h int, pad_w int) !([]f32, int, int) {
	if n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0
		|| stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 {
		return error('adapter_conv2d_f32: invalid dims')
	}
	if x.len != n * c_in * h_in * w_in || weight.len != c_out * c_in * kh * kw
		|| (bias.len != 0 && bias.len != c_out) {
		return error('adapter_conv2d_f32: tensor length mismatch')
	}
	h_out := (h_in + 2 * pad_h - kh) / stride_h + 1
	w_out := (w_in + 2 * pad_w - kw) / stride_w + 1
	if h_out <= 0 || w_out <= 0 {
		return error('adapter_conv2d_f32: invalid output spatial dims ${h_out}x${w_out}')
	}
	hw_in := h_in * w_in
	hw_out := h_out * w_out
	mut out := []f32{len: n * c_out * hw_out}
	for b := 0; b < n; b++ {
		for oc := 0; oc < c_out; oc++ {
			b_val := if bias.len > 0 { f64(bias[oc]) } else { 0.0 }
			for oy := 0; oy < h_out; oy++ {
				for ox := 0; ox < w_out; ox++ {
					mut acc := b_val
					for ic := 0; ic < c_in; ic++ {
						xb := (b * c_in + ic) * hw_in
						wb := (oc * c_in + ic) * kh * kw
						for ky := 0; ky < kh; ky++ {
							iy := oy * stride_h - pad_h + ky
							if iy < 0 || iy >= h_in {
								continue
							}
							for kx := 0; kx < kw; kx++ {
								ix := ox * stride_w - pad_w + kx
								if ix < 0 || ix >= w_in {
									continue
								}
								acc += f64(x[xb + iy * w_in + ix]) * f64(weight[wb + ky * kw + kx])
							}
						}
					}
					v := f32(acc)
					if !core.is_finite_f32(v) {
						return error('adapter_conv2d_f32: non-finite output at b=${b} oc=${oc}')
					}
					out[(b * c_out + oc) * hw_out + oy * w_out + ox] = v
				}
			}
		}
	}
	return out, h_out, w_out
}

pub fn adapter_avgpool2d_f32(x []f32, n int, c int, h_in int, w_in int, factor int) !([]f32, int, int) {
	if n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || factor <= 0 || h_in % factor != 0
		|| w_in % factor != 0 {
		return error('adapter_avgpool2d_f32: invalid dims ${h_in}x${w_in} factor=${factor}')
	}
	h_out := h_in / factor
	w_out := w_in / factor
	inv := 1.0 / f64(factor * factor)
	hw_in := h_in * w_in
	hw_out := h_out * w_out
	mut out := []f32{len: n * c * hw_out}
	for nc := 0; nc < n * c; nc++ {
		xb := nc * hw_in
		ob := nc * hw_out
		for oy := 0; oy < h_out; oy++ {
			for ox := 0; ox < w_out; ox++ {
				mut acc := 0.0
				for dy := 0; dy < factor; dy++ {
					row := (oy * factor + dy) * w_in
					for dx := 0; dx < factor; dx++ {
						acc += f64(x[xb + row + ox * factor + dx])
					}
				}
				out[ob + oy * w_out + ox] = f32(acc * inv)
			}
		}
	}
	return out, h_out, w_out
}

fn adapter_linear_f32(x []f32, rows int, in_dim int, weight []f32, bias []f32, out_dim int) ![]f32 {
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 || x.len != rows * in_dim
		|| weight.len != out_dim * in_dim || (bias.len != 0 && bias.len != out_dim) {
		return error('adapter_linear_f32: invalid dims/shape')
	}
	mut out := []f32{len: rows * out_dim}
	for r := 0; r < rows; r++ {
		x_off := r * in_dim
		o_off := r * out_dim
		for o := 0; o < out_dim; o++ {
			w_off := o * in_dim
			mut acc := if bias.len > 0 { f64(bias[o]) } else { 0.0 }
			for k := 0; k < in_dim; k++ {
				acc += f64(x[x_off + k]) * f64(weight[w_off + k])
			}
			v := f32(acc)
			if !core.is_finite_f32(v) {
				return error('adapter_linear_f32: non-finite output at (${r},${o})')
			}
			out[o_off + o] = v
		}
	}
	return out
}

// ---- 1. Spatial Hint Adapter (https://arxiv.org/abs/2302.08453) ----

// default_spatial_hint_config returns the canonical SD1.5 4-stage adapter configuration
// producing the [H/8, H/16, H/32, H/64] feature pyramid.
pub fn default_spatial_hint_config() SpatialHintConfig {
	return SpatialHintConfig{
		in_channels:       3
		downscale_factor:  8
		channels:          [320, 640, 1280, 1280]
		nums_rb:           2
		ksize:             3
		sk:                true
		light_mode:        false
		activation:        .relu
		downsample_stages: [false, true, true, true]
	}
}

pub fn resolve_spatial_downsample_flags(cfg &SpatialHintConfig) ![]bool {
	if cfg.channels.len == 0 {
		return error('spatial hint config channels must not be empty')
	}
	if cfg.downsample_stages.len == 0 {
		mut flags := []bool{len: cfg.channels.len}
		for s := 1; s < cfg.channels.len; s++ {
			flags[s] = true
		}
		return flags
	}
	if cfg.downsample_stages.len != cfg.channels.len {
		return error('spatial hint downsample_stages len mismatch')
	}
	return cfg.downsample_stages.clone()
}

pub fn validate_spatial_hint_config(cfg &SpatialHintConfig) ! {
	if cfg.in_channels <= 0 || cfg.downscale_factor <= 0 || cfg.nums_rb <= 0 || cfg.ksize <= 0
		|| cfg.ksize % 2 == 0 || cfg.channels.len == 0 {
		return error('invalid spatial hint config dims')
	}
	for s, ch in cfg.channels {
		if ch <= 0 {
			return error('spatial hint stage ${s} channel count must be > 0, got ${ch}')
		}
	}
	_ = resolve_spatial_downsample_flags(cfg)!
}

// pixel_unshuffle_nchw_f32 rearranges [B, C, H, W] into [B, C*r*r, H/r, W/r].
pub fn pixel_unshuffle_nchw_f32(x []f32, batch int, channels int, height int, width int, factor int) !([]f32, int, int, int) {
	if batch <= 0 || channels <= 0 || height <= 0 || width <= 0 || factor <= 0
		|| height % factor != 0 || width % factor != 0
		|| x.len != batch * channels * height * width {
		return error('pixel_unshuffle_nchw_f32: invalid dims or input length')
	}
	core.lora_assert_all_finite(x, 'pixel_unshuffle.x')!
	r2 := factor * factor
	c_out := channels * r2
	h_out := height / factor
	w_out := width / factor
	hw_in := height * width
	hw_out := h_out * w_out
	mut out := []f32{len: batch * c_out * hw_out}
	for b := 0; b < batch; b++ {
		for c := 0; c < channels; c++ {
			src_base := (b * channels + c) * hw_in
			for dy := 0; dy < factor; dy++ {
				for dx := 0; dx < factor; dx++ {
					dst_base := (b * c_out + c * r2 + dy * factor + dx) * hw_out
					for oy := 0; oy < h_out; oy++ {
						src_row := src_base + (oy * factor + dy) * width
						dst_row := dst_base + oy * w_out
						for ox := 0; ox < w_out; ox++ {
							out[dst_row + ox] = x[src_row + ox * factor + dx]
						}
					}
				}
			}
		}
	}
	return out, c_out, h_out, w_out
}

// load_spatial_hint_adapter_safetensors loads and strictly validates a spatial hint adapter
// checkpoint accepting both Diffusers (adapter.conv_in / adapter.body.{s}.resnets.{r}.*)
// and native flat (conv_in / body.{idx}.*) layouts.
pub fn load_spatial_hint_adapter_safetensors(path string, cfg &SpatialHintConfig) !SpatialHintAdapter {
	validate_spatial_hint_config(cfg)!
	hdr := core.read_safetensors_header(path)!
	down_flags := resolve_spatial_downsample_flags(cfg)!
	in_unshuf := i64(cfg.in_channels * cfg.downscale_factor * cfg.downscale_factor)
	c0 := i64(cfg.channels[0])
	conv_in_w, conv_in_b := adapter_load_conv_pair(&hdr, ['adapter.conv_in', 'conv_in'],
		[c0, in_unshuf, 3, 3], 'spatial_hint.conv_in')!

	mut stages := []SpatialHintStage{cap: cfg.channels.len}
	mut prev_ch := cfg.channels[0]
	for s, out_ch in cfg.channels {
		mut resnets := []SpatialHintResBlock{cap: cfg.nums_rb}
		mut cur_in := prev_ch
		for r := 0; r < cfg.nums_rb; r++ {
			fi := s * cfg.nums_rb + r
			mut has_in_conv := false
			mut in_conv_k := 1
			mut in_w := []f32{}
			mut in_b := []f32{}
			mut has_sk := false
			mut sk_w := []f32{}
			mut sk_b := []f32{}
			if r == 0 && cur_in != out_ch {
				in_k := if cfg.sk { i64(1) } else { i64(3) }
				in_conv_k = int(in_k)
				in_w, in_b = adapter_load_conv_pair(&hdr, [
					'adapter.body.${s}.in_conv',
					'body.${s}.in_conv',
					'body.${fi}.in_conv',
					'adapter.body.${s}.resnets.${r}.in_conv',
					'body.${fi}.sk_conv',
				], [i64(out_ch), cur_in, in_k, in_k], 'spatial_hint.s${s}.r${r}.in_conv')!
				has_in_conv = true
				if cfg.sk {
					sk_w, sk_b, has_sk = adapter_try_load_conv_pair(&hdr, [
						'adapter.body.${s}.resnets.${r}.sk',
						'body.${fi}.sk',
					], [i64(out_ch), cur_in, 1, 1], 'spatial_hint.s${s}.r${r}.sk')!
				}
			}
			pfx := ['adapter.body.${s}.resnets.${r}', 'body.${s}.resnets.${r}', 'body.${fi}']
			mut mid_ch := out_ch
			mut b1_w := []f32{}
			mut b1_b := []f32{}
			mut b2_w := []f32{}
			mut b2_b := []f32{}
			mut b3_w := []f32{}
			mut b3_b := []f32{}
			mut has_b3 := false
			if cfg.light_mode {
				mid_ch = if out_ch >= 4 { out_ch / 4 } else { 1 }
				b1_w, b1_b = adapter_load_conv_pair(&hdr, pfx.map('${it}.conv1'), [
					i64(mid_ch),
					out_ch,
					1,
					1,
				], 'spatial_hint.s${s}.r${r}.conv1')!
				b2_w, b2_b = adapter_load_conv_pair(&hdr, pfx.map('${it}.conv2'), [
					i64(mid_ch),
					mid_ch,
					3,
					3,
				], 'spatial_hint.s${s}.r${r}.conv2')!
				b3_w, b3_b = adapter_load_conv_pair(&hdr, pfx.map('${it}.conv3'), [
					i64(out_ch),
					mid_ch,
					1,
					1,
				], 'spatial_hint.s${s}.r${r}.conv3')!
				has_b3 = true
			} else {
				ks := i64(cfg.ksize)
				b1_w, b1_b = adapter_load_conv_pair(&hdr, pfx.map('${it}.block1'), [
					i64(out_ch),
					out_ch,
					ks,
					ks,
				], 'spatial_hint.s${s}.r${r}.block1')!
				b2_w, b2_b = adapter_load_conv_pair(&hdr, pfx.map('${it}.block2'), [
					i64(out_ch),
					out_ch,
					ks,
					ks,
				], 'spatial_hint.s${s}.r${r}.block2')!
			}
			resnets << SpatialHintResBlock{
				in_ch:       cur_in
				out_ch:      out_ch
				mid_ch:      mid_ch
				ksize:       cfg.ksize
				has_in_conv: has_in_conv
				in_conv_k:   in_conv_k
				in_conv_w:   in_w
				in_conv_b:   in_b
				has_sk_conv: has_sk
				sk_conv_w:   sk_w
				sk_conv_b:   sk_b
				block1_w:    b1_w
				block1_b:    b1_b
				block2_w:    b2_w
				block2_b:    b2_b
				has_block3:  has_b3
				block3_w:    b3_w
				block3_b:    b3_b
			}
			cur_in = out_ch
		}
		stages << SpatialHintStage{
			downsample_before: down_flags[s]
			in_ch:             prev_ch
			out_ch:            out_ch
			resnets:           resnets
		}
		prev_ch = out_ch
	}
	return SpatialHintAdapter{
		config:    *cfg
		conv_in_w: conv_in_w
		conv_in_b: conv_in_b
		stages:    stages
	}
}

fn spatial_hint_run_resnet(mut h_in []f32, c_in int, hh_in int, ww_in int, batch int, rb &SpatialHintResBlock, act SpatialHintAct) !([]f32, int, int, int) {
	mut h := h_in
	mut c := c_in
	mut hh := hh_in
	mut ww := ww_in
	sk_in := if rb.has_sk_conv {
		so, _, _ := adapter_conv2d_f32(h, batch, c, hh, ww, rb.sk_conv_w, rb.sk_conv_b,
			rb.out_ch, 1, 1, 1, 1, 0, 0)!
		so
	} else {
		[]f32{}
	}
	if rb.has_in_conv {
		ik := if rb.in_conv_k > 0 { rb.in_conv_k } else { 1 }
		ipad := ik / 2
		h, hh, ww = adapter_conv2d_f32(h, batch, c, hh, ww, rb.in_conv_w, rb.in_conv_b,
			rb.out_ch, ik, ik, 1, 1, ipad, ipad)!
		c = rb.out_ch
	}
	skip := if rb.has_sk_conv { sk_in } else { h }
	mut br := []f32{}
	if rb.has_block3 {
		br, _, _ = adapter_conv2d_f32(h, batch, c, hh, ww, rb.block1_w, rb.block1_b,
			rb.mid_ch, 1, 1, 1, 1, 0, 0)!
		br, _, _ = adapter_conv2d_f32(br, batch, rb.mid_ch, hh, ww, rb.block2_w,
			rb.block2_b, rb.mid_ch, 3, 3, 1, 1, 1, 1)!
		adapter_apply_hint_act_f32(mut br, act)
		br, _, _ = adapter_conv2d_f32(br, batch, rb.mid_ch, hh, ww, rb.block3_w,
			rb.block3_b, rb.out_ch, 1, 1, 1, 1, 0, 0)!
	} else {
		pad := rb.ksize / 2
		br, _, _ = adapter_conv2d_f32(h, batch, c, hh, ww, rb.block1_w, rb.block1_b,
			rb.out_ch, rb.ksize, rb.ksize, 1, 1, pad, pad)!
		adapter_apply_hint_act_f32(mut br, act)
		br, _, _ = adapter_conv2d_f32(br, batch, rb.out_ch, hh, ww, rb.block2_w,
			rb.block2_b, rb.out_ch, rb.ksize, rb.ksize, 1, 1, pad, pad)!
	}
	if h.len != skip.len {
		h = []f32{len: skip.len}
	}
	for i := 0; i < skip.len; i++ {
		v := skip[i] + br[i]
		if !core.is_finite_f32(v) {
			return error('spatial_hint_forward_cpu_f32: non-finite residual at ${i}')
		}
		h[i] = v
	}
	return h, c, hh, ww
}

fn snapshot_hint_feature_map(h []f32, batch int, c int, hh int, ww int) SpatialHintFeatureMap {
	mut map_data := []f32{len: h.len}
	copy(mut map_data, h)
	return SpatialHintFeatureMap{
		data:     map_data
		batch:    batch
		channels: c
		height:   hh
		width:    ww
	}
}

// spatial_hint_forward_cpu_f32 runs pixel-unshuffle, conv_in, and all multi-scale
// residual stages with FP64 accumulation.
pub fn spatial_hint_forward_cpu_f32(adapter &SpatialHintAdapter, x []f32, batch int, height int, width int) ![]SpatialHintFeatureMap {
	cfg := adapter.config
	validate_spatial_hint_config(&cfg)!
	mut h, mut c, mut hh, mut ww := pixel_unshuffle_nchw_f32(x, batch, cfg.in_channels,
		height, width, cfg.downscale_factor)!
	h, hh, ww = adapter_conv2d_f32(h, batch, c, hh, ww, adapter.conv_in_w, adapter.conv_in_b,
		cfg.channels[0], 3, 3, 1, 1, 1, 1)!
	c = cfg.channels[0]
	mut out_maps := []SpatialHintFeatureMap{cap: adapter.stages.len}
	for st in adapter.stages {
		if st.downsample_before {
			h, hh, ww = adapter_avgpool2d_f32(h, batch, c, hh, ww, 2)!
		}
		for rb in st.resnets {
			h, c, hh, ww = spatial_hint_run_resnet(mut h, c, hh, ww, batch, &rb, cfg.activation)!
		}
		out_maps << snapshot_hint_feature_map(h, batch, c, hh, ww)
	}
	return out_maps
}

// inject_spatial_hint_residuals_f32 adds scale-weighted adapter stage outputs into
// matching UNet encoder feature buffers via the canonical residual accumulator.
pub fn inject_spatial_hint_residuals_f32(mut unet_features [][]f32, adapter_features []SpatialHintFeatureMap, scale f32) ! {
	if !core.is_finite_f32(scale) || unet_features.len != adapter_features.len {
		return error('inject_spatial_hint_residuals_f32: invalid scale or stage count mismatch')
	}
	for i := 0; i < unet_features.len; i++ {
		core.accumulate_control_residuals_f32(mut unet_features[i], [adapter_features[i].data],
			[scale])!
	}
}

// ---- 2. Visual Condition Adapter (https://arxiv.org/abs/2308.06721) ----

pub fn validate_visual_encoder_weights(enc &VisualEncoderWeights) !int {
	cfg := enc.config
	if cfg.image_size <= 0 || cfg.patch_size <= 0 || cfg.image_size % cfg.patch_size != 0
		|| cfg.in_channels <= 0 || cfg.embed_dim <= 0 || cfg.num_heads <= 0
		|| cfg.embed_dim % cfg.num_heads != 0 || cfg.mlp_dim <= 0 || cfg.num_layers <= 0
		|| !core.is_finite_f32(cfg.eps) || cfg.eps <= 0.0 {
		return error('invalid visual encoder config')
	}
	grid := cfg.image_size / cfg.patch_size
	seq_len := grid * grid + 1
	if enc.cls_token.len != cfg.embed_dim || enc.pos_embed.len != seq_len * cfg.embed_dim
		|| enc.patch_w.len != cfg.embed_dim * cfg.in_channels * cfg.patch_size * cfg.patch_size
		|| enc.layers.len != cfg.num_layers {
		return error('visual encoder tensor shape or layer count mismatch')
	}
	return seq_len
}

// visual_encoder_forward_cpu_f32 runs patch embedding, CLS+pos addition, optional pre-LN,
// num_layers ViT encoder blocks, and final LN with FP64 accumulation.
pub fn visual_encoder_forward_cpu_f32(enc &VisualEncoderWeights, image []f32) !([]f32, int) {
	seq_len := validate_visual_encoder_weights(enc)!
	cfg := enc.config
	core.lora_assert_all_finite(image, 'visual_encoder.image')!
	patches, gh, gw := adapter_conv2d_f32(image, 1, cfg.in_channels, cfg.image_size,
		cfg.image_size, enc.patch_w, enc.patch_b, cfg.embed_dim, cfg.patch_size, cfg.patch_size,
		cfg.patch_size, cfg.patch_size, 0, 0)!
	n_patches := gh * gw
	d := cfg.embed_dim
	head_dim := d / cfg.num_heads
	mut h := []f32{len: seq_len * d}
	for i := 0; i < d; i++ {
		h[i] = enc.cls_token[i] + enc.pos_embed[i]
	}
	for p := 0; p < n_patches; p++ {
		for c := 0; c < d; c++ {
			h[(p + 1) * d + c] = patches[c * n_patches + p] + enc.pos_embed[(p + 1) * d + c]
		}
	}
	if enc.pre_ln_w.len > 0 {
		h = preproc.pn_layernorm_rows(h, seq_len, d, enc.pre_ln_w, enc.pre_ln_b, cfg.eps)!
	}
	for l in enc.layers {
		n1 := preproc.pn_layernorm_rows(h, seq_len, d, l.ln1_w, l.ln1_b, cfg.eps)!
		q := adapter_linear_f32(n1, seq_len, d, l.q_w, l.q_b, d)!
		k := adapter_linear_f32(n1, seq_len, d, l.k_w, l.k_b, d)!
		v := adapter_linear_f32(n1, seq_len, d, l.v_w, l.v_b, d)!
		attn := sd35_sdpa(q, k, v, seq_len, seq_len, cfg.num_heads, head_dim)!
		aout := adapter_linear_f32(attn, seq_len, d, l.o_w, l.o_b, d)!
		for i := 0; i < h.len; i++ {
			h[i] += aout[i]
		}
		n2 := preproc.pn_layernorm_rows(h, seq_len, d, l.ln2_w, l.ln2_b, cfg.eps)!
		mut mid := adapter_linear_f32(n2, seq_len, d, l.fc1_w, l.fc1_b, cfg.mlp_dim)!
		for i := 0; i < mid.len; i++ {
			mid[i] = if cfg.quick_gelu {
				f32(adapter_quick_gelu_f64(f64(mid[i])))
			} else {
				f32(adapter_gelu_tanh_f64(f64(mid[i])))
			}
		}
		mout := adapter_linear_f32(mid, seq_len, cfg.mlp_dim, l.fc2_w, l.fc2_b, d)!
		for i := 0; i < h.len; i++ {
			h[i] += mout[i]
		}
	}
	if enc.post_ln_w.len > 0 {
		h = preproc.pn_layernorm_rows(h, seq_len, d, enc.post_ln_w, enc.post_ln_b, cfg.eps)!
	}
	core.lora_assert_all_finite(h, 'visual_encoder.out')!
	return h, seq_len
}

// load_visual_condition_adapter_safetensors loads either a linear or perceiver-resampler
// visual condition adapter plus all decoupled K/V cross-attention projection layers.
pub fn load_visual_condition_adapter_safetensors(path string, cfg &VisualProjConfig, expected_kv_layers int) !VisualConditionAdapter {
	if cfg.clip_dim <= 0 || cfg.cross_attn_dim <= 0 || cfg.num_tokens <= 0
		|| expected_kv_layers <= 0 || !core.is_finite_f32(cfg.eps) || cfg.eps <= 0.0 {
		return error('invalid visual condition adapter config')
	}
	hdr := core.read_safetensors_header(path)!
	mut proj_w := []f32{}
	mut proj_b := []f32{}
	mut proj_norm_w := []f32{}
	mut proj_norm_b := []f32{}
	mut latents := []f32{}
	mut proj_in_w := []f32{}
	mut proj_in_b := []f32{}
	mut rlayers := []ResamplerLayerWeights{}
	mut proj_out_w := []f32{}
	mut proj_out_b := []f32{}
	mut norm_out_w := []f32{}
	mut norm_out_b := []f32{}
	match cfg.kind {
		.linear {
			out_flat := i64(cfg.num_tokens * cfg.cross_attn_dim)
			proj_w, proj_b = adapter_load_conv_pair(&hdr, ['image_proj.proj'], [
				out_flat,
				i64(cfg.clip_dim),
			], 'visual_adapter.proj')!
			proj_norm_w, proj_norm_b = adapter_load_norm_pair(&hdr, ['image_proj.norm'],
				i64(cfg.cross_attn_dim), 'visual_adapter.norm')!
		}
		.perceiver_resampler {
			if cfg.dim <= 0 || cfg.depth <= 0 || cfg.num_heads <= 0
				|| cfg.dim % cfg.num_heads != 0 || cfg.ff_mult <= 0 {
				return error('invalid perceiver resampler dimensions')
			}
			di := i64(cfg.dim)
			ff_dim := i64(cfg.dim * cfg.ff_mult)
			lat_raw, ok3d := adapter_try_load_exact_tensor(&hdr, ['image_proj.latents', 'latents'], [
				i64(1),
				cfg.num_tokens,
				di,
			], 'visual_adapter.latents')!
			latents = if ok3d {
				lat_raw
			} else {
				adapter_load_exact_tensor(&hdr, ['image_proj.latents', 'latents'], [
					i64(cfg.num_tokens),
					di,
				], 'visual_adapter.latents')!
			}
			proj_in_w, proj_in_b = adapter_load_conv_pair(&hdr, ['image_proj.proj_in', 'proj_in'], [
				di,
				i64(cfg.clip_dim),
			], 'visual_adapter.proj_in')!
			rlayers = []ResamplerLayerWeights{cap: cfg.depth}
			for l := 0; l < cfg.depth; l++ {
				ps := ['image_proj.layers.${l}', 'layers.${l}']
				n1w, n1b := adapter_load_norm_pair(&hdr, ps.map('${it}.0.norm1'), di, 'resampler.l${l}.n1')!
				n2w, n2b := adapter_load_norm_pair(&hdr, ps.map('${it}.0.norm2'), di, 'resampler.l${l}.n2')!
				tqw := adapter_load_exact_tensor(&hdr, ps.map('${it}.0.to_q.weight'), [
					di,
					di,
				],
					'resampler.l${l}.to_q')!
				tkvw := adapter_load_exact_tensor(&hdr, ps.map('${it}.0.to_kv.weight'), [
					2 * di,
					di,
				], 'resampler.l${l}.to_kv')!
				tow := adapter_load_exact_tensor(&hdr, ps.map('${it}.0.to_out.weight'), [
					di,
					di,
				], 'resampler.l${l}.to_out')!
				fnw, fnb := adapter_load_norm_pair(&hdr, ps.map('${it}.1.0'), di, 'resampler.l${l}.ffn')!
				ff1 := adapter_load_exact_tensor(&hdr, ps.map('${it}.1.1.weight'), [
					ff_dim,
					di,
				], 'resampler.l${l}.ff1')!
				ff2 := adapter_load_exact_tensor(&hdr, ps.map('${it}.1.3.weight'), [
					di,
					ff_dim,
				],
					'resampler.l${l}.ff2')!
				rlayers << ResamplerLayerWeights{
					norm1_w:   n1w
					norm1_b:   n1b
					norm2_w:   n2w
					norm2_b:   n2b
					to_q_w:    tqw
					to_kv_w:   tkvw
					to_out_w:  tow
					ff_norm_w: fnw
					ff_norm_b: fnb
					ff_fc1_w:  ff1
					ff_fc2_w:  ff2
				}
			}
			proj_out_w, proj_out_b = adapter_load_conv_pair(&hdr, [
				'image_proj.proj_out',
				'proj_out',
			], [i64(cfg.cross_attn_dim), di], 'visual_adapter.proj_out')!
			norm_out_w, norm_out_b = adapter_load_norm_pair(&hdr, [
				'image_proj.norm_out',
				'norm_out',
			], i64(cfg.cross_attn_dim), 'visual_adapter.norm_out')!
		}
	}
	cd := i64(cfg.cross_attn_dim)
	mut kv_layers := []VisualCrossAttnKvLayer{cap: expected_kv_layers}
	for idx := 0; idx < expected_kv_layers; idx++ {
		lkey := 'ip_adapter.${idx}'
		kw := adapter_load_exact_tensor(&hdr, ['${lkey}.to_k_ip.weight'], [cd, cd], '${lkey}.k')!
		vw := adapter_load_exact_tensor(&hdr, ['${lkey}.to_v_ip.weight'], [cd, cd], '${lkey}.v')!
		kv_layers << VisualCrossAttnKvLayer{ layer_key: lkey, to_k_w: kw, to_v_w: vw }
	}
	return VisualConditionAdapter{
		proj_config:      *cfg
		proj_w:           proj_w
		proj_b:           proj_b
		proj_norm_w:      proj_norm_w
		proj_norm_b:      proj_norm_b
		latents:          latents
		proj_in_w:        proj_in_w
		proj_in_b:        proj_in_b
		resampler_layers: rlayers
		proj_out_w:       proj_out_w
		proj_out_b:       proj_out_b
		norm_out_w:       norm_out_w
		norm_out_b:       norm_out_b
		kv_layers:        kv_layers
	}
}

// visual_project_tokens_cpu_f32 maps visual embeddings to [num_tokens, cross_attn_dim] tokens.
pub fn visual_project_tokens_cpu_f32(adapter &VisualConditionAdapter, visual_embeds []f32, seq_len int) !([]f32, int) {
	cfg := adapter.proj_config
	if seq_len <= 0 || visual_embeds.len != seq_len * cfg.clip_dim {
		return error('visual_project_tokens_cpu_f32: embed len mismatch')
	}
	core.lora_assert_all_finite(visual_embeds, 'visual_project.embeds')!
	if cfg.kind == .linear {
		if seq_len != 1 {
			return error('linear visual projection expects seq_len=1 pooled embedding, got ${seq_len}')
		}
		flat := adapter_linear_f32(visual_embeds, 1, cfg.clip_dim, adapter.proj_w, adapter.proj_b,
			cfg.num_tokens * cfg.cross_attn_dim)!
		return preproc.pn_layernorm_rows(flat, cfg.num_tokens, cfg.cross_attn_dim,
			adapter.proj_norm_w, adapter.proj_norm_b, cfg.eps)!, cfg.num_tokens
	}
	x := adapter_linear_f32(visual_embeds, seq_len, cfg.clip_dim, adapter.proj_in_w,
		adapter.proj_in_b, cfg.dim)!
	mut lat := adapter.latents.clone()
	head_dim := cfg.dim / cfg.num_heads
	ff_dim := cfg.dim * cfg.ff_mult
	kv_len := seq_len + cfg.num_tokens
	empty_bias := []f32{}
	mut kv_in := []f32{len: kv_len * cfg.dim}
	mut k := []f32{len: kv_len * cfg.dim}
	mut v := []f32{len: kv_len * cfg.dim}
	for rl in adapter.resampler_layers {
		xn := preproc.pn_layernorm_rows(x, seq_len, cfg.dim, rl.norm1_w, rl.norm1_b, cfg.eps)!
		ln := preproc.pn_layernorm_rows(lat, cfg.num_tokens, cfg.dim, rl.norm2_w, rl.norm2_b,
			cfg.eps)!
		q := adapter_linear_f32(ln, cfg.num_tokens, cfg.dim, rl.to_q_w, empty_bias, cfg.dim)!
		copy(mut kv_in[0..xn.len], xn)
		copy(mut kv_in[xn.len..], ln)
		kv := adapter_linear_f32(kv_in, kv_len, cfg.dim, rl.to_kv_w, empty_bias, 2 * cfg.dim)!
		for t := 0; t < kv_len; t++ {
			copy(mut k[t * cfg.dim..(t + 1) * cfg.dim], kv[t * 2 * cfg.dim..t * 2 * cfg.dim + cfg.dim])
			copy(mut v[t * cfg.dim..(t + 1) * cfg.dim], kv[t * 2 * cfg.dim + cfg.dim..(t + 1) * 2 * cfg.dim])
		}
		attn := sd35_sdpa(q, k, v, cfg.num_tokens, kv_len, cfg.num_heads, head_dim)!
		aout := adapter_linear_f32(attn, cfg.num_tokens, cfg.dim, rl.to_out_w, empty_bias,
			cfg.dim)!
		for i := 0; i < lat.len; i++ {
			lat[i] += aout[i]
		}
		fn_in := preproc.pn_layernorm_rows(lat, cfg.num_tokens, cfg.dim, rl.ff_norm_w,
			rl.ff_norm_b, cfg.eps)!
		mut fmid := adapter_linear_f32(fn_in, cfg.num_tokens, cfg.dim, rl.ff_fc1_w, empty_bias,
			ff_dim)!
		for i := 0; i < fmid.len; i++ {
			fmid[i] = f32(adapter_gelu_erf_f64(f64(fmid[i])))
		}
		fout := adapter_linear_f32(fmid, cfg.num_tokens, ff_dim, rl.ff_fc2_w, empty_bias,
			cfg.dim)!
		for i := 0; i < lat.len; i++ {
			lat[i] += fout[i]
		}
	}
	proj := adapter_linear_f32(lat, cfg.num_tokens, cfg.dim, adapter.proj_out_w,
		adapter.proj_out_b, cfg.cross_attn_dim)!
	return preproc.pn_layernorm_rows(proj, cfg.num_tokens, cfg.cross_attn_dim, adapter.norm_out_w,
		adapter.norm_out_b, cfg.eps)!, cfg.num_tokens
}

// visual_project_kv_cpu_f32 projects visual context tokens through layer_idx's K_ip/V_ip weights.
pub fn visual_project_kv_cpu_f32(adapter &VisualConditionAdapter, layer_idx int, image_tokens []f32, num_tokens int) !([]f32, []f32) {
	if layer_idx < 0 || layer_idx >= adapter.kv_layers.len {
		return error('visual_project_kv_cpu_f32: layer_idx ${layer_idx} out of range')
	}
	dim := adapter.proj_config.cross_attn_dim
	if num_tokens <= 0 || image_tokens.len != num_tokens * dim {
		return error('visual_project_kv_cpu_f32: image_tokens shape mismatch')
	}
	l := adapter.kv_layers[layer_idx]
	return adapter_linear_f32(image_tokens, num_tokens, dim, l.to_k_w, []f32{}, dim)!, adapter_linear_f32(image_tokens, num_tokens, dim, l.to_v_w, []f32{}, dim)!
}

// decoupled_cross_attention_cpu_f32 computes SDPA(Q, K_txt, V_txt) + ip_scale * SDPA(Q, K_ip, V_ip).
// Setting ip_scale == 0.0 skips the visual branch for exact identity preservation.
pub fn decoupled_cross_attention_cpu_f32(q []f32, k_txt []f32, v_txt []f32, k_ip []f32, v_ip []f32, q_len int, txt_len int, ip_len int, num_heads int, head_dim int, ip_scale f32) ![]f32 {
	if !core.is_finite_f32(ip_scale) {
		return error('decoupled_cross_attention_cpu_f32: non-finite ip_scale=${ip_scale}')
	}
	core.lora_assert_all_finite(q, 'decoupled_attn.q')!
	core.lora_assert_all_finite(k_txt, 'decoupled_attn.k_txt')!
	core.lora_assert_all_finite(v_txt, 'decoupled_attn.v_txt')!
	if q_len <= 0 || txt_len <= 0 || ip_len <= 0 || num_heads <= 0 || head_dim <= 0 {
		return error('decoupled_cross_attention_cpu_f32: invalid dims')
	}
	mut out := sd35_sdpa(q, k_txt, v_txt, q_len, txt_len, num_heads, head_dim)!
	if ip_scale == 0.0 {
		return out
	}
	core.lora_assert_all_finite(k_ip, 'decoupled_attn.k_ip')!
	core.lora_assert_all_finite(v_ip, 'decoupled_attn.v_ip')!
	ip_out := sd35_sdpa(q, k_ip, v_ip, q_len, ip_len, num_heads, head_dim)!
	for i := 0; i < out.len; i++ {
		v := f32(f64(out[i]) + f64(ip_scale) * f64(ip_out[i]))
		if !core.is_finite_f32(v) {
			return error('decoupled_cross_attention_cpu_f32: non-finite output at ${i}')
		}
		out[i] = v
	}
	return out
}

// ---- 3. Control-LoRA (ControlNetKind.control_lora) ----

pub const canonical_controlnet_hint_strides = [1, 1, 2, 1, 2, 1, 2, 1]

pub fn infer_hint_conv_stride_pad(idx int, total_layers int, explicit_strides []int, c_in int, c_out int, kh int, kw int) !(int, int) {
	pad := kh / 2
	if explicit_strides.len > 0 {
		if explicit_strides.len != total_layers {
			return error('infer_hint_conv_stride_pad: strides len ${explicit_strides.len} != layer count ${total_layers}')
		}
		st := explicit_strides[idx]
		if st <= 0 {
			return error('infer_hint_conv_stride_pad: invalid stride ${st} at layer ${idx}')
		}
		return st, pad
	}
	if total_layers == canonical_controlnet_hint_strides.len {
		return canonical_controlnet_hint_strides[idx], pad
	}
	// Final conv_out layer always preserves spatial resolution (stride=1).
	if idx == total_layers - 1 {
		return 1, pad
	}
	stride := if idx > 0 && c_out > c_in && kh >= 3 && kw >= 3 { 2 } else { 1 }
	return stride, pad
}

// load_control_rank_adapter_safetensors loads a Control-LoRA checkpoint containing
// hint embedding convs (input_hint_block.* or controlnet_cond_embedding.*) and
// rank-decomposed control block deltas (lora_down/lora_up/alpha).
pub fn load_control_rank_adapter_safetensors(path string, expected_hint_keys []string, required_lora_targets []string) !ControlRankAdapter {
	return load_control_rank_adapter_safetensors_with_strides(path, expected_hint_keys,
		required_lora_targets, []int{})
}

// load_control_rank_adapter_safetensors_with_strides loads a Control-LoRA checkpoint
// with optional explicit per-layer hint convolution strides (defaults to the canonical
// 8-conv ControlNet stack [1, 1, 2, 1, 2, 1, 2, 1] with stride=1 on final conv_out).
pub fn load_control_rank_adapter_safetensors_with_strides(path string, expected_hint_keys []string, required_lora_targets []string, explicit_strides []int) !ControlRankAdapter {
	if expected_hint_keys.len == 0 {
		return error('load_control_rank_adapter_safetensors: expected_hint_keys must not be empty')
	}
	if explicit_strides.len > 0 && explicit_strides.len != expected_hint_keys.len {
		return error('load_control_rank_adapter_safetensors: explicit_strides len mismatch')
	}
	hdr := core.read_safetensors_header(path)!
	mut hint_layers := []ControlHintConvLayer{cap: expected_hint_keys.len}
	for idx, key in expected_hint_keys {
		if !key.starts_with('input_hint_block.') && !key.starts_with('controlnet_cond_embedding.') {
			return error('load_control_rank_adapter_safetensors: invalid hint key prefix: ${key}')
		}
		w_key := if key.ends_with('.weight') { key } else { '${key}.weight' }
		b_key := w_key[..w_key.len - '.weight'.len] + '.bias'
		w_vals, w_shape := core.read_safetensors_tensor_f32(&hdr, w_key)!
		if w_shape.len != 4 {
			return error('load_control_rank_adapter_safetensors: hint ${w_key} must be 4D')
		}
		core.lora_assert_all_finite(w_vals, w_key)!
		c_out := int(w_shape[0])
		c_in := int(w_shape[1])
		kh := int(w_shape[2])
		kw := int(w_shape[3])
		b_vals, b_shape := core.read_safetensors_tensor_f32(&hdr, b_key)!
		if b_shape.len != 1 || int(b_shape[0]) != c_out {
			return error('load_control_rank_adapter_safetensors: hint bias ${b_key} shape mismatch')
		}
		core.lora_assert_all_finite(b_vals, b_key)!
		stride, pad := infer_hint_conv_stride_pad(idx, expected_hint_keys.len, explicit_strides,
			c_in, c_out, kh, kw)!
		hint_layers << ControlHintConvLayer{
			key:    w_key[..w_key.len - '.weight'.len]
			weight: w_vals
			bias:   b_vals
			c_in:   c_in
			c_out:  c_out
			kh:     kh
			kw:     kw
			stride: stride
			pad:    pad
		}
	}
	parsed := core.parse_lora_safetensors(path, 'control_rank')!
	mut lora_layers := map[string]core.RuntimeLoraLayer{}
	for pair in parsed.pairs {
		if pair.rank <= 0 || pair.in_dim <= 0 || pair.out_dim <= 0 {
			return error('load_control_rank_adapter_safetensors: invalid dims for ${pair.target_key}')
		}
		a_vals, b_vals := core.load_lora_weights_f32_pair(path, &pair)!
		lora_layers[pair.target_key] = core.RuntimeLoraLayer{
			a_weights: a_vals
			b_weights: b_vals
			rank:      pair.rank
			in_dim:    pair.in_dim
			out_dim:   pair.out_dim
			scale:     pair.scale
		}
	}
	for req in required_lora_targets {
		if req !in lora_layers {
			return error('load_control_rank_adapter_safetensors: missing required LoRA target ${req}')
		}
	}
	return ControlRankAdapter{
		kind:        .control_lora
		hint_layers: hint_layers
		lora_layers: lora_layers
		pairs:       parsed.pairs
		metadata:    parsed.metadata
	}
}

// control_rank_hint_forward_cpu_f32 runs the hint embedding conv stack with SiLU between layers.
pub fn control_rank_hint_forward_cpu_f32(adapter &ControlRankAdapter, hint []f32, batch int, height int, width int) !([]f32, int, int, int) {
	if adapter.hint_layers.len == 0 {
		return error('control_rank_hint_forward_cpu_f32: hint_layers is empty')
	}
	core.lora_assert_all_finite(hint, 'control_rank.hint')!
	mut h := hint.clone()
	mut cur_c := adapter.hint_layers[0].c_in
	mut cur_h := height
	mut cur_w := width
	for idx, layer in adapter.hint_layers {
		if cur_c != layer.c_in {
			return error('control_rank_hint_forward_cpu_f32: channel mismatch at layer ${idx}')
		}
		h, cur_h, cur_w = adapter_conv2d_f32(h, batch, cur_c, cur_h, cur_w, layer.weight,
			layer.bias, layer.c_out, layer.kh, layer.kw, layer.stride, layer.stride,
			layer.pad, layer.pad)!
		cur_c = layer.c_out
		if idx + 1 < adapter.hint_layers.len {
			adapter_apply_hint_act_f32(mut h, .silu)
		}
	}
	return h, cur_c, cur_h, cur_w
}

// control_rank_apply_delta_cpu_f32 applies one Control-LoRA block delta onto out in-place,
// reusing the canonical apply_lora_stack_cpu_f32 oracle.
pub fn control_rank_apply_delta_cpu_f32(adapter &ControlRankAdapter, target_key string, x []f32, mut out []f32, rows int, in_dim int, out_dim int, scale_mult f32) ! {
	if !core.is_finite_f32(scale_mult) {
		return error('control_rank_apply_delta_cpu_f32: non-finite scale_mult=${scale_mult}')
	}
	base := adapter.lora_layers[target_key] or {
		return error('control_rank_apply_delta_cpu_f32: unknown target_key ${target_key}')
	}
	scaled := core.RuntimeLoraLayer{
		a_weights: base.a_weights
		b_weights: base.b_weights
		rank:      base.rank
		in_dim:    base.in_dim
		out_dim:   base.out_dim
		scale:     base.scale * scale_mult
	}
	core.apply_lora_stack_cpu_f32(x, mut out, rows, in_dim, out_dim, [scaled])!
}

// apply_t2i_adapter_cpu_f32 runs the spatial hint adapter forward pass and injects
// scale-weighted residuals into matching UNet encoder feature maps in-place.
pub fn apply_t2i_adapter_cpu_f32(adapter &SpatialHintAdapter, hint []f32, batch int, height int, width int, mut unet_features [][]f32, scale f32) ![]SpatialHintFeatureMap {
	fmaps := spatial_hint_forward_cpu_f32(adapter, hint, batch, height, width)!
	inject_spatial_hint_residuals_f32(mut unet_features, fmaps, scale)!
	return fmaps
}

// apply_ip_adapter_cpu_f32 encodes the reference image, projects visual tokens and
// layer K_ip/V_ip projections, and evaluates decoupled cross-attention on CPU.
pub fn apply_ip_adapter_cpu_f32(enc &VisualEncoderWeights, adapter &VisualConditionAdapter, image []f32, layer_idx int, q []f32, k_txt []f32, v_txt []f32, q_len int, txt_len int, num_heads int, head_dim int, ip_scale f32) ![]f32 {
	if !core.is_finite_f32(ip_scale) {
		return error('apply_ip_adapter_cpu_f32: non-finite ip_scale=${ip_scale}')
	}
	if ip_scale == 0.0 {
		return decoupled_cross_attention_cpu_f32(q, k_txt, v_txt, []f32{}, []f32{}, q_len,
			txt_len, 1, num_heads, head_dim, 0.0)
	}
	v_out, v_seq := visual_encoder_forward_cpu_f32(enc, image)!
	clip_dim := adapter.proj_config.clip_dim
	embeds, embed_seq := if adapter.proj_config.kind == .linear {
		if v_out.len < clip_dim {
			return error('apply_ip_adapter_cpu_f32: encoder output shorter than clip_dim=${clip_dim}')
		}
		v_out[0..clip_dim].clone(), 1
	} else {
		v_out, v_seq
	}
	tokens, num_tokens := visual_project_tokens_cpu_f32(adapter, embeds, embed_seq)!
	k_ip, v_ip := visual_project_kv_cpu_f32(adapter, layer_idx, tokens, num_tokens)!
	return decoupled_cross_attention_cpu_f32(q, k_txt, v_txt, k_ip, v_ip, q_len, txt_len,
		num_tokens, num_heads, head_dim, ip_scale)
}

// apply_control_rank_cpu_f32 runs the Control-LoRA hint embedding conv stack and applies
// the target rank-decomposed delta onto out in-place.
pub fn apply_control_rank_cpu_f32(adapter &ControlRankAdapter, hint []f32, batch int, height int, width int, target_key string, x []f32, mut out []f32, rows int, in_dim int, out_dim int, scale_mult f32) !([]f32, int, int, int) {
	hint_out, cur_c, cur_h, cur_w := control_rank_hint_forward_cpu_f32(adapter, hint, batch,
		height, width)!
	control_rank_apply_delta_cpu_f32(adapter, target_key, x, mut out, rows, in_dim, out_dim,
		scale_mult)!
	return hint_out, cur_c, cur_h, cur_w
}

pub fn sd35_sdpa(q []f32, k []f32, v []f32, q_len int, kv_len int, num_heads int, head_dim int) ![]f32 {
	hidden := num_heads * head_dim
	if q.len != q_len * hidden || k.len != kv_len * hidden || v.len != kv_len * hidden {
		return error('sd35_sdpa: shape mismatch')
	}
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut out := []f32{len: q_len * hidden}
	mut scores := []f64{len: kv_len}
	for h := 0; h < num_heads; h++ {
		h_off := h * head_dim
		for qi := 0; qi < q_len; qi++ {
			q_off := qi * hidden + h_off
			mut max_s := -1e300
			for ki := 0; ki < kv_len; ki++ {
				k_off := ki * hidden + h_off
				mut dot := 0.0
				for d := 0; d < head_dim; d++ {
					dot += f64(q[q_off + d]) * f64(k[k_off + d])
				}
				s := dot * scale
				scores[ki] = s
				if s > max_s {
					max_s = s
				}
			}
			mut sum_exp := 0.0
			for ki := 0; ki < kv_len; ki++ {
				e := math.exp(scores[ki] - max_s)
				scores[ki] = e
				sum_exp += e
			}
			inv_sum := 1.0 / sum_exp
			o_off := qi * hidden + h_off
			for d := 0; d < head_dim; d++ {
				mut acc := 0.0
				for ki := 0; ki < kv_len; ki++ {
					v_off := ki * hidden + h_off
					acc += scores[ki] * inv_sum * f64(v[v_off + d])
				}
				out[o_off + d] = f32(acc)
			}
		}
	}
	return out
}
