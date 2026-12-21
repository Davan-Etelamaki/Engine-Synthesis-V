module diffusion

import math

// SdUnetConfig defines the structural parameters of a 2D conditional UNet backbone.
pub struct SdUnetConfig {
pub:
	arch                  DiffusionArch = .sdxl
	in_channels           int           = 4
	out_channels          int           = 4
	block_channels        []int
	layers_per_block      int = 2
	transformer_depths    []int
	mid_transformer_depth int = -1
	attention_head_dim    int = 64
	num_attention_heads   int
	context_dim           int = 2048
	time_embed_dim        int = 1280
	add_time_proj_dim     int = 256
	projection_dim        int = 2816
	pooled_dim            int = 1280
	num_groups            int = 32
	norm_eps              f32 = 1e-5
	use_micro_cond        bool
	spectral_balance      SpectralBalanceConfig
	token_merge_ratio     f32
}

// sdxl_unet_config returns the canonical SDXL UNet2DConditionModel configuration.
pub fn sdxl_unet_config() SdUnetConfig {
	return SdUnetConfig{
		arch:                  .sdxl
		in_channels:           4
		out_channels:          4
		block_channels:        [320, 640, 1280]
		layers_per_block:      2
		transformer_depths:    [0, 2, 10]
		mid_transformer_depth: 10
		attention_head_dim:    64
		context_dim:           2048
		time_embed_dim:        1280
		add_time_proj_dim:     256
		projection_dim:        2816
		pooled_dim:            1280
		num_groups:            32
		norm_eps:              1e-5
		use_micro_cond:        true
	}
}

// sd15_unet_config returns the canonical SD1.5 UNet2DConditionModel configuration.
pub fn sd15_unet_config() SdUnetConfig {
	return SdUnetConfig{
		arch:                  .sd15
		in_channels:           4
		out_channels:          4
		block_channels:        [320, 640, 1280, 1280]
		layers_per_block:      2
		transformer_depths:    [1, 1, 1, 0]
		mid_transformer_depth: 1
		attention_head_dim:    64
		num_attention_heads:   8
		context_dim:           768
		time_embed_dim:        1280
		add_time_proj_dim:     0
		projection_dim:        0
		pooled_dim:            0
		num_groups:            32
		norm_eps:              1e-5
		use_micro_cond:        false
	}
}

// resolved_mid_depth returns the explicit mid-block transformer depth, or falls
// back to the deepest encoder level when mid_transformer_depth is unset (< 0).
pub fn (cfg &SdUnetConfig) resolved_mid_depth() int {
	if cfg.mid_transformer_depth >= 0 {
		return cfg.mid_transformer_depth
	}
	return cfg.transformer_depths[cfg.transformer_depths.len - 1]
}

// SdxlMicroCond encodes [orig_h, orig_w, crop_y, crop_x, target_h, target_w] conditioning.
pub struct SdxlMicroCond {
pub:
	orig_h   f32 = 1024.0
	orig_w   f32 = 1024.0
	crop_y   f32
	crop_x   f32
	target_h f32 = 1024.0
	target_w f32 = 1024.0
}

// validate checks internal consistency of an SdUnetConfig.
pub fn (cfg SdUnetConfig) validate() ! {
	if cfg.arch != .sdxl && cfg.arch != .sd15 {
		return error('sd_unet config: unsupported arch ${cfg.arch.str()}')
	}
	if cfg.in_channels < 1 || cfg.out_channels < 1 {
		return error('sd_unet config: in/out channels must be >= 1')
	}
	if cfg.block_channels.len < 1 {
		return error('sd_unet config: block_channels must not be empty')
	}
	if cfg.transformer_depths.len != cfg.block_channels.len {
		return error('sd_unet config: transformer_depths len (${cfg.transformer_depths.len}) != block_channels len (${cfg.block_channels.len})')
	}
	if cfg.layers_per_block < 1 {
		return error('sd_unet config: layers_per_block must be >= 1')
	}
	if cfg.attention_head_dim < 1 || cfg.context_dim < 1 || cfg.time_embed_dim < 2 {
		return error('sd_unet config: invalid head/context/time_embed dims')
	}
	if cfg.num_groups < 1 || !is_finite_f32(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('sd_unet config: invalid num_groups or norm_eps')
	}
	for ch in cfg.block_channels {
		if ch < 1 || ch % cfg.num_groups != 0 {
			return error('sd_unet config: channel ${ch} must be positive and divisible by num_groups=${cfg.num_groups}')
		}
		_, _ := cfg.resolve_attn_heads_and_dim(ch)!
	}
	if cfg.use_micro_cond {
		if cfg.add_time_proj_dim < 2 || cfg.add_time_proj_dim % 2 != 0 {
			return error('sd_unet config: add_time_proj_dim must be even and >= 2 for micro_cond')
		}
		expected_proj := cfg.pooled_dim + 6 * cfg.add_time_proj_dim
		if cfg.projection_dim != expected_proj {
			return error('sd_unet config: projection_dim (${cfg.projection_dim}) != pooled_dim + 6*add_time_proj_dim (${expected_proj})')
		}
	}
}

// SdUnetLinear stores a row-major linear weight [out_dim, in_dim] and optional bias [out_dim].
pub struct SdUnetLinear {
pub:
	weight  []f32
	bias    []f32
	in_dim  int
	out_dim int
}

// SdUnetConv2d stores an NCHW 2D convolution kernel [out_ch, in_ch, kh, kw] and optional bias.
pub struct SdUnetConv2d {
pub:
	weight   []f32
	bias     []f32
	in_ch    int
	out_ch   int
	kh       int
	kw       int
	stride_h int = 1
	stride_w int = 1
	pad_h    int = 1
	pad_w    int = 1
}

// SdUnetGroupNorm stores affine GroupNorm scale and bias vectors.
pub struct SdUnetGroupNorm {
pub:
	gamma []f32
	beta  []f32
}

// SdUnetLayerNorm stores affine LayerNorm scale and bias vectors.
pub struct SdUnetLayerNorm {
pub:
	gamma []f32
	beta  []f32
}

// SdUnetResnetWeights holds parameters for one 2D ResNet block with timestep conditioning.
pub struct SdUnetResnetWeights {
pub:
	in_ch         int
	out_ch        int
	norm1         SdUnetGroupNorm
	conv1         SdUnetConv2d
	time_proj     SdUnetLinear
	norm2         SdUnetGroupNorm
	conv2         SdUnetConv2d
	has_shortcut  bool
	conv_shortcut SdUnetConv2d
}

// SdUnetTransformerBlockWeights holds one self-attn + cross-attn + GEGLU block.
pub struct SdUnetTransformerBlockWeights {
pub:
	norm1    SdUnetLayerNorm
	attn1_q  SdUnetLinear
	attn1_k  SdUnetLinear
	attn1_v  SdUnetLinear
	attn1_o  SdUnetLinear
	norm2    SdUnetLayerNorm
	attn2_q  SdUnetLinear
	attn2_k  SdUnetLinear
	attn2_v  SdUnetLinear
	attn2_o  SdUnetLinear
	norm3    SdUnetLayerNorm
	ff_proj1 SdUnetLinear
	ff_proj2 SdUnetLinear
}

// SdUnetSpatialTransformerWeights holds a spatial transformer stack with residual projections.
pub struct SdUnetSpatialTransformerWeights {
pub:
	norm     SdUnetGroupNorm
	proj_in  SdUnetConv2d
	blocks   []SdUnetTransformerBlockWeights
	proj_out SdUnetConv2d
}

// SdUnetDownBlockWeights holds one encoder resolution stage.
pub struct SdUnetDownBlockWeights {
pub:
	resnets        []SdUnetResnetWeights
	attentions     []SdUnetSpatialTransformerWeights
	has_downsample bool
	downsample     SdUnetConv2d
}

// SdUnetMidBlockWeights holds the bottleneck ResNet-Attention-ResNet block.
pub struct SdUnetMidBlockWeights {
pub:
	resnet1       SdUnetResnetWeights
	has_attention bool
	attention     SdUnetSpatialTransformerWeights
	resnet2       SdUnetResnetWeights
}

// SdUnetUpBlockWeights holds one decoder resolution stage with skip connections.
pub struct SdUnetUpBlockWeights {
pub:
	resnets      []SdUnetResnetWeights
	attentions   []SdUnetSpatialTransformerWeights
	has_upsample bool
	upsample     SdUnetConv2d
}

// SdUnetWeights holds full host-side FP32 weights for UNet2DConditionModel.
pub struct SdUnetWeights {
pub:
	time_mlp1   SdUnetLinear
	time_mlp2   SdUnetLinear
	add_linear1 SdUnetLinear
	add_linear2 SdUnetLinear
	conv_in     SdUnetConv2d
	down_blocks []SdUnetDownBlockWeights
	mid_block   SdUnetMidBlockWeights
	up_blocks   []SdUnetUpBlockWeights
	norm_out    SdUnetGroupNorm
	conv_out    SdUnetConv2d
}

// ClassicControlNet holds a mirrored UNet encoder with hint conv stack and 1x1 zero-convs.
pub struct ClassicControlNet {
pub:
	name             string
	cond_embed_convs []SdUnetConv2d
	conv_in          SdUnetConv2d
	down_blocks      []SdUnetDownBlockWeights
	mid_block        SdUnetMidBlockWeights
	down_zero_convs  []SdUnetConv2d
	mid_zero_conv    SdUnetConv2d
}

// SdUnetLoraAdapter maps canonical UNet module paths to RuntimeLoraLayer entries.
pub struct SdUnetLoraAdapter {
pub:
	name   string
	layers map[string]RuntimeLoraLayer
}

// SdUnetPipeline binds UNet config, base weights, optional LoRAs, and Classic ControlNets.
pub struct SdUnetPipeline {
pub:
	cfg           SdUnetConfig
	weights       SdUnetWeights
	lora_adapters []SdUnetLoraAdapter
	controlnets   []ClassicControlNet
	rescale_phi   f32
	edm_precond   bool
}

// SdUnetDenoiseParams configures an end-to-end Karras or DDIM UNet denoising loop.
pub struct SdUnetDenoiseParams {
pub:
	width         int
	height        int
	steps         int
	cfg_scale     f32 = 7.5
	rescale_phi   f32
	denoise       f32           = 1.0
	scheduler     SchedulerKind = .karras
	sampler       SamplerKind   = .euler
	seed          u64
	pos_context   []f32
	pos_ctx_len   int
	pos_pooled    []f32
	neg_context   []f32
	neg_ctx_len   int
	neg_pooled    []f32
	micro_cond    SdxlMicroCond
	init_latent   []f32
	inpaint_mask  []f32
	lora_units    []LoraUnit
	control_units []ControlNetUnit
	control_hints [][]f32
	hint_h        int
	hint_w        int
}

// SdUnetDenoiseResult holds the final latent and schedule trace.
pub struct SdUnetDenoiseResult {
pub:
	latent    []f32
	width     int
	height    int
	sigmas    []f64
	steps_run int
}

fn sd_unet_assert_finite(buf []f32, label string) ! {
	for i, v in buf {
		if !is_finite_f32(v) {
			return error('sd_unet: non-finite value in ${label} at index ${i}')
		}
	}
}

fn sd_unet_silu_f32(x f32) f32 {
	xf := f64(x)
	return f32(xf / (1.0 + math.exp(-xf)))
}

fn sd_unet_gelu_f32(x f32) f32 {
	xf := f64(x)
	k := math.sqrt(2.0 / math.pi)
	return f32(0.5 * xf * (1.0 + math.tanh(k * (xf + 0.044715 * xf * xf * xf))))
}

fn sd_unet_linear_forward(x []f32, w &SdUnetLinear, rows int, loras []RuntimeLoraLayer) ![]f32 {
	if rows < 0 || w.in_dim <= 0 || w.out_dim <= 0 {
		return error('sd_unet_linear_forward: invalid dims')
	}
	if x.len != rows * w.in_dim || w.weight.len != w.out_dim * w.in_dim {
		return error('sd_unet_linear_forward: shape mismatch')
	}
	has_b := w.bias.len == w.out_dim
	if w.bias.len != 0 && !has_b {
		return error('sd_unet_linear_forward: bias len mismatch')
	}
	mut out := []f32{len: rows * w.out_dim}
	for r := 0; r < rows; r++ {
		xo := r * w.in_dim
		oo := r * w.out_dim
		for o := 0; o < w.out_dim; o++ {
			wo := o * w.in_dim
			mut acc := if has_b { f64(w.bias[o]) } else { 0.0 }
			for i := 0; i < w.in_dim; i++ {
				acc += f64(x[xo + i]) * f64(w.weight[wo + i])
			}
			out[oo + o] = f32(acc)
		}
	}
	if loras.len > 0 {
		apply_lora_stack_cpu_f32(x, mut out, rows, w.in_dim, w.out_dim, loras)!
	}
	return out
}

fn sd_unet_collect_loras(adapters []SdUnetLoraAdapter, active []LoraUnit, key string) []RuntimeLoraLayer {
	if adapters.len == 0 || active.len == 0 {
		return []RuntimeLoraLayer{}
	}
	mut stack := []RuntimeLoraLayer{}
	for u in active {
		for ad in adapters {
			if ad.name != u.name {
				continue
			}
			if layer := ad.layers[key] {
				stack << RuntimeLoraLayer{
					a_weights: layer.a_weights
					b_weights: layer.b_weights
					rank:      layer.rank
					in_dim:    layer.in_dim
					out_dim:   layer.out_dim
					scale:     layer.scale * u.weight
				}
			}
		}
	}
	return stack
}

fn sd_unet_conv2d_forward(x []f32, h_in int, w_in int, c &SdUnetConv2d) !([]f32, int, int) {
	if x.len != c.in_ch * h_in * w_in {
		return error('sd_unet_conv2d: input len=${x.len}, expected ${c.in_ch * h_in * w_in}')
	}
	if c.weight.len != c.out_ch * c.in_ch * c.kh * c.kw {
		return error('sd_unet_conv2d: weight len mismatch')
	}
	h_out := (h_in + 2 * c.pad_h - c.kh) / c.stride_h + 1
	w_out := (w_in + 2 * c.pad_w - c.kw) / c.stride_w + 1
	if h_out <= 0 || w_out <= 0 {
		return error('sd_unet_conv2d: non-positive output dims ${h_out}x${w_out}')
	}
	has_b := c.bias.len == c.out_ch
	mut out := []f32{len: c.out_ch * h_out * w_out}
	hw_in := h_in * w_in
	hw_out := h_out * w_out
	for oc := 0; oc < c.out_ch; oc++ {
		b_val := if has_b { f64(c.bias[oc]) } else { 0.0 }
		for oh := 0; oh < h_out; oh++ {
			for ow := 0; ow < w_out; ow++ {
				mut acc := b_val
				for ic := 0; ic < c.in_ch; ic++ {
					in_base := ic * hw_in
					w_ic := ((oc * c.in_ch) + ic) * c.kh * c.kw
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
							acc += f64(x[in_base + ih * w_in + iw]) * f64(c.weight[w_ic + kh * c.kw + kw])
						}
					}
				}
				out[oc * hw_out + oh * w_out + ow] = f32(acc)
			}
		}
	}
	return out, h_out, w_out
}

fn sd_unet_groupnorm_silu(x []f32, ch int, hw int, gn &SdUnetGroupNorm, num_groups int, eps f32, with_silu bool) ![]f32 {
	if x.len != ch * hw || gn.gamma.len != ch || gn.beta.len != ch || ch % num_groups != 0 {
		return error('sd_unet_groupnorm_silu: shape mismatch')
	}
	group_ch := ch / num_groups
	group_size := group_ch * hw
	eps64 := f64(eps)
	mut out := []f32{len: x.len}
	for g := 0; g < num_groups; g++ {
		c_start := g * group_ch
		mut sum := 0.0
		for c := c_start; c < c_start + group_ch; c++ {
			off := c * hw
			for p := 0; p < hw; p++ {
				sum += f64(x[off + p])
			}
		}
		mean := sum / f64(group_size)
		mut var := 0.0
		for c := c_start; c < c_start + group_ch; c++ {
			off := c * hw
			for p := 0; p < hw; p++ {
				d := f64(x[off + p]) - mean
				var += d * d
			}
		}
		inv := 1.0 / math.sqrt(var / f64(group_size) + eps64)
		for c := c_start; c < c_start + group_ch; c++ {
			off := c * hw
			ga := f64(gn.gamma[c])
			be := f64(gn.beta[c])
			for p := 0; p < hw; p++ {
				v := f32((f64(x[off + p]) - mean) * inv * ga + be)
				out[off + p] = if with_silu { sd_unet_silu_f32(v) } else { v }
			}
		}
	}
	return out
}

fn sd_unet_layernorm(x []f32, rows int, dim int, ln &SdUnetLayerNorm, eps f32) ![]f32 {
	if x.len != rows * dim || ln.gamma.len != dim || ln.beta.len != dim {
		return error('sd_unet_layernorm: shape mismatch')
	}
	eps64 := f64(eps)
	mut out := []f32{len: x.len}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut sum := 0.0
		for j := 0; j < dim; j++ {
			sum += f64(x[off + j])
		}
		mean := sum / f64(dim)
		mut var := 0.0
		for j := 0; j < dim; j++ {
			d := f64(x[off + j]) - mean
			var += d * d
		}
		inv := 1.0 / math.sqrt(var / f64(dim) + eps64)
		for j := 0; j < dim; j++ {
			out[off + j] = f32((f64(x[off + j]) - mean) * inv * f64(ln.gamma[j]) + f64(ln.beta[j]))
		}
	}
	return out
}

fn sd_unet_sinusoidal_embed(val f32, dim int) ![]f32 {
	if !is_finite_f32(val) || dim < 2 || dim % 2 != 0 {
		return error('sd_unet_sinusoidal_embed: invalid val or dim')
	}
	half := dim / 2
	log_max := math.log(10000.0)
	mut out := []f32{len: dim}
	for i := 0; i < half; i++ {
		freq := math.exp(-log_max * f64(i) / f64(half))
		arg := f64(val) * freq
		out[i] = f32(math.cos(arg))
		out[half + i] = f32(math.sin(arg))
	}
	return out
}

fn sd_unet_upsample_nearest_2x(x []f32, ch int, h int, w int) []f32 {
	oh := h * 2
	ow := w * 2
	mut out := []f32{len: ch * oh * ow}
	for c := 0; c < ch; c++ {
		in_c := c * h * w
		out_c := c * oh * ow
		for y := 0; y < oh; y++ {
			iy := y >> 1
			for xx := 0; xx < ow; xx++ {
				ix := xx >> 1
				out[out_c + y * ow + xx] = x[in_c + iy * w + ix]
			}
		}
	}
	return out
}

fn sd_unet_concat_channels(a []f32, ca int, b []f32, cb int, hw int) []f32 {
	mut out := []f32{cap: (ca + cb) * hw}
	out << a
	out << b
	return out
}

fn sd_unet_mha(q []f32, k []f32, v []f32, q_len int, kv_len int, num_heads int, head_dim int) ![]f32 {
	dim := num_heads * head_dim
	if q.len != q_len * dim || k.len != kv_len * dim || v.len != kv_len * dim {
		return error('sd_unet_mha: shape mismatch')
	}
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut out := []f32{len: q_len * dim}
	mut scores := []f64{len: kv_len}
	for hd := 0; hd < num_heads; hd++ {
		ho := hd * head_dim
		for qi := 0; qi < q_len; qi++ {
			qo := qi * dim + ho
			mut mx := -1e300
			for ki := 0; ki < kv_len; ki++ {
				ko := ki * dim + ho
				mut dot := 0.0
				for d := 0; d < head_dim; d++ {
					dot += f64(q[qo + d]) * f64(k[ko + d])
				}
				s := dot * scale
				scores[ki] = s
				if s > mx {
					mx = s
				}
			}
			mut sum_e := 0.0
			for ki := 0; ki < kv_len; ki++ {
				e := math.exp(scores[ki] - mx)
				scores[ki] = e
				sum_e += e
			}
			inv := 1.0 / sum_e
			oo := qi * dim + ho
			for d := 0; d < head_dim; d++ {
				mut acc := 0.0
				for ki := 0; ki < kv_len; ki++ {
					acc += scores[ki] * inv * f64(v[ki * dim + ho + d])
				}
				out[oo + d] = f32(acc)
			}
		}
	}
	return out
}

fn sd_unet_resnet_forward(x []f32, h_in int, w_in int, t_emb []f32, rn &SdUnetResnetWeights, cfg &SdUnetConfig) ![]f32 {
	hw := h_in * w_in
	mut h := sd_unet_groupnorm_silu(x, rn.in_ch, hw, &rn.norm1, cfg.num_groups, cfg.norm_eps,
		true)!
	h, _, _ = sd_unet_conv2d_forward(h, h_in, w_in, &rn.conv1)!

	mut t_silu := []f32{len: t_emb.len}
	for i, v in t_emb {
		t_silu[i] = sd_unet_silu_f32(v)
	}
	t_proj := sd_unet_linear_forward(t_silu, &rn.time_proj, 1, [])!
	for c := 0; c < rn.out_ch; c++ {
		tv := t_proj[c]
		off := c * hw
		for p := 0; p < hw; p++ {
			h[off + p] += tv
		}
	}

	h = sd_unet_groupnorm_silu(h, rn.out_ch, hw, &rn.norm2, cfg.num_groups, cfg.norm_eps, true)!
	h, _, _ = sd_unet_conv2d_forward(h, h_in, w_in, &rn.conv2)!

	shortcut := if rn.has_shortcut {
		sc, _, _ := sd_unet_conv2d_forward(x, h_in, w_in, &rn.conv_shortcut)!
		sc
	} else {
		x
	}
	mut out := []f32{len: h.len}
	for i := 0; i < h.len; i++ {
		out[i] = h[i] + shortcut[i]
	}
	return out
}

fn sd_unet_spatial_transformer_forward(x []f32, ch int, h_in int, w_in int, context []f32, ctx_len int, tr &SdUnetSpatialTransformerWeights, cfg &SdUnetConfig, key_prefix string, adapters []SdUnetLoraAdapter, active_loras []LoraUnit) ![]f32 {
	hw := h_in * w_in
	normed := sd_unet_groupnorm_silu(x, ch, hw, &tr.norm, cfg.num_groups, cfg.norm_eps, false)!
	proj_in, _, _ := sd_unet_conv2d_forward(normed, h_in, w_in, &tr.proj_in)!

	// NCHW [ch, hw] -> [hw, ch] sequence layout.
	mut seq := []f32{len: hw * ch}
	for p := 0; p < hw; p++ {
		for c := 0; c < ch; c++ {
			seq[p * ch + c] = proj_in[c * hw + p]
		}
	}
	num_heads, head_dim := cfg.resolve_attn_heads_and_dim(ch)!
	for bi, blk in tr.blocks {
		bp := '${key_prefix}.transformer_blocks.${bi}'
		// Self-attention
		n1 := sd_unet_layernorm(seq, hw, ch, &blk.norm1, cfg.norm_eps)!
		o1 := sd_unet_self_attn_with_tome(n1, hw, ch, &blk, num_heads, head_dim, bp, adapters,
			active_loras, cfg.token_merge_ratio)!
		for i := 0; i < seq.len; i++ {
			seq[i] += o1[i]
		}

		// Cross-attention
		n2 := sd_unet_layernorm(seq, hw, ch, &blk.norm2, cfg.norm_eps)!
		q2 := sd_unet_linear_forward(n2, &blk.attn2_q, hw, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn2.to_q'))!
		k2 := sd_unet_linear_forward(context, &blk.attn2_k, ctx_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn2.to_k'))!
		v2 := sd_unet_linear_forward(context, &blk.attn2_v, ctx_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn2.to_v'))!
		a2 := sd_unet_mha(q2, k2, v2, hw, ctx_len, num_heads, head_dim)!
		o2 := sd_unet_linear_forward(a2, &blk.attn2_o, hw, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn2.to_out'))!
		for i := 0; i < seq.len; i++ {
			seq[i] += o2[i]
		}

		// GEGLU feed-forward
		n3 := sd_unet_layernorm(seq, hw, ch, &blk.norm3, cfg.norm_eps)!
		vg := sd_unet_linear_forward(n3, &blk.ff_proj1, hw, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.ff.net.0'))!
		ff_dim := blk.ff_proj1.out_dim / 2
		mut act := []f32{len: hw * ff_dim}
		for r := 0; r < hw; r++ {
			src := r * (2 * ff_dim)
			dst := r * ff_dim
			for j := 0; j < ff_dim; j++ {
				act[dst + j] = vg[src + j] * sd_unet_gelu_f32(vg[src + ff_dim + j])
			}
		}
		fo := sd_unet_linear_forward(act, &blk.ff_proj2, hw, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.ff.net.2'))!
		for i := 0; i < seq.len; i++ {
			seq[i] += fo[i]
		}
	}

	// [hw, ch] -> NCHW [ch, hw]
	mut nchw := []f32{len: ch * hw}
	for c := 0; c < ch; c++ {
		for p := 0; p < hw; p++ {
			nchw[c * hw + p] = seq[p * ch + c]
		}
	}
	proj_out, _, _ := sd_unet_conv2d_forward(nchw, h_in, w_in, &tr.proj_out)!
	mut out := []f32{len: x.len}
	for i := 0; i < x.len; i++ {
		out[i] = x[i] + proj_out[i]
	}
	return out
}

fn sd_unet_time_embedding(cfg &SdUnetConfig, w &SdUnetWeights, timestep f32, pooled []f32, micro SdxlMicroCond) ![]f32 {
	t_in := sd_unet_sinusoidal_embed(timestep, w.time_mlp1.in_dim)!
	mut t_h := sd_unet_linear_forward(t_in, &w.time_mlp1, 1, [])!
	for i := 0; i < t_h.len; i++ {
		t_h[i] = sd_unet_silu_f32(t_h[i])
	}
	mut t_emb := sd_unet_linear_forward(t_h, &w.time_mlp2, 1, [])!

	if cfg.use_micro_cond {
		if pooled.len != cfg.pooled_dim {
			return error('sd_unet: pooled len=${pooled.len}, expected ${cfg.pooled_dim}')
		}
		sd_unet_assert_finite(pooled, 'pooled')!
		mut add_vec := []f32{cap: cfg.projection_dim}
		add_vec << pooled
		fields := [micro.orig_h, micro.orig_w, micro.crop_y, micro.crop_x, micro.target_h,
			micro.target_w]
		for fv in fields {
			if !is_finite_f32(fv) {
				return error('sd_unet: non-finite micro_cond field')
			}
			add_vec << sd_unet_sinusoidal_embed(fv, cfg.add_time_proj_dim)!
		}
		mut ah := sd_unet_linear_forward(add_vec, &w.add_linear1, 1, [])!
		for i := 0; i < ah.len; i++ {
			ah[i] = sd_unet_silu_f32(ah[i])
		}
		a_emb := sd_unet_linear_forward(ah, &w.add_linear2, 1, [])!
		for i := 0; i < t_emb.len; i++ {
			t_emb[i] += a_emb[i]
		}
	}
	return t_emb
}

// rgb_hwc_u8_to_nchw_f32 converts an HWC RGB u8 control map to normalized [0, 1] NCHW FP32.
pub fn rgb_hwc_u8_to_nchw_f32(rgb []u8, width int, height int) ![]f32 {
	if width <= 0 || height <= 0 {
		return error('rgb_hwc_u8_to_nchw_f32: invalid dims ${width}x${height}')
	}
	if rgb.len != width * height * 3 {
		return error('rgb_hwc_u8_to_nchw_f32: len=${rgb.len}, expected ${width * height * 3}')
	}
	hw := width * height
	mut out := []f32{len: 3 * hw}
	inv := f32(1.0 / 255.0)
	for p := 0; p < hw; p++ {
		out[p] = f32(rgb[p * 3]) * inv
		out[hw + p] = f32(rgb[p * 3 + 1]) * inv
		out[2 * hw + p] = f32(rgb[p * 3 + 2]) * inv
	}
	return out
}

// classic_controlnet_forward encodes a hint map and produces zero-conv down and mid residuals.
pub fn classic_controlnet_forward(cfg &SdUnetConfig, cn &ClassicControlNet, latent []f32, lat_h int, lat_w int, t_emb []f32, context []f32, ctx_len int, hint_nchw []f32, hint_h int, hint_w int) !([][]f32, []f32) {
	if cn.cond_embed_convs.len == 0 {
		return error('classic_controlnet ${cn.name}: empty cond_embed_convs')
	}
	sd_unet_assert_finite(hint_nchw, 'control_hint')!
	mut cond_feat := hint_nchw.clone()
	mut ch_h := hint_h
	mut ch_w := hint_w
	for ci, conv in cn.cond_embed_convs {
		cond_feat, ch_h, ch_w = sd_unet_conv2d_forward(cond_feat, ch_h, ch_w, &conv)!
		if ci < cn.cond_embed_convs.len - 1 {
			for i := 0; i < cond_feat.len; i++ {
				cond_feat[i] = sd_unet_silu_f32(cond_feat[i])
			}
		}
	}
	if ch_h != lat_h || ch_w != lat_w {
		return error('classic_controlnet ${cn.name}: hint output ${ch_h}x${ch_w} != latent ${lat_h}x${lat_w}')
	}

	mut h, mut cur_h, mut cur_w := sd_unet_conv2d_forward(latent, lat_h, lat_w, &cn.conv_in)!
	if cond_feat.len != h.len {
		return error('classic_controlnet ${cn.name}: hint channels mismatch conv_in output')
	}
	for i := 0; i < h.len; i++ {
		h[i] += cond_feat[i]
	}

	mut raw_down := [][]f32{}
	mut raw_dims := [][2]int{}
	raw_down << h.clone()
	raw_dims << [cur_h, cur_w]!

	for li, blk in cn.down_blocks {
		ch := cfg.block_channels[li]
		for ji, rn in blk.resnets {
			h = sd_unet_resnet_forward(h, cur_h, cur_w, t_emb, &rn, cfg)!
			if ji < blk.attentions.len {
				h = sd_unet_spatial_transformer_forward(h, ch, cur_h, cur_w, context, ctx_len,
					&blk.attentions[ji], cfg, 'ctrl.down_blocks.${li}.attentions.${ji}',
					[], [])!
			}
			raw_down << h.clone()
			raw_dims << [cur_h, cur_w]!
		}
		if blk.has_downsample {
			h, cur_h, cur_w = sd_unet_conv2d_forward(h, cur_h, cur_w, &blk.downsample)!
			raw_down << h.clone()
			raw_dims << [cur_h, cur_w]!
		}
	}

	h = sd_unet_resnet_forward(h, cur_h, cur_w, t_emb, &cn.mid_block.resnet1, cfg)!
	if cn.mid_block.has_attention {
		mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
		h = sd_unet_spatial_transformer_forward(h, mid_ch, cur_h, cur_w, context, ctx_len,
			&cn.mid_block.attention, cfg, 'ctrl.mid_block.attentions.0', [], [])!
	}
	h = sd_unet_resnet_forward(h, cur_h, cur_w, t_emb, &cn.mid_block.resnet2, cfg)!

	if raw_down.len != cn.down_zero_convs.len {
		return error('classic_controlnet ${cn.name}: down residual count mismatch')
	}
	mut down_res := [][]f32{len: raw_down.len}
	for k := 0; k < raw_down.len; k++ {
		z, _, _ := sd_unet_conv2d_forward(raw_down[k], raw_dims[k][0], raw_dims[k][1],
			&cn.down_zero_convs[k])!
		down_res[k] = z
	}
	mid_res, _, _ := sd_unet_conv2d_forward(h, cur_h, cur_w, &cn.mid_zero_conv)!
	return down_res, mid_res
}

// sd_unet_ddpm_sigmas builds the exact scaled-linear DDPM sigma schedule
// (beta_start=0.00085, beta_end=0.012, num_train_timesteps=1000):
//   alpha_bar_t = prod_{i=0..t} (1 - beta_i),  sigma_t = sqrt((1 - alpha_bar_t) / alpha_bar_t).
fn sd_unet_ddpm_sigmas() [1000]f64 {
	mut sigmas := [1000]f64{}
	sqrt_b0 := math.sqrt(0.00085)
	sqrt_b1 := math.sqrt(0.012)
	mut alpha_cumprod := 1.0
	for t := 0; t < 1000; t++ {
		sb := sqrt_b0 + (f64(t) / 999.0) * (sqrt_b1 - sqrt_b0)
		beta := sb * sb
		alpha_cumprod *= (1.0 - beta)
		sigmas[t] = math.sqrt((1.0 - alpha_cumprod) / alpha_cumprod)
	}
	return sigmas
}

const sd_unet_ddpm_sigma_table = sd_unet_ddpm_sigmas()

// sd_unet_sigma_to_timestep maps noise level sigma to the exact continuous DDPM
// timestep [0, 999] via binary search and log-sigma linear interpolation over
// the scaled-linear alpha_cumprod schedule (beta_start=0.00085, beta_end=0.012).
fn sd_unet_sigma_to_timestep(sigma f32) f32 {
	s := f64(sigma)
	if s <= sd_unet_ddpm_sigma_table[0] {
		return f32(0.0)
	}
	if s >= sd_unet_ddpm_sigma_table[999] {
		return f32(999.0)
	}
	mut lo := 0
	mut hi := 999
	for lo + 1 < hi {
		mid := (lo + hi) / 2
		if sd_unet_ddpm_sigma_table[mid] <= s {
			lo = mid
		} else {
			hi = mid
		}
	}
	log_lo := math.log(sd_unet_ddpm_sigma_table[lo])
	log_hi := math.log(sd_unet_ddpm_sigma_table[hi])
	log_s := math.log(s)
	w := if log_hi > log_lo { (log_s - log_lo) / (log_hi - log_lo) } else { 0.0 }
	return f32(f64(lo) + w)
}

// sd_unet_forward executes UNet2DConditionModel with optional SDXL micro-conditioning,
// non-destructive LoRAs, and multi-ControlNet residual injection.
pub fn sd_unet_forward(pipe &SdUnetPipeline, latent []f32, width int, height int, sigma f32, context []f32, ctx_len int, pooled []f32, micro SdxlMicroCond, lora_units []LoraUnit, control_units []ControlNetUnit, control_hints [][]f32, hint_h int, hint_w int, step_frac f32) ![]f32 {
	pipe.cfg.validate()!
	if width <= 0 || height <= 0 || ctx_len <= 0 {
		return error('sd_unet_forward: width, height, and ctx_len must be positive')
	}
	if !is_finite_f32(sigma) || sigma < 0.0 || !is_finite_f32(step_frac) {
		return error('sd_unet_forward: invalid sigma or step_frac')
	}
	if context.len != ctx_len * pipe.cfg.context_dim {
		return error('sd_unet_forward: context len=${context.len}, expected ${ctx_len * pipe.cfg.context_dim}')
	}
	if control_units.len != control_hints.len {
		return error('sd_unet_forward: control_units (${control_units.len}) != control_hints (${control_hints.len})')
	}
	sd_unet_assert_finite(latent, 'latent')!
	sd_unet_assert_finite(context, 'context')!

	// Precondition noisy latent for sigma-space stability.
	c_in := f32(1.0 / math.sqrt(f64(sigma) * f64(sigma) + 1.0))
	mut scaled_lat := []f32{len: latent.len}
	for i, v in latent {
		scaled_lat[i] = v * c_in
	}

	active_loras := active_loras_for_step(lora_units, step_frac)
	t_emb := sd_unet_time_embedding(&pipe.cfg, &pipe.weights, sd_unet_sigma_to_timestep(sigma),
		pooled, micro)!

	// Compute ControlNet residuals only for active units with non-zero weight.
	mut cn_downs := [][][]f32{len: control_units.len}
	mut cn_mids := [][]f32{len: control_units.len}
	for ui, unit in control_units {
		if !unit.enabled {
			continue
		}
		if !is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
			return error('sd_unet_forward: invalid controlnet weight ${unit.weight}')
		}
		if unit.weight == 0.0 || step_frac < unit.guidance_start || step_frac > unit.guidance_end {
			continue
		}
		mut found := false
		for cn in pipe.controlnets {
			if cn.name == unit.model {
				d_res, m_res := classic_controlnet_forward(&pipe.cfg, &cn, scaled_lat, height,
					width, t_emb, context, ctx_len, control_hints[ui], hint_h, hint_w)!
				cn_downs[ui] = d_res
				cn_mids[ui] = m_res
				found = true
				break
			}
		}
		if !found {
			return error('sd_unet_forward: controlnet ${unit.model} not registered')
		}
	}

	mut h, mut cur_h, mut cur_w := sd_unet_conv2d_forward(scaled_lat, height, width,
		&pipe.weights.conv_in)!
	mut down_res := [][]f32{}
	mut down_dims := [][2]int{}
	down_res << h.clone()
	down_dims << [cur_h, cur_w]!

	for li, blk in pipe.weights.down_blocks {
		ch := pipe.cfg.block_channels[li]
		for ji, rn in blk.resnets {
			h = sd_unet_resnet_forward(h, cur_h, cur_w, t_emb, &rn, &pipe.cfg)!
			if ji < blk.attentions.len {
				h = sd_unet_spatial_transformer_forward(h, ch, cur_h, cur_w, context, ctx_len,
					&blk.attentions[ji], &pipe.cfg, 'down_blocks.${li}.attentions.${ji}',
					pipe.lora_adapters, active_loras)!
			}
			down_res << h.clone()
			down_dims << [cur_h, cur_w]!
		}
		if blk.has_downsample {
			h, cur_h, cur_w = sd_unet_conv2d_forward(h, cur_h, cur_w, &blk.downsample)!
			down_res << h.clone()
			down_dims << [cur_h, cur_w]!
		}
	}

	// Bottleneck mid block.
	h = sd_unet_resnet_forward(h, cur_h, cur_w, t_emb, &pipe.weights.mid_block.resnet1, &pipe.cfg)!
	if pipe.weights.mid_block.has_attention {
		mid_ch := pipe.cfg.block_channels[pipe.cfg.block_channels.len - 1]
		h = sd_unet_spatial_transformer_forward(h, mid_ch, cur_h, cur_w, context, ctx_len,
			&pipe.weights.mid_block.attention, &pipe.cfg, 'mid_block.attentions.0',
			pipe.lora_adapters, active_loras)!
	}
	h = sd_unet_resnet_forward(h, cur_h, cur_w, t_emb, &pipe.weights.mid_block.resnet2, &pipe.cfg)!

	// Inject Classic Multi-ControlNet residuals onto down_res and mid output.
	if control_units.len > 0 {
		total_res := down_res.len + 1
		for k := 0; k < down_res.len; k++ {
			mut res_slices := [][]f32{}
			mut res_weights := []f32{}
			for ui, unit in control_units {
				if cn_downs[ui].len <= k {
					continue
				}
				eff := controlnet_effective_weight(unit, step_frac, k, total_res)
				res_slices << cn_downs[ui][k]
				res_weights << eff
			}
			if res_slices.len > 0 {
				accumulate_control_residuals_f32(mut down_res[k], res_slices, res_weights)!
			}
		}
		mut mid_slices := [][]f32{}
		mut mid_weights := []f32{}
		for ui, unit in control_units {
			if cn_mids[ui].len == 0 {
				continue
			}
			eff := controlnet_effective_weight(unit, step_frac, total_res - 1, total_res)
			mid_slices << cn_mids[ui]
			mid_weights << eff
		}
		if mid_slices.len > 0 {
			accumulate_control_residuals_f32(mut h, mid_slices, mid_weights)!
		}
	}

	// Up blocks with skip connections popped in reverse order.
	mut cur_ch := pipe.cfg.block_channels[pipe.cfg.block_channels.len - 1]
	for ui, blk in pipe.weights.up_blocks {
		level := pipe.cfg.block_channels.len - 1 - ui
		out_ch := pipe.cfg.block_channels[level]
		for ji, rn in blk.resnets {
			if down_res.len == 0 {
				return error('sd_unet_forward: skip connection underflow')
			}
			skip := down_res.pop()
			sd := down_dims.pop()
			if sd[0] != cur_h || sd[1] != cur_w {
				return error('sd_unet_forward: skip spatial mismatch ${sd[0]}x${sd[1]} vs ${cur_h}x${cur_w}')
			}
			skip_ch := skip.len / (cur_h * cur_w)
			cat := if ui < 2 && !spectral_balance_is_unity(pipe.cfg.spectral_balance) {
				hb, sk := spectral_balance_pair_any_ch(h, cur_ch, skip, skip_ch, cur_h, cur_w,
					pipe.cfg.spectral_balance, ui)!
				sd_unet_concat_channels(hb, cur_ch, sk, skip_ch, cur_h * cur_w)
			} else {
				sd_unet_concat_channels(h, cur_ch, skip, skip_ch, cur_h * cur_w)
			}
			h = sd_unet_resnet_forward(cat, cur_h, cur_w, t_emb, &rn, &pipe.cfg)!
			cur_ch = out_ch
			if ji < blk.attentions.len {
				h = sd_unet_spatial_transformer_forward(h, cur_ch, cur_h, cur_w, context, ctx_len,
					&blk.attentions[ji], &pipe.cfg, 'up_blocks.${ui}.attentions.${ji}',
					pipe.lora_adapters, active_loras)!
			}
		}
		if blk.has_upsample {
			if down_dims.len == 0 {
				return error('sd_unet_forward: skip underflow before up.${ui}')
			}
			sd_next := down_dims.last()
			up_raw := sd_unet_upsample_nearest_2x(h, cur_ch, cur_h, cur_w)
			up, al_h, al_w := maybe_crop_upsample_f32_cpu(up_raw, 1, cur_ch, cur_h * 2,
				cur_w * 2, sd_next[0], sd_next[1], 'sd_unet_forward.up.${ui}')!
			h, cur_h, cur_w = sd_unet_conv2d_forward(up, al_h, al_w, &blk.upsample)!
		}
	}
	if down_res.len != 0 {
		return error('sd_unet_forward: unconsumed skip connections (${down_res.len})')
	}

	normed_out := sd_unet_groupnorm_silu(h, cur_ch, cur_h * cur_w, &pipe.weights.norm_out,
		pipe.cfg.num_groups, pipe.cfg.norm_eps, true)!
	eps_out, _, _ := sd_unet_conv2d_forward(normed_out, cur_h, cur_w, &pipe.weights.conv_out)!
	sd_unet_assert_finite(eps_out, 'eps_out')!
	return eps_out
}

// sd_unet_denoise_step_rescaled executes one CFG-guided Euler step with explicit variance rescaling phi.
pub fn sd_unet_denoise_step_rescaled(pipe &SdUnetPipeline, latent []f32, width int, height int, sigma f32, sigma_next f32, cfg_scale f32, rescale_phi f32, pos_context []f32, pos_ctx_len int, pos_pooled []f32, neg_context []f32, neg_ctx_len int, neg_pooled []f32, micro SdxlMicroCond, lora_units []LoraUnit, control_units []ControlNetUnit, control_hints [][]f32, hint_h int, hint_w int, step_frac f32) ![]f32 {
	if !is_finite_f32(sigma) || !is_finite_f32(sigma_next) || !is_finite_f32(cfg_scale) {
		return error('sd_unet_denoise_step: non-finite sigma or cfg_scale')
	}
	validate_rescale_phi(rescale_phi)!
	mut sample64 := []f64{len: latent.len}
	for i, v in latent {
		sample64[i] = f64(v)
	}
	eval_guided := fn [pipe, width, height, cfg_scale, rescale_phi, pos_context, pos_ctx_len, pos_pooled, neg_context, neg_ctx_len, neg_pooled, micro, lora_units, control_units, control_hints, hint_h, hint_w, step_frac] (in64 []f64, sig f64) ![]f64 {
		mut lat32 := []f32{len: in64.len}
		for i, v in in64 {
			lat32[i] = f32(v)
		}
		cond_eps := sd_unet_forward(pipe, lat32, width, height, f32(sig), pos_context,
			pos_ctx_len, pos_pooled, micro, lora_units, control_units, control_hints, hint_h,
			hint_w, step_frac)!
		if cfg_scale == 1.0 {
			mut g := []f64{len: cond_eps.len}
			for i, v in cond_eps {
				g[i] = f64(v)
			}
			return g
		}
		uncond_eps := sd_unet_forward(pipe, lat32, width, height, f32(sig), neg_context,
			neg_ctx_len, neg_pooled, micro, lora_units, control_units, control_hints, hint_h,
			hint_w, step_frac)!
		mut uncond64 := []f64{len: uncond_eps.len}
		mut cond64 := []f64{len: cond_eps.len}
		for i := 0; i < cond_eps.len; i++ {
			uncond64[i] = f64(uncond_eps[i])
			cond64[i] = f64(cond_eps[i])
		}
		return cfg_combine_f64(uncond64, cond64, f64(cfg_scale), f64(rescale_phi))
	}
	guided := if pipe.edm_precond && sigma > 0.0 {
		apply_precond_denoiser_f64(sample64, f64(sigma), 0.5, eval_guided)!
	} else {
		eval_guided(sample64, f64(sigma))!
	}
	next64 := flow_euler_step_f64(sample64, guided, f64(sigma), f64(sigma_next))!
	mut out := []f32{len: next64.len}
	for i, v in next64 {
		fv := f32(v)
		if !is_finite_f32(fv) {
			return error('sd_unet_denoise_step: non-finite output at index ${i}')
		}
		out[i] = fv
	}
	return out
}

// run_sd_unet_denoising runs a full deterministic Karras or DDIM UNet loop with optional
// img2img denoise strength and inpaint mask blending.
pub fn run_sd_unet_denoising(pipe &SdUnetPipeline, params SdUnetDenoiseParams) !SdUnetDenoiseResult {
	pipe.cfg.validate()!
	if params.steps < 1 || params.steps > 1000 {
		return error('run_sd_unet_denoising: steps=${params.steps} out of bounds [1, 1000]')
	}
	if !is_finite_f32(params.denoise) || params.denoise <= 0.0 || params.denoise > 1.0 {
		return error('run_sd_unet_denoising: denoise must be finite in (0.0, 1.0]')
	}
	if params.scheduler != .karras && params.scheduler != .ddim {
		return error('run_sd_unet_denoising: unsupported scheduler ${params.scheduler}')
	}
	stride := 1 << (pipe.cfg.block_channels.len - 1)
	if params.width <= 0 || params.height <= 0 || params.width % stride != 0
		|| params.height % stride != 0 {
		return error('run_sd_unet_denoising: latent ${params.width}x${params.height} must be divisible by ${stride}')
	}
	hw := params.height * params.width
	latent_elems := pipe.cfg.in_channels * hw
	sigmas := build_sigmas(params.scheduler, params.steps, hw)!

	start_idx := if params.denoise >= 1.0 {
		0
	} else {
		raw_start := int(math.floor(f64(1.0 - params.denoise) * f64(params.steps)))
		if raw_start >= params.steps {
			params.steps - 1
		} else {
			raw_start
		}
	}

	has_mask := params.inpaint_mask.len > 0
	if has_mask {
		if params.inpaint_mask.len != hw {
			return error('run_sd_unet_denoising: inpaint_mask len=${params.inpaint_mask.len}, expected ${hw}')
		}
		if params.init_latent.len != latent_elems {
			return error('run_sd_unet_denoising: inpaint requires init_latent')
		}
		sd_unet_assert_finite(params.inpaint_mask, 'inpaint_mask')!
	}

	noise := philox_randn_f32(params.seed, latent_elems)
	mut latent := []f32{len: latent_elems}
	if params.init_latent.len > 0 {
		if params.init_latent.len != latent_elems {
			return error('run_sd_unet_denoising: init_latent len=${params.init_latent.len}, expected ${latent_elems}')
		}
		sd_unet_assert_finite(params.init_latent, 'init_latent')!
		s0 := f64(sigmas[start_idx])
		for i := 0; i < latent_elems; i++ {
			latent[i] = f32(f64(params.init_latent[i]) + s0 * f64(noise[i]))
		}
	} else {
		s0 := f64(sigmas[start_idx])
		for i := 0; i < latent_elems; i++ {
			latent[i] = f32(s0 * f64(noise[i]))
		}
	}

	mut steps_run := 0
	mut ms_state := MultistepSolverState{}
	mut prev_d := []f64{}
	mut prev_sigma := 0.0
	for i := start_idx; i < params.steps; i++ {
		step_frac := f32(i) / f32(params.steps)
		sigma := sigmas[i]
		sigma_next := sigmas[i + 1]
		if params.sampler in [.heun, .dpmpp_2m, .unipc] {
			mut s64 := []f64{len: latent.len}
			for j, v in latent {
				s64[j] = f64(v)
			}
			pred_next32 := sd_unet_denoise_step_rescaled(pipe, latent, params.width, params.height,
				f32(sigma), f32(sigma_next), params.cfg_scale, params.rescale_phi,
				params.pos_context, params.pos_ctx_len, params.pos_pooled, params.neg_context,
				params.neg_ctx_len, params.neg_pooled, params.micro_cond, params.lora_units,
				params.control_units, params.control_hints, params.hint_h, params.hint_w,
				step_frac)!
			mut v1 := []f64{len: latent.len}
			if sigma != sigma_next {
				inv_dt := 1.0 / (sigma_next - sigma)
				for j := 0; j < latent.len; j++ {
					v1[j] = (f64(pred_next32[j]) - s64[j]) * inv_dt
				}
			}
			mut next64 := s64.clone()
			match params.sampler {
				.heun {
					mut v2 := v1.clone()
					if sigma_next > 0.0 {
						c2 := sd_unet_forward(pipe, pred_next32, params.width, params.height,
							f32(sigma_next), params.pos_context, params.pos_ctx_len,
							params.pos_pooled, params.micro_cond, params.lora_units,
							params.control_units, params.control_hints, params.hint_h,
							params.hint_w, step_frac)!
						for j, vv in c2 {
							v2[j] = f64(vv)
						}
					}
					next64 = heun_predictor_corrector_step_f64(s64, v1, v2, sigma, sigma_next)!
				}
				.dpmpp_2m {
					x0 := convert_pred_to_x0_f64(s64, v1, sigma, .eps)!
					_ = ms_state.current_order()
					a_s := 1.0 / math.sqrt(1.0 + sigma * sigma)
					a_t := 1.0 / math.sqrt(1.0 + sigma_next * sigma_next)
					next64 = ms_state.step_f64(s64, x0, a_s, math.max(1e-6, sigma), a_t,
						sigma_next)!
				}
				.unipc {
					d0 := convert_pred_to_x0_f64(s64, v1, sigma, .eps)!
					mut dn := d0.clone()
					if sigma_next > 0.0 {
						c2 := sd_unet_forward(pipe, pred_next32, params.width, params.height,
							f32(sigma_next), params.pos_context, params.pos_ctx_len,
							params.pos_pooled, params.micro_cond, params.lora_units,
							params.control_units, params.control_hints, params.hint_h,
							params.hint_w, step_frac)!
						mut v2 := []f64{len: c2.len}
						for j, vv in c2 {
							v2[j] = f64(vv)
						}
						mut p64 := []f64{len: pred_next32.len}
						for j, pv in pred_next32 {
							p64[j] = f64(pv)
						}
						dn = convert_pred_to_x0_f64(p64, v2, sigma_next, .eps)!
					}
					next64 = unipc_corrector_step_f64(s64, d0, prev_d, dn, sigma, sigma_next,
						prev_sigma)!
					prev_d = d0.clone()
					prev_sigma = sigma
				}
				else {}
			}
			for j, nv in next64 {
				latent[j] = f32(nv)
			}
		} else {
			latent = sd_unet_denoise_step_rescaled(pipe, latent, params.width, params.height,
				f32(sigma), f32(sigma_next), params.cfg_scale, params.rescale_phi,
				params.pos_context, params.pos_ctx_len, params.pos_pooled, params.neg_context,
				params.neg_ctx_len, params.neg_pooled, params.micro_cond, params.lora_units,
				params.control_units, params.control_hints, params.hint_h, params.hint_w,
				step_frac)!
		}
		if has_mask {
			for c := 0; c < pipe.cfg.in_channels; c++ {
				off := c * hw
				for p := 0; p < hw; p++ {
					m := f64(params.inpaint_mask[p])
					known := f64(params.init_latent[off + p]) + sigma_next * f64(noise[off + p])
					latent[off + p] = f32(m * f64(latent[off + p]) + (1.0 - m) * known)
				}
			}
		}
		steps_run++
	}
	return SdUnetDenoiseResult{
		latent:    latent
		width:     params.width
		height:    params.height
		sigmas:    sigmas
		steps_run: steps_run
	}
}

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
pub fn init_classic_controlnet_deterministic(cfg SdUnetConfig, name string, seed u64, hint_strides []int, zero_conv_scale f32) !ClassicControlNet {
	cfg.validate()!
	if name.trim_space().len == 0 {
		return error('init_classic_controlnet_deterministic: name must not be empty')
	}
	if hint_strides.len == 0 {
		return error('init_classic_controlnet_deterministic: hint_strides must not be empty')
	}
	conv_in, down_blocks, mid_block, res_chs := sd_unet_det_encoder(&cfg, seed)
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
