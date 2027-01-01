module cpu_arch

import math
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.guidance

// Sd35Config defines the structural dimensions of a joint dual-stream MMDiT backbone.
pub struct Sd35Config {
pub:
	variant               string = 'large'
	depth                 int    = 38
	hidden_size           int    = 2432
	num_heads             int    = 38
	head_dim              int    = 64
	patch_size            int    = 2
	in_channels           int    = 16
	out_channels          int    = 16
	joint_attention_dim   int    = 4096
	pooled_projection_dim int    = 2048
	time_freq_dim         int    = 256
	mlp_ratio             f32    = 4.0
	mlp_hidden_override   int
	dual_attention_layers []int
	pos_embed_max_size    int = 192
	norm_eps              f32 = 1e-6
	qk_norm_eps           f32 = 1e-6
	is_turbo              bool
}

// sd35_large_config returns the canonical large SD3.5 MMDiT configuration.
pub fn sd35_large_config() Sd35Config {
	return Sd35Config{
		variant:               'large'
		depth:                 38
		hidden_size:           2432
		num_heads:             38
		head_dim:              64
		patch_size:            2
		in_channels:           16
		out_channels:          16
		joint_attention_dim:   4096
		pooled_projection_dim: 2048
		time_freq_dim:         256
		mlp_ratio:             4.0
		dual_attention_layers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
		pos_embed_max_size:    192
		norm_eps:              1e-6
		qk_norm_eps:           1e-6
		is_turbo:              false
	}
}

// sd35_medium_config returns the canonical medium SD3.5 MMDiT configuration.
pub fn sd35_medium_config() Sd35Config {
	return Sd35Config{
		variant:               'medium'
		depth:                 24
		hidden_size:           1536
		num_heads:             24
		head_dim:              64
		patch_size:            2
		in_channels:           16
		out_channels:          16
		joint_attention_dim:   4096
		pooled_projection_dim: 2048
		time_freq_dim:         256
		mlp_ratio:             4.0
		dual_attention_layers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
		pos_embed_max_size:    192
		norm_eps:              1e-6
		qk_norm_eps:           1e-6
		is_turbo:              false
	}
}

// sd35_turbo_config returns the canonical distilled turbo SD3.5 MMDiT configuration.
pub fn sd35_turbo_config() Sd35Config {
	return Sd35Config{
		variant:               'turbo'
		depth:                 38
		hidden_size:           2432
		num_heads:             38
		head_dim:              64
		patch_size:            2
		in_channels:           16
		out_channels:          16
		joint_attention_dim:   4096
		pooled_projection_dim: 2048
		time_freq_dim:         256
		mlp_ratio:             4.0
		dual_attention_layers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
		pos_embed_max_size:    192
		norm_eps:              1e-6
		qk_norm_eps:           1e-6
		is_turbo:              true
	}
}

// validate checks internal consistency of an Sd35Config.
pub fn (cfg Sd35Config) validate() ! {
	if cfg.depth < 1 {
		return error('sd35 config: depth must be >= 1, got ${cfg.depth}')
	}
	if cfg.hidden_size < 1 || cfg.num_heads < 1 || cfg.head_dim < 1 {
		return error('sd35 config: hidden_size, num_heads, and head_dim must be >= 1')
	}
	if cfg.hidden_size != cfg.num_heads * cfg.head_dim {
		return error('sd35 config: hidden_size (${cfg.hidden_size}) != num_heads * head_dim (${cfg.num_heads * cfg.head_dim})')
	}
	if cfg.patch_size < 1 {
		return error('sd35 config: patch_size must be >= 1')
	}
	if cfg.in_channels < 1 || cfg.out_channels < 1 {
		return error('sd35 config: in_channels and out_channels must be >= 1')
	}
	if cfg.joint_attention_dim < 1 || cfg.pooled_projection_dim < 1 {
		return error('sd35 config: conditioning dims must be >= 1')
	}
	if cfg.time_freq_dim < 2 || cfg.time_freq_dim % 2 != 0 {
		return error('sd35 config: time_freq_dim must be even and >= 2, got ${cfg.time_freq_dim}')
	}
	if cfg.mlp_hidden_override < 0 {
		return error('sd35 config: mlp_hidden_override must be >= 0')
	}
	if cfg.mlp_hidden_override == 0 && (!core.is_finite_f32(cfg.mlp_ratio) || cfg.mlp_ratio <= 0.0) {
		return error('sd35 config: mlp_ratio must be finite and > 0')
	}
	if !core.is_finite_f32(cfg.norm_eps) || cfg.norm_eps <= 0.0 || !core.is_finite_f32(cfg.qk_norm_eps)
		|| cfg.qk_norm_eps <= 0.0 {
		return error('sd35 config: norm eps values must be finite and > 0')
	}
	if cfg.pos_embed_max_size < 1 {
		return error('sd35 config: pos_embed_max_size must be >= 1')
	}
	for idx in cfg.dual_attention_layers {
		if idx < 0 || idx >= cfg.depth {
			return error('sd35 config: dual_attention_layers index ${idx} out of [0, ${cfg.depth})')
		}
	}
}

pub fn (cfg Sd35Config) mlp_dim() int {
	if cfg.mlp_hidden_override > 0 {
		return cfg.mlp_hidden_override
	}
	return int(math.round(f64(cfg.hidden_size) * f64(cfg.mlp_ratio)))
}

pub fn (cfg Sd35Config) has_dual_attn(layer_idx int) bool {
	for idx in cfg.dual_attention_layers {
		if idx == layer_idx {
			return true
		}
	}
	return false
}

// Sd35Linear stores a row-major linear projection weight [out_dim, in_dim] and optional bias [out_dim].
pub struct Sd35Linear {
pub:
	weight  []f32
	bias    []f32
	in_dim  int
	out_dim int
}

// Sd35JointBlockWeights stores parameters for one dual-stream joint MMDiT block.
pub struct Sd35JointBlockWeights {
pub:
	has_dual_attn bool
	img_ada_proj  Sd35Linear
	txt_ada_proj  Sd35Linear
	img_qkv       Sd35Linear
	img_q_norm    []f32
	img_k_norm    []f32
	img_proj      Sd35Linear
	txt_qkv       Sd35Linear
	txt_q_norm    []f32
	txt_k_norm    []f32
	txt_proj      Sd35Linear
	dual_qkv      Sd35Linear
	dual_q_norm   []f32
	dual_k_norm   []f32
	dual_proj     Sd35Linear
	img_mlp_fc1   Sd35Linear
	img_mlp_fc2   Sd35Linear
	txt_mlp_fc1   Sd35Linear
	txt_mlp_fc2   Sd35Linear
}

// Sd35ModelWeights holds host-side FP32 parameters for an SD3.5 MMDiT network.
pub struct Sd35ModelWeights {
pub:
	patch_proj     Sd35Linear
	context_proj   Sd35Linear
	time_mlp1      Sd35Linear
	time_mlp2      Sd35Linear
	pooled_mlp1    Sd35Linear
	pooled_mlp2    Sd35Linear
	blocks         []Sd35JointBlockWeights
	final_ada_proj Sd35Linear
	final_proj     Sd35Linear
}

// Sd35LoraAdapter maps canonical module paths to host-side RuntimeLoraLayer entries.
pub struct Sd35LoraAdapter {
pub:
	name   string
	layers map[string]core.RuntimeLoraLayer
}

// Sd35ControlNet stores MMDiT-style control encoder blocks with zero-initialized output projections.
pub struct Sd35ControlNet {
pub:
	name           string
	control_proj   Sd35Linear
	blocks         []Sd35JointBlockWeights
	zero_out_projs []Sd35Linear
}

// Sd35Pipeline binds a validated config, base model weights, optional LoRAs, and ControlNets.
pub struct Sd35Pipeline {
pub:
	cfg           Sd35Config
	weights       Sd35ModelWeights
	lora_adapters []Sd35LoraAdapter
	controlnets   []Sd35ControlNet
	rescale_phi   f32
	edm_precond   bool
}

// Sd35DenoiseParams configures an end-to-end SD3.5 Flow-Match denoising run.
pub struct Sd35DenoiseParams {
pub:
	width                int
	height               int
	steps                int
	cfg_scale            f32 = 1.0
	rescale_phi          f32
	denoise              f32                = 1.0
	scheduler            core.SchedulerKind = .flow_match
	sampler              core.SamplerKind   = .euler
	seed                 u64
	pos_context          []f32
	pos_txt_len          int
	pos_pooled           []f32
	neg_context          []f32
	neg_txt_len          int
	neg_pooled           []f32
	init_latent          []f32
	lora_units           []core.LoraUnit
	control_units        []core.ControlNetUnit
	control_maps         [][]f32
	t2i_adapter          &cpu_arch_te.SpatialHintAdapter = unsafe { nil }
	t2i_hint             []f32
	t2i_hint_h           int
	t2i_hint_w           int
	t2i_features         [][]f32
	t2i_scale            f32 = 1.0
	ip_encoder           &cpu_arch_te.VisualEncoderWeights   = unsafe { nil }
	ip_adapter           &cpu_arch_te.VisualConditionAdapter = unsafe { nil }
	ip_image             []f32
	ip_layer_idx         int
	ip_q                 []f32
	ip_k_txt             []f32
	ip_v_txt             []f32
	ip_q_len             int
	ip_num_heads         int
	ip_head_dim          int
	ip_scale             f32
	control_rank         &cpu_arch_te.ControlRankAdapter = unsafe { nil }
	control_rank_hint    []f32
	control_rank_h       int
	control_rank_w       int
	control_rank_key     string
	control_rank_x       []f32
	control_rank_base    []f32
	control_rank_rows    int
	control_rank_in_dim  int
	control_rank_out_dim int
	control_rank_scale   f32 = 1.0
}

// Sd35DenoiseResult captures the denoised latent, sigma schedule trace, and any
// optional T2I/IP/Control-LoRA adapter outputs produced during the run.
pub struct Sd35DenoiseResult {
pub:
	latent           []f32
	width            int
	height           int
	sigmas           []f64
	steps_run        int
	t2i_features     [][]f32
	ip_attn_out      []f32
	control_rank_out []f32
}

struct Sd35OptionalAdapterOutputs {
	t2i_features     [][]f32
	ip_attn_out      []f32
	control_rank_out []f32
}

// sd35_apply_optional_cpu_adapters executes any attached CPU T2I, IP, or
// Control-LoRA adapters using real caller-supplied tensors (zero overhead when
// all adapter pointers are nil, fail-fast on missing or mismatched inputs).
fn sd35_apply_optional_cpu_adapters(params &Sd35DenoiseParams) !Sd35OptionalAdapterOutputs {
	has_t2i := params.t2i_adapter != unsafe { nil }
	has_ip := params.ip_adapter != unsafe { nil } || params.ip_encoder != unsafe { nil }
	has_cr := params.control_rank != unsafe { nil }
	if !has_t2i && !has_ip && !has_cr {
		return Sd35OptionalAdapterOutputs{}
	}
	mut t2i_out := [][]f32{}
	if has_t2i {
		if params.t2i_hint.len == 0 || params.t2i_hint_h <= 0 || params.t2i_hint_w <= 0
			|| params.t2i_features.len == 0 {
			return error('run_sd35_denoising: t2i_adapter requires non-empty t2i_hint, valid dims, and t2i_features')
		}
		t2i_out = [][]f32{len: params.t2i_features.len}
		for i, fm in params.t2i_features {
			t2i_out[i] = []f32{len: fm.len}
			copy(mut t2i_out[i], fm)
		}
		fmaps := cpu_arch_te.apply_t2i_adapter_cpu_f32(params.t2i_adapter, params.t2i_hint, 1,
			params.t2i_hint_h, params.t2i_hint_w, mut t2i_out, params.t2i_scale)!
		for i, fm in fmaps {
			sd35_assert_all_finite(fm.data, 't2i_fmap[${i}]')!
			sd35_assert_all_finite(t2i_out[i], 't2i_features[${i}]')!
		}
	}
	mut ip_out := []f32{}
	if has_ip {
		if params.ip_encoder == unsafe { nil } || params.ip_adapter == unsafe { nil } {
			return error('run_sd35_denoising: IP adapter requires both ip_encoder and ip_adapter')
		}
		k_txt := if params.ip_k_txt.len > 0 { params.ip_k_txt } else { params.pos_context }
		v_txt := if params.ip_v_txt.len > 0 { params.ip_v_txt } else { params.pos_context }
		if params.ip_image.len == 0 || params.ip_q.len == 0 || k_txt.len == 0 || v_txt.len == 0
			|| params.ip_q_len <= 0 || params.pos_txt_len <= 0 || params.ip_num_heads <= 0
			|| params.ip_head_dim <= 0 {
			return error('run_sd35_denoising: ip_adapter requires real image, q, k_txt/v_txt, and positive dims')
		}
		ip_out = cpu_arch_te.apply_ip_adapter_cpu_f32(params.ip_encoder, params.ip_adapter, params.ip_image,
			params.ip_layer_idx, params.ip_q, k_txt, v_txt, params.ip_q_len, params.pos_txt_len,
			params.ip_num_heads, params.ip_head_dim, params.ip_scale)!
		sd35_assert_all_finite(ip_out, 'ip_attn_out')!
	}
	mut cr_out := []f32{}
	if has_cr {
		cr_x := if params.control_rank_x.len > 0 {
			params.control_rank_x
		} else {
			params.pos_context
		}
		if params.control_rank_hint.len == 0 || params.control_rank_h <= 0
			|| params.control_rank_w <= 0 || params.control_rank_key.len == 0 || cr_x.len == 0
			|| params.control_rank_base.len == 0 || params.control_rank_rows <= 0
			|| params.control_rank_in_dim <= 0 || params.control_rank_out_dim <= 0 {
			return error('run_sd35_denoising: control_rank requires real hint, target key, x, base out, and positive dims')
		}
		cr_out = params.control_rank_base.clone()
		hint_out, _, _, _ := cpu_arch_te.apply_control_rank_cpu_f32(params.control_rank,
			params.control_rank_hint, 1, params.control_rank_h, params.control_rank_w,
			params.control_rank_key, cr_x, mut cr_out, params.control_rank_rows,
			params.control_rank_in_dim, params.control_rank_out_dim, params.control_rank_scale)!
		sd35_assert_all_finite(hint_out, 'control_rank_hint_out')!
		sd35_assert_all_finite(cr_out, 'control_rank_out')!
	}
	return Sd35OptionalAdapterOutputs{
		t2i_features:     t2i_out
		ip_attn_out:      ip_out
		control_rank_out: cr_out
	}
}

fn sd35_assert_all_finite(buf []f32, label string) ! {
	for i, v in buf {
		if !core.is_finite_f32(v) {
			return error('sd35: non-finite value in ${label} at index ${i}')
		}
	}
}

fn sd35_silu_f32(x f32) f32 {
	xf := f64(x)
	return f32(xf / (1.0 + math.exp(-xf)))
}

fn sd35_gelu_tanh_f32(x f32) f32 {
	xf := f64(x)
	k := math.sqrt(2.0 / math.pi)
	inner := k * (xf + 0.044715 * xf * xf * xf)
	return f32(0.5 * xf * (1.0 + math.tanh(inner)))
}

fn sd35_linear_forward(x []f32, w &Sd35Linear, rows int, loras []core.RuntimeLoraLayer) ![]f32 {
	if rows < 0 || w.in_dim <= 0 || w.out_dim <= 0 {
		return error('sd35_linear_forward: invalid dims rows=${rows} in=${w.in_dim} out=${w.out_dim}')
	}
	if x.len != rows * w.in_dim {
		return error('sd35_linear_forward: x len=${x.len}, expected ${rows * w.in_dim}')
	}
	if w.weight.len != w.out_dim * w.in_dim {
		return error('sd35_linear_forward: weight len=${w.weight.len}, expected ${w.out_dim * w.in_dim}')
	}
	if w.bias.len != 0 && w.bias.len != w.out_dim {
		return error('sd35_linear_forward: bias len=${w.bias.len}, expected ${w.out_dim}')
	}
	mut out := []f32{len: rows * w.out_dim}
	has_bias := w.bias.len == w.out_dim
	for r := 0; r < rows; r++ {
		x_off := r * w.in_dim
		o_off := r * w.out_dim
		for o := 0; o < w.out_dim; o++ {
			w_off := o * w.in_dim
			mut acc := if has_bias { f64(w.bias[o]) } else { f64(0.0) }
			for i := 0; i < w.in_dim; i++ {
				acc += f64(x[x_off + i]) * f64(w.weight[w_off + i])
			}
			out[o_off + o] = f32(acc)
		}
	}
	if loras.len > 0 {
		core.apply_lora_stack_cpu_f32(x, mut out, rows, w.in_dim, w.out_dim, loras)!
	}
	return out
}

fn sd35_collect_loras(adapters []Sd35LoraAdapter, active_units []core.LoraUnit, key string) []core.RuntimeLoraLayer {
	if adapters.len == 0 || active_units.len == 0 {
		return []core.RuntimeLoraLayer{}
	}
	mut stack := []core.RuntimeLoraLayer{}
	for u in active_units {
		for ad in adapters {
			if ad.name != u.name {
				continue
			}
			if layer := ad.layers[key] {
				stack << core.RuntimeLoraLayer{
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

fn sd35_layernorm_no_affine(x []f32, rows int, dim int, eps f32) ![]f32 {
	if x.len != rows * dim || rows < 0 || dim <= 0 {
		return error('sd35_layernorm_no_affine: invalid shape')
	}
	mut out := []f32{len: x.len}
	eps64 := f64(eps)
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
		inv_std := 1.0 / math.sqrt(var / f64(dim) + eps64)
		for j := 0; j < dim; j++ {
			out[off + j] = f32((f64(x[off + j]) - mean) * inv_std)
		}
	}
	return out
}

fn sd35_adaln_modulate(x []f32, shift []f32, scale []f32, rows int, dim int, eps f32) ![]f32 {
	normed := sd35_layernorm_no_affine(x, rows, dim, eps)!
	if shift.len != dim || scale.len != dim {
		return error('sd35_adaln_modulate: shift/scale len mismatch')
	}
	mut out := []f32{len: x.len}
	for r := 0; r < rows; r++ {
		off := r * dim
		for j := 0; j < dim; j++ {
			out[off + j] = f32((1.0 + f64(scale[j])) * f64(normed[off + j]) + f64(shift[j]))
		}
	}
	return out
}

fn sd35_add_gated(residual []f32, delta []f32, gate []f32, rows int, dim int) ![]f32 {
	if residual.len != rows * dim || delta.len != rows * dim || gate.len != dim {
		return error('sd35_add_gated: shape mismatch')
	}
	mut out := []f32{len: residual.len}
	for r := 0; r < rows; r++ {
		off := r * dim
		for j := 0; j < dim; j++ {
			out[off + j] = f32(f64(residual[off + j]) + f64(gate[j]) * f64(delta[off + j]))
		}
	}
	return out
}

fn sd35_rmsnorm_heads_inplace(mut qk []f32, weight []f32, rows int, num_heads int, head_dim int, eps f32) ! {
	hidden := num_heads * head_dim
	if qk.len != rows * hidden || weight.len != head_dim {
		return error('sd35_rmsnorm_heads_inplace: shape mismatch')
	}
	eps64 := f64(eps)
	for r := 0; r < rows; r++ {
		row_off := r * hidden
		for h := 0; h < num_heads; h++ {
			off := row_off + h * head_dim
			mut ss := 0.0
			for d := 0; d < head_dim; d++ {
				v := f64(qk[off + d])
				ss += v * v
			}
			inv := 1.0 / math.sqrt(ss / f64(head_dim) + eps64)
			for d := 0; d < head_dim; d++ {
				qk[off + d] = f32(f64(qk[off + d]) * inv * f64(weight[d]))
			}
		}
	}
}

fn sd35_split_qkv(qkv []f32, rows int, hidden int) ([]f32, []f32, []f32) {
	mut q := []f32{len: rows * hidden}
	mut k := []f32{len: rows * hidden}
	mut v := []f32{len: rows * hidden}
	stride := 3 * hidden
	for r := 0; r < rows; r++ {
		src := r * stride
		dst := r * hidden
		for j := 0; j < hidden; j++ {
			q[dst + j] = qkv[src + j]
			k[dst + j] = qkv[src + hidden + j]
			v[dst + j] = qkv[src + 2 * hidden + j]
		}
	}
	return q, k, v
}

fn sd35_concat_rows(a []f32, rows_a int, b []f32, rows_b int, dim int) []f32 {
	mut out := []f32{cap: (rows_a + rows_b) * dim}
	out << a
	out << b
	return out
}

// sd35_patchify converts an NCHW latent [channels, height, width] into patch tokens
// [h_patches * w_patches, channels * patch_size * patch_size].
pub fn sd35_patchify(latent []f32, channels int, height int, width int, patch_size int) !([]f32, int, int) {
	if channels <= 0 || height <= 0 || width <= 0 || patch_size <= 0 {
		return error('sd35_patchify: dims must be positive')
	}
	if height % patch_size != 0 || width % patch_size != 0 {
		return error('sd35_patchify: ${height}x${width} not divisible by patch_size=${patch_size}')
	}
	if latent.len != channels * height * width {
		return error('sd35_patchify: latent len=${latent.len}, expected ${channels * height * width}')
	}
	h_p := height / patch_size
	w_p := width / patch_size
	token_dim := channels * patch_size * patch_size
	mut tokens := []f32{len: h_p * w_p * token_dim}
	hw := height * width
	for py := 0; py < h_p; py++ {
		for px := 0; px < w_p; px++ {
			tok_off := (py * w_p + px) * token_dim
			mut idx := 0
			for c := 0; c < channels; c++ {
				c_off := c * hw
				for dy := 0; dy < patch_size; dy++ {
					row_off := c_off + (py * patch_size + dy) * width + px * patch_size
					for dx := 0; dx < patch_size; dx++ {
						tokens[tok_off + idx] = latent[row_off + dx]
						idx++
					}
				}
			}
		}
	}
	return tokens, h_p, w_p
}

// sd35_unpatchify is the exact inverse of sd35_patchify, restoring NCHW [channels, h_p*patch, w_p*patch].
pub fn sd35_unpatchify(tokens []f32, channels int, h_p int, w_p int, patch_size int) ![]f32 {
	if channels <= 0 || h_p <= 0 || w_p <= 0 || patch_size <= 0 {
		return error('sd35_unpatchify: dims must be positive')
	}
	token_dim := channels * patch_size * patch_size
	if tokens.len != h_p * w_p * token_dim {
		return error('sd35_unpatchify: tokens len=${tokens.len}, expected ${h_p * w_p * token_dim}')
	}
	height := h_p * patch_size
	width := w_p * patch_size
	hw := height * width
	mut latent := []f32{len: channels * hw}
	for py := 0; py < h_p; py++ {
		for px := 0; px < w_p; px++ {
			tok_off := (py * w_p + px) * token_dim
			mut idx := 0
			for c := 0; c < channels; c++ {
				c_off := c * hw
				for dy := 0; dy < patch_size; dy++ {
					row_off := c_off + (py * patch_size + dy) * width + px * patch_size
					for dx := 0; dx < patch_size; dx++ {
						latent[row_off + dx] = tokens[tok_off + idx]
						idx++
					}
				}
			}
		}
	}
	return latent
}

// sd35_sinusoidal_pos_embed_2d builds centered 2D sinusoidal crop embeddings [h_p * w_p, hidden].
pub fn sd35_sinusoidal_pos_embed_2d(h_p int, w_p int, hidden int, max_size int) ![]f32 {
	if h_p <= 0 || w_p <= 0 || hidden <= 0 || max_size <= 0 {
		return error('sd35_sinusoidal_pos_embed_2d: dims must be positive')
	}
	if hidden % 4 != 0 {
		return error('sd35_sinusoidal_pos_embed_2d: hidden=${hidden} must be divisible by 4')
	}
	half := hidden / 2
	quarter := hidden / 4
	y_start := f64(max_size - h_p) * 0.5
	x_start := f64(max_size - w_p) * 0.5
	mut omega := []f64{len: quarter}
	for i := 0; i < quarter; i++ {
		omega[i] = 1.0 / math.pow(10000.0, f64(i) / f64(quarter))
	}
	mut out := []f32{len: h_p * w_p * hidden}
	for py := 0; py < h_p; py++ {
		pos_y := y_start + f64(py)
		for px := 0; px < w_p; px++ {
			pos_x := x_start + f64(px)
			off := (py * w_p + px) * hidden
			for i := 0; i < quarter; i++ {
				ay := pos_y * omega[i]
				ax := pos_x * omega[i]
				out[off + i] = f32(math.sin(ay))
				out[off + quarter + i] = f32(math.cos(ay))
				out[off + half + i] = f32(math.sin(ax))
				out[off + half + quarter + i] = f32(math.cos(ax))
			}
		}
	}
	return out
}

// sd35_timestep_embed computes sinusoidal timestep features [freq_dim] in cos/sin order.
pub fn sd35_timestep_embed(t f32, freq_dim int) ![]f32 {
	if !core.is_finite_f32(t) {
		return error('sd35_timestep_embed: non-finite timestep')
	}
	if freq_dim < 2 || freq_dim % 2 != 0 {
		return error('sd35_timestep_embed: freq_dim must be even and >= 2')
	}
	half := freq_dim / 2
	log_max := math.log(10000.0)
	mut out := []f32{len: freq_dim}
	for i := 0; i < half; i++ {
		freq := math.exp(-log_max * f64(i) / f64(half))
		arg := f64(t) * freq
		out[i] = f32(math.cos(arg))
		out[half + i] = f32(math.sin(arg))
	}
	return out
}

// sd35_joint_block_forward executes a single dual-stream joint MMDiT block with
// AdaLN-Zero modulation, QK-RMSNorm, joint attention, optional image dual self-attention,
// and tanh-GELU MLP branches.
pub fn sd35_joint_block_forward(img_in []f32, img_len int, txt_in []f32, txt_len int, cond_vec []f32, blk &Sd35JointBlockWeights, cfg &Sd35Config, block_idx int, adapters []Sd35LoraAdapter, active_loras []core.LoraUnit) !([]f32, []f32) {
	h := cfg.hidden_size
	if img_in.len != img_len * h || txt_in.len != txt_len * h || cond_vec.len != h {
		return error('sd35_joint_block_forward: shape mismatch at block ${block_idx}')
	}
	mut c_silu := []f32{len: h}
	for i := 0; i < h; i++ {
		c_silu[i] = sd35_silu_f32(cond_vec[i])
	}
	prefix := 'joint_blocks.${block_idx}'

	img_mod := sd35_linear_forward(c_silu, &blk.img_ada_proj, 1, sd35_collect_loras(adapters,
		active_loras, '${prefix}.img_ada_proj'))!
	txt_mod := sd35_linear_forward(c_silu, &blk.txt_ada_proj, 1, sd35_collect_loras(adapters,
		active_loras, '${prefix}.txt_ada_proj'))!
	expected_img_mod := if blk.has_dual_attn { 9 * h } else { 6 * h }
	if img_mod.len != expected_img_mod || txt_mod.len != 6 * h {
		return error('sd35_joint_block_forward: modulation dim mismatch at block ${block_idx}')
	}

	img_shift_msa := img_mod[0..h]
	img_scale_msa := img_mod[h..2 * h]
	img_gate_msa := img_mod[2 * h..3 * h]
	img_shift_mlp := img_mod[3 * h..4 * h]
	img_scale_mlp := img_mod[4 * h..5 * h]
	img_gate_mlp := img_mod[5 * h..6 * h]

	txt_shift_msa := txt_mod[0..h]
	txt_scale_msa := txt_mod[h..2 * h]
	txt_gate_msa := txt_mod[2 * h..3 * h]
	txt_shift_mlp := txt_mod[3 * h..4 * h]
	txt_scale_mlp := txt_mod[4 * h..5 * h]
	txt_gate_mlp := txt_mod[5 * h..6 * h]

	img_norm1 := sd35_adaln_modulate(img_in, img_shift_msa, img_scale_msa, img_len, h,
		cfg.norm_eps)!
	txt_norm1 := sd35_adaln_modulate(txt_in, txt_shift_msa, txt_scale_msa, txt_len, h,
		cfg.norm_eps)!

	img_qkv := sd35_linear_forward(img_norm1, &blk.img_qkv, img_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.img_qkv'))!
	txt_qkv := sd35_linear_forward(txt_norm1, &blk.txt_qkv, txt_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.txt_qkv'))!

	mut iq, mut ik, iv := sd35_split_qkv(img_qkv, img_len, h)
	mut tq, mut tk, tv := sd35_split_qkv(txt_qkv, txt_len, h)

	sd35_rmsnorm_heads_inplace(mut iq, blk.img_q_norm, img_len, cfg.num_heads, cfg.head_dim,
		cfg.qk_norm_eps)!
	sd35_rmsnorm_heads_inplace(mut ik, blk.img_k_norm, img_len, cfg.num_heads, cfg.head_dim,
		cfg.qk_norm_eps)!
	sd35_rmsnorm_heads_inplace(mut tq, blk.txt_q_norm, txt_len, cfg.num_heads, cfg.head_dim,
		cfg.qk_norm_eps)!
	sd35_rmsnorm_heads_inplace(mut tk, blk.txt_k_norm, txt_len, cfg.num_heads, cfg.head_dim,
		cfg.qk_norm_eps)!

	q_all := sd35_concat_rows(iq, img_len, tq, txt_len, h)
	k_all := sd35_concat_rows(ik, img_len, tk, txt_len, h)
	v_all := sd35_concat_rows(iv, img_len, tv, txt_len, h)
	joint_len := img_len + txt_len
	attn_all := cpu_arch_te.sd35_sdpa(q_all, k_all, v_all, joint_len, joint_len, cfg.num_heads, cfg.head_dim)!

	img_attn_raw := attn_all[..img_len * h]
	txt_attn_raw := attn_all[img_len * h..]
	img_attn := sd35_linear_forward(img_attn_raw, &blk.img_proj, img_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.img_proj'))!
	txt_attn := sd35_linear_forward(txt_attn_raw, &blk.txt_proj, txt_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.txt_proj'))!

	mut img_x := sd35_add_gated(img_in, img_attn, img_gate_msa, img_len, h)!
	txt_x := sd35_add_gated(txt_in, txt_attn, txt_gate_msa, txt_len, h)!

	// Optional SD3.5 dual self-attention branch on the image stream.
	if blk.has_dual_attn {
		dual_shift := img_mod[6 * h..7 * h]
		dual_scale := img_mod[7 * h..8 * h]
		dual_gate := img_mod[8 * h..9 * h]
		dual_norm := sd35_adaln_modulate(img_in, dual_shift, dual_scale, img_len, h,
			cfg.norm_eps)!
		dual_qkv := sd35_linear_forward(dual_norm, &blk.dual_qkv, img_len, sd35_collect_loras(adapters,
			active_loras, '${prefix}.dual_qkv'))!
		mut dq, mut dk, dv := sd35_split_qkv(dual_qkv, img_len, h)
		sd35_rmsnorm_heads_inplace(mut dq, blk.dual_q_norm, img_len, cfg.num_heads, cfg.head_dim,
			cfg.qk_norm_eps)!
		sd35_rmsnorm_heads_inplace(mut dk, blk.dual_k_norm, img_len, cfg.num_heads, cfg.head_dim,
			cfg.qk_norm_eps)!
		dual_raw := cpu_arch_te.sd35_sdpa(dq, dk, dv, img_len, img_len, cfg.num_heads, cfg.head_dim)!
		dual_out := sd35_linear_forward(dual_raw, &blk.dual_proj, img_len, sd35_collect_loras(adapters,
			active_loras, '${prefix}.dual_proj'))!
		img_x = sd35_add_gated(img_x, dual_out, dual_gate, img_len, h)!
	}

	// Image MLP branch.
	img_norm2 := sd35_adaln_modulate(img_x, img_shift_mlp, img_scale_mlp, img_len, h,
		cfg.norm_eps)!
	mut img_h := sd35_linear_forward(img_norm2, &blk.img_mlp_fc1, img_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.img_mlp_fc1'))!
	for i := 0; i < img_h.len; i++ {
		img_h[i] = sd35_gelu_tanh_f32(img_h[i])
	}
	img_mlp_out := sd35_linear_forward(img_h, &blk.img_mlp_fc2, img_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.img_mlp_fc2'))!
	img_out := sd35_add_gated(img_x, img_mlp_out, img_gate_mlp, img_len, h)!

	// Text MLP branch.
	txt_norm2 := sd35_adaln_modulate(txt_x, txt_shift_mlp, txt_scale_mlp, txt_len, h,
		cfg.norm_eps)!
	mut txt_h := sd35_linear_forward(txt_norm2, &blk.txt_mlp_fc1, txt_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.txt_mlp_fc1'))!
	for i := 0; i < txt_h.len; i++ {
		txt_h[i] = sd35_gelu_tanh_f32(txt_h[i])
	}
	txt_mlp_out := sd35_linear_forward(txt_h, &blk.txt_mlp_fc2, txt_len, sd35_collect_loras(adapters,
		active_loras, '${prefix}.txt_mlp_fc2'))!
	txt_out := sd35_add_gated(txt_x, txt_mlp_out, txt_gate_mlp, txt_len, h)!

	return img_out, txt_out
}

fn sd35_compute_cond_vec(cfg &Sd35Config, w &Sd35ModelWeights, sigma f32, pooled []f32) ![]f32 {
	if !core.is_finite_f32(sigma) {
		return error('sd35: non-finite sigma')
	}
	if pooled.len != cfg.pooled_projection_dim {
		return error('sd35: pooled len=${pooled.len}, expected ${cfg.pooled_projection_dim}')
	}
	sd35_assert_all_finite(pooled, 'pooled')!
	t_feat := sd35_timestep_embed(sigma * 1000.0, cfg.time_freq_dim)!
	mut t_h := sd35_linear_forward(t_feat, &w.time_mlp1, 1, [])!
	for i := 0; i < t_h.len; i++ {
		t_h[i] = sd35_silu_f32(t_h[i])
	}
	t_emb := sd35_linear_forward(t_h, &w.time_mlp2, 1, [])!

	mut p_h := sd35_linear_forward(pooled, &w.pooled_mlp1, 1, [])!
	for i := 0; i < p_h.len; i++ {
		p_h[i] = sd35_silu_f32(p_h[i])
	}
	p_emb := sd35_linear_forward(p_h, &w.pooled_mlp2, 1, [])!

	mut cond := []f32{len: cfg.hidden_size}
	for i := 0; i < cfg.hidden_size; i++ {
		cond[i] = t_emb[i] + p_emb[i]
	}
	return cond
}

fn sd35_controlnet_residuals(cfg &Sd35Config, cn &Sd35ControlNet, base_img []f32, img_len int, ctrl_tokens []f32, txt_in []f32, txt_len int, cond_vec []f32) ![][]f32 {
	h := cfg.hidden_size
	if ctrl_tokens.len != img_len * h {
		return error('sd35 controlnet ${cn.name}: control token len mismatch')
	}
	mut c_img := []f32{len: img_len * h}
	for i := 0; i < c_img.len; i++ {
		c_img[i] = base_img[i] + ctrl_tokens[i]
	}
	mut c_txt := txt_in.clone()
	mut residuals := [][]f32{len: cn.blocks.len}
	for bi := 0; bi < cn.blocks.len; bi++ {
		c_img, c_txt = sd35_joint_block_forward(c_img, img_len, c_txt, txt_len, cond_vec,
			&cn.blocks[bi], cfg, bi, [], [])!
		residuals[bi] = sd35_linear_forward(c_img, &cn.zero_out_projs[bi], img_len, [])!
	}
	return residuals
}

// sd35_forward runs a full SD3.5 MMDiT velocity prediction on an NCHW latent.
pub fn sd35_forward(pipe &Sd35Pipeline, latent []f32, width int, height int, sigma f32, context []f32, txt_len int, pooled []f32, lora_units []core.LoraUnit, control_units []core.ControlNetUnit, control_maps [][]f32, step_frac f32) ![]f32 {
	pipe.cfg.validate()!
	if txt_len <= 0 {
		return error('sd35_forward: txt_len must be >= 1')
	}
	if context.len != txt_len * pipe.cfg.joint_attention_dim {
		return error('sd35_forward: context len=${context.len}, expected ${txt_len * pipe.cfg.joint_attention_dim}')
	}
	if pipe.weights.blocks.len != pipe.cfg.depth {
		return error('sd35_forward: weights depth=${pipe.weights.blocks.len}, expected ${pipe.cfg.depth}')
	}
	if control_units.len != control_maps.len {
		return error('sd35_forward: control_units (${control_units.len}) != control_maps (${control_maps.len})')
	}
	sd35_assert_all_finite(latent, 'latent')!
	sd35_assert_all_finite(context, 'context')!
	if !core.is_finite_f32(step_frac) {
		return error('sd35_forward: non-finite step_frac')
	}

	active_loras := core.active_loras_for_step(lora_units, step_frac)
	patches, h_p, w_p := sd35_patchify(latent, pipe.cfg.in_channels, height, width,
		pipe.cfg.patch_size)!
	img_len := h_p * w_p
	h := pipe.cfg.hidden_size

	mut img_tokens := sd35_linear_forward(patches, &pipe.weights.patch_proj, img_len, [])!
	pos_emb := sd35_sinusoidal_pos_embed_2d(h_p, w_p, h, pipe.cfg.pos_embed_max_size)!
	for i := 0; i < img_tokens.len; i++ {
		img_tokens[i] += pos_emb[i]
	}

	mut txt_tokens := sd35_linear_forward(context, &pipe.weights.context_proj, txt_len, [])!
	cond_vec := sd35_compute_cond_vec(&pipe.cfg, &pipe.weights, sigma, pooled)!

	// Precompute ControlNet residuals only for units active with non-zero weight.
	mut cn_res_list := [][][]f32{len: control_units.len}
	for ui, unit in control_units {
		if !unit.enabled {
			continue
		}
		if !core.is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
			return error('sd35_forward: invalid controlnet weight ${unit.weight}')
		}
		if unit.weight == 0.0 || step_frac < unit.guidance_start || step_frac > unit.guidance_end {
			continue
		}
		mut found := false
		for cn in pipe.controlnets {
			if cn.name == unit.model {
				ctrl_patches, ch_p, cw_p := sd35_patchify(control_maps[ui], pipe.cfg.in_channels,
					height, width, pipe.cfg.patch_size)!
				if ch_p != h_p || cw_p != w_p {
					return error('sd35_forward: control map grid mismatch for ${cn.name}')
				}
				sd35_assert_all_finite(control_maps[ui], 'control_map')!
				ctrl_tokens := sd35_linear_forward(ctrl_patches, &cn.control_proj, img_len, [])!
				cn_res_list[ui] = sd35_controlnet_residuals(&pipe.cfg, &cn, img_tokens, img_len,
					ctrl_tokens, txt_tokens, txt_len, cond_vec)!
				found = true
				break
			}
		}
		if !found {
			return error('sd35_forward: controlnet ${unit.model} not registered')
		}
	}

	mut res_slices := [][]f32{cap: control_units.len}
	mut res_weights := []f32{cap: control_units.len}
	for bi := 0; bi < pipe.cfg.depth; bi++ {
		img_tokens, txt_tokens = sd35_joint_block_forward(img_tokens, img_len, txt_tokens,
			txt_len, cond_vec, &pipe.weights.blocks[bi], &pipe.cfg, bi, pipe.lora_adapters,
			active_loras)!
		if control_units.len > 0 {
			res_slices.clear()
			res_weights.clear()
			for ui, unit in control_units {
				if cn_res_list[ui].len <= bi {
					continue
				}
				eff_w := core.controlnet_effective_weight(&unit, step_frac, bi, pipe.cfg.depth)
				res_slices << cn_res_list[ui][bi]
				res_weights << eff_w
			}
			if res_slices.len > 0 {
				core.accumulate_control_residuals_f32(mut img_tokens, res_slices, res_weights)!
			}
		}
	}

	mut c_silu := []f32{len: h}
	for i := 0; i < h; i++ {
		c_silu[i] = sd35_silu_f32(cond_vec[i])
	}
	final_mod := sd35_linear_forward(c_silu, &pipe.weights.final_ada_proj, 1, [])!
	if final_mod.len != 2 * h {
		return error('sd35_forward: final_ada_proj dim mismatch')
	}
	normed := sd35_adaln_modulate(img_tokens, final_mod[0..h], final_mod[h..2 * h], img_len, h,
		pipe.cfg.norm_eps)!
	out_tokens := sd35_linear_forward(normed, &pipe.weights.final_proj, img_len, [])!
	vel := sd35_unpatchify(out_tokens, pipe.cfg.out_channels, h_p, w_p, pipe.cfg.patch_size)!
	sd35_assert_all_finite(vel, 'velocity_out')!
	return vel
}

fn sd35_eval_guided_f64(pipe &Sd35Pipeline, sample64 []f64, width int, height int, sigma f64, cfg_scale f32, rescale_phi f32, pos_context []f32, pos_txt_len int, pos_pooled []f32, neg_context []f32, neg_txt_len int, neg_pooled []f32, lora_units []core.LoraUnit, control_units []core.ControlNetUnit, control_maps [][]f32, step_frac f32) ![]f64 {
	if !core.is_finite_f32(f32(sigma)) || !core.is_finite_f32(cfg_scale) {
		return error('sd35_eval_guided_f64: non-finite sigma or cfg_scale')
	}
	core.validate_rescale_phi(rescale_phi)!
	eval_guided := fn [pipe, width, height, cfg_scale, rescale_phi, pos_context, pos_txt_len, pos_pooled, neg_context, neg_txt_len, neg_pooled, lora_units, control_units, control_maps, step_frac] (in64 []f64, sig f64) ![]f64 {
		mut lat32 := []f32{len: in64.len}
		for i, v in in64 {
			lat32[i] = f32(v)
		}
		cond_vel := sd35_forward(pipe, lat32, width, height, f32(sig), pos_context,
			pos_txt_len, pos_pooled, lora_units, control_units, control_maps, step_frac)!
		if cfg_scale == 1.0 {
			mut g := []f64{len: cond_vel.len}
			for i, v in cond_vel {
				g[i] = f64(v)
			}
			return g
		}
		uncond_vel := sd35_forward(pipe, lat32, width, height, f32(sig), neg_context,
			neg_txt_len, neg_pooled, lora_units, control_units, control_maps, step_frac)!
		mut uncond64 := []f64{len: uncond_vel.len}
		mut cond64 := []f64{len: cond_vel.len}
		for i := 0; i < cond_vel.len; i++ {
			uncond64[i] = f64(uncond_vel[i])
			cond64[i] = f64(cond_vel[i])
		}
		return core.cfg_combine_f64(uncond64, cond64, f64(cfg_scale), f64(rescale_phi))
	}
	return if pipe.edm_precond && sigma > 0.0 {
		guidance.apply_precond_denoiser_f64(sample64, sigma, 0.5, eval_guided)!
	} else {
		eval_guided(sample64, sigma)!
	}
}

// sd35_denoise_step_rescaled executes one CFG-guided Flow-Match Euler step with variance rescaling phi.
pub fn sd35_denoise_step_rescaled(pipe &Sd35Pipeline, latent []f32, width int, height int, sigma f32, sigma_next f32, cfg_scale f32, rescale_phi f32, pos_context []f32, pos_txt_len int, pos_pooled []f32, neg_context []f32, neg_txt_len int, neg_pooled []f32, lora_units []core.LoraUnit, control_units []core.ControlNetUnit, control_maps [][]f32, step_frac f32) ![]f32 {
	if !core.is_finite_f32(sigma) || !core.is_finite_f32(sigma_next) || !core.is_finite_f32(cfg_scale) {
		return error('sd35_denoise_step: non-finite sigma or cfg_scale')
	}
	mut sample64 := []f64{len: latent.len}
	for i, v in latent {
		sample64[i] = f64(v)
	}
	guided := sd35_eval_guided_f64(pipe, sample64, width, height, f64(sigma), cfg_scale,
		rescale_phi, pos_context, pos_txt_len, pos_pooled, neg_context, neg_txt_len, neg_pooled,
		lora_units, control_units, control_maps, step_frac)!
	next64 := core.flow_euler_step_f64(sample64, guided, f64(sigma), f64(sigma_next))!
	mut out := []f32{len: next64.len}
	for i, v in next64 {
		fv := f32(v)
		if !core.is_finite_f32(fv) {
			return error('sd35_denoise_step: non-finite output at index ${i}')
		}
		out[i] = fv
	}
	return out
}

// run_sd35_denoising executes a complete deterministic Flow-Match denoising loop.
pub fn run_sd35_denoising(pipe &Sd35Pipeline, params &Sd35DenoiseParams) !Sd35DenoiseResult {
	pipe.cfg.validate()!
	if params.steps < 1 || params.steps > 1000 {
		return error('run_sd35_denoising: steps=${params.steps} out of bounds [1, 1000]')
	}
	if !core.is_finite_f32(params.denoise) || params.denoise <= 0.0 || params.denoise > 1.0 {
		return error('run_sd35_denoising: denoise must be finite in (0.0, 1.0]')
	}
	if params.width <= 0 || params.height <= 0 || params.width % pipe.cfg.patch_size != 0
		|| params.height % pipe.cfg.patch_size != 0 {
		return error('run_sd35_denoising: invalid latent dimensions ${params.width}x${params.height}')
	}
	if params.scheduler != .flow_match && params.scheduler != .flow_match_turbo {
		return error('run_sd35_denoising: unsupported scheduler ${params.scheduler}')
	}
	adapter_outs := sd35_apply_optional_cpu_adapters(params)!
	latent_elems := pipe.cfg.in_channels * params.height * params.width
	seq_len := (params.height / pipe.cfg.patch_size) * (params.width / pipe.cfg.patch_size)
	sigmas := core.build_sigmas(params.scheduler, params.steps, seq_len)!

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

	noise := core.philox_randn_f32(params.seed, latent_elems)
	mut latent := []f32{len: latent_elems}
	if params.init_latent.len > 0 {
		if params.init_latent.len != latent_elems {
			return error('run_sd35_denoising: init_latent len=${params.init_latent.len}, expected ${latent_elems}')
		}
		sd35_assert_all_finite(params.init_latent, 'init_latent')!
		s0 := f64(sigmas[start_idx])
		for i := 0; i < latent_elems; i++ {
			latent[i] = f32((1.0 - s0) * f64(params.init_latent[i]) + s0 * f64(noise[i]))
		}
	} else {
		latent = noise.clone()
	}

	mut steps_run := 0
	mut ms_state := guidance.MultistepSolverState{}
	defer {
		ms_state.reset()
	}
	empty_f64 := []f64{}
	mut prev_d := []f64{len: latent.len}
	mut has_prev_d := false
	mut prev_sigma := 0.0
	mut s64 := []f64{len: latent.len}
	mut v1 := []f64{len: latent.len}
	mut next64 := []f64{len: latent.len}
	mut v2 := []f64{len: latent.len}
	mut p64 := []f64{len: latent.len}
	mut dn := []f64{len: latent.len}
	for i := start_idx; i < params.steps; i++ {
		step_frac := if params.steps > 1 { f32(i) / f32(params.steps - 1) } else { f32(0.0) }
		sigma := sigmas[i]
		sigma_next := sigmas[i + 1]
		if params.sampler in [.heun, .dpmpp_2m, .unipc] {
			for j, v in latent {
				s64[j] = f64(v)
			}
			pred_next32 := sd35_denoise_step_rescaled(pipe, latent, params.width, params.height,
				f32(sigma), f32(sigma_next), params.cfg_scale, params.rescale_phi,
				params.pos_context, params.pos_txt_len, params.pos_pooled, params.neg_context,
				params.neg_txt_len, params.neg_pooled, params.lora_units, params.control_units,
				params.control_maps, step_frac)!
			if sigma != sigma_next {
				inv_dt := 1.0 / (sigma_next - sigma)
				for j := 0; j < latent.len; j++ {
					v1[j] = (f64(pred_next32[j]) - s64[j]) * inv_dt
				}
			} else {
				for j := 0; j < v1.len; j++ {
					v1[j] = 0.0
				}
			}
			copy(mut next64, s64)
			match params.sampler {
				.heun {
					if sigma_next > 0.0 {
						for j, pv in pred_next32 {
							p64[j] = f64(pv)
						}
						v2 = sd35_eval_guided_f64(pipe, p64, params.width, params.height,
							f64(f32(sigma_next)), params.cfg_scale, params.rescale_phi,
							params.pos_context, params.pos_txt_len, params.pos_pooled,
							params.neg_context, params.neg_txt_len, params.neg_pooled,
							params.lora_units, params.control_units, params.control_maps, step_frac)!
					} else {
						copy(mut v2, v1)
					}
					next64 = core.heun_predictor_corrector_step_f64(s64, v1, v2, sigma, sigma_next)!
				}
				.dpmpp_2m {
					x0 := core.convert_pred_to_x0_f64(s64, v1, sigma, .flow)!
					prev_order := ms_state.current_order()
					next64 = ms_state.step_f64(s64, x0, math.max(1e-6, 1.0 - sigma),
						math.max(1e-6, sigma), math.max(1e-6, 1.0 - sigma_next), sigma_next)!
					if prev_order < 3 && ms_state.current_order() != prev_order + 1 {
						return error('dpmpp_2m: multistep order failed to advance (${prev_order} -> ${ms_state.current_order()})')
					}
				}
				.unipc {
					d0 := core.convert_pred_to_x0_f64(s64, v1, sigma, .flow)!
					if sigma_next > 0.0 {
						for j, pv in pred_next32 {
							p64[j] = f64(pv)
						}
						v2 = sd35_eval_guided_f64(pipe, p64, params.width, params.height,
							f64(f32(sigma_next)), params.cfg_scale, params.rescale_phi,
							params.pos_context, params.pos_txt_len, params.pos_pooled,
							params.neg_context, params.neg_txt_len, params.neg_pooled,
							params.lora_units, params.control_units, params.control_maps, step_frac)!
						dn = core.convert_pred_to_x0_f64(p64, v2, sigma_next, .flow)!
					} else {
						copy(mut dn, d0)
					}
					prev_arg := if has_prev_d { prev_d } else { empty_f64 }
					next64 = core.unipc_corrector_step_f64(s64, d0, prev_arg, dn, sigma, sigma_next,
						prev_sigma)!
					copy(mut prev_d, d0)
					has_prev_d = true
					prev_sigma = sigma
				}
				else {}
			}
			for j, nv in next64 {
				latent[j] = f32(nv)
			}
		} else {
			latent = sd35_denoise_step_rescaled(pipe, latent, params.width, params.height,
				f32(sigma), f32(sigma_next), params.cfg_scale, params.rescale_phi,
				params.pos_context, params.pos_txt_len, params.pos_pooled, params.neg_context,
				params.neg_txt_len, params.neg_pooled, params.lora_units, params.control_units,
				params.control_maps, step_frac)!
		}
		steps_run++
	}
	return Sd35DenoiseResult{
		latent:           latent
		width:            params.width
		height:           params.height
		sigmas:           sigmas
		steps_run:        steps_run
		t2i_features:     adapter_outs.t2i_features
		ip_attn_out:      adapter_outs.ip_attn_out
		control_rank_out: adapter_outs.control_rank_out
	}
}

pub fn sd35_det_linear(seed u64, in_dim int, out_dim int, scale f32, with_bias bool) Sd35Linear {
	raw_w := core.philox_randn_f32(seed, out_dim * in_dim)
	mut w := []f32{len: raw_w.len}
	std := scale / f32(math.sqrt(f64(in_dim)))
	for i, v in raw_w {
		w[i] = v * std
	}
	mut b := []f32{}
	if with_bias {
		raw_b := core.philox_randn_f32(seed ^ u64(0x55aa55aa12345678), out_dim)
		b = []f32{len: out_dim}
		for i, v in raw_b {
			b[i] = v * scale * f32(0.05)
		}
	}
	return Sd35Linear{
		weight:  w
		bias:    b
		in_dim:  in_dim
		out_dim: out_dim
	}
}

fn sd35_det_ones(n int) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = 1.0
	}
	return out
}

pub fn sd35_det_block(cfg &Sd35Config, seed u64, has_dual bool) Sd35JointBlockWeights {
	h := cfg.hidden_size
	m := cfg.mlp_dim()
	img_mod_out := if has_dual { 9 * h } else { 6 * h }
	mut dual_qkv := Sd35Linear{}
	mut dual_q_norm := []f32{}
	mut dual_k_norm := []f32{}
	mut dual_proj := Sd35Linear{}
	if has_dual {
		dual_qkv = sd35_det_linear(seed + 21, h, 3 * h, 0.5, true)
		dual_q_norm = sd35_det_ones(cfg.head_dim)
		dual_k_norm = sd35_det_ones(cfg.head_dim)
		dual_proj = sd35_det_linear(seed + 22, h, h, 0.5, true)
	}
	return Sd35JointBlockWeights{
		has_dual_attn: has_dual
		img_ada_proj:  sd35_det_linear(seed + 1, h, img_mod_out, 0.4, true)
		txt_ada_proj:  sd35_det_linear(seed + 2, h, 6 * h, 0.4, true)
		img_qkv:       sd35_det_linear(seed + 3, h, 3 * h, 0.5, true)
		img_q_norm:    sd35_det_ones(cfg.head_dim)
		img_k_norm:    sd35_det_ones(cfg.head_dim)
		img_proj:      sd35_det_linear(seed + 4, h, h, 0.5, true)
		txt_qkv:       sd35_det_linear(seed + 5, h, 3 * h, 0.5, true)
		txt_q_norm:    sd35_det_ones(cfg.head_dim)
		txt_k_norm:    sd35_det_ones(cfg.head_dim)
		txt_proj:      sd35_det_linear(seed + 6, h, h, 0.5, true)
		dual_qkv:      dual_qkv
		dual_q_norm:   dual_q_norm
		dual_k_norm:   dual_k_norm
		dual_proj:     dual_proj
		img_mlp_fc1:   sd35_det_linear(seed + 7, h, m, 0.5, true)
		img_mlp_fc2:   sd35_det_linear(seed + 8, m, h, 0.5, true)
		txt_mlp_fc1:   sd35_det_linear(seed + 9, h, m, 0.5, true)
		txt_mlp_fc2:   sd35_det_linear(seed + 10, m, h, 0.5, true)
	}
}

// init_sd35_controlnet_deterministic builds a deterministic MMDiT ControlNet matching cfg.
// Output projections are initialized with small non-zero scale when out_scale > 0 (or exact zeros for 0.0).
pub fn init_sd35_controlnet_deterministic(cfg &Sd35Config, name string, seed u64, num_blocks int, out_scale f32) !Sd35ControlNet {
	cfg.validate()!
	if name.trim_space().len == 0 {
		return error('init_sd35_controlnet_deterministic: name must not be empty')
	}
	if num_blocks < 1 || num_blocks > cfg.depth {
		return error('init_sd35_controlnet_deterministic: num_blocks=${num_blocks} out of [1, ${cfg.depth}]')
	}
	h := cfg.hidden_size
	in_patch := cfg.in_channels * cfg.patch_size * cfg.patch_size
	mut blocks := []Sd35JointBlockWeights{cap: num_blocks}
	mut zero_projs := []Sd35Linear{cap: num_blocks}
	for i := 0; i < num_blocks; i++ {
		blocks << sd35_det_block(cfg, seed + u64((i + 1) * 200), cfg.has_dual_attn(i))
		if out_scale == 0.0 {
			zero_projs << Sd35Linear{
				weight:  []f32{len: h * h}
				bias:    []f32{len: h}
				in_dim:  h
				out_dim: h
			}
		} else {
			zero_projs << sd35_det_linear(seed + u64((i + 1) * 200 + 50), h, h, out_scale, true)
		}
	}
	return Sd35ControlNet{
		name:           name
		control_proj:   sd35_det_linear(seed + 17, in_patch, h, 0.6, true)
		blocks:         blocks
		zero_out_projs: zero_projs
	}
}
