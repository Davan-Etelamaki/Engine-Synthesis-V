module cpu_arch

import math
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.imaging

// FluxConfig defines structural parameters for both Flux.1 and Flux.2 DiT backbones.
pub struct FluxConfig {
pub:
	variant           string
	arch              core.DiffusionArch
	in_channels       int
	out_channels      int
	hidden_size       int
	num_heads         int
	head_dim          int
	mlp_ratio         f32
	context_in_dim    int
	pooled_in_dim     int
	num_double_blocks int
	num_single_blocks int
	axes_dims_rope    []int
	rope_theta        f32
	guidance_embeds   bool
	shared_modulation bool
	patch_size        int
	norm_eps          f32
	time_embed_dim    int
}

// FluxMlp2Weights holds a two-layer SiLU MLP for time, guidance, or pooled vector conditioning.
pub struct FluxMlp2Weights {
pub:
	in_dim     int
	hidden_dim int
	out_dim    int
	w1         []f32
	b1         []f32
	w2         []f32
	b2         []f32
}

// FluxDoubleBlockWeights holds FP32 parameters for one dual-stream joint attention block.
pub struct FluxDoubleBlockWeights {
pub:
	img_mod_w     []f32
	img_mod_b     []f32
	img_qkv_w     []f32
	img_qkv_b     []f32
	img_q_norm_w  []f32
	img_k_norm_w  []f32
	img_proj_w    []f32
	img_proj_b    []f32
	img_mlp_fc1_w []f32
	img_mlp_fc1_b []f32
	img_mlp_fc2_w []f32
	img_mlp_fc2_b []f32
	txt_mod_w     []f32
	txt_mod_b     []f32
	txt_qkv_w     []f32
	txt_qkv_b     []f32
	txt_q_norm_w  []f32
	txt_k_norm_w  []f32
	txt_proj_w    []f32
	txt_proj_b    []f32
	txt_mlp_fc1_w []f32
	txt_mlp_fc1_b []f32
	txt_mlp_fc2_w []f32
	txt_mlp_fc2_b []f32
}

// FluxSingleBlockWeights holds FP32 parameters for one fused parallel attention+MLP block.
pub struct FluxSingleBlockWeights {
pub:
	mod_w     []f32
	mod_b     []f32
	linear1_w []f32
	linear1_b []f32
	q_norm_w  []f32
	k_norm_w  []f32
	linear2_w []f32
	linear2_b []f32
}

// FluxModelWeights holds complete FP32 weights for a Flux.1 or Flux.2 DiT backbone.
pub struct FluxModelWeights {
pub:
	img_in_w       []f32
	img_in_b       []f32
	txt_in_w       []f32
	txt_in_b       []f32
	time_mlp       FluxMlp2Weights
	vector_mlp     FluxMlp2Weights
	guidance_mlp   FluxMlp2Weights
	double_blocks  []FluxDoubleBlockWeights
	single_blocks  []FluxSingleBlockWeights
	final_mod_w    []f32
	final_mod_b    []f32
	final_linear_w []f32
	final_linear_b []f32
}

// FluxModel is a validated, immutable Flux.1 / Flux.2 DiT backbone instance.
pub struct FluxModel {
pub:
	cfg     FluxConfig
	weights FluxModelWeights
}

// FluxLoraBundle maps canonical Flux module keys to non-destructive CPU FP32 LoRA stacks.
pub struct FluxLoraBundle {
pub:
	layers map[string][]core.RuntimeLoraLayer
}

// FluxControlNetWeights holds parameters for Flux ControlNet, Control-LoRA, or Union-ControlNet.
pub struct FluxControlNetWeights {
pub:
	kind             core.ControlNetKind
	union_mode_count int
	union_mode_emb   []f32
	input_hint_w     []f32
	input_hint_b     []f32
	double_blocks    []FluxDoubleBlockWeights
	double_proj_w    [][]f32
	double_proj_b    [][]f32
	single_proj_w    [][]f32
	single_proj_b    [][]f32
}

// FluxControlInput binds one validated ControlNetUnit and hint latent to a forward call.
pub struct FluxControlInput {
pub:
	unit            core.ControlNetUnit
	hint_latent     []f32
	union_mode      int                    = -1
	control_weights &FluxControlNetWeights = unsafe { nil }
	control_lora    map[string][]core.RuntimeLoraLayer
}

// FluxPipeline couples a FluxModel with shared CLIP/T5 encoders and AutoencoderKL VAE
// for stateless in-memory generation across txt2img, img2img, inpaint, and hires_refine.
pub struct FluxPipeline {
pub mut:
	model       &FluxModel       = unsafe { nil }
	clip_enc    &cpu_arch_te.ClipTextEncoder = unsafe { nil }
	t5_enc      &cpu_arch_te.T5TextEncoder   = unsafe { nil }
	vae         &AutoencoderKL   = unsafe { nil }
	rescale_phi f32
}

// flux1_dev_config returns the canonical Flux.1 guidance-distilled configuration.
pub fn flux1_dev_config() FluxConfig {
	return FluxConfig{
		variant:           'flux1_dev'
		arch:              .flux1
		in_channels:       64
		out_channels:      64
		hidden_size:       3072
		num_heads:         24
		head_dim:          128
		mlp_ratio:         4.0
		context_in_dim:    4096
		pooled_in_dim:     768
		num_double_blocks: 19
		num_single_blocks: 38
		axes_dims_rope:    [16, 56, 56]
		rope_theta:        10000.0
		guidance_embeds:   true
		shared_modulation: false
		patch_size:        2
		norm_eps:          f32(1e-6)
		time_embed_dim:    256
	}
}

// flux1_schnell_config returns the canonical Flux.1 non-guidance-embedded fast configuration.
pub fn flux1_schnell_config() FluxConfig {
	return FluxConfig{
		variant:           'flux1_schnell'
		arch:              .flux1
		in_channels:       64
		out_channels:      64
		hidden_size:       3072
		num_heads:         24
		head_dim:          128
		mlp_ratio:         4.0
		context_in_dim:    4096
		pooled_in_dim:     768
		num_double_blocks: 19
		num_single_blocks: 38
		axes_dims_rope:    [16, 56, 56]
		rope_theta:        10000.0
		guidance_embeds:   false
		shared_modulation: false
		patch_size:        2
		norm_eps:          f32(1e-6)
		time_embed_dim:    256
	}
}

// flux2_config returns a configurable Flux.2 DiT configuration with shared modulation support.
pub fn flux2_config(hidden_size int, num_heads int, context_in_dim int, in_channels int, num_double_blocks int, num_single_blocks int) FluxConfig {
	hd := if num_heads > 0 { hidden_size / num_heads } else { 0 }
	ax0 := (hd / 8) & ~1
	rem := hd - ax0
	ax1 := (rem / 2) & ~1
	ax2 := rem - ax1
	return FluxConfig{
		variant:           'flux2'
		arch:              .flux2
		in_channels:       in_channels
		out_channels:      in_channels
		hidden_size:       hidden_size
		num_heads:         num_heads
		head_dim:          hd
		mlp_ratio:         4.0
		context_in_dim:    context_in_dim
		pooled_in_dim:     768
		num_double_blocks: num_double_blocks
		num_single_blocks: num_single_blocks
		axes_dims_rope:    [ax0, ax1, ax2]
		rope_theta:        10000.0
		guidance_embeds:   true
		shared_modulation: true
		patch_size:        2
		norm_eps:          f32(1e-6)
		time_embed_dim:    256
	}
}

fn flux_check_vec(vals []f32, expected int, label string) ! {
	if vals.len != expected {
		return error('${label}: length mismatch got ${vals.len}, expected ${expected}')
	}
	for i, v in vals {
		if !core.is_finite_f32(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

fn flux_assert_finite(vals []f32, label string) ! {
	for i, v in vals {
		if !core.is_finite_f32(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

fn flux_validate_mlp2(m FluxMlp2Weights, expected_in int, expected_out int, label string) ! {
	if m.in_dim != expected_in || m.out_dim != expected_out || m.hidden_dim <= 0 {
		return error('${label}: invalid dims (${m.in_dim}->${m.hidden_dim}->${m.out_dim}) expected (${expected_in}, *, ${expected_out})')
	}
	flux_check_vec(m.w1, m.hidden_dim * m.in_dim, '${label}.w1')!
	flux_check_vec(m.b1, m.hidden_dim, '${label}.b1')!
	flux_check_vec(m.w2, m.out_dim * m.hidden_dim, '${label}.w2')!
	flux_check_vec(m.b2, m.out_dim, '${label}.b2')!
}

fn flux_validate_double_block(b &FluxDoubleBlockWeights, h int, hd int, mlp_h int, label string) ! {
	flux_check_vec(b.img_mod_w, 6 * h * h, '${label}.img_mod_w')!
	flux_check_vec(b.img_mod_b, 6 * h, '${label}.img_mod_b')!
	flux_check_vec(b.img_qkv_w, 3 * h * h, '${label}.img_qkv_w')!
	flux_check_vec(b.img_qkv_b, 3 * h, '${label}.img_qkv_b')!
	flux_check_vec(b.img_q_norm_w, hd, '${label}.img_q_norm_w')!
	flux_check_vec(b.img_k_norm_w, hd, '${label}.img_k_norm_w')!
	flux_check_vec(b.img_proj_w, h * h, '${label}.img_proj_w')!
	flux_check_vec(b.img_proj_b, h, '${label}.img_proj_b')!
	flux_check_vec(b.img_mlp_fc1_w, mlp_h * h, '${label}.img_mlp_fc1_w')!
	flux_check_vec(b.img_mlp_fc1_b, mlp_h, '${label}.img_mlp_fc1_b')!
	flux_check_vec(b.img_mlp_fc2_w, h * mlp_h, '${label}.img_mlp_fc2_w')!
	flux_check_vec(b.img_mlp_fc2_b, h, '${label}.img_mlp_fc2_b')!
	flux_check_vec(b.txt_mod_w, 6 * h * h, '${label}.txt_mod_w')!
	flux_check_vec(b.txt_mod_b, 6 * h, '${label}.txt_mod_b')!
	flux_check_vec(b.txt_qkv_w, 3 * h * h, '${label}.txt_qkv_w')!
	flux_check_vec(b.txt_qkv_b, 3 * h, '${label}.txt_qkv_b')!
	flux_check_vec(b.txt_q_norm_w, hd, '${label}.txt_q_norm_w')!
	flux_check_vec(b.txt_k_norm_w, hd, '${label}.txt_k_norm_w')!
	flux_check_vec(b.txt_proj_w, h * h, '${label}.txt_proj_w')!
	flux_check_vec(b.txt_proj_b, h, '${label}.txt_proj_b')!
	flux_check_vec(b.txt_mlp_fc1_w, mlp_h * h, '${label}.txt_mlp_fc1_w')!
	flux_check_vec(b.txt_mlp_fc1_b, mlp_h, '${label}.txt_mlp_fc1_b')!
	flux_check_vec(b.txt_mlp_fc2_w, h * mlp_h, '${label}.txt_mlp_fc2_w')!
	flux_check_vec(b.txt_mlp_fc2_b, h, '${label}.txt_mlp_fc2_b')!
}

fn flux_validate_single_block(b &FluxSingleBlockWeights, h int, hd int, mlp_h int, label string) ! {
	flux_check_vec(b.mod_w, 3 * h * h, '${label}.mod_w')!
	flux_check_vec(b.mod_b, 3 * h, '${label}.mod_b')!
	flux_check_vec(b.linear1_w, (3 * h + mlp_h) * h, '${label}.linear1_w')!
	flux_check_vec(b.linear1_b, 3 * h + mlp_h, '${label}.linear1_b')!
	flux_check_vec(b.q_norm_w, hd, '${label}.q_norm_w')!
	flux_check_vec(b.k_norm_w, hd, '${label}.k_norm_w')!
	flux_check_vec(b.linear2_w, h * (h + mlp_h), '${label}.linear2_w')!
	flux_check_vec(b.linear2_b, h, '${label}.linear2_b')!
}

// new_flux_model validates FluxConfig and FluxModelWeights and returns a ready model.
pub fn new_flux_model(cfg &FluxConfig, weights &FluxModelWeights) !FluxModel {
	if cfg.in_channels <= 0 || cfg.out_channels <= 0 || cfg.hidden_size <= 0 || cfg.num_heads <= 0
		|| cfg.head_dim <= 0 {
		return error('flux config dims must be positive')
	}
	if cfg.num_heads * cfg.head_dim != cfg.hidden_size {
		return error('flux config num_heads * head_dim != hidden_size')
	}
	if cfg.mlp_ratio <= 0.0 || !core.is_finite_f32(cfg.mlp_ratio) {
		return error('flux config mlp_ratio must be finite and > 0')
	}
	if cfg.patch_size != 2 {
		return error('flux config patch_size must be 2, got ${cfg.patch_size}')
	}
	if cfg.time_embed_dim <= 0 || cfg.time_embed_dim % 2 != 0 {
		return error('flux config time_embed_dim must be positive and even')
	}
	if cfg.axes_dims_rope.len != 3 {
		return error('flux config axes_dims_rope must have 3 elements')
	}
	mut ax_sum := 0
	for d in cfg.axes_dims_rope {
		if d < 0 || d % 2 != 0 {
			return error('flux config axes_dims_rope entries must be non-negative and even')
		}
		ax_sum += d
	}
	if ax_sum != cfg.head_dim {
		return error('flux config sum(axes_dims_rope)=${ax_sum} != head_dim=${cfg.head_dim}')
	}
	if !core.is_finite_f32(cfg.rope_theta) || cfg.rope_theta <= 0.0
		|| !core.is_finite_f32(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('flux config rope_theta and norm_eps must be finite and > 0')
	}
	h := cfg.hidden_size
	hd := cfg.head_dim
	mlp_h := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	flux_check_vec(weights.img_in_w, h * cfg.in_channels, 'flux.img_in_w')!
	flux_check_vec(weights.img_in_b, h, 'flux.img_in_b')!
	flux_check_vec(weights.txt_in_w, h * cfg.context_in_dim, 'flux.txt_in_w')!
	flux_check_vec(weights.txt_in_b, h, 'flux.txt_in_b')!
	flux_validate_mlp2(weights.time_mlp, cfg.time_embed_dim, h, 'flux.time_mlp')!
	flux_validate_mlp2(weights.vector_mlp, cfg.pooled_in_dim, h, 'flux.vector_mlp')!
	if cfg.guidance_embeds {
		flux_validate_mlp2(weights.guidance_mlp, cfg.time_embed_dim, h, 'flux.guidance_mlp')!
	}
	if weights.double_blocks.len != cfg.num_double_blocks {
		return error('flux.double_blocks len ${weights.double_blocks.len} != ${cfg.num_double_blocks}')
	}
	for i, db in weights.double_blocks {
		flux_validate_double_block(&db, h, hd, mlp_h, 'flux.double[${i}]')!
	}
	if weights.single_blocks.len != cfg.num_single_blocks {
		return error('flux.single_blocks len ${weights.single_blocks.len} != ${cfg.num_single_blocks}')
	}
	for i, sb in weights.single_blocks {
		flux_validate_single_block(&sb, h, hd, mlp_h, 'flux.single[${i}]')!
	}
	flux_check_vec(weights.final_mod_w, 2 * h * h, 'flux.final_mod_w')!
	flux_check_vec(weights.final_mod_b, 2 * h, 'flux.final_mod_b')!
	flux_check_vec(weights.final_linear_w, cfg.out_channels * h, 'flux.final_linear_w')!
	flux_check_vec(weights.final_linear_b, cfg.out_channels, 'flux.final_linear_b')!
	return FluxModel{
		cfg:     *cfg
		weights: *weights
	}
}

// flux_patchify_2x2 packs CHW latents [C, H, W] into sequence tokens [(H/2)*(W/2), C*4].
pub fn flux_patchify_2x2(latent []f32, channels int, height int, width int) !([]f32, int, int) {
	if channels <= 0 || height <= 0 || width <= 0 {
		return error('flux_patchify_2x2: invalid dims')
	}
	if height % 2 != 0 || width % 2 != 0 {
		return error('flux_patchify_2x2: height=${height} and width=${width} must be even')
	}
	if latent.len != channels * height * width {
		return error('flux_patchify_2x2: len ${latent.len} != ${channels * height * width}')
	}
	flux_assert_finite(latent, 'flux_patchify_2x2.in')!
	ph := height / 2
	pw := width / 2
	seq_len := ph * pw
	pack_dim := channels * 4
	mut out := []f32{len: seq_len * pack_dim}
	for py := 0; py < ph; py++ {
		for px := 0; px < pw; px++ {
			tok := py * pw + px
			tok_off := tok * pack_dim
			for c := 0; c < channels; c++ {
				base_c := c * height * width
				y0 := py * 2
				x0 := px * 2
				out[tok_off + c * 4 + 0] = latent[base_c + y0 * width + x0]
				out[tok_off + c * 4 + 1] = latent[base_c + y0 * width + x0 + 1]
				out[tok_off + c * 4 + 2] = latent[base_c + (y0 + 1) * width + x0]
				out[tok_off + c * 4 + 3] = latent[base_c + (y0 + 1) * width + x0 + 1]
			}
		}
	}
	return out, ph, pw
}

// flux_unpatchify_2x2 unpacks sequence tokens [(H/2)*(W/2), C*4] back into CHW [C, H, W].
pub fn flux_unpatchify_2x2(tokens []f32, channels int, lat_h int, lat_w int) ![]f32 {
	if channels <= 0 || lat_h <= 0 || lat_w <= 0 {
		return error('flux_unpatchify_2x2: invalid dims')
	}
	if lat_h % 2 != 0 || lat_w % 2 != 0 {
		return error('flux_unpatchify_2x2: lat_h=${lat_h} and lat_w=${lat_w} must be even')
	}
	ph := lat_h / 2
	pw := lat_w / 2
	pack_dim := channels * 4
	if tokens.len != ph * pw * pack_dim {
		return error('flux_unpatchify_2x2: len ${tokens.len} != ${ph * pw * pack_dim}')
	}
	flux_assert_finite(tokens, 'flux_unpatchify_2x2.in')!
	mut out := []f32{len: channels * lat_h * lat_w}
	for py := 0; py < ph; py++ {
		for px := 0; px < pw; px++ {
			tok := py * pw + px
			tok_off := tok * pack_dim
			for c := 0; c < channels; c++ {
				base_c := c * lat_h * lat_w
				y0 := py * 2
				x0 := px * 2
				out[base_c + y0 * lat_w + x0] = tokens[tok_off + c * 4 + 0]
				out[base_c + y0 * lat_w + x0 + 1] = tokens[tok_off + c * 4 + 1]
				out[base_c + (y0 + 1) * lat_w + x0] = tokens[tok_off + c * 4 + 2]
				out[base_c + (y0 + 1) * lat_w + x0 + 1] = tokens[tok_off + c * 4 + 3]
			}
		}
	}
	return out
}

fn flux_silu(x f64) f64 {
	if x >= 0.0 {
		return x / (1.0 + math.exp(-x))
	}
	ex := math.exp(x)
	return x * ex / (1.0 + ex)
}

fn flux_gelu_tanh(x f64) f64 {
	k := math.sqrt(2.0 / math.pi)
	return 0.5 * x * (1.0 + math.tanh(k * (x + 0.044715 * x * x * x)))
}

fn flux_sinusoidal_emb(val f32, dim int) []f32 {
	half := dim / 2
	mut out := []f32{len: dim}
	max_period := 10000.0
	for i := 0; i < half; i++ {
		freq := math.exp(-math.log(max_period) * f64(i) / f64(half))
		arg := f64(val) * freq
		out[i] = f32(math.cos(arg))
		out[half + i] = f32(math.sin(arg))
	}
	return out
}

fn flux_linear(x []f32, w []f32, b []f32, rows int, in_dim int, out_dim int, lora_stack []core.RuntimeLoraLayer) ![]f32 {
	mut out := []f32{len: rows * out_dim}
	has_bias := b.len == out_dim
	for r := 0; r < rows; r++ {
		x_off := r * in_dim
		o_off := r * out_dim
		for o := 0; o < out_dim; o++ {
			w_off := o * in_dim
			mut acc := if has_bias { f64(b[o]) } else { 0.0 }
			for i := 0; i < in_dim; i++ {
				acc += f64(x[x_off + i]) * f64(w[w_off + i])
			}
			out[o_off + o] = f32(acc)
		}
	}
	if lora_stack.len > 0 {
		core.apply_lora_stack_cpu_f32(x, mut out, rows, in_dim, out_dim, lora_stack)!
	}
	flux_assert_finite(out, 'flux_linear.out')!
	return out
}

fn flux_run_mlp2(x []f32, m FluxMlp2Weights) ![]f32 {
	h1 := flux_linear(x, m.w1, m.b1, 1, m.in_dim, m.hidden_dim, []core.RuntimeLoraLayer{})!
	mut act := []f32{len: h1.len}
	for i, v in h1 {
		act[i] = f32(flux_silu(f64(v)))
	}
	return flux_linear(act, m.w2, m.b2, 1, m.hidden_dim, m.out_dim, []core.RuntimeLoraLayer{})
}

fn flux_layernorm_noaffine(x []f32, rows int, dim int, eps f32) ![]f32 {
	mut out := []f32{len: rows * dim}
	eps64 := f64(eps)
	for r := 0; r < rows; r++ {
		off := r * dim
		mut sum := 0.0
		for d := 0; d < dim; d++ {
			sum += f64(x[off + d])
		}
		mean := sum / f64(dim)
		mut var_sum := 0.0
		for d := 0; d < dim; d++ {
			diff := f64(x[off + d]) - mean
			var_sum += diff * diff
		}
		inv_std := 1.0 / math.sqrt(var_sum / f64(dim) + eps64)
		for d := 0; d < dim; d++ {
			out[off + d] = f32((f64(x[off + d]) - mean) * inv_std)
		}
	}
	return out
}

fn flux_adaln_modulate(x []f32, shift []f32, scale []f32, rows int, dim int, eps f32) ![]f32 {
	normed := flux_layernorm_noaffine(x, rows, dim, eps)!
	mut out := []f32{len: rows * dim}
	for r := 0; r < rows; r++ {
		off := r * dim
		for d := 0; d < dim; d++ {
			val := f32((1.0 + f64(scale[d])) * f64(normed[off + d]) + f64(shift[d]))
			if !core.is_finite_f32(val) {
				return error('flux_adaln_modulate: non-finite value at (${r}, ${d})')
			}
			out[off + d] = val
		}
	}
	return out
}

fn flux_qk_rmsnorm(mut qk []f32, w []f32, seq_len int, num_heads int, head_dim int, eps f32) ! {
	eps64 := f64(eps)
	h := num_heads * head_dim
	for s := 0; s < seq_len; s++ {
		for hi := 0; hi < num_heads; hi++ {
			off := s * h + hi * head_dim
			mut sq := 0.0
			for d := 0; d < head_dim; d++ {
				v := f64(qk[off + d])
				sq += v * v
			}
			inv_rms := 1.0 / math.sqrt(sq / f64(head_dim) + eps64)
			for d := 0; d < head_dim; d++ {
				val := f32(f64(qk[off + d]) * inv_rms * f64(w[d]))
				if !core.is_finite_f32(val) {
					return error('flux_qk_rmsnorm: non-finite at (${s}, ${hi}, ${d})')
				}
				qk[off + d] = val
			}
		}
	}
}

fn flux_apply_rope_3d(mut qk []f32, pos_3d []int, seq_len int, num_heads int, head_dim int, axes []int, theta f32) {
	h := num_heads * head_dim
	th := f64(theta)
	for s := 0; s < seq_len; s++ {
		for hi := 0; hi < num_heads; hi++ {
			base := s * h + hi * head_dim
			mut ax_off := 0
			for ai := 0; ai < 3; ai++ {
				ad := axes[ai]
				pos := f64(pos_3d[s * 3 + ai])
				pairs := ad / 2
				for p := 0; p < pairs; p++ {
					freq := 1.0 / math.pow(th, f64(2 * p) / f64(ad))
					angle := pos * freq
					cs := math.cos(angle)
					sn := math.sin(angle)
					i0 := base + ax_off + 2 * p
					i1 := i0 + 1
					x0 := f64(qk[i0])
					x1 := f64(qk[i1])
					qk[i0] = f32(x0 * cs - x1 * sn)
					qk[i1] = f32(x0 * sn + x1 * cs)
				}
				ax_off += ad
			}
		}
	}
}

fn flux_sdpa(q []f32, k []f32, v []f32, seq_len int, num_heads int, head_dim int) ![]f32 {
	h := num_heads * head_dim
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut out := []f32{len: seq_len * h}
	mut scores := []f64{len: seq_len}
	for qi := 0; qi < seq_len; qi++ {
		for hi := 0; hi < num_heads; hi++ {
			q_off := qi * h + hi * head_dim
			mut mx := -1e30
			for ki := 0; ki < seq_len; ki++ {
				k_off := ki * h + hi * head_dim
				mut dot := 0.0
				for d := 0; d < head_dim; d++ {
					dot += f64(q[q_off + d]) * f64(k[k_off + d])
				}
				sc := dot * scale
				scores[ki] = sc
				if sc > mx {
					mx = sc
				}
			}
			mut sum := 0.0
			for ki := 0; ki < seq_len; ki++ {
				e := math.exp(scores[ki] - mx)
				scores[ki] = e
				sum += e
			}
			inv := if sum > 0.0 { 1.0 / sum } else { 0.0 }
			for d := 0; d < head_dim; d++ {
				mut acc := 0.0
				for ki := 0; ki < seq_len; ki++ {
					v_off := ki * h + hi * head_dim
					acc += (scores[ki] * inv) * f64(v[v_off + d])
				}
				out[q_off + d] = f32(acc)
			}
		}
	}
	flux_assert_finite(out, 'flux_sdpa.out')!
	return out
}

fn flux_lora_for(loras &FluxLoraBundle, key string) []core.RuntimeLoraLayer {
	if loras == unsafe { nil } {
		return []core.RuntimeLoraLayer{}
	}
	return loras.layers[key] or { return []core.RuntimeLoraLayer{} }
}

fn flux_split_qkv(qkv []f32, seq_len int, h int) ([]f32, []f32, []f32) {
	mut q := []f32{len: seq_len * h}
	mut k := []f32{len: seq_len * h}
	mut v := []f32{len: seq_len * h}
	for s := 0; s < seq_len; s++ {
		src := s * 3 * h
		dst := s * h
		copy(mut q[dst..dst + h], qkv[src..src + h])
		copy(mut k[dst..dst + h], qkv[src + h..src + 2 * h])
		copy(mut v[dst..dst + h], qkv[src + 2 * h..src + 3 * h])
	}
	return q, k, v
}

pub fn flux_build_pos_ids(txt_len int, patch_h int, patch_w int) []int {
	img_len := patch_h * patch_w
	mut pos := []int{len: (txt_len + img_len) * 3}
	// Text tokens sit at (0, 0, 0); image tokens sit at (0, y, x).
	for y := 0; y < patch_h; y++ {
		for x := 0; x < patch_w; x++ {
			idx := txt_len + y * patch_w + x
			pos[idx * 3 + 0] = 0
			pos[idx * 3 + 1] = y
			pos[idx * 3 + 2] = x
		}
	}
	return pos
}

fn flux_run_double_block(img_in []f32, txt_in []f32, img_len int, txt_len int, vec_silu []f32, b &FluxDoubleBlockWeights, cfg &FluxConfig, pos_3d []int, block_prefix string, loras &FluxLoraBundle) !([]f32, []f32) {
	h := cfg.hidden_size
	hd := cfg.head_dim
	nh := cfg.num_heads
	mlp_h := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	img_mod := flux_linear(vec_silu, b.img_mod_w, b.img_mod_b, 1, h, 6 * h, []core.RuntimeLoraLayer{})!
	txt_mod := flux_linear(vec_silu, b.txt_mod_w, b.txt_mod_b, 1, h, 6 * h, []core.RuntimeLoraLayer{})!

	img_n1 := flux_adaln_modulate(img_in, img_mod[0..h], img_mod[h..2 * h], img_len, h, cfg.norm_eps)!
	txt_n1 := flux_adaln_modulate(txt_in, txt_mod[0..h], txt_mod[h..2 * h], txt_len, h, cfg.norm_eps)!

	img_qkv := flux_linear(img_n1, b.img_qkv_w, b.img_qkv_b, img_len, h, 3 * h, flux_lora_for(loras, '${block_prefix}.img_attn.qkv'))!
	txt_qkv := flux_linear(txt_n1, b.txt_qkv_w, b.txt_qkv_b, txt_len, h, 3 * h, flux_lora_for(loras, '${block_prefix}.txt_attn.qkv'))!

	mut iq, mut ik, iv := flux_split_qkv(img_qkv, img_len, h)
	mut tq, mut tk, tv := flux_split_qkv(txt_qkv, txt_len, h)
	flux_qk_rmsnorm(mut iq, b.img_q_norm_w, img_len, nh, hd, cfg.norm_eps)!
	flux_qk_rmsnorm(mut ik, b.img_k_norm_w, img_len, nh, hd, cfg.norm_eps)!
	flux_qk_rmsnorm(mut tq, b.txt_q_norm_w, txt_len, nh, hd, cfg.norm_eps)!
	flux_qk_rmsnorm(mut tk, b.txt_k_norm_w, txt_len, nh, hd, cfg.norm_eps)!

	total := txt_len + img_len
	mut jq := []f32{len: total * h}
	mut jk := []f32{len: total * h}
	mut jv := []f32{len: total * h}
	copy(mut jq[..txt_len * h], tq)
	copy(mut jq[txt_len * h..], iq)
	copy(mut jk[..txt_len * h], tk)
	copy(mut jk[txt_len * h..], ik)
	copy(mut jv[..txt_len * h], tv)
	copy(mut jv[txt_len * h..], iv)

	flux_apply_rope_3d(mut jq, pos_3d, total, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)
	flux_apply_rope_3d(mut jk, pos_3d, total, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)
	joint_attn := flux_sdpa(jq, jk, jv, total, nh, hd)!

	txt_attn_proj := flux_linear(joint_attn[..txt_len * h], b.txt_proj_w, b.txt_proj_b, txt_len, h, h, flux_lora_for(loras, '${block_prefix}.txt_attn.proj'))!
	img_attn_proj := flux_linear(joint_attn[txt_len * h..], b.img_proj_w, b.img_proj_b, img_len, h, h, flux_lora_for(loras, '${block_prefix}.img_attn.proj'))!

	mut img := img_in.clone()
	mut txt := txt_in.clone()
	for r := 0; r < img_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			img[off + d] += img_mod[2 * h + d] * img_attn_proj[off + d]
		}
	}
	for r := 0; r < txt_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			txt[off + d] += txt_mod[2 * h + d] * txt_attn_proj[off + d]
		}
	}

	img_n2 := flux_adaln_modulate(img, img_mod[3 * h..4 * h], img_mod[4 * h..5 * h], img_len, h, cfg.norm_eps)!
	img_fc1 := flux_linear(img_n2, b.img_mlp_fc1_w, b.img_mlp_fc1_b, img_len, h, mlp_h, flux_lora_for(loras, '${block_prefix}.img_mlp.0'))!
	mut img_act := []f32{len: img_fc1.len}
	for i, v in img_fc1 {
		img_act[i] = f32(flux_gelu_tanh(f64(v)))
	}
	img_fc2 := flux_linear(img_act, b.img_mlp_fc2_w, b.img_mlp_fc2_b, img_len, mlp_h, h, flux_lora_for(loras, '${block_prefix}.img_mlp.2'))!
	for r := 0; r < img_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			img[off + d] += img_mod[5 * h + d] * img_fc2[off + d]
		}
	}

	txt_n2 := flux_adaln_modulate(txt, txt_mod[3 * h..4 * h], txt_mod[4 * h..5 * h], txt_len, h, cfg.norm_eps)!
	txt_fc1 := flux_linear(txt_n2, b.txt_mlp_fc1_w, b.txt_mlp_fc1_b, txt_len, h, mlp_h, flux_lora_for(loras, '${block_prefix}.txt_mlp.0'))!
	mut txt_act := []f32{len: txt_fc1.len}
	for i, v in txt_fc1 {
		txt_act[i] = f32(flux_gelu_tanh(f64(v)))
	}
	txt_fc2 := flux_linear(txt_act, b.txt_mlp_fc2_w, b.txt_mlp_fc2_b, txt_len, mlp_h, h, flux_lora_for(loras, '${block_prefix}.txt_mlp.2'))!
	for r := 0; r < txt_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			txt[off + d] += txt_mod[5 * h + d] * txt_fc2[off + d]
		}
	}
	return img, txt
}

fn flux_run_single_block(joint_in []f32, total_len int, vec_silu []f32, mod_cache []f32, b &FluxSingleBlockWeights, cfg &FluxConfig, pos_3d []int, block_prefix string, loras &FluxLoraBundle) !([]f32, []f32) {
	h := cfg.hidden_size
	hd := cfg.head_dim
	nh := cfg.num_heads
	mlp_h := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	mod_vec := if cfg.shared_modulation && mod_cache.len == 3 * h {
		mod_cache.clone()
	} else {
		flux_linear(vec_silu, b.mod_w, b.mod_b, 1, h, 3 * h, []core.RuntimeLoraLayer{})!
	}
	x_mod := flux_adaln_modulate(joint_in, mod_vec[0..h], mod_vec[h..2 * h], total_len, h, cfg.norm_eps)!
	lin1 := flux_linear(x_mod, b.linear1_w, b.linear1_b, total_len, h, 3 * h + mlp_h, flux_lora_for(loras, '${block_prefix}.linear1'))!

	stride := 3 * h + mlp_h
	mut q := []f32{len: total_len * h}
	mut k := []f32{len: total_len * h}
	mut v := []f32{len: total_len * h}
	mut mlp_act := []f32{len: total_len * mlp_h}
	for s := 0; s < total_len; s++ {
		src := s * stride
		dst := s * h
		copy(mut q[dst..dst + h], lin1[src..src + h])
		copy(mut k[dst..dst + h], lin1[src + h..src + 2 * h])
		copy(mut v[dst..dst + h], lin1[src + 2 * h..src + 3 * h])
		m_dst := s * mlp_h
		for d := 0; d < mlp_h; d++ {
			mlp_act[m_dst + d] = f32(flux_gelu_tanh(f64(lin1[src + 3 * h + d])))
		}
	}
	flux_qk_rmsnorm(mut q, b.q_norm_w, total_len, nh, hd, cfg.norm_eps)!
	flux_qk_rmsnorm(mut k, b.k_norm_w, total_len, nh, hd, cfg.norm_eps)!
	flux_apply_rope_3d(mut q, pos_3d, total_len, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)
	flux_apply_rope_3d(mut k, pos_3d, total_len, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)
	attn := flux_sdpa(q, k, v, total_len, nh, hd)!

	cat_dim := h + mlp_h
	mut cat := []f32{len: total_len * cat_dim}
	for s := 0; s < total_len; s++ {
		copy(mut cat[s * cat_dim..s * cat_dim + h], attn[s * h..(s + 1) * h])
		copy(mut cat[s * cat_dim + h..(s + 1) * cat_dim], mlp_act[s * mlp_h..(s + 1) * mlp_h])
	}
	lin2 := flux_linear(cat, b.linear2_w, b.linear2_b, total_len, cat_dim, h, flux_lora_for(loras, '${block_prefix}.linear2'))!
	mut out := joint_in.clone()
	for r := 0; r < total_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			out[off + d] += mod_vec[2 * h + d] * lin2[off + d]
		}
	}
	flux_assert_finite(out, '${block_prefix}.out')!
	return out, mod_vec
}

fn flux_prepare_control_hint(ctrl FluxControlInput, img_in []f32, img_len int, lat_h int, lat_w int, cfg &FluxConfig) ![]f32 {
	h := cfg.hidden_size
	cw := ctrl.control_weights
	if cw == unsafe { nil } {
		return error('controlnet ${ctrl.unit.model}: control_weights must be non-nil when active')
	}
	packed := if ctrl.hint_latent.len == img_len * cfg.in_channels {
		ctrl.hint_latent.clone()
	} else {
		lat_c := cfg.in_channels / 4
		pk, _, _ := flux_patchify_2x2(ctrl.hint_latent, lat_c, lat_h, lat_w)!
		pk
	}
	mut hint := flux_linear(packed, cw.input_hint_w, cw.input_hint_b, img_len, cfg.in_channels, h, ctrl.control_lora['input_hint'] or { []core.RuntimeLoraLayer{} })!
	// Union-ControlNet mode conditioning embedding added to every hint token.
	if ctrl.union_mode >= 0 {
		if cw.union_mode_count <= 0 || ctrl.union_mode >= cw.union_mode_count
			|| cw.union_mode_emb.len != cw.union_mode_count * h {
			return error('controlnet ${ctrl.unit.model}: invalid union_mode=${ctrl.union_mode}')
		}
		m_off := ctrl.union_mode * h
		for r := 0; r < img_len; r++ {
			h_off := r * h
			for d := 0; d < h; d++ {
				hint[h_off + d] += cw.union_mode_emb[m_off + d]
			}
		}
	}
	for i := 0; i < hint.len; i++ {
		hint[i] += img_in[i]
	}
	flux_assert_finite(hint, 'controlnet.${ctrl.unit.model}.hint')!
	return hint
}

// forward_step executes one denoising velocity prediction on CHW latents [C, H, W].
pub fn (m &FluxModel) forward_step(latent []f32, lat_w int, lat_h int, timestep f32, guidance f32, step_frac f32, txt_embeds []f32, txt_len int, pooled_vec []f32, loras &FluxLoraBundle, controls []FluxControlInput) ![]f32 {
	cfg := m.cfg
	h := cfg.hidden_size
	if !core.is_finite_f32(timestep) || !core.is_finite_f32(guidance) || !core.is_finite_f32(step_frac) {
		return error('flux forward_step: non-finite scalar conditioning')
	}
	if txt_len <= 0 || txt_embeds.len != txt_len * cfg.context_in_dim {
		return error('flux forward_step: txt_embeds mismatch len=${txt_embeds.len} expected=${txt_len * cfg.context_in_dim}')
	}
	if pooled_vec.len != cfg.pooled_in_dim {
		return error('flux forward_step: pooled_vec len ${pooled_vec.len} != ${cfg.pooled_in_dim}')
	}
	flux_assert_finite(txt_embeds, 'flux.txt_embeds')!
	flux_assert_finite(pooled_vec, 'flux.pooled_vec')!

	lat_c := cfg.in_channels / 4
	packed, ph, pw := flux_patchify_2x2(latent, lat_c, lat_h, lat_w)!
	img_len := ph * pw
	pos_3d := flux_build_pos_ids(txt_len, ph, pw)

	mut img := flux_linear(packed, m.weights.img_in_w, m.weights.img_in_b, img_len, cfg.in_channels, h, flux_lora_for(loras, 'img_in'))!
	mut txt := flux_linear(txt_embeds, m.weights.txt_in_w, m.weights.txt_in_b, txt_len, cfg.context_in_dim, h, flux_lora_for(loras, 'txt_in'))!

	t_emb := flux_sinusoidal_emb(timestep * f32(1000.0), cfg.time_embed_dim)
	mut vec := flux_run_mlp2(t_emb, m.weights.time_mlp)!
	p_emb := flux_run_mlp2(pooled_vec, m.weights.vector_mlp)!
	for d := 0; d < h; d++ {
		vec[d] += p_emb[d]
	}
	if cfg.guidance_embeds {
		g_emb := flux_sinusoidal_emb(guidance * f32(1000.0), cfg.time_embed_dim)
		gv := flux_run_mlp2(g_emb, m.weights.guidance_mlp)!
		for d := 0; d < h; d++ {
			vec[d] += gv[d]
		}
	}
	mut vec_silu := []f32{len: h}
	for d := 0; d < h; d++ {
		vec_silu[d] = f32(flux_silu(f64(vec[d])))
	}

	total_blocks := cfg.num_double_blocks + cfg.num_single_blocks
	// Precompute active ControlNet hints and residuals (weight==0 skipped exactly).
	mut ctrl_active := []bool{len: controls.len}
	mut ctrl_double_res := [][][]f32{len: cfg.num_double_blocks}
	mut ctrl_double_w := [][]f32{len: cfg.num_double_blocks}
	mut ctrl_single_res := [][][]f32{len: cfg.num_single_blocks}
	mut ctrl_single_w := [][]f32{len: cfg.num_single_blocks}
	ctrl_dbl_keys := flux_indexed_keys('control_double', cfg.num_double_blocks)
	ctrl_dproj_keys := flux_indexed_keys('double_proj', cfg.num_double_blocks)
	ctrl_sproj_keys := flux_indexed_keys('single_proj', cfg.num_single_blocks)
	dbl_keys := flux_indexed_keys('double_blocks', cfg.num_double_blocks)
	sgl_keys := flux_indexed_keys('single_blocks', cfg.num_single_blocks)
	mut c_txt := []f32{len: txt.len}
	empty_loras := []core.RuntimeLoraLayer{}
	for ci, ctrl in controls {
		if !core.is_finite_f32(ctrl.unit.weight) || ctrl.unit.weight < 0.0 || ctrl.unit.weight > 4.0 {
			return error('controlnet ${ctrl.unit.model}: invalid weight ${ctrl.unit.weight}')
		}
		if ctrl.unit.weight == 0.0 {
			continue
		}
		eff_any := core.controlnet_effective_weight(&ctrl.unit, step_frac, 0, total_blocks)
		if eff_any == 0.0 {
			continue
		}
		ctrl_active[ci] = true
		mut c_img := flux_prepare_control_hint(ctrl, img, img_len, lat_h, lat_w, &cfg)!
		copy(mut c_txt, txt)
		cw := ctrl.control_weights
		for bi := 0; bi < cfg.num_double_blocks; bi++ {
			if bi < cw.double_blocks.len {
				c_img, c_txt = flux_run_double_block(c_img, c_txt, img_len, txt_len, vec_silu, &cw.double_blocks[bi], &cfg, pos_3d, ctrl_dbl_keys[bi], loras)!
			}
			eff_w := core.controlnet_effective_weight(&ctrl.unit, step_frac, bi, total_blocks)
			if eff_w > 0.0 && bi < cw.double_proj_w.len {
				res := flux_linear(c_img, cw.double_proj_w[bi], cw.double_proj_b[bi], img_len, h, h, ctrl.control_lora[ctrl_dproj_keys[bi]] or { empty_loras })!
				ctrl_double_res[bi] << res
				ctrl_double_w[bi] << eff_w
			}
		}
		for si := 0; si < cfg.num_single_blocks; si++ {
			eff_w := core.controlnet_effective_weight(&ctrl.unit, step_frac, cfg.num_double_blocks + si, total_blocks)
			if eff_w > 0.0 && si < cw.single_proj_w.len {
				res := flux_linear(c_img, cw.single_proj_w[si], cw.single_proj_b[si], img_len, h, h, ctrl.control_lora[ctrl_sproj_keys[si]] or { empty_loras })!
				ctrl_single_res[si] << res
				ctrl_single_w[si] << eff_w
			}
		}
	}

	for bi, db in m.weights.double_blocks {
		img, txt = flux_run_double_block(img, txt, img_len, txt_len, vec_silu, &db, &cfg, pos_3d, dbl_keys[bi], loras)!
		if ctrl_double_res[bi].len > 0 {
			core.accumulate_control_residuals_f32(mut img, ctrl_double_res[bi], ctrl_double_w[bi])!
		}
	}

	total_len := txt_len + img_len
	mut joint := []f32{len: total_len * h}
	copy(mut joint[..txt_len * h], txt)
	copy(mut joint[txt_len * h..], img)
	mut shared_mod := []f32{}
	mut img_slice := []f32{len: img_len * h}
	for si, sb in m.weights.single_blocks {
		joint, shared_mod = flux_run_single_block(joint, total_len, vec_silu, shared_mod, &sb, &cfg, pos_3d, sgl_keys[si], loras)!
		if ctrl_single_res[si].len > 0 {
			copy(mut img_slice, joint[txt_len * h..])
			core.accumulate_control_residuals_f32(mut img_slice, ctrl_single_res[si], ctrl_single_w[si])!
			copy(mut joint[txt_len * h..], img_slice)
		}
	}

	final_mod := flux_linear(vec_silu, m.weights.final_mod_w, m.weights.final_mod_b, 1, h, 2 * h, []core.RuntimeLoraLayer{})!
	final_img := flux_adaln_modulate(joint[txt_len * h..], final_mod[0..h], final_mod[h..2 * h], img_len, h, cfg.norm_eps)!
	pred_packed := flux_linear(final_img, m.weights.final_linear_w, m.weights.final_linear_b, img_len, h, cfg.out_channels, flux_lora_for(loras, 'final_layer'))!
	out_c := cfg.out_channels / 4
	return flux_unpatchify_2x2(pred_packed, out_c, lat_h, lat_w)
}

fn flux_indexed_keys(prefix string, count int) []string {
	mut out := []string{len: count}
	for i := 0; i < count; i++ {
		out[i] = '${prefix}.${i}'
	}
	return out
}

fn (p &FluxPipeline) require_components() ! {
	if p.model == unsafe { nil } || p.clip_enc == unsafe { nil } || p.t5_enc == unsafe { nil }
		|| p.vae == unsafe { nil } {
		return error('FluxPipeline requires non-nil model, clip_enc, t5_enc, and vae')
	}
}

fn (p &FluxPipeline) encode_text_pair(prompt string, patch_clip &core.PromptEmbeddingPatch, patch_t5 &core.PromptEmbeddingPatch) !([]f32, int, []f32) {
	clip_ids := if prompt.len > 0 {
		mut ids := []u32{len: 2, init: p.clip_enc.cfg.bos_token_id}
		ids[1] = p.clip_enc.cfg.eos_token_id
		ids
	} else {
		[p.clip_enc.cfg.bos_token_id, p.clip_enc.cfg.eos_token_id]
	}
	clip_out := if p.clip_enc.bpe != unsafe { nil } {
		if core.split_prompt_chunks_break(prompt).len > 1 {
			parts := p.clip_enc.encode_prompt_chunked_break(prompt, patch_clip)!
			parts[0]
		} else {
			p.clip_enc.encode_weighted_prompt(prompt, patch_clip, true)!
		}
	} else {
		p.clip_enc.forward_ids(clip_ids, patch_clip)!
	}
	t5_ids := [u32(1)]
	t5_out := if p.t5_enc.unigram != unsafe { nil } {
		p.t5_enc.encode_weighted_prompt(prompt, patch_t5, true)!
	} else {
		p.t5_enc.forward_ids(t5_ids, patch_t5)!
	}
	return t5_out.hidden_states, t5_out.seq_len, clip_out.pooled_output
}

fn (p &FluxPipeline) denoise_latents(init_latent []f32, lat_w int, lat_h int, steps int, cfg_scale f32, denoise f32, scheduler core.SchedulerKind, prompt string, neg_prompt string, loras &FluxLoraBundle, controls []FluxControlInput, patch_clip &core.PromptEmbeddingPatch, patch_t5 &core.PromptEmbeddingPatch) ![]f32 {
	if steps < 1 || steps > 200 {
		return error('flux pipeline steps=${steps} out of bounds [1, 200]')
	}
	if !core.is_finite_f32(cfg_scale) || cfg_scale < 0.0 || cfg_scale > 50.0 {
		return error('flux pipeline cfg_scale invalid: ${cfg_scale}')
	}
	if !core.is_finite_f32(denoise) || denoise <= 0.0 || denoise > 1.0 {
		return error('flux pipeline denoise invalid: ${denoise}')
	}
	cond_txt, cond_len, cond_pool := p.encode_text_pair(prompt, patch_clip, patch_t5)!
	use_cfg := math.abs(f64(cfg_scale) - 1.0) > 1e-6 && !p.model.cfg.guidance_embeds
	mut uncond_txt := []f32{}
	mut uncond_len := 0
	mut uncond_pool := []f32{}
	if use_cfg {
		uncond_txt, uncond_len, uncond_pool = p.encode_text_pair(neg_prompt, unsafe { nil }, unsafe { nil })!
	}
	seq_len := (lat_h / 2) * (lat_w / 2)
	sigmas := core.build_sigmas(scheduler, steps, seq_len)!
	mut start_idx := int(math.floor(f64(steps) * (1.0 - f64(denoise))))
	if start_idx >= steps {
		start_idx = steps - 1
	}
	mut sample := []f64{len: init_latent.len}
	for i, v in init_latent {
		sample[i] = f64(v)
	}
	mut lat_f32 := []f32{len: sample.len}
	mut vel := []f64{len: sample.len}
	mut u64_p := []f64{len: sample.len}
	mut c64_p := []f64{len: sample.len}
	for si := start_idx; si < steps; si++ {
		sigma := sigmas[si]
		sigma_next := sigmas[si + 1]
		step_frac := f32(si) / f32(steps)
		for i, v in sample {
			lat_f32[i] = f32(v)
		}
		cond_pred := p.model.forward_step(lat_f32, lat_w, lat_h, f32(sigma), cfg_scale, step_frac, cond_txt, cond_len, cond_pool, loras, controls)!
		if use_cfg {
			uncond_pred := p.model.forward_step(lat_f32, lat_w, lat_h, f32(sigma), cfg_scale, step_frac, uncond_txt, uncond_len, uncond_pool, loras, controls)!
			for i := 0; i < cond_pred.len; i++ {
				u64_p[i] = f64(uncond_pred[i])
				c64_p[i] = f64(cond_pred[i])
			}
			vel = core.cfg_combine_f64(u64_p, c64_p, f64(cfg_scale), f64(p.rescale_phi))!
		} else {
			for i, v in cond_pred {
				vel[i] = f64(v)
			}
		}
		sample = core.flow_euler_step_f64(sample, vel, sigma, sigma_next)!
	}
	mut out := []f32{len: sample.len}
	for i, v in sample {
		out[i] = f32(v)
	}
	flux_assert_finite(out, 'flux.denoised_latents')!
	return out
}

fn (p &FluxPipeline) validate_target_dims(width int, height int) !(int, int) {
	stride := p.vae.spatial_factor() * p.model.cfg.patch_size
	if width <= 0 || height <= 0 || width > 4096 || height > 4096 {
		return error('flux pipeline dims ${width}x${height} out of bounds [1, 4096]')
	}
	if width % stride != 0 || height % stride != 0 {
		return error('flux pipeline dims ${width}x${height} must be divisible by ${stride}')
	}
	return width / p.vae.spatial_factor(), height / p.vae.spatial_factor()
}

fn flux_bilin_resize_chw(src []f32, c int, sh int, sw int, dh int, dw int) []f32 {
	mut out := []f32{len: c * dh * dw}
	for ch := 0; ch < c; ch++ {
		for y := 0; y < dh; y++ {
			sy := if dh > 1 { f64(y) * f64(sh - 1) / f64(dh - 1) } else { 0.0 }
			y0 := int(math.floor(sy))
			y1 := if y0 + 1 < sh { y0 + 1 } else { sh - 1 }
			fy := sy - f64(y0)
			for x := 0; x < dw; x++ {
				sx := if dw > 1 { f64(x) * f64(sw - 1) / f64(dw - 1) } else { 0.0 }
				x0 := int(math.floor(sx))
				x1 := if x0 + 1 < sw { x0 + 1 } else { sw - 1 }
				fx := sx - f64(x0)
				v00 := f64(src[(ch * sh + y0) * sw + x0])
				v01 := f64(src[(ch * sh + y0) * sw + x1])
				v10 := f64(src[(ch * sh + y1) * sw + x0])
				v11 := f64(src[(ch * sh + y1) * sw + x1])
				top := v00 * (1.0 - fx) + v01 * fx
				bot := v10 * (1.0 - fx) + v11 * fx
				out[(ch * dh + y) * dw + x] = f32(top * (1.0 - fy) + bot * fy)
			}
		}
	}
	return out
}

// generate_txt2img runs stateless text-to-image generation and encodes the image in memory.
pub fn (mut p FluxPipeline) generate_txt2img(req &core.ImageGenRequest, loras &FluxLoraBundle, controls []FluxControlInput, patch_clip &core.PromptEmbeddingPatch, patch_t5 &core.PromptEmbeddingPatch) !core.EncodedImage {
	p.require_components()!
	lat_w, lat_h := p.validate_target_dims(req.width, req.height)!
	lat_c := p.model.cfg.in_channels / 4
	seed := if req.seed >= 0 { u64(req.seed) } else { u64(42) }
	noise := core.philox_randn_f32(seed, lat_c * lat_h * lat_w)
	latents := p.denoise_latents(noise, lat_w, lat_h, req.steps, req.cfg_scale, f32(1.0), req.scheduler, req.prompt, req.negative_prompt, loras, controls, patch_clip, patch_t5)!
	pixels := p.vae.decode(latents, lat_w, lat_h, p.vae.cfg.out_channels)!
	return imaging.encode_image(pixels, req.width, req.height, p.vae.cfg.out_channels, req.output_format, req.output_compression, i64(seed))
}

fn flux_sigma_blend_init(src_lat []f32, noise []f32, scheduler core.SchedulerKind, steps int, strength f32, lat_w int, lat_h int) ![]f32 {
	if steps < 1 || steps > 200 {
		return error('flux pipeline steps=${steps} out of bounds [1, 200]')
	}
	if !core.is_finite_f32(strength) || strength <= 0.0 || strength > 1.0 {
		return error('flux pipeline strength must be finite in (0.0, 1.0]')
	}
	if src_lat.len != noise.len {
		return error('flux sigma blend latent len mismatch: src=${src_lat.len} noise=${noise.len}')
	}
	sigmas := core.build_sigmas(scheduler, steps, (lat_h / 2) * (lat_w / 2))!
	mut start_idx := int(math.floor(f64(steps) * (1.0 - f64(strength))))
	if start_idx >= steps {
		start_idx = steps - 1
	}
	t0 := f32(sigmas[start_idx])
	mut noisy := []f32{len: src_lat.len}
	for i := 0; i < src_lat.len; i++ {
		noisy[i] = (f32(1.0) - t0) * src_lat[i] + t0 * noise[i]
	}
	return noisy
}

// generate_img2img runs stateless image-to-image denoising starting from a base64-encoded image.
pub fn (mut p FluxPipeline) generate_img2img(req &core.ImageEditRequest, loras &FluxLoraBundle, controls []FluxControlInput, patch_clip &core.PromptEmbeddingPatch, patch_t5 &core.PromptEmbeddingPatch) !core.EncodedImage {
	p.require_components()!
	if !core.is_finite_f32(req.strength) || req.strength <= 0.0 || req.strength > 1.0 {
		return error('flux img2img strength must be finite in (0.0, 1.0]')
	}
	_, raw := imaging.decode_base64_image(req.image_b64)!
	decoded := imaging.decode_image(raw)!
	lat_w, lat_h := p.validate_target_dims(decoded.width, decoded.height)!
	src_lat, _, _ := p.vae.encode(decoded.pixels, decoded.width, decoded.height, p.vae.cfg.in_channels)!
	seed := if req.base.seed >= 0 { u64(req.base.seed) } else { u64(42) }
	noise := core.philox_randn_f32(seed, src_lat.len)
	noisy := flux_sigma_blend_init(src_lat, noise, req.base.scheduler, req.base.steps, req.strength, lat_w, lat_h)!
	latents := p.denoise_latents(noisy, lat_w, lat_h, req.base.steps, req.base.cfg_scale, req.strength, req.base.scheduler, req.base.prompt, req.base.negative_prompt, loras, controls, patch_clip, patch_t5)!
	pixels := p.vae.decode(latents, lat_w, lat_h, p.vae.cfg.out_channels)!
	return imaging.encode_image(pixels, decoded.width, decoded.height, p.vae.cfg.out_channels, req.base.output_format, req.base.output_compression, i64(seed))
}

// generate_inpaint runs masked latent inpainting compositing preserved source regions with denoised output.
pub fn (mut p FluxPipeline) generate_inpaint(req &core.ImageEditRequest, loras &FluxLoraBundle, controls []FluxControlInput, patch_clip &core.PromptEmbeddingPatch, patch_t5 &core.PromptEmbeddingPatch) !core.EncodedImage {
	p.require_components()!
	if req.mask_b64.trim_space().len == 0 {
		return error('flux inpaint requires non-empty mask_b64')
	}
	_, img_raw := imaging.decode_base64_image(req.image_b64)!
	src_img := imaging.decode_image(img_raw)!
	_, mask_raw := imaging.decode_base64_image(req.mask_b64)!
	mask_img := imaging.decode_image(mask_raw)!
	if mask_img.width != src_img.width || mask_img.height != src_img.height {
		return error('flux inpaint mask dims ${mask_img.width}x${mask_img.height} != image dims ${src_img.width}x${src_img.height}')
	}
	lat_w, lat_h := p.validate_target_dims(src_img.width, src_img.height)!
	src_lat, _, _ := p.vae.encode(src_img.pixels, src_img.width, src_img.height, p.vae.cfg.in_channels)!
	seed := if req.base.seed >= 0 { u64(req.base.seed) } else { u64(42) }
	noise := core.philox_randn_f32(seed, src_lat.len)
	noisy := flux_sigma_blend_init(src_lat, noise, req.base.scheduler, req.base.steps, req.strength, lat_w, lat_h)!
	gen_lat := p.denoise_latents(noisy, lat_w, lat_h, req.base.steps, req.base.cfg_scale, req.strength, req.base.scheduler, req.base.prompt, req.base.negative_prompt, loras, controls, patch_clip, patch_t5)!
	// Downsample luminance mask to latent grid and composite generated vs original latents.
	ds := p.vae.spatial_factor()
	mut blended := []f32{len: gen_lat.len}
	for ly := 0; ly < lat_h; ly++ {
		for lx := 0; lx < lat_w; lx++ {
			px := lx * ds + ds / 2
			py := ly * ds + ds / 2
			moff := (py * mask_img.width + px) * mask_img.channels
			mval := f32(mask_img.pixels[moff]) / f32(255.0)
			for ch := 0; ch < p.vae.cfg.z_channels; ch++ {
				idx := (ch * lat_h + ly) * lat_w + lx
				blended[idx] = mval * gen_lat[idx] + (f32(1.0) - mval) * src_lat[idx]
			}
		}
	}
	pixels := p.vae.decode(blended, lat_w, lat_h, p.vae.cfg.out_channels)!
	return imaging.encode_image(pixels, src_img.width, src_img.height, p.vae.cfg.out_channels, req.base.output_format, req.base.output_compression, i64(seed))
}

// generate_hires_refine executes a base txt2img pass followed by latent bilinear upscale and second-pass refinement.
pub fn (mut p FluxPipeline) generate_hires_refine(req &core.ImageGenRequest, refine_width int, refine_height int, refine_steps int, denoise f32, loras &FluxLoraBundle, controls []FluxControlInput, patch_clip &core.PromptEmbeddingPatch, patch_t5 &core.PromptEmbeddingPatch) !core.EncodedImage {
	p.require_components()!
	base_lw, base_lh := p.validate_target_dims(req.width, req.height)!
	ref_lw, ref_lh := p.validate_target_dims(refine_width, refine_height)!
	lat_c := p.model.cfg.in_channels / 4
	seed := if req.seed >= 0 { u64(req.seed) } else { u64(42) }
	base_noise := core.philox_randn_f32(seed, lat_c * base_lh * base_lw)
	base_lat := p.denoise_latents(base_noise, base_lw, base_lh, req.steps, req.cfg_scale, f32(1.0), req.scheduler, req.prompt, req.negative_prompt, loras, controls, patch_clip, patch_t5)!
	up_lat := flux_bilin_resize_chw(base_lat, lat_c, base_lh, base_lw, ref_lh, ref_lw)
	ref_noise := core.philox_randn_f32(seed ^ u64(0x9E3779B97F4A7C15), up_lat.len)
	noisy := flux_sigma_blend_init(up_lat, ref_noise, req.scheduler, refine_steps, denoise, ref_lw, ref_lh)!
	final_lat := p.denoise_latents(noisy, ref_lw, ref_lh, refine_steps, req.cfg_scale, denoise, req.scheduler, req.prompt, req.negative_prompt, loras, controls, patch_clip, patch_t5)!
	pixels := p.vae.decode(final_lat, ref_lw, ref_lh, p.vae.cfg.out_channels)!
	return imaging.encode_image(pixels, refine_width, refine_height, p.vae.cfg.out_channels, req.output_format, req.output_compression, i64(seed))
}
