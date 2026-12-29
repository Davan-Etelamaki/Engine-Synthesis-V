module cpu_arch

import math
import diffusion.core

// Flux3KleinConfig defines structural hyperparameters for FLUX.3 Image Klein DiT models.
pub struct Flux3KleinConfig {
pub:
	variant             string
	num_layers          int
	num_single_layers   int
	num_attention_heads int
	attention_head_dim  int
	hidden_size         int
	mlp_ratio           f32
	eps                 f32
	rope_theta          f32
	timestep_channels   int
	in_channels         int
	cond_in_channels    int
	joint_attention_dim int
	axes_dims_rope      []int
	flow_map            bool
	default_steps       int
	default_shift       f64
	exl3_bits           int
	exl3_mcg            bool
	exl3_mul1           bool
	exl3_bias           bool
}

// Flux3FlowMapPair holds one (source timestep, target timestep) flow-map schedule step.
pub struct Flux3FlowMapPair {
pub:
	t        f64
	target_t f64
}

// Flux3StreamBlockWeights holds bias-free linear weights and AdaLN modulation for
// one mode-specific or single-stream FLUX.3 Klein transformer block.
pub struct Flux3StreamBlockWeights {
pub:
	mod_w    []f32
	mod_b    []f32
	to_q_w   []f32
	to_k_w   []f32
	to_v_w   []f32
	to_out_w []f32
	q_norm_w []f32
	k_norm_w []f32
	ff_in_w  []f32
	ff_out_w []f32
}

// Flux3KleinWeights holds complete FP32 weights for a FLUX.3 Klein DiT backbone.
pub struct Flux3KleinWeights {
pub:
	img_in_w        []f32
	cond_in_w       []f32
	txt_in_w        []f32
	time_mlp        FluxMlp2Weights
	target_time_mlp FluxMlp2Weights
	img_blocks      []Flux3StreamBlockWeights
	cond_blocks     []Flux3StreamBlockWeights
	txt_blocks      []Flux3StreamBlockWeights
	single_blocks   []Flux3StreamBlockWeights
	final_mod_w     []f32
	final_mod_b     []f32
	final_out_w     []f32
}

// Flux3KleinControlInput carries ControlNet unit scheduling metadata and precomputed
// per-single-block residual tensors targeting the image token stream.
pub struct Flux3KleinControlInput {
pub:
	unit                core.ControlNetUnit
	block_residuals_img [][]f32
}

// Flux3KleinModel is a validated, immutable FLUX.3 Image Klein DiT model.
pub struct Flux3KleinModel {
pub:
	cfg     Flux3KleinConfig
	weights Flux3KleinWeights
}

// flux3_klein_default_config returns the verified FLUX.3 Image Klein EXL3 specification.
pub fn flux3_klein_default_config() Flux3KleinConfig {
	return Flux3KleinConfig{
		variant:             'flux3_klein'
		num_layers:          5
		num_single_layers:   28
		num_attention_heads: 24
		attention_head_dim:  128
		hidden_size:         3072
		mlp_ratio:           3.0
		eps:                 f32(1e-6)
		rope_theta:          10000.0
		timestep_channels:   256
		in_channels:         128
		cond_in_channels:    128
		joint_attention_dim: 20480
		axes_dims_rope:      [32, 32, 32, 32]
		flow_map:            true
		default_steps:       16
		default_shift:       6.93
		exl3_bits:           5
		exl3_mcg:            false
		exl3_mul1:           false
		exl3_bias:           false
	}
}

// flux3_klein_flow_map_sigmas generates (t, target_t) pairs using the canonical shifted
// flow-match schedule (official Klein default: 16 steps, shift=6.93).
pub fn flux3_klein_flow_map_sigmas(steps int, shift f64) ![]Flux3FlowMapPair {
	sigmas := core.build_flow_match_sigmas(steps, shift, 0.0)!
	mut pairs := []Flux3FlowMapPair{cap: steps}
	for i := 0; i < steps; i++ {
		pairs << Flux3FlowMapPair{
			t:        sigmas[i]
			target_t: sigmas[i + 1]
		}
	}
	return pairs
}

// flux3_klein_expected_exl3_keys enumerates the exact EXL3 quantized linear layer keys
// (258 layers for the default 5-mode + 28-single configuration).
pub fn flux3_klein_expected_exl3_keys(cfg &Flux3KleinConfig) []string {
	suffixes := ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'ff.linear_in', 'ff.linear_out']
	total := (cfg.num_layers * 3 + cfg.num_single_layers) * suffixes.len
	mut keys := []string{cap: total}
	for prefix in ['mode_blocks.image', 'mode_blocks.image_cond', 'txt_mode_blocks'] {
		for i := 0; i < cfg.num_layers; i++ {
			for s in suffixes {
				keys << '${prefix}.${i}.${s}'
			}
		}
	}
	for i := 0; i < cfg.num_single_layers; i++ {
		for s in suffixes {
			keys << 'single_transformer_blocks.${i}.${s}'
		}
	}
	return keys
}

// flux3_klein_validate_exl3_manifest enforces exact key-set parity against the model spec.
pub fn flux3_klein_validate_exl3_manifest(keys []string, cfg &Flux3KleinConfig) ! {
	expected := flux3_klein_expected_exl3_keys(cfg)
	mut exp_set := map[string]bool{}
	for k in expected {
		exp_set[k] = true
	}
	mut got_set := map[string]bool{}
	for k in keys {
		if k !in exp_set {
			return error('flux3_klein EXL3 manifest contains unexpected key: ${k}')
		}
		if k in got_set {
			return error('flux3_klein EXL3 manifest contains duplicate key: ${k}')
		}
		got_set[k] = true
	}
	for k in expected {
		if k !in got_set {
			return error('flux3_klein EXL3 manifest missing required key: ${k}')
		}
	}
}

// flux3_apply_rope_4d applies 4-axis multi-dimensional rotary positional embeddings
// in-place across [dim0, dim1, dim2, dim3] summing to head_dim.
pub fn flux3_apply_rope_4d(mut qk []f32, pos_4d []int, seq_len int, num_heads int, head_dim int, axes []int, theta f32) ! {
	if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 {
		return error('flux3_apply_rope_4d: invalid dims seq=${seq_len} heads=${num_heads} hd=${head_dim}')
	}
	if axes.len != 4 {
		return error('flux3_apply_rope_4d: expected 4 axis dims, got ${axes.len}')
	}
	mut ax_sum := 0
	for a in axes {
		if a < 0 || a % 2 != 0 {
			return error('flux3_apply_rope_4d: axis dim ${a} must be non-negative and even')
		}
		ax_sum += a
	}
	if ax_sum != head_dim {
		return error('flux3_apply_rope_4d: sum(axes)=${ax_sum} != head_dim=${head_dim}')
	}
	if !core.is_finite_f32(theta) || theta <= 0.0 {
		return error('flux3_apply_rope_4d: invalid theta=${theta}')
	}
	h := num_heads * head_dim
	if qk.len != seq_len * h {
		return error('flux3_apply_rope_4d: qk len ${qk.len} != ${seq_len * h}')
	}
	if pos_4d.len != seq_len * 4 {
		return error('flux3_apply_rope_4d: pos_4d len ${pos_4d.len} != ${seq_len * 4}')
	}
	th := f64(theta)
	for s := 0; s < seq_len; s++ {
		for hi := 0; hi < num_heads; hi++ {
			base := s * h + hi * head_dim
			mut ax_off := 0
			for ai := 0; ai < 4; ai++ {
				ad := axes[ai]
				pos := f64(pos_4d[s * 4 + ai])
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
	flux_assert_finite(qk, 'flux3_apply_rope_4d.out')!
}

fn flux3_validate_block(b &Flux3StreamBlockWeights, h int, hd int, inter int, label string) ! {
	flux_check_vec(b.mod_w, 6 * h * h, '${label}.mod_w')!
	flux_check_vec(b.mod_b, 6 * h, '${label}.mod_b')!
	flux_check_vec(b.to_q_w, h * h, '${label}.to_q_w')!
	flux_check_vec(b.to_k_w, h * h, '${label}.to_k_w')!
	flux_check_vec(b.to_v_w, h * h, '${label}.to_v_w')!
	flux_check_vec(b.to_out_w, h * h, '${label}.to_out_w')!
	flux_check_vec(b.q_norm_w, hd, '${label}.q_norm_w')!
	flux_check_vec(b.k_norm_w, hd, '${label}.k_norm_w')!
	if b.ff_in_w.len != inter * h && b.ff_in_w.len != 2 * inter * h {
		return error('${label}.ff_in_w: expected ${inter * h} (GELU) or ${2 * inter * h} (SwiGLU), got ${b.ff_in_w.len}')
	}
	flux_check_vec(b.ff_out_w, h * inter, '${label}.ff_out_w')!
}

// new_flux3_klein_model validates config and weights and returns a ready FLUX.3 Klein model.
pub fn new_flux3_klein_model(cfg &Flux3KleinConfig, weights &Flux3KleinWeights) !Flux3KleinModel {
	if cfg.num_layers <= 0 || cfg.num_single_layers <= 0 || cfg.num_attention_heads <= 0
		|| cfg.attention_head_dim <= 0 || cfg.hidden_size <= 0 {
		return error('flux3_klein: structural dims must be positive')
	}
	if cfg.num_attention_heads * cfg.attention_head_dim != cfg.hidden_size {
		return error('flux3_klein: num_attention_heads * attention_head_dim != hidden_size')
	}
	if cfg.axes_dims_rope.len != 4 {
		return error('flux3_klein: axes_dims_rope must have 4 entries')
	}
	mut ax_sum := 0
	for a in cfg.axes_dims_rope {
		if a < 0 || a % 2 != 0 {
			return error('flux3_klein: axes_dims_rope entries must be non-negative and even')
		}
		ax_sum += a
	}
	if ax_sum != cfg.attention_head_dim {
		return error('flux3_klein: sum(axes_dims_rope)=${ax_sum} != head_dim=${cfg.attention_head_dim}')
	}
	if cfg.timestep_channels <= 0 || cfg.timestep_channels % 2 != 0 {
		return error('flux3_klein: timestep_channels must be positive and even')
	}
	if !core.is_finite_f32(cfg.mlp_ratio) || cfg.mlp_ratio <= 0.0
		|| !core.is_finite_f32(cfg.eps) || cfg.eps <= 0.0
		|| !core.is_finite_f32(cfg.rope_theta) || cfg.rope_theta <= 0.0 {
		return error('flux3_klein: invalid mlp_ratio/eps/rope_theta')
	}
	h := cfg.hidden_size
	hd := cfg.attention_head_dim
	inter := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	flux_check_vec(weights.img_in_w, h * cfg.in_channels, 'flux3.img_in_w')!
	flux_check_vec(weights.cond_in_w, h * cfg.cond_in_channels, 'flux3.cond_in_w')!
	flux_check_vec(weights.txt_in_w, h * cfg.joint_attention_dim, 'flux3.txt_in_w')!
	flux_validate_mlp2(weights.time_mlp, cfg.timestep_channels, h, 'flux3.time_mlp')!
	if cfg.flow_map {
		flux_validate_mlp2(weights.target_time_mlp, cfg.timestep_channels, h, 'flux3.target_time_mlp')!
	}
	if weights.img_blocks.len != cfg.num_layers || weights.cond_blocks.len != cfg.num_layers
		|| weights.txt_blocks.len != cfg.num_layers {
		return error('flux3_klein: mode block counts must equal num_layers=${cfg.num_layers}')
	}
	if weights.single_blocks.len != cfg.num_single_layers {
		return error('flux3_klein: single_blocks count ${weights.single_blocks.len} != ${cfg.num_single_layers}')
	}
	for i := 0; i < cfg.num_layers; i++ {
		flux3_validate_block(&weights.img_blocks[i], h, hd, inter, 'mode_blocks.image.${i}')!
		flux3_validate_block(&weights.cond_blocks[i], h, hd, inter, 'mode_blocks.image_cond.${i}')!
		flux3_validate_block(&weights.txt_blocks[i], h, hd, inter, 'txt_mode_blocks.${i}')!
	}
	for i := 0; i < cfg.num_single_layers; i++ {
		flux3_validate_block(&weights.single_blocks[i], h, hd, inter, 'single_transformer_blocks.${i}')!
	}
	flux_check_vec(weights.final_mod_w, 2 * h * h, 'flux3.final_mod_w')!
	flux_check_vec(weights.final_mod_b, 2 * h, 'flux3.final_mod_b')!
	flux_check_vec(weights.final_out_w, cfg.in_channels * h, 'flux3.final_out_w')!
	return Flux3KleinModel{
		cfg:     *cfg
		weights: *weights
	}
}

pub fn flux3_build_4d_pos(txt_len int, cond_h int, cond_w int, img_h int, img_w int) []int {
	cond_len := cond_h * cond_w
	img_len := img_h * img_w
	mut pos := []int{len: (txt_len + cond_len + img_len) * 4}
	// Axis 0 = stream/mode id (0=txt, 1=image_cond, 2=image), axis 1 = seq/t, axis 2 = y, axis 3 = x.
	for i := 0; i < txt_len; i++ {
		pos[i * 4 + 0] = 0
		pos[i * 4 + 1] = i
		pos[i * 4 + 2] = 0
		pos[i * 4 + 3] = 0
	}
	for y := 0; y < cond_h; y++ {
		for x := 0; x < cond_w; x++ {
			idx := txt_len + y * cond_w + x
			pos[idx * 4 + 0] = 1
			pos[idx * 4 + 1] = 0
			pos[idx * 4 + 2] = y
			pos[idx * 4 + 3] = x
		}
	}
	base_img := txt_len + cond_len
	for y := 0; y < img_h; y++ {
		for x := 0; x < img_w; x++ {
			idx := base_img + y * img_w + x
			pos[idx * 4 + 0] = 2
			pos[idx * 4 + 1] = 0
			pos[idx * 4 + 2] = y
			pos[idx * 4 + 3] = x
		}
	}
	return pos
}

fn flux3_proj_qkv(x []f32, seq_len int, vec_silu []f32, b &Flux3StreamBlockWeights, cfg &Flux3KleinConfig, prefix string, loras &FluxLoraBundle) !([]f32, []f32, []f32, []f32) {
	h := cfg.hidden_size
	hd := cfg.attention_head_dim
	nh := cfg.num_attention_heads
	mod_vec := flux_linear(vec_silu, b.mod_w, b.mod_b, 1, h, 6 * h, []core.RuntimeLoraLayer{})!
	xn := flux_adaln_modulate(x, mod_vec[0..h], mod_vec[h..2 * h], seq_len, h, cfg.eps)!
	mut q := flux_linear(xn, b.to_q_w, []f32{}, seq_len, h, h, flux_lora_for(loras, '${prefix}.attn.to_q'))!
	mut k := flux_linear(xn, b.to_k_w, []f32{}, seq_len, h, h, flux_lora_for(loras, '${prefix}.attn.to_k'))!
	v := flux_linear(xn, b.to_v_w, []f32{}, seq_len, h, h, flux_lora_for(loras, '${prefix}.attn.to_v'))!
	flux_qk_rmsnorm(mut q, b.q_norm_w, seq_len, nh, hd, cfg.eps)!
	flux_qk_rmsnorm(mut k, b.k_norm_w, seq_len, nh, hd, cfg.eps)!
	return q, k, v, mod_vec
}

fn flux3_finish_stream(x_in []f32, attn_out []f32, seq_len int, mod_vec []f32, b &Flux3StreamBlockWeights, cfg &Flux3KleinConfig, prefix string, loras &FluxLoraBundle) ![]f32 {
	h := cfg.hidden_size
	inter := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	ao := flux_linear(attn_out, b.to_out_w, []f32{}, seq_len, h, h, flux_lora_for(loras, '${prefix}.attn.to_out.0'))!
	mut x := x_in.clone()
	for r := 0; r < seq_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			x[off + d] += mod_vec[2 * h + d] * ao[off + d]
		}
	}
	xn2 := flux_adaln_modulate(x, mod_vec[3 * h..4 * h], mod_vec[4 * h..5 * h], seq_len, h, cfg.eps)!
	is_swiglu := b.ff_in_w.len == 2 * inter * h
	ff_out_dim := if is_swiglu { 2 * inter } else { inter }
	ff_h := flux_linear(xn2, b.ff_in_w, []f32{}, seq_len, h, ff_out_dim, flux_lora_for(loras, '${prefix}.ff.linear_in'))!
	mut act := []f32{len: seq_len * inter}
	if is_swiglu {
		for r := 0; r < seq_len; r++ {
			src_off := r * 2 * inter
			dst_off := r * inter
			for d := 0; d < inter; d++ {
				g := f64(ff_h[src_off + d])
				silu_g := g / (1.0 + math.exp(-g))
				act[dst_off + d] = f32(silu_g * f64(ff_h[src_off + inter + d]))
			}
		}
	} else {
		for i, fv in ff_h {
			act[i] = f32(flux_gelu_tanh(f64(fv)))
		}
	}
	ff_o := flux_linear(act, b.ff_out_w, []f32{}, seq_len, inter, h, flux_lora_for(loras, '${prefix}.ff.linear_out'))!
	for r := 0; r < seq_len; r++ {
		off := r * h
		for d := 0; d < h; d++ {
			x[off + d] += mod_vec[5 * h + d] * ff_o[off + d]
		}
	}
	flux_assert_finite(x, '${prefix}.out')!
	return x
}

// forward_flow_map runs FLUX.3 Klein inference with source timestep, target_timestep
// flow-map conditioning, image_cond stream, 4D RoPE, LoRA hooks, and ControlNet residuals.
pub fn (m &Flux3KleinModel) forward_flow_map(img_tokens []f32, img_h int, img_w int, cond_tokens []f32, cond_h int, cond_w int, txt_embeds []f32, txt_len int, timestep f32, target_timestep f32, step_frac f32, loras &FluxLoraBundle, controls []Flux3KleinControlInput) ![]f32 {
	cfg := m.cfg
	h := cfg.hidden_size
	nh := cfg.num_attention_heads
	hd := cfg.attention_head_dim
	img_len := img_h * img_w
	cond_len := cond_h * cond_w
	if img_len <= 0 || cond_len <= 0 || txt_len <= 0 {
		return error('flux3_klein: image, cond, and text sequence lengths must be positive')
	}
	if img_tokens.len != img_len * cfg.in_channels {
		return error('flux3_klein: img_tokens len ${img_tokens.len} != ${img_len * cfg.in_channels}')
	}
	if cond_tokens.len != cond_len * cfg.cond_in_channels {
		return error('flux3_klein: cond_tokens len ${cond_tokens.len} != ${cond_len * cfg.cond_in_channels}')
	}
	if txt_embeds.len != txt_len * cfg.joint_attention_dim {
		return error('flux3_klein: txt_embeds len ${txt_embeds.len} != ${txt_len * cfg.joint_attention_dim}')
	}
	if !core.is_finite_f32(timestep) || !core.is_finite_f32(target_timestep) || !core.is_finite_f32(step_frac) {
		return error('flux3_klein: non-finite timestep/target_timestep/step_frac')
	}
	flux_assert_finite(img_tokens, 'flux3.img_tokens')!
	flux_assert_finite(cond_tokens, 'flux3.cond_tokens')!
	flux_assert_finite(txt_embeds, 'flux3.txt_embeds')!

	mut img := flux_linear(img_tokens, m.weights.img_in_w, []f32{}, img_len, cfg.in_channels, h, []core.RuntimeLoraLayer{})!
	mut cond := flux_linear(cond_tokens, m.weights.cond_in_w, []f32{}, cond_len, cfg.cond_in_channels, h, []core.RuntimeLoraLayer{})!
	mut txt := flux_linear(txt_embeds, m.weights.txt_in_w, []f32{}, txt_len, cfg.joint_attention_dim, h, []core.RuntimeLoraLayer{})!

	t_emb := flux_sinusoidal_emb(timestep * f32(1000.0), cfg.timestep_channels)
	mut vec := flux_run_mlp2(t_emb, m.weights.time_mlp)!
	if cfg.flow_map {
		tt_emb := flux_sinusoidal_emb(target_timestep * f32(1000.0), cfg.timestep_channels)
		tv := flux_run_mlp2(tt_emb, m.weights.target_time_mlp)!
		for d := 0; d < h; d++ {
			vec[d] += tv[d]
		}
	}
	mut vec_silu := []f32{len: h}
	for d := 0; d < h; d++ {
		vec_silu[d] = f32(flux_silu(f64(vec[d])))
	}

	pos_4d := flux3_build_4d_pos(txt_len, cond_h, cond_w, img_h, img_w)
	total_len := txt_len + cond_len + img_len
	img_off := (txt_len + cond_len) * h

	// Mode-specific joint 3-stream blocks (txt, image_cond, image).
	txt_keys := flux_indexed_keys('txt_mode_blocks', cfg.num_layers)
	cond_keys := flux_indexed_keys('mode_blocks.image_cond', cfg.num_layers)
	img_keys := flux_indexed_keys('mode_blocks.image', cfg.num_layers)
	sgl_keys := flux_indexed_keys('single_transformer_blocks', cfg.num_single_layers)
	mut jq := []f32{len: total_len * h}
	mut jk := []f32{len: total_len * h}
	mut jv := []f32{len: total_len * h}
	for li := 0; li < cfg.num_layers; li++ {
		tq, tk, tv, tmod := flux3_proj_qkv(txt, txt_len, vec_silu, &m.weights.txt_blocks[li], &cfg, txt_keys[li], loras)!
		cq, ck, cv, cmod := flux3_proj_qkv(cond, cond_len, vec_silu, &m.weights.cond_blocks[li], &cfg, cond_keys[li], loras)!
		iq, ik, iv, imod := flux3_proj_qkv(img, img_len, vec_silu, &m.weights.img_blocks[li], &cfg, img_keys[li], loras)!

		copy(mut jq[..txt_len * h], tq)
		copy(mut jq[txt_len * h..img_off], cq)
		copy(mut jq[img_off..], iq)
		copy(mut jk[..txt_len * h], tk)
		copy(mut jk[txt_len * h..img_off], ck)
		copy(mut jk[img_off..], ik)
		copy(mut jv[..txt_len * h], tv)
		copy(mut jv[txt_len * h..img_off], cv)
		copy(mut jv[img_off..], iv)

		flux3_apply_rope_4d(mut jq, pos_4d, total_len, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)!
		flux3_apply_rope_4d(mut jk, pos_4d, total_len, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)!
		ja := flux_sdpa(jq, jk, jv, total_len, nh, hd)!

		txt = flux3_finish_stream(txt, ja[..txt_len * h], txt_len, tmod, &m.weights.txt_blocks[li], &cfg, txt_keys[li], loras)!
		cond = flux3_finish_stream(cond, ja[txt_len * h..img_off], cond_len, cmod, &m.weights.cond_blocks[li], &cfg, cond_keys[li], loras)!
		img = flux3_finish_stream(img, ja[img_off..], img_len, imod, &m.weights.img_blocks[li], &cfg, img_keys[li], loras)!
	}

	// Unified single-stream blocks with ControlNet residual injection (weight==0 skipped).
	mut joint := []f32{len: total_len * h}
	copy(mut joint[..txt_len * h], txt)
	copy(mut joint[txt_len * h..img_off], cond)
	copy(mut joint[img_off..], img)
	total_blocks := cfg.num_layers + cfg.num_single_layers

	mut res_list := [][]f32{cap: controls.len}
	mut w_list := []f32{cap: controls.len}
	mut img_slice := []f32{len: img_len * h}
	for si := 0; si < cfg.num_single_layers; si++ {
		prefix := sgl_keys[si]
		mut q, mut k, v, mod_vec := flux3_proj_qkv(joint, total_len, vec_silu, &m.weights.single_blocks[si], &cfg, prefix, loras)!
		flux3_apply_rope_4d(mut q, pos_4d, total_len, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)!
		flux3_apply_rope_4d(mut k, pos_4d, total_len, nh, hd, cfg.axes_dims_rope, cfg.rope_theta)!
		sa := flux_sdpa(q, k, v, total_len, nh, hd)!
		joint = flux3_finish_stream(joint, sa, total_len, mod_vec, &m.weights.single_blocks[si], &cfg, prefix, loras)!

		res_list.clear()
		w_list.clear()
		for ctrl in controls {
			if ctrl.unit.weight == 0.0 || si >= ctrl.block_residuals_img.len {
				continue
			}
			eff_w := core.controlnet_effective_weight(&ctrl.unit, step_frac, cfg.num_layers + si, total_blocks)
			if eff_w == 0.0 {
				continue
			}
			res_list << ctrl.block_residuals_img[si]
			w_list << eff_w
		}
		if res_list.len > 0 {
			copy(mut img_slice, joint[img_off..])
			core.accumulate_control_residuals_f32(mut img_slice, res_list, w_list)!
			copy(mut joint[img_off..], img_slice)
		}
	}

	final_mod := flux_linear(vec_silu, m.weights.final_mod_w, m.weights.final_mod_b, 1, h, 2 * h, []core.RuntimeLoraLayer{})!
	final_img := flux_adaln_modulate(joint[img_off..], final_mod[0..h], final_mod[h..2 * h], img_len, h, cfg.eps)!
	out := flux_linear(final_img, m.weights.final_out_w, []f32{}, img_len, h, cfg.in_channels, []core.RuntimeLoraLayer{})!
	flux_assert_finite(out, 'flux3_klein.output')!
	return out
}
