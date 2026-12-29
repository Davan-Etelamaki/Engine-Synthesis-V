module cpu_arch

import encoding.binary
import hash.fnv1a
import math
import diffusion.core
import diffusion.cpu_arch_te

// QwenDitWeightFormat selects the local checkpoint quantization/storage format.
pub enum QwenDitWeightFormat {
	exl3
	bf16
	fp8
}

// QwenDitConfig describes QwenImage21Transformer2DModel (32L Causal-MMDiT) or
// QwenImageTransformer2DModel (60L v1) architectural parameters.
pub struct QwenDitConfig {
pub:
	arch                core.DiffusionArch
	num_layers          int
	hidden_size         int
	num_attention_heads int
	attention_head_dim  int
	mlp_ratio           int
	intermediate_size   int
	axes_dims_rope      [3]int
	causal_condition    bool
	context_in_dim      int
	in_channels         int
	out_channels        int
	patch_size          int
	eps                 f64
	rope_theta          f64
	weight_format       QwenDitWeightFormat = .bf16
}

// QwenDitBlockWeights stores immutable FP32 weights for one Single-Stream MMDiT block.
pub struct QwenDitBlockWeights {
pub:
	norm_q       []f32
	norm_k       []f32
	to_q         []f32
	to_k         []f32
	to_v         []f32
	to_out       []f32
	mlp_gate     []f32
	mlp_proj     []f32
	mlp_out      []f32
	pre_norm_eps f64 = 1e-6
}

// QwenDitWeights stores immutable retained BF16/FP32 tensors and block weights.
pub struct QwenDitWeights {
pub:
	img_in        []f32
	modulation_w  []f32
	norm_out_w    []f32
	proj_out_w    []f32
	time_lin1     []f32
	time_lin2     []f32
	txt_in_layer  []f32
	txt_out_layer []f32
	txt_norm      []f32
	blocks        []QwenDitBlockWeights
}

// QwenPrefixKvCache caches invariant causal text-prefix representations and K/V
// projections across denoising steps for a fixed conditioning tensor and LoRA epoch.
pub struct QwenPrefixKvCache {
pub mut:
	valid      bool
	cond_hash  u64
	cond_len   int
	lora_epoch u64
	num_layers int
	kv_dim     int
	k_prefix   [][]f32
	v_prefix   [][]f32
	txt_states [][]f32
}

// Qwen21DitExl3Layout validates the exact 224 quantized linear keys and 73 retained
// BF16 keys for a 32-layer QwenImage21Transformer2DModel EXL3 checkpoint.
pub struct Qwen21DitExl3Layout {
pub:
	quantized_keys []string
	retained_keys  []string
}

// Qwen21Dit executes QwenImage21Transformer2DModel or QwenImageTransformer2DModel
// with optional causal prefix KV-cache reuse, runtime LoRA stacks, and ControlNet residuals.
pub struct Qwen21Dit {
pub:
	cfg     QwenDitConfig
	weights QwenDitWeights
pub mut:
	active_loras map[string][]core.RuntimeLoraLayer
	lora_epoch   u64
	prefix_cache QwenPrefixKvCache
}

// qwen_dit_preset returns verified transformer dimensions for Qwen-Image 2.1 or v1.
pub fn qwen_dit_preset(arch core.DiffusionArch) !QwenDitConfig {
	return match arch {
		.qwen_image_21 {
			QwenDitConfig{
				arch:                .qwen_image_21
				num_layers:          32
				hidden_size:         4096
				num_attention_heads: 32
				attention_head_dim:  128
				mlp_ratio:           3
				intermediate_size:   12288
				axes_dims_rope:      [16, 56, 56]!
				causal_condition:    true
				context_in_dim:      4096
				in_channels:         64
				out_channels:        64
				patch_size:          1
				eps:                 1e-6
				rope_theta:          10000.0
				weight_format:       .exl3
			}
		}
		.qwen_image_v1 {
			QwenDitConfig{
				arch:                .qwen_image_v1
				num_layers:          60
				hidden_size:         3072
				num_attention_heads: 24
				attention_head_dim:  128
				mlp_ratio:           4
				intermediate_size:   12288
				axes_dims_rope:      [16, 56, 56]!
				causal_condition:    false
				context_in_dim:      3584
				in_channels:         64
				out_channels:        16
				patch_size:          2
				eps:                 1e-6
				rope_theta:          10000.0
				weight_format:       .bf16
			}
		}
		else {
			error('unsupported Qwen DiT architecture: ${arch.str()}')
		}
	}
}

// validate checks transformer dimensions, rotary axis sums, patch sizes, and eps.
pub fn (c &QwenDitConfig) validate() ! {
	if c.arch != .qwen_image_21 && c.arch != .qwen_image_v1 {
		return error('Qwen21Dit only supports qwen_image_21 or qwen_image_v1, got ${c.arch.str()}')
	}
	if c.num_layers <= 0 || c.hidden_size <= 0 || c.num_attention_heads <= 0
		|| c.attention_head_dim <= 0 || c.intermediate_size <= 0 || c.context_in_dim <= 0
		|| c.in_channels <= 0 || c.out_channels <= 0 || c.patch_size <= 0 {
		return error('qwen dit config dims must be positive')
	}
	if c.hidden_size != c.num_attention_heads * c.attention_head_dim {
		return error('qwen dit hidden_size (${c.hidden_size}) != heads * head_dim (${c.num_attention_heads * c.attention_head_dim})')
	}
	if c.attention_head_dim % 2 != 0 {
		return error('qwen dit attention_head_dim (${c.attention_head_dim}) must be even')
	}
	if c.axes_dims_rope[0] < 0 || c.axes_dims_rope[1] < 0 || c.axes_dims_rope[2] < 0
		|| c.axes_dims_rope[0] % 2 != 0 || c.axes_dims_rope[1] % 2 != 0
		|| c.axes_dims_rope[2] % 2 != 0 {
		return error('qwen dit axes_dims_rope entries must be non-negative and even')
	}
	if c.axes_dims_rope[0] + c.axes_dims_rope[1] + c.axes_dims_rope[2] != c.attention_head_dim {
		return error('qwen dit axes_dims_rope sum must equal attention_head_dim (${c.attention_head_dim})')
	}
	if c.eps <= 0.0 || math.is_nan(c.eps) || math.is_inf(c.eps, 0) {
		return error('qwen dit eps must be finite and > 0')
	}
	if c.rope_theta <= 0.0 || math.is_nan(c.rope_theta) || math.is_inf(c.rope_theta, 0) {
		return error('qwen dit rope_theta must be finite and > 0')
	}
}

// build_qwen21_dit_exl3_layout enumerates the exact 224 quantized linear layer
// names and 73 retained BF16 tensor names for QwenImage21Transformer2DModel.
pub fn build_qwen21_dit_exl3_layout(num_layers int) Qwen21DitExl3Layout {
	layer_suffixes := [
		'attn.to_q',
		'attn.to_k',
		'attn.to_v',
		'attn.to_out.0',
		'img_mlp.gate_layer',
		'img_mlp.proj',
		'img_mlp.out',
	]
	mut qkeys := []string{cap: num_layers * layer_suffixes.len}
	mut rkeys := []string{cap: 9 + num_layers * 2}
	rkeys << 'img_in.weight'
	rkeys << 'modulation.1.weight'
	rkeys << 'norm_out.linear.weight'
	rkeys << 'proj_out.weight'
	rkeys << 'time_text_embed.timestep_embedder.linear_1.weight'
	rkeys << 'time_text_embed.timestep_embedder.linear_2.weight'
	rkeys << 'txt_in.in_layer.weight'
	rkeys << 'txt_in.out_layer.weight'
	rkeys << 'txt_in.text_norm.weight'
	for i := 0; i < num_layers; i++ {
		for suf in layer_suffixes {
			qkeys << 'transformer_blocks.${i}.${suf}'
		}
		rkeys << 'transformer_blocks.${i}.attn.norm_k.weight'
		rkeys << 'transformer_blocks.${i}.attn.norm_q.weight'
	}
	return Qwen21DitExl3Layout{
		quantized_keys: qkeys
		retained_keys:  rkeys
	}
}

// validate_qwen21_dit_exl3_manifest checks that an Exl3DiffusionManifest contains
// all 224 expected EXL3 layers with supported bits (3/4/5) and zero mcg/mul1/bias drift.
pub fn validate_qwen21_dit_exl3_manifest(m &core.Exl3DiffusionManifest, num_layers int) !int {
	layout := build_qwen21_dit_exl3_layout(num_layers)
	mut present := map[string]core.Exl3LayerEntry{}
	for entry in m.layers {
		if entry.bits != 3 && entry.bits != 4 && entry.bits != 5 {
			return error('unsupported EXL3 bit width ${entry.bits} for layer ${entry.name} (expected 3, 4, or 5)')
		}
		if entry.mcg || entry.mul1 || entry.bias {
			return error('EXL3 layer ${entry.name} must have mcg=false, mul1=false, bias=false')
		}
		present[entry.name] = entry
	}
	for want in layout.quantized_keys {
		if want !in present {
			return error('missing required EXL3 layer in manifest: ${want}')
		}
	}
	return layout.quantized_keys.len
}

// patchify_latents_f32 converts NCHW [C, H, W] latents into row-major token patches
// [tok_h * tok_w, C * p * p] with patch_size p.
pub fn patchify_latents_f32(latent []f32, c int, h int, w int, patch_size int) !([]f32, int, int) {
	if c <= 0 || h <= 0 || w <= 0 || patch_size <= 0 {
		return error('patchify dims must be positive')
	}
	if h % patch_size != 0 || w % patch_size != 0 {
		return error('latent ${w}x${h} not divisible by patch_size=${patch_size}')
	}
	if latent.len != c * h * w {
		return error('patchify len mismatch: got ${latent.len}, expected ${c * h * w}')
	}
	ph := h / patch_size
	pw := w / patch_size
	pdim := c * patch_size * patch_size
	mut tokens := []f32{len: ph * pw * pdim}
	hw := h * w
	for ty := 0; ty < ph; ty++ {
		for tx := 0; tx < pw; tx++ {
			t_off := (ty * pw + tx) * pdim
			mut k := 0
			for ch := 0; ch < c; ch++ {
				for dy := 0; dy < patch_size; dy++ {
					for dx := 0; dx < patch_size; dx++ {
						y := ty * patch_size + dy
						x := tx * patch_size + dx
						tokens[t_off + k] = latent[ch * hw + y * w + x]
						k++
					}
				}
			}
		}
	}
	return tokens, pw, ph
}

// unpatchify_latents_f32 converts token patches [pw * ph, C * p * p] back into
// NCHW [C, ph * p, pw * p] latents.
pub fn unpatchify_latents_f32(tokens []f32, c int, pw int, ph int, patch_size int) ![]f32 {
	if c <= 0 || pw <= 0 || ph <= 0 || patch_size <= 0 {
		return error('unpatchify dims must be positive')
	}
	pdim := c * patch_size * patch_size
	if tokens.len != pw * ph * pdim {
		return error('unpatchify len mismatch: got ${tokens.len}, expected ${pw * ph * pdim}')
	}
	h := ph * patch_size
	w := pw * patch_size
	hw := h * w
	mut latent := []f32{len: c * hw}
	for ty := 0; ty < ph; ty++ {
		for tx := 0; tx < pw; tx++ {
			t_off := (ty * pw + tx) * pdim
			mut k := 0
			for ch := 0; ch < c; ch++ {
				for dy := 0; dy < patch_size; dy++ {
					for dx := 0; dx < patch_size; dx++ {
						y := ty * patch_size + dy
						x := tx * patch_size + dx
						latent[ch * hw + y * w + x] = tokens[t_off + k]
						k++
					}
				}
			}
		}
	}
	return latent
}

fn validate_dit_weights(cfg &QwenDitConfig, w &QwenDitWeights) ! {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	if w.img_in.len != h * in_p || w.proj_out_w.len != out_p * h {
		return error('qwen dit img_in/proj_out len mismatch')
	}
	if w.modulation_w.len != 4 * h * h || w.norm_out_w.len != h * h {
		return error('qwen dit modulation/norm_out len mismatch')
	}
	if w.time_lin1.len != h * h || w.time_lin2.len != h * h {
		return error('qwen dit time embedder len mismatch')
	}
	if w.txt_in_layer.len != h * cfg.context_in_dim || w.txt_out_layer.len != h * h
		|| w.txt_norm.len != cfg.context_in_dim {
		return error('qwen dit txt_in len mismatch')
	}
	if w.blocks.len != cfg.num_layers {
		return error('qwen dit blocks len mismatch: got ${w.blocks.len}, expected ${cfg.num_layers}')
	}
	cpu_arch_te.assert_all_finite_f32(w.img_in, 'dit.img_in')!
	cpu_arch_te.assert_all_finite_f32(w.modulation_w, 'dit.modulation_w')!
	cpu_arch_te.assert_all_finite_f32(w.norm_out_w, 'dit.norm_out_w')!
	cpu_arch_te.assert_all_finite_f32(w.proj_out_w, 'dit.proj_out_w')!
	cpu_arch_te.assert_all_finite_f32(w.time_lin1, 'dit.time_lin1')!
	cpu_arch_te.assert_all_finite_f32(w.time_lin2, 'dit.time_lin2')!
	cpu_arch_te.assert_all_finite_f32(w.txt_in_layer, 'dit.txt_in_layer')!
	cpu_arch_te.assert_all_finite_f32(w.txt_out_layer, 'dit.txt_out_layer')!
	cpu_arch_te.assert_all_finite_f32(w.txt_norm, 'dit.txt_norm')!
	for i, blk in w.blocks {
		if blk.norm_q.len != cfg.attention_head_dim || blk.norm_k.len != cfg.attention_head_dim {
			return error('dit block ${i} norm_q/k len mismatch')
		}
		if blk.to_q.len != h * h || blk.to_k.len != h * h || blk.to_v.len != h * h
			|| blk.to_out.len != h * h {
			return error('dit block ${i} attn weight len mismatch')
		}
		if blk.mlp_gate.len != inter * h || blk.mlp_proj.len != inter * h
			|| blk.mlp_out.len != h * inter {
			return error('dit block ${i} mlp weight len mismatch')
		}
		cpu_arch_te.assert_all_finite_f32(blk.norm_q, 'dit.block.${i}.norm_q')!
		cpu_arch_te.assert_all_finite_f32(blk.norm_k, 'dit.block.${i}.norm_k')!
		cpu_arch_te.assert_all_finite_f32(blk.to_q, 'dit.block.${i}.to_q')!
		cpu_arch_te.assert_all_finite_f32(blk.to_k, 'dit.block.${i}.to_k')!
		cpu_arch_te.assert_all_finite_f32(blk.to_v, 'dit.block.${i}.to_v')!
		cpu_arch_te.assert_all_finite_f32(blk.to_out, 'dit.block.${i}.to_out')!
		cpu_arch_te.assert_all_finite_f32(blk.mlp_gate, 'dit.block.${i}.mlp_gate')!
		cpu_arch_te.assert_all_finite_f32(blk.mlp_proj, 'dit.block.${i}.mlp_proj')!
		cpu_arch_te.assert_all_finite_f32(blk.mlp_out, 'dit.block.${i}.mlp_out')!
	}
}

// new_qwen21_dit validates configuration and weights and constructs a Qwen21Dit.
pub fn new_qwen21_dit(cfg &QwenDitConfig, weights &QwenDitWeights) !Qwen21Dit {
	cfg.validate()!
	validate_dit_weights(cfg, weights)!
	return Qwen21Dit{
		cfg:          *cfg
		weights:      *weights
		active_loras: map[string][]core.RuntimeLoraLayer{}
	}
}

// arch satisfies DiffusionBackbone.
pub fn (d &Qwen21Dit) arch() core.DiffusionArch {
	return d.cfg.arch
}

// set_active_loras replaces active runtime LoRA stacks without mutating base weights
// and invalidates the prefix KV-cache because text projections may change.
pub fn (mut d Qwen21Dit) set_active_loras(loras map[string][]core.RuntimeLoraLayer) {
	d.active_loras = loras.clone()
	d.lora_epoch++
	d.invalidate_prefix_cache()
}

// clear_active_loras removes all active runtime LoRAs so subsequent predictions
// match the unadapted baseline bit-for-bit.
pub fn (mut d Qwen21Dit) clear_active_loras() {
	d.active_loras = map[string][]core.RuntimeLoraLayer{}
	d.lora_epoch++
	d.invalidate_prefix_cache()
}

// invalidate_prefix_cache clears cached causal text-prefix K/V states.
pub fn (mut d Qwen21Dit) invalidate_prefix_cache() {
	d.prefix_cache = QwenPrefixKvCache{}
}

fn hash_f32_slice(data []f32) u64 {
	mut bytes := []u8{len: data.len * 4}
	for i, v in data {
		binary.little_endian_put_u32(mut bytes[i * 4..(i + 1) * 4], math.f32_bits(v))
	}
	return fnv1a.sum64(bytes)
}

fn dit_linear_lora_f32(d &Qwen21Dit, key string, x []f32, w []f32, rows int, in_dim int, out_dim int) ![]f32 {
	mut out := cpu_arch_te.qwen_linear_f32(x, w, rows, in_dim, out_dim)
	if stack := d.active_loras[key] {
		if stack.len > 0 {
			core.apply_lora_stack_cpu_f32(x, mut out, rows, in_dim, out_dim, stack)!
		}
	}
	return out
}

fn dit_qk_rmsnorm_f32(mut x []f32, gamma []f32, seq_len int, num_heads int, head_dim int, eps f64) {
	stride := num_heads * head_dim
	for s := 0; s < seq_len; s++ {
		for hd := 0; hd < num_heads; hd++ {
			off := s * stride + hd * head_dim
			mut ss := 0.0
			for j := 0; j < head_dim; j++ {
				v := f64(x[off + j])
				ss += v * v
			}
			inv := 1.0 / math.sqrt(ss / f64(head_dim) + eps)
			for j := 0; j < head_dim; j++ {
				x[off + j] = f32(f64(x[off + j]) * inv * f64(gamma[j]))
			}
		}
	}
}

fn dit_layernorm_f32(x []f32, rows int, dim int, eps f64) []f32 {
	mut out := []f32{len: rows * dim}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut mean := 0.0
		for j := 0; j < dim; j++ {
			mean += f64(x[off + j])
		}
		mean /= f64(dim)
		mut var := 0.0
		for j := 0; j < dim; j++ {
			d := f64(x[off + j]) - mean
			var += d * d
		}
		inv := 1.0 / math.sqrt(var / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = f32((f64(x[off + j]) - mean) * inv)
		}
	}
	return out
}

fn dit_zero_center_rmsnorm_f32(x []f32, gamma []f32, rows int, dim int, eps f64) []f32 {
	mut out := []f32{len: rows * dim}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut ss := 0.0
		for j := 0; j < dim; j++ {
			v := f64(x[off + j])
			ss += v * v
		}
		inv := 1.0 / math.sqrt(ss / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = f32(f64(x[off + j]) * inv * (f64(gamma[j]) + 1.0))
		}
	}
	return out
}

fn dit_gelu_tanh_f64(x f64) f64 {
	// Matches PyTorch nn.GELU(approximate="tanh").
	k := 0.7978845608028654 // sqrt(2 / pi)
	inner := k * (x + 0.044715 * x * x * x)
	return 0.5 * x * (1.0 + math.tanh(inner))
}

fn dit_qwen21_txt_pos(cond_len int) []cpu_arch_te.QwenPos3D {
	mut pos := []cpu_arch_te.QwenPos3D{len: cond_len}
	for i := 0; i < cond_len; i++ {
		pos[i] = cpu_arch_te.QwenPos3D{t: i, h: i, w: i}
	}
	return pos
}

fn dit_qwen21_img_pos(cond_len int, ph int, pw int) []cpu_arch_te.QwenPos3D {
	mut pos := []cpu_arch_te.QwenPos3D{len: ph * pw}
	h_start := -(ph - ph / 2)
	w_start := -(pw - pw / 2)
	for ty := 0; ty < ph; ty++ {
		for tx := 0; tx < pw; tx++ {
			pos[ty * pw + tx] = cpu_arch_te.QwenPos3D{t: cond_len, h: h_start + ty, w: w_start + tx}
		}
	}
	return pos
}

fn dit_apply_3d_rope_interleaved_f32(mut x []f32, pos []cpu_arch_te.QwenPos3D, num_heads int, head_dim int, axes [3]int, theta f64) {
	stride := num_heads * head_dim
	for s, p in pos {
		mut offset := 0
		for axis_idx := 0; axis_idx < 3; axis_idx++ {
			adim := axes[axis_idx]
			half := adim / 2
			coord := cpu_arch_te.qwen_pos_coord(p, axis_idx)
			for j := 0; j < half; j++ {
				freq := 1.0 / math.pow(theta, f64(2 * j) / f64(adim))
				angle := coord * freq
				cs := f32(math.cos(angle))
				sn := f32(math.sin(angle))
				i0 := offset + 2 * j
				i1 := i0 + 1
				for hd := 0; hd < num_heads; hd++ {
					b := s * stride + hd * head_dim
					x0 := x[b + i0]
					x1 := x[b + i1]
					x[b + i0] = x0 * cs - x1 * sn
					x[b + i1] = x0 * sn + x1 * cs
				}
			}
			offset += adim
		}
	}
}

fn dit_apply_3d_rope_f32(mut x []f32, pos []cpu_arch_te.QwenPos3D, num_heads int, head_dim int, axes [3]int, theta f64) {
	stride := num_heads * head_dim
	for s, p in pos {
		mut offset := 0
		for axis_idx := 0; axis_idx < 3; axis_idx++ {
			adim := axes[axis_idx]
			half := adim / 2
			coord := cpu_arch_te.qwen_pos_coord(p, axis_idx)
			for j := 0; j < half; j++ {
				freq := 1.0 / math.pow(theta, f64(2 * j) / f64(adim))
				angle := coord * freq
				cs := f32(math.cos(angle))
				sn := f32(math.sin(angle))
				for hd := 0; hd < num_heads; hd++ {
					b := s * stride + hd * head_dim + offset
					x0 := x[b + j]
					x1 := x[b + j + half]
					x[b + j] = x0 * cs - x1 * sn
					x[b + j + half] = x0 * sn + x1 * cs
				}
			}
			offset += adim
		}
	}
}

fn dit_timestep_embed_f32(d &Qwen21Dit, sigma f32) []f32 {
	h := d.cfg.hidden_size
	sinu_dim := if h > 0 && d.weights.time_lin1.len > 0 && d.weights.time_lin1.len % h == 0 {
		d.weights.time_lin1.len / h
	} else {
		h
	}
	half := sinu_dim / 2
	mut sinu := []f32{len: sinu_dim}
	t := f64(sigma) * 1000.0
	for i := 0; i < half; i++ {
		freq := if d.cfg.arch == .qwen_image_21 {
			math.exp(-math.log(10000.0) * f64(i) / f64(half))
		} else {
			math.exp(-math.log(10000.0) * f64(i) / f64(if half > 1 { half - 1 } else { 1 }))
		}
		ang := t * freq
		sinu[i] = f32(math.cos(ang))
		sinu[i + half] = f32(math.sin(ang))
	}
	h1 := cpu_arch_te.qwen_linear_f32(sinu, d.weights.time_lin1, 1, sinu_dim, h)
	mut a1 := []f32{len: h}
	for i, v in h1 {
		a1[i] = f32(cpu_arch_te.qwen_silu_f64(f64(v)))
	}
	return cpu_arch_te.qwen_linear_f32(a1, d.weights.time_lin2, 1, h, h)
}

fn dit_unit_rmsnorm_f32(x []f32, rows int, dim int, eps f64) []f32 {
	ones := []f32{len: dim, init: f32(1.0)}
	return cpu_arch_te.qwen_rmsnorm_f32(x, ones, rows, dim, eps)
}

fn dit_build_prefix_cache(d &Qwen21Dit, cond []f32, cond_len int) !QwenPrefixKvCache {
	h := d.cfg.hidden_size
	n_h := d.cfg.num_attention_heads
	hd := d.cfg.attention_head_dim
	is_v21 := d.cfg.arch == .qwen_image_21
	scale := 1.0 / math.sqrt(f64(hd))

	mut txt_pos := []cpu_arch_te.QwenPos3D{}
	if is_v21 {
		txt_pos = dit_qwen21_txt_pos(cond_len)
	} else {
		txt_pos = []cpu_arch_te.QwenPos3D{len: cond_len}
		for i := 0; i < cond_len; i++ {
			txt_pos[i] = cpu_arch_te.QwenPos3D{t: 0, h: 0, w: i}
		}
	}
	tn := if is_v21 {
		dit_zero_center_rmsnorm_f32(cond, d.weights.txt_norm, cond_len, d.cfg.context_in_dim,
			d.cfg.eps)
	} else {
		cpu_arch_te.qwen_rmsnorm_f32(cond, d.weights.txt_norm, cond_len, d.cfg.context_in_dim, d.cfg.eps)
	}
	t1 := cpu_arch_te.qwen_linear_f32(tn, d.weights.txt_in_layer, cond_len, d.cfg.context_in_dim, h)
	mut ta := []f32{len: t1.len}
	for i, v in t1 {
		ta[i] = if is_v21 {
			f32(dit_gelu_tanh_f64(f64(v)))
		} else {
			f32(cpu_arch_te.qwen_silu_f64(f64(v)))
		}
	}
	mut txt := cpu_arch_te.qwen_linear_f32(ta, d.weights.txt_out_layer, cond_len, h, h)

	// Qwen-Image 2.1 causal_condition=true modulates prefix tokens from t=0:
	// modulation = [scale1, gate1, scale2, gate2], gates pass through tanh().
	mut p_scale1 := []f32{}
	mut p_gate1 := []f32{}
	mut p_scale2 := []f32{}
	mut p_gate2 := []f32{}
	if is_v21 && d.cfg.causal_condition {
		t0_emb := dit_timestep_embed_f32(d, 0.0)
		mut t0_silu := []f32{len: h}
		for i, v in t0_emb {
			t0_silu[i] = f32(cpu_arch_te.qwen_silu_f64(f64(v)))
		}
		m0 := cpu_arch_te.qwen_linear_f32(t0_silu, d.weights.modulation_w, 1, h, 4 * h)
		p_scale1 = m0[0..h].clone()
		p_gate1 = []f32{len: h}
		p_scale2 = m0[2 * h..3 * h].clone()
		p_gate2 = []f32{len: h}
		for j := 0; j < h; j++ {
			p_gate1[j] = f32(math.tanh(f64(m0[h + j])))
			p_gate2[j] = f32(math.tanh(f64(m0[3 * h + j])))
		}
	}

	mut k_layers := [][]f32{len: d.cfg.num_layers, init: []f32{len: cond_len * h}}
	mut v_layers := [][]f32{len: d.cfg.num_layers, init: []f32{len: cond_len * h}}
	mut states := [][]f32{len: d.cfg.num_layers, init: []f32{len: cond_len * h}}
	mut attn_out := []f32{len: cond_len * h}
	mut scores := []f64{len: cond_len}
	mut act := []f32{len: cond_len * d.cfg.intermediate_size}
	q_keys, k_keys, v_keys, o_keys, g_keys, p_keys, m_keys := dit_build_block_lora_keys(d.cfg.num_layers)

	for l, blk in d.weights.blocks {
		copy(mut states[l], txt)
		mut normed := if is_v21 {
			dit_layernorm_f32(txt, cond_len, h, blk.pre_norm_eps)
		} else {
			dit_unit_rmsnorm_f32(txt, cond_len, h, blk.pre_norm_eps)
		}
		if p_scale1.len == h {
			for r := 0; r < cond_len; r++ {
				off := r * h
				for j := 0; j < h; j++ {
					normed[off + j] *= (f32(1.0) + p_scale1[j])
				}
			}
		}
		mut q := dit_linear_lora_f32(d, q_keys[l], normed, blk.to_q, cond_len, h, h)!
		mut k := dit_linear_lora_f32(d, k_keys[l], normed, blk.to_k, cond_len, h, h)!
		v := dit_linear_lora_f32(d, v_keys[l], normed, blk.to_v, cond_len, h, h)!
		dit_qk_rmsnorm_f32(mut q, blk.norm_q, cond_len, n_h, hd, d.cfg.eps)
		dit_qk_rmsnorm_f32(mut k, blk.norm_k, cond_len, n_h, hd, d.cfg.eps)
		if is_v21 {
			dit_apply_3d_rope_interleaved_f32(mut q, txt_pos, n_h, hd, d.cfg.axes_dims_rope,
				d.cfg.rope_theta)
			dit_apply_3d_rope_interleaved_f32(mut k, txt_pos, n_h, hd, d.cfg.axes_dims_rope,
				d.cfg.rope_theta)
		} else {
			dit_apply_3d_rope_f32(mut q, txt_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)
			dit_apply_3d_rope_f32(mut k, txt_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)
		}
		copy(mut k_layers[l], k)
		copy(mut v_layers[l], v)

		// Causal prefix self-attention (independent of noisy image tokens & sigma).
		for qi := 0; qi < cond_len; qi++ {
			for qh := 0; qh < n_h; qh++ {
				q_off := qi * h + qh * hd
				mut ms := -1e300
				for ki := 0; ki <= qi; ki++ {
					k_off := ki * h + qh * hd
					mut dot := 0.0
					for j := 0; j < hd; j++ {
						dot += f64(q[q_off + j]) * f64(k[k_off + j])
					}
					sc := dot * scale
					scores[ki] = sc
					if sc > ms {
						ms = sc
					}
				}
				mut den := 0.0
				for ki := 0; ki <= qi; ki++ {
					e := math.exp(scores[ki] - ms)
					scores[ki] = e
					den += e
				}
				for j := 0; j < hd; j++ {
					mut acc := 0.0
					for ki := 0; ki <= qi; ki++ {
						acc += (scores[ki] / den) * f64(v[ki * h + qh * hd + j])
					}
					attn_out[q_off + j] = f32(acc)
				}
			}
		}
		o := dit_linear_lora_f32(d, o_keys[l], attn_out, blk.to_out, cond_len, h, h)!
		if p_gate1.len == h {
			for r := 0; r < cond_len; r++ {
				off := r * h
				for j := 0; j < h; j++ {
					txt[off + j] += p_gate1[j] * o[off + j]
				}
			}
		} else {
			for i := 0; i < txt.len; i++ {
				txt[i] += o[i]
			}
		}
		mut n2 := if is_v21 {
			dit_layernorm_f32(txt, cond_len, h, blk.pre_norm_eps)
		} else {
			dit_unit_rmsnorm_f32(txt, cond_len, h, blk.pre_norm_eps)
		}
		if p_scale2.len == h {
			for r := 0; r < cond_len; r++ {
				off := r * h
				for j := 0; j < h; j++ {
					n2[off + j] *= (f32(1.0) + p_scale2[j])
				}
			}
		}
		g := dit_linear_lora_f32(d, g_keys[l], n2, blk.mlp_gate, cond_len, h, d.cfg.intermediate_size)!
		p := dit_linear_lora_f32(d, p_keys[l], n2, blk.mlp_proj, cond_len, h, d.cfg.intermediate_size)!
		for i := 0; i < g.len; i++ {
			act[i] = f32(cpu_arch_te.qwen_silu_f64(f64(g[i])) * f64(p[i]))
		}
		mo := dit_linear_lora_f32(d, m_keys[l], act, blk.mlp_out, cond_len, d.cfg.intermediate_size, h)!
		if p_gate2.len == h {
			for r := 0; r < cond_len; r++ {
				off := r * h
				for j := 0; j < h; j++ {
					txt[off + j] += p_gate2[j] * mo[off + j]
				}
			}
		} else {
			for i := 0; i < txt.len; i++ {
				txt[i] += mo[i]
			}
		}
	}
	return QwenPrefixKvCache{
		valid:      true
		cond_hash:  hash_f32_slice(cond)
		cond_len:   cond_len
		lora_epoch: d.lora_epoch
		num_layers: d.cfg.num_layers
		kv_dim:     h
		k_prefix:   k_layers
		v_prefix:   v_layers
		txt_states: states
	}
}

fn dit_build_block_lora_keys(num_layers int) ([]string, []string, []string, []string, []string, []string, []string) {
	mut qk := []string{len: num_layers}
	mut kk := []string{len: num_layers}
	mut vk := []string{len: num_layers}
	mut ok := []string{len: num_layers}
	mut gk := []string{len: num_layers}
	mut pk := []string{len: num_layers}
	mut mk := []string{len: num_layers}
	for l := 0; l < num_layers; l++ {
		prefix := 'transformer_blocks.${l}'
		qk[l] = '${prefix}.attn.to_q'
		kk[l] = '${prefix}.attn.to_k'
		vk[l] = '${prefix}.attn.to_v'
		ok[l] = '${prefix}.attn.to_out.0'
		gk[l] = '${prefix}.img_mlp.gate_layer'
		pk[l] = '${prefix}.img_mlp.proj'
		mk[l] = '${prefix}.img_mlp.out'
	}
	return qk, kk, vk, ok, gk, pk, mk
}

fn dit_forward_with_cache(d &Qwen21Dit, cache &QwenPrefixKvCache, latent []f32, sigma f32, width int, height int, controls [][]f32, control_weights []f32) ![]f32 {
	if !core.is_finite_f32(sigma) {
		return error('dit predict: non-finite sigma=${sigma}')
	}
	cpu_arch_te.assert_all_finite_f32(latent, 'dit.latent_in')!
	h := d.cfg.hidden_size
	n_h := d.cfg.num_attention_heads
	hd := d.cfg.attention_head_dim
	is_v21 := d.cfg.arch == .qwen_image_21
	cond_len := cache.cond_len
	scale := 1.0 / math.sqrt(f64(hd))
	in_p := d.cfg.in_channels * d.cfg.patch_size * d.cfg.patch_size

	patches, pw, ph := patchify_latents_f32(latent, d.cfg.in_channels, height, width, d.cfg.patch_size)!
	img_len := pw * ph
	mut img_pos := []cpu_arch_te.QwenPos3D{}
	if is_v21 {
		img_pos = dit_qwen21_img_pos(cond_len, ph, pw)
	} else {
		img_pos = []cpu_arch_te.QwenPos3D{len: img_len}
		for ty := 0; ty < ph; ty++ {
			for tx := 0; tx < pw; tx++ {
				img_pos[ty * pw + tx] = cpu_arch_te.QwenPos3D{t: 1, h: ty, w: tx}
			}
		}
	}

	mut x := cpu_arch_te.qwen_linear_f32(patches, d.weights.img_in, img_len, in_p, h)
	t_emb := dit_timestep_embed_f32(d, sigma)
	mut t_silu := []f32{len: h}
	for i, v in t_emb {
		t_silu[i] = f32(cpu_arch_te.qwen_silu_f64(f64(v)))
	}
	mods := cpu_arch_te.qwen_linear_f32(t_silu, d.weights.modulation_w, 1, h, 4 * h)
	mut v21_gate1 := []f32{}
	mut v21_gate2 := []f32{}
	if is_v21 {
		v21_gate1 = []f32{len: h}
		v21_gate2 = []f32{len: h}
		for j := 0; j < h; j++ {
			v21_gate1[j] = f32(math.tanh(f64(mods[h + j])))
			v21_gate2[j] = f32(math.tanh(f64(mods[3 * h + j])))
		}
	}
	// Qwen-Image 2.1: [scale1, gate1, scale2, gate2] (no shift, tanh gates, LayerNorm).
	// Qwen-Image v1 fallback: [shift_msa, scale_msa, gate_msa, gate_mlp].
	scale1 := if is_v21 { mods[0..h] } else { mods[h..2 * h] }
	shift1 := mods[0..h]
	gate1 := if is_v21 { v21_gate1 } else { mods[2 * h..3 * h] }
	scale2 := mods[2 * h..3 * h]
	gate2 := if is_v21 { v21_gate2 } else { mods[3 * h..4 * h] }

	use_ctrl_w := controls.len > 0 && control_weights.len == controls.len
	kv_total := cond_len + img_len
	mut attn_out := []f32{len: img_len * h}
	mut scores := []f64{len: kv_total}
	mut act := []f32{len: img_len * d.cfg.intermediate_size}
	q_keys, k_keys, v_keys, o_keys, g_keys, p_keys, m_keys := dit_build_block_lora_keys(d.cfg.num_layers)
	for l, blk in d.weights.blocks {
		mut n1 := if is_v21 {
			dit_layernorm_f32(x, img_len, h, blk.pre_norm_eps)
		} else {
			dit_unit_rmsnorm_f32(x, img_len, h, blk.pre_norm_eps)
		}
		for r := 0; r < img_len; r++ {
			off := r * h
			for j := 0; j < h; j++ {
				if is_v21 {
					n1[off + j] = (f32(1.0) + scale1[j]) * n1[off + j]
				} else {
					n1[off + j] = (f32(1.0) + scale1[j]) * n1[off + j] + shift1[j]
				}
			}
		}
		mut q := dit_linear_lora_f32(d, q_keys[l], n1, blk.to_q, img_len, h, h)!
		mut k := dit_linear_lora_f32(d, k_keys[l], n1, blk.to_k, img_len, h, h)!
		v := dit_linear_lora_f32(d, v_keys[l], n1, blk.to_v, img_len, h, h)!
		dit_qk_rmsnorm_f32(mut q, blk.norm_q, img_len, n_h, hd, d.cfg.eps)
		dit_qk_rmsnorm_f32(mut k, blk.norm_k, img_len, n_h, hd, d.cfg.eps)
		if is_v21 {
			dit_apply_3d_rope_interleaved_f32(mut q, img_pos, n_h, hd, d.cfg.axes_dims_rope,
				d.cfg.rope_theta)
			dit_apply_3d_rope_interleaved_f32(mut k, img_pos, n_h, hd, d.cfg.axes_dims_rope,
				d.cfg.rope_theta)
		} else {
			dit_apply_3d_rope_f32(mut q, img_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)
			dit_apply_3d_rope_f32(mut k, img_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)
		}

		kp := cache.k_prefix[l]
		vp := cache.v_prefix[l]
		for qi := 0; qi < img_len; qi++ {
			for qh := 0; qh < n_h; qh++ {
				q_off := qi * h + qh * hd
				mut ms := -1e300
				for ki := 0; ki < kv_total; ki++ {
					mut dot := 0.0
					if ki < cond_len {
						k_off := ki * h + qh * hd
						for j := 0; j < hd; j++ {
							dot += f64(q[q_off + j]) * f64(kp[k_off + j])
						}
					} else {
						k_off := (ki - cond_len) * h + qh * hd
						for j := 0; j < hd; j++ {
							dot += f64(q[q_off + j]) * f64(k[k_off + j])
						}
					}
					sc := dot * scale
					scores[ki] = sc
					if sc > ms {
						ms = sc
					}
				}
				mut den := 0.0
				for ki := 0; ki < kv_total; ki++ {
					e := math.exp(scores[ki] - ms)
					scores[ki] = e
					den += e
				}
				for j := 0; j < hd; j++ {
					mut acc := 0.0
					for ki := 0; ki < kv_total; ki++ {
						val := if ki < cond_len {
							vp[ki * h + qh * hd + j]
						} else {
							v[(ki - cond_len) * h + qh * hd + j]
						}
						acc += (scores[ki] / den) * f64(val)
					}
					attn_out[q_off + j] = f32(acc)
				}
			}
		}
		ao := dit_linear_lora_f32(d, o_keys[l], attn_out, blk.to_out, img_len, h, h)!
		for r := 0; r < img_len; r++ {
			off := r * h
			for j := 0; j < h; j++ {
				x[off + j] += gate1[j] * ao[off + j]
			}
		}
		mut n2 := if is_v21 {
			dit_layernorm_f32(x, img_len, h, blk.pre_norm_eps)
		} else {
			dit_unit_rmsnorm_f32(x, img_len, h, blk.pre_norm_eps)
		}
		if is_v21 {
			for r := 0; r < img_len; r++ {
				off := r * h
				for j := 0; j < h; j++ {
					n2[off + j] *= (f32(1.0) + scale2[j])
				}
			}
		}
		g := dit_linear_lora_f32(d, g_keys[l], n2, blk.mlp_gate, img_len, h, d.cfg.intermediate_size)!
		p := dit_linear_lora_f32(d, p_keys[l], n2, blk.mlp_proj, img_len, h, d.cfg.intermediate_size)!
		for i := 0; i < g.len; i++ {
			act[i] = f32(cpu_arch_te.qwen_silu_f64(f64(g[i])) * f64(p[i]))
		}
		mo := dit_linear_lora_f32(d, m_keys[l], act, blk.mlp_out, img_len, d.cfg.intermediate_size, h)!
		for r := 0; r < img_len; r++ {
			off := r * h
			for j := 0; j < h; j++ {
				x[off + j] += gate2[j] * mo[off + j]
			}
		}
		// ControlNet block-residual injection (weight == 0.0 skips addition for exact identity).
		if l < controls.len && controls[l].len > 0 {
			w_ctrl := if use_ctrl_w { control_weights[l] } else { f32(1.0) }
			if is_v21 {
				_ = qwen21_fun_inject_hints_at_layer_f32(mut x, [controls[l]], [l], l,
					w_ctrl)!
			} else {
				core.accumulate_control_residuals_f32(mut x, [controls[l]], [w_ctrl])!
			}
		}
	}
	// QwenImage21AdaLayerNormContinuous (scale-only):
	// out_scale = norm_out.linear(silu(temb)); out = proj_out(norm(x) * (1 + out_scale)).
	mut no := if is_v21 {
		dit_layernorm_f32(x, img_len, h, d.cfg.eps)
	} else {
		dit_unit_rmsnorm_f32(x, img_len, h, d.cfg.eps)
	}
	out_scale := cpu_arch_te.qwen_linear_f32(t_silu, d.weights.norm_out_w, 1, h, h)
	for r := 0; r < img_len; r++ {
		off := r * h
		for j := 0; j < h; j++ {
			no[off + j] *= (f32(1.0) + out_scale[j])
		}
	}
	out_patches := cpu_arch_te.qwen_linear_f32(no, d.weights.proj_out_w, img_len, h, d.cfg.out_channels * d.cfg.patch_size * d.cfg.patch_size)
	out := unpatchify_latents_f32(out_patches, d.cfg.out_channels, pw, ph, d.cfg.patch_size)!
	cpu_arch_te.assert_all_finite_f32(out, 'dit.output')!
	return out
}

// predict satisfies DiffusionBackbone using fresh causal prefix computation.
pub fn (d &Qwen21Dit) predict(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int, controls [][]f32) ![]f32 {
	if cond_len <= 0 || cond.len != cond_len * d.cfg.context_in_dim {
		return error('dit predict cond shape mismatch: len=${cond.len}, expected ${cond_len * d.cfg.context_in_dim}')
	}
	cpu_arch_te.assert_all_finite_f32(cond, 'dit.cond')!
	cache := dit_build_prefix_cache(d, cond, cond_len)!
	return dit_forward_with_cache(d, &cache, latent, sigma, width, height, controls, []f32{})
}

// predict_with_prefix_cache reuses cached causal text-prefix K/V states across
// denoising steps, returning (velocity, cache_hit).
pub fn (mut d Qwen21Dit) predict_with_prefix_cache(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int, controls [][]f32, control_weights []f32) !([]f32, bool) {
	if cond_len <= 0 || cond.len != cond_len * d.cfg.context_in_dim {
		return error('dit predict cond shape mismatch: len=${cond.len}, expected ${cond_len * d.cfg.context_in_dim}')
	}
	cpu_arch_te.assert_all_finite_f32(cond, 'dit.cond')!
	ch := hash_f32_slice(cond)
	mut hit := false
	if d.prefix_cache.valid && d.prefix_cache.cond_hash == ch
		&& d.prefix_cache.cond_len == cond_len && d.prefix_cache.lora_epoch == d.lora_epoch
		&& d.prefix_cache.num_layers == d.cfg.num_layers {
		hit = true
	} else {
		d.prefix_cache = dit_build_prefix_cache(d, cond, cond_len)!
	}
	out := dit_forward_with_cache(d, &d.prefix_cache, latent, sigma, width, height, controls, control_weights)!
	return out, hit
}

pub fn qwen21_fun_inject_hints_at_layer_f32(mut joint_hidden []f32, hints [][]f32, control_layers []int, layer_idx int, scale f32) !bool {
	if !core.is_finite_f32(scale) || scale < f32(0.0) {
		return error('qwen21_fun_inject_hints_at_layer_f32: scale must be finite and >= 0.0, got ${scale}')
	}
	if hints.len != control_layers.len {
		return error('qwen21_fun_inject_hints_at_layer_f32: hints (${hints.len}) != control_layers (${control_layers.len})')
	}
	if scale == 0.0 {
		return false
	}
	for k, target_l in control_layers {
		if target_l != layer_idx {
			continue
		}
		hint := hints[k]
		if hint.len != joint_hidden.len {
			return error('qwen21_fun_inject_hints_at_layer_f32: hint[${k}] len ${hint.len} != joint len ${joint_hidden.len}')
		}
		for i := 0; i < joint_hidden.len; i++ {
			hv := hint[i]
			if !core.is_finite_f32(hv) {
				return error('qwen21_fun_inject_hints_at_layer_f32: non-finite hint[${k}][${i}]')
			}
			joint_hidden[i] += hv * scale
		}
		return true
	}
	return false
}

