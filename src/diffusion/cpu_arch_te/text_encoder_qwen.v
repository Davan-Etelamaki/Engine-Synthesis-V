module cpu_arch_te

import math
import os
import tokenizer
import x.json2
import diffusion.core

// QwenWeightFormat identifies the local weight serialization format for Qwen encoders.
pub enum QwenWeightFormat {
	exl3
	fp8
	gguf
	bf16
}

// QwenTextEncoderPreset selects a verified Qwen-VL text encoder architecture preset.
pub enum QwenTextEncoderPreset {
	qwen3_vl_8b
	qwen3_vl_4b
	qwen2_5_vl_7b
}

// QwenVitConfig describes the vision tower paired with a Qwen-VL text encoder.
pub struct QwenVitConfig {
pub:
	depth              int
	hidden_size        int
	intermediate_size  int
	num_heads          int
	patch_size         int
	spatial_merge_size int
	out_hidden_size    int
	in_channels        int = 3
}

// QwenTextEncoderConfig captures the architecture and loader settings for a
// Qwen3-VL-8B (Qwen-Image 2.1) or Qwen2.5-VL-7B (Qwen-Image v1) text encoder.
pub struct QwenTextEncoderConfig {
pub:
	preset              QwenTextEncoderPreset
	num_hidden_layers   int
	hidden_size         int
	intermediate_size   int
	num_attention_heads int
	num_key_value_heads int
	head_dim            int
	vocab_size          int
	rope_theta          f64
	rms_norm_eps        f64
	mrope_section       [3]int
	// Selects interleaved vs contiguous (t, h, w) rotary-pair axis assignment for
	// multimodal inputs where axes differ; for 1D text-only tokens (t == h == w),
	// every axis shares the same coordinate, so both modes mathematically reduce to
	// standard split-half rotate_half (mrope_3d_bf16).
	interleaved_mrope   bool
	has_vision          bool
	vit                 QwenVitConfig
	weight_format       QwenWeightFormat = .exl3
	tap_layers          []int
}

// QwenPos3D holds temporal, height, and width rotary coordinates for one token.
pub struct QwenPos3D {
pub:
	t int
	h int
	w int
}

// QwenEncoderLayerWeights stores immutable FP32 weights for one transformer layer.
pub struct QwenEncoderLayerWeights {
pub:
	input_norm []f32
	post_norm  []f32
	wq         []f32
	wk         []f32
	wv         []f32
	wo         []f32
	w_gate     []f32
	w_up       []f32
	w_down     []f32
}

// QwenTextEncoderWeights stores immutable FP32 weights for CPU reference execution.
pub struct QwenTextEncoderWeights {
pub:
	embed_tokens []f32
	final_norm   []f32
	layers       []QwenEncoderLayerWeights
}

// QwenTextEncoderTensorMap records format-specific checkpoint tensor key names.
pub struct QwenTextEncoderTensorMap {
pub:
	format       QwenWeightFormat
	embed_tokens string
	final_norm   string
	layer_keys   []map[string]string
	vision_keys  map[string]string
}

// QwenTextEncoder executes Qwen-VL text encoding with 3D mRoPE, GQA, SwiGLU,
// per-request Textual Inversion splicing, and optional vision token interleaving.
pub struct QwenTextEncoder {
pub:
	cfg     QwenTextEncoderConfig
	weights QwenTextEncoderWeights
pub mut:
	bpe &tokenizer.BpeTokenizer = unsafe { nil }
}

// qwen_text_encoder_preset returns verified architecture dimensions for preset.
pub fn qwen_text_encoder_preset(preset QwenTextEncoderPreset) QwenTextEncoderConfig {
	return match preset {
		.qwen3_vl_8b {
			QwenTextEncoderConfig{
				preset:              .qwen3_vl_8b
				num_hidden_layers:   36
				hidden_size:         4096
				intermediate_size:   12288
				num_attention_heads: 32
				num_key_value_heads: 8
				head_dim:            128
				vocab_size:          151936
				rope_theta:          5000000.0
				rms_norm_eps:        1e-6
				mrope_section:       [24, 20, 20]!
				interleaved_mrope:   true
				has_vision:          true
				vit:                 QwenVitConfig{
					depth:              27
					hidden_size:        1152
					intermediate_size:  4304
					num_heads:          16
					patch_size:         16
					spatial_merge_size: 2
					out_hidden_size:    4096
					in_channels:        3
				}
				weight_format:       .exl3
			}
		}
		.qwen3_vl_4b {
			QwenTextEncoderConfig{
				preset:              .qwen3_vl_4b
				num_hidden_layers:   36
				hidden_size:         2560
				intermediate_size:   9728
				num_attention_heads: 32
				num_key_value_heads: 8
				head_dim:            128
				vocab_size:          151936
				rope_theta:          5000000.0
				rms_norm_eps:        1e-6
				mrope_section:       [24, 20, 20]!
				interleaved_mrope:   true
				has_vision:          true
				vit:                 QwenVitConfig{
					depth:              24
					hidden_size:        1024
					intermediate_size:  4096
					num_heads:          16
					patch_size:         16
					spatial_merge_size: 2
					out_hidden_size:    2560
					in_channels:        3
				}
				weight_format:       .exl3
				tap_layers:          [4, 8, 12, 16, 20, 24, 28, 32]
			}
		}
		.qwen2_5_vl_7b {
			QwenTextEncoderConfig{
				preset:              .qwen2_5_vl_7b
				num_hidden_layers:   28
				hidden_size:         3584
				intermediate_size:   18944
				num_attention_heads: 28
				num_key_value_heads: 4
				head_dim:            128
				vocab_size:          152064
				rope_theta:          1000000.0
				rms_norm_eps:        1e-6
				mrope_section:       [16, 24, 24]!
				interleaved_mrope:   false
				has_vision:          true
				vit:                 QwenVitConfig{
					depth:              32
					hidden_size:        1280
					intermediate_size:  3420
					num_heads:          16
					patch_size:         14
					spatial_merge_size: 2
					out_hidden_size:    3584
					in_channels:        3
				}
				weight_format:       .exl3
			}
		}
	}
}

// validate checks all dimensional, rotary, numerical, and ViT invariants.
pub fn (c &QwenTextEncoderConfig) validate() ! {
	if c.num_hidden_layers <= 0 || c.hidden_size <= 0 || c.intermediate_size <= 0 {
		return error('qwen text encoder dims must be positive')
	}
	if c.num_attention_heads <= 0 || c.num_key_value_heads <= 0 || c.head_dim <= 0 {
		return error('qwen text encoder head config must be positive')
	}
	if c.num_attention_heads % c.num_key_value_heads != 0 {
		return error('qwen text encoder num_attention_heads (${c.num_attention_heads}) not divisible by num_key_value_heads (${c.num_key_value_heads})')
	}
	q_dim := c.num_attention_heads * c.head_dim
	if c.preset != .qwen3_vl_4b && c.hidden_size != q_dim {
		return error('qwen text encoder hidden_size (${c.hidden_size}) != num_attention_heads * head_dim (${q_dim})')
	}
	if c.preset == .qwen3_vl_4b && q_dim <= 0 {
		return error('qwen text encoder q_dim must be positive')
	}
	for tl in c.tap_layers {
		if tl < 1 || tl > c.num_hidden_layers {
			return error('qwen text encoder tap_layer ${tl} out of bounds [1, ${c.num_hidden_layers}]')
		}
	}
	if c.head_dim % 2 != 0 {
		return error('qwen text encoder head_dim (${c.head_dim}) must be even')
	}
	if c.mrope_section[0] < 0 || c.mrope_section[1] < 0 || c.mrope_section[2] < 0 {
		return error('qwen text encoder mrope_section must be non-negative')
	}
	mrope_sum := c.mrope_section[0] + c.mrope_section[1] + c.mrope_section[2]
	if mrope_sum != c.head_dim / 2 {
		return error('qwen text encoder mrope_section sum (${mrope_sum}) must equal head_dim/2 (${c.head_dim / 2})')
	}
	if c.vocab_size <= 0 {
		return error('qwen text encoder vocab_size (${c.vocab_size}) must be positive')
	}
	if c.rope_theta <= 0.0 || math.is_nan(c.rope_theta) || math.is_inf(c.rope_theta, 0) {
		return error('qwen text encoder rope_theta must be finite and > 0')
	}
	if c.rms_norm_eps <= 0.0 || math.is_nan(c.rms_norm_eps) || math.is_inf(c.rms_norm_eps, 0) {
		return error('qwen text encoder rms_norm_eps must be finite and > 0')
	}
	if c.has_vision {
		if c.vit.depth <= 0 || c.vit.hidden_size <= 0 || c.vit.intermediate_size <= 0
			|| c.vit.num_heads <= 0 || c.vit.patch_size <= 0 || c.vit.spatial_merge_size <= 0
			|| c.vit.in_channels <= 0 {
			return error('qwen text encoder ViT dims must be positive')
		}
		if c.vit.hidden_size % c.vit.num_heads != 0 {
			return error('qwen text encoder ViT hidden_size (${c.vit.hidden_size}) not divisible by num_heads (${c.vit.num_heads})')
		}
		if c.vit.out_hidden_size != c.hidden_size {
			return error('qwen text encoder ViT out_hidden_size (${c.vit.out_hidden_size}) must match hidden_size (${c.hidden_size})')
		}
	}
}

fn parse_mrope_section(m map[string]json2.Any, fallback [3]int) [3]int {
	if rs_any := m['rope_scaling'] {
		if rs_any is map[string]json2.Any {
			rs := rs_any.as_map()
			if sec_any := rs['mrope_section'] {
				if sec_any is []json2.Any {
					arr := sec_any.as_array()
					if arr.len == 3 {
						return [arr[0].int(), arr[1].int(), arr[2].int()]!
					}
				}
			}
		}
	}
	if sec_any := m['mrope_section'] {
		if sec_any is []json2.Any {
			arr := sec_any.as_array()
			if arr.len == 3 {
				return [arr[0].int(), arr[1].int(), arr[2].int()]!
			}
		}
	}
	return fallback
}

fn parse_mrope_interleaved(m map[string]json2.Any, fallback bool) bool {
	if rs_any := m['rope_scaling'] {
		if rs_any is map[string]json2.Any {
			rs := rs_any.as_map()
			return core.json_bool(rs, ['mrope_interleaved', 'interleaved'], fallback)
		}
	}
	return core.json_bool(m, ['mrope_interleaved'], fallback)
}

// parse_qwen_text_encoder_config_json parses flat Qwen2.5-VL or nested Qwen3-VL
// config.json metadata into a validated QwenTextEncoderConfig.
pub fn parse_qwen_text_encoder_config_json(json_text string, fmt QwenWeightFormat) !QwenTextEncoderConfig {
	root_any := json2.decode[json2.Any](json_text)!
	if root_any !is map[string]json2.Any {
		return error('qwen text encoder config.json root must be an object')
	}
	root := root_any.as_map()
	text_cfg := if tc := root['text_config'] {
		if tc is map[string]json2.Any { tc.as_map() } else { root }
	} else {
		root
	}
	model_type := core.json_str(root, ['model_type']).to_lower()
	text_type := core.json_str(text_cfg, ['model_type']).to_lower()
	is_qwen3 := model_type.contains('qwen3') || text_type.contains('qwen3')
		|| core.json_int(text_cfg, ['num_hidden_layers'], 0) == 36
	is_qwen3_4b := is_qwen3 && core.json_int(text_cfg, ['hidden_size'], 0) == 2560
	preset := if is_qwen3_4b {
		QwenTextEncoderPreset.qwen3_vl_4b
	} else if is_qwen3 {
		QwenTextEncoderPreset.qwen3_vl_8b
	} else {
		QwenTextEncoderPreset.qwen2_5_vl_7b
	}
	base := qwen_text_encoder_preset(preset)
	num_layers := core.json_int(text_cfg, ['num_hidden_layers'], base.num_hidden_layers)
	hidden := core.json_int(text_cfg, ['hidden_size'], base.hidden_size)
	inter := core.json_int(text_cfg, ['intermediate_size'], base.intermediate_size)
	n_q := core.json_int(text_cfg, ['num_attention_heads'], base.num_attention_heads)
	n_kv := core.json_int(text_cfg, ['num_key_value_heads'], base.num_key_value_heads)
	head_dim := core.json_int(text_cfg, ['head_dim'], if n_q > 0 { hidden / n_q } else { base.head_dim })
	vocab := core.json_int(text_cfg, ['vocab_size'], base.vocab_size)
	rope_theta := core.json_f64(text_cfg, ['rope_theta'], base.rope_theta)
	eps := core.json_f64(text_cfg, ['rms_norm_eps'], base.rms_norm_eps)
	mrope_sec := parse_mrope_section(text_cfg, base.mrope_section)
	interleaved := parse_mrope_interleaved(text_cfg, base.interleaved_mrope)

	mut vit := base.vit
	mut has_vision := base.has_vision
	if vc_any := root['vision_config'] {
		if vc_any is map[string]json2.Any {
			vc := vc_any.as_map()
			has_vision = true
			vit = QwenVitConfig{
				depth:              core.json_int(vc, ['depth', 'num_hidden_layers'], base.vit.depth)
				hidden_size:        core.json_int(vc, ['hidden_size'], base.vit.hidden_size)
				intermediate_size:  core.json_int(vc, ['intermediate_size'], base.vit.intermediate_size)
				num_heads:          core.json_int(vc, ['num_heads', 'num_attention_heads'], base.vit.num_heads)
				patch_size:         core.json_int(vc, ['patch_size'], base.vit.patch_size)
				spatial_merge_size: core.json_int(vc, ['spatial_merge_size'], base.vit.spatial_merge_size)
				out_hidden_size:    core.json_int(vc, ['out_hidden_size'], hidden)
				in_channels:        core.json_int(vc, ['in_channels', 'in_chans'], base.vit.in_channels)
			}
		}
	}

	cfg := QwenTextEncoderConfig{
		preset:              preset
		num_hidden_layers:   num_layers
		hidden_size:         hidden
		intermediate_size:   inter
		num_attention_heads: n_q
		num_key_value_heads: n_kv
		head_dim:            head_dim
		vocab_size:          vocab
		rope_theta:          rope_theta
		rms_norm_eps:        eps
		mrope_section:       mrope_sec
		interleaved_mrope:   interleaved
		has_vision:          has_vision
		vit:                 vit
		weight_format:       fmt
		tap_layers:          base.tap_layers.clone()
	}
	cfg.validate()!
	return cfg
}

// load_qwen_text_encoder_config_local reads and parses config.json from a local
// directory without performing any network access or downloads.
pub fn load_qwen_text_encoder_config_local(model_dir string, fmt QwenWeightFormat) !QwenTextEncoderConfig {
	if model_dir.len == 0 || !os.is_dir(model_dir) {
		return error('local text encoder directory does not exist: ${model_dir}')
	}
	cfg_path := os.join_path(model_dir, 'config.json')
	if !os.is_file(cfg_path) {
		return error('missing local text encoder config.json: ${cfg_path}')
	}
	raw := os.read_file(cfg_path)!
	return parse_qwen_text_encoder_config_json(raw, fmt)
}

// build_qwen_text_encoder_tensor_map maps canonical encoder weights to key names
// for EXL3, FP8, GGUF, or BF16 local checkpoint layouts.
pub fn build_qwen_text_encoder_tensor_map(cfg &QwenTextEncoderConfig) QwenTextEncoderTensorMap {
	mut layer_keys := []map[string]string{cap: cfg.num_hidden_layers}
	mut vision_keys := map[string]string{}
	is_gguf := cfg.weight_format == .gguf
	is_exl3 := cfg.weight_format == .exl3
	prefix := if cfg.preset == .qwen3_vl_8b || cfg.preset == .qwen3_vl_4b {
		'model.language_model'
	} else {
		'model'
	}
	for i := 0; i < cfg.num_hidden_layers; i++ {
		mut lk := map[string]string{}
		if is_gguf {
			lk['input_norm'] = 'blk.${i}.attn_norm.weight'
			lk['post_norm'] = 'blk.${i}.ffn_norm.weight'
			lk['q_proj'] = 'blk.${i}.attn_q.weight'
			lk['k_proj'] = 'blk.${i}.attn_k.weight'
			lk['v_proj'] = 'blk.${i}.attn_v.weight'
			lk['o_proj'] = 'blk.${i}.attn_output.weight'
			lk['gate_proj'] = 'blk.${i}.ffn_gate.weight'
			lk['up_proj'] = 'blk.${i}.ffn_up.weight'
			lk['down_proj'] = 'blk.${i}.ffn_down.weight'
		} else {
			base := '${prefix}.layers.${i}'
			suffix := if is_exl3 { '.trellis' } else { '.weight' }
			lk['input_norm'] = '${base}.input_layernorm.weight'
			lk['post_norm'] = '${base}.post_attention_layernorm.weight'
			lk['q_proj'] = '${base}.self_attn.q_proj${suffix}'
			lk['k_proj'] = '${base}.self_attn.k_proj${suffix}'
			lk['v_proj'] = '${base}.self_attn.v_proj${suffix}'
			lk['o_proj'] = '${base}.self_attn.o_proj${suffix}'
			lk['gate_proj'] = '${base}.mlp.gate_proj${suffix}'
			lk['up_proj'] = '${base}.mlp.up_proj${suffix}'
			lk['down_proj'] = '${base}.mlp.down_proj${suffix}'
		}
		layer_keys << lk
	}
	if cfg.has_vision {
		v_base := if cfg.preset == .qwen3_vl_8b || cfg.preset == .qwen3_vl_4b {
			'model.visual'
		} else {
			'visual'
		}
		if is_gguf {
			vision_keys['patch_embed'] = 'v.patch_embd.weight'
			vision_keys['merger_proj'] = 'mm.0.weight'
		} else {
			vision_keys['patch_embed'] = '${v_base}.patch_embed.proj.weight'
			vision_keys['merger_proj'] = '${v_base}.merger.linear_fc2.weight'
		}
	}
	return QwenTextEncoderTensorMap{
		format:       cfg.weight_format
		embed_tokens: if is_gguf { 'token_embd.weight' } else { '${prefix}.embed_tokens.weight' }
		final_norm:   if is_gguf { 'output_norm.weight' } else { '${prefix}.norm.weight' }
		layer_keys:   layer_keys
		vision_keys:  vision_keys
	}
}

pub fn assert_all_finite_f32(data []f32, label string) ! {
	for i, v in data {
		if !core.is_finite_f32(v) {
			return error('non-finite value in ${label} at index ${i}')
		}
	}
}

fn validate_qwen_encoder_weights(cfg &QwenTextEncoderConfig, w &QwenTextEncoderWeights) ! {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	q_dim := cfg.num_attention_heads * cfg.head_dim
	kv_dim := cfg.num_key_value_heads * cfg.head_dim
	if w.embed_tokens.len != cfg.vocab_size * h {
		return error('embed_tokens len mismatch: got ${w.embed_tokens.len}, expected ${cfg.vocab_size * h}')
	}
	if w.final_norm.len != h {
		return error('final_norm len mismatch: got ${w.final_norm.len}, expected ${h}')
	}
	if w.layers.len != cfg.num_hidden_layers {
		return error('layers len mismatch: got ${w.layers.len}, expected ${cfg.num_hidden_layers}')
	}
	assert_all_finite_f32(w.embed_tokens, 'embed_tokens')!
	assert_all_finite_f32(w.final_norm, 'final_norm')!
	for i, ly in w.layers {
		if ly.input_norm.len != h || ly.post_norm.len != h {
			return error('layer ${i} norm len mismatch')
		}
		if ly.wq.len != q_dim * h || ly.wo.len != h * q_dim {
			return error('layer ${i} q/o proj len mismatch')
		}
		if ly.wk.len != kv_dim * h || ly.wv.len != kv_dim * h {
			return error('layer ${i} k/v proj len mismatch')
		}
		if ly.w_gate.len != inter * h || ly.w_up.len != inter * h || ly.w_down.len != h * inter {
			return error('layer ${i} mlp weight len mismatch')
		}
		assert_all_finite_f32(ly.input_norm, 'layer.${i}.input_norm')!
		assert_all_finite_f32(ly.post_norm, 'layer.${i}.post_norm')!
		assert_all_finite_f32(ly.wq, 'layer.${i}.wq')!
		assert_all_finite_f32(ly.wk, 'layer.${i}.wk')!
		assert_all_finite_f32(ly.wv, 'layer.${i}.wv')!
		assert_all_finite_f32(ly.wo, 'layer.${i}.wo')!
		assert_all_finite_f32(ly.w_gate, 'layer.${i}.w_gate')!
		assert_all_finite_f32(ly.w_up, 'layer.${i}.w_up')!
		assert_all_finite_f32(ly.w_down, 'layer.${i}.w_down')!
	}
}

// new_qwen_text_encoder validates config, tensor shapes, and finiteness before
// constructing an immutable QwenTextEncoder instance.
pub fn new_qwen_text_encoder(cfg &QwenTextEncoderConfig, weights QwenTextEncoderWeights) !QwenTextEncoder {
	cfg.validate()!
	validate_qwen_encoder_weights(cfg, &weights)!
	return QwenTextEncoder{
		cfg:     *cfg
		weights: weights
	}
}

// hidden_size returns the encoder output hidden dimension.
pub fn (te &QwenTextEncoder) hidden_size() int {
	return te.cfg.hidden_size
}

// qwen_mrope_axis_for_pair assigns each rotary pair to axis t(0), h(1), or w(2).
// For 1D text-only tokens (t == h == w), interleaved and contiguous assignments
// produce identical angles and reduce to standard split-half rotate_half.
fn qwen_mrope_axis_for_pair(pair_idx int, section [3]int, interleaved bool) int {
	if interleaved {
		s0 := section[0]
		s1 := section[1]
		s2 := section[2]
		if pair_idx % 3 == 1 && pair_idx < s1 * 3 {
			return 1
		}
		if pair_idx % 3 == 2 && pair_idx < s2 * 3 {
			return 2
		}
		_ = s0
		return 0
	}
	if pair_idx < section[0] {
		return 0
	}
	if pair_idx < section[0] + section[1] {
		return 1
	}
	return 2
}

pub fn qwen_pos_coord(p QwenPos3D, axis int) f64 {
	return match axis {
		0 { f64(p.t) }
		1 { f64(p.h) }
		else { f64(p.w) }
	}
}

pub fn qwen_rmsnorm_f32(x []f32, gamma []f32, rows int, dim int, eps f64) []f32 {
	mut out := []f32{len: rows * dim}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut sum_sq := f64(0.0)
		for j := 0; j < dim; j++ {
			v := f64(x[off + j])
			sum_sq += v * v
		}
		inv_rms := 1.0 / math.sqrt(sum_sq / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = f32(f64(x[off + j]) * inv_rms * f64(gamma[j]))
		}
	}
	return out
}

pub fn qwen_linear_f32(x []f32, w []f32, rows int, in_dim int, out_dim int) []f32 {
	mut out := []f32{len: rows * out_dim}
	for r := 0; r < rows; r++ {
		x_off := r * in_dim
		o_off := r * out_dim
		for o := 0; o < out_dim; o++ {
			w_off := o * in_dim
			mut acc := f32(0.0)
			for j := 0; j < in_dim; j++ {
				acc += x[x_off + j] * w[w_off + j]
			}
			out[o_off + o] = acc
		}
	}
	return out
}

fn qwen_apply_mrope_f32(mut x []f32, positions []QwenPos3D, num_heads int, head_dim int, section [3]int, interleaved bool, theta f64) {
	half := head_dim / 2
	stride := num_heads * head_dim
	for s, pos in positions {
		for p := 0; p < half; p++ {
			axis := qwen_mrope_axis_for_pair(p, section, interleaved)
			freq := 1.0 / math.pow(theta, f64(2 * p) / f64(head_dim))
			angle := qwen_pos_coord(pos, axis) * freq
			cs := f32(math.cos(angle))
			sn := f32(math.sin(angle))
			for hd := 0; hd < num_heads; hd++ {
				base := s * stride + hd * head_dim
				x0 := x[base + p]
				x1 := x[base + p + half]
				x[base + p] = x0 * cs - x1 * sn
				x[base + p + half] = x0 * sn + x1 * cs
			}
		}
	}
}

pub fn qwen_silu_f64(v f64) f64 {
	return v / (1.0 + math.exp(-v))
}

fn build_request_hidden_f32(te &QwenTextEncoder, token_ids []int, positions []QwenPos3D, patch ?core.PromptEmbeddingPatch, vision_tokens []f32, vision_insert_pos int) !([]f32, []QwenPos3D) {
	h := te.cfg.hidden_size
	if token_ids.len == 0 && vision_tokens.len == 0 {
		return error('text encoder requires at least one token or vision embedding')
	}
	if positions.len != 0 && positions.len != token_ids.len {
		return error('positions len (${positions.len}) must match token_ids len (${token_ids.len})')
	}
	if vision_tokens.len % h != 0 {
		return error('vision_tokens len (${vision_tokens.len}) must be divisible by hidden_size (${h})')
	}
	assert_all_finite_f32(vision_tokens, 'vision_tokens')!
	vis_count := vision_tokens.len / h
	if vis_count > 0 && (vision_insert_pos < 0 || vision_insert_pos > token_ids.len) {
		return error('vision_insert_pos (${vision_insert_pos}) out of bounds [0, ${token_ids.len}]')
	}

	mut base_pos := []QwenPos3D{cap: token_ids.len}
	for i := 0; i < token_ids.len; i++ {
		if positions.len > 0 {
			base_pos << positions[i]
		} else {
			base_pos << QwenPos3D{ t: i, h: i, w: i }
		}
	}

	mut seq_rows := [][]f32{cap: token_ids.len + vis_count + 4}
	mut seq_pos := []QwenPos3D{cap: token_ids.len + vis_count + 4}

	// Copy base token rows per request so te.weights.embed_tokens is never mutated.
	for i, tid in token_ids {
		if tid < 0 || tid >= te.cfg.vocab_size {
			return error('token_id ${tid} out of vocab range [0, ${te.cfg.vocab_size})')
		}
		if vis_count > 0 && i == vision_insert_pos {
			for vi := 0; vi < vis_count; vi++ {
				seq_rows << vision_tokens[vi * h..(vi + 1) * h].clone()
				seq_pos << QwenPos3D{ t: 0, h: vi / 2, w: i + (vi % 2) }
			}
		}
		off := tid * h
		seq_rows << te.weights.embed_tokens[off..off + h].clone()
		seq_pos << base_pos[i]
	}
	if vis_count > 0 && vision_insert_pos == token_ids.len {
		for vi := 0; vi < vis_count; vi++ {
			seq_rows << vision_tokens[vi * h..(vi + 1) * h].clone()
			seq_pos << QwenPos3D{ t: 0, h: vi / 2, w: token_ids.len + (vi % 2) }
		}
	}

	// Apply immutable per-request Textual Inversion splice with strict dim parity.
	if p := patch {
		if p.hidden_dim != h {
			return error('textual inversion patch hidden_dim mismatch: got ${p.hidden_dim}, expected ${h}')
		}
		for s in p.slices {
			if s.hidden_dim != h {
				return error('textual inversion slice ${s.trigger} hidden_dim mismatch: got ${s.hidden_dim}, expected ${h}')
			}
			if s.num_tokens <= 0 || s.vectors.len != s.num_tokens * h {
				return error('textual inversion slice ${s.trigger} invalid vector shape')
			}
			assert_all_finite_f32(s.vectors, 'ti.${s.trigger}')!
			mut insert_at := s.token_pos
			if insert_at < 0 {
				insert_at = 0
			} else if insert_at > seq_rows.len {
				insert_at = seq_rows.len
			}
			mut new_rows := [][]f32{cap: seq_rows.len + s.num_tokens}
			mut new_pos := []QwenPos3D{cap: seq_pos.len + s.num_tokens}
			for i := 0; i < insert_at; i++ {
				new_rows << seq_rows[i]
				new_pos << seq_pos[i]
			}
			anchor := if insert_at < seq_pos.len {
				seq_pos[insert_at]
			} else {
				QwenPos3D{ t: seq_pos.len, h: seq_pos.len, w: seq_pos.len }
			}
			is_1d_text := anchor.t == anchor.h && anchor.h == anchor.w
			for ti := 0; ti < s.num_tokens; ti++ {
				new_rows << s.vectors[ti * h..(ti + 1) * h].clone()
				if is_1d_text {
					new_pos << QwenPos3D{ t: anchor.t + ti, h: anchor.h + ti, w: anchor.w + ti }
				} else {
					new_pos << QwenPos3D{ t: anchor.t, h: anchor.h, w: anchor.w + ti }
				}
			}
			for i := insert_at; i < seq_rows.len; i++ {
				new_rows << seq_rows[i]
				if is_1d_text && seq_pos[i].t == seq_pos[i].h && seq_pos[i].h == seq_pos[i].w {
					new_pos << QwenPos3D{ t: seq_pos[i].t + s.num_tokens, h: seq_pos[i].h + s.num_tokens, w: seq_pos[i].w + s.num_tokens }
				} else {
					new_pos << QwenPos3D{ t: seq_pos[i].t, h: seq_pos[i].h, w: seq_pos[i].w + s.num_tokens }
				}
			}
			seq_rows = new_rows.clone()
			seq_pos = new_pos.clone()
		}
	}

	mut flat := []f32{len: seq_rows.len * h}
	for r, row in seq_rows {
		off := r * h
		for j := 0; j < h; j++ {
			flat[off + j] = row[j]
		}
	}
	assert_all_finite_f32(flat, 'request_hidden_input')!
	return flat, seq_pos
}

// encode_tokens_tapped_f32 runs the Qwen-VL encoder and concatenates the
// 1-indexed hidden states listed in tap_layers along the feature dimension
// (e.g. Flux.3 qwen3_vl_4b [4,8,12,16,20,24,28,32] -> [seq_len, 20480]).
pub fn (te &QwenTextEncoder) encode_tokens_tapped_f32(token_ids []int, positions []QwenPos3D, patch ?core.PromptEmbeddingPatch, vision_tokens []f32, vision_insert_pos int, tap_layers []int) !([]f32, int, int) {
	if tap_layers.len == 0 {
		return error('encode_tokens_tapped_f32: tap_layers must not be empty')
	}
	for tl in tap_layers {
		if tl < 1 || tl > te.cfg.num_hidden_layers {
			return error('encode_tokens_tapped_f32: tap layer ${tl} out of [1, ${te.cfg.num_hidden_layers}]')
		}
	}
	mut hidden, seq_pos := build_request_hidden_f32(te, token_ids, positions, patch, vision_tokens, vision_insert_pos)!
	seq_len := seq_pos.len
	h := te.cfg.hidden_size
	inter := te.cfg.intermediate_size
	n_q := te.cfg.num_attention_heads
	n_kv := te.cfg.num_key_value_heads
	hd := te.cfg.head_dim
	q_dim := n_q * hd
	kv_dim := n_kv * hd
	gqa_group := n_q / n_kv
	scale := 1.0 / math.sqrt(f64(hd))
	mut tapped := map[int][]f32{}
	mut want_tap := map[int]bool{}
	for tl in tap_layers {
		want_tap[tl] = true
	}

	mut attn_out := []f32{len: seq_len * q_dim}
	mut scores := []f64{len: seq_len}
	mut act := []f32{len: seq_len * inter}
	for tl in tap_layers {
		tapped[tl] = []f32{len: hidden.len}
	}
	for li, ly in te.weights.layers {
		normed := qwen_rmsnorm_f32(hidden, ly.input_norm, seq_len, h, te.cfg.rms_norm_eps)
		mut q := qwen_linear_f32(normed, ly.wq, seq_len, h, q_dim)
		mut k := qwen_linear_f32(normed, ly.wk, seq_len, h, kv_dim)
		v := qwen_linear_f32(normed, ly.wv, seq_len, h, kv_dim)
		qwen_apply_mrope_f32(mut q, seq_pos, n_q, hd, te.cfg.mrope_section, te.cfg.interleaved_mrope, te.cfg.rope_theta)
		qwen_apply_mrope_f32(mut k, seq_pos, n_kv, hd, te.cfg.mrope_section, te.cfg.interleaved_mrope, te.cfg.rope_theta)

		for qi := 0; qi < seq_len; qi++ {
			for qh := 0; qh < n_q; qh++ {
				kvh := qh / gqa_group
				q_off := qi * q_dim + qh * hd
				mut max_s := -1e300
				for ki := 0; ki <= qi; ki++ {
					k_off := ki * kv_dim + kvh * hd
					mut dot := f64(0.0)
					for d := 0; d < hd; d++ {
						dot += f64(q[q_off + d]) * f64(k[k_off + d])
					}
					sc := dot * scale
					scores[ki] = sc
					if sc > max_s {
						max_s = sc
					}
				}
				mut denom := f64(0.0)
				for ki := 0; ki <= qi; ki++ {
					e := math.exp(scores[ki] - max_s)
					scores[ki] = e
					denom += e
				}
				out_off := qi * q_dim + qh * hd
				for d := 0; d < hd; d++ {
					mut acc := f64(0.0)
					for ki := 0; ki <= qi; ki++ {
						v_off := ki * kv_dim + kvh * hd
						acc += (scores[ki] / denom) * f64(v[v_off + d])
					}
					attn_out[out_off + d] = f32(acc)
				}
			}
		}
		o_proj := qwen_linear_f32(attn_out, ly.wo, seq_len, q_dim, h)
		for i := 0; i < hidden.len; i++ {
			hidden[i] += o_proj[i]
		}
		normed2 := qwen_rmsnorm_f32(hidden, ly.post_norm, seq_len, h, te.cfg.rms_norm_eps)
		gate := qwen_linear_f32(normed2, ly.w_gate, seq_len, h, inter)
		up := qwen_linear_f32(normed2, ly.w_up, seq_len, h, inter)
		for i := 0; i < act.len; i++ {
			act[i] = f32(qwen_silu_f64(f64(gate[i])) * f64(up[i]))
		}
		down := qwen_linear_f32(act, ly.w_down, seq_len, inter, h)
		for i := 0; i < hidden.len; i++ {
			hidden[i] += down[i]
		}
		layer_num := li + 1
		if layer_num in want_tap {
			copy(mut tapped[layer_num], hidden)
		}
	}
	concat_dim := tap_layers.len * h
	mut out := []f32{len: seq_len * concat_dim}
	for ti, tl in tap_layers {
		buf := tapped[tl] or { return error('encode_tokens_tapped_f32: missing layer ${tl}') }
		for s := 0; s < seq_len; s++ {
			src_off := s * h
			dst_off := s * concat_dim + ti * h
			for d := 0; d < h; d++ {
				out[dst_off + d] = buf[src_off + d]
			}
		}
	}
	assert_all_finite_f32(out, 'qwen_text_encoder_tapped_output')!
	return out, seq_len, concat_dim
}

fn (te &QwenTextEncoder) forward_from_hidden_f32(hidden_in []f32, seq_pos []QwenPos3D) !([]f32, int) {
	mut hidden := hidden_in.clone()
	seq_len := seq_pos.len
	h := te.cfg.hidden_size
	inter := te.cfg.intermediate_size
	n_q := te.cfg.num_attention_heads
	n_kv := te.cfg.num_key_value_heads
	hd := te.cfg.head_dim
	q_dim := n_q * hd
	kv_dim := n_kv * hd
	gqa_group := n_q / n_kv
	scale := 1.0 / math.sqrt(f64(hd))

	mut attn_out := []f32{len: seq_len * q_dim}
	mut scores := []f64{len: seq_len}
	mut act := []f32{len: seq_len * inter}
	for ly in te.weights.layers {
		normed := qwen_rmsnorm_f32(hidden, ly.input_norm, seq_len, h, te.cfg.rms_norm_eps)
		mut q := qwen_linear_f32(normed, ly.wq, seq_len, h, q_dim)
		mut k := qwen_linear_f32(normed, ly.wk, seq_len, h, kv_dim)
		v := qwen_linear_f32(normed, ly.wv, seq_len, h, kv_dim)
		qwen_apply_mrope_f32(mut q, seq_pos, n_q, hd, te.cfg.mrope_section, te.cfg.interleaved_mrope, te.cfg.rope_theta)
		qwen_apply_mrope_f32(mut k, seq_pos, n_kv, hd, te.cfg.mrope_section, te.cfg.interleaved_mrope, te.cfg.rope_theta)

		for qi := 0; qi < seq_len; qi++ {
			for qh := 0; qh < n_q; qh++ {
				kvh := qh / gqa_group
				q_off := qi * q_dim + qh * hd
				mut max_s := -1e300
				for ki := 0; ki <= qi; ki++ {
					k_off := ki * kv_dim + kvh * hd
					mut dot := f64(0.0)
					for d := 0; d < hd; d++ {
						dot += f64(q[q_off + d]) * f64(k[k_off + d])
					}
					sc := dot * scale
					scores[ki] = sc
					if sc > max_s {
						max_s = sc
					}
				}
				mut denom := f64(0.0)
				for ki := 0; ki <= qi; ki++ {
					e := math.exp(scores[ki] - max_s)
					scores[ki] = e
					denom += e
				}
				out_off := qi * q_dim + qh * hd
				for d := 0; d < hd; d++ {
					mut acc := f64(0.0)
					for ki := 0; ki <= qi; ki++ {
						v_off := ki * kv_dim + kvh * hd
						acc += (scores[ki] / denom) * f64(v[v_off + d])
					}
					attn_out[out_off + d] = f32(acc)
				}
			}
		}
		o_proj := qwen_linear_f32(attn_out, ly.wo, seq_len, q_dim, h)
		for i := 0; i < hidden.len; i++ {
			hidden[i] += o_proj[i]
		}
		normed2 := qwen_rmsnorm_f32(hidden, ly.post_norm, seq_len, h, te.cfg.rms_norm_eps)
		gate := qwen_linear_f32(normed2, ly.w_gate, seq_len, h, inter)
		up := qwen_linear_f32(normed2, ly.w_up, seq_len, h, inter)
		for i := 0; i < act.len; i++ {
			act[i] = f32(qwen_silu_f64(f64(gate[i])) * f64(up[i]))
		}
		down := qwen_linear_f32(act, ly.w_down, seq_len, inter, h)
		for i := 0; i < hidden.len; i++ {
			hidden[i] += down[i]
		}
	}
	// Qwen-Image 2.1 (Qwen3-VL-8B) neutralizes text_model.norm via forward hook.
	final_out := if te.cfg.preset == .qwen3_vl_8b {
		hidden
	} else {
		qwen_rmsnorm_f32(hidden, te.weights.final_norm, seq_len, h, te.cfg.rms_norm_eps)
	}
	assert_all_finite_f32(final_out, 'qwen_text_encoder_output')!
	return final_out, seq_len
}

// encode_tokens_f32 executes the full Qwen-VL text encoder forward pass in F32
// without mutating base weights, returning flattened [seq_len, hidden_size] states.
pub fn (te &QwenTextEncoder) encode_tokens_f32(token_ids []int, positions []QwenPos3D, patch ?core.PromptEmbeddingPatch, vision_tokens []f32, vision_insert_pos int) !([]f32, int) {
	hidden, seq_pos := build_request_hidden_f32(te, token_ids, positions, patch, vision_tokens, vision_insert_pos)!
	return te.forward_from_hidden_f32(hidden, seq_pos)
}

// encode_weighted_tokens_f32 applies per-token emphasis weights before running the
// Qwen-VL transformer forward pass without mutating base weights.
pub fn (te &QwenTextEncoder) encode_weighted_tokens_f32(token_ids []int, token_weights []f32, preserve_mean_norm bool, positions []QwenPos3D, patch ?core.PromptEmbeddingPatch, vision_tokens []f32, vision_insert_pos int) !([]f32, int) {
	hidden, seq_pos := build_request_hidden_f32(te, token_ids, positions, patch, vision_tokens, vision_insert_pos)!
	weighted := core.apply_token_weights_f32(hidden, te.cfg.hidden_size, token_weights, preserve_mean_norm)!
	return te.forward_from_hidden_f32(weighted, seq_pos)
}

const qte_v1_drop_prefix = '<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n'
const qte_qwen21_drop_prefix = '<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n'
const qte_qwen21_user_prefix = '<|im_start|>user\n'
const qte_prompt_template_suffix = '<|im_end|>\n<|im_start|>assistant\n'

// qwen_te_template_parts returns (drop_prefix, kept_user_prefix, suffix).
// Qwen-Image 2.1 drops only the system block and retains "<|im_start|>user\n" in prompt_embeds.
pub fn qwen_te_template_parts(is_qwen21 bool) (string, string, string) {
	if is_qwen21 {
		return qte_qwen21_drop_prefix, qte_qwen21_user_prefix, qte_prompt_template_suffix
	}
	return qte_v1_drop_prefix, '', qte_prompt_template_suffix
}

fn qwen_tokenize_prompt_ids(tok &tokenizer.BpeTokenizer, prompt string, vocab_size int) ![]int {
	if tok == unsafe { nil } {
		return error('qwen text encoder requires an attached BpeTokenizer')
	}
	if vocab_size <= 0 {
		return error('qwen text encoder vocab_size (${vocab_size}) must be positive')
	}
	if prompt.len == 0 {
		return [0]
	}
	raw_ids := tok.encode_readonly(prompt)
	return qte_validate_and_cast_ids(raw_ids, vocab_size)
}

// encode_prompt satisfies DiffusionTextEncoder for prompt and negative_prompt,
// failing closed if no BpeTokenizer is attached and never mutating base weights.
pub fn (te &QwenTextEncoder) encode_prompt(prompt string, negative_prompt string, embeddings []core.EmbeddingUnit) !([]f32, []f32, int) {
	if te.bpe == unsafe { nil } {
		return error('qwen encode_prompt requires an attached BpeTokenizer')
	}
	pos_ids := qwen_tokenize_prompt_ids(te.bpe, prompt, te.cfg.vocab_size)!
	neg_ids := qwen_tokenize_prompt_ids(te.bpe, negative_prompt, te.cfg.vocab_size)!
	if embeddings.len > 0 {
		for e in embeddings {
			if !core.is_finite_f32(e.weight) {
				return error('non-finite embedding weight for ${e.name}')
			}
		}
	}
	cond, cond_len := te.encode_tokens_f32(pos_ids, []QwenPos3D{}, none, []f32{}, 0)!
	uncond, _ := te.encode_tokens_f32(neg_ids, []QwenPos3D{}, none, []f32{}, 0)!
	return cond, uncond, cond_len
}

fn qwen_tokenize_weighted_prompt_ids(tok &tokenizer.BpeTokenizer, prompt string, vocab_size int) !([]int, []f32) {
	if tok == unsafe { nil } {
		return error('qwen text encoder requires an attached BpeTokenizer')
	}
	if vocab_size <= 0 {
		return error('qwen text encoder vocab_size (${vocab_size}) must be positive')
	}
	if prompt.len == 0 {
		return [0], [f32(1.0)]
	}
	spans := core.parse_weighted_prompt(prompt)
	if spans.len == 0 {
		return error('qwen weighted prompt tokenizer produced no spans')
	}
	mut ids := []int{}
	mut weights := []f32{}
	for sp in spans {
		raw_ids := tok.encode_readonly(sp.text)
		if raw_ids.len == 0 {
			continue
		}
		sp_ids := qte_validate_and_cast_ids(raw_ids, vocab_size)!
		for tid in sp_ids {
			ids << tid
			weights << sp.weight
		}
	}
	if ids.len == 0 {
		return error('qwen weighted prompt tokenizer produced empty token sequence')
	}
	return ids, weights
}

// encode_weighted_prompt applies prompt emphasis spans when present while preserving
// bit-exact output of encode_prompt for plain prompts without emphasis syntax.
pub fn (te &QwenTextEncoder) encode_weighted_prompt(prompt string, negative_prompt string, embeddings []core.EmbeddingUnit, preserve_mean_norm bool) !([]f32, []f32, int) {
	if te.bpe == unsafe { nil } {
		return error('qwen encode_weighted_prompt requires an attached BpeTokenizer')
	}
	if !core.has_prompt_emphasis(prompt) && !core.has_prompt_emphasis(negative_prompt) {
		return te.encode_prompt(prompt, negative_prompt, embeddings)
	}
	if embeddings.len > 0 {
		for e in embeddings {
			if !core.is_finite_f32(e.weight) {
				return error('non-finite embedding weight for ${e.name}')
			}
		}
	}
	pos_ids, pos_w := qwen_tokenize_weighted_prompt_ids(te.bpe, prompt, te.cfg.vocab_size)!
	neg_ids, neg_w := qwen_tokenize_weighted_prompt_ids(te.bpe, negative_prompt, te.cfg.vocab_size)!
	cond, cond_len := te.encode_weighted_tokens_f32(pos_ids, pos_w, preserve_mean_norm, []QwenPos3D{}, none, []f32{}, 0)!
	uncond, _ := te.encode_weighted_tokens_f32(neg_ids, neg_w, preserve_mean_norm, []QwenPos3D{}, none, []f32{}, 0)!
	return cond, uncond, cond_len
}

// encode_prompt_with_registry resolves Textual Inversion embeddings from reg into
// a per-request PromptEmbeddingPatch without mutating base embedding tables.
pub fn (te &QwenTextEncoder) encode_prompt_with_registry(prompt string, negative_prompt string, reg &core.EmbeddingRegistry, embeddings []core.EmbeddingUnit) !([]f32, []f32, int) {
	if te.bpe == unsafe { nil } {
		return error('qwen encode_prompt_with_registry requires an attached BpeTokenizer')
	}
	pos_ids := qwen_tokenize_prompt_ids(te.bpe, prompt, te.cfg.vocab_size)!
	neg_ids := qwen_tokenize_prompt_ids(te.bpe, negative_prompt, te.cfg.vocab_size)!
	patch := core.build_prompt_embedding_patch(reg, prompt, embeddings, 'qwen_vl', te.cfg.hidden_size)!
	mut pos_patch := ?core.PromptEmbeddingPatch(none)
	if patch.slices.len > 0 {
		pos_patch = patch
	}
	cond, cond_len := te.encode_tokens_f32(pos_ids, []QwenPos3D{}, pos_patch, []f32{}, 0)!
	uncond, _ := te.encode_tokens_f32(neg_ids, []QwenPos3D{}, none, []f32{}, 0)!
	return cond, uncond, cond_len
}

// load_qwen_text_encoder_exl3_layout discovers and validates sharded EXL3
// safetensors triplets for a local Qwen-VL text encoder directory.
pub fn load_qwen_text_encoder_exl3_layout(dir string) !core.Exl3ShardedLayout {
	return core.discover_exl3_sharded_layers(dir)
}

pub fn qte_validate_and_cast_ids(raw_ids []u32, vocab_size int) ![]int {
	if raw_ids.len == 0 {
		return error('gpu_qwen_te: tokenizer produced empty token sequence')
	}
	mut ids := []int{len: raw_ids.len}
	for i, tid in raw_ids {
		if i64(tid) >= i64(vocab_size) {
			return error('gpu_qwen_te: tokenized id ${tid} out of vocab range [0, ${vocab_size})')
		}
		ids[i] = int(tid)
	}
	return ids
}
