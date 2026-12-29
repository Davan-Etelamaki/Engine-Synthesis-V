module cpu_arch_te

import math
import tokenizer
import diffusion.core

// ClipEncoderConfig defines structural hyperparameters for CLIP text towers
// (shared across Flux.1, Flux.2, SD3.5, SDXL, and SD1.5 pipelines).
pub struct ClipEncoderConfig {
pub:
	variant                 string
	hidden_size             int
	num_layers              int
	num_heads               int
	head_dim                int
	intermediate_size       int
	max_position_embeddings int
	vocab_size              int
	layer_norm_eps          f32
	quick_gelu              bool
	has_projection          bool
	projection_dim          int
	bos_token_id            u32
	eos_token_id            u32
	pad_token_id            u32
	weight_format           QwenWeightFormat = .exl3
}

// ClipLayerWeights stores FP32 parameters for one causal CLIP transformer layer.
pub struct ClipLayerWeights {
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

// ClipTextWeights stores FP32 parameters for a CLIP text encoder tower.
pub struct ClipTextWeights {
pub:
	token_emb   []f32
	pos_emb     []f32
	layers      []ClipLayerWeights
	final_ln_w  []f32
	final_ln_b  []f32
	text_proj_w []f32
}

// ClipTextOutput returns final hidden states, penultimate states, and pooled vector.
pub struct ClipTextOutput {
pub:
	hidden_states      []f32
	penultimate_states []f32
	pooled_output      []f32
	seq_len            int
	hidden_dim         int
	pooled_dim         int
}

// ClipTextEncoder executes causal CLIP-L / CLIP-G text encoding without mutating
// base tokenizers or embedding tables.
pub struct ClipTextEncoder {
pub:
	cfg     ClipEncoderConfig
	weights ClipTextWeights
pub mut:
	bpe &tokenizer.BpeTokenizer = unsafe { nil }
}

// T5EncoderConfig defines structural hyperparameters for bidirectional T5 encoders.
pub struct T5EncoderConfig {
pub:
	variant               string
	hidden_size           int
	num_layers            int
	num_heads             int
	head_dim              int
	intermediate_size     int
	max_length            int
	vocab_size            int
	rms_eps               f32
	rel_bias_num_buckets  int
	rel_bias_max_distance int
	eos_token_id          u32
	pad_token_id          u32
	weight_format         QwenWeightFormat = .exl3
}

// T5LayerWeights stores FP32 parameters for one bidirectional T5 encoder layer.
pub struct T5LayerWeights {
pub:
	ln1_w  []f32
	q_w    []f32
	k_w    []f32
	v_w    []f32
	o_w    []f32
	ln2_w  []f32
	wi_0_w []f32
	wi_1_w []f32
	wo_w   []f32
}

// T5TextWeights stores FP32 parameters for a T5 encoder stack.
pub struct T5TextWeights {
pub:
	token_emb  []f32
	rel_bias   []f32
	layers     []T5LayerWeights
	final_ln_w []f32
}

// T5TextOutput returns final bidirectional hidden states from a T5 encoder.
pub struct T5TextOutput {
pub:
	hidden_states []f32
	seq_len       int
	hidden_dim    int
}

// T5TextEncoder executes bidirectional RMSNorm + relative-bias + GEGLU encoding
// without mutating base tokenizers or embedding tables.
pub struct T5TextEncoder {
pub:
	cfg     T5EncoderConfig
	weights T5TextWeights
pub mut:
	unigram &tokenizer.UnigramTokenizer = unsafe { nil }
}

// clip_l_config returns the canonical CLIP-L text encoder configuration.
pub fn clip_l_config() ClipEncoderConfig {
	return ClipEncoderConfig{
		variant:                 'clip_l'
		hidden_size:             768
		num_layers:              12
		num_heads:               12
		head_dim:                64
		intermediate_size:       3072
		max_position_embeddings: 77
		vocab_size:              49408
		layer_norm_eps:          f32(1e-5)
		quick_gelu:              true
		has_projection:          false
		projection_dim:          768
		bos_token_id:            u32(49406)
		eos_token_id:            u32(49407)
		pad_token_id:            u32(49407)
		weight_format:           .exl3
	}
}

// clip_g_config returns the canonical CLIP-G text encoder configuration with projection.
pub fn clip_g_config() ClipEncoderConfig {
	return ClipEncoderConfig{
		variant:                 'clip_g'
		hidden_size:             1280
		num_layers:              32
		num_heads:               20
		head_dim:                64
		intermediate_size:       5120
		max_position_embeddings: 77
		vocab_size:              49408
		layer_norm_eps:          f32(1e-5)
		quick_gelu:              false
		has_projection:          true
		projection_dim:          1280
		bos_token_id:            u32(49406)
		eos_token_id:            u32(49407)
		pad_token_id:            u32(0)
		weight_format:           .exl3
	}
}

// t5_xxl_config returns the canonical T5-XXL encoder configuration.
pub fn t5_xxl_config() T5EncoderConfig {
	return T5EncoderConfig{
		variant:               't5_xxl'
		hidden_size:           4096
		num_layers:            24
		num_heads:             64
		head_dim:              64
		intermediate_size:     10240
		max_length:            512
		vocab_size:            32128
		rms_eps:               f32(1e-6)
		rel_bias_num_buckets:  32
		rel_bias_max_distance: 128
		eos_token_id:          u32(1)
		pad_token_id:          u32(0)
		weight_format:         .exl3
	}
}

pub fn te_assert_all_finite(vals []f32, label string) ! {
	for i, v in vals {
		if !core.is_finite_f32(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

fn te_check_vec(vals []f32, expected int, label string) ! {
	if vals.len != expected {
		return error('${label}: length mismatch got ${vals.len}, expected ${expected}')
	}
	te_assert_all_finite(vals, label)!
}

fn te_quick_gelu(x f64) f64 {
	return x / (1.0 + math.exp(-1.702 * x))
}

fn te_gelu_tanh(x f64) f64 {
	k := math.sqrt(2.0 / math.pi)
	return 0.5 * x * (1.0 + math.tanh(k * (x + 0.044715 * x * x * x)))
}

fn te_layer_norm(x []f32, w []f32, b []f32, seq_len int, dim int, eps f32) ![]f32 {
	mut out := []f32{len: seq_len * dim}
	eps64 := f64(eps)
	for s := 0; s < seq_len; s++ {
		off := s * dim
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
			nv := (f64(x[off + d]) - mean) * inv_std
			val := f32(nv * f64(w[d]) + f64(b[d]))
			if !core.is_finite_f32(val) {
				return error('layer_norm produced non-finite value at (${s}, ${d})')
			}
			out[off + d] = val
		}
	}
	return out
}

fn te_rms_norm(x []f32, w []f32, seq_len int, dim int, eps f32) ![]f32 {
	mut out := []f32{len: seq_len * dim}
	eps64 := f64(eps)
	for s := 0; s < seq_len; s++ {
		off := s * dim
		mut sq := 0.0
		for d := 0; d < dim; d++ {
			v := f64(x[off + d])
			sq += v * v
		}
		inv_rms := 1.0 / math.sqrt(sq / f64(dim) + eps64)
		for d := 0; d < dim; d++ {
			val := f32(f64(x[off + d]) * inv_rms * f64(w[d]))
			if !core.is_finite_f32(val) {
				return error('rms_norm produced non-finite value at (${s}, ${d})')
			}
			out[off + d] = val
		}
	}
	return out
}

fn te_linear(x []f32, w []f32, b []f32, rows int, in_dim int, out_dim int) ![]f32 {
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
			val := f32(acc)
			if !core.is_finite_f32(val) {
				return error('linear produced non-finite value at (${r}, ${o})')
			}
			out[o_off + o] = val
		}
	}
	return out
}

fn te_softmax_row(mut scores []f64, len int) {
	mut mx := scores[0]
	for i := 1; i < len; i++ {
		if scores[i] > mx {
			mx = scores[i]
		}
	}
	mut sum := 0.0
	for i := 0; i < len; i++ {
		e := math.exp(scores[i] - mx)
		scores[i] = e
		sum += e
	}
	inv := if sum > 0.0 { 1.0 / sum } else { 0.0 }
	for i := 0; i < len; i++ {
		scores[i] *= inv
	}
}

pub fn te_relative_position_bucket(relative_position int, num_buckets int, max_distance int) int {
	half := num_buckets / 2
	mut bucket := 0
	mut n := relative_position
	if n > 0 {
		bucket += half
	} else {
		n = -n
	}
	max_exact := half / 2
	if n < max_exact {
		bucket += n
	} else {
		ratio := math.log(f64(n) / f64(max_exact)) / math.log(f64(max_distance) / f64(max_exact))
		mut val_large := max_exact + int(ratio * f64(half - max_exact))
		if val_large >= half {
			val_large = half - 1
		}
		bucket += val_large
	}
	return bucket
}

pub fn te_splice_slices_at_positions(base_embeds []f32, seq_len int, hidden_dim int, slices []core.EmbeddingPatchSlice, positions []int) !([]f32, int) {
	mut extra := 0
	for sl in slices {
		extra += sl.num_tokens
	}
	out_len := seq_len + extra
	mut out := []f32{len: out_len * hidden_dim}
	mut dst_pos := 0
	mut src_pos := 0
	for si, sl in slices {
		mut target := positions[si]
		if target < src_pos {
			target = src_pos
		}
		if target > seq_len {
			target = seq_len
		}
		for src_pos < target {
			copy(mut out[dst_pos * hidden_dim..(dst_pos + 1) * hidden_dim], base_embeds[src_pos * hidden_dim..(src_pos + 1) * hidden_dim])
			dst_pos++
			src_pos++
		}
		copy(mut out[dst_pos * hidden_dim..(dst_pos + sl.num_tokens) * hidden_dim], sl.vectors)
		dst_pos += sl.num_tokens
	}
	for src_pos < seq_len {
		copy(mut out[dst_pos * hidden_dim..(dst_pos + 1) * hidden_dim], base_embeds[src_pos * hidden_dim..(src_pos + 1) * hidden_dim])
		dst_pos++
		src_pos++
	}
	te_assert_all_finite(out, 'apply_prompt_embedding_patch_f32.out')!
	return out, out_len
}

// apply_prompt_embedding_patch_f32 immutably splices validated Textual Inversion
// vectors into base token embeddings without mutating caller buffers or base tables.
pub fn apply_prompt_embedding_patch_f32(base_embeds []f32, seq_len int, hidden_dim int, patch &core.PromptEmbeddingPatch) !([]f32, int) {
	if hidden_dim <= 0 || seq_len < 0 {
		return error('apply_prompt_embedding_patch_f32: invalid dims seq=${seq_len} hidden=${hidden_dim}')
	}
	if base_embeds.len != seq_len * hidden_dim {
		return error('apply_prompt_embedding_patch_f32: base_embeds len ${base_embeds.len} != ${seq_len * hidden_dim}')
	}
	te_assert_all_finite(base_embeds, 'apply_prompt_embedding_patch_f32.base')!
	if patch == unsafe { nil } || patch.slices.len == 0 {
		return base_embeds.clone(), seq_len
	}
	if patch.hidden_dim != hidden_dim {
		return error('textual inversion hidden dim mismatch: patch=${patch.hidden_dim}, encoder=${hidden_dim}')
	}
	mut positions := []int{len: patch.slices.len}
	for i, sl in patch.slices {
		if sl.hidden_dim != hidden_dim {
			return error('textual inversion slice ${sl.trigger} dim mismatch: got ${sl.hidden_dim}, expected ${hidden_dim}')
		}
		if sl.num_tokens <= 0 || sl.vectors.len != sl.num_tokens * hidden_dim {
			return error('textual inversion slice ${sl.trigger} invalid vector length ${sl.vectors.len}')
		}
		if !core.is_finite_f32(sl.weight) {
			return error('textual inversion slice ${sl.trigger} has non-finite weight')
		}
		te_assert_all_finite(sl.vectors, 'ti_slice.${sl.trigger}')!
		mut p := sl.token_pos
		if p < 0 {
			p = 0
		} else if p > seq_len {
			p = seq_len
		}
		positions[i] = p
	}
	return te_splice_slices_at_positions(base_embeds, seq_len, hidden_dim, patch.slices, positions)
}

pub fn te_split_prompt_for_patch(prompt string, patch &core.PromptEmbeddingPatch, encode_seg fn (string) []u32, bos_id u32, eos_id u32, add_bos bool, add_eos bool) ([]u32, []core.EmbeddingPatchSlice, []int) {
	if patch == unsafe { nil } || patch.slices.len == 0 {
		mut ids := []u32{}
		if add_bos {
			ids << bos_id
		}
		ids << encode_seg(prompt)
		if add_eos {
			ids << eos_id
		}
		return ids, []core.EmbeddingPatchSlice{}, []int{}
	}
	mut ids := []u32{}
	if add_bos {
		ids << bos_id
	}
	mut matched_slices := []core.EmbeddingPatchSlice{}
	mut token_positions := []int{}
	mut cursor := 0
	for sl in patch.slices {
		if sl.token_pos >= prompt.len {
			continue
		}
		angle := '<${sl.trigger}>'
		mut span_len := 0
		if sl.token_pos >= cursor && sl.token_pos + angle.len <= prompt.len
			&& prompt[sl.token_pos..sl.token_pos + angle.len] == angle {
			span_len = angle.len
		} else if sl.token_pos >= cursor && sl.token_pos + sl.trigger.len <= prompt.len
			&& prompt[sl.token_pos..sl.token_pos + sl.trigger.len] == sl.trigger {
			span_len = sl.trigger.len
		} else {
			continue
		}
		if sl.token_pos > cursor {
			ids << encode_seg(prompt[cursor..sl.token_pos])
		}
		matched_slices << sl
		token_positions << ids.len
		cursor = sl.token_pos + span_len
	}
	if cursor < prompt.len {
		ids << encode_seg(prompt[cursor..])
	}
	for sl in patch.slices {
		if sl.token_pos >= prompt.len {
			matched_slices << sl
			token_positions << ids.len
		}
	}
	if add_eos {
		ids << eos_id
	}
	return ids, matched_slices, token_positions
}

pub fn clip_validate_config(cfg &ClipEncoderConfig) ! {
	if cfg.hidden_size <= 0 || cfg.num_layers <= 0 || cfg.num_heads <= 0 || cfg.head_dim <= 0 {
		return error('clip config dims must be positive')
	}
	if cfg.num_heads * cfg.head_dim != cfg.hidden_size {
		return error('clip config num_heads * head_dim (${cfg.num_heads * cfg.head_dim}) != hidden_size (${cfg.hidden_size})')
	}
	if cfg.intermediate_size <= 0 || cfg.max_position_embeddings <= 0 || cfg.vocab_size <= 0 {
		return error('clip config intermediate/max_pos/vocab must be positive')
	}
	if !core.is_finite_f32(cfg.layer_norm_eps) || cfg.layer_norm_eps <= 0.0 {
		return error('clip config layer_norm_eps must be finite and > 0')
	}
	if cfg.projection_dim <= 0 {
		return error('clip config projection_dim must be positive')
	}
}

// new_clip_encoder validates config and weights and returns a ready CLIP encoder.
pub fn new_clip_encoder(cfg &ClipEncoderConfig, weights ClipTextWeights) !ClipTextEncoder {
	clip_validate_config(cfg)!
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	te_check_vec(weights.token_emb, cfg.vocab_size * h, 'clip.token_emb')!
	te_check_vec(weights.pos_emb, cfg.max_position_embeddings * h, 'clip.pos_emb')!
	if weights.layers.len != cfg.num_layers {
		return error('clip.layers count ${weights.layers.len} != ${cfg.num_layers}')
	}
	for li, l in weights.layers {
		tag := 'clip.layer[${li}]'
		te_check_vec(l.ln1_w, h, '${tag}.ln1_w')!
		te_check_vec(l.ln1_b, h, '${tag}.ln1_b')!
		te_check_vec(l.q_w, h * h, '${tag}.q_w')!
		te_check_vec(l.q_b, h, '${tag}.q_b')!
		te_check_vec(l.k_w, h * h, '${tag}.k_w')!
		te_check_vec(l.k_b, h, '${tag}.k_b')!
		te_check_vec(l.v_w, h * h, '${tag}.v_w')!
		te_check_vec(l.v_b, h, '${tag}.v_b')!
		te_check_vec(l.o_w, h * h, '${tag}.o_w')!
		te_check_vec(l.o_b, h, '${tag}.o_b')!
		te_check_vec(l.ln2_w, h, '${tag}.ln2_w')!
		te_check_vec(l.ln2_b, h, '${tag}.ln2_b')!
		te_check_vec(l.fc1_w, inter * h, '${tag}.fc1_w')!
		te_check_vec(l.fc1_b, inter, '${tag}.fc1_b')!
		te_check_vec(l.fc2_w, h * inter, '${tag}.fc2_w')!
		te_check_vec(l.fc2_b, h, '${tag}.fc2_b')!
	}
	te_check_vec(weights.final_ln_w, h, 'clip.final_ln_w')!
	te_check_vec(weights.final_ln_b, h, 'clip.final_ln_b')!
	if cfg.has_projection {
		te_check_vec(weights.text_proj_w, cfg.projection_dim * h, 'clip.text_proj_w')!
	}
	return ClipTextEncoder{
		cfg:     *cfg
		weights: weights
	}
}

// set_bpe_tokenizer attaches a shared BPE tokenizer reference without copying or mutating it.
pub fn (mut e ClipTextEncoder) set_bpe_tokenizer(tok &tokenizer.BpeTokenizer) {
	e.bpe = tok
}

fn (e &ClipTextEncoder) lookup_token_embeds(token_ids []u32) ![]f32 {
	h := e.cfg.hidden_size
	mut embeds := []f32{len: token_ids.len * h}
	for i, tid in token_ids {
		idx := int(tid)
		if idx < 0 || idx >= e.cfg.vocab_size {
			return error('clip token id ${tid} out of vocab range [0, ${e.cfg.vocab_size})')
		}
		copy(mut embeds[i * h..(i + 1) * h], e.weights.token_emb[idx * h..(idx + 1) * h])
	}
	return embeds
}

fn (e &ClipTextEncoder) forward_hidden_from_embeds(raw_embeds []f32, seq_len_in int, eos_pos_in int) !ClipTextOutput {
	h := e.cfg.hidden_size
	max_pos := e.cfg.max_position_embeddings
	if seq_len_in <= 0 {
		return error('clip forward requires non-empty token sequence')
	}
	mut seq_len := seq_len_in
	mut embeds := raw_embeds.clone()
	mut eos_pos := eos_pos_in
	if seq_len > max_pos {
		mut capped := []f32{len: max_pos * h}
		copy(mut capped[..(max_pos - 1) * h], raw_embeds[..(max_pos - 1) * h])
		// Preserve trailing EOS vector from the original sequence end.
		copy(mut capped[(max_pos - 1) * h..max_pos * h], raw_embeds[(seq_len_in - 1) * h..seq_len_in * h])
		embeds = capped.clone()
		seq_len = max_pos
		eos_pos = max_pos - 1
	}
	if eos_pos < 0 || eos_pos >= seq_len {
		eos_pos = seq_len - 1
	}
	// Add positional embeddings.
	mut x := []f32{len: seq_len * h}
	for s := 0; s < seq_len; s++ {
		off := s * h
		for d := 0; d < h; d++ {
			x[off + d] = embeds[off + d] + e.weights.pos_emb[off + d]
		}
	}
	te_assert_all_finite(x, 'clip.input_embeds')!

	n_heads := e.cfg.num_heads
	hd := e.cfg.head_dim
	inter := e.cfg.intermediate_size
	inv_sqrt_hd := 1.0 / math.sqrt(f64(hd))
	mut penultimate := x.clone()
	mut attn_out := []f32{len: seq_len * h}
	mut scores := []f64{len: seq_len}
	mut act := []f32{len: seq_len * inter}

	for li, layer in e.weights.layers {
		if li == e.cfg.num_layers - 1 {
			copy(mut penultimate, x)
		}
		norm1 := te_layer_norm(x, layer.ln1_w, layer.ln1_b, seq_len, h, e.cfg.layer_norm_eps)!
		q := te_linear(norm1, layer.q_w, layer.q_b, seq_len, h, h)!
		k := te_linear(norm1, layer.k_w, layer.k_b, seq_len, h, h)!
		v := te_linear(norm1, layer.v_w, layer.v_b, seq_len, h, h)!

		for qi := 0; qi < seq_len; qi++ {
			for hi := 0; hi < n_heads; hi++ {
				qh_off := qi * h + hi * hd
				for ki := 0; ki <= qi; ki++ {
					kh_off := ki * h + hi * hd
					mut dot := 0.0
					for d := 0; d < hd; d++ {
						dot += f64(q[qh_off + d]) * f64(k[kh_off + d])
					}
					scores[ki] = dot * inv_sqrt_hd
				}
				te_softmax_row(mut scores, qi + 1)
				for d := 0; d < hd; d++ {
					mut acc := 0.0
					for ki := 0; ki <= qi; ki++ {
						vh_off := ki * h + hi * hd
						acc += scores[ki] * f64(v[vh_off + d])
					}
					attn_out[qh_off + d] = f32(acc)
				}
			}
		}
		proj := te_linear(attn_out, layer.o_w, layer.o_b, seq_len, h, h)!
		for i := 0; i < x.len; i++ {
			x[i] += proj[i]
		}
		norm2 := te_layer_norm(x, layer.ln2_w, layer.ln2_b, seq_len, h, e.cfg.layer_norm_eps)!
		fc1 := te_linear(norm2, layer.fc1_w, layer.fc1_b, seq_len, h, inter)!
		for i, fv in fc1 {
			act[i] = if e.cfg.quick_gelu {
				f32(te_quick_gelu(f64(fv)))
			} else {
				f32(te_gelu_tanh(f64(fv)))
			}
		}
		fc2 := te_linear(act, layer.fc2_w, layer.fc2_b, seq_len, inter, h)!
		for i := 0; i < x.len; i++ {
			x[i] += fc2[i]
		}
		te_assert_all_finite(x, 'clip.layer.out')!
	}

	final_h := te_layer_norm(x, e.weights.final_ln_w, e.weights.final_ln_b, seq_len, h, e.cfg.layer_norm_eps)!
	pooled_src := final_h[eos_pos * h..(eos_pos + 1) * h].clone()
	pooled := if e.cfg.has_projection {
		te_linear(pooled_src, e.weights.text_proj_w, []f32{}, 1, h, e.cfg.projection_dim)!
	} else {
		pooled_src
	}
	te_assert_all_finite(final_h, 'clip.final_hidden')!
	te_assert_all_finite(pooled, 'clip.pooled_output')!
	return ClipTextOutput{
		hidden_states:      final_h
		penultimate_states: penultimate
		pooled_output:      pooled
		seq_len:            seq_len
		hidden_dim:         h
		pooled_dim:         pooled.len
	}
}

// forward_ids runs causal CLIP encoding on token_ids with an optional immutable TI patch.
pub fn (e &ClipTextEncoder) forward_ids(token_ids []u32, patch &core.PromptEmbeddingPatch) !ClipTextOutput {
	if token_ids.len == 0 {
		return error('clip forward_ids requires non-empty token_ids')
	}
	base_embeds := e.lookup_token_embeds(token_ids)!
	spliced, spliced_len := apply_prompt_embedding_patch_f32(base_embeds, token_ids.len, e.cfg.hidden_size, patch)!
	mut eos_pos := token_ids.len - 1
	for i, tid in token_ids {
		if tid == e.cfg.eos_token_id {
			eos_pos = i
			break
		}
	}
	if patch != unsafe { nil } && patch.slices.len > 0 {
		mut shift := 0
		for sl in patch.slices {
			if sl.token_pos <= eos_pos {
				shift += sl.num_tokens
			}
		}
		eos_pos += shift
	}
	return e.forward_hidden_from_embeds(spliced, spliced_len, eos_pos)
}

// encode_prompt tokenizes prompt via the attached BPE tokenizer and applies any
// immutable PromptEmbeddingPatch splices at exact trigger boundaries.
pub fn (e &ClipTextEncoder) encode_prompt(prompt string, patch &core.PromptEmbeddingPatch) !ClipTextOutput {
	if e.bpe == unsafe { nil } {
		return error('clip encode_prompt requires an attached BpeTokenizer')
	}
	bpe_ref := e.bpe
	ids, matched, tok_pos := te_split_prompt_for_patch(prompt, patch, fn [bpe_ref] (seg string) []u32 {
		return bpe_ref.encode(seg)
	}, e.cfg.bos_token_id, e.cfg.eos_token_id, true, true)
	base_embeds := e.lookup_token_embeds(ids)!
	mut spliced := base_embeds.clone()
	mut spliced_len := ids.len
	if matched.len > 0 {
		// Validate via canonical patch contract before splicing at exact token offsets.
		if patch.hidden_dim != e.cfg.hidden_size {
			return error('textual inversion hidden dim mismatch: patch=${patch.hidden_dim}, encoder=${e.cfg.hidden_size}')
		}
		for sl in matched {
			if sl.hidden_dim != e.cfg.hidden_size || sl.num_tokens <= 0
				|| sl.vectors.len != sl.num_tokens * e.cfg.hidden_size {
				return error('invalid textual inversion slice ${sl.trigger}')
			}
			te_assert_all_finite(sl.vectors, 'ti_slice.${sl.trigger}')!
		}
		spliced, spliced_len = te_splice_slices_at_positions(base_embeds, ids.len, e.cfg.hidden_size, matched, tok_pos)!
	}
	// Match GPU EOS tracking: first eos_token_id in ids, shifted by inserted TI slices.
	mut eos_pos := ids.len - 1
	for i, tid in ids {
		if tid == e.cfg.eos_token_id {
			eos_pos = i
			break
		}
	}
	if matched.len > 0 {
		mut shift := 0
		for idx, sl in matched {
			if idx < tok_pos.len && tok_pos[idx] <= eos_pos {
				shift += sl.num_tokens
			}
		}
		eos_pos += shift
	}
	if eos_pos >= spliced_len {
		eos_pos = spliced_len - 1
	}
	return e.forward_hidden_from_embeds(spliced, spliced_len, eos_pos)
}

// encode_weighted_prompt encodes a prompt with optional emphasis spans (`(term:1.3)`,
// `((term))`, `[term]`), preserving bit-exact output of encode_prompt when no emphasis syntax exists.
pub fn (e &ClipTextEncoder) encode_weighted_prompt(prompt string, patch &core.PromptEmbeddingPatch, preserve_mean_norm bool) !ClipTextOutput {
	if e.bpe == unsafe { nil } {
		return error('clip encode_weighted_prompt requires an attached BpeTokenizer')
	}
	if !core.has_prompt_emphasis(prompt) {
		return e.encode_prompt(prompt, patch)
	}
	spans := core.parse_weighted_prompt(prompt)
	mut ids := []u32{}
	mut weights := []f32{}
	ids << e.cfg.bos_token_id
	weights << f32(1.0)
	for sp in spans {
		sp_ids := e.bpe.encode(sp.text)
		for tid in sp_ids {
			ids << tid
			weights << sp.weight
		}
	}
	ids << e.cfg.eos_token_id
	weights << f32(1.0)
	base_embeds := e.lookup_token_embeds(ids)!
	weighted := core.apply_token_weights_f32(base_embeds, e.cfg.hidden_size, weights, preserve_mean_norm)!
	spliced, spliced_len := apply_prompt_embedding_patch_f32(weighted, ids.len, e.cfg.hidden_size, patch)!
	mut eos_pos := ids.len - 1
	if patch != unsafe { nil } && patch.slices.len > 0 {
		mut shift := 0
		for sl in patch.slices {
			if sl.token_pos <= eos_pos {
				shift += sl.num_tokens
			}
		}
		eos_pos += shift
	}
	if eos_pos >= spliced_len {
		eos_pos = spliced_len - 1
	}
	return e.forward_hidden_from_embeds(spliced, spliced_len, eos_pos)
}

// encode_prompt_chunked_break splits prompt on standalone uppercase BREAK delimiters
// and isolates each (max_position_embeddings - 2)-token content block with BOS/EOS/PAD.
pub fn (e &ClipTextEncoder) encode_prompt_chunked_break(prompt string, patch &core.PromptEmbeddingPatch) ![]ClipTextOutput {
	if e.bpe == unsafe { nil } {
		return error('clip encode_prompt_chunked_break requires an attached BpeTokenizer')
	}
	if e.cfg.max_position_embeddings < 3 {
		return error('clip encode_prompt_chunked_break requires max_position_embeddings >= 3')
	}
	cap_len := e.cfg.max_position_embeddings - 2
	block_len := e.cfg.max_position_embeddings
	raw_chunks := core.split_prompt_chunks_break(prompt)
	chunks := if raw_chunks.len == 0 { [''] } else { raw_chunks }
	mut chunk_ids := [][]int{cap: chunks.len}
	for ch in chunks {
		enc_u32 := e.bpe.encode(ch)
		mut content_ids := []int{len: enc_u32.len}
		for i, tid in enc_u32 {
			content_ids[i] = int(tid)
		}
		chunk_ids << content_ids
	}
	padded := core.pad_clip_chunks_break_ids(chunk_ids, cap_len, int(e.cfg.bos_token_id),
		int(e.cfg.eos_token_id), int(e.cfg.pad_token_id))
	mut outputs := []ClipTextOutput{}
	num_blocks := padded.len / block_len
	for bi := 0; bi < num_blocks; bi++ {
		off := bi * block_len
		mut block_u32 := []u32{len: block_len}
		for j := 0; j < block_len; j++ {
			block_u32[j] = u32(padded[off + j])
		}
		outputs << e.forward_ids(block_u32, patch)!
	}
	return outputs
}

pub fn t5_validate_config(cfg &T5EncoderConfig) ! {
	if cfg.hidden_size <= 0 || cfg.num_layers <= 0 || cfg.num_heads <= 0 || cfg.head_dim <= 0 {
		return error('t5 config dims must be positive')
	}
	if cfg.intermediate_size <= 0 || cfg.max_length <= 0 || cfg.vocab_size <= 0 {
		return error('t5 config intermediate/max_length/vocab must be positive')
	}
	if !core.is_finite_f32(cfg.rms_eps) || cfg.rms_eps <= 0.0 {
		return error('t5 config rms_eps must be finite and > 0')
	}
	if cfg.rel_bias_num_buckets < 2 || cfg.rel_bias_num_buckets % 2 != 0
		|| cfg.rel_bias_max_distance <= 1 {
		return error('t5 config invalid relative bias params buckets=${cfg.rel_bias_num_buckets} max_dist=${cfg.rel_bias_max_distance}')
	}
}

// new_t5_encoder validates config and weights and returns a ready T5 encoder.
pub fn new_t5_encoder(cfg &T5EncoderConfig, weights T5TextWeights) !T5TextEncoder {
	t5_validate_config(cfg)!
	h := cfg.hidden_size
	inner := cfg.num_heads * cfg.head_dim
	inter := cfg.intermediate_size
	te_check_vec(weights.token_emb, cfg.vocab_size * h, 't5.token_emb')!
	te_check_vec(weights.rel_bias, cfg.rel_bias_num_buckets * cfg.num_heads, 't5.rel_bias')!
	if weights.layers.len != cfg.num_layers {
		return error('t5.layers count ${weights.layers.len} != ${cfg.num_layers}')
	}
	for li, l in weights.layers {
		tag := 't5.layer[${li}]'
		te_check_vec(l.ln1_w, h, '${tag}.ln1_w')!
		te_check_vec(l.q_w, inner * h, '${tag}.q_w')!
		te_check_vec(l.k_w, inner * h, '${tag}.k_w')!
		te_check_vec(l.v_w, inner * h, '${tag}.v_w')!
		te_check_vec(l.o_w, h * inner, '${tag}.o_w')!
		te_check_vec(l.ln2_w, h, '${tag}.ln2_w')!
		te_check_vec(l.wi_0_w, inter * h, '${tag}.wi_0_w')!
		te_check_vec(l.wi_1_w, inter * h, '${tag}.wi_1_w')!
		te_check_vec(l.wo_w, h * inter, '${tag}.wo_w')!
	}
	te_check_vec(weights.final_ln_w, h, 't5.final_ln_w')!
	return T5TextEncoder{
		cfg:     *cfg
		weights: weights
	}
}

// set_unigram_tokenizer attaches a shared Unigram tokenizer reference without mutating it.
pub fn (mut e T5TextEncoder) set_unigram_tokenizer(tok &tokenizer.UnigramTokenizer) {
	e.unigram = tok
}

fn (e &T5TextEncoder) lookup_token_embeds(token_ids []u32) ![]f32 {
	h := e.cfg.hidden_size
	mut embeds := []f32{len: token_ids.len * h}
	for i, tid in token_ids {
		idx := int(tid)
		if idx < 0 || idx >= e.cfg.vocab_size {
			return error('t5 token id ${tid} out of vocab range [0, ${e.cfg.vocab_size})')
		}
		copy(mut embeds[i * h..(i + 1) * h], e.weights.token_emb[idx * h..(idx + 1) * h])
	}
	return embeds
}

fn (e &T5TextEncoder) forward_hidden_from_embeds(raw_embeds []f32, seq_len_in int) !T5TextOutput {
	h := e.cfg.hidden_size
	if seq_len_in <= 0 {
		return error('t5 forward requires non-empty token sequence')
	}
	seq_len := if seq_len_in > e.cfg.max_length { e.cfg.max_length } else { seq_len_in }
	mut x := raw_embeds[..seq_len * h].clone()
	te_assert_all_finite(x, 't5.input_embeds')!

	n_heads := e.cfg.num_heads
	hd := e.cfg.head_dim
	inner := n_heads * hd
	inter := e.cfg.intermediate_size

	// Precompute [seq_len, seq_len, n_heads] relative position bias matrix.
	mut pos_bias := []f64{len: seq_len * seq_len * n_heads}
	for qi := 0; qi < seq_len; qi++ {
		for ki := 0; ki < seq_len; ki++ {
			b := te_relative_position_bucket(ki - qi, e.cfg.rel_bias_num_buckets, e.cfg.rel_bias_max_distance)
			dst_off := (qi * seq_len + ki) * n_heads
			src_off := b * n_heads
			for hi := 0; hi < n_heads; hi++ {
				pos_bias[dst_off + hi] = f64(e.weights.rel_bias[src_off + hi])
			}
		}
	}

	empty_bias := []f32{}
	mut attn_out := []f32{len: seq_len * inner}
	mut scores := []f64{len: seq_len}
	mut geglu := []f32{len: seq_len * inter}
	for layer in e.weights.layers {
		norm1 := te_rms_norm(x, layer.ln1_w, seq_len, h, e.cfg.rms_eps)!
		q := te_linear(norm1, layer.q_w, empty_bias, seq_len, h, inner)!
		k := te_linear(norm1, layer.k_w, empty_bias, seq_len, h, inner)!
		v := te_linear(norm1, layer.v_w, empty_bias, seq_len, h, inner)!

		// T5 attention uses unscaled QK^T + learned relative position bias.
		for qi := 0; qi < seq_len; qi++ {
			for hi := 0; hi < n_heads; hi++ {
				qh_off := qi * inner + hi * hd
				for ki := 0; ki < seq_len; ki++ {
					kh_off := ki * inner + hi * hd
					mut dot := 0.0
					for d := 0; d < hd; d++ {
						dot += f64(q[qh_off + d]) * f64(k[kh_off + d])
					}
					scores[ki] = dot + pos_bias[(qi * seq_len + ki) * n_heads + hi]
				}
				te_softmax_row(mut scores, seq_len)
				for d := 0; d < hd; d++ {
					mut acc := 0.0
					for ki := 0; ki < seq_len; ki++ {
						vh_off := ki * inner + hi * hd
						acc += scores[ki] * f64(v[vh_off + d])
					}
					attn_out[qh_off + d] = f32(acc)
				}
			}
		}
		o := te_linear(attn_out, layer.o_w, empty_bias, seq_len, inner, h)!
		for i := 0; i < x.len; i++ {
			x[i] += o[i]
		}
		norm2 := te_rms_norm(x, layer.ln2_w, seq_len, h, e.cfg.rms_eps)!
		g0 := te_linear(norm2, layer.wi_0_w, empty_bias, seq_len, h, inter)!
		g1 := te_linear(norm2, layer.wi_1_w, empty_bias, seq_len, h, inter)!
		for i := 0; i < g0.len; i++ {
			geglu[i] = f32(te_gelu_tanh(f64(g0[i])) * f64(g1[i]))
		}
		wo := te_linear(geglu, layer.wo_w, empty_bias, seq_len, inter, h)!
		for i := 0; i < x.len; i++ {
			x[i] += wo[i]
		}
		te_assert_all_finite(x, 't5.layer.out')!
	}

	final_h := te_rms_norm(x, e.weights.final_ln_w, seq_len, h, e.cfg.rms_eps)!
	te_assert_all_finite(final_h, 't5.final_hidden')!
	return T5TextOutput{
		hidden_states: final_h
		seq_len:       seq_len
		hidden_dim:    h
	}
}

// forward_ids runs bidirectional T5 encoding on token_ids with an optional immutable TI patch.
pub fn (e &T5TextEncoder) forward_ids(token_ids []u32, patch &core.PromptEmbeddingPatch) !T5TextOutput {
	if token_ids.len == 0 {
		return error('t5 forward_ids requires non-empty token_ids')
	}
	base_embeds := e.lookup_token_embeds(token_ids)!
	spliced, spliced_len := apply_prompt_embedding_patch_f32(base_embeds, token_ids.len, e.cfg.hidden_size, patch)!
	return e.forward_hidden_from_embeds(spliced, spliced_len)
}

// encode_prompt tokenizes prompt via the attached Unigram tokenizer and applies any
// immutable PromptEmbeddingPatch splices at exact trigger boundaries.
pub fn (e &T5TextEncoder) encode_prompt(prompt string, patch &core.PromptEmbeddingPatch) !T5TextOutput {
	if e.unigram == unsafe { nil } {
		return error('t5 encode_prompt requires an attached UnigramTokenizer')
	}
	tok_ref := e.unigram
	ids, matched, tok_pos := te_split_prompt_for_patch(prompt, patch, fn [tok_ref] (seg string) []u32 {
		return tok_ref.encode(seg)
	}, u32(0), e.cfg.eos_token_id, false, true)
	base_embeds := e.lookup_token_embeds(ids)!
	mut spliced := base_embeds.clone()
	mut spliced_len := ids.len
	if matched.len > 0 {
		if patch.hidden_dim != e.cfg.hidden_size {
			return error('textual inversion hidden dim mismatch: patch=${patch.hidden_dim}, encoder=${e.cfg.hidden_size}')
		}
		for sl in matched {
			if sl.hidden_dim != e.cfg.hidden_size || sl.num_tokens <= 0
				|| sl.vectors.len != sl.num_tokens * e.cfg.hidden_size {
				return error('invalid textual inversion slice ${sl.trigger}')
			}
			te_assert_all_finite(sl.vectors, 'ti_slice.${sl.trigger}')!
		}
		spliced, spliced_len = te_splice_slices_at_positions(base_embeds, ids.len, e.cfg.hidden_size, matched, tok_pos)!
	}
	return e.forward_hidden_from_embeds(spliced, spliced_len)
}

// encode_weighted_prompt encodes a prompt with optional emphasis spans (`(term:1.3)`,
// `((term))`, `[term]`), preserving bit-exact output of encode_prompt when no emphasis syntax exists.
pub fn (e &T5TextEncoder) encode_weighted_prompt(prompt string, patch &core.PromptEmbeddingPatch, preserve_mean_norm bool) !T5TextOutput {
	if e.unigram == unsafe { nil } {
		return error('t5 encode_weighted_prompt requires an attached UnigramTokenizer')
	}
	if !core.has_prompt_emphasis(prompt) {
		return e.encode_prompt(prompt, patch)
	}
	spans := core.parse_weighted_prompt(prompt)
	mut ids := []u32{}
	mut weights := []f32{}
	for sp in spans {
		sp_ids := e.unigram.encode(sp.text)
		for tid in sp_ids {
			ids << tid
			weights << sp.weight
		}
	}
	ids << e.cfg.eos_token_id
	weights << f32(1.0)
	base_embeds := e.lookup_token_embeds(ids)!
	weighted := core.apply_token_weights_f32(base_embeds, e.cfg.hidden_size, weights, preserve_mean_norm)!
	spliced, spliced_len := apply_prompt_embedding_patch_f32(weighted, ids.len, e.cfg.hidden_size, patch)!
	return e.forward_hidden_from_embeds(spliced, spliced_len)
}

// load_clip_t5_exl3_layout discovers and validates sharded EXL3 safetensors
// triplets for a local CLIP or T5 text encoder directory.
pub fn load_clip_t5_exl3_layout(dir string) !core.Exl3ShardedLayout {
	return core.discover_exl3_sharded_layers(dir)
}
