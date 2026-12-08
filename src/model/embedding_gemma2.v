module model

// EmbeddingGemma-2 (`google/embeddinggemma-2`) — R-1 S1 scaffold (host-side only;
// no CUDA imports, safe to land during kernel freezes).
// Source of truth for every constant: `research/GEMMA-R4-ONBOARDING-20261208.md`
// (S0 tensor survey: single shard `model.safetensors`, 1 488 915 288 B, 1 376
// tensors, ALL BF16) + upstream config.json / model card (apache-2.0).

import loader

pub const eg2_model_type        = 'embedding_gemma2'
pub const eg2_text_namespace    = 'language_model.' // selective-load prefix (413 of 1 376 tensors, 516.9 MB of 1 419.8 MB)
pub const eg2_layers            = 24
pub const eg2_hidden_size       = 512
pub const eg2_intermediate      = 2048
pub const eg2_vocab             = 262_144
pub const eg2_max_ctx           = 262_144
pub const eg2_embedding_dim     = 768 // pooler output (embedding_projection 768x512)
pub const eg2_sliding_window    = 512
pub const eg2_rms_norm_eps      = 1e-6
pub const eg2_rope_theta_full   = 1e6 // full-attention layers
pub const eg2_rope_theta_sliding = 1e4 // sliding-window layers (per-kind theta via rope_parameters override)
pub const eg2_text_tensor_count = 413

// Attention geometry is HETEROGENEOUS per layer — no uniform head map:
// - normal layers: 4 Q / 2 KV heads, head_dim 256 (q_proj 1024x512, k/v 512x512, o 512x1024)
// - MQA layers: 4 Q / 1 KV head, head_dim 512 (q_proj 2048x512, k/v 512x512, o 512x2048)
pub const eg2_mqa_layers   = [5, 11, 17, 23] // confirmed by q_proj shapes in S0 TSV

// Layer pattern: 5 sliding-window : 1 full, four cycles; full-attention layers:
pub const eg2_full_layers = [4, 9, 14, 19]

// Matryoshka truncation dims (truncate then RENORM — order matters).
pub const eg2_mrl_dims = [128, 256, 512, 768]

pub fn eg2_is_mqa(idx int) bool {
	mut found := false
	for m in eg2_mqa_layers {
		if m == idx {
			found = true
			break
		}
	}
	return found
}

pub fn eg2_is_full_attention(idx int) bool {
	mut found := false
	for m in eg2_full_layers {
		if m == idx {
			found = true
			break
		}
	}
	return found
}

pub fn eg2_head_dim(idx int) int {
	if eg2_is_mqa(idx) {
		return 512
	}
	return 256
}

pub fn eg2_num_kv_heads(idx int) int {
	if eg2_is_mqa(idx) {
		return 1
	}
	return 2
}

// Encode contract (model card): input = <bos> + task_prefixed segments + <eos>;
// mean-pool over non-masked tokens -> embedding_projection (768x512) ->
// L2 normalize -> optional MRL truncate+renorm. Retrieval prefixes (caller
// substitutes placeholders):
pub const eg2_prefix_query   = 'task: search result | query: '
pub const eg2_prefix_passage = 'title: none | passage: '

// Site policy for lossless BF16->f32 widening at load (mechanic proven
// bit-exact by boot #4 band stage: 60/60 diffs=0 via load_widened_f32).
// RMS-norm scales, PLE norms and per-layer scalars widen to f32; weight
// matrices keep native BF16 for the dtype-parametric dense GEMV leg
// (dtype=1 reserved in es_gemv_dense since `a3e8efe`).
pub fn eg2_site_needs_wide_f32(name string) bool {
	if !name.starts_with(eg2_text_namespace) {
		return false
	}
	if name.ends_with('.input_layernorm.weight') || name.ends_with('.post_attention_layernorm.weight') {
		return true
	}
	if name.ends_with('.pre_feedforward_layernorm.weight') || name.ends_with('.post_feedforward_layernorm.weight') {
		return true
	}
	if name.ends_with('.self_attn.q_norm.weight') || name.ends_with('.self_attn.k_norm.weight') {
		return true
	}
	if name.ends_with('.ple_block.post_per_layer_input_norm.weight') {
		return true
	}
	if name.ends_with('.layer_scalar') {
		return true
	}
	if name == 'language_model.norm.weight' || name == 'language_model.ple.per_layer_projection_norm.weight' {
		return true
	}
	return false
}

fn eg2_shape_str(shape []i64) string {
	mut out := ''
	for s in shape {
		if out.len > 0 {
			out += 'x'
		}
		out += s.str()
	}
	return out
}

// Header-time validation of a candidate EG2 shard against S0 facts.
// Returns [] when consistent; otherwise one defect line per problem.
pub fn eg2_validate_text_set(tensors map[string]loader.TensorMeta) []string {
	mut defects := []string{}
	mut text_count := 0
	for _, t in tensors {
		if !t.name.starts_with(eg2_text_namespace) {
			continue
		}
		text_count += 1
		if t.dtype != 'BF16' {
			defects << t.name + ': dtype ' + t.dtype + ' (S0: shard is all-BF16)'
		}
	}
	if text_count != eg2_text_tensor_count {
		defects << 'text-namespace tensor count ' + text_count.str() + ' != '
			+ eg2_text_tensor_count.str() + ' (S0 survey)'
	}
	// geometry spot-checks (names relative to `language_model.`)
	check_names   := ['embed_tokens.weight', 'embedding_projection.weight',
		'ple.per_layer_model_projection.weight', 'layers.0.self_attn.q_proj.weight',
		'layers.5.self_attn.q_proj.weight', 'layers.0.self_attn.k_proj.weight',
		'layers.0.mlp.gate_proj.weight', 'layers.0.mlp.down_proj.weight']
	check_shapes  := ['262144x512', '768x512', '12288x512', '1024x512',
		'2048x512', '512x512', '2048x512', '512x2048']
	for i, cn in check_names {
		key := eg2_text_namespace + cn
		t := tensors[key] or {
			defects << 'missing ' + key
			continue
		}
		got := eg2_shape_str(t.shape)
		if got != check_shapes[i] {
			defects << cn + ': shape ' + got + ' != ' + check_shapes[i] + ' (S0)'
		}
	}
	for l := 0; l < eg2_layers; l++ {
		// layer_scalar must exist per layer (rank-0 semantics -> verify vs HF
		// modeling source; brief sec. 10 item 7)
		key := eg2_text_namespace + 'layers.' + l.str() + '.layer_scalar'
		_ := tensors[key] or {
			defects << 'missing layers.' + l.str() + '.layer_scalar'
			continue
		}
	}
	return defects
}
