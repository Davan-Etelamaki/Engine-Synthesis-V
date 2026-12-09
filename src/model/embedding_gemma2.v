module model

// EmbeddingGemma-2 (`google/embeddinggemma-2`) — R-1 S1 scaffold (host-side only;
// no CUDA imports, safe to land during kernel freezes).
// Source of truth for every constant: `research/GEMMA-R4-ONBOARDING-20261208.md`
// (S0 tensor survey: single shard `model.safetensors`, 1 488 915 288 B, 1 376
// tensors, ALL BF16) + upstream config.json / model card (apache-2.0).

import loader
import os

pub const eg2_model_type = 'embedding_gemma2'
pub const eg2_shard_name = 'model.safetensors' // single-shard (index says one file, no shards)
pub const eg2_tok_proto_name = 'tokenizer.model' // repo SIDE CAR proto (R-1b) — NOT in-payload
pub const eg2_text_namespace = 'language_model.' // selective-load prefix (413 of 1 376 tensors, 516.9 MB of 1 419.8 MB)
pub const eg2_layers = 24
pub const eg2_hidden_size = 512
pub const eg2_intermediate = 2048
pub const eg2_vocab = 262_144
pub const eg2_max_ctx = 262_144
pub const eg2_embedding_dim = 768 // pooler output (embedding_projection 768x512)
pub const eg2_sliding_window = 512
pub const eg2_rms_norm_eps = 1e-6
pub const eg2_rope_theta_full = 1e6 // full-attention layers
pub const eg2_rope_theta_sliding = 1e4 // sliding-window layers (per-kind theta via rope_parameters override)
pub const eg2_text_tensor_count = 413

// Attention geometry is HETEROGENEOUS per layer — no uniform head map:
// - normal layers: 4 Q / 2 KV heads, head_dim 256 (q_proj 1024x512, k/v 512x512, o 512x1024)
// - MQA layers: 4 Q / 1 KV head, head_dim 512 (q_proj 2048x512, k/v 512x512, o 512x2048)
pub const eg2_mqa_layers = [5, 11, 17, 23] // confirmed by q_proj shapes in S0 TSV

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

// ---- cfg adapter (R-1c) ----------------------------------------------------
// The Qwen-centric cfg loader cannot express EG2's per-layer heterogeneity
// (MQA layers 512-wide vs 256-wide heads), so ModelConfig carries only the
// uniform envelope (head_dim=256, kv_heads=2 = NORMAL layers) and the per-layer
// truth lives in eg2_head_dim()/eg2_num_kv_heads(); forward code MUST take
// head geometry from those, never from cfg.head_dim/num_key_value_heads.
pub fn eg2_adapt_config(cfg &loader.ModelConfig) loader.ModelConfig {
	return loader.ModelConfig{
		arch:                             'EmbeddingGemma2Model'
		model_type:                       eg2_model_type
		num_hidden_layers:                eg2_layers
		num_attention_heads:              4
		num_key_value_heads:              2
		head_dim:                         256
		rotary_dim:                       256
		hidden_size:                      eg2_hidden_size
		intermediate_size:                eg2_intermediate
		moe_intermediate_size:            0
		shared_expert_intermediate_size:  0
		num_experts:                      0
		num_experts_per_tok:              0
		full_attention_interval:          5
		linear_num_key_heads:             0
		linear_num_value_heads:           0
		linear_key_head_dim:              0
		linear_value_head_dim:            0
		linear_conv_kernel_dim:           0
		vocab_size:                       eg2_vocab
		max_position_embeddings:          eg2_max_ctx
		original_max_position_embeddings: eg2_max_ctx
		rms_norm_eps:                     f32(eg2_rms_norm_eps)
		rope_theta:                       f32(eg2_rope_theta_full)
		rope_factor:                      1.0
		partial_rotary_factor:            0.5
		hc_count:                         0
		hc_lowrank:                       0
		output_gate_type:                 'gelu_new'
		indexer_n_heads:                  0
		indexer_kv_heads:                 1
		indexer_head_dim:                 0
		indexer_budget:                   0
		indexer_compress_ratio:           4
		ple_layer_ids:                    []
		ple_embed_dim:                    eg2_hidden_size
		ple_conv_kernel_size:             4
		ngram_size:                       3
		heads_per_ngram:                  8
		eos_token_id:                     1 // EG2 tokenizer eos <eos> (cfg default 248044 overridden)
		image_token_id:                   cfg.image_token_id
		mtp_num_hidden_layers:            0
		mtp_use_dedicated_embeddings:     false
		layer_types:                      []
	}
}

pub fn eg2_layer_types() []string {
	mut out := []string{cap: eg2_layers}
	for l := 0; l < eg2_layers; l++ {
		out << if eg2_is_full_attention(l) { 'full_attention' } else { 'sliding_attention' }
	}
	return out
}

// Rope theta actually in force for a layer (hf config rope_parameters override
// per attention kind; measured facts, not assumed):
pub fn eg2_rope_theta_for(idx int) f64 {
	if eg2_is_full_attention(idx) {
		return eg2_rope_theta_full
	}
	return eg2_rope_theta_sliding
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
pub const eg2_prefix_query = 'task: search result | query: '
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

// Side-car gate (R-1b): the sentencepiece proto ships as a SEPARATE repo file,
// NOT inside the safetensors (verified 2026-12-09 against the full tensor-name
// census: the only vocabulary-shaped tensor is the embed TABLE). The port is
// proto-parse + Viterbi over the trained scores IN THE FILE — no corpus
// estimation — but it is a distinct download step with its own acceptance bar:
// encode->ids parity on checked-in fixtures BEFORE any endpoint consumes it.
pub fn eg2_tok_sidecar_ok(path string) []string {
	mut defects := []string{}
	if !os.exists(path) {
		defects << 'tokenizer side car missing: ' + path + ' (repo file tokenizer.model; not in the shard)'
		return defects
	}
	size := os.file_size(path)
	if size < 1_000_000 || size > 20_000_000 {
		defects << 'tokenizer side car size ' + size.str() + ' outside plausible spiece range [1e6, 2e7]'
	}
	// ModelProto wire sniff: field 1 (repeated SentencePieces) tag 0x0A,
	// then a varint length that must fit inside the file.
	mut f := os.open(path) or {
		defects << 'tokenizer side car unreadable: ' + path
		return defects
	}
	buf := f.read_bytes_at(65_536, 0)
	f.close()
	if buf.len == 0 {
		defects << 'tokenizer side car unreadable: ' + path
		return defects
	}
	if buf.len < 3 || buf[0] != u8(0x0a) {
		defects << 'tokenizer side car is not a spiece ModelProto (bad field-1 tag)'
		return defects
	}
	mut len_shift := u64(0)
	mut plen := u64(0)
	mut i := 1
	for i < buf.len {
		b := buf[i]
		plen |= u64(b & 0x7f) << len_shift
		len_shift += 7
		i += 1
		if b & 0x80 == 0 {
			break
		}
	}
	if i >= buf.len || plen + u64(i) > size {
		defects << 'tokenizer side varint header inconsistent (declares ' + plen.str() + ' in a ' + size.str() + '-byte file)'
	}
	return defects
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
		defects << 'text-namespace tensor count ' + text_count.str() + ' != ' +
			eg2_text_tensor_count.str() + ' (S0 survey)'
	}
	// geometry spot-checks (names relative to `language_model.`)
	check_names := ['embed_tokens.weight', 'embedding_projection.weight',
		'ple.per_layer_model_projection.weight', 'layers.0.self_attn.q_proj.weight',
		'layers.5.self_attn.q_proj.weight', 'layers.0.self_attn.k_proj.weight',
		'layers.0.mlp.gate_proj.weight', 'layers.0.mlp.down_proj.weight']
	check_shapes := ['262144x512', '768x512', '12288x512', '1024x512', '2048x512', '512x512', '2048x512',
		'512x2048']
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
