// Scope: Nemochonk architecture registration, Tekken v15 tokenization, and Mistral v15 chat/stream parsing.
// Targets: params.json hybrid pattern, 44 sparse container indices, INT8/mul1 resolution, and think splitting.
// Invariants: exact layer container mapping, special-token round-trips, and clean tool-template rendering.
module integration

import cognition.parser
import encoding.base64
import integration.truth
import loader.manifest as lmanifest
import model.qwen4.infra
import os
import tokenizer

fn test_nemochonk_params_json_and_hybrid_pattern() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_nemochonk_params_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	pattern := 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
	params_json := '{
		"dim": 5120,
		"n_layers": 72,
		"head_dim": 128,
		"hidden_dim": 14336,
		"n_heads": 64,
		"n_kv_heads": 8,
		"rope_theta": 1000000.0,
		"norm_eps": 1e-5,
		"vocab_size": 131072,
		"tied_embeddings": false,
		"max_position_embeddings": 262144,
		"nope": true,
		"ffn_type": "squared_relu",
		"squared_relu_tanh_clamp_scale": 10.0,
		"hybrid_layer_pattern": "${pattern}",
		"dsa": {
			"topk": 2048,
			"n_heads": 32,
			"head_dim": 128,
			"norm_eps": 1e-6,
			"sharing": "kv"
		},
		"moe": {
			"num_experts": 128,
			"num_experts_per_tok": 4,
			"routed_scale": 2.5,
			"expert_hidden_dim": 2048,
			"num_shared_experts": 1,
			"expert_latent_dim": 512,
			"expert_latent_rms_norm": true,
			"shortcut_moe_pos1": true,
			"renorm_strategy": "post_topk",
			"use_load_balancing_bias": true
		},
		"gdp": {
			"n_qk_heads": 16,
			"n_v_heads": 32,
			"qk_head_dim": 128,
			"v_head_dim": 128,
			"conv_kernel_size": 4,
			"output_gate": "silu",
			"num_householder": 2
		},
		"residual": {
			"wide_residual": {
				"num_residuals": 4,
				"max_forget": 0.95
			}
		},
		"mtp": {
			"n_layers": 1,
			"depth": 3,
			"norm_strategy": "rms",
			"shortcut_moe": true
		},
		"vision_encoder": {
			"hidden_size": 1024,
			"intermediate_size": 4096,
			"num_hidden_layers": 24,
			"num_attention_heads": 16,
			"patch_size": 14,
			"image_size": 1024,
			"spatial_merge_size": 2
		}
	}'
	os.write_file(os.join_path(tmp_dir, 'params.json'), params_json) or {
		assert false, 'write params.json failed: ${err}'
	}

	assert truth.is_valid_model_dir(tmp_dir)

	cfg := lmanifest.load_model_config(tmp_dir) or {
		assert false, 'load_model_config failed: ${err}'
		return
	}

	assert cfg.model_type == 'nemochonk'
	assert cfg.arch == 'Mistral5ForConditionalGeneration'
	assert cfg.is_nemochonk()
	assert cfg.hidden_size == 5120
	assert cfg.num_hidden_layers == 72
	assert cfg.head_dim == 128
	assert cfg.rotary_dim == 0 // nope == true
	assert cfg.intermediate_size == 14336
	assert cfg.num_attention_heads == 64
	assert cfg.num_key_value_heads == 8
	assert cfg.vocab_size == 131072
	assert !cfg.tied_embeddings
	assert cfg.max_position_embeddings == 262144
	assert cfg.nope
	assert cfg.ffn_type == 'squared_relu'
	assert cfg.squared_relu_tanh_clamp_scale == f32(10.0)
	assert cfg.hybrid_layer_pattern == pattern

	// DSA
	assert cfg.dsa_topk == 2048
	assert cfg.dsa_n_heads == 32
	assert cfg.dsa_head_dim == 128
	assert cfg.dsa_sharing == 'kv'
	assert cfg.indexer_budget == 2048
	assert cfg.indexer_n_heads == 32
	assert cfg.indexer_head_dim == 128

	// MoE
	assert cfg.num_experts == 128
	assert cfg.num_experts_per_tok == 4
	assert cfg.moe_routed_scale == f32(2.5)
	assert cfg.moe_intermediate_size == 2048
	assert cfg.moe_num_shared_experts == 1
	assert cfg.moe_expert_latent_dim == 512
	assert cfg.moe_expert_latent_rms_norm
	assert cfg.moe_shortcut_moe_pos1
	assert cfg.moe_renorm_strategy == 'post_topk'
	assert cfg.moe_use_load_balancing_bias

	// GDP
	assert cfg.gdp_n_qk_heads == 16
	assert cfg.gdp_n_v_heads == 32
	assert cfg.gdp_qk_head_dim == 128
	assert cfg.gdp_v_head_dim == 128
	assert cfg.gdp_conv_kernel_size == 4
	assert cfg.gdp_output_gate == 'silu'
	assert cfg.gdp_num_householder == 2
	assert cfg.linear_num_key_heads == 16
	assert cfg.linear_num_value_heads == 32

	// Wide residual + MTP + Vision
	assert cfg.wide_residual_num_residuals == 4
	assert cfg.wide_residual_max_forget == f32(0.95)
	assert cfg.has_mtp
	assert cfg.mtp_num_hidden_layers == 1
	assert cfg.mtp_depth == 3
	assert cfg.mtp_norm_strategy == 'rms'
	assert cfg.mtp_shortcut_moe
	assert cfg.has_vision_encoder
	assert cfg.vision_hidden_size == 1024
	assert cfg.vision_patch_size == 14
	assert cfg.vision_spatial_merge_size == 2

	// Hybrid layer pattern: 72 sublayers -> 44 containers
	assert cfg.layer_specs.len == 72
	assert cfg.num_weight_layers == 44
	assert cfg.gdn_layer_count() == 32
	assert cfg.kv_layer_count() == 9 // 8 DSA + 1 MTP

	mut gdp_count := 0
	mut dsa_indices := []int{}
	mut dense_indices := []int{}
	mut shortcut_moe_count := 0
	mut max_container := -1
	for sp in cfg.layer_specs {
		if sp.weight_layer_idx > max_container {
			max_container = sp.weight_layer_idx
		}
		if sp.has_gdp {
			assert sp.gdp_layer_idx == gdp_count
			assert sp.kv_layer_idx == -1
			gdp_count++
		}
		if sp.has_dsa {
			assert sp.kv_layer_idx == dsa_indices.len
			assert sp.gdp_layer_idx == -1
			dsa_indices << sp.sublayer_idx
		}
		if sp.has_dense_ffn {
			dense_indices << sp.sublayer_idx
		}
		if sp.has_moe && sp.shortcut_moe {
			shortcut_moe_count++
		}
	}
	assert max_container == 43
	assert gdp_count == 32
	assert dsa_indices == [5, 12, 21, 30, 39, 48, 57, 64]
	assert dense_indices == [1, 3, 69, 71]
	assert shortcut_moe_count == 28
}

fn test_nemochonk_arch_registry() {
	reg := infra.new_default_arch_registry()
	d1 := reg.resolve_by_hf_arch('Mistral5ForConditionalGeneration') or {
		assert false, 'resolve_by_hf_arch failed: ${err}'
		return
	}
	d2 := reg.resolve_by_gguf_arch('mistral5') or {
		assert false, 'resolve_by_gguf_arch failed: ${err}'
		return
	}
	assert d1.family == .nemochonk
	assert d2.family == .nemochonk
	assert d1.id == 'nemochonk'
	assert d1.caps.has_gdp
	assert d1.caps.has_wide_residual
	assert d1.caps.has_shortcut_moe
	assert d1.caps.has_squared_relu
	assert d1.caps.has_nope
	assert d1.caps.has_dsa_indexer
	assert d1.caps.has_dsa
	assert d1.caps.has_moe
}

fn build_synthetic_tekken_v15_json() string {
	mut vocab_entries := []string{}
	// First 256 ranks are single raw bytes 0x00..0xFF.
	for b := 0; b < 256; b++ {
		b64 := base64.encode([u8(b)])
		vocab_entries << '{"rank":${b},"token_bytes":"${b64}"}'
	}
	// Add merged multi-byte tokens starting at rank 256.
	merges := ['he', 'hel', 'hell', 'hello', ' w', ' wo', ' wor', ' worl', ' world']
	for idx, m in merges {
		rank := 256 + idx
		b64 := base64.encode(m.bytes())
		vocab_entries << '{"rank":${rank},"token_bytes":"${b64}"}'
	}
	return '{
		"config": {
			"pattern": "[^\\r\\n]+",
			"num_vocab_tokens": 130072,
			"default_vocab_size": 131072,
			"default_num_special_tokens": 1000,
			"version": "v15"
		},
		"vocab": [${vocab_entries.join(",")}]
	}'
}

fn test_tekken_v15_encode_decode_specials_and_autoload() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_tekken_v15_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	tekken_path := os.join_path(tmp_dir, 'tekken.json')
	os.write_file(tekken_path, build_synthetic_tekken_v15_json()) or {
		assert false, 'write tekken.json failed: ${err}'
	}

	// 1. Direct Tekken v15 load + special token ID verification
	tk := tokenizer.load_tekken_tokenizer(tekken_path) or {
		assert false, 'load_tekken_tokenizer failed: ${err}'
		return
	}
	assert tk.num_special_tokens == 1000
	assert tk.special_to_id['<unk>'] == 0
	assert tk.special_to_id['<s>'] == 1
	assert tk.special_to_id['</s>'] == 2
	assert tk.special_to_id['[INST]'] == 3
	assert tk.special_to_id['[/INST]'] == 4
	assert tk.special_to_id['[AVAILABLE_TOOLS]'] == 5
	assert tk.special_to_id['[/AVAILABLE_TOOLS]'] == 6
	assert tk.special_to_id['[TOOL_RESULTS]'] == 7
	assert tk.special_to_id['[/TOOL_RESULTS]'] == 8
	assert tk.special_to_id['[TOOL_CALLS]'] == 9
	assert tk.special_to_id['[IMG]'] == 10
	assert tk.special_to_id['<pad>'] == 11
	assert tk.special_to_id['[IMG_BREAK]'] == 12
	assert tk.special_to_id['[IMG_END]'] == 13
	assert tk.special_to_id['[SYSTEM_PROMPT]'] == 17
	assert tk.special_to_id['[/SYSTEM_PROMPT]'] == 18
	assert tk.special_to_id['[TOOL_CONTENT]'] == 19
	assert tk.special_to_id['[ARGS]'] == 32
	assert tk.special_to_id['[CALL_ID]'] == 33
	assert tk.special_to_id['[THINK]'] == 34
	assert tk.special_to_id['[/THINK]'] == 35
	assert tk.special_to_id['[MODEL_SETTINGS]'] == 36
	assert tk.special_to_id['[/MODEL_SETTINGS]'] == 37

	// 2. Encode/decode roundtrip with merged BPE tokens + UTF-8 + special tokens
	prompt := '<s>[INST]hello world café[/INST][THINK]ok[/THINK]hello</s>'
	ids := tk.encode(prompt)
	assert ids[0] == 1 // <s>
	assert ids[1] == 3 // [INST]
	assert u32(1000 + 259) in ids // merged "hello"
	assert u32(1000 + 264) in ids // merged " world"
	assert u32(34) in ids // [THINK]
	assert u32(35) in ids // [/THINK]
	assert ids[ids.len - 1] == 2 // </s>
	assert tk.decode(ids, false) == prompt
	assert tk.decode(ids, true) == 'hello world caféokhello'

	// 3. Auto-load tekken.json via load_bpe_tokenizer when tokenizer.json is absent
	mut bpe := tokenizer.load_bpe_tokenizer(os.join_path(tmp_dir, 'tokenizer.json')) or {
		assert false, 'load_bpe_tokenizer tekken fallback failed: ${err}'
		return
	}
	assert bpe.is_tekken()
	bpe_ids := bpe.encode(prompt)
	assert bpe_ids[0] == 1
	assert bpe_ids[1] == 3
	assert bpe_ids[bpe_ids.len - 1] == 2
	assert bpe.decode(bpe_ids) == prompt

	// 4. Mistral v15 reasoning_effort chat formatter (low / high / max)
	msgs := [
		tokenizer.ChatMessage{
			role:    'system'
			content: 'Be concise.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: '2+2?'
		},
	]
	for eff in ['low', 'high', 'max'] {
		rendered := tokenizer.render_chat_prompt_with_effort(msgs, []tokenizer.ChatTool{}, true,
			false, 'mistral_v15', eff)
		assert rendered == '<s>[MODEL_SETTINGS]{"reasoning_effort":"${eff}"}[/MODEL_SETTINGS][SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]2+2?[/INST]'
	}
}

fn test_nemochonk_mistral5_params_config_json_and_sparse_containers() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_nemochonk_m5_cfg_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	pattern := 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
	cfg_json := '{
		"architectures": ["Mistral5ForCausalLM"],
		"model_type": "mistral5",
		"vocab_size": 262144,
		"hidden_size": 3072,
		"intermediate_size": 12288,
		"num_hidden_layers": 44,
		"rms_norm_eps": 1e-5,
		"mistral5_params": {
			"dim": 3072,
			"n_layers": 72,
			"head_dim": 256,
			"hidden_dim": 12288,
			"n_heads": 16,
			"n_kv_heads": 1,
			"rope_theta": 10000.0,
			"norm_eps": 1e-5,
			"vocab_size": 262144,
			"tied_embeddings": false,
			"max_position_embeddings": 1048576,
			"nope": "nope",
			"ffn_type": "squared_relu",
			"squared_relu_tanh_clamp_scale": 16.0,
			"hybrid_layer_pattern": "${pattern}",
			"dsa": {
				"topk": 2048,
				"n_heads": 4,
				"head_dim": 128,
				"norm_eps": 1e-6,
				"sharing": "off,off"
			},
			"moe": {
				"num_experts": 512,
				"num_experts_per_tok": 10,
				"routed_scale": 3.16,
				"expert_hidden_dim": 4096,
				"num_shared_experts": 1,
				"expert_latent_dim": 768,
				"expert_latent_rms_norm": true,
				"shortcut_moe_pos1": true,
				"renorm_strategy": "NORMALIZED_SIGMOID",
				"use_load_balancing_bias": true
			},
			"gdp": {
				"n_qk_heads": 24,
				"n_v_heads": 24,
				"qk_head_dim": 128,
				"v_head_dim": 64,
				"conv_kernel_size": 4,
				"output_gate": "mamba2",
				"num_householder": 3
			},
			"residual": {
				"wide_residual": {
					"num_residuals": 3,
					"retention": {
						"init": 0.999,
						"max_forget": 0.1
					}
				}
			},
			"mtp": {
				"n_layers": 1,
				"depth": 3,
				"norm_strategy": "megatron",
				"shortcut_moe": true
			}
		}
	}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or {
		assert false, 'write config.json failed: ${err}'
	}

	cfg := lmanifest.load_model_config(tmp_dir) or {
		assert false, 'load_model_config failed: ${err}'
		return
	}
	assert cfg.arch == 'Mistral5ForCausalLM'
	assert cfg.model_type == 'mistral5'
	assert cfg.is_nemochonk()
	assert cfg.hidden_size == 3072
	assert cfg.intermediate_size == 12288
	assert cfg.num_attention_heads == 16
	assert cfg.num_key_value_heads == 1
	assert cfg.head_dim == 256
	assert cfg.vocab_size == 262144
	assert cfg.max_position_embeddings == 1048576
	assert !cfg.tied_embeddings
	assert cfg.nope
	assert cfg.rotary_dim == 0
	assert cfg.ffn_type == 'squared_relu'
	assert cfg.squared_relu_tanh_clamp_scale == f32(16.0)
	assert cfg.gdp_num_householder == 3
	assert cfg.gdp_v_head_dim == 64
	assert cfg.gdp_n_qk_heads == 24
	assert cfg.gdp_n_v_heads == 24
	assert cfg.dsa_n_heads == 4
	assert cfg.dsa_head_dim == 128
	assert cfg.dsa_topk == 2048
	assert cfg.num_experts == 512
	assert cfg.num_experts_per_tok == 10
	assert cfg.wide_residual_num_residuals == 3
	assert cfg.wide_residual_max_forget == f32(0.1)

	// Verify exact 44 sparse container_idx values matching real checkpoint layers.<idx>
	expected_containers := [
		0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34, 36, 38,
		39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 70, 71,
	]
	mut seen_containers := []int{}
	mut seen_map := map[int]bool{}
	for sp in cfg.layer_specs {
		if sp.container_idx !in seen_map {
			seen_map[sp.container_idx] = true
			seen_containers << sp.container_idx
		}
	}
	assert seen_containers.len == 44
	assert seen_containers == expected_containers
	// E at 6 shares container 5 with * at 5; E at 8 shares container 7 with M at 7
	assert cfg.layer_specs[5].container_idx == 5
	assert cfg.layer_specs[6].container_idx == 5
	assert cfg.layer_specs[6].weight_layer_idx == cfg.layer_specs[5].weight_layer_idx
	assert cfg.layer_specs[7].container_idx == 7
	assert cfg.layer_specs[8].container_idx == 7
	assert cfg.layer_specs[8].weight_layer_idx == cfg.layer_specs[7].weight_layer_idx
}

fn test_nemochonk_int8_w32_and_mul1_tensor_resolution() {
	manifest := lmanifest.ModelManifest{
		tensor_index: {
			'tok_embeddings.int8_w32':        lmanifest.TensorLoc{
				meta: lmanifest.TensorMeta{
					name:   'tok_embeddings.int8_w32'
					dtype:  'I8'
					shape:  [i64(262144), 3072]
					length: u64(262144) * 3072
				}
			}
			'tok_embeddings.int8_w32_scales': lmanifest.TensorLoc{
				meta: lmanifest.TensorMeta{
					name:   'tok_embeddings.int8_w32_scales'
					dtype:  'F16'
					shape:  [i64(262144), 96]
					length: u64(262144) * 96 * 2
				}
			}
			'layers.0.attention.wq.trellis':  lmanifest.TensorLoc{
				meta: lmanifest.TensorMeta{
					name:   'layers.0.attention.wq.trellis'
					dtype:  'I16'
					shape:  [i64(192), 256, 48]
					length: u64(192) * 256 * 48 * 2
				}
			}
			'layers.0.attention.wq.suh':      lmanifest.TensorLoc{
				meta: lmanifest.TensorMeta{
					name:  'layers.0.attention.wq.suh'
					dtype: 'F16'
					shape: [i64(3072)]
				}
			}
			'layers.0.attention.wq.svh':      lmanifest.TensorLoc{
				meta: lmanifest.TensorMeta{
					name:  'layers.0.attention.wq.svh'
					dtype: 'F16'
					shape: [i64(4096)]
				}
			}
			'layers.0.attention.wq.mul1':     lmanifest.TensorLoc{
				meta: lmanifest.TensorMeta{
					name:  'layers.0.attention.wq.mul1'
					dtype: 'I32'
					shape: []i64{}
				}
			}
		}
	}

	q_emb := manifest.resolve_quant_tensor_meta('tok_embeddings') or {
		assert false, 'resolve_quant_tensor_meta(tok_embeddings) returned none'
		return
	}
	assert q_emb.fmt == .int8_w32
	assert q_emb.bits_per_weight == 8
	assert q_emb.weight.meta.name == 'tok_embeddings.int8_w32'
	assert q_emb.weight.meta.dtype == 'I8'
	sc := q_emb.scales or {
		assert false, 'tok_embeddings.int8_w32_scales missing'
		return
	}
	assert sc.meta.name == 'tok_embeddings.int8_w32_scales'
	assert sc.meta.dtype == 'F16'

	q_wq := manifest.resolve_quant_tensor_meta('layers.0.attention.wq') or {
		assert false, 'resolve_quant_tensor_meta(layers.0.attention.wq) returned none'
		return
	}
	assert q_wq.fmt == .exl3
	assert q_wq.codebook_id == 2
	assert q_wq.bits_per_weight == 3
}

fn test_mistral_v15_chat_template_tools_and_disable_thinking() {
	tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        'get_weather'
				description: 'Get weather for a city'
				parameters:  '{"type":"object","properties":{"city":{"type":"string"}}}'
			}
		},
	]
	msgs := [
		tokenizer.ChatMessage{
			role:    'system'
			content: 'You are helpful.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'Weather in Paris?'
		},
		tokenizer.ChatMessage{
			role:              'assistant'
			reasoning_content: 'Call get_weather'
			content:           ''
			tool_calls:        [
				tokenizer.ChatToolCall{
					id:        'call_1'
					name:      'get_weather'
					arguments: '{"city":"Paris"}'
				},
			]
		},
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'call_1'
			content:      '{"temp_c":21}'
		},
	]

	rendered_think := tokenizer.render_chat_prompt_with_effort(msgs, tools, true, true,
		'mistral_v15', 'high')
	assert rendered_think.contains('[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]')
	assert rendered_think.contains('[AVAILABLE_TOOLS][{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"properties":{"city":{"type":"string"}},"type":"object"}}}][/AVAILABLE_TOOLS]')
	assert rendered_think.contains('[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]')
	assert rendered_think.contains('[INST]Weather in Paris?[/INST]')
	assert rendered_think.contains('[THINK]Call get_weather[/THINK][TOOL_CALLS]get_weather[CALL_ID]call_1[ARGS]{"city":"Paris"}</s>')
	assert rendered_think.contains('[TOOL_RESULTS][CALL_ID]call_1[TOOL_CONTENT]{"temp_c":21}[/TOOL_RESULTS]')
	assert !rendered_think.ends_with('[THINK][/THINK]')

	rendered_nothink := tokenizer.render_chat_prompt_with_effort(msgs, tools, false, true,
		'mistral_v15', 'low')
	assert rendered_nothink.ends_with('[/TOOL_RESULTS][THINK][/THINK]')
}

fn test_mistral_v15_stream_parser_think_split() {
	// 1. Single-chunk [THINK]...[/THINK] with no `<` or backtick (tests fast-path guard).
	mut p1 := parser.StreamParser{
		has_tools:          false
		stream_tool_deltas: true
	}
	mut r1 := ''
	mut c1 := ''
	for d in p1.feed('[THINK]I need to respond to user.[/THINK]Hello!') {
		r1 += d.reasoning
		c1 += d.content
	}
	for d in p1.flush() {
		r1 += d.reasoning
		c1 += d.content
	}
	assert r1 == 'I need to respond to user.'
	assert c1 == 'Hello!'
	assert !c1.contains('[THINK]')
	assert !c1.contains('[/THINK]')

	// 2. Multi-chunk split across [THINK] and [/THINK] boundaries.
	mut p2 := parser.StreamParser{
		has_tools:          true
		stream_tool_deltas: true
	}
	mut r2 := ''
	mut c2 := ''
	for ch in ['[TH', 'INK]step 1', ' step 2[/TH', 'INK]\nFinal answer.'] {
		for d in p2.feed(ch) {
			r2 += d.reasoning
			c2 += d.content
		}
	}
	for d in p2.flush() {
		r2 += d.reasoning
		c2 += d.content
	}
	assert r2 == 'step 1 step 2'
	assert c2 == 'Final answer.'
	assert !c2.contains('[THINK]')
	assert !c2.contains('[/THINK]')
}

fn test_nemochonk_is_nemochonk_and_tekken_bpe_loader() {
	// is_nemochonk() positive cases (model_type and arch variants).
	pos_configs := [
		lmanifest.ModelConfig{
			model_type: 'nemochonk'
		},
		lmanifest.ModelConfig{
			model_type: 'mistral5'
		},
		lmanifest.ModelConfig{
			arch: 'Mistral5ForConditionalGeneration'
		},
		lmanifest.ModelConfig{
			arch: 'Mistral5ForCausalLM'
		},
		lmanifest.ModelConfig{
			arch: 'NemoChonkForCausalLM'
		},
		lmanifest.ModelConfig{
			arch: 'NemoChonkForConditionalGeneration'
		},
	]
	for cfg in pos_configs {
		assert cfg.is_nemochonk()
	}

	// is_nemochonk() negative cases (non-NemoChonk configs).
	neg_configs := [
		lmanifest.ModelConfig{},
		lmanifest.ModelConfig{
			model_type: 'qwen2'
			arch:       'Qwen2ForCausalLM'
		},
		lmanifest.ModelConfig{
			model_type: 'llama'
			arch:       'LlamaForCausalLM'
		},
	]
	for cfg in neg_configs {
		assert !cfg.is_nemochonk()
	}

	// is_tekken() negative cases (empty default and ChatML-style tokenizer).
	default_bpe := tokenizer.BpeTokenizer{}
	assert !default_bpe.is_tekken()
	chatml_bpe := tokenizer.BpeTokenizer{
		added_tokens: {
			'[INST]':       u32(3)
			'<|im_start|>': u32(151644)
		}
	}
	assert !chatml_bpe.is_tekken()

	// load_tekken_as_bpe() rejects missing and malformed inputs.
	tmp_dir := os.join_path(os.temp_dir(), 'es_tekken_as_bpe_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut failed_missing := false
	_ = tokenizer.load_tekken_as_bpe(os.join_path(tmp_dir, 'missing_tekken.json')) or {
		failed_missing = true
		tokenizer.BpeTokenizer{}
	}
	assert failed_missing

	bad_path := os.join_path(tmp_dir, 'bad_tekken.json')
	os.write_file(bad_path, '{"config":{}}') or {
		assert false, 'write bad_tekken.json failed: ${err}'
	}
	mut failed_bad := false
	_ = tokenizer.load_tekken_as_bpe(bad_path) or {
		failed_bad = true
		tokenizer.BpeTokenizer{}
	}
	assert failed_bad

	// load_tekken_as_bpe() loads valid fixture and preserves Tekken identity + round-trip.
	tekken_path := os.join_path(tmp_dir, 'tekken.json')
	os.write_file(tekken_path, build_synthetic_tekken_v15_json()) or {
		assert false, 'write tekken.json failed: ${err}'
	}
	mut tb := tokenizer.load_tekken_as_bpe(tekken_path) or {
		assert false, 'load_tekken_as_bpe failed: ${err}'
		return
	}
	assert tb.is_tekken()
	assert tb.pretokenize_pattern.len > 0
	assert tb.added_tokens['[INST]'] == u32(3)
	sample := '<s>[INST]hello world[/INST]</s>'
	ids := tb.encode(sample)
	assert ids.len > 0
	assert ids[0] == 1
	assert ids[1] == 3
	assert ids[ids.len - 1] == 2
	assert tb.decode(ids) == sample
}
