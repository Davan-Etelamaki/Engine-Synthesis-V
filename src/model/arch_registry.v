module model

import math

// D4-15: Pluggable multi-architecture registry & 18+ additional model families.

pub enum ArchFamily {
	qwen4_exp
	deepseek_v41
	hy4_flash
	nemotron_h
	lfm2_moe
	lfm3_omni
	gemma4
	glm53
	looped_attnres
	minicpm5
	flint
	sensenova_loop
	raon
	gigachat4
	kolibri
	gliner_decide
	laya
	mistral_large4
	mimo_vl
	embedding_gemma2
	kronecker_lstm
	nemochonk
	custom_plugin
}

pub struct ArchCapabilities {
pub:
	has_mla           bool
	has_engram        bool
	has_dsa           bool
	has_swa           bool
	has_mamba2_ssm    bool
	has_short_conv    bool
	has_shared_kv     bool
	has_mhc_sinkhorn  bool
	has_looped_core   bool
	has_block_attnres bool
	has_moe           bool
	has_gdn           bool
	has_qsa           bool
	has_ple                  bool
	has_kronecker_recurrence bool
	has_vector_decay         bool
	is_encoder_only          bool
	has_gdp                  bool
	has_wide_residual        bool
	has_shortcut_moe         bool
	has_squared_relu         bool
	has_nope                 bool
	has_dsa_indexer          bool
}

pub struct ArchFamilyDescriptor {
pub:
	family                ArchFamily
	id                    string
	hf_architectures      []string
	gguf_arch             string
	default_rope_theta    f64
	kv_head_sharing_ratio int = 1
	caps                  ArchCapabilities
}

pub struct ArchRegistry {
pub mut:
	families []ArchFamilyDescriptor
	by_id    map[string]int
}

pub fn new_default_arch_registry() ArchRegistry {
	mut reg := ArchRegistry{
		families: []ArchFamilyDescriptor{cap: 24}
		by_id:    map[string]int{}
	}
	builtins := [
		ArchFamilyDescriptor{
			family:             .qwen4_exp
			id:                 'qwen4_exp'
			hf_architectures:   ['Qwen4ForCausalLM', 'Qwen4MoeForCausalLM', 'Qwen3NextForCausalLM']
			gguf_arch:          'qwen4'
			default_rope_theta: 10000000.0
			caps:               ArchCapabilities{
				has_gdn: true
				has_qsa: true
				has_moe: true
				has_ple: true
			}
		},
		ArchFamilyDescriptor{
			family:             .deepseek_v41
			id:                 'deepseek_v41'
			hf_architectures:   ['DeepseekV4ForCausalLM', 'DeepseekV41ForCausalLM', 'DeepseekV3ForCausalLM']
			gguf_arch:          'deepseek4'
			default_rope_theta: 10000.0
			caps:               ArchCapabilities{
				has_mla:          true
				has_engram:       true
				has_moe:          true
				has_mhc_sinkhorn: true
			}
		},
		ArchFamilyDescriptor{
			family:             .hy4_flash
			id:                 'hy4_flash'
			hf_architectures:   ['Hy4FlashForCausalLM', 'HunyuanV4FlashForCausalLM']
			gguf_arch:          'hy4flash'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_dsa: true
				has_swa: true
				has_moe: true
			}
		},
		ArchFamilyDescriptor{
			family:             .nemotron_h
			id:                 'nemotron_h'
			hf_architectures:   ['NemotronHForCausalLM', 'NemotronHMamba2ForCausalLM']
			gguf_arch:          'nemotron_h'
			default_rope_theta: 500000.0
			caps:               ArchCapabilities{
				has_mamba2_ssm: true
				has_moe:        true
			}
		},
		ArchFamilyDescriptor{
			family:             .lfm2_moe
			id:                 'lfm2_moe'
			hf_architectures:   ['Lfm2MoeForCausalLM', 'Lfm2ForCausalLM']
			gguf_arch:          'lfm2'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_short_conv: true
				has_moe:        true
			}
		},
		ArchFamilyDescriptor{
			family:             .lfm3_omni
			id:                 'lfm3_omni'
			hf_architectures:   ['Lfm3OmniForCausalLM', 'Lfm3ForCausalLM']
			gguf_arch:          'lfm3'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_short_conv: true
				has_moe:        true
				has_swa:        true
			}
		},
		ArchFamilyDescriptor{
			family:                .gemma4
			id:                    'gemma4'
			hf_architectures:      ['Gemma4ForCausalLM', 'Gemma4ForConditionalGeneration']
			gguf_arch:             'gemma4'
			default_rope_theta:    1000000.0
			kv_head_sharing_ratio: 2
			caps:                  ArchCapabilities{
				has_shared_kv: true
				has_swa:       true
				has_ple:       true
			}
		},
		ArchFamilyDescriptor{
			family:             .glm53
			id:                 'glm53'
			hf_architectures:   ['Glm53ForCausalLM', 'Glm5ForCausalLM']
			gguf_arch:          'glm53'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_mhc_sinkhorn: true
				has_mla:          true
				has_moe:          true
			}
		},
		ArchFamilyDescriptor{
			family:             .looped_attnres
			id:                 'looped_attnres'
			hf_architectures:   ['LoopedAttnResForCausalLM', 'LoopedBlockAttnResForCausalLM']
			gguf_arch:          'looped_attnres'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_looped_core:   true
				has_block_attnres: true
				has_gdn:           true
			}
		},
		ArchFamilyDescriptor{
			family:             .minicpm5
			id:                 'minicpm5'
			hf_architectures:   ['MiniCPM5ForCausalLM']
			gguf_arch:          'minicpm5'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_swa: true
				has_moe: true
			}
		},
		ArchFamilyDescriptor{
			family:             .flint
			id:                 'flint'
			hf_architectures:   ['FlintForCausalLM']
			gguf_arch:          'flint'
			default_rope_theta: 500000.0
			caps:               ArchCapabilities{
				has_gdn: true
				has_moe: true
			}
		},
		ArchFamilyDescriptor{
			family:             .sensenova_loop
			id:                 'sensenova_loop'
			hf_architectures:   ['SenseNovaLoopForCausalLM']
			gguf_arch:          'sensenova_loop'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_looped_core: true
				has_qsa:         true
			}
		},
		ArchFamilyDescriptor{
			family:             .raon
			id:                 'raon'
			hf_architectures:   ['RaonForCausalLM']
			gguf_arch:          'raon'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_mla: true
				has_moe: true
			}
		},
		ArchFamilyDescriptor{
			family:             .gigachat4
			id:                 'gigachat4'
			hf_architectures:   ['GigaChat4ForCausalLM']
			gguf_arch:          'gigachat4'
			default_rope_theta: 500000.0
			caps:               ArchCapabilities{
				has_swa: true
				has_moe: true
			}
		},
		ArchFamilyDescriptor{
			family:             .kolibri
			id:                 'kolibri'
			hf_architectures:   ['KolibriForCausalLM']
			gguf_arch:          'kolibri'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_short_conv: true
				has_swa:        true
			}
		},
		ArchFamilyDescriptor{
			family:             .gliner_decide
			id:                 'gliner_decide'
			hf_architectures:   ['GlinerDecideForTokenClassification', 'GlinerDecideModel']
			gguf_arch:          'gliner_decide'
			default_rope_theta: 10000.0
			caps:               ArchCapabilities{
				is_encoder_only: true
			}
		},
		ArchFamilyDescriptor{
			family:             .laya
			id:                 'laya'
			hf_architectures:   ['LayaRouterForSequenceClassification', 'LayaModel']
			gguf_arch:          'laya'
			default_rope_theta: 10000.0
			caps:               ArchCapabilities{
				is_encoder_only: true
			}
		},
		ArchFamilyDescriptor{
			family:             .mistral_large4
			id:                 'mistral_large4'
			hf_architectures:   ['MistralLarge4ForCausalLM', 'Mistral3For' + 'ConditionalGeneration']
			gguf_arch:          'mistral4'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_mla: true
				has_moe: true
				has_swa: true
			}
		},
		ArchFamilyDescriptor{
			family:             .mimo_vl
			id:                 'mimo_vl'
			hf_architectures:   ['MiMoVLForConditionalGeneration', 'MiMoForCausalLM']
			gguf_arch:          'mimo'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_swa: true
				has_moe: true
			}
		},
		ArchFamilyDescriptor{
			family:             .embedding_gemma2
			id:                 'embedding_gemma2'
			hf_architectures:   ['Gemma2Model', 'EmbeddingGemma2Model']
			gguf_arch:          'gemma2'
			default_rope_theta: 10000.0
			caps:               ArchCapabilities{
				is_encoder_only: true
				has_swa:         true
			}
		},
		ArchFamilyDescriptor{
			family:             .kronecker_lstm
			id:                 'kronecker_lstm'
			hf_architectures:   ['KroneckerLSTMForCausalLM', 'KroneckerRecurrentForCausalLM']
			gguf_arch:          'kronecker_lstm'
			default_rope_theta: 0.0
			caps:               ArchCapabilities{
				has_kronecker_recurrence: true
				has_vector_decay:         true
				has_swa:                  true
			}
		},
		ArchFamilyDescriptor{
			family:             .nemochonk
			id:                 'nemochonk'
			hf_architectures:   ['Mistral5ForConditionalGeneration', 'Mistral5ForCausalLM', 'NemoChonkForCausalLM', 'NemoChonkForConditionalGeneration', 'mistral5']
			gguf_arch:          'mistral5'
			default_rope_theta: 1000000.0
			caps:               ArchCapabilities{
				has_dsa:           true
				has_dsa_indexer:   true
				has_moe:           true
				has_gdp:           true
				has_wide_residual: true
				has_shortcut_moe:  true
				has_squared_relu:  true
				has_nope:          true
			}
		},
	]
	for d in builtins {
		reg.register(d) or {}
	}
	return reg
}

pub fn (mut r ArchRegistry) register(desc ArchFamilyDescriptor) ! {
	if desc.id.len == 0 {
		return error('ArchFamilyDescriptor requires non-empty id')
	}
	if desc.id in r.by_id {
		return error('duplicate architecture family id: ${desc.id}')
	}
	idx := r.families.len
	r.families << desc
	r.by_id[desc.id] = idx
}

pub fn (r &ArchRegistry) resolve_by_hf_arch(arch string) !ArchFamilyDescriptor {
	key := arch.to_lower().trim_space()
	if key.len == 0 {
		return error('empty hf architecture string')
	}
	for d in r.families {
		if d.id.to_lower() == key {
			return d
		}
		for ha in d.hf_architectures {
			if ha.to_lower() == key {
				return d
			}
		}
	}
	return error('unregistered HF architecture: ${arch}')
}

pub fn (r &ArchRegistry) resolve_by_gguf_arch(arch string) !ArchFamilyDescriptor {
	key := arch.to_lower().trim_space()
	if key.len == 0 {
		return error('empty gguf architecture string')
	}
	for d in r.families {
		if d.gguf_arch.to_lower() == key {
			return d
		}
	}
	return error('unregistered GGUF architecture: ${arch}')
}

pub fn (r &ArchRegistry) list_families() []ArchFamilyDescriptor {
	return r.families.clone()
}

// mhc_sinkhorn_project projects an N x N matrix onto doubly-stochastic manifold (GLM-5.3 / DeepSeek mHC).
fn mhc_sinkhorn_project(mat [][]f32, iters int) ![][]f32 {
	n := mat.len
	if n == 0 {
		return error('mhc_sinkhorn_project requires non-empty square matrix')
	}
	mut out := [][]f32{len: n}
	for i := 0; i < n; i++ {
		if mat[i].len != n {
			return error('mhc_sinkhorn_project requires square matrix, row ${i} has len ${mat[i].len} != ${n}')
		}
		out[i] = []f32{len: n}
		for j := 0; j < n; j++ {
			v := mat[i][j]
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('non-finite entry in mhc_sinkhorn_project at (${i},${j})')
			}
			// Exponentiate logits to strictly positive entries before Sinkhorn scaling.
			out[i][j] = f32(math.exp(f64(v)))
		}
	}
	steps := if iters > 0 { iters } else { 20 }
	for _ in 0 .. steps {
		for i := 0; i < n; i++ {
			mut rs := f64(0.0)
			for j := 0; j < n; j++ {
				rs += f64(out[i][j])
			}
			for j := 0; j < n; j++ {
				out[i][j] = f32(f64(out[i][j]) / rs)
			}
		}
		for j := 0; j < n; j++ {
			mut cs := f64(0.0)
			for i := 0; i < n; i++ {
				cs += f64(out[i][j])
			}
			for i := 0; i < n; i++ {
				out[i][j] = f32(f64(out[i][j]) / cs)
			}
		}
	}
	return out
}

// block_attnres_weights computes numerically stable softmax depth-attention weights (Block AttnRes).
fn block_attnres_weights(depth_logits []f32, temperature f32) ![]f32 {
	if depth_logits.len == 0 {
		return error('block_attnres_weights requires non-empty logits')
	}
	if temperature <= 0.0 || math.is_nan(temperature) || math.is_inf(temperature, 0) {
		return error('block_attnres_weights requires positive finite temperature, got ${temperature}')
	}
	mut max_v := depth_logits[0]
	for v in depth_logits {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('non-finite depth logit in block_attnres_weights')
		}
		if v > max_v {
			max_v = v
		}
	}
	mut exps := []f64{len: depth_logits.len}
	mut sum := f64(0.0)
	for i, v in depth_logits {
		e := math.exp(f64(v - max_v) / f64(temperature))
		exps[i] = e
		sum += e
	}
	mut out := []f32{len: depth_logits.len}
	for i, e in exps {
		out[i] = f32(e / sum)
	}
	return out
}
