module model

import math
import os
import strconv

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
		reg.register(d) or {
			eprintln('[arch_registry] ERROR: failed to register builtin ${d.id}: ${err}')
		}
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
	if r.families.len >= 256 {
		evicted_id := r.families[0].id
		r.families.delete(0)
		r.by_id.delete(evicted_id)
		for i, f in r.families {
			r.by_id[f.id] = i
		}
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

fn (r &ArchRegistry) supported_family_ids() string {
	fams := r.list_families()
	mut ids := []string{cap: fams.len}
	for f in fams {
		ids << f.id
	}
	return ids.join(', ')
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

// ---- Live model integration for the mHC and Block AttnRes primitives ----

pub struct MhcStreamProjectionStats {
pub mut:
	applied     bool
	iterations  int
	rows        int
	hidden_dim  int
	hc_mult     int
	max_row_dev f64
	max_col_dev f64
}

pub struct DepthAttnStats {
pub mut:
	applied     bool
	layer_idx   int
	block_count int
	weights     []f32
}

fn model_env_bool(name string, default_v bool) !bool {
	raw := os.getenv(name)
	s := raw.trim_space().to_lower()
	if s.len == 0 {
		return default_v
	}
	if s in ['1', 'true', 'yes', 'on'] {
		return true
	}
	if s in ['0', 'false', 'no', 'off'] {
		return false
	}
	return error('invalid boolean for ${name}: ${raw}')
}

fn model_env_int_range(name string, default_v int, min_v int, max_v int) !int {
	raw := os.getenv(name)
	s := raw.trim_space()
	if s.len == 0 {
		return default_v
	}
	n := strconv.atoi(s) or {
		return error('${name} must be an integer, got: ${raw}')
	}
	if n < min_v || n > max_v {
		return error('${name} out of range [${min_v}..${max_v}]: ${s}')
	}
	return n
}

fn model_env_f32_pos(name string, default_v f32) !f32 {
	raw := os.getenv(name)
	s := raw.trim_space()
	if s.len == 0 {
		return default_v
	}
	v64 := strconv.atof64(s) or {
		return error('${name} must be a finite number, got: ${raw}')
	}
	v := f32(v64)
	if math.is_nan(v) || math.is_inf(v, 0) || v <= 0.0 {
		return error('${name} requires a positive finite value, got: ${raw}')
	}
	return v
}

// mhc_model_config_iters reads the configured mHC Sinkhorn iteration count.
// 0 (unset) keeps the default forward path untouched.
fn mhc_model_config_iters() !int {
	return model_env_int_range('ESV_MHC_SINKHORN_ITERS', 0, 0, 256)
}

// depth_attn_model_config reads the Block AttnRes enable switch and temperature.
fn depth_attn_model_config() !(bool, f32) {
	enabled := model_env_bool('ESV_DEPTH_ATTNRES', false)!
	temp := model_env_f32_pos('ESV_DEPTH_ATTNRES_TEMP', f32(1.0))!
	return enabled, temp
}

// apply_mhc_stream_projection projects the model's live cross-pass mixing matrix
// onto the doubly-stochastic manifold (mhc_sinkhorn_project) and applies the
// projected matrix to the live hyper-connection streams. Config-gated by
// ESV_MHC_SINKHORN_ITERS; returns applied=false when disabled.
fn (mut m Qwen4ExpModel) apply_mhc_stream_projection(rows int, hidden_dim int, hc_mult int) !MhcStreamProjectionStats {
	mut st := MhcStreamProjectionStats{
		iterations: m.mhc_sinkhorn_iters
		rows:       rows
		hidden_dim: hidden_dim
		hc_mult:    hc_mult
	}
	if m.mhc_sinkhorn_iters <= 0 {
		return st
	}
	if hc_mult != 4 {
		return error('mHC Sinkhorn projection requires hc_mult=4, got ${hc_mult}')
	}
	if m.hc_slots.streams_f32 == unsafe { nil } {
		return error('mHC Sinkhorn projection requires live hc_slots.streams_f32')
	}
	mut mat := [][]f32{len: 4}
	for i in 0 .. 4 {
		mat[i] = []f32{len: 4}
		for j in 0 .. 4 {
			mat[i][j] = m.loop_adapter.mixer.mix_weights[i][j]
		}
	}
	proj := mhc_sinkhorn_project(mat, m.mhc_sinkhorn_iters)!
	mut row_dev := f64(0.0)
	mut col_dev := f64(0.0)
	for i in 0 .. 4 {
		mut rs := f64(0.0)
		mut cs := f64(0.0)
		for j in 0 .. 4 {
			m.loop_adapter.mixer.mix_weights[i][j] = proj[i][j]
			rs += f64(proj[i][j])
			cs += f64(proj[j][i])
		}
		d1 := math.abs(rs - 1.0)
		d2 := math.abs(cs - 1.0)
		if d1 > row_dev {
			row_dev = d1
		}
		if d2 > col_dev {
			col_dev = d2
		}
	}
	if row_dev > 1e-3 || col_dev > 1e-3 {
		return error('mHC Sinkhorn projection is not doubly-stochastic: row_dev=${row_dev} col_dev=${col_dev}')
	}
	st.max_row_dev = row_dev
	st.max_col_dev = col_dev
	if rows <= 0 || hidden_dim <= 0 {
		return st
	}
	total_elems := rows * hc_mult * hidden_dim
	total_bytes := u64(total_elems) * 4
	if total_bytes > u64(64) * 1024 * 1024 {
		return error('mHC Sinkhorn projection refused live stream tile ${total_bytes}B > 64 MiB')
	}
	mut host := []f32{len: total_elems}
	rc_d := m.streams.dma_d2h_sync(host.data, voidptr(m.hc_slots.streams_f32), total_bytes)
	if rc_d != 0 {
		return error('mHC Sinkhorn stream D2H failed: rc=${rc_d}')
	}
	mut out := []f32{len: total_elems}
	row_stride := hc_mult * hidden_dim
	for r in 0 .. rows {
		base := r * row_stride
		for i in 0 .. 4 {
			for d in 0 .. hidden_dim {
				mut acc := f64(0.0)
				for j in 0 .. 4 {
					acc += f64(proj[i][j]) * f64(host[base + j * hidden_dim + d])
				}
				v := f32(acc)
				if math.is_nan(v) || math.is_inf(v, 0) {
					return error('mHC Sinkhorn projected stream produced non-finite value at row=${r} stream=${i} dim=${d}')
				}
				out[base + i * hidden_dim + d] = v
			}
		}
	}
	rc_u := m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), out.data, total_bytes)
	if rc_u != 0 {
		return error('mHC Sinkhorn stream H2D failed: rc=${rc_u}')
	}
	st.applied = true
	m.mhc_sinkhorn_applied++
	return st
}

fn (mut m Qwen4ExpModel) depth_attn_reset(rows int, hidden_dim int, hc_mult int) {
	mut use_streams := false
	mut dim := hidden_dim
	if !m.is_dense_arch_model() && m.hc_slots.streams_f32 != unsafe { nil } {
		use_streams = true
		dim = hc_mult * hidden_dim
	} else if m.act.hidden == unsafe { nil } {
		dim = 0
	}
	m.depth_attn_blocks = []f32{}
	m.depth_attn_block_count = 0
	m.depth_attn_rows = rows
	m.depth_attn_dim = dim
	m.depth_attn_streams = use_streams
	m.depth_attn_step_key++
}

fn (m &Qwen4ExpModel) is_dense_arch_model() bool {
	return m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
}

// depth_attn_observe computes Block AttnRes depth-attention weights over the live
// per-layer hidden states (depth logits = depth-normalized dot product with the
// current layer hidden) via block_attnres_weights and blends the hidden state
// with the resulting convex combination. Config-gated by ESV_DEPTH_ATTNRES.
// Rows are observed in fixed row tiles so prefill (rows > 16) runs the same
// architecture as decode instead of silently returning an unapplied observation.
fn (mut m Qwen4ExpModel) depth_attn_observe(layer_idx int) !DepthAttnStats {
	mut st := DepthAttnStats{ layer_idx: layer_idx }
	if !m.depth_attn_enabled {
		return st
	}
	rows := m.depth_attn_rows
	dim := m.depth_attn_dim
	if rows <= 0 || dim <= 0 {
		return st
	}
	if !m.depth_attn_streams && m.act.hidden == unsafe { nil } {
		return st
	}
	block_elems := rows * dim
	if m.depth_attn_blocks.len % block_elems != 0 {
		return error('depth-attn block history ${m.depth_attn_blocks.len} is not a multiple of block size ${block_elems} at layer ${layer_idx}')
	}
	prev_count := m.depth_attn_blocks.len / block_elems
	tile_rows := 16
	mut host := []f32{len: block_elems}
	mut fmax_elems := tile_rows * dim
	if block_elems < fmax_elems {
		fmax_elems = block_elems
	}
	mut tile := []f32{len: fmax_elems}
	mut htile := []u16{len: fmax_elems}
	mut r0 := 0
	for r0 < rows {
		cr := if rows - r0 < tile_rows { rows - r0 } else { tile_rows }
		ce := cr * dim
		if m.depth_attn_streams {
			src := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(r0 * dim) * 4) }
			rc := m.streams.dma_d2h_sync(tile.data, src, u64(ce) * 4)
			if rc != 0 {
				return error('depth-attn streams D2H failed at layer ${layer_idx}: rc=${rc}')
			}
		} else {
			src := unsafe { voidptr(u64(m.act.hidden) + u64(r0 * dim) * 2) }
			rc := m.streams.dma_d2h_sync(htile.data, src, u64(ce) * 2)
			if rc != 0 {
				return error('depth-attn hidden D2H failed at layer ${layer_idx}: rc=${rc}')
			}
			for i in 0 .. ce {
				tile[i] = f16_bits_to_f32(htile[i])
			}
		}
		for i in 0 .. ce {
			v := tile[i]
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('depth-attn observed non-finite hidden at layer ${layer_idx}')
			}
			host[r0 * dim + i] = v
		}
		r0 += cr
	}
	mut logits := []f32{len: prev_count + 1}
	inv_scale := f32(1.0 / math.sqrt(f64(dim)))
	for b in 0 .. prev_count {
		boff := b * block_elems
		mut s := f64(0.0)
		for r in 0 .. rows {
			mut rd := f64(0.0)
			for d in 0 .. dim {
				idx := r * dim + d
				rd += f64(host[idx]) * f64(m.depth_attn_blocks[boff + idx])
			}
			s += rd
		}
		logits[b] = f32((s / f64(rows)) * f64(inv_scale))
	}
	mut self_s := f64(0.0)
	for v in host {
		self_s += f64(v) * f64(v)
	}
	logits[prev_count] = f32((self_s / f64(rows)) * f64(inv_scale))
	weights := block_attnres_weights(logits, m.depth_attn_temp)!
	for v in host {
		m.depth_attn_blocks << v
	}
	total_blocks := prev_count + 1
	m.depth_attn_block_count = total_blocks
	mut rw := 0
	for rw < rows {
		cr := if rows - rw < tile_rows { rows - rw } else { tile_rows }
		ce := cr * dim
		for i in 0 .. ce {
			mut acc := f64(0.0)
			for b in 0 .. total_blocks {
				w := f64(weights[b])
				acc += w * f64(m.depth_attn_blocks[b * block_elems + rw * dim + i])
			}
			v := f32(acc)
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('depth-attn blended non-finite hidden at layer ${layer_idx}')
			}
			tile[i] = v
		}
		if m.depth_attn_streams {
			dst := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(rw * dim) * 4) }
			rc := m.streams.dma_h2d_sync(dst, tile.data, u64(ce) * 4)
			if rc != 0 {
				return error('depth-attn streams H2D failed at layer ${layer_idx}: rc=${rc}')
			}
		} else {
			for i in 0 .. ce {
				htile[i] = f32_to_f16_bits(tile[i])
			}
			dst := unsafe { voidptr(u64(m.act.hidden) + u64(rw * dim) * 2) }
			rc := m.streams.dma_h2d_sync(dst, htile.data, u64(ce) * 2)
			if rc != 0 {
				return error('depth-attn hidden H2D failed at layer ${layer_idx}: rc=${rc}')
			}
		}
		rw += cr
	}
	st.applied = true
	st.block_count = total_blocks
	st.weights = weights.clone()
	return st
}
