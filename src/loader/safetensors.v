module loader

import encoding.binary
import json2
import os

pub struct TensorMeta {
pub:
	name   string
	dtype  string
	shape  []i64
	offset u64
	length u64
}

pub struct SafetensorsFile {
pub:
	path        string
	header_size u64
	data_offset u64
	tensors     map[string]TensorMeta
}

pub struct TensorLoc {
pub:
	shard_idx   int
	shard_path  string
	data_offset u64
	meta        TensorMeta
}

pub enum QuantFormat {
	fp16
	bf16
	fp8_e4m3
	exl3
	nvfp4
}

pub struct QuantTensorDesc {
pub:
	base_name       string
	fmt             QuantFormat
	weight          TensorLoc
	scales          ?TensorLoc
	suh             ?TensorLoc
	svh             ?TensorLoc
	global_scale    f32 = 1.0
	bits_per_weight int = 16
	codebook_id     int
}

pub struct ModelConfig {

pub mut:
	arch                             string
	model_type                       string
	num_hidden_layers                int
	num_attention_heads              int
	num_key_value_heads              int
	head_dim                         int
	rotary_dim                       int
	hidden_size                      int
	intermediate_size                int
	moe_intermediate_size            int
	shared_expert_intermediate_size  int
	num_experts                      int
	num_experts_per_tok              int
	full_attention_interval          int = 4
	linear_num_key_heads             int
	linear_num_value_heads           int
	linear_key_head_dim              int
	linear_value_head_dim            int
	linear_conv_kernel_dim           int = 4
	vocab_size                       int
	max_position_embeddings          int
	original_max_position_embeddings int
	rms_norm_eps                     f32    = 1e-6
	rope_theta                       f32    = 1000000.0
	rope_factor                      f32    = 1.0
	partial_rotary_factor            f32    = 1.0
	hc_count                         int    = 4
	hc_lowrank                       int    = 320
	output_gate_type                 string = 'silu'
	indexer_n_heads                  int
	indexer_kv_heads                 int = 1
	indexer_head_dim                 int
	indexer_budget                   int
	indexer_compress_ratio           int = 4
	ple_layer_ids                    []int
	ple_embed_dim                    int
	ple_conv_kernel_size             int = 4
	ngram_size                       int = 3
	heads_per_ngram                  int = 8
	eos_token_id                     int = 248044
	image_token_id                   int = 248056
	mtp_num_hidden_layers            int
	mtp_use_dedicated_embeddings     bool
	layer_types                      []string
}

// kv_layer_count is the single source of truth for how many model layers own a
// paged-KV partition: full-attention layers (mirroring build_qwen4_exp's layer-kind
// partition exactly), floored at 1, plus the MTP layer when the model carries one.
// Both the loader's arena reservations and the runtime's per-layer KV/SealKV strides
// divide by this so the two can never drift apart.
pub fn (c &ModelConfig) kv_layer_count() int {
	n_layers := if c.num_hidden_layers > 0 { c.num_hidden_layers } else { 48 }
	interval := if c.full_attention_interval > 0 { c.full_attention_interval } else { 4 }
	is_dense := c.linear_num_value_heads == 0 && c.model_type in ['qwen3', 'qwen2', 'llama']
	mut n := 0
	for i := 0; i < n_layers; i++ {
		mut is_full := is_dense || ((i + 1) % interval == 0)
		if !is_dense && i < c.layer_types.len {
			is_full = c.layer_types[i] == 'full_attention'
		}
		if is_full {
			n++
		}
	}
	if n == 0 {
		n = 1
	}
	if !is_dense && c.mtp_num_hidden_layers > 0 {
		n += c.mtp_num_hidden_layers
	}
	return n
}

// gdn_layer_count is the single source of truth for how many model layers own a
// GDN state partition: every non-full-attention layer, i.e. the exact complement
// of kv_layer_count()'s full set (mirrors build_qwen4_exp's layer-kind partition).
// Loader arena reservations and runtime per-layer state strides divide by this
// so the two can never drift apart (Phase-1 item 4, GDN ABI v2).
pub fn (c &ModelConfig) gdn_layer_count() int {
	n_layers := if c.num_hidden_layers > 0 { c.num_hidden_layers } else { 48 }
	interval := if c.full_attention_interval > 0 { c.full_attention_interval } else { 4 }
	is_dense := c.linear_num_value_heads == 0 && c.model_type in ['qwen3', 'qwen2', 'llama']
	mut n := 0
	for i := 0; i < n_layers; i++ {
		mut is_full := is_dense || ((i + 1) % interval == 0)
		if !is_dense && i < c.layer_types.len {
			is_full = c.layer_types[i] == 'full_attention'
		}
		if !is_full {
			n++
		}
	}
	return n
}

// gdn_state_strides returns the per-(layer, slot) byte stride of the two GDN
// state planes: conv state is fp16 [conv_channels, K] with
// conv_channels = 2*k_heads*k_dim + v_heads*v_dim (q|k|v projection rows in
// sequence, exllamav3 qwen3_next.py note), ssm state is fp32
// [v_heads, k_dim, v_dim]. Region layout (base and stage copies identical):
// plane of num_gdn_layers*slots strides, layer-major then slot-major,
// conv plane followed by ssm plane. es_gdn_step_v2's kernel derives
// (layer_idx, slot) addresses from its scalar geometry args with these same
// formulas; the loader reserves exactly 2 * layers * slots * (conv + ssm).
pub fn (c &ModelConfig) gdn_state_strides() (u64, u64) {
	lkh := if c.linear_num_key_heads > 0 { c.linear_num_key_heads } else { 16 }
	lvh := if c.linear_num_value_heads > 0 { c.linear_num_value_heads } else { 48 }
	hkd := if c.linear_key_head_dim > 0 { c.linear_key_head_dim } else { 128 }
	hvd := if c.linear_value_head_dim > 0 { c.linear_value_head_dim } else { 128 }
	k := if c.linear_conv_kernel_dim > 0 { c.linear_conv_kernel_dim } else { 4 }
	ch := u64(2 * lkh * hkd + lvh * hvd)
	conv_stride := ch * u64(k) * 2
	ssm_stride := u64(lvh) * u64(hkd) * u64(hvd) * 4
	return conv_stride, ssm_stride
}

pub struct PleShardLoc {
pub:
	name      string
	offset    u64
	length    u64
	num_rows  i64
	row_words int
}

pub struct ModelManifest {
pub:
	dir         string
	cfg         ModelConfig
	shards      []SafetensorsFile
	total_bytes u64
	ple_path    string
}

pub struct PleTable {
pub:
	file_path     string
	data_offset   u64
	hot_rows_cap  int
	markov_active bool
pub mut:
	file_open         bool
	fd                os.File
	hot_cache         map[u32][]u8
	hot_freq          map[u32]u32
	hot_tick          map[u32]u64
	vram_hot_ptrs     map[u32]voidptr
	tick              u64
	markov_counts     map[u32]map[u32]u32
	markov_top        map[u32][]u32
	hot_hits          u64
	vram_hits         u64
	disk_reads        u64
	evictions         u64
	prefetched        u64
	ple_prefix        string
	metadata_loaded   bool
	ngram_size        int = 3
	heads_per_ngram   int = 8
	num_heads         int = 16
	head_dim          int = 160
	eos_token_id      i64 = 248044
	row_words         int = 31
	row_bytes         int = 62
	trellis_k         int = 3
	rows_per_shard    i64
	total_rows        i64
	shards            []PleShardLoc
	head_vocab_sizes  []i64
	head_offsets      []i64
	layer_multipliers []i64
	head_bias_f16     []u16
}

pub fn open_safetensors_header(path string) !SafetensorsFile {
	mut f := os.open(path)!
	defer {
		f.close()
	}
	mut hdr_len_buf := []u8{len: 8}
	n := f.read(mut hdr_len_buf)!
	if n < 8 {
		return error('truncated safetensors header: ${path}')
	}
	hdr_len := binary.little_endian_u64(hdr_len_buf)
	if hdr_len == 0 || hdr_len > 128 * 1024 * 1024 {
		return error('invalid safetensors header length ${hdr_len}: ${path}')
	}
	mut json_buf := []u8{len: int(hdr_len)}
	read_n := f.read(mut json_buf)!
	if read_n < int(hdr_len) {
		return error('incomplete safetensors header json: ${path}')
	}
	raw := json2.decode[json2.Any](json_buf.bytestr())!
	obj := raw.as_map()
	mut tensors := map[string]TensorMeta{}
	for k, v in obj {
		if k == '__metadata__' {
			continue
		}
		tm := v.as_map()
		dtype := tm['dtype'] or { json2.Any('') }.str()
		shape_arr := tm['shape'] or { json2.Any([]json2.Any{}) }.as_array()
		mut shape := []i64{cap: shape_arr.len}
		for s in shape_arr {
			shape << s.i64()
		}
		offs := tm['data_offsets'] or { json2.Any([]json2.Any{}) }.as_array()
		if offs.len < 2 {
			continue
		}
		start := offs[0].u64()
		end := offs[1].u64()
		tensors[k] = TensorMeta{
			name:   k
			dtype:  dtype
			shape:  shape
			offset: start
			length: if end >= start { end - start } else { 0 }
		}
	}
	return SafetensorsFile{
		path:        path
		header_size: hdr_len
		data_offset: 8 + hdr_len
		tensors:     tensors
	}
}

pub fn load_model_config(dir string) !ModelConfig {
	cfg_path := os.join_path(dir, 'config.json')
	txt := os.read_file(cfg_path)!
	root := json2.decode[json2.Any](txt)!.as_map()
	archs := root['architectures'] or { json2.Any([]json2.Any{}) }.as_array()
	arch := if archs.len > 0 { archs[0].str() } else { 'unknown' }
	model_type := root['model_type'] or { json2.Any('unknown') }.str()
	tc := if 'text_config' in root {
		root['text_config'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	rp := if 'rope_parameters' in tc {
		tc['rope_parameters'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	head_dim := (tc['head_dim'] or { json2.Any(0) }).int()
	partial_rot := if 'partial_rotary_factor' in tc {
		tc['partial_rotary_factor'] or { json2.Any(1.0) }.f32()
	} else if 'partial_rotary_factor' in rp {
		rp['partial_rotary_factor'] or { json2.Any(1.0) }.f32()
	} else {
		f32(1.0)
	}
	rot_dim := if head_dim > 0 {
		int(f32(head_dim) * partial_rot)
	} else {
		0
	}
	rms_eps := (tc['rms_norm_eps'] or { json2.Any(1e-6) }).f32()
	rope_theta := if 'rope_theta' in tc {
		tc['rope_theta'] or { json2.Any(1000000.0) }.f32()
	} else if 'rope_theta' in rp {
		rp['rope_theta'] or { json2.Any(1000000.0) }.f32()
	} else {
		f32(1000000.0)
	}
	rope_factor := if 'factor' in rp {
		rp['factor'] or { json2.Any(1.0) }.f32()
	} else if 'rope_factor' in tc {
		tc['rope_factor'] or { json2.Any(1.0) }.f32()
	} else {
		f32(1.0)
	}
	orig_max_pos := if 'original_max_position_embeddings' in rp {
		rp['original_max_position_embeddings'] or { json2.Any(0) }.int()
	} else {
		(tc['original_max_position_embeddings'] or { json2.Any(0) }).int()
	}
	fai := (tc['full_attention_interval'] or { json2.Any(4) }).int()
	hc_count := (tc['hc_count'] or { json2.Any(4) }).int()
	hc_lowrank := (tc['hc_lowrank'] or { json2.Any(320) }).int()
	idx_kv := (tc['indexer_kv_heads'] or { json2.Any(1) }).int()
	idx_cr := (tc['indexer_compress_ratio'] or { json2.Any(4) }).int()
	ple_conv := (tc['ple_conv_kernel_size'] or { json2.Any(4) }).int()
	ngram_sz := (tc['ngram_size'] or { json2.Any(3) }).int()
	heads_pg := (tc['heads_per_ngram'] or { json2.Any(8) }).int()
	l_conv := (tc['linear_conv_kernel_dim'] or { json2.Any(4) }).int()
	mut ple_ids := []int{}
	if 'ple_layer_ids' in tc {
		arr := tc['ple_layer_ids'] or { json2.Any([]json2.Any{}) }.as_array()
		for item in arr {
			ple_ids << item.int()
		}
	}
	mut layer_types := []string{}
	if 'layer_types' in tc {
		arr := tc['layer_types'] or { json2.Any([]json2.Any{}) }.as_array()
		for item in arr {
			layer_types << item.str()
		}
	}
	mut eos_id := 248044
	if 'eos_token_id' in tc {
		ev := tc['eos_token_id'] or { json2.Any(248044) }
		arr := ev.as_array()
		if arr.len > 0 {
			eos_id = arr[0].int()
		} else {
			v := ev.int()
			if v > 0 {
				eos_id = v
			}
		}
	}
	img_tok := if 'image_token_id' in root {
		(root['image_token_id'] or { json2.Any(248056) }).int()
	} else {
		(tc['image_token_id'] or { json2.Any(248056) }).int()
	}
	hidden_sz := (tc['hidden_size'] or { json2.Any(0) }).int()
	ple_edim := (tc['ple_embed_dim'] or { json2.Any(hidden_sz) }).int()
	gate_type := if 'output_gate_type' in tc {
		tc['output_gate_type'] or { json2.Any('silu') }.str()
	} else {
		'silu'
	}
	return ModelConfig{
		arch:                             arch
		model_type:                       model_type
		num_hidden_layers:                (tc['num_hidden_layers'] or { json2.Any(0) }).int()
		num_attention_heads:              (tc['num_attention_heads'] or { json2.Any(0) }).int()
		num_key_value_heads:              (tc['num_key_value_heads'] or { json2.Any(0) }).int()
		head_dim:                         head_dim
		rotary_dim:                       if rot_dim > 0 { rot_dim } else { head_dim }
		hidden_size:                      hidden_sz
		intermediate_size:                (tc['intermediate_size'] or { json2.Any(0) }).int()
		moe_intermediate_size:            (tc['moe_intermediate_size'] or { json2.Any(0) }).int()
		shared_expert_intermediate_size:  (tc['shared_expert_intermediate_size'] or { json2.Any(0) }).int()
		num_experts:                      (tc['num_experts'] or { json2.Any(0) }).int()
		num_experts_per_tok:              (tc['num_experts_per_tok'] or { json2.Any(0) }).int()
		full_attention_interval:          if fai > 0 { fai } else { 4 }
		linear_num_key_heads:             (tc['linear_num_key_heads'] or { json2.Any(0) }).int()
		linear_num_value_heads:           (tc['linear_num_value_heads'] or { json2.Any(0) }).int()
		linear_key_head_dim:              (tc['linear_key_head_dim'] or { json2.Any(0) }).int()
		linear_value_head_dim:            (tc['linear_value_head_dim'] or { json2.Any(0) }).int()
		linear_conv_kernel_dim:           if l_conv > 0 { l_conv } else { 4 }
		vocab_size:                       (tc['vocab_size'] or { json2.Any(0) }).int()
		max_position_embeddings:          (tc['max_position_embeddings'] or { json2.Any(0) }).int()
		original_max_position_embeddings: orig_max_pos
		rms_norm_eps:                     if rms_eps > 0 { rms_eps } else { f32(1e-6) }
		rope_theta:                       if rope_theta > 1.0 { rope_theta } else { f32(1000000.0) }
		rope_factor:                      if rope_factor > 0.0 { rope_factor } else { f32(1.0) }
		partial_rotary_factor:            if partial_rot > 0.0 { partial_rot } else { f32(1.0) }
		hc_count:                         if hc_count > 0 { hc_count } else { 4 }
		hc_lowrank:                       if hc_lowrank > 0 { hc_lowrank } else { 320 }
		output_gate_type:                 gate_type
		indexer_n_heads:                  (tc['indexer_n_heads'] or { json2.Any(0) }).int()
		indexer_kv_heads:                 if idx_kv > 0 { idx_kv } else { 1 }
		indexer_head_dim:                 (tc['indexer_head_dim'] or { json2.Any(0) }).int()
		indexer_budget:                   (tc['indexer_budget'] or { json2.Any(0) }).int()
		indexer_compress_ratio:           if idx_cr > 0 { idx_cr } else { 4 }
		ple_layer_ids:                    ple_ids
		ple_embed_dim:                    if ple_edim > 0 { ple_edim } else { hidden_sz }
		ple_conv_kernel_size:             if ple_conv > 0 { ple_conv } else { 4 }
		ngram_size:                       if ngram_sz > 0 { ngram_sz } else { 3 }
		heads_per_ngram:                  if heads_pg > 0 { heads_pg } else { 8 }
		eos_token_id:                     eos_id
		image_token_id:                   img_tok
		mtp_num_hidden_layers:            (tc['mtp_num_hidden_layers'] or { json2.Any(0) }).int()
		mtp_use_dedicated_embeddings:     (tc['mtp_use_dedicated_embeddings'] or { json2.Any(false) }).bool()
		layer_types:                      layer_types
	}
}

// Text-set gate for embedding_gemma2 (R-1): the shard carries 963 audio/vision
// tensors beside the 413 language_model.* weights (S0 census,
// research/GEMMA-R4-ONBOARDING-20261208.md §addendum). Header-level structural
// check ONLY — count, dtype purity, and the critical shapes (pooler 768x512,
// PLE global projector 12288x512, embed table 262144x512). Any defect refuses
// the manifest outright instead of serving a broken embedding model.
fn eg2_check_text_set(shards []SafetensorsFile) !void {
	mut n_text := 0
	mut n_bad_dtype := 0
	mut have_proj := false
	mut have_ple := false
	mut have_emb := false
	for s in shards {
		for tn, t in s.tensors {
			if !t.name.starts_with('language_model.') {
				continue
			}
			n_text += 1
			if t.dtype != 'BF16' {
				n_bad_dtype += 1
			}
			if t.name == 'language_model.embedding_projection.weight' {
				have_proj = t.shape.len == 2 && t.shape[0] == 768 && t.shape[1] == 512
			} else if t.name == 'language_model.ple.per_layer_emb.global_projector.weight' {
				have_ple = t.shape.len == 2 && t.shape[0] == 12288 && t.shape[1] == 512
			} else if t.name == 'language_model.model.embed_tokens.weight' {
				have_emb = t.shape.len == 2 && t.shape[0] == 262_144 && t.shape[1] == 512
			}
		}
	}
	if n_text != 413 {
		return error('embedding_gemma2 text set has ${n_text}/413 language_model.* tensors in ${dir_ls_hint(shards)}')
	}
	if n_bad_dtype > 0 {
		return error('embedding_gemma2 text set: ${n_bad_dtype} tensors not BF16 (fp16 NaN-poisons this model)')
	}
	if !have_proj {
		return error('embedding_gemma2: embedding_projection.weight missing or not 768x512')
	}
	if !have_ple {
		return error('embedding_gemma2: ple.per_layer_emb.global_projector.weight missing or not 12288x512')
	}
	if !have_emb {
		return error('embedding_gemma2: model.embed_tokens.weight missing or not 262144x512')
	}
}

fn dir_ls_hint(shards []SafetensorsFile) string {
	if shards.len > 0 {
		return shards[0].path
	}
	return '<no shards>'
}

pub fn load_model_manifest(dir string) !ModelManifest {
	mut cfg := load_model_config(dir)!
	// EmbeddingGemma-2 overlay (R-1): load_model_config's Qwen-derived defaults
	// pick the wrong layer polarity for EG2 (layer%4==0 == full vs EG2's
	// 5-sliding:1-full cycle) and never read intermediate_size; the generic
	// loader also miscounts KV layers for EG2 (gdn_layer_count treats every
	// non-indexed layer as linear/GDN and yields 0 -> no KV buffers at all,
	// while EG2 needs 24 KV-capable layers, 4 of them windowed-full). Fixup
	// keyed on model_type; per-layer heterogeneous head geometry stays in
	// src/model/embedding_gemma2.v (eg2_head_dim/eg2_num_kv_heads/
	// eg2_rope_theta_for), NOT on cfg.
	if cfg.model_type == 'embedding_gemma2' {
		cfg.arch = 'EmbeddingGemma2Model'
		cfg.num_hidden_layers = 24
		cfg.num_attention_heads = 4
		cfg.num_key_value_heads = 2 // NORMAL layers; MQA slots override via eg2_num_kv_heads
		cfg.head_dim = 256 // NORMAL layers; MQA slots override via eg2_head_dim
		cfg.rotary_dim = 256
		cfg.hidden_size = 512
		if cfg.intermediate_size <= 0 {
			cfg.intermediate_size = 2048
		}
		cfg.full_attention_interval = 5
		cfg.vocab_size = 262_144
		cfg.max_position_embeddings = 262_144
		cfg.original_max_position_embeddings = 262_144
		cfg.rms_norm_eps = f32(1e-6)
		cfg.rope_theta = f32(1e6) // full-layer theta; sliding layers use eg2_rope_theta_for
		cfg.rope_factor = f32(1.0)
		cfg.partial_rotary_factor = f32(0.5)
		cfg.hc_count = 0
		cfg.hc_lowrank = 0
		cfg.output_gate_type = 'gelu_new'
		cfg.ple_layer_ids = []
		cfg.ple_embed_dim = 512
		cfg.eos_token_id = 1 // EG2 tokenizer <eos> id (generic default is a Qwen id)
		cfg.mtp_num_hidden_layers = 0
		cfg.mtp_use_dedicated_embeddings = false
		mut lt := []string{cap: 24}
		for l := 0; l < 24; l++ {
			lt << if (l + 1) % 5 == 0 { 'full_attention' } else { 'sliding_attention' }
		}
		cfg.layer_types = lt
	}
	entries := os.ls(dir)!
	mut names := []string{}
	for e in entries {
		if e.ends_with('.safetensors') {
			names << e
		}
	}
	// Single-shard narrowing for embedding_gemma2: only model.safetensors feeds
	// the text encoder; stray shards (index files never qualify, but a copied
	// ngram_embedding sidecar could) are dropped from the manifest entirely.
	if cfg.model_type == 'embedding_gemma2' && 'model.safetensors' in names {
		names = ['model.safetensors']
	}
	names.sort()
	mut shards := []SafetensorsFile{cap: names.len}
	mut total_bytes := u64(0)
	mut ple_path := ''
	for name in names {
		full := os.join_path(dir, name)
		st := open_safetensors_header(full)!
		total_bytes += os.file_size(full)
		if name == 'ngram_embedding.safetensors' {
			ple_path = full
		}
		shards << st
	}
	if cfg.model_type == 'embedding_gemma2' {
		eg2_check_text_set(shards)!
	}
	return ModelManifest{
		dir:         dir
		cfg:         cfg
		shards:      shards
		total_bytes: total_bytes
		ple_path:    ple_path
	}
}

pub fn (m &ModelManifest) build_tensor_index() map[string]TensorLoc {
	mut idx := map[string]TensorLoc{}
	for si, s in m.shards {
		for name, meta in s.tensors {
			idx[name] = TensorLoc{
				shard_idx:   si
				shard_path:  s.path
				data_offset: s.data_offset
				meta:        meta
			}
		}
	}
	return idx
}

pub fn (m &ModelManifest) find_tensor(name string) ?TensorLoc {
	for si, s in m.shards {
		if meta := s.tensors[name] {
			return TensorLoc{
				shard_idx:   si
				shard_path:  s.path
				data_offset: s.data_offset
				meta:        meta
			}
		}
	}
	return none
}

pub fn (m &ModelManifest) find_tensors_prefix(prefix string) []TensorLoc {
	mut out := []TensorLoc{}
	for si, s in m.shards {
		for name, meta in s.tensors {
			if name.starts_with(prefix) {
				out << TensorLoc{
					shard_idx:   si
					shard_path:  s.path
					data_offset: s.data_offset
					meta:        meta
				}
			}
		}
	}
	return out
}

pub fn read_tensor_loc_bytes(loc TensorLoc) ![]u8 {
	if loc.meta.length == 0 {
		return []u8{}
	}
	mut f := os.open(loc.shard_path)!
	defer {
		f.close()
	}
	buf := f.read_bytes_at(int(loc.meta.length), loc.data_offset + loc.meta.offset)
	if u64(buf.len) < loc.meta.length {
		return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${loc.meta.length}')
	}
	return buf
}

pub fn (m &ModelManifest) read_tensor_bytes(name string) ![]u8 {
	loc := m.find_tensor(name) or { return error('tensor not found: ${name}') }
	return read_tensor_loc_bytes(loc)
}

pub fn (m &ModelManifest) resolve_quant_tensor(base_name string) ?QuantTensorDesc {
	// 1. Check EXL3 trellis naming (.trellis / .q_weight + .scales / .suh / .svh)
	if w := m.find_tensor('${base_name}.trellis') {
		raw_b := if w.meta.shape.len >= 3 { int(w.meta.shape[2]) } else { 64 }
		bpw := if raw_b > 16 && raw_b % 16 == 0 { raw_b / 16 } else { raw_b }
		cb_id := if _ := m.find_tensor('${base_name}.mul1') {
			2
		} else if _ := m.find_tensor('${base_name}.mcg') {
			1
		} else {
			0
		}
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .exl3
			weight:          w
			scales:          m.find_tensor('${base_name}.scales')
			suh:             m.find_tensor('${base_name}.suh')
			svh:             m.find_tensor('${base_name}.svh')
			bits_per_weight: if bpw > 0 && bpw <= 16 { bpw } else { 4 }
			codebook_id:     cb_id
		}
	}
	if w := m.find_tensor('${base_name}.q_weight') {
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .exl3
			weight:          w
			scales:          m.find_tensor('${base_name}.scales')
			suh:             m.find_tensor('${base_name}.suh')
			svh:             m.find_tensor('${base_name}.svh')
			bits_per_weight: 4
			codebook_id:     1
		}
	}
	// 2. Check NVFP4 naming (.weight_packed + .weight_scale + optional .weight_global_scale)
	if w := m.find_tensor('${base_name}.weight_packed') {
		mut g_scale := f32(1.0)
		if gs_loc := m.find_tensor('${base_name}.weight_global_scale') {
			if raw := read_tensor_loc_bytes(gs_loc) {
				if raw.len >= 4 {
					bits := binary.little_endian_u32(raw[..4])
					g_scale = *unsafe { &f32(&bits) }
				}
			}
		}
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .nvfp4
			weight:          w
			scales:          m.find_tensor('${base_name}.weight_scale')
			global_scale:    g_scale
			bits_per_weight: 4
		}
	}
	// 3. Check standard unquantized or FP8 weight
	if w := m.find_tensor('${base_name}.weight') {
		fmt := match w.meta.dtype {
			'BF16' { QuantFormat.bf16 }
			'F8_E4M3' { QuantFormat.fp8_e4m3 }
			else { QuantFormat.fp16 }
		}
		return QuantTensorDesc{
			base_name: base_name
			fmt:       fmt
			weight:    w
			scales:    m.find_tensor('${base_name}.weight_scale_inv')
		}
	}
	// 4. Direct raw tensor name (e.g. linear_attn.A_log, linear_attn.dt_bias)
	if w := m.find_tensor(base_name) {
		fmt := match w.meta.dtype {
			'BF16' { QuantFormat.bf16 }
			'F8_E4M3' { QuantFormat.fp8_e4m3 }
			else { QuantFormat.fp16 }
		}
		return QuantTensorDesc{
			base_name: base_name
			fmt:       fmt
			weight:    w
		}
	}
	return none
}

pub fn new_ple_table(file_path string, data_offset u64, hot_rows_cap int, markov_active bool) PleTable {
	mut f := os.open(file_path) or { os.File{} }
	return PleTable{
		file_path:     file_path
		data_offset:   data_offset
		hot_rows_cap:  hot_rows_cap
		markov_active: markov_active
		file_open:     os.is_file(file_path)
		fd:            f
		hot_cache:     map[u32][]u8{}
		hot_freq:      map[u32]u32{}
		hot_tick:      map[u32]u64{}
		vram_hot_ptrs: map[u32]voidptr{}
		markov_counts: map[u32]map[u32]u32{}
		markov_top:    map[u32][]u32{}
	}
}

pub fn (mut p PleTable) close() {
	if p.file_open {
		p.fd.close()
		p.file_open = false
	}
}

struct MarkovPair {
	cnt u32
	tok u32
}

pub fn (mut p PleTable) update_markov(prev_tok u32, next_tok u32) {
	if !p.markov_active {
		return
	}
	mut cmap := if prev_tok in p.markov_counts {
		unsafe { p.markov_counts[prev_tok].clone() }
	} else {
		map[u32]u32{}
	}
	cmap[next_tok] = (cmap[next_tok] or { u32(0) }) + 1
	p.markov_counts[prev_tok] = cmap.clone()

	// Recompute top-4 highest-frequency successors
	mut pairs := []MarkovPair{cap: cmap.len}
	for tok, cnt in cmap {
		pairs << MarkovPair{
			cnt: cnt
			tok: tok
		}
	}
	pairs.sort_with_compare(fn (a &MarkovPair, b &MarkovPair) int {
		if a.cnt > b.cnt {
			return -1
		}
		if a.cnt < b.cnt {
			return 1
		}
		if a.tok < b.tok {
			return -1
		}
		if a.tok > b.tok {
			return 1
		}
		return 0
	})
	limit := if pairs.len < 4 { pairs.len } else { 4 }
	mut top := []u32{cap: limit}
	for i := 0; i < limit; i++ {
		top << pairs[i].tok
	}
	p.markov_top[prev_tok] = top
}

pub fn (p &PleTable) predict_top4(prev_tok u32) []u32 {
	return p.markov_top[prev_tok] or { []u32{} }
}

pub fn (mut p PleTable) is_vram_hot(tok_id u32) bool {
	return tok_id in p.vram_hot_ptrs
}

pub fn (mut p PleTable) promote_to_vram_hot(tok_id u32, dev_ptr voidptr) {
	if dev_ptr != unsafe { nil } {
		p.vram_hot_ptrs[tok_id] = dev_ptr
	}
}

fn (mut p PleTable) evict_lru_one() {
	if p.hot_cache.len == 0 {
		return
	}
	mut victim := u32(0)
	mut min_tick := u64(0xFFFFFFFFFFFFFFFF)
	mut found := false
	for k, _ in p.hot_cache {
		t := p.hot_tick[k] or { u64(0) }
		if !found || t < min_tick {
			min_tick = t
			victim = k
			found = true
		}
	}
	if found {
		p.hot_cache.delete(victim)
		p.hot_tick.delete(victim)
		p.hot_freq.delete(victim)
		p.evictions++
	}
}

pub fn (mut p PleTable) read_row_bytes(rel_offset u64, nbytes int) ![]u8 {
	if !p.file_open {
		p.fd = os.open(p.file_path)!
		p.file_open = true
	}
	buf := p.fd.read_bytes_at(nbytes, p.data_offset + rel_offset)
	if buf.len < nbytes {
		return error('short pread on ${p.file_path}: got ${buf.len}/${nbytes}')
	}
	p.disk_reads++
	return buf
}

pub fn (mut p PleTable) fetch_token_row(tok_id u32, row_bytes int) ![]u8 {
	p.tick++
	if tok_id in p.vram_hot_ptrs {
		p.vram_hits++
	}
	if cached := p.hot_cache[tok_id] {
		p.hot_hits++
		p.hot_freq[tok_id] = (p.hot_freq[tok_id] or { u32(0) }) + 1
		p.hot_tick[tok_id] = p.tick
		return cached
	}
	buf := p.read_row_bytes(u64(tok_id) * u64(row_bytes), row_bytes)!
	if p.hot_rows_cap > 0 {
		for p.hot_cache.len >= p.hot_rows_cap {
			p.evict_lru_one()
		}
		p.hot_cache[tok_id] = buf
		p.hot_freq[tok_id] = 1
		p.hot_tick[tok_id] = p.tick
	}
	return buf
}

pub fn (mut p PleTable) prefetch_next(prev_tok u32, row_bytes int) int {
	if !p.markov_active || !p.file_open || row_bytes <= 0 {
		return 0
	}
	preds := p.predict_top4(prev_tok)
	mut loaded := 0
	for tok in preds {
		if tok in p.hot_cache || tok in p.vram_hot_ptrs {
			continue
		}
		_ = p.fetch_token_row(tok, row_bytes) or { continue }
		p.prefetched++
		loaded++
	}
	return loaded
}

fn read_le_i64_array(raw []u8) []i64 {
	n := raw.len / 8
	mut out := []i64{cap: n}
	for i := 0; i < n; i++ {
		v := binary.little_endian_u64(raw[i * 8..i * 8 + 8])
		out << i64(v)
	}
	return out
}

fn read_le_u16_array(raw []u8) []u16 {
	n := raw.len / 2
	mut out := []u16{cap: n}
	for i := 0; i < n; i++ {
		out << binary.little_endian_u16(raw[i * 2..i * 2 + 2])
	}
	return out
}

fn ple_f16_to_f32(h u16) f32 {
	sign := (u32(h) & 0x8000) << 16
	exp := (u32(h) >> 10) & 0x1F
	mant := u32(h) & 0x3FF
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			mut m := mant
			mut e := u32(127 - 14)
			for (m & 0x400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x3FF
			bits = sign | (e << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = sign | 0x7F800000 | (mant << 13)
	} else {
		bits = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return *unsafe { &f32(&bits) }
}

pub fn (mut p PleTable) load_ple_metadata(manifest &ModelManifest, ngram_size int, heads_per_ngram int, ple_embed_dim int, eos_token_id int) ! {
	if manifest.ple_path.len == 0 {
		return error('no ngram_embedding.safetensors path in manifest')
	}
	mut ple_shard := SafetensorsFile{}
	mut found := false
	for s in manifest.shards {
		if s.path == manifest.ple_path {
			ple_shard = s
			found = true
			break
		}
	}
	if !found {
		return error('ple shard not found in manifest: ${manifest.ple_path}')
	}
	mut prefix := ''
	for k, _ in ple_shard.tensors {
		if k.ends_with('.head_offsets') {
			prefix = k.all_before('.head_offsets')
			break
		}
	}
	if prefix.len == 0 {
		return error('no .head_offsets metadata in ${manifest.ple_path}')
	}
	p.ple_prefix = prefix
	p.ngram_size = if ngram_size > 1 { ngram_size } else { 3 }
	p.heads_per_ngram = if heads_per_ngram > 0 { heads_per_ngram } else { 8 }
	p.num_heads = (p.ngram_size - 1) * p.heads_per_ngram
	p.head_dim = if ple_embed_dim > 0 && p.num_heads > 0 {
		ple_embed_dim / p.num_heads
	} else {
		160
	}
	p.eos_token_id = i64(eos_token_id)

	off_meta := ple_shard.tensors['${prefix}.head_offsets'] or {
		return error('missing ${prefix}.head_offsets')
	}
	sz_meta := ple_shard.tensors['${prefix}.head_vocab_sizes'] or {
		return error('missing ${prefix}.head_vocab_sizes')
	}
	mul_meta := ple_shard.tensors['${prefix}.layer_multipliers'] or {
		return error('missing ${prefix}.layer_multipliers')
	}
	p.head_offsets = read_le_i64_array(p.read_row_bytes(off_meta.offset, int(off_meta.length))!)
	p.head_vocab_sizes = read_le_i64_array(p.read_row_bytes(sz_meta.offset, int(sz_meta.length))!)
	p.layer_multipliers = read_le_i64_array(p.read_row_bytes(mul_meta.offset, int(mul_meta.length))!)
	if bias_meta := ple_shard.tensors['${prefix}.head_bias'] {
		p.head_bias_f16 = read_le_u16_array(p.read_row_bytes(bias_meta.offset, int(bias_meta.length))!)
	}

	mut shards := []PleShardLoc{}
	mut total := i64(0)
	mut idx := 0
	for {
		sname := '${prefix}.shard_${idx}.trellis'
		if tm := ple_shard.tensors[sname] {
			nr := if tm.shape.len >= 1 { tm.shape[0] } else { i64(0) }
			rw := if tm.shape.len >= 2 { int(tm.shape[1]) } else { 31 }
			shards << PleShardLoc{
				name:      sname
				offset:    tm.offset
				length:    tm.length
				num_rows:  nr
				row_words: rw
			}
			total += nr
			idx++
		} else {
			break
		}
	}
	if shards.len == 0 {
		if tm := ple_shard.tensors['${prefix}.trellis'] {
			nr := if tm.shape.len >= 1 { tm.shape[0] } else { i64(0) }
			rw := if tm.shape.len >= 2 { int(tm.shape[1]) } else { 31 }
			shards << PleShardLoc{
				name:      '${prefix}.trellis'
				offset:    tm.offset
				length:    tm.length
				num_rows:  nr
				row_words: rw
			}
			total = nr
		}
	}
	if shards.len == 0 {
		return error('no shard_N.trellis tensors found under ${prefix}')
	}
	p.shards = shards
	p.rows_per_shard = shards[0].num_rows
	p.total_rows = total
	p.row_words = shards[0].row_words
	p.row_bytes = p.row_words * 2
	p.trellis_k = if p.head_dim > 0 { (p.row_words - 1) * 16 / p.head_dim } else { 3 }
	p.metadata_loaded = true
}

pub fn (p &PleTable) shard_row_offset(global_row i64) !(int, i64, u64) {
	if !p.metadata_loaded || p.rows_per_shard <= 0 {
		return error('PLE metadata not loaded')
	}
	if global_row < 0 || global_row >= p.total_rows {
		return error('PLE global row ${global_row} out of range [0..${p.total_rows})')
	}
	s_idx := int(global_row / p.rows_per_shard)
	local := global_row % p.rows_per_shard
	if s_idx < 0 || s_idx >= p.shards.len || local >= p.shards[s_idx].num_rows {
		return error('PLE shard index ${s_idx} / local ${local} out of bounds')
	}
	rel_off := p.shards[s_idx].offset + u64(local) * u64(p.row_bytes)
	return s_idx, local, rel_off
}

pub fn (mut p PleTable) fetch_shard_row(global_row i64) ![]u8 {
	p.tick++
	key := u32(global_row)
	if key in p.vram_hot_ptrs {
		p.vram_hits++
	}
	if cached := p.hot_cache[key] {
		p.hot_hits++
		p.hot_freq[key] = (p.hot_freq[key] or { u32(0) }) + 1
		p.hot_tick[key] = p.tick
		return cached
	}
	_, _, rel_off := p.shard_row_offset(global_row)!
	buf := p.read_row_bytes(rel_off, p.row_bytes)!
	if p.hot_rows_cap > 0 {
		for p.hot_cache.len >= p.hot_rows_cap {
			p.evict_lru_one()
		}
		p.hot_cache[key] = buf
		p.hot_freq[key] = 1
		p.hot_tick[key] = p.tick
	}
	return buf
}

// Compute (out_len * num_heads) global table row indices for token_history of length (context_len + out_len).
pub fn (p &PleTable) compute_ngram_row_ids(token_history []i64) []i64 {
	ctx := p.ngram_size - 1
	if !p.metadata_loaded || token_history.len <= ctx || p.num_heads <= 0 {
		return []i64{}
	}
	total_len := token_history.len
	out_len := total_len - ctx
	// Precompute previous EOS index strictly before each position.
	mut prev_eos := []i64{len: total_len, init: i64(-1)}
	mut last_eos := i64(-1)
	for pos := 0; pos < total_len; pos++ {
		prev_eos[pos] = last_eos
		if token_history[pos] == p.eos_token_id {
			last_eos = i64(pos)
		}
	}
	mut out := []i64{len: out_len * p.num_heads}
	for t := 0; t < out_len; t++ {
		pos := ctx + t
		pos_in_seg := i64(pos) - (prev_eos[pos] + 1)
		for ngram := 2; ngram <= p.ngram_size; ngram++ {
			lo := (ngram - 2) * p.heads_per_ngram
			hi := lo + p.heads_per_ngram
			mut mixed := token_history[pos] * p.layer_multipliers[0]
			for s := 1; s < ngram; s++ {
				src_tok := if pos_in_seg >= i64(s) && pos >= s {
					token_history[pos - s]
				} else {
					p.eos_token_id
				}
				mixed ^= src_tok * p.layer_multipliers[s]
			}
			for h := lo; h < hi && h < p.head_vocab_sizes.len && h < p.head_offsets.len; h++ {
				sz := p.head_vocab_sizes[h]
				mut rem := if sz > 0 { mixed % sz } else { i64(0) }
				if rem < 0 {
					rem += sz
				}
				out[t * p.num_heads + h] = rem + p.head_offsets[h]
			}
		}
	}
	return out
}

pub fn (p &PleTable) dequant_trellis_row_f32(packed []u8, head_idx int) []f32 {
	dim := p.head_dim
	k_bits := p.trellis_k
	if packed.len < 2 || dim <= 0 || k_bits <= 0 {
		return []f32{len: dim}
	}
	scale_u16 := binary.little_endian_u16(packed[0..2])
	scale := ple_f16_to_f32(scale_u16)
	words := p.row_words - 1
	if words <= 0 || packed.len < (1 + words) * 2 {
		return []f32{len: dim}
	}
	mut stream := []u32{len: words}
	for w := 0; w < words; w++ {
		stream[w] = u32(binary.little_endian_u16(packed[(1 + w) * 2..(2 + w) * 2]))
	}
	sym_mask := u32((1 << k_bits) - 1)
	mut symbols := []u32{len: dim}
	for i := 0; i < dim; i++ {
		bit := i * k_bits
		w_idx := bit >> 4
		w_next := (w_idx + 1) % words
		window := stream[w_idx] | (stream[w_next] << 16)
		symbols[i] = (window >> u32(bit & 15)) & sym_mask
	}
	k_inv := ple_f16_to_f32(0x1eee)
	k_bias := ple_f16_to_f32(0xc931)
	rounds := (15 + k_bits) / k_bits
	mut out := []f32{len: dim}
	bias_base := head_idx * dim
	for i := 0; i < dim; i++ {
		mut st := u32(0)
		for j := 0; j < rounds; j++ {
			src_i := (i - j + dim) % dim
			st |= symbols[src_i] << u32(j * k_bits)
		}
		st &= 0xFFFF
		prod := st * u32(0x83DCD12D)
		bsum := (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
		cb_val := f32(1024 + bsum) * k_inv + k_bias
		mut v := cb_val * scale
		if bias_base + i < p.head_bias_f16.len {
			v += ple_f16_to_f32(p.head_bias_f16[bias_base + i])
		}
		out[i] = v
	}
	return out
}
