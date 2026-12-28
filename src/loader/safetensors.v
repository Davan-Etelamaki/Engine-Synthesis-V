module loader

import encoding.binary
import json2
import math
import os
import substrate
import sync

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

fn C.madvise(addr voidptr, length u64, advice int) int
fn C.posix_fadvise(fd int, offset i64, len i64, advice int) int
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64
fn C.__builtin_prefetch(addr voidptr, rw int, locality int)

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
	metadata    map[string]string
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
	fp32
	fp8_e4m3
	exl3
	nvfp4
	int8_w32
	mxfp4
}

pub struct QuantTensorDesc {
pub:
	base_name        string
	fmt              QuantFormat
	weight           TensorLoc
	scales           ?TensorLoc
	suh              ?TensorLoc
	svh              ?TensorLoc
	global_scale_loc ?TensorLoc
	global_scale     f32 = 1.0
	bits_per_weight  int = 16
	codebook_id      int
	block_scale_rows int
	block_scale_cols int
}

pub fn has_fp8_block_scale_128(q QuantTensorDesc) bool {
	return q.fmt == .fp8_e4m3 && q.block_scale_rows == 128 && q.block_scale_cols == 128
}

// validate_shard_basename rejects path-traversal or nested shard names from
// safetensors index files or directory listings.
pub fn validate_shard_basename(shard string) ! {
	if shard.len == 0 || shard.contains('/') || shard.contains('\\') || shard.contains('..') {
		return error('unsafe shard basename rejected: ${shard}')
	}
}

// trim_mmap_rss_1gib issues madvise(MADV_DONTNEED) in 1 GiB slices to release
// cold page-cache pages from large mmap tables without stalling the VM subsystem.
pub fn trim_mmap_rss_1gib(base voidptr, total_len u64) int {
	if base == unsafe { nil } || total_len == 0 {
		return 0
	}
	slice_bytes := u64(1) << 30
	mut off := u64(0)
	mut slices := 0
	for off < total_len {
		rem := total_len - off
		len := if rem > slice_bytes { slice_bytes } else { rem }
		_ = C.madvise(unsafe { voidptr(u64(base) + off) }, len, C.MADV_DONTNEED)
		off += len
		slices++
	}
	return slices
}

// ple_resident_admit checks whether a large mmap PLE table can safely reside
// in host RAM while preserving at least reserve_headroom_bytes (default 1 GiB).
pub fn ple_resident_admit(ple_bytes u64, avail_ram_bytes u64, reserve_headroom_bytes u64) bool {
	if ple_bytes == 0 {
		return false
	}
	headroom := if reserve_headroom_bytes > 0 {
		reserve_headroom_bytes
	} else {
		ple_min_headroom_bytes
	}
	if avail_ram_bytes <= headroom {
		return false
	}
	return ple_bytes <= (avail_ram_bytes - headroom)
}

pub fn (mut pt PleTable) trim_mmap_rss() int {
	return trim_mmap_rss_1gib(pt.mmap_ptr, pt.mmap_len)
}

pub struct LayerSpec {
pub:
	sublayer_idx     int
	has_gdp          bool
	has_dsa          bool
	has_dense_ffn    bool
	has_moe          bool
	shortcut_moe     bool
	weight_layer_idx int
	container_idx    int
	kv_layer_idx     int = -1
	gdp_layer_idx    int = -1
}

fn validate_hybrid_layer_pattern(pattern string) ! {
	for i := 0; i < pattern.len; i++ {
		ch := pattern[i]
		match ch {
			`M`, `*`, `-`, `E` {}
			else {
				return error('invalid hybrid_layer_pattern char 0x${ch:02x} at index ${i}')
			}
		}
	}
}

pub fn parse_hybrid_layer_pattern(pattern string, shortcut_moe_pos1 bool) ([]LayerSpec, int) {
	mut specs := []LayerSpec{cap: pattern.len}
	mut next_container := 0
	mut last_container := 0
	mut last_container_idx := 0
	mut next_kv := 0
	mut next_gdp := 0
	for i := 0; i < pattern.len; i++ {
		ch := pattern[i]
		match ch {
			`M` {
				w_idx := next_container
				last_container = w_idx
				last_container_idx = i
				next_container++
				specs << LayerSpec{
					sublayer_idx:     i
					has_gdp:          true
					weight_layer_idx: w_idx
					container_idx:    i
					kv_layer_idx:     -1
					gdp_layer_idx:    next_gdp
				}
				next_gdp++
			}
			`*` {
				w_idx := next_container
				last_container = w_idx
				last_container_idx = i
				next_container++
				specs << LayerSpec{
					sublayer_idx:     i
					has_dsa:          true
					weight_layer_idx: w_idx
					container_idx:    i
					kv_layer_idx:     next_kv
					gdp_layer_idx:    -1
				}
				next_kv++
			}
			`-` {
				w_idx := next_container
				last_container = w_idx
				last_container_idx = i
				next_container++
				specs << LayerSpec{
					sublayer_idx:     i
					has_dense_ffn:    true
					weight_layer_idx: w_idx
					container_idx:    i
					kv_layer_idx:     -1
					gdp_layer_idx:    -1
				}
			}
			`E` {
				w_idx := if shortcut_moe_pos1 && i > 0 {
					last_container
				} else {
					idx := next_container
					last_container = idx
					next_container++
					idx
				}
				c_idx := if shortcut_moe_pos1 && i > 0 {
					last_container_idx
				} else {
					last_container_idx = i
					i
				}
				specs << LayerSpec{
					sublayer_idx:     i
					has_moe:          true
					shortcut_moe:     shortcut_moe_pos1
					weight_layer_idx: w_idx
					container_idx:    c_idx
					kv_layer_idx:     -1
					gdp_layer_idx:    -1
				}
			}
			else {
				panic('invalid hybrid_layer_pattern char 0x${ch:02x} at index ${i}')
			}
		}
	}
	if specs.len != pattern.len {
		panic('hybrid_layer_pattern length mismatch: parsed ${specs.len} != ${pattern.len}')
	}
	return specs, next_container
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
	has_mtp                          bool
	layer_types                      []string
	// Mistral 5 / NemoChonk native params.json & hybrid fields
	tied_embeddings               bool
	nope                          bool
	ffn_type                      string
	squared_relu_tanh_clamp_scale f32
	hybrid_layer_pattern          string
	layer_specs                   []LayerSpec
	num_weight_layers             int
	dsa_topk                      int
	dsa_n_heads                   int
	dsa_head_dim                  int
	dsa_norm_eps                  f32
	dsa_sharing                   string
	moe_routed_scale              f32 = 1.0
	moe_num_shared_experts        int
	moe_expert_latent_dim         int
	moe_expert_latent_rms_norm    bool
	moe_shortcut_moe_pos1         bool
	moe_renorm_strategy           string
	moe_use_load_balancing_bias   bool
	gdp_n_qk_heads                int
	gdp_n_v_heads                 int
	gdp_qk_head_dim               int
	gdp_v_head_dim                int
	gdp_conv_kernel_size          int
	gdp_output_gate               string
	gdp_num_householder           int
	wide_residual_num_residuals   int
	wide_residual_max_forget      f32
	mtp_depth                     int
	mtp_norm_strategy             string
	mtp_shortcut_moe              bool
	has_vision_encoder            bool
	vision_hidden_size            int
	vision_intermediate_size      int
	vision_num_hidden_layers      int
	vision_num_attention_heads    int
	vision_patch_size             int
	vision_image_size             int
	vision_spatial_merge_size     int
}

// is_nemochonk reports whether this config describes a NemoChonk / Mistral5 model
// regardless of whether it was loaded from params.json or HuggingFace config.json.
pub fn (c &ModelConfig) is_nemochonk() bool {
	mt := c.model_type.to_lower()
	if mt in ['nemochonk', 'mistral5'] {
		return true
	}
	a := c.arch.to_lower()
	return a in [
		'mistral5forconditionalgeneration',
		'mistral5forcausallm',
		'nemochonkforcausallm',
		'nemochonkforconditionalgeneration',
		'mistral5',
		'nemochonk',
	]
}

// kv_layer_count is the single source of truth for how many model layers own a
// paged-KV partition: full-attention layers (mirroring build_qwen4_exp's layer-kind
// partition exactly), floored at 1, plus the MTP layer when the model carries one.
// Both the loader's arena reservations and the runtime's per-layer KV/SealKV strides
// divide by this so the two can never drift apart.
pub fn (c &ModelConfig) kv_layer_count() int {
	if c.layer_specs.len > 0 {
		mut n := 0
		for sp in c.layer_specs {
			if sp.has_dsa {
				n++
			}
		}
		if n == 0 {
			n = 1
		}
		if c.has_mtp || c.mtp_num_hidden_layers > 0 {
			n += if c.mtp_num_hidden_layers > 0 { c.mtp_num_hidden_layers } else { 1 }
		}
		return n
	}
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
	if c.has_mtp || c.mtp_num_hidden_layers > 0 {
		n += if c.mtp_num_hidden_layers > 0 { c.mtp_num_hidden_layers } else { 1 }
	}
	return n
}

// gdn_layer_count is the single source of truth for how many model layers own a
// GDN state partition: every non-full-attention layer, i.e. the exact complement
// of kv_layer_count()'s full set (mirrors build_qwen4_exp's layer-kind partition).
// Loader arena reservations and runtime per-layer state strides divide by this
// so the two can never drift apart (Phase-1 item 4, GDN ABI v2).
pub fn (c &ModelConfig) gdn_layer_count() int {
	if c.layer_specs.len > 0 {
		mut n := 0
		for sp in c.layer_specs {
			if sp.has_gdp {
				n++
			}
		}
		return n
	}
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
	dir          string
	cfg          ModelConfig
	shards       []SafetensorsFile
	total_bytes  u64
	ple_path     string
	tensor_index map[string]TensorLoc
}

pub struct PleTable {
pub:
	markov_active bool
pub mut:
	hot_rows_cap      int
	file_path         string
	data_offset       u64
	file_open         bool
	fd                os.File
	mmap_ptr          voidptr
	mmap_len          u64
	hot_cache         map[u32][]u8
	hot_freq          map[u32]u32
	hot_tick          map[u32]u64
	hot_ring          []u32
	hot_hand          int
	shard_hot_cache   map[i64][]u8
	shard_hot_freq    map[i64]u32
	shard_hot_tick    map[i64]u64
	shard_hot_ring    []i64
	shard_hot_hand    int
	bf16_hot_cap      int
	bf16_hot_sets     int
	bf16_hot_shift    u32
	bf16_hot_tags     []i64
	bf16_hot_data     []u8
	bf16_hot_next     []u8
	bf16_miss_idxs    []int
	bf16_miss_gids    []i64
	bf16_miss_srcs    []voidptr
	bf16_miss_sets    []int
	bf16_raw_scratch  []u8
	vram_hot_ptrs     map[u32]voidptr
	vram_hot_order    []u32
	vram_hot_mu       &sync.Mutex = sync.new_mutex()
	state_mu          &sync.Mutex = sync.new_mutex()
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
	raw_bf16          bool
	fp32_hot_cache    &substrate.PleHotRowCache = unsafe { nil }
	fp32_hot_mu       &sync.Mutex = sync.new_mutex()
	raw_f16           bool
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
	// FITQ-backed tables keep the decoded f16/bf16 row payload in memory
	// (concatenated shards at fitq_shard_offsets) instead of mmapping a file.
	fitq_backed       bool
	fitq_rows         []u8
	fitq_shard_offsets []u64
}

fn safetensors_dtype_width(dtype string) !u64 {
	return match dtype {
		'F64', 'I64', 'U64' { u64(8) }
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F8_E4M3', 'F8_E4M3FN', 'F8_E5M2', 'I8', 'U8', 'BOOL' { u64(1) }
		else { error('unsupported safetensors dtype: ${dtype}') }
	}
}

pub fn open_safetensors_header(path string) !SafetensorsFile {
	file_size := os.file_size(path)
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
	if hdr_len > ~u64(0) - 8 || 8 + hdr_len > file_size {
		return error('safetensors header exceeds file size (${8 + hdr_len} > ${file_size}): ${path}')
	}
	data_base := 8 + hdr_len
	mut json_buf := []u8{len: int(hdr_len)}
	read_n := f.read(mut json_buf)!
	if read_n < int(hdr_len) {
		return error('incomplete safetensors header json: ${path}')
	}
	raw := json2.decode[json2.Any](json_buf.bytestr())!
	if raw !is map[string]json2.Any {
		return error('safetensors header JSON root must be an object: ${path}')
	}
	obj := raw as map[string]json2.Any
	mut tensors := map[string]TensorMeta{}
	mut metadata := map[string]string{}
	for k, v in obj {
		if k == '__metadata__' {
			if v !is map[string]json2.Any {
				return error('safetensors __metadata__ must be an object: ${path}')
			}
			meta_map := v as map[string]json2.Any
			for mk, mv in meta_map {
				metadata[mk] = mv.str()
			}
			continue
		}
		if v !is map[string]json2.Any {
			return error('safetensors tensor ${k} entry must be an object: ${path}')
		}
		tm := v as map[string]json2.Any
		dtype := (tm['dtype'] or { return error('safetensors tensor ${k} missing dtype: ${path}') }).str()
		if dtype.len == 0 {
			return error('safetensors tensor ${k} has empty dtype: ${path}')
		}
		width := safetensors_dtype_width(dtype)!
		shape_any := tm['shape'] or { return error('safetensors tensor ${k} missing shape: ${path}') }
		if shape_any !is []json2.Any {
			return error('safetensors tensor ${k} shape must be an array: ${path}')
		}
		shape_arr := shape_any as []json2.Any
		mut shape := []i64{cap: shape_arr.len}
		mut elem_count := u64(1)
		for s in shape_arr {
			dim := s.i64()
			if dim < 0 {
				return error('safetensors tensor ${k} has negative shape dim ${dim}: ${path}')
			}
			shape << dim
			du := u64(dim)
			if du == 0 {
				elem_count = 0
			} else if elem_count > 0 {
				if elem_count > ~u64(0) / du {
					return error('safetensors tensor ${k} shape element count overflow: ${path}')
				}
				elem_count *= du
			}
		}
		if elem_count > ~u64(0) / width {
			return error('safetensors tensor ${k} byte size overflow: ${path}')
		}
		expected_bytes := elem_count * width
		offs_any := tm['data_offsets'] or {
			return error('safetensors tensor ${k} missing data_offsets: ${path}')
		}
		if offs_any !is []json2.Any {
			return error('safetensors tensor ${k} data_offsets must be an array: ${path}')
		}
		offs := offs_any as []json2.Any
		if offs.len != 2 {
			return error('safetensors tensor ${k} has invalid data_offsets len ${offs.len}: ${path}')
		}
		start := offs[0].u64()
		end := offs[1].u64()
		if start > end {
			return error('safetensors tensor ${k} has inverted data_offsets [${start}, ${end}]: ${path}')
		}
		if end > file_size - data_base {
			return error('safetensors tensor ${k} data_offsets end ${end} exceeds file payload (${file_size - data_base}): ${path}')
		}
		span := end - start
		if span != expected_bytes {
			return error('safetensors tensor ${k} byte span ${span} != shape*dtype ${expected_bytes}: ${path}')
		}
		tensors[k] = TensorMeta{
			name:   k
			dtype:  dtype
			shape:  shape
			offset: start
			length: span
		}
	}
	return SafetensorsFile{
		path:        path
		header_size: hdr_len
		data_offset: data_base
		tensors:     tensors
		metadata:    metadata
	}
}

pub fn load_model_config(dir string) !ModelConfig {
	cfg_path := os.join_path(dir, 'config.json')
	params_path := os.join_path(dir, 'params.json')
	is_params_json := !os.is_file(cfg_path) && os.is_file(params_path)
	target_path := if is_params_json { params_path } else { cfg_path }
	txt := os.read_file(target_path)!
	root := json2.decode[json2.Any](txt)!.as_map()
	archs := root['architectures'] or { json2.Any([]json2.Any{}) }.as_array()
	mut arch := if archs.len > 0 { archs[0].str() } else { 'unknown' }
	mut model_type := root['model_type'] or { json2.Any('unknown') }.str()
	tc := if 'text_config' in root {
		root['text_config'] or { json2.Any(root) }.as_map()
	} else if 'mistral5_params' in root {
		root['mistral5_params'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	rp := if 'rope_parameters' in tc {
		rp_any := tc['rope_parameters'] or { json2.Any(json2.Null{}) }
		if rp_any !is json2.Null && rp_any !is map[string]json2.Any {
			return error('invalid rope_parameters in ${target_path}: expected JSON object')
		}
		if rp_any is map[string]json2.Any { rp_any.as_map() } else { map[string]json2.Any{} }
	} else {
		map[string]json2.Any{}
	}
	rs := if 'rope_scaling' in tc {
		rs_any := tc['rope_scaling'] or { json2.Any(json2.Null{}) }
		if rs_any !is json2.Null && rs_any !is map[string]json2.Any {
			return error('invalid rope_scaling in ${target_path}: expected JSON object')
		}
		if rs_any is map[string]json2.Any { rs_any.as_map() } else { map[string]json2.Any{} }
	} else {
		map[string]json2.Any{}
	}

	// Native Mistral params.json nested sections (also accepted in HF-converted config.json).
	dsa := if 'dsa' in tc {
		tc['dsa'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	moe := if 'moe' in tc {
		tc['moe'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	gdp := if 'gdp' in tc {
		tc['gdp'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	residual := if 'residual' in tc {
		tc['residual'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	wide_res := if 'wide_residual' in residual {
		residual['wide_residual'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	wide_res_ret := if 'retention' in wide_res {
		wide_res['retention'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	wide_res_max_forget := if 'max_forget' in wide_res {
		(wide_res['max_forget'] or { json2.Any(0.0) }).f32()
	} else {
		(wide_res_ret['max_forget'] or { json2.Any(0.0) }).f32()
	}
	mtp := if 'mtp' in tc {
		tc['mtp'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else if 'mtp' in root {
		root['mtp'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	has_vision_encoder := 'vision_encoder' in root || 'vision_encoder' in tc
	vis := if 'vision_encoder' in root {
		root['vision_encoder'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else if 'vision_encoder' in tc {
		tc['vision_encoder'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}

	if is_params_json {
		if arch == 'unknown' {
			arch = if has_vision_encoder {
				'Mistral5ForConditionalGeneration'
			} else {
				'NemoChonkForCausalLM'
			}
		}
		if model_type == 'unknown' {
			model_type = 'nemochonk'
		}
	}

	head_dim := (tc['head_dim'] or { json2.Any(0) }).int()
	nope := if 'nope' in tc {
		nv := tc['nope'] or { json2.Any(false) }
		match nv {
			bool {
				nv
			}
			string {
				s := nv.trim_space().to_lower()
				s.len > 0 && s != 'false' && s != 'none' && s != 'null' && s != '0'
			}
			else {
				nv.bool()
			}
		}
	} else {
		false
	}
	partial_rot := if 'partial_rotary_factor' in tc {
		tc['partial_rotary_factor'] or { json2.Any(1.0) }.f32()
	} else if 'partial_rotary_factor' in rp {
		rp['partial_rotary_factor'] or { json2.Any(1.0) }.f32()
	} else if 'partial_rotary_factor' in rs {
		rs['partial_rotary_factor'] or { json2.Any(1.0) }.f32()
	} else {
		f32(1.0)
	}
	if math.is_nan(f64(partial_rot)) || math.is_inf(f64(partial_rot), 0) || partial_rot <= 0.0
		|| partial_rot > 1.0 {
		return error('invalid partial_rotary_factor ${partial_rot} in ${target_path}: expected (0, 1]')
	}
	rot_dim := if nope {
		0
	} else if head_dim > 0 {
		int(f32(head_dim) * partial_rot)
	} else {
		0
	}
	rms_eps := if 'rms_norm_eps' in tc {
		tc['rms_norm_eps'] or { json2.Any(1e-6) }.f32()
	} else if 'norm_eps' in tc {
		tc['norm_eps'] or { json2.Any(1e-6) }.f32()
	} else if 'rms_norm_eps' in root {
		root['rms_norm_eps'] or { json2.Any(1e-6) }.f32()
	} else {
		f32(1e-6)
	}
	rope_theta := if 'rope_theta' in tc {
		tc['rope_theta'] or { json2.Any(1000000.0) }.f32()
	} else if 'rope_theta' in rp {
		rp['rope_theta'] or { json2.Any(1000000.0) }.f32()
	} else if 'rope_theta' in rs {
		rs['rope_theta'] or { json2.Any(1000000.0) }.f32()
	} else {
		f32(1000000.0)
	}
	if math.is_nan(f64(rope_theta)) || math.is_inf(f64(rope_theta), 0) || rope_theta <= 0.0 {
		return error('invalid rope_theta ${rope_theta} in ${target_path}: expected finite > 0')
	}
	rope_factor := if 'factor' in rp {
		rp['factor'] or { json2.Any(1.0) }.f32()
	} else if 'factor' in rs {
		rs['factor'] or { json2.Any(1.0) }.f32()
	} else if 'rope_factor' in tc {
		tc['rope_factor'] or { json2.Any(1.0) }.f32()
	} else {
		f32(1.0)
	}
	if math.is_nan(f64(rope_factor)) || math.is_inf(f64(rope_factor), 0) || rope_factor <= 0.0 {
		return error('invalid rope_scaling factor ${rope_factor} in ${target_path}: expected finite > 0')
	}
	orig_max_pos := if 'original_max_position_embeddings' in rp {
		rp['original_max_position_embeddings'] or { json2.Any(0) }.int()
	} else if 'original_max_position_embeddings' in rs {
		rs['original_max_position_embeddings'] or { json2.Any(0) }.int()
	} else {
		(tc['original_max_position_embeddings'] or { json2.Any(0) }).int()
	}
	if orig_max_pos < 0 {
		return error('invalid original_max_position_embeddings ${orig_max_pos} in ${target_path}: expected >= 0')
	}
	fai := (tc['full_attention_interval'] or { json2.Any(4) }).int()
	hc_count := (tc['hc_count'] or { json2.Any(4) }).int()
	hc_lowrank := (tc['hc_lowrank'] or { json2.Any(320) }).int()
	idx_kv := (tc['indexer_kv_heads'] or { json2.Any(1) }).int()
	idx_cr := (tc['indexer_compress_ratio'] or { json2.Any(4) }).int()
	ple_conv := (tc['ple_conv_kernel_size'] or { json2.Any(4) }).int()
	ngram_sz := (tc['ngram_size'] or { json2.Any(3) }).int()
	heads_pg := (tc['heads_per_ngram'] or { json2.Any(8) }).int()

	gdp_n_qk_heads := (gdp['n_qk_heads'] or { json2.Any(0) }).int()
	gdp_n_v_heads := (gdp['n_v_heads'] or { json2.Any(0) }).int()
	gdp_qk_head_dim := (gdp['qk_head_dim'] or { json2.Any(0) }).int()
	gdp_v_head_dim := (gdp['v_head_dim'] or { json2.Any(0) }).int()
	gdp_conv_kernel_size := (gdp['conv_kernel_size'] or { json2.Any(0) }).int()
	gdp_output_gate := (gdp['output_gate'] or { json2.Any('') }).str()
	gdp_num_householder := (gdp['num_householder'] or { json2.Any(0) }).int()

	l_conv := if 'linear_conv_kernel_dim' in tc {
		(tc['linear_conv_kernel_dim'] or { json2.Any(4) }).int()
	} else if gdp_conv_kernel_size > 0 {
		gdp_conv_kernel_size
	} else {
		4
	}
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
	mut eos_id := if is_params_json { 2 } else { 248044 }
	if 'eos_token_id' in tc {
		ev := tc['eos_token_id'] or { json2.Any(eos_id) }
		arr := ev.as_array()
		if arr.len > 0 {
			eos_id = arr[0].int()
		} else {
			match ev {
				i8, i16, int, i64, u8, u16, u32, u64, f32, f64 {
					v := ev.int()
					if v >= 0 {
						eos_id = v
					}
				}
				string {
					s := ev.trim_space()
					if s.len > 0 && s.is_int() {
						v := s.int()
						if v >= 0 {
							eos_id = v
						}
					}
				}
				else {}
			}
		}
	}
	default_img_tok := if is_params_json { 10 } else { 248056 }
	img_tok := if 'image_token_id' in root {
		(root['image_token_id'] or { json2.Any(default_img_tok) }).int()
	} else {
		(tc['image_token_id'] or { json2.Any(default_img_tok) }).int()
	}
	hidden_sz := if 'hidden_size' in tc {
		(tc['hidden_size'] or { json2.Any(0) }).int()
	} else if 'dim' in tc {
		(tc['dim'] or { json2.Any(0) }).int()
	} else {
		(root['hidden_size'] or { json2.Any(0) }).int()
	}
	ple_edim := (tc['ple_embed_dim'] or { json2.Any(hidden_sz) }).int()
	gate_type := if 'output_gate_type' in tc {
		tc['output_gate_type'] or { json2.Any('silu') }.str()
	} else if gdp_output_gate.len > 0 {
		gdp_output_gate
	} else {
		'silu'
	}
	mut mtp_layers := (tc['mtp_num_hidden_layers'] or { json2.Any(0) }).int()
	if mtp_layers <= 0 {
		mtp_layers = (root['mtp_num_hidden_layers'] or { json2.Any(0) }).int()
	}
	if mtp_layers <= 0 {
		mtp_layers = (tc['num_nextn_predict_layers'] or { json2.Any(0) }).int()
	}
	if mtp_layers <= 0 {
		mtp_layers = (root['num_nextn_predict_layers'] or { json2.Any(0) }).int()
	}
	if mtp_layers <= 0 {
		mtp_layers = (mtp['n_layers'] or { json2.Any(0) }).int()
	}

	moe_shortcut_moe_pos1 := (moe['shortcut_moe_pos1'] or { json2.Any(false) }).bool()
	hybrid_pattern := (tc['hybrid_layer_pattern'] or { json2.Any('') }).str()
	if hybrid_pattern.len > 0 {
		validate_hybrid_layer_pattern(hybrid_pattern)!
	}
	layer_specs, num_weight_layers := if hybrid_pattern.len > 0 {
		parse_hybrid_layer_pattern(hybrid_pattern, moe_shortcut_moe_pos1)
	} else {
		[]LayerSpec{}, 0
	}

	n_hidden_layers := if 'num_hidden_layers' in tc {
		(tc['num_hidden_layers'] or { json2.Any(0) }).int()
	} else if 'n_layers' in tc {
		(tc['n_layers'] or { json2.Any(0) }).int()
	} else if 'num_hidden_layers' in root {
		(root['num_hidden_layers'] or { json2.Any(0) }).int()
	} else {
		layer_specs.len
	}
	if hybrid_pattern.len > 0 && n_hidden_layers != layer_specs.len {
		return error('hybrid_layer_pattern length ${layer_specs.len} != num_hidden_layers ${n_hidden_layers}')
	}
	n_attn_heads := if 'num_attention_heads' in tc {
		(tc['num_attention_heads'] or { json2.Any(0) }).int()
	} else {
		(tc['n_heads'] or { json2.Any(0) }).int()
	}
	n_kv_heads := if 'num_key_value_heads' in tc {
		(tc['num_key_value_heads'] or { json2.Any(0) }).int()
	} else {
		(tc['n_kv_heads'] or { json2.Any(0) }).int()
	}
	if n_attn_heads < 0 || n_kv_heads < 0 || head_dim < 0 {
		return error('invalid negative attention geometry in ${target_path}: num_attention_heads=${n_attn_heads} num_key_value_heads=${n_kv_heads} head_dim=${head_dim}')
	}
	if n_attn_heads > 0 && n_kv_heads > 0 && n_attn_heads % n_kv_heads != 0 {
		return error('invalid attention head config in ${target_path}: num_attention_heads (${n_attn_heads}) is not divisible by num_key_value_heads (${n_kv_heads})')
	}
	if head_dim > 0 && head_dim % 2 != 0 {
		return error('invalid attention head config in ${target_path}: head_dim (${head_dim}) must be even')
	}
	if rot_dim > 0 && rot_dim % 2 != 0 {
		return error('invalid attention head config in ${target_path}: rotary_dim (${rot_dim}) must be even')
	}
	if head_dim == 0 && hidden_sz > 0 && n_attn_heads > 0 && hidden_sz % n_attn_heads != 0 {
		return error('invalid attention head config in ${target_path}: hidden_size (${hidden_sz}) is not divisible by num_attention_heads (${n_attn_heads})')
	}
	inter_sz := if 'intermediate_size' in tc {
		(tc['intermediate_size'] or { json2.Any(0) }).int()
	} else if 'hidden_dim' in tc {
		(tc['hidden_dim'] or { json2.Any(0) }).int()
	} else {
		(root['intermediate_size'] or { json2.Any(0) }).int()
	}
	moe_inter_sz := if 'moe_intermediate_size' in tc {
		(tc['moe_intermediate_size'] or { json2.Any(0) }).int()
	} else {
		(moe['expert_hidden_dim'] or { json2.Any(0) }).int()
	}
	n_experts := if 'num_experts' in tc {
		(tc['num_experts'] or { json2.Any(0) }).int()
	} else {
		(moe['num_experts'] or { json2.Any(0) }).int()
	}
	n_experts_per_tok := if 'num_experts_per_tok' in tc {
		(tc['num_experts_per_tok'] or { json2.Any(0) }).int()
	} else {
		(moe['num_experts_per_tok'] or { json2.Any(0) }).int()
	}
	dsa_topk := (dsa['topk'] or { json2.Any(0) }).int()
	dsa_n_heads := (dsa['n_heads'] or { json2.Any(0) }).int()
	dsa_head_dim := (dsa['head_dim'] or { json2.Any(0) }).int()
	dsa_norm_eps := (dsa['norm_eps'] or { json2.Any(0.0) }).f32()
	dsa_sharing := (dsa['sharing'] or { json2.Any('') }).str()

	return ModelConfig{
		arch:                             arch
		model_type:                       model_type
		num_hidden_layers:                n_hidden_layers
		num_attention_heads:              n_attn_heads
		num_key_value_heads:              n_kv_heads
		head_dim:                         head_dim
		rotary_dim:                       if nope {
			0
		} else if rot_dim > 0 {
			rot_dim
		} else {
			head_dim
		}
		hidden_size:                      hidden_sz
		intermediate_size:                inter_sz
		moe_intermediate_size:            moe_inter_sz
		shared_expert_intermediate_size:  (tc['shared_expert_intermediate_size'] or { json2.Any(0) }).int()
		num_experts:                      n_experts
		num_experts_per_tok:              n_experts_per_tok
		full_attention_interval:          if fai > 0 { fai } else { 4 }
		linear_num_key_heads:             if 'linear_num_key_heads' in tc {
			(tc['linear_num_key_heads'] or { json2.Any(0) }).int()
		} else {
			gdp_n_qk_heads
		}
		linear_num_value_heads:           if 'linear_num_value_heads' in tc {
			(tc['linear_num_value_heads'] or { json2.Any(0) }).int()
		} else {
			gdp_n_v_heads
		}
		linear_key_head_dim:              if 'linear_key_head_dim' in tc {
			(tc['linear_key_head_dim'] or { json2.Any(0) }).int()
		} else {
			gdp_qk_head_dim
		}
		linear_value_head_dim:            if 'linear_value_head_dim' in tc {
			(tc['linear_value_head_dim'] or { json2.Any(0) }).int()
		} else {
			gdp_v_head_dim
		}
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
		indexer_n_heads:                  if 'indexer_n_heads' in tc {
			(tc['indexer_n_heads'] or { json2.Any(0) }).int()
		} else {
			dsa_n_heads
		}
		indexer_kv_heads:                 if idx_kv > 0 { idx_kv } else { 1 }
		indexer_head_dim:                 if 'indexer_head_dim' in tc {
			(tc['indexer_head_dim'] or { json2.Any(0) }).int()
		} else {
			dsa_head_dim
		}
		indexer_budget:                   if 'indexer_budget' in tc {
			(tc['indexer_budget'] or { json2.Any(0) }).int()
		} else {
			dsa_topk
		}
		indexer_compress_ratio:           if idx_cr > 0 { idx_cr } else { 4 }
		ple_layer_ids:                    ple_ids
		ple_embed_dim:                    if ple_edim > 0 { ple_edim } else { hidden_sz }
		ple_conv_kernel_size:             if ple_conv > 0 { ple_conv } else { 4 }
		ngram_size:                       if ngram_sz > 0 { ngram_sz } else { 3 }
		heads_per_ngram:                  if heads_pg > 0 { heads_pg } else { 8 }
		eos_token_id:                     eos_id
		image_token_id:                   img_tok
		mtp_num_hidden_layers:            mtp_layers
		mtp_use_dedicated_embeddings:     (tc['mtp_use_dedicated_embeddings'] or { json2.Any(false) }).bool()
		has_mtp:                          mtp_layers > 0
		layer_types:                      layer_types
		tied_embeddings:                  (tc['tied_embeddings'] or { json2.Any(false) }).bool()
		nope:                             nope
		ffn_type:                         (tc['ffn_type'] or { json2.Any('') }).str()
		squared_relu_tanh_clamp_scale:    (tc['squared_relu_tanh_clamp_scale'] or { json2.Any(0.0) }).f32()
		hybrid_layer_pattern:             hybrid_pattern
		layer_specs:                      layer_specs
		num_weight_layers:                num_weight_layers
		dsa_topk:                         dsa_topk
		dsa_n_heads:                      dsa_n_heads
		dsa_head_dim:                     dsa_head_dim
		dsa_norm_eps:                     dsa_norm_eps
		dsa_sharing:                      dsa_sharing
		moe_routed_scale:                 if 'routed_scale' in moe {
			(moe['routed_scale'] or { json2.Any(1.0) }).f32()
		} else {
			f32(1.0)
		}
		moe_num_shared_experts:           (moe['num_shared_experts'] or { json2.Any(0) }).int()
		moe_expert_latent_dim:            (moe['expert_latent_dim'] or { json2.Any(0) }).int()
		moe_expert_latent_rms_norm:       (moe['expert_latent_rms_norm'] or { json2.Any(false) }).bool()
		moe_shortcut_moe_pos1:            moe_shortcut_moe_pos1
		moe_renorm_strategy:              (moe['renorm_strategy'] or { json2.Any('') }).str()
		moe_use_load_balancing_bias:      (moe['use_load_balancing_bias'] or { json2.Any(false) }).bool()
		gdp_n_qk_heads:                   gdp_n_qk_heads
		gdp_n_v_heads:                    gdp_n_v_heads
		gdp_qk_head_dim:                  gdp_qk_head_dim
		gdp_v_head_dim:                   gdp_v_head_dim
		gdp_conv_kernel_size:             gdp_conv_kernel_size
		gdp_output_gate:                  gdp_output_gate
		gdp_num_householder:              gdp_num_householder
		wide_residual_num_residuals:      (wide_res['num_residuals'] or { json2.Any(0) }).int()
		wide_residual_max_forget:         wide_res_max_forget
		mtp_depth:                        (mtp['depth'] or { json2.Any(0) }).int()
		mtp_norm_strategy:                (mtp['norm_strategy'] or { json2.Any('') }).str()
		mtp_shortcut_moe:                 (mtp['shortcut_moe'] or { json2.Any(false) }).bool()
		has_vision_encoder:               has_vision_encoder
		vision_hidden_size:               (vis['hidden_size'] or { json2.Any(0) }).int()
		vision_intermediate_size:         (vis['intermediate_size'] or { json2.Any(0) }).int()
		vision_num_hidden_layers:         (vis['num_hidden_layers'] or { json2.Any(0) }).int()
		vision_num_attention_heads:       (vis['num_attention_heads'] or { json2.Any(0) }).int()
		vision_patch_size:                (vis['patch_size'] or { json2.Any(0) }).int()
		vision_image_size:                (vis['image_size'] or { json2.Any(0) }).int()
		vision_spatial_merge_size:        (vis['spatial_merge_size'] or { json2.Any(0) }).int()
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
	mut n_exl3_trellis := 0
	mut n_ple_exl3 := 0
	mut have_proj := false
	mut have_ple := false
	mut have_emb := false
	for s in shards {
		for _, t in s.tensors {
			if !t.name.starts_with('language_model.') {
				continue
			}
			n_text += 1
			is_trellis := t.name.ends_with('.trellis')
			is_had_scale := t.name.ends_with('.suh') || t.name.ends_with('.svh')
			is_cb_marker := t.name.ends_with('.mcg') || t.name.ends_with('.mul1')
				|| t.name.ends_with('.trellismx')
			if is_trellis {
				n_exl3_trellis += 1
				if t.dtype !in ['I16', 'U16', 'I32', 'U32', 'U8'] {
					n_bad_dtype += 1
				}
			} else if is_had_scale {
				if t.dtype !in ['F16', 'BF16', 'F32'] {
					n_bad_dtype += 1
				}
			} else if is_cb_marker {
				if t.dtype !in ['I32', 'U32'] {
					n_bad_dtype += 1
				}
			} else if t.dtype != 'BF16' {
				n_bad_dtype += 1
			}
			if t.name == 'language_model.embedding_projection.weight' {
				have_proj = t.shape.len == 2 && t.shape[0] == 768 && t.shape[1] == 512
			} else if t.name == 'language_model.ple.per_layer_emb.global_projector.weight'
				|| t.name == 'language_model.ple.per_layer_model_projection.weight' {
				have_ple = t.shape.len == 2 && t.shape[0] == 12288 && t.shape[1] == 512
			} else if t.name.ends_with('.ple_block.model_projection.trellis') {
				n_ple_exl3 += 1
			} else if t.name == 'language_model.model.embed_tokens.weight'
				|| t.name == 'language_model.embed_tokens.weight' {
				have_emb = t.shape.len == 2 && t.shape[0] == 262_144 && t.shape[1] == 512
			}
		}
	}
	if n_ple_exl3 == 24 {
		have_ple = true
	}
	if n_exl3_trellis == 0 {
		if n_text != 413 {
			return error('embedding_gemma2 text set has ${n_text}/413 language_model.* tensors in ${dir_ls_hint(shards)}')
		}
	} else if n_text < 413 {
		return error('embedding_gemma2 EXL3 text set has ${n_text} (<413) language_model.* tensors in ${dir_ls_hint(shards)}')
	}
	if n_bad_dtype > 0 {
		return error('embedding_gemma2 text set: ${n_bad_dtype} tensors have unexpected dtype')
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
